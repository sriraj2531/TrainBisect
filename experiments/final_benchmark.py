"""Run matched final benchmarks with the Day 13 and candidate packages isolated."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import runpy
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

from experiments.day13_benchmark import (FAULTS, configuration, detection_records, distribution,
                                        write_csv, write_json)
from experiments.day9_benchmark import configure_device, environment
from trainbisect import AdaptiveCheckpointConfig, RunLogConfig


BASELINE = "4926e31e26a2c27d17dc55be786af6d2865c5a0a"
ARMS = ("native", "day13", "runtime", "improved", "lite", "balanced", "full")
ABLATIONS = ("stream_only", "sparse_only", "tier_only")
MODELS = ("mlp", "cnn", "resnet18", "resnet50", "transformer")
SEEDS = {"pilot": (947,), "development": (811, 821, 829, 853), "full": (1009, 1033, 1061)}


def campaign(profile, device):
    rows = []

    def add(group, model, seed, arms, *, index=0, fault="clean", steps=24, injection=None,
            strategy="binary", amp=False, scheduler=False, warmup=0):
        for arm in arms:
            identity = f"{group}-{model}-{seed}-{arm}-{fault}-{steps}-{injection}-{strategy}-{int(amp)}"
            row = dict(id=identity, group=group, model=model, seed=seed, arm=arm, fault=fault, steps=steps,
                       batch_size=8 if index % 2 == 0 else 16, optimizer="sgd" if index % 2 == 0 else "adamw",
                       strategy=strategy, amp=amp, scheduler=scheduler, warmup=warmup)
            if injection is not None:
                row["injection"] = injection
            rows.append(row)

    for index, seed in enumerate(SEEDS[profile]):
        models = ("mlp",) if profile == "pilot" else ("mlp", "cnn")
        for model in models:
            if profile != "development":
                arms = ARMS + ABLATIONS
                rotated = arms[index:] + arms[:index]
                add("timing", model, seed, rotated, index=index, warmup=1)
                add("monitor", model, seed, ("native", "day13", "lite", "balanced", "full"),
                    index=index, warmup=1)
            for fault in FAULTS:
                if profile == "pilot" and fault not in {"clean", "collapse", "gradual", "transient_collapse", "multiple"}:
                    continue
                steps = 30
                onset = ((10 + seed % 5) if profile != "full" else (2 if fault in {"inf_gradient", "nan_loss"}
                         and index == 0 else 20 if index == 2 else 9 + seed % 5))
                if fault == "multiple":
                    onset = min(onset, steps - 7)
                arms = ("day13", "improved", "balanced") if profile == "development" else ARMS[1:]
                add("detection", model, seed, arms, index=index, fault=fault, steps=steps, injection=onset,
                    scheduler=fault == "schedule" and index % 2 == 1)
            if profile != "development":
                for fault, strategy, amp in (("nan_loss", "binary", False),
                                             ("inf_gradient", "sequential", False),
                                             ("corrupt_input", "auto", True)):
                    add("replay", model, seed, ("day13", "lite", "balanced", "full"), index=index,
                        fault=fault, steps=30, injection=3 if index==0 and not amp else 21, strategy=strategy, amp=amp)
        if profile == "full":
            for model in MODELS[2:]:
                if device == "cpu" and index == 2:
                    continue
                steps = 16 if device == "cpu" and model.startswith("resnet") else 24
                add("timing", model, seed, ARMS[index:] + ARMS[:index], index=index, steps=steps, warmup=1)
    if profile == "full":
        add("memory", "cnn", 1103, ("native", "day13", "lite", "balanced", "full"), steps=192, warmup=1, scheduler=True)
        add("memory", "transformer", 1109, ("native", "day13", "lite", "balanced", "full"),
            steps=96, index=1, warmup=1)
        add("replay", "cnn", 1123, ("day13", "lite", "balanced", "full"), steps=112, fault="corrupt_input",
            injection=101, amp=True, strategy="binary")
        add("diagnosis", "mlp", 1129, ("day13", "lite", "balanced", "full"), steps=24, fault="corrupt_input",
            injection=16)
    return rows


def configuration_for(arm):
    baseline = configuration("combined")
    if arm in {"native", "day13", "runtime", "stream_only", "sparse_only"}:
        return baseline
    from trainbisect import monitoring_detector

    if arm == "tier_only":
        monitored = monitoring_detector("balanced", baseline)
        return replace(monitored, v3_refinement=baseline.v3_refinement)
    refined = replace(baseline.v3_refinement, collapse_loss_floor=0.25, transient_collapse_ratio=1e-8,
                      warning_confirmation_steps=3, warning_cooldown=8)
    config = replace(baseline, v3_refinement=refined)
    return config if arm == "improved" else monitoring_detector(arm, config)


def options_for(row):
    arm = row["arm"]
    benchmark = dict(diagnostic_mode="on_demand" if row["group"] == "diagnosis" else "localization",
                     measure_runtime=True)
    if arm in {"lite", "balanced", "full"}:
        return dict(benchmark, monitoring_mode=arm,
                    diagnostic_mode="localization" if arm == "lite" or row["group"] != "diagnosis" else "on_demand")
    options = dict(benchmark, checkpoint_interval=8, checkpoint_async_queue_size=2,
                   adaptive_checkpointing=AdaptiveCheckpointConfig(2, 12, prioritize_suspicion=True,
                                                                  warning_patience=2, warning_interval_floor=8),
                   max_checkpoints=4, checkpoint_storage_budget_bytes=1024**3, checkpoint_cache_entries=2,
                   checkpoint_snapshot_budget_bytes=768 * 1024**2,
                   logging=RunLogConfig(status_interval=row["steps"], metrics_interval=4))
    if arm in {"runtime", "sparse_only"}:
        options.update(checkpoint_interval=48, checkpoint_on_exit=False,
                       adaptive_checkpointing=AdaptiveCheckpointConfig(24, 96, target_replay_ms=1800,
                                                                      prioritize_suspicion=True, warning_patience=2,
                                                                      warning_interval_floor=24))
    if arm in {"runtime", "stream_only"}:
        options["checkpoint_stream_integrity"] = True
    return options


def execute(jobs, output, device):
    # The runner comes from the candidate. Imports resolve to the worker's pinned package.
    runner = runpy.run_path(str(Path(__file__).with_name("day13_benchmark.py")))["run_trial"]
    with output.open("w", encoding="utf-8") as stream, TemporaryDirectory() as temporary:
        for i, row in enumerate(jobs):
            try:
                result = runner(row, device, Path(temporary) / str(i),
                                detector_config=configuration_for(row["arm"]), session_options=options_for(row))
            except Exception:
                result = {**row, "status": "error", "error": traceback.format_exc()}
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()


def summarize(rows, output):
    good = [r for r in rows if r["status"] == "completed"]
    events = detection_records(good)
    detection, matched, replay, timing, warnings, memory, tiers = [], [], [], [], [], [], []
    for arm in ARMS[1:]:
        for fault in ("all", *FAULTS):
            items = [r for r in events if r["arm"] == arm and (fault == "all" or r["fault"] == fault)]
            if not items:
                continue
            tp, fp, fn, false_stops, warned = (sum(r[key] for r in items)
                                               for key in ("tp", "fp", "fn", "clean_stop", "clean_warning"))
            latency = [r["latency_steps"] for r in items if r["latency_steps"] is not None]
            delay = [r["latency_ms"] for r in items if r["latency_ms"] is not None]
            detection.append(dict(arm=arm, fault=fault, tp=tp, fp=fp, fn=fn,
                                  unexecuted=sum(r["executed"] == 0 for r in items), false_stops=false_stops,
                                  healthy=sum(r["fault"] in {"clean", "schedule"} for r in items), warned=warned,
                                  precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                                  f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                                  median_steps=median(latency) if latency else None,
                                  median_ms=median(delay) if delay else None))
    key = lambda r: (r["group"], r["model"], r["seed"])
    native = {key(r): r for r in good if r["arm"] == "native"}
    baseline = {key(r): r for r in good if r["arm"] == "day13" and r["group"] in {"timing", "monitor", "memory"}}
    for r in good:
        identity = {k: r[k] for k in ("id", "group", "model", "arm", "fault", "seed")}
        stats = r["runtime"]
        if ref := native.get(key(r)):
            matched.append(dict(**identity, batch_size=r["batch_size"], optimizer=r["optimizer"],
                                **{k:r[k] for k in ("wall_seconds", "init_seconds", "steady_seconds", "shutdown_seconds",
                                                    "cuda_event_seconds", "rss_peak_bytes", "cuda_peak_bytes")},
                                overhead=100*(r["wall_seconds"]/ref["wall_seconds"]-1),
                                frozen_speedup=baseline[key(r)]["wall_seconds"]/r["wall_seconds"]
                                if key(r) in baseline else None,
                                checkpoint_blocking=stats.get("checkpoint_blocking_seconds"),
                                checkpoint_storage=stats.get("checkpoint_storage", {}).get("bytes"),
                                **{f"checkpoint_{k}":v for k,v in stats.get("checkpoint_writes", {}).items()},
                                equal_state=int(r["fingerprint"] == ref["fingerprint"] and r["attempts"] == r["steps"])))
        if r["group"] in {"replay", "diagnosis"}:
            report = r["replay"] or {}
            boundary = report.get("localization", {}).get("first_failing_step")
            replay.append(dict(**identity, expected=r["planned"][0], boundary=boundary, amp=r["amp"],
                               strategy=r["strategy"], status=report.get("localization_status"),
                               exact=int(boundary == r["planned"][0] and report.get("localization_status") == "verified"),
                               replay_ms=(stats.get("replay") or {}).get("localization_duration_ms"),
                               investigation_seconds=stats.get("diagnosis_seconds"),
                               diagnosis=report.get("diagnosis_status")))
        if r["group"] == "detection":
            warnings.append(dict(**identity, suspicious=sum(len(kinds) for _, kinds in r["suspicious"]),
                                 emitted=sum(e["severity"] == "warning" for e in r["events"]),
                                 confirmed=len(r["stops"]), escalations=sum(e["to"] == "enhanced" and e["from"] is not None
                                                                           for e in r["tier_events"])))
        tiers.extend(dict(**identity, **event) for event in r["tier_events"])
        memory.extend(dict(**identity, step=step, rss_bytes=rss, cuda_bytes=cuda)
                      for step,rss,cuda in (r["rss_by_step"] or []))
    for group, model, arm in dict.fromkeys((r["group"],r["model"],r["arm"]) for r in matched):
        select = [r for r in matched if (r["group"],r["model"],r["arm"]) == (group,model,arm)]
        timing.append(dict(group=group, model=model, arm=arm, **distribution([r["overhead"] for r in select]),
                           wall_seconds=median(r["wall_seconds"] for r in select),
                           init_seconds=median(r["init_seconds"] for r in select),
                           steady_seconds=median(r["steady_seconds"] for r in select),
                           shutdown_seconds=median(r["shutdown_seconds"] for r in select),
                           rss_peak_bytes=max(r["rss_peak_bytes"] for r in select),
                           cuda_peak_bytes=max((r["cuda_peak_bytes"] for r in select if r["cuda_peak_bytes"] is not None),
                                               default=None),
                           peak_checkpoint_bytes=max((r["checkpoint_storage"] or 0 for r in select)),
                           frozen_speedup=median(r["frozen_speedup"] for r in select) if select[0]["frozen_speedup"] else None))
    for name, table in (("detection",detection), ("per_injection",events), ("matched",matched), ("timings",timing),
                        ("replay",replay), ("warnings",warnings), ("memory",memory), ("tiers",tiers)):
        write_csv(output / f"{name}.csv", table)
    summary = dict(planned=len(rows), completed=len(good), errors=len(rows)-len(good),
                   detection=[r for r in detection if r["fault"] == "all"], timing=timing,
                   timing_matches=len(matched), state_parity=sum(r["equal_state"] for r in matched),
                   replay_runs=len(replay), exact_replay=sum(r["exact"] for r in replay),
                   amp_replay_runs=sum(r["amp"] for r in replay))
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(SEEDS), default="pilot")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    configure_device(args.device)
    if args.worker:
        execute(json.loads(args.worker.read_text(encoding="utf-8")), args.output, args.device)
        return
    if not args.baseline or not args.revision:
        parser.error("--baseline and --revision are required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    roster = campaign(args.profile, args.device)
    pins = {"day13": BASELINE, "candidate": args.revision}
    write_json(output / "manifest.json", {"source": pins, "profile": args.profile, "roster": roster})
    write_json(output / "environment.json", environment(args.device, pins))
    rows = []
    launch = "import runpy,sys; p=sys.argv.pop(1); runpy.run_path(p,run_name='__main__')"
    with TemporaryDirectory() as temporary:
        for frozen, cwd in ((True, args.baseline.resolve()), (False, Path.cwd())):
            jobs = Path(temporary) / "jobs.json"
            raw = Path(temporary) / "raw.jsonl"
            write_json(jobs, [r for r in roster if (r["arm"] == "day13") == frozen])
            subprocess.run([sys.executable, "-c", launch, str(Path(__file__).resolve()), "--worker", str(jobs),
                            "--device", args.device, "--output", str(raw)], cwd=cwd, check=True)
            rows.extend(json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines())
    by_id = {r["id"]:r for r in rows}
    if len(rows) != len(roster) or len(by_id) != len(roster) or set(by_id) != {r["id"] for r in roster}:
        raise RuntimeError("Result roster does not match the plan")
    rows = [by_id[r["id"]] for r in roster]
    with (output / "raw.jsonl.gz").open("wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
    summary = summarize(rows, output)
    print({k:v for k,v in summary.items() if k not in {"detection", "timing"}})
    if summary["errors"] or summary["state_parity"] != summary["timing_matches"] or summary["exact_replay"] != summary["replay_runs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
