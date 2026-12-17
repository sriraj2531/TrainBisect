"""Run the matched Phase 2 detector, runtime, scalability and replay experiments."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import psutil
import torch
from torch import nn

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, digit_detector, load_digits
from experiments.day9_benchmark import (
    Case, ProbeLayer, TrialAdapter, TrialLoss, architecture, configure_device, environment, seed_all, write_json,
)
from experiments.day9_performance import synchronize
from trainbisect import AdaptiveCheckpointConfig, RunLogConfig, TrainBisect
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointManager
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import ReplayContext, is_failure, observe_batch


BASELINE = "3dbde12165be7c17292fae6add45129dd5864d6c"
MODELS = ("mlp", "cnn", "resnet18", "resnet50", "transformer")
DETECTORS = ("v1", "v2", "v3", "v4", "v5", "v6", "v7")
SEEDS = (601, 619, 641, 659)
ARMS = (
    "native", "metric", "metric_optimized", "v3", "v5", "v6", "v7", "v7_frequent", "v7_fixed",
    "checkpoint_only", "fixed_sync", "fixed_async", "adaptive", "frozen_day10", "day12",
    "unbounded", "on_demand", "always_diagnose", "failure_replay",
)
FAULTS = (
    "clean", "clean_schedule", "nan_loss", "inf_loss", "nan_gradient", "inf_gradient",
    "exploding_gradient", "vanishing_gradient", "loss_spike", "corrupt_input", "activation_shift",
    "learning_rate", "label", "intermittent",
)
FAULT_AMOUNTS = {
    "exploding_gradient": 20_000, "vanishing_gradient": 1e-12, "loss_spike": 8.0,
    "corrupt_input": 8.0, "activation_shift": 20.0, "learning_rate": 14.0, "label": 3, "intermittent": 6.0,
}
CAUSES = {
    "nan_loss": {"non_finite_loss"}, "inf_loss": {"non_finite_loss"},
    "nan_gradient": {"non_finite_gradient"}, "inf_gradient": {"non_finite_gradient"},
    "exploding_gradient": {"exploding_gradient", "adaptive_gradient_shift", "corroborated_training_shift"},
    "vanishing_gradient": {"vanishing_gradient"},
    "loss_spike": {"loss_spike", "adaptive_loss_spike", "corroborated_training_shift"},
    "corrupt_input": {"abnormal_input", "input_range_violation", "input_distribution_shift"},
    "activation_shift": {"suspicious_layer", "adaptive_loss_spike", "corroborated_training_shift"},
    "learning_rate": {"learning_rate_shift", "corroborated_training_shift"},
    "label": {"suspicious_samples", "label_conflict", "sample_loss_outlier"},
    "intermittent": {"loss_spike", "adaptive_loss_spike", "corroborated_training_shift", "oscillating_loss"},
}


class SmallTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(1, 64, 7, stride=7)
        self.positions = nn.Parameter(torch.zeros(1, 16, 64))
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.classifier = nn.Linear(64, 10)

    def forward(self, inputs):
        tokens = self.project(inputs).flatten(2).transpose(1, 2)
        return self.classifier(self.encoder(tokens + self.positions).mean(1))


def make_model(name):
    if name == "transformer":
        return SmallTransformer()
    if name == "resnet50":
        from torchvision.models import resnet50

        model = resnet50(weights=None, num_classes=10)
        model.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        return model
    return architecture(name)


def campaign(profile):
    pilot = profile == "pilot"
    models = ("mlp",) if pilot else MODELS
    seeds = SEEDS[:1] if pilot else SEEDS
    steps = 12 if pilot else 24
    detection_models = ("mlp",) if pilot else ("mlp", "cnn")
    detection_seeds = seeds
    detection = [
        {"group": "detection", "model": model, "seed": seed, "arm": detector, "fault": fault,
         "steps": steps, "batch_size": 8 if index % 2 == 0 else 16}
        for model in detection_models for index, seed in enumerate(detection_seeds)
        for detector in DETECTORS for fault in FAULTS
    ]
    # Rotate arm order across repetitions, preserving matched conditions by seed and model.
    timing = []
    for model in models:
        for index, seed in enumerate(seeds):
            arms = ARMS[index:] + ARMS[:index]
            if model in {"resnet50", "resnet18", "transformer"}:
                arms = tuple(arm for arm in arms if arm in {"native", "v7", "frozen_day10", "day12", "fixed_sync", "fixed_async"})
            for arm in arms:
                timing.append({"group": "timing", "model": model, "seed": seed, "arm": arm,
                               "fault": "inf_loss" if arm == "failure_replay" else "clean",
                               "steps": steps, "batch_size": 8 if index % 2 == 0 else 16})
    replay = [
        {"group": "replay", "model": model, "seed": seed, "arm": strategy, "fault": fault,
         "steps": steps, "batch_size": 8}
        for model in models for seed in seeds[:2] for strategy in ("binary", "sequential", "auto")
        for fault in (("corrupt_input",) if pilot else ("corrupt_input", "inf_gradient"))
    ]
    return [dict(row, id=f"{row['group']}-{row['model']}-{row['seed']}-{row['arm']}-{row['fault']}")
            for row in detection + timing + replay]


def run_trial(row, device, output):
    arm, group = row["arm"], row["group"]
    model, seed, steps = row["model"], row["seed"], row["steps"]
    fault = row["fault"]
    if arm == "v4":
        return {**row, "status": "skipped", "reason": "V4 is unavailable in the baseline repository"}
    frozen = arm == "frozen_day10"
    stopping_trial = group in {"detection", "replay"} or arm == "failure_replay"
    detector_name = arm if arm in DETECTORS else "v7" if arm.startswith("v7") or arm in {
        "day12", "adaptive", "unbounded", "on_demand", "always_diagnose", "failure_replay",
    } else "v3"
    injection = None if fault not in CAUSES else min(steps - 3, 8 + seed % 9)
    duration = 4 if fault in {"exploding_gradient", "vanishing_gradient", "intermittent"} else 1
    case = Case(model, seed, row["batch_size"], fault, "fixed", FAULT_AMOUNTS.get(fault),
                injection, duration, "stop", sorted(CAUSES.get(fault, ())), detector_name)
    options = {"optimizer": {"lr": 0.08, "momentum": 0.8}, "device": device}
    dataset = MLPConfig(samples=row["batch_size"] * 4, batch_size=row["batch_size"],
                        epochs=math.ceil(steps / 4), seed=seed)
    plan = MLPBatchPlan(dataset, *load_digits(dataset, output))
    detector_config = digit_detector(detector_name)
    if detector_name in {"v6", "v7"}:
        rules = replace(detector_config.rules, input_range=(0, 1))
        detector_config = replace(detector_config, rules=rules)
        if arm == "v7_frequent":
            detector_config = replace(detector_config, rules=replace(rules, monitoring_interval=1),
                                      hybrid_monitoring=replace(detector_config.hybrid_monitoring, statistics_interval=1))
        elif arm == "v7_fixed":
            detector_config = replace(detector_config, hybrid_monitoring=replace(detector_config.hybrid_monitoring,
                                                                                adaptive=False))

    def factory():
        graph = nn.Sequential(make_model(model), ProbeLayer(case, True)).to(device)
        optimizer = torch.optim.SGD(graph.parameters(), **options["optimizer"])
        loss = TrialLoss(case, True)
        adapter = TrialAdapter(case, options, plan, graph[-1], loss, enabled=True)
        return ReplayContext(graph, optimizer, AnomalyDetector(detector_config), adapter, loss, row["id"], plan.epoch_at)

    seed_all(seed)
    context = factory()
    parameter_count = sum(parameter.numel() for parameter in context.model.parameters())
    batches = [context.batch_at(step) for step in range(1, steps + 1)]
    full = group == "replay" or arm in {
        "frozen_day10", "day12", "adaptive", "unbounded", "on_demand", "always_diagnose", "failure_replay",
    }
    checkpoint_only = arm in {"checkpoint_only", "fixed_sync", "fixed_async"}
    interval = 8
    if arm in {"metric_optimized", "checkpoint_only", "fixed_sync", "fixed_async"}:
        from trainbisect import MonitoringConfig

        monitor_config = MonitoringConfig() if arm == "metric_optimized" else None
    else:
        monitor_config = detector_config.monitoring
    resource = nullcontext()
    if full:
        checkpoint_options = {}
        if not frozen:
            adaptive = arm in {"day12", "adaptive", "unbounded", "on_demand", "always_diagnose", "failure_replay"}
            checkpoint_options = dict(
                measure_runtime=True, diagnostic_mode="on_demand" if arm in {"on_demand", "failure_replay"} or group == "replay" else "localization",
                checkpoint_async_queue_size=2,
                max_checkpoints=None if arm == "unbounded" else 4,
                checkpoint_storage_budget_bytes=None if arm == "unbounded" else 1024**3,
                adaptive_checkpointing=AdaptiveCheckpointConfig(2, 12, prioritize_suspicion=True) if adaptive else None,
            )
        resource = TrainBisect(
            context.model, context.optimizer, context.loss_fn, detector=context.detector, run_dir=output, run_id=context.run_id,
            replay_factory=factory, checkpoint_interval=interval, logging=RunLogConfig(status_interval=steps),
            failure_policy=is_failure if stopping_trial else lambda _: False,
            replay_strategy=arm if group == "replay" else "binary", max_replayed_steps=steps * 12,
            **checkpoint_options,
        )
    elif arm != "native" and not checkpoint_only:
        resource = TrainingMonitor(context.model, row["id"], retain_history=False, config=monitor_config,
                                   measure_runtime=True)

    manager = (CheckpointManager(output / "checkpoints", interval, async_queue_size=int(arm == "fixed_async") * 2,
                                 measure_runtime=True) if checkpoint_only else None)
    futures = []
    attempts, events, timing = 0, [], {}
    metric_seconds = detector_seconds = blocking_seconds = 0.0
    eager_diagnosis_seconds = 0.0
    stop = Event()
    process = psutil.Process()
    rss_values = [process.memory_info().rss]

    def sample_rss():
        while not stop.wait(0.005):
            rss_values.append(process.memory_info().rss)

    thread = Thread(target=sample_rss, daemon=True)
    thread.start()
    synchronize(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    initial = started
    last_loss = None
    runtime = {}
    try:
        with resource as active:
            if manager is not None:
                marked = perf_counter()
                manager.save(context.model, context.optimizer, context.detector, 0, None)
                blocking_seconds += perf_counter() - marked
            for step, batch in enumerate(batches, 1):
                attempts = step
                if step == injection:
                    initial = perf_counter()
                if full:
                    context.adapter.before_step(step, context.optimizer)
                    result = active.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids, epoch=batch.epoch)
                    reports, last_loss = result.anomalies, result.metrics.loss
                    if arm == "always_diagnose":
                        from trainbisect.root_cause import RootCauseAnalyzer

                        marked = perf_counter()
                        RootCauseAnalyzer().analyze(context.model, context.loss_fn, batch, metrics=result.metrics,
                                                    anomalies=result.anomalies, detector_config=detector_config)
                        eager_diagnosis_seconds += perf_counter() - marked
                else:
                    context.adapter.before_step(step, context.optimizer)
                    context.optimizer.zero_grad(set_to_none=True)
                    if active is None or arm in {"metric", "metric_optimized"}:
                        if active is not None:
                            active.start_step(step, batch.epoch)
                        loss = context.loss_fn(context.model(batch.inputs), batch.targets)
                        loss.backward()
                        reports = []
                        if active is not None:
                            marked = perf_counter()
                            last_loss = active.collect(loss).loss
                            metric_seconds += perf_counter() - marked
                    else:
                        result = observe_batch(batch, step, context.model, context.loss_fn, context.detector, active,
                                               optimizer=context.optimizer)
                        reports, last_loss = result.anomalies, result.metrics.loss
                        metric_seconds += result.metric_seconds
                        detector_seconds += result.detector_seconds
                    if not (stopping_trial and any(is_failure(report) for report in reports)):
                        context.optimizer.step()
                    save_every = interval * 2 if arm == "checkpoint_only" else interval
                    if manager is not None and (step % save_every == 0 or step == steps):
                        marked = perf_counter()
                        args = (context.model, context.optimizer, context.detector, step, None)
                        if manager.async_queue_size:
                            futures.append(manager.save_async(*args))
                        else:
                            manager.save(*args)
                        blocking_seconds += perf_counter() - marked
                if reports:
                    elapsed = (perf_counter() - initial) * 1000 if injection is not None and step >= injection else None
                    events.extend(dict(report.to_dict(), elapsed_from_injection_ms=elapsed) for report in reports)
                if stopping_trial and any(is_failure(report) for report in reports):
                    break
            synchronize(device)
            timing["loop_seconds"] = perf_counter() - started
        if manager is not None:
            manager.close()
            for future in futures:
                future.result()
            runtime = {"checkpoint_writes": manager.runtime_statistics(), "checkpoint_storage": manager.storage_statistics(),
                       "checkpoint_blocking_seconds": blocking_seconds}
        if full:
            if frozen:
                runtime = {"checkpoint_storage": active.checkpoints.storage_statistics()}
            else:
                runtime = active.runtime_statistics()
        synchronize(device)
        timing["flushed_seconds"] = perf_counter() - started
    finally:
        stop.set()
        thread.join()
        if manager is not None:
            manager.close(raise_errors=False)
    if last_loss is None:
        last_loss = float(loss.detach())
    truth = context.adapter.faults.ground_truth(set(range(1, attempts + 1)))
    return {
        **row, **timing, "status": "completed", "attempts": attempts, "injection_step": injection,
        "injection_executed": injection is not None and attempts >= injection, "events": events,
        "expected_causes": case.acceptable_causes, "final_loss": last_loss if math.isfinite(last_loss) else None,
        "parameter_count": parameter_count, "samples_per_second": attempts * row["batch_size"] / timing["flushed_seconds"],
        "metric_seconds": runtime.get("metric_seconds", metric_seconds),
        "detector_seconds": runtime.get("detector_seconds", detector_seconds), "runtime": runtime,
        "rss_peak_sampled_bytes": max(rss_values + [process.memory_info().rss]),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "diagnostic": active.report.to_dict() if full and active.report is not None else None,
        "injected_sample_ids": sorted({sample for fault_record in truth for sample in fault_record.sample_ids}),
        "eager_diagnosis_seconds": eager_diagnosis_seconds if arm == "always_diagnose" else None,
    }


def execute(row, device, workspace):
    try:
        with TemporaryDirectory(dir=workspace) as trial:
            return run_trial(row, device, Path(trial))
    except Exception as error:
        return {**row, "status": "error", "reason": f"{type(error).__name__}: {error}"}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        if rows:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def distribution(values):
    values = sorted(values)
    if not values:
        return {}
    return {"median": median(values), "mean": mean(values), "stddev": stdev(values) if len(values) > 1 else 0.0,
            "p95": values[math.ceil(len(values) * 0.95) - 1]}


def detection_summary(rows, level):
    completed = [row for row in rows if row["status"] == "completed"]
    flags = []
    for row in completed:
        start = row["injection_step"]
        events = [event for event in row["events"] if (event["severity"] == "warning") == (level == "warning")]
        match = [event for event in events if start is not None and start <= event["step"] <= start + 4]
        flags.append((row, start, events, match))
    tp = sum(bool(match) for _, _, _, match in flags)
    fn = sum(start is not None and not match for _, start, _, match in flags)
    # Count a misplaced alert as a false alarm even on a fault-bearing run.
    fp = sum(bool(events) and (start is None or not match or any(event["step"] < start for event in events))
             for _, start, events, match in flags)
    tn = sum(start is None and not events for _, start, events, _ in flags)
    accuracy = sum((start is not None and bool(match)) or (start is None and not events)
                   for _, start, events, match in flags)
    return {
        "runs": len(flags), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        "accuracy": accuracy / len(flags) if flags else None,
        "clean_alert_runs": sum(start is None and bool(events) for _, start, events, _ in flags),
        "missed_injection_opportunities": sum(start is not None and not row["injection_executed"] for row, start, _, _ in flags),
        "classification_correct": sum(any(event["anomaly_type"] in row["expected_causes"] for event in match)
                                      for row, _, _, match in flags),
        "latency_steps_median": median([match[0]["step"] - start for _, start, _, match in flags if match]) if tp else None,
        "latency_ms_median": median([match[0]["elapsed_from_injection_ms"] for _, _, _, match in flags if match]) if tp else None,
    }


def summarize(rows, output):
    grouped = defaultdict(list)
    pairs = {(row["model"], row["seed"], row["arm"]): row for row in rows
             if row["group"] == "timing" and row["status"] == "completed"}
    detection, fault_table, timings, replay = [], [], [], []
    for row in rows:
        grouped[row["group"], row["model"], row["arm"]].append(row)
        if row["group"] == "replay":
            diagnostic = row.get("diagnostic") or {}
            location = diagnostic.get("localization", {}).get("first_failing_step")
            expected = row.get("injection_step")
            ranked = (diagnostic.get("root_cause") or {}).get("ranked_samples", [])
            affected = row.get("injected_sample_ids", ())
            replay.append({
                "id": row["id"], "model": row["model"], "arm": row["arm"], "fault": row["fault"],
                "status": diagnostic.get("localization_status", row["status"]), "expected_step": expected,
                "localized_step": location, "error_steps": abs(location - expected) if location and expected else None,
                "top_sample": ranked[0]["sample_id"] if ranked else None, **diagnostic.get("replay_performance", {}),
                "sample_top1_hit": ranked[0]["sample_id"] in affected if ranked and affected else None,
                "sample_top3_hit": any(sample["sample_id"] in affected for sample in ranked[:3]) if ranked and affected else None,
                "reported_layers": ", ".join(layer["layer_name"] for layer in
                                            (diagnostic.get("root_cause") or {}).get("problematic_layers", ())),
            })
    for detector in DETECTORS:
        subset = [row for row in rows if row["group"] == "detection" and row["arm"] == detector]
        for level in ("stop", "warning"):
            detection.append({"detector": detector, "level": level, **detection_summary(subset, level),
                              "skipped": sum(row["status"] == "skipped" for row in subset)})
            for fault in FAULTS:
                fault_table.append({"detector": detector, "level": level, "fault": fault,
                                    **detection_summary([row for row in subset if row["fault"] == fault], level)})
    for (group, model, arm), trials in grouped.items():
        if group != "timing":
            continue
        complete = [row for row in trials if row["status"] == "completed"]
        timing = {"model": model, "arm": arm, "completed": len(complete)}
        for key in ("loop_seconds", "flushed_seconds", "samples_per_second", "metric_seconds", "detector_seconds",
                    "rss_peak_sampled_bytes", "gpu_peak_allocated_bytes"):
            for stat, value in distribution([row[key] for row in complete if row[key] is not None]).items():
                timing[f"{key}_{stat}"] = value
        for key in ("capture_seconds", "transfer_seconds", "serialization_seconds", "integrity_seconds", "persistence_seconds"):
            values = [row["runtime"]["checkpoint_writes"][key] for row in complete
                      if key in row["runtime"].get("checkpoint_writes", {})]
            timing[key] = median(values) if values else None
        for key in ("checkpoint_blocking_seconds", "logging_seconds", "diagnosis_seconds"):
            values = [row["runtime"][key] for row in complete if row["runtime"].get(key) is not None]
            timing[key] = median(values) if values else None
        eager_times = [row["eager_diagnosis_seconds"] for row in complete if row.get("eager_diagnosis_seconds") is not None]
        timing["eager_diagnosis_seconds"] = median(eager_times) if eager_times else None
        storage = [row["runtime"]["checkpoint_storage"]["bytes"] for row in complete if row["runtime"].get("checkpoint_storage")]
        timing["checkpoint_storage_bytes"] = median(storage) if storage else None
        comparable = [row for row in complete if row["fault"] == "clean" and (model, row["seed"], "native") in pairs]
        timing["overhead_pct_median"] = median([
            100 * (row["flushed_seconds"] / pairs[model, row["seed"], "native"]["flushed_seconds"] - 1)
            for row in comparable
        ]) if comparable else None
        frozen_pairs = [row for row in comparable if (model, row["seed"], "frozen_day10") in pairs]
        timing["frozen_speedup_median"] = median([
            pairs[model, row["seed"], "frozen_day10"]["flushed_seconds"] / row["flushed_seconds"]
            for row in frozen_pairs
        ]) if frozen_pairs else None
        timings.append(timing)
    for name, table in (("detection", detection), ("per_fault", fault_table), ("timings", timings), ("replay", replay)):
        write_csv(output / f"{name}.csv", table)
    return {"detection": detection, "timings": timings, "replay": replay}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--profile", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--baseline-tree", type=Path)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    configure_device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        rows = json.loads(args.worker.read_text(encoding="utf-8"))
        for model in dict.fromkeys(row["model"] for row in rows):
            execute({"model": model, "seed": 503, "arm": "native", "steps": 3, "batch_size": 8,
                     "group": "warmup", "id": f"warmup-{model}", "fault": "clean"}, args.device, args.output)
        write_json(args.output / "frozen_worker.json", [execute(row, args.device, args.output) for row in rows])
        return

    jobs = campaign(args.profile)
    write_json(args.output / "environment.json", environment(args.device, {"revision": args.source_revision}))
    write_json(args.output / "manifest.json", {"baseline": BASELINE, "revision": args.source_revision,
                                              "profile": args.profile, "jobs": jobs, "expected_count": len(jobs)})
    frozen_jobs = [row for row in jobs if row["arm"] == "frozen_day10"]
    frozen_path = args.output / "frozen_jobs.json"
    write_json(frozen_path, frozen_jobs)
    frozen = []
    if args.baseline_tree is not None:
        # The worker imports project modules from the frozen tree in a fresh interpreter.
        command = [sys.executable, "-c",
                   "import runpy,sys; runner=sys.argv.pop(1); runpy.run_path(runner,run_name='__main__')",
                   str(Path(__file__).resolve()), "--output", str(args.output.resolve()), "--device", args.device,
                   "--source-revision", BASELINE, "--worker", str(frozen_path.resolve())]
        subprocess.run(command, cwd=args.baseline_tree, check=True)
        frozen = json.loads((args.output / "frozen_worker.json").read_text(encoding="utf-8"))
    else:
        frozen = [dict(row, status="skipped", reason="Frozen baseline tree was not supplied") for row in frozen_jobs]
    frozen_by_id = {row["id"]: row for row in frozen}
    for model in dict.fromkeys(row["model"] for row in jobs):
        warmup = {"model": model, "seed": 503, "arm": "native", "steps": 3, "batch_size": 8,
                  "group": "warmup", "id": f"warmup-{model}", "fault": "clean"}
        result = execute(warmup, args.device, args.output)
        if result["status"] != "completed":
            print(f"{warmup['id']}: {result.get('reason')}", flush=True)
    rows = []
    with (args.output / "raw.jsonl").open("w", encoding="utf-8") as stream:
        for row in jobs:
            result = frozen_by_id[row["id"]] if row["id"] in frozen_by_id else execute(row, args.device, args.output)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            rows.append(result)
            if result["status"] == "error" or len(rows) % 50 == 0:
                print(f"{len(rows)}/{len(jobs)} {row['id']}: {result.get('reason', result['status'])}", flush=True)
    summary = summarize(rows, args.output)
    write_json(args.output / "summary.json", summary)
    from experiments.day12_plots import plot_results

    plot_results(summary, args.output)
    write_json(args.output / "execution.json", {
        "completed": sum(row["status"] == "completed" for row in rows),
        "skipped": [{"id": row["id"], "reason": row["reason"]} for row in rows if row["status"] == "skipped"],
        "errors": [{"id": row["id"], "reason": row["reason"]} for row in rows if row["status"] == "error"],
    })


if __name__ == "__main__":
    main()
