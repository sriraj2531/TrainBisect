"""Matched timing, detection, and replay runs against pinned source trees."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
from dataclasses import replace
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median, stdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
import traceback

import psutil
import torch
from torch import nn

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, digit_detector, load_digits
from experiments.data_faults import DataFault, FaultAdapter
from experiments.day9_benchmark import GradientScale, architecture, configure_device, environment, seed_all, write_json
from trainbisect import AdaptiveCheckpointConfig, MonitoringConfig, RunLogConfig, TrainBisect
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import ReplayContext, is_failure, observe_batch


REVISIONS = {"day10": "3dbde12165be7c17292fae6add45129dd5864d6c",
             "day12": "5a05e5778c3e3a594d38e4f77a3cfa560fcf959f"}
MAIN = ("native", "day10", "day12", "runtime", "refined", "combined")
ABLATIONS = ("adaptive_monitor", "batched", "checkpoint", "logging", "legacy_warnings")
FAULTS = ("clean", "schedule", "inf_gradient", "nan_loss", "explosion", "collapse", "gradual",
          "transient_collapse", "transient_spike", "corrupt_input", "activation_shift", "label", "lr_jump", "multiple")
SEEDS = {"pilot": (901,), "development": (719, 727), "full": (811, 821, 829, 853)}
REPLAY_FAULTS = ("inf_gradient", "nan_loss", "corrupt_input")


def campaign(profile):
    seeds = SEEDS[profile]
    timing_models = ("mlp",) if profile == "pilot" else ("mlp", "cnn", "resnet18")
    if profile == "full":
        timing_models += ("resnet50", "transformer")
    light = {"mlp", "cnn"}
    rows = []

    def add(group, model, index, seed, arms, faults, steps, strategy="binary"):
        for arm in arms:
            for fault in faults:
                identity = f"{group}-{model}-{seed}-{arm}-{fault}-{strategy}"
                rows.append(dict(id=identity, group=group, model=model, seed=seed, arm=arm, fault=fault, steps=steps,
                                 batch_size=8 if index % 2 == 0 else 16, optimizer="sgd" if index % 2 == 0 else "adamw",
                                 strategy=strategy))

    for index, seed in enumerate(seeds):
        for model in timing_models:
            arms = MAIN + ABLATIONS if model in light else MAIN
            shift = index % len(arms)
            add("timing", model, index, seed, arms[shift:] + arms[:shift], ("clean",), 24)
            if model in light:
                add("monitor", model, index, seed, ("native", "day12", "runtime", "combined"), ("clean",), 24)
        for model in (("mlp",) if profile == "pilot" else ("mlp", "cnn")):
            add("detection", model, index, seed, MAIN[1:], FAULTS, 25)
            for strategy in ("binary", "sequential", "auto"):
                add("replay", model, index, seed, ("day12", "combined"), REPLAY_FAULTS, 25, strategy)
    if profile == "full":
        add("memory", "cnn", 0, 887, ("native", "day12", "runtime", "combined"), ("clean",), 320)
    return rows


class Probe(nn.Module):
    def __init__(self, row, start):
        super().__init__()
        self.kind = row["fault"]
        self.start = start
        self.step = 0

    def forward(self, logits):
        offset = self.step - self.start
        if offset == 0:
            if self.kind in {"inf_gradient", "multiple"}:
                return GradientScale.apply(logits, math.inf)
            if self.kind == "explosion":
                return GradientScale.apply(logits, 10_000.0)
            if self.kind == "transient_collapse":
                return GradientScale.apply(logits, 1e-10)
            if self.kind == "activation_shift":
                return logits + nn.functional.one_hot(torch.zeros_like(logits[:, 0], dtype=torch.long), 10) * 12
        if self.kind == "collapse" and 0 <= offset <= 5:
            return GradientScale.apply(logits, 1e-10)
        if self.kind == "gradual" and 0 <= offset <= 7:
            return GradientScale.apply(logits, 10.0 ** (-min(10, 2 * (offset + 1))))
        return logits


class PerturbedLoss(nn.CrossEntropyLoss):
    def __init__(self, probe):
        super().__init__()
        self.probe = probe

    def forward(self, logits, targets):
        loss = super().forward(logits, targets)
        if self.probe.step == self.probe.start:
            return loss * (math.nan if self.probe.kind == "nan_loss" else 5.0)
        return loss


class Workload:
    def __init__(self, plan, row, probe, base_lr, device):
        self.probe, self.base_lr, self.device = probe, base_lr, device
        self.scheduler_driven = row.get("scheduler", False)
        fault, start = probe.kind, probe.start
        schedule = ()
        if fault in {"label", "multiple"}:
            schedule = (DataFault("label", start + (6 if fault == "multiple" else 0), count=3),)
        if fault == "corrupt_input":
            schedule = (DataFault("abnormal", start, count=1, severity=8.0),)
        self.faults = FaultAdapter(plan, schedule, seed=row["seed"] + 913)

    def before_step(self, step, optimizer):
        self.probe.step = step
        if self.scheduler_driven:
            return
        multiplier = 1.0
        if self.probe.kind == "schedule":
            if step <= 2:
                multiplier = (0.03, 0.4)[step - 1]
            elif step >= 12:
                multiplier = 1.7 if step < 18 else 0.6
        if self.probe.kind == "lr_jump" and step == self.probe.start:
            multiplier = 12.0
        for group in optimizer.param_groups:
            group["lr"] = self.base_lr * multiplier

    def batch_at(self, step):
        inputs, targets, ids = self.faults.batch_at(step)
        return inputs.unsqueeze(1).to(self.device), targets.to(self.device), ids


class SmallTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv2d(1, 64, 7, stride=7)
        self.positions = nn.Parameter(torch.zeros(1, 16, 64))
        block = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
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
    model = architecture(name)
    if name == "resnet18":
        model.conv1.stride = (2, 2)
    return model


def configuration(arm):
    config = digit_detector("v3")
    if arm in {"runtime", "combined", "adaptive_monitor", "batched"}:
        options = dict(mode="adaptive", detail_interval=4, escalation_steps=3)
        if arm != "adaptive_monitor":
            options["batch_activation_checks"] = True
        config = replace(config, monitoring=MonitoringConfig(**options))
    if arm in {"refined", "combined"}:
        from trainbisect import V3RefinementConfig

        config = replace(config, adaptive=replace(config.adaptive, target_history_size=128),
                         v3_refinement=V3RefinementConfig(max_learning_rate_jump=8))
    return config


def amp_attempt(context, batch, step, observe):
    state = context.training_state
    scaler = state.scaler
    optimizer = context.optimizer
    device = batch.inputs.device.type
    optimizer.zero_grad(set_to_none=True)
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    with torch.autocast(device, dtype=dtype):
        predictions = context.model(batch.inputs)
        loss = context.loss_fn(predictions, batch.targets)
    reading = float(loss.detach())
    finite = math.isfinite(reading)
    if finite:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    result = observe(reading, gradients_computed=finite, predictions=predictions)
    if not result.should_stop and finite:
        scaler.step(optimizer)
        scaler.update()


def run_trial(row, device, output, *, detector_config=None, session_options=None):
    group, arm, fault = (row[key] for key in ("group", "arm", "fault"))
    model, seed, steps = (row[key] for key in ("model", "seed", "steps"))
    # Start after two complete epochs. Vary phase without exposing timing to the detector.
    start = row.get("injection", 10 + seed % 5) if fault not in {"clean", "schedule"} else steps + 1
    planned = [start, start + 6] if fault == "multiple" else [start] if start <= steps else []
    data = MLPConfig(samples=row["batch_size"] * 4, batch_size=row["batch_size"],
                     epochs=math.ceil(steps / 4), seed=seed)
    plan = MLPBatchPlan(data, *load_digits(data, output))
    config = detector_config if detector_config is not None else configuration(arm)
    seed_all(seed)
    base_lr = 0.002 if row["optimizer"] == "adamw" else 0.05

    def factory():
        probe = Probe(row, start)
        graph = nn.Sequential(make_model(model), probe).to(device)
        optimizer = (torch.optim.AdamW(graph.parameters(), lr=base_lr) if row["optimizer"] == "adamw" else
                     torch.optim.SGD(graph.parameters(), lr=base_lr, momentum=0.8))
        loss = PerturbedLoss(probe) if fault in {"nan_loss", "transient_spike"} else nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.65) if row.get("scheduler") else None
        state = None
        if row.get("amp"):
            from trainbisect import TrainingState

            state = TrainingState(scaler=torch.amp.GradScaler(device, init_scale=16))
        return ReplayContext(graph, optimizer, AnomalyDetector(config), Workload(plan, row, probe, base_lr, device),
                             loss, row["id"], plan.epoch_at, scheduler=scheduler, training_state=state,
                             replay_step=amp_attempt if state is not None else None)

    if row.get("warmup"):
        warm = factory()
        batch = warm.batch_at(1)
        for _ in range(row["warmup"]):
            warm.optimizer.zero_grad(set_to_none=True)
            warm.loss_fn(warm.model(batch.inputs), batch.targets).backward()
            warm.optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()
        del warm
        seed_all(seed)
    context = factory()
    batches = [context.batch_at(step) for step in range(1, steps + 1)]
    stopping = group in {"detection", "replay", "diagnosis"}
    options = {}
    log_options = {}
    if arm != "day10":
        debounce = arm in {"checkpoint", "runtime", "combined"}
        schedule_options = dict(warning_patience=2, warning_interval_floor=8) if debounce else {}
        if arm in {"runtime", "combined", "logging"}:
            log_options["metrics_interval"] = 4
        options = dict(
            adaptive_checkpointing=AdaptiveCheckpointConfig(
                2, 12, prioritize_suspicion=True, **schedule_options),
            checkpoint_async_queue_size=2, max_checkpoints=4, checkpoint_storage_budget_bytes=1024**3,
            diagnostic_mode="localization", measure_runtime=True,
        )
        if debounce:
            options["checkpoint_snapshot_budget_bytes"] = 768 * 1024**2
            options["checkpoint_cache_entries"] = 2
    options.update(checkpoint_interval=8, logging=RunLogConfig(status_interval=steps, **log_options))
    if session_options is not None:
        options = session_options
    if arm == "native":
        resource = nullcontext()
    elif group in {"monitor", "detection"}:
        resource = TrainingMonitor(context.model, context.run_id, retain_history=False,
                                   config=config.monitoring if hasattr(config, "monitoring") else None)
    else:
        resource = TrainBisect(context.model, context.optimizer, context.loss_fn, detector=context.detector,
                               replay_factory=factory, run_dir=output, run_id=context.run_id,
                               scheduler=context.scheduler, training_state=context.training_state,
                               replay_step=context.replay_step,
                               failure_policy=is_failure if stopping else lambda _: False,
                               replay_strategy=row["strategy"], max_replayed_steps=steps * 12, **options)

    cuda = device == "cuda"
    end = begin = None
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
    monitor_stop = Event()
    process = psutil.Process()
    rss_start = process.memory_info().rss
    rss = [rss_start]

    def sample():
        while not monitor_stop.wait(0.005):
            rss[0] = max(rss[0], process.memory_info().rss)

    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    events, stops = [], []
    rss_by_step = []
    suspicion, transitions = [], []
    previous_tier = None
    elapsed_injection = None
    started = perf_counter()
    if begin is not None:
        begin.record()
    try:
        with resource as active:
            loop_started = perf_counter()
            for step, batch in enumerate(batches, 1):
                context.adapter.before_step(step, context.optimizer)
                observation = None
                if step in planned:
                    elapsed_injection = perf_counter()
                if arm == "native":
                    context.optimizer.zero_grad(set_to_none=True)
                    context.loss_fn(context.model(batch.inputs), batch.targets).backward()
                    context.optimizer.step()
                    if context.scheduler is not None:
                        context.scheduler.step()
                    reports = []
                elif group in {"monitor", "detection"}:
                    context.optimizer.zero_grad(set_to_none=True)
                    observation = observe_batch(batch, step, context.model, context.loss_fn, context.detector,
                                                active, optimizer=context.optimizer)
                    reports = observation.anomalies
                    if not stopping or not any(map(is_failure, reports)):
                        context.optimizer.step()
                        if context.scheduler is not None:
                            context.scheduler.step()
                elif context.replay_step is not None:
                    with active.observe_step(batch.inputs, batch.targets, sample_ids=batch.sample_ids,
                                             epoch=batch.epoch) as observe:
                        context.replay_step(context, batch, step, observe)
                    observation = observe.observation
                    reports = observation.anomalies
                else:
                    reports = active.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids,
                                          epoch=batch.epoch).anomalies
                if observation is not None:
                    signals = getattr(observation, "suspicious_signals", None)
                    if signals is None:
                        signals = tuple(sorted({event.anomaly_type for event in reports if event.severity == "warning"}))
                    if signals:
                        suspicion.append([step, list(signals)])
                    tier = getattr(observation.metrics, "monitoring_tier", None)
                    if tier is not None and tier != previous_tier:
                        transitions.append({"step": step, "from": previous_tier, "to": tier})
                        previous_tier = tier
                if reports:
                    delay = (perf_counter() - elapsed_injection) * 1000 if elapsed_injection is not None else None
                    events.extend(dict(event.to_dict(), observed_step=step, delay_ms=delay) for event in reports)
                    if any(map(is_failure, reports)):
                        stops.append(step)
                        if stopping:
                            break
                if group == "memory" and step % 32 == 0:
                    rss_by_step.append([step, process.memory_info().rss,
                                        torch.cuda.memory_allocated() if cuda else None])
            if end is not None:
                end.record()
                end.synchronize()
            loop_seconds = perf_counter() - started
        if cuda:
            torch.cuda.synchronize()
        wall_seconds = perf_counter() - started
    finally:
        monitor_stop.set()
        sampler.join()
    runtime = resource.runtime_statistics() if isinstance(resource, TrainBisect) and arm != "day10" else {}
    if arm == "day10" and isinstance(resource, TrainBisect):
        runtime["checkpoint_storage"] = resource.checkpoints.storage_statistics()
    if isinstance(resource, TrainBisect):
        status = json.loads((output / "status.json").read_text(encoding="utf-8"))
        if status["checkpoint_errors"]:
            raise RuntimeError(f"Checkpoint errors: {status['checkpoint_errors']}")
        transitions = status.get("tier_events", [])
    report = resource.report if group in {"replay", "diagnosis"} else None
    fingerprint = None
    if fault == "clean":
        digest = sha256()
        for tensor in context.model.state_dict().values():
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        fingerprint = digest.hexdigest()
    return {
        **row, "status": "completed", "attempts": step, "planned": planned, "events": events, "stops": stops,
        "wall_seconds": wall_seconds, "loop_seconds": loop_seconds, "runtime": runtime,
        "init_seconds": loop_started - started, "steady_seconds": started + loop_seconds - loop_started,
        "shutdown_seconds": wall_seconds - loop_seconds,
        "cuda_event_seconds": begin.elapsed_time(end) / 1000 if begin is not None else None,
        "rss_peak_bytes": max(rss[0], process.memory_info().rss), "rss_start_bytes": rss_start,
        "cuda_peak_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "fingerprint": fingerprint, "replay": report.to_dict() if report is not None else None,
        "rss_by_step": rss_by_step or None,
        "suspicious": suspicion, "tier_events": transitions,
    }


def write_csv(path, rows):
    if rows:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def distribution(values):
    return {"median": median(values), "min": min(values), "max": max(values),
            "stdev": stdev(values) if len(values) > 1 else 0.0, "n": len(values)} if values else None


def detection_records(rows):
    records = []
    for row in rows:
        if row["group"] != "detection":
            continue
        ident = {key: row[key] for key in ("id", "arm", "model", "seed", "fault")}
        stops = row["stops"]
        # Compare global attempt indices. Give progressive and persistent faults a bounded reaction window.
        planned = row["planned"]
        remaining = set(stops)
        for start in planned:
            window = 7 if row["fault"] == "gradual" else 5 if row["fault"] == "collapse" else 0
            matched = min((step for step in remaining if start <= step <= start + window), default=None)
            if matched is not None:
                remaining.remove(matched)
            event = next((event for event in row["events"] if event["observed_step"] == matched
                          and event["severity"] in {"error", "critical"}), None)
            records.append(dict(**ident, injection=start, executed=int(start <= row["attempts"]),
                                latency_steps=matched - start if matched is not None else None,
                                latency_ms=event["delay_ms"] if event else None,
                                tp=int(matched is not None), fn=int(matched is None), fp=0,
                                clean_warning=0, clean_stop=0))
        records.extend(dict(**ident, injection=None, executed=None, latency_steps=None, latency_ms=None,
                            tp=0, fn=0, fp=1, clean_warning=0, clean_stop=0) for _ in remaining if planned)
        if not planned:
            records.append(dict(**ident, injection=None, executed=None, latency_steps=None, latency_ms=None,
                                tp=0, fn=0, fp=int(bool(stops)), clean_stop=int(bool(stops)),
                                clean_warning=int(any(event["severity"] == "warning" for event in row["events"]))))
    return records


def summarize(rows, output):
    good = [row for row in rows if row["status"] == "completed"]
    records = detection_records(good)
    scores = []
    for arm in MAIN[1:]:
        selected = [row for row in records if row["arm"] == arm]
        for fault in ("all", *FAULTS):
            items = [row for row in selected if fault == "all" or row["fault"] == fault]
            tp, fp, fn, warnings, false_stops = (sum(row[key] for row in items)
                                                 for key in ("tp", "fp", "fn", "clean_warning", "clean_stop"))
            scores.append(dict(arm=arm, fault=fault, tp=tp, fp=fp, fn=fn, false_stops=false_stops,
                               clean_warning_runs=warnings, clean_runs=sum(row["fault"] in {"clean", "schedule"}
                                                                        for row in items),
                               unexecuted=sum(row["executed"] == 0 for row in items),
                               recall=tp / (tp + fn) if tp + fn else None,
                               precision=tp / (tp + fp) if tp + fp else None,
                               f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
                               latency_steps_median=median(values) if (values := [
                                   row["latency_steps"] for row in items if row["latency_steps"] is not None]) else None,
                               latency_ms_median=median(values) if (values := [
                                   row["latency_ms"] for row in items if row["latency_ms"] is not None]) else None))
    lookup = {(row["group"], row["model"], row["seed"]): row for row in good if row["arm"] == "native"}
    matched, timing = [], []
    bins = defaultdict(list)
    for row in good:
        key = (row["group"], row["model"], row["seed"])
        base = lookup.get(key)
        if base is None:
            continue
        storage = row["runtime"].get("checkpoint_storage", {})
        fields = {key: row[key] for key in ("group", "arm", "model", "seed", "optimizer", "batch_size", "wall_seconds",
                                            "loop_seconds", "cuda_event_seconds", "rss_peak_bytes", "cuda_peak_bytes")}
        item = dict(**fields, overhead_percent=(row["wall_seconds"] / base["wall_seconds"] - 1) * 100,
                    state_equal=int(row["fingerprint"] == base["fingerprint"]),
                    checkpoint_blocking_seconds=row["runtime"].get("checkpoint_blocking_seconds"),
                    checkpoint_writes=row["runtime"].get("checkpoint_writes", {}).get("writes"),
                    checkpoint_storage_bytes=storage.get("bytes"))
        matched.append(item)
        bins[(row["group"], row["model"], row["arm"])].append(item)
    for (group, model, arm), items in bins.items():
        spread = distribution([row["overhead_percent"] for row in items])
        checkpoint = [row["checkpoint_blocking_seconds"] for row in items if row["checkpoint_blocking_seconds"] is not None]
        timing.append(dict(group=group, model=model, arm=arm, **spread,
                           wall_seconds_median=median(row["wall_seconds"] for row in items),
                           rss_peak_bytes_max=max(row["rss_peak_bytes"] for row in items),
                           checkpoint_blocking_seconds_median=median(checkpoint) if checkpoint else None,
                           parity=sum(row["state_equal"] for row in items)))
    replay = []
    for row in good:
        if row["group"] != "replay":
            continue
        report = row["replay"] or {}
        result = row["runtime"].get("replay") or {}
        actual = report.get("localization", {}).get("first_failing_step")
        replay.append({key: row[key] for key in ("arm", "model", "seed", "strategy", "fault")} | {
            "expected": row["planned"][0], "actual": actual, "exact": int(actual == row["planned"][0]),
            "replay_ms": result.get("localization_duration_ms"),
            "diagnosis_seconds": row["runtime"].get("diagnosis_seconds"),
        })
    for name, table in (("detection", scores), ("per_injection", records), ("timings", timing),
                        ("matched", matched), ("replay", replay)):
        write_csv(output / f"{name}.csv", table)
    memory = [{"arm": row["arm"], "step": step, "rss_bytes": rss, "cuda_allocated_bytes": allocated}
              for row in good if row["group"] == "memory" for step, rss, allocated in row["rss_by_step"]]
    write_csv(output / "memory.csv", memory)
    summary = dict(planned=len(rows), completed=len(good), errors=len(rows) - len(good),
                   detection=[row for row in scores if row["fault"] == "all"], timings=timing,
                   exact_replay=sum(row["exact"] for row in replay), replay_runs=len(replay),
                   state_parity=sum(row["state_equal"] for row in matched), timing_runs=len(matched))
    write_json(output / "summary.json", summary)
    return summary


def execute(rows, output, device):
    with output.open("w", encoding="utf-8") as stream, TemporaryDirectory() as scratch:
        for index, row in enumerate(rows):
            try:
                run_dir = Path(scratch) / str(index)
                result = run_trial(row, device, run_dir)
            except Exception:
                result = {**row, "status": "error", "error": traceback.format_exc()}
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--profile", choices=tuple(SEEDS), default="pilot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--day10", type=Path)
    parser.add_argument("--day12", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    configure_device(args.device)
    if args.worker:
        execute(json.loads(args.worker.read_text(encoding="utf-8")), args.output, args.device)
        return
    if not all((args.day10, args.day12, args.revision)):
        parser.error("--day10, --day12 and --revision are required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = campaign(args.profile)
    write_json(output / "manifest.json", {"profile": args.profile, "source": REVISIONS | {"candidate": args.revision},
                                         "roster": rows})
    write_json(output / "environment.json", environment(args.device, REVISIONS | {"candidate": args.revision}))
    results = []
    script = str(Path(__file__).resolve())
    launch = "import runpy,sys; path=sys.argv.pop(1); runpy.run_path(path,run_name='__main__')"
    with TemporaryDirectory() as scratch:
        for name, tree in (("day10", args.day10), ("day12", args.day12), ("candidate", Path.cwd())):
            subset = [row for row in rows if (row["arm"] if row["arm"] in REVISIONS else "candidate") == name]
            jobs, raw = (Path(scratch) / f"{name}.{suffix}" for suffix in ("json", "jsonl"))
            write_json(jobs, subset)
            subprocess.run([sys.executable, "-c", launch, script, "--worker", str(jobs), "--output", str(raw),
                            "--device", args.device], cwd=tree.resolve(), check=True)
            results.extend(json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines())
    by_id = {row["id"]: row for row in results}
    if len(results) != len(rows) or set(by_id) != {row["id"] for row in rows}:
        raise RuntimeError("Benchmark results do not match the planned roster")
    results = [by_id[row["id"]] for row in rows]
    with (output / "raw.jsonl.gz").open("wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as stream:
        for row in results:
            stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
    summary = summarize(results, output)
    print({key: summary[key] for key in ("planned", "completed", "errors", "exact_replay", "replay_runs", "state_parity", "timing_runs")})
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
