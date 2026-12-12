"""Measure paired training overhead, replay cost, and device correctness."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
from torch import nn

from experiments.day9_benchmark import (
    Case, TrackedCheckpoints, append_record, configure_device, git_source, json_read, make_config,
    make_context, make_plan, now, read_journal, seed_all, write_json,
)
from trainbisect import ReplayBatch, TrainBisect
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.bisect import BisectionEngine
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import ReplayEngine, is_failure
from trainbisect.replay_probe import ReplayProbe


MODES = ("pytorch", "monitor", "v3", "v5")
METHODS = ("sequential", "bisection", "bisection_verified")


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def memory_start(device):
    import psutil

    rss = psutil.Process().memory_info().rss
    if device == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats()
        return rss, torch.cuda.memory_allocated()
    return rss, None


def memory_end(device, rss, gpu):
    import psutil

    return {
        "rss_before_bytes": rss, "rss_after_bytes": psutil.Process().memory_info().rss,
        "gpu_start_allocated_bytes": gpu,
        "gpu_end_allocated_bytes": torch.cuda.memory_allocated() if device == "cuda" else None,
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }


def performance_case(architecture, config, repetition=0):
    seed = config["seeds"][0] + 10_000 + repetition
    return Case(architecture, seed, config["batch_sizes"][0], "clean", "none", None, None, 0, "healthy", [], "v3")


class SynchronizedCheckpoints(TrackedCheckpoints):
    def __init__(self, directory, interval, device):
        super().__init__(directory, interval)
        self.device = device

    def save(self, *args, **kwargs):
        synchronize(self.device)
        started = perf_counter()
        previously = self.save_seconds
        path = super().save(*args, **kwargs)
        synchronize(self.device)
        self.save_seconds = previously + perf_counter() - started
        return path


def timed_training(case, config, plan, mode, steps, directory):
    seed_all(case.seed)
    device = config["device"]
    context = make_context(replace(case, detector=mode) if mode in {"v3", "v5"} else case, config, plan)
    batches = [context.batch_at(step) for step in range(1, steps + 1)]
    use_session = mode in {"v3", "v5"}
    manager = SynchronizedCheckpoints(directory / "checkpoints", config["checkpoint_interval"], device) if use_session else None
    resource = nullcontext()
    if use_session:
        resource = TrainBisect(context.model, context.optimizer, context.loss_fn, detector=context.detector,
                               run_dir=directory, checkpoint_manager=manager, failure_policy=lambda _: False)
    elif mode == "monitor":
        resource = TrainingMonitor(context.model, case.experiment_id, retain_history=False)

    starts = []
    ending_loss = None
    native_stops = 0
    rss, gpu = memory_start(device)
    synchronize(device)
    started = perf_counter()
    with resource as active:
        for step, batch in enumerate(batches, 1):
            synchronize(device)
            step_start = perf_counter()
            if use_session:
                attempt = active.step(batch.inputs, batch.targets, epoch=batch.epoch, sample_ids=batch.sample_ids)
                ending_loss = attempt.metrics.loss
                native_stops += int(any(is_failure(item) for item in attempt.anomalies))
            else:
                if mode == "monitor":
                    active.start_step(step, batch.epoch, batch_id=step, sample_ids=batch.sample_ids)
                context.optimizer.zero_grad(set_to_none=True)
                loss = context.loss_fn(context.model(batch.inputs), batch.targets)
                loss.backward()
                if mode == "monitor":
                    ending_loss = active.collect(loss).loss
                context.optimizer.step()
            synchronize(device)
            starts.append(perf_counter() - step_start)
    synchronize(device)
    elapsed = perf_counter() - started
    if ending_loss is None:
        ending_loss = loss.detach().item()
    return {
        "total_seconds": elapsed, "average_step_seconds": mean(starts), "median_step_seconds": median(starts),
        "samples_per_second": sum(len(batch.targets) for batch in batches) / elapsed,
        "steps": steps, "samples": sum(len(batch.targets) for batch in batches), "final_loss": ending_loss,
        "checkpoint_save_seconds": manager.save_seconds if manager else 0.0,
        "checkpoint_storage_bytes": manager.storage_bytes if manager else 0,
        "would_stop_steps": native_stops, **memory_end(device, rss, gpu),
    }


def pending_ids(config):
    timed = [f"{arch}-r{rep}-{mode}" for arch in config["models"]
             for rep in range(config["performance_repetitions"]) for mode in MODES]
    replay = [f"{arch}-n{length}-p{index}-{method}" for arch in config["models"]
              for length in config["replay_lengths"] for index, _ in enumerate(config["replay_fault_positions"])
              for method in METHODS]
    return {"performance": timed, "replay": replay}


def run_performance(output, config, data_root, *, dataset):
    output = Path(output)
    path = output / "performance_raw.jsonl"
    rows = read_journal(path)
    present = {row["experiment_id"] for row in rows}
    work = output / "work"
    work.mkdir(exist_ok=True)
    for architecture in config["models"]:
        for repetition in range(config["performance_repetitions"]):
            case = performance_case(architecture, config, repetition)
            modes = MODES[repetition % len(MODES):] + MODES[:repetition % len(MODES)]
            plan = make_plan(case, config, data_root, dataset=dataset) if dataset is not None else None
            for mode in modes:
                experiment_id = f"{architecture}-r{repetition}-{mode}"
                if experiment_id in present:
                    continue
                started = now()
                if plan is None:
                    result = {"status": "skipped", "reason": "MNIST unavailable"}
                else:
                    try:
                        with TemporaryDirectory(prefix="warmup-", dir=work.resolve()) as warmup:
                            timed_training(case, config, plan, mode, config["performance_warmup_steps"], Path(warmup))
                        with TemporaryDirectory(prefix="timed-", dir=work.resolve()) as timed:
                            result = timed_training(case, config, plan, mode, config["performance_steps"], Path(timed))
                        result["status"] = "completed"
                    except Exception as error:
                        result = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
                row = {"experiment_id": experiment_id, "architecture": architecture, "mode": mode,
                       "repetition": repetition, "seed": case.seed, "batch_size": case.batch_size,
                       "device": config["device"], "started_at": started, "finished_at": now(), **result}
                append_record(path, row)
                rows.append(row)
    return rows


def replay_measurement(method, case, config, plan, checkpoint_dir, steps):
    seed_all(case.seed)
    trace = {"replayed_attempts": 0}
    checkpoints = TrackedCheckpoints(checkpoint_dir, config["checkpoint_interval"])

    def context_factory():
        return make_context(case, config, plan, trace=trace)

    engine = ReplayEngine(checkpoints, context_factory, max_replayed_steps=max(config["replay_budget"], steps * 8),
                          failure_policy=lambda item: item.anomaly_type == "non_finite_loss")
    probe = ReplayProbe(engine)
    device = config["device"]
    rss, gpu = memory_start(device)
    synchronize(device)
    started = perf_counter()
    anchor = None
    if method == "sequential":
        anchor = engine.replay_to(steps, from_initial=True)
        boundary, queries = anchor.first_anomaly, 1
    else:
        search = BisectionEngine(probe).bisect(0, steps)
        boundary, queries = search.first_failing_step, search.replay_count
        if method == "bisection_verified":
            anchor = engine.replay_to(steps, from_initial=True)
            queries += 1
            if anchor.first_anomaly != boundary:
                boundary = None
    synchronize(device)
    elapsed = perf_counter() - started
    return {
        "status": "completed", "boundary": boundary, "injected_step": case.injection_step,
        "boundary_correct": boundary == case.injection_step, "queries": queries,
        "replayed_attempts": trace["replayed_attempts"], "checkpoint_restores": len(checkpoints.restored),
        "distinct_checkpoints": len(set(checkpoints.restored)), "checkpoint_storage_bytes": checkpoints.storage_bytes,
        "wall_seconds": elapsed, **memory_end(device, rss, gpu),
    }


def run_replay(output, config, data_root, *, dataset):
    output = Path(output)
    path = output / "replay_raw.jsonl"
    rows = read_journal(path)
    present = {row["experiment_id"] for row in rows}
    work = output / "work"
    work.mkdir(exist_ok=True)
    for architecture in config["models"]:
        for length in config["replay_lengths"]:
            for index, position in enumerate(config["replay_fault_positions"]):
                pending = [name for name in METHODS if f"{architecture}-n{length}-p{index}-{name}" not in present]
                if not pending:
                    continue
                base = performance_case(architecture, config, index)
                step = min(length, max(2, round(length * position)))
                case = replace(base, fault="nan_loss", injection_step=step, expected_policy="stop", duration=1)
                with TemporaryDirectory(prefix="replay-", dir=work.resolve()) as temporary:
                    directory = Path(temporary)
                    setup_error = None
                    started = now()
                    if dataset is not None:
                        try:
                            plan = make_plan(case, config, data_root, dataset=dataset)
                            seed_all(case.seed)
                            context = make_context(case, config, plan)
                            with TrainBisect(context.model, context.optimizer, context.loss_fn, detector=context.detector,
                                             run_dir=directory, run_id=context.run_id,
                                             checkpoint_interval=config["checkpoint_interval"],
                                             failure_policy=lambda _: False) as live:
                                for healthy_step in range(1, step):
                                    context.adapter.before_step(healthy_step, context.optimizer)
                                    batch = context.batch_at(healthy_step)
                                    live.step(batch.inputs, batch.targets, epoch=batch.epoch, sample_ids=batch.sample_ids)
                        except Exception as error:
                            setup_error = f"{type(error).__name__}: {error}"
                    for method in pending:
                        if dataset is None:
                            result = {"status": "skipped", "reason": "MNIST unavailable"}
                        elif setup_error:
                            result = {"status": "error", "reason": setup_error}
                        else:
                            try:
                                result = replay_measurement(method, case, config, plan, directory / "checkpoints", length)
                            except Exception as error:
                                result = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
                        row = {"experiment_id": f"{architecture}-n{length}-p{index}-{method}",
                               "architecture": architecture, "device": config["device"], "method": method,
                               "seed": case.seed, "length": length, "fault_position": position,
                               "started_at": started, "finished_at": now(), **result}
                        append_record(path, row)
                        rows.append(row)
    return rows


def aggregate_performance(records):
    totals = defaultdict(list)
    baseline = {}
    for row in records:
        if row["status"] == "completed":
            totals[row["architecture"], row["mode"]].append(row)
            if row["mode"] == "pytorch":
                baseline[row["architecture"], row["repetition"]] = row["total_seconds"]
    result = []
    for (architecture, mode), rows in sorted(totals.items()):
        overhead = [(row["total_seconds"] / baseline[architecture, row["repetition"]] - 1) * 100
                    for row in rows if (architecture, row["repetition"]) in baseline]
        fields = ("total_seconds", "average_step_seconds", "median_step_seconds", "samples_per_second",
                  "checkpoint_save_seconds", "checkpoint_storage_bytes", "rss_after_bytes",
                  "gpu_end_allocated_bytes", "gpu_peak_allocated_bytes")
        aggregate = {field: median([row[field] for row in rows if row[field] is not None])
                     if any(row[field] is not None for row in rows) else None for field in fields}
        result.append({"architecture": architecture, "mode": mode, "repetitions": len(rows),
                       "paired_overhead_percent": median(overhead) if overhead else None,
                       "min_overhead_percent": min(overhead, default=None),
                       "max_overhead_percent": max(overhead, default=None),
                       "would_stop_steps": sum(row["would_stop_steps"] for row in rows), **aggregate})
    return result


def verify_device(output, device):
    """Exercise checkpoint restore against a replay with stochastic GPU or CPU forward passes."""
    output = Path(output)
    seed_all(731)
    device = str(device)
    model = nn.Sequential(nn.Linear(3, 4), nn.Dropout(0.25), nn.Linear(4, 1)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.025, momentum=0.9)
    loss = nn.MSELoss()
    inputs = torch.arange(12, dtype=torch.float32, device=device).reshape(4, 3) / 12

    def batch_at(step):
        targets = torch.ones(4, 1, device=device)
        if step == 4:
            targets[0, 0] = float("nan")
        return ReplayBatch(inputs, targets, [10, 11, 12, 13])

    rng_get = torch.cuda.get_rng_state if device == "cuda" else torch.get_rng_state
    sampled = {}
    with TemporaryDirectory(prefix="device-", dir=(output / "work").resolve()) as temporary:
        directory = Path(temporary)
        manager = TrackedCheckpoints(directory / "checkpoints", 2)
        with TrainBisect(model, optimizer, loss, run_dir=directory, replay_batch=batch_at,
                         checkpoint_manager=manager) as session:
            for step in range(1, 4):
                batch = batch_at(step)
                completed = session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids)
                if completed.should_stop:
                    raise RuntimeError(f"Unexpected stopping signal in device verification at step {step}")
            weights = deepcopy(model.state_dict())
            momentum = [state["momentum_buffer"].detach().clone() for state in optimizer.state.values()]
            captured = rng_get().clone()
            batch = batch_at(4)
            attempt = session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids)
            sampled["on_requested_device"] = model[0].weight.device.type == device
            sampled["metrics_collected"] = any(value.gradient_norm is not None for value in completed.metrics.parameters.values())
            sampled["verified_boundary"] = attempt.report is not None and (
                attempt.report.localization_status == "verified"
                and attempt.report.localization.first_failing_step == 4
            )
            sampled["training_weights_isolated"] = all(torch.equal(value, model.state_dict()[key]) for key, value in weights.items())
            sampled["optimizer_isolated"] = len(momentum) == len(optimizer.state) and all(
                torch.equal(old, new["momentum_buffer"]) for old, new in zip(momentum, optimizer.state.values())
            )
            saved_rng = rng_get().clone()
            sampled["live_rng_advanced_for_dropout"] = not torch.equal(captured, saved_rng)
            # Restore into separate objects and explicitly compare the next device draw.
            restored = deepcopy(model)
            restored_opt = torch.optim.SGD(restored.parameters(), lr=0.025, momentum=0.9)
            restored_detector = AnomalyDetector(session.detector.config)
            path = manager.nearest_checkpoint(2)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            rng_key = "cuda_rng_state" if device == "cuda" else "torch_rng_state"
            sampled["checkpoint_contains_device_rng"] = rng_key in saved
            restored_step, _ = manager.restore(path, restored, restored_opt, restored_detector)
            first = torch.rand(7, device=device)
            manager.restore(path, restored, restored_opt, restored_detector)
            second = torch.rand(7, device=device)
            sampled["device_rng_restored"] = torch.equal(first, second)
            sampled["checkpoint_restored_step"] = restored_step == 2
            sampled["restored_optimizer_device"] = bool(restored_opt.state) and all(
                group["momentum_buffer"].device.type == device for group in restored_opt.state.values()
            )
    result = {"device": device, "executed_at": now(), "verified": all(sampled.values()), "checks": sampled}
    write_json(output / "cuda_verification.json", result)
    return result


def main():
    from torchvision.datasets import MNIST

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    config = json_read(args.output / "benchmark_config.json")
    configure_device(config["device"])
    if json_read(args.output / "environment.json")["source"] != git_source():
        raise ValueError("Benchmark source revision changed")
    dataset = MNIST(args.data, train=True)
    run_performance(args.output, config, args.data, dataset=dataset)
    run_replay(args.output, config, args.data, dataset=dataset)
    verify_device(args.output, config["device"])


if __name__ == "__main__":
    main()
