"""Profile the frozen Day 9 implementation on its paired MNIST workloads."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import csv
from functools import wraps
import gzip
from pathlib import Path
import json
import math
import shutil
import statistics
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

if __package__:
    from .day10_source import DAY9_BASELINE, activated_source, file_sha256
else:
    from day10_source import DAY9_BASELINE, activated_source, file_sha256

MODES = ("pytorch", "activation_hooks", "monitor", "observer_v3", "frozen_v3")
ARCHITECTURES = ("mlp", "cnn", "resnet18")
REDUCTIONS = frozenset("linalg_vector_norm std_mean aminmax any all max min amin amax sum mean".split())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_steps(seconds):
    ordered = sorted(seconds)
    return {
        "mean_step_ms": statistics.mean(ordered) * 1000,
        "median_step_ms": statistics.median(ordered) * 1000,
        "stdev_step_ms": statistics.pstdev(ordered) * 1000,
        "p95_step_ms": ordered[math.ceil(len(ordered) * 0.95) - 1] * 1000,
    }


def torch_range(name):
    from torch.profiler import record_function

    return record_function("day10::" + name)


def scoped(original, name):
    @wraps(original)
    def wrapped(*args, **kwargs):
        label = name(*args, **kwargs) if callable(name) else name
        with torch_range(label):
            return original(*args, **kwargs)

    return wrapped


class ProfiledStream:
    def __init__(self, stream):
        self.stream = stream

    def write(self, value):
        with torch_range("logs.write"):
            return self.stream.write(value)

    def flush(self):
        with torch_range("logs.flush"):
            return self.stream.flush()


@contextmanager
def component_ranges(context):
    """Add ranges around frozen functions for profiler runs only."""
    import torch
    from trainbisect import TrainBisect, monitor, replay, schemas, session
    from trainbisect.anomaly_detector import AnomalyDetector

    weights = {id(parameter) for parameter in context.model.parameters()}

    def norm_label(value):
        return "weights.norm_and_flags" if id(value) in weights else "gradients.norm_and_flags"

    methods = (
        (context.model, "forward", "forward"),
        (context.loss_fn, "forward", "loss"),
        (torch.Tensor, "backward", "backward"),
        (context.optimizer, "step", "optimizer.update"),
        (context.optimizer, "zero_grad", "optimizer.zero_grad"),
        (monitor.TrainingMonitor, "attach", "hooks.register"),
        (monitor.TrainingMonitor, "_capture_activation", "hooks.forward"),
        (monitor.TrainingMonitor, "collect", "monitor.collect"),
        (monitor, "_activation_stats", "activations.stats"),
        (monitor, "tensor_norm_and_flags", norm_label),
        (replay, "summarize_inputs", "signals.inputs"),
        (replay, "summarize_sample_losses", "signals.sample_loss"),
        (AnomalyDetector, "detect", "detector"),
        (session, "observe_batch", "observe_batch"),
        (schemas.TrainingMetrics, "to_dict", "logs.metrics_to_dict"),
        (schemas.AnomalyReport, "to_dict", "logs.anomaly_to_dict"),
        (TrainBisect, "_write_status", "status"),
        (TrainBisect, "_save_checkpoint", "checkpoint"),
    )
    if hasattr(monitor, "tensor_norms"):
        methods += (
            (monitor, "tensor_norms", "parameters.batched_norms"),
            (monitor, "activation_reading", "activations.fast_stats"),
            (monitor, "resolve_activations", "activations.transfer"),
        )
    with ExitStack() as stack:
        for obj, attr, label in methods:
            stack.enter_context(patch.object(obj, attr, scoped(getattr(obj, attr), label)))
        stack.enter_context(patch.object(session, "json", SimpleNamespace(dumps=scoped(json.dumps, "logs.json_dumps"))))
        yield


def sync(device):
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def run_training(context, config, batches, mode, directory, *, instrument=False, timed=False, log_config=None):
    from experiments.day9_performance import SynchronizedCheckpoints
    from trainbisect import TrainBisect, replay, session
    from trainbisect.monitor import TrainingMonitor

    device = config["device"]
    run_id = context.run_id
    manager = None
    resource = nullcontext()
    if mode == "frozen_v3":
        manager = SynchronizedCheckpoints(directory / "checkpoints", config["checkpoint_interval"], device)
        log_options = {"logging": log_config} if log_config is not None else {}
        resource = TrainBisect(context.model, context.optimizer, context.loss_fn, detector=context.detector,
                               run_dir=directory, run_id=run_id, checkpoint_manager=manager,
                               failure_policy=lambda _: False, **log_options)
    elif mode != "pytorch":
        resource = TrainingMonitor(context.model, run_id, retain_history=False)

    latencies = []
    would_stop = 0
    losses = []
    step_range = torch_range if instrument else lambda _: nullcontext()
    if timed:
        sync(device)
    start = perf_counter()
    with resource as active:
        if mode == "frozen_v3" and instrument:
            active._metrics = ProfiledStream(active._metrics)
            active._events = ProfiledStream(active._events)
        for step, batch in enumerate(batches, 1):
            if timed:
                sync(device)
                start_step = perf_counter()
            with step_range("training_step"):
                if mode == "frozen_v3":
                    attempt = active.step(batch.inputs, batch.targets, epoch=batch.epoch, sample_ids=batch.sample_ids)
                    losses.append(attempt.metrics.loss)
                    would_stop += int(any(replay.is_failure(event) for event in attempt.anomalies))
                else:
                    context.optimizer.zero_grad(set_to_none=True)
                    if mode == "observer_v3":
                        observation = session.observe_batch(
                            batch, step, context.model, context.loss_fn, context.detector, active,
                            optimizer=context.optimizer,
                        )
                        losses.append(observation.metrics.loss)
                        would_stop += int(any(replay.is_failure(event) for event in observation.anomalies))
                    else:
                        if active is not None:
                            active.start_step(step, batch.epoch, batch_id=step, sample_ids=batch.sample_ids)
                        loss = context.loss_fn(context.model(batch.inputs), batch.targets)
                        loss.backward()
                        if mode == "monitor":
                            losses.append(active.collect(loss).loss)
                        elif active is not None:
                            active.cancel_step()
                        if mode != "monitor":
                            losses.append(loss.detach())
                    context.optimizer.step()
            if timed:
                sync(device)
                latencies.append(perf_counter() - start_step)
    if timed or instrument:
        with step_range("profile_boundary"):
            sync(device)
    elapsed = perf_counter() - start
    return latencies, elapsed, losses, would_stop, manager


def state_hash(context, losses):
    """Check exact parity off the timed path using tensors and the SGD state."""
    from hashlib import sha256

    digest = sha256()
    for loss in losses:
        digest.update(float(loss).hex().encode("ascii"))

    def append(value):
        import torch

        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode("ascii"))
            digest.update(tensor.numpy().tobytes())
        elif isinstance(value, dict):
            for key, item in value.items():
                digest.update(str(key).encode("ascii"))
                append(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                append(item)
        else:
            digest.update(repr(value).encode("ascii"))

    append(context.model.state_dict())
    append(context.optimizer.state_dict())
    return digest.hexdigest()


def rss_high_water(process):
    import sys

    if sys.platform == "win32":
        return process.memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def measure_trial(context, config, batches, mode, directory, *, log_config=None):
    import psutil
    import torch

    device = config["device"]
    process = psutil.Process()
    rss_before = process.memory_info().rss
    if device == "cuda":
        sync(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    samples = sum(batch.inputs.shape[0] for batch in batches)
    seconds, elapsed, losses, would_stop, manager = run_training(
        context, config, batches, mode, directory, timed=True, log_config=log_config,
    )
    rss_after = process.memory_info().rss
    peak_rss = rss_high_water(process)
    peak_allocated = torch.cuda.max_memory_allocated() if device == "cuda" else None
    peak_reserved = torch.cuda.max_memory_reserved() if device == "cuda" else None
    return {
        "steps": len(seconds), "samples": samples, "step_seconds": seconds,
        "total_seconds": elapsed, "samples_per_second": samples / elapsed,
        "rss_before_bytes": rss_before, "rss_after_bytes": rss_after,
        "process_lifetime_peak_rss_bytes": peak_rss,
        "peak_gpu_allocated_bytes": peak_allocated, "peak_gpu_reserved_bytes": peak_reserved,
        "checkpoint_seconds": manager.save_seconds if manager else 0.0,
        "checkpoint_bytes": manager.storage_bytes if manager else 0,
        "would_stop_steps": would_stop, "state_sha256": state_hash(context, losses),
        **summarize_steps(seconds),
    }


def aggregate_trials(rows, modes=MODES):
    pytorch = {(row["architecture"], row["rep"]): row["total_seconds"] for row in rows if row["mode"] == "pytorch"}
    summary = []
    for arch in dict.fromkeys(row["architecture"] for row in rows):
        for mode in modes:
            group = [row for row in rows if row["architecture"] == arch and row["mode"] == mode]
            if not group:
                continue
            totals = [row["total_seconds"] for row in group]
            overheads = [(row["total_seconds"] / pytorch[arch, row["rep"]] - 1) * 100 for row in group]
            summary.append({
                "architecture": arch, "mode": mode, "reps": len(group),
                "total_median_ms": statistics.median(totals) * 1000,
                "total_stdev_ms": statistics.pstdev(totals) * 1000,
                **summarize_steps([t for row in group for t in row["step_seconds"]]),
                "median_samples_per_second": statistics.median(row["samples_per_second"] for row in group),
                "paired_overhead_percent": statistics.median(overheads),
                "checkpoint_median_ms": 1000 * statistics.median(row["checkpoint_seconds"] for row in group),
                "peak_rss_bytes": max(row["process_lifetime_peak_rss_bytes"] for row in group),
                "peak_gpu_allocated_bytes": max((row["peak_gpu_allocated_bytes"] for row in group if row["peak_gpu_allocated_bytes"] is not None), default=None),
                "peak_gpu_reserved_bytes": max((row["peak_gpu_reserved_bytes"] for row in group if row["peak_gpu_reserved_bytes"] is not None), default=None),
            })
    return summary


def trace_counts(trace, device):
    with gzip.open(trace, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    events = [event for event in events if event.get("ph") == "X"]
    if device == "cpu":
        return {"cuda_kernel_events": None, "cuda_runtime_sync_events": None, "gpu_to_cpu_copy_events": None}
    runtime = [event["name"].lower() for event in events if event.get("cat") in {"cuda_runtime", "cuda_driver"}]
    kernels = sum(event.get("cat") == "kernel" for event in events)
    if not kernels:
        raise RuntimeError("CUDA profiler captured no GPU kernels. Check CUPTI availability and accelerator settings.")
    return {
        "cuda_kernel_events": kernels,
        "cuda_runtime_sync_events": sum("synchronize" in name for name in runtime) if runtime else None,
        "gpu_to_cpu_copy_events": sum(
            event.get("cat") == "gpu_memcpy" and "dtoh" in event["name"].lower() for event in events
        ),
    }


def profile_trial(context, config, batches, mode, directory, trace, architecture, *, label=None, log_config=None):
    import torch

    activities = [torch.profiler.ProfilerActivity.CPU]
    if config["device"] == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    sync(config["device"])
    with component_ranges(context):
        with torch.profiler.profile(activities=activities) as profiler:
            run_training(context, config, batches, mode, directory, instrument=True, log_config=log_config)
    raw = trace.with_suffix("")
    profiler.export_chrome_trace(str(raw))
    with raw.open("rb") as source, gzip.open(trace, "wb", compresslevel=6) as target:
        shutil.copyfileobj(source, target)
    raw.unlink()

    all_operators = profiler.key_averages()
    rows = []
    for event in sorted(all_operators, key=lambda item: item.key):
        if not (event.key.startswith("day10::") or event.key in {"aten::item", "aten::_local_scalar_dense",
                "aten::to", "aten::_to_copy", "aten::copy_"} or event.key.removeprefix("aten::") in REDUCTIONS):
            continue
        rows.append({
            "architecture": architecture, "mode": label or mode, "steps_profiled": len(batches),
            "event": event.key, "count": event.count, "cpu_total_ms": event.cpu_time_total / 1000,
            "cpu_self_ms": event.self_cpu_time_total / 1000,
            "device_total_ms": event.device_time_total / 1000 if config["device"] == "cuda" else None,
        })
    counters = {event.key: event.count for event in all_operators}
    count_summary = {
        "architecture": architecture, "mode": label or mode, "steps_profiled": len(batches), "trace": trace.name,
        "aten_item_calls": counters.get("aten::item", 0), "aten_scalar_dense_calls": counters.get("aten::_local_scalar_dense", 0),
        "reduction_calls": sum(counters.get("aten::" + operation, 0) for operation in REDUCTIONS),
        "monitor_forward_hook_invocations": counters.get("day10::hooks.forward", 0),
        "monitor_backward_hooks_registered": 0,
        **trace_counts(trace, config["device"]),
    }
    return rows, count_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    parser.add_argument("--profile-steps", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--runner-revision", help="Git revision containing this profiling runner, if available")
    args = parser.parse_args()
    if args.profile_steps < 1 or len(set(args.models)) != len(args.models):
        parser.error("Use positive profile steps and unique model names.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use an empty output directory.")
    with activated_source(args.source, DAY9_BASELINE) as source_metadata:
        run(args, source_metadata)


def run(args, source_metadata):
    from hashlib import sha256

    import torch
    from torchvision.datasets import MNIST
    from experiments.day9_benchmark import configure_device, environment, make_config, make_context, make_plan, seed_all
    from experiments.day9_performance import performance_case

    configure_device(args.device)
    config = make_config(args.device, "smoke" if args.smoke else "standard")
    nsteps = config["performance_steps"]
    warm_steps = config["performance_warmup_steps"]
    profile_steps = min(nsteps, args.profile_steps)
    reps = config["performance_repetitions"]
    data = MNIST(root=args.data, train=True, download=args.download)
    data_hash = sha256()
    for tensor in (data.data, data.targets):
        data_hash.update(tensor.numpy().tobytes())
    output = args.output.resolve()
    traces = output / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    write_json(output / "environment.json", {
        **environment(args.device, source_metadata),
        "profiler_runner_revision": args.runner_revision,
        "profiler_runner_sha256": file_sha256(__file__),
        "source_loader_sha256": file_sha256(Path(__file__).with_name("day10_source.py")),
        "dataset_sha256": data_hash.hexdigest(),
        "torch_build": str(torch.__version__),
    })
    write_json(output / "configuration.json", {
        "day9": config, "models": list(args.models), "modes": MODES, "profile_steps": profile_steps,
        "warmup_steps": warm_steps, "timed_steps": nsteps, "repetitions": reps, "profiler_repetitions": 1,
    })

    timing, components, counts, parity = [], [], [], []
    with TemporaryDirectory(prefix="tb-bench-", dir=output) as work:
        scratch = Path(work)
        for arch in args.models:
            print(f"{arch}: {reps} repetitions of all {len(MODES)} timing arms", flush=True)
            for rep in range(reps):
                case = performance_case(arch, config, rep)
                plan = make_plan(case, config, args.data, dataset=data)

                def prepare(steps):
                    seed_all(case.seed)
                    context = make_context(case, config, plan)
                    return context, [context.batch_at(step) for step in range(1, steps + 1)]

                modes = MODES[rep % len(MODES):] + MODES[:rep % len(MODES)]
                for mode in modes:
                    context, batches = prepare(warm_steps)
                    run_training(context, config, batches, mode, scratch / f"{arch}-{rep}-{mode}-warm")
                    del context, batches
                    context, batches = prepare(nsteps)
                    trial = measure_trial(context, config, batches, mode, scratch / f"{arch}-{rep}-{mode}-timed")
                    timing.append({"architecture": arch, "mode": mode, "rep": rep, "seed": case.seed,
                                   "batch_size": case.batch_size, **trial})
                    del context, batches
                fingerprints = {row["mode"]: row["state_sha256"] for row in timing
                                if row["architecture"] == arch and row["rep"] == rep}
                parity.append({"architecture": arch, "rep": rep, "matches": len(set(fingerprints.values())) == 1,
                               "state_sha256_by_mode": fingerprints})

        for arch in args.models:
            print(f"{arch}: torch.profiler capture of all {len(MODES)} arms", flush=True)
            case = performance_case(arch, config)
            plan = make_plan(case, config, args.data, dataset=data)
            for mode in MODES:
                seed_all(case.seed)
                warm_context = make_context(case, config, plan)
                warm_batches = [warm_context.batch_at(step) for step in range(1, warm_steps + 1)]
                run_training(warm_context, config, warm_batches, mode, scratch / f"{arch}-{mode}-profile-warm")
                del warm_context, warm_batches
                seed_all(case.seed)
                context = make_context(case, config, plan)
                batches = [context.batch_at(step) for step in range(1, profile_steps + 1)]
                events, counters = profile_trial(context, config, batches, mode, scratch / f"{arch}-{mode}-profile",
                                                 traces / f"{arch}-{mode}.json.gz", arch)
                components.extend(events)
                counts.append(counters)
                del context, batches

    write_json(output / "timing_raw.json", timing)
    write_json(output / "healthy_parity.json", parity)
    write_table(output / "timing_summary.csv", aggregate_trials(timing))
    write_table(output / "profiler_components.csv", components)
    write_table(output / "profiler_counts.csv", counts)
    write_json(output / "summary.json", {
        "completed_timing_runs": len(timing), "completed_profiler_runs": len(counts),
        "healthy_parity": all(row["matches"] for row in parity), "device": args.device,
        "source_commit": DAY9_BASELINE, "official_standard_workload": not args.smoke,
    })
    files = sorted(file for file in output.rglob("*") if file.is_file())
    manifest = output / "checksums.json"
    write_json(manifest, {file.relative_to(output).as_posix(): file_sha256(file) for file in files})
    archive = output.with_name(output.name + "_results.zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as package:
        for file in (*files, manifest):
            package.write(file, file.relative_to(output).as_posix())
    print(f"Artifact ZIP: {archive}", flush=True)
    if not all(row["matches"] for row in parity):
        raise SystemExit("Training state differed across timing arms. Inspect healthy_parity.json.")


if __name__ == "__main__":
    main()
