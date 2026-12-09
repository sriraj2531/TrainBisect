"""Time equal CPU training loops with observation and diagnosis costs separated."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, build_mlp, load_digits, write_json
from trainbisect.adaptive import AdaptiveConfig
from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import ReplayBatch, observe_batch, preserve_cpu_rng


def _trial(plan: MLPBatchPlan, config: DetectorConfig | None, warmup: int, steps: int) -> dict:
    with preserve_cpu_rng():
        torch.manual_seed(109)
        model = build_mlp()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.CrossEntropyLoss()
        detector = AnomalyDetector(config) if config is not None else None

        def update(step: int, monitor: TrainingMonitor | None) -> None:
            nonlocal last_loss, critical
            inputs, targets, ids = plan.batch_at(step)
            optimizer.zero_grad(set_to_none=True)
            if monitor is not None:
                observation = observe_batch(
                    ReplayBatch(inputs, targets, ids, plan.epoch_at(step)), step, model, loss_fn,
                    detector, monitor, optimizer=optimizer,
                )
                last_loss = observation.metrics.loss
                critical += sum(report.severity == "critical" for report in observation.anomalies)
            else:
                loss = loss_fn(model(inputs), targets)
                loss.backward()
                last_loss = loss.detach().item()
            optimizer.step()

        def time_loop(monitor: TrainingMonitor | None) -> float:
            for step in range(1, warmup + 1):
                update(step, monitor)
            started = perf_counter()
            for step in range(warmup + 1, warmup + steps + 1):
                update(step, monitor)
            return perf_counter() - started

        last_loss, critical = None, 0
        if detector is None:
            elapsed = time_loop(None)
        else:
            with TrainingMonitor(model, "cpu-timing", retain_history=False) as monitor:
                elapsed = time_loop(monitor)
    return {"seconds": elapsed, "last_loss": last_loss, "critical_reports": critical}


def benchmark(frozen: dict, *, repeats: int = 7, warmup: int = 12, steps: int = 72) -> dict:
    if min(repeats, warmup, steps) < 1:
        raise ValueError("Repeats, warm-up, and steps must be positive")
    config = MLPConfig(epochs=(warmup + steps + 11) // 12, seed=109)
    plan = MLPBatchPlan(config, *load_digits(config, "data"))
    modes = {"unmonitored": None}
    for name, values in frozen["frozen"].items():
        modes[name] = DetectorConfig(**{**values, "adaptive": AdaptiveConfig(**values["adaptive"])})
    names = list(modes)
    results = {name: [] for name in names}
    for repetition in range(repeats):
        offset = repetition % len(names)
        for name in names[offset:] + names[:offset]:
            results[name].append(_trial(plan, modes[name], warmup, steps))
    if len({reading["last_loss"] for readings in results.values() for reading in readings}) != 1:
        raise RuntimeError("Benchmark modes did not follow the same clean training trajectory")
    times = {name: median(reading["seconds"] for reading in readings) for name, readings in results.items()}
    unmonitored, legacy = times["unmonitored"], times["v1"]
    return {
        "device": "cpu", "threads": torch.get_num_threads(), "repeats": repeats, "warmup_steps": warmup,
        "timed_steps": steps, "samples": config.samples, "batch_size": config.batch_size, "seed": config.seed,
        "scope": "Equal in-memory training loops. Checkpoint IO, JSON export, and diagnosis are excluded.",
        "runs": results,
        "summary": {
            name: {
                "median_seconds": value,
                "overhead_vs_unmonitored_percent": 100 * (value - unmonitored) / unmonitored,
                "overhead_vs_legacy_percent": 100 * (value - legacy) / legacy,
            }
            for name, value in times.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    report = benchmark(frozen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
