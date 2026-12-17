"""Profile scalar extraction, copies and reductions across matched monitor modes."""

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from pathlib import Path

import torch

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, digit_detector, load_digits
from experiments.day9_benchmark import configure_device, seed_all
from experiments.day12_benchmark import make_model
from trainbisect import MonitoringConfig, ReplayBatch
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import observe_batch


OPERATORS = (
    "aten::item", "aten::_local_scalar_dense", "aten::_to_copy", "aten::copy_",
    "aten::aminmax", "aten::std_mean", "aten::var_mean", "aten::linalg_vector_norm",
    "aten::_foreach_norm", "aten::isnan", "aten::isinf",
)


def capture(model_name, arm, device):
    seed_all(557)
    model = make_model(model_name).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.8)
    loss_fn = torch.nn.CrossEntropyLoss()
    config = MLPConfig(seed=557, samples=32, batch_size=8, epochs=3)
    plan = MLPBatchPlan(config, *load_digits(config, Path("data")))
    batches = []
    for step in range(1, 13):
        inputs, labels, samples = plan.batch_at(step)
        batches.append(ReplayBatch(inputs.unsqueeze(1).to(device), labels.to(device), samples, plan.epoch_at(step), step))
    detector = AnomalyDetector(digit_detector(arm)) if arm in {"v3", "v6", "v7"} else None
    monitoring = MonitoringConfig() if arm == "batched" else detector.config.monitoring if detector else None
    monitor = nullcontext() if arm == "native" else TrainingMonitor(model, "operator-profile", retain_history=False,
                                                                   config=monitoring)

    def step_at(step, batch, active):
        optimizer.zero_grad(set_to_none=True)
        if detector is not None:
            observe_batch(batch, step, model, loss_fn, detector, active, optimizer=optimizer)
        else:
            if active is not None:
                active.start_step(step, batch.epoch)
            loss = loss_fn(model(batch.inputs), batch.targets)
            loss.backward()
            if active is not None:
                active.collect(loss)
        optimizer.step()

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with monitor as active:
        for step, batch in enumerate(batches[:4], 1):
            step_at(step, batch, active)
        with torch.profiler.profile(activities=activities) as trace:
            for step, batch in enumerate(batches[4:], 5):
                step_at(step, batch, active)
    counts = Counter(event.name for event in trace.events())
    return {
        "model": model_name, "arm": arm, "device": device, "profiled_steps": 8,
        **{name: counts[name] for name in OPERATORS},
        "cuda_sync_events": sum(value for name, value in counts.items() if "synchronize" in name.lower()) if device == "cuda" else None,
        "cuda_d2h_events": sum(value for name, value in counts.items() if "dtoh" in name.lower()) if device == "cuda" else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_device(args.device)
    rows = [capture(model, arm, args.device) for model in ("mlp", "cnn")
            for arm in ("native", "legacy", "batched", "v3", "v6", "v7")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
