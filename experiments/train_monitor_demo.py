"""Run with ``python -m experiments.train_monitor_demo`` or add ``--fault``."""

import argparse
from pathlib import Path
from uuid import uuid4

import torch
from torch import nn

from trainbisect.monitor import TrainingMonitor


def run_demo(*, inject_fault: bool) -> None:
    torch.manual_seed(42)
    inputs = torch.randn(32, 4, device="cpu")
    targets = inputs[:, :1] * 0.5 - inputs[:, 1:2]
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1)).cpu()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.MSELoss()
    run_name = "monitor-fault-demo" if inject_fault else "monitor-demo"
    run_id = f"{run_name}-{uuid4().hex}"
    fault_step = 3 if inject_fault else None
    first_weight = model[0].weight

    with TrainingMonitor(model, run_id) as monitor:
        for step, sample_ids in enumerate(torch.arange(len(inputs)).split(8), start=1):
            optimizer.zero_grad(set_to_none=True)
            monitor.start_step(step, epoch=1, batch_id=step, sample_ids=sample_ids)
            predictions = model(inputs[sample_ids])
            loss = criterion(predictions, targets[sample_ids])
            loss.backward()

            if step == fault_step:
                assert first_weight.grad is not None
                first_weight.grad[0, 0] = float("nan")
                first_weight.grad[0, 1] = float("inf")

            metrics = monitor.collect(loss)
            weight_metrics = metrics.parameters["0.weight"]
            print(
                f"step {step}, batch {metrics.batch_id}, loss {metrics.loss:.4f}, "
                f"0.weight gradient L2 {weight_metrics.gradient_norm}, "
                f"ReLU mean {metrics.activations['1'].mean:.4f}"
            )
            if step == fault_step:
                assert metrics.loss_is_finite
                assert weight_metrics.gradient_has_nan and weight_metrics.gradient_has_inf
                print("Collected NaN and infinity in 0.weight.grad. Skipped the optimizer update.")
                break
            optimizer.step()

    assert not monitor.attached
    run_dir = Path("runs") / run_id
    json_path = monitor.export_json(run_dir / "metrics.json")
    jsonl_path = monitor.export_json(run_dir / "metrics.jsonl")
    print(f"Removed monitor hooks and exported {len(monitor.history)} steps to {json_path} and {jsonl_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fault", action="store_true", help="Inject non-finite gradients on step 3")
    run_demo(inject_fault=parser.parse_args().fault)
