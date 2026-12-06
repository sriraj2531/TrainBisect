"""Run the CPU anomaly detector demonstration with python -m experiments.smoke_test."""

import json
import math

import torch
from torch import nn

from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.monitor import TrainingMonitor
from trainbisect.schemas import AnomalyReport, ParameterMetrics, TrainingMetrics


def print_reports(label: str, reports: list[AnomalyReport]) -> None:
    print(f"\n{label}")
    if reports:
        for report in reports:
            print(json.dumps(report.to_dict(), indent=2, allow_nan=False))
    else:
        print("No anomalies detected.")


def run_synthetic_examples() -> None:
    normal_steps = [(loss, 0.5) for loss in (1.0, 1.02, 0.98, 1.02, 0.99)]
    cases = [
        ("Normal training", "normal", [(1.01, 0.52)], []),
        ("NaN loss", "nan-loss", [(math.nan, None)], ["non_finite_loss"]),
        ("Loss spike", "loss-spike", [(4.0, 0.5)], ["loss_spike"]),
        ("Exploding gradient", "exploding-gradient", [(1.0, 1500.0)], ["exploding_gradient"]),
        ("Persistent vanishing gradient", "vanishing-gradient", [(1.0, 0.0)] * 3, ["vanishing_gradient"]),
    ]
    for label, run_id, tail, expected in cases:
        detector = AnomalyDetector()
        reports = []
        for step, (loss, gradient) in enumerate(normal_steps + tail, start=1):
            metrics = TrainingMetrics(
                run_id=run_id, step=step, epoch=1, loss=loss,
                parameters={"linear.weight": ParameterMetrics(weight_norm=1.0, gradient_norm=gradient)},
            )
            reports.extend(detector.detect(metrics))
        assert [report.anomaly_type for report in reports] == expected
        print_reports(label, reports)


def run_cpu_training() -> None:
    detector = AnomalyDetector()
    model = nn.Linear(1, 1, bias=False, device="cpu")
    with torch.no_grad():
        model.weight.fill_(0.25)
    inputs = torch.tensor([[1.0], [2.0]], device="cpu")
    targets = 2.0 * inputs
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    reports = []

    with TrainingMonitor(model, "cpu-training") as monitor:
        for step in range(1, 7):
            optimizer.zero_grad(set_to_none=True)
            monitor.start_step(step, epoch=1)
            loss = nn.functional.mse_loss(model(inputs), targets)
            loss.backward()
            reports.extend(detector.detect(monitor.collect(loss)))
            optimizer.step()

    initial, final = monitor.history[0].loss, monitor.history[-1].loss
    assert final < initial and not reports
    print_reports(f"PyTorch CPU training (loss {initial:.4f} to {final:.4f})", reports)


if __name__ == "__main__":
    run_synthetic_examples()
    run_cpu_training()
