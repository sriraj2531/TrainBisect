"""Exercise the same training attempt live and during deterministic replay."""

import argparse
import math
from pathlib import Path

import torch
from torch import nn

from trainbisect import ReplayBatch, ReplayContext, TrainBisect, TrainingState, monitoring_detector
from trainbisect.anomaly_detector import AnomalyDetector


class DemoBatches:
    def __init__(self, device: str):
        self.inputs = torch.tensor([[0.1, 0.8], [0.9, 0.2]], device=device)
        self.targets = torch.tensor([[0.5], [0.7]], device=device)

    def batch_at(self, step):
        targets = self.targets if step < 12 else torch.full_like(self.targets, float("nan"))
        return ReplayBatch(self.inputs, targets, [0, 1])

    def before_step(self, step, optimizer):
        pass


def train_attempt(context, batch, step, observe):
    context.optimizer.zero_grad(set_to_none=True)
    predictions = context.model(batch.inputs)
    loss = context.loss_fn(predictions, batch.targets)
    value = float(loss.detach())
    finite = math.isfinite(value)
    if finite:
        loss.backward()
    observation = observe(value, gradients_computed=finite, predictions=predictions)
    if not observation.should_stop:
        context.optimizer.step()
        context.scheduler.step()
    return observation


def run(mode, device, directory):
    torch.manual_seed(719)
    config = monitoring_detector(mode)

    def factory():
        model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Dropout(0.2), nn.Linear(4, 1)).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.8)
        return ReplayContext(model, optimizer, AnomalyDetector(config), DemoBatches(device), nn.MSELoss(),
                             "presets-example", scheduler=torch.optim.lr_scheduler.StepLR(optimizer, 5, gamma=0.8),
                             training_state=TrainingState(), replay_step=train_attempt)

    context = factory()
    with TrainBisect(context.model, context.optimizer, context.loss_fn, detector=context.detector,
                     run_dir=directory, run_id=context.run_id, monitoring_mode=mode, replay_factory=factory,
                     scheduler=context.scheduler, training_state=context.training_state,
                     replay_step=train_attempt, measure_runtime=True) as session:
        for step in range(1, 21):
            batch = context.batch_at(step)
            with session.observe_step(batch.inputs, batch.targets, sample_ids=batch.sample_ids) as observe:
                result = train_attempt(context, batch, step, observe)
            if result.should_stop:
                break
    report = session.report
    if report is None or report.localization_status != "verified" or report.localization.first_failing_step != 12:
        raise RuntimeError("Expected the example to verify the fault at step 12")
    print(f"{mode} on {device} verified the first failing attempt at step 12")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lite", "balanced", "full"), default="balanced")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("The PyTorch installation cannot access a CUDA device")
    run(args.mode, args.device, args.output)


if __name__ == "__main__":
    main()
