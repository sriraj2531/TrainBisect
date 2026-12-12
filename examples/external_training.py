"""Use TrainBisect from a small standalone PyTorch training loop."""

import argparse
from pathlib import Path

import torch
from torch import nn

from trainbisect import ReplayBatch, TrainBisect


def train_external(
    run_dir: Path, *, detector: str = "v3", fault: str = "none", replay: str = "recorded",
    drop_checkpoint: bool = False, sample_ids: bool = True,
) -> TrainBisect:
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(0.5)
        model.bias.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.8)

    def batch_at(step: int, fault_kind: str = fault) -> ReplayBatch:
        inputs = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        targets = inputs * 2
        if step == 4 and fault_kind == "nan":
            targets[2, 0] = float("nan")
        if step == 4 and fault_kind == "inf":
            targets[2, 0] = float("inf")
        return ReplayBatch(inputs, targets, [11, 22, 33, 44] if sample_ids else None,
                           epoch=(step - 1) // 3 + 1, batch_id=f"batch-{step}")

    def replay_batch(step: int) -> ReplayBatch:
        if replay == "error" and step == 4:
            raise RuntimeError("Example unavailable batch")
        return batch_at(step, "none" if replay == "different" else fault)

    with TrainBisect(
        model, optimizer, nn.MSELoss(), detector=detector, run_dir=run_dir, scheduler=scheduler,
        checkpoint_interval=2, replay_batch=replay_batch if replay != "disabled" else None,
    ) as debugger:
        for step in range(1, 7):
            if step == 4 and drop_checkpoint:
                (run_dir / "checkpoints" / "checkpoint_000000.pt").unlink()
            batch = batch_at(step)
            result = debugger.step(
                batch.inputs, batch.targets, sample_ids=batch.sample_ids,
                epoch=batch.epoch, batch_id=batch.batch_id,
            )
            if result.should_stop:
                break
    return debugger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", choices=("v1", "v2", "v3", "v5"), default="v3")
    parser.add_argument("--fault", choices=("none", "nan", "inf"), default="none")
    args = parser.parse_args()
    torch.set_num_threads(1)
    session = train_external(args.output, detector=args.detector, fault=args.fault)
    status = session.report.localization_status if session.report is not None else "completed"
    print(f"{session.run_dir} completed step {session.last_completed_step}; outcome {status}")
    if session.report is not None:
        print(f"Detected step {session.report.metrics.step}; origin {session.report.localization.first_failing_step}")


if __name__ == "__main__":
    main()
