from pathlib import Path
from tempfile import mkdtemp

import torch

from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayContext
from trainbisect.trainer import train


class FaultAdapter:
    """Provide reproducible batches with an optional fault."""

    def __init__(self, fault_step):
        self.fault_step = fault_step

    def before_step(self, step, optimizer):
        """Apply scheduled changes before a training step."""

        pass

    def batch_at(self, step):
        """Return the batch associated with a training step."""

        inputs = torch.tensor([
            [1.0],
            [2.0]
        ])

        targets = 2 * inputs

        # Inject a fault at the specified training step.
        if step == self.fault_step:

            targets[0, 0] = float("nan")

        sample_ids = torch.tensor([0, 1])

        return inputs, targets, sample_ids


def make_factory(fault_step=7):
    """Create a factory for reproducible training contexts."""

    def factory():

        model = torch.nn.Linear(1, 1)

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01
        )

        detector = AnomalyDetector()

        adapter = FaultAdapter(fault_step)

        loss_fn = torch.nn.MSELoss()

        return ReplayContext(
            model=model,
            optimizer=optimizer,
            detector=detector,
            adapter=adapter,
            loss_fn=loss_fn,
            run_id="fault-demo"
        )

    return factory


if __name__ == "__main__":

    # Set a reproducible random seed.
    torch.manual_seed(42)

    # Create a unique directory for each experiment.
    output = Path(
        mkdtemp(
            prefix="run-",
            dir=Path.cwd()
        )
    )

    # Initialize checkpoint management.
    manager = CheckpointManager(
        output / "checkpoints",
        interval=3
    )

    # Execute the experiment.
    result = train(
        context_factory=make_factory(),
        checkpoint_manager=manager,
        total_steps=12,
        output_dir=output
    )

    print(
        "Last completed step:",
        result.last_completed_step
    )

    print(
        "First failing step:",
        result.report.localization.first_failing_step
        if result.report
        else None
    )

    print("Output:", output)