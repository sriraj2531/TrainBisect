
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointManager
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import (
    ReplayContext,
    ReplayEngine,
    is_failure,
)
from trainbisect.bisect import BisectionEngine
from trainbisect.replay_probe import ReplayProbe


SEED = 42
TOTAL_STEPS = 100
FAILURE_STEP = 73
CHECKPOINT_INTERVAL = 10
RUN_ID = "bisection-demo"


class DemoAdapter:
    """Supply reproducible batches for every training step."""

    def __init__(
        self,
        failure_step: int | None = FAILURE_STEP,
    ):
        self.failure_step = failure_step

    def batch_at(self, step: int):

        generator = torch.Generator()
        generator.manual_seed(SEED + step)

        inputs = torch.randn(
            16,
            4,
            generator=generator,
        )

        targets = inputs.sum(
            dim=1,
            keepdim=True,
        )

        sample_ids = torch.arange(
            (step - 1) * 16,
            step * 16,
        )

        # Inject a controlled numerical anomaly.
        if step == self.failure_step:
            targets = torch.full_like(
                targets,
                float("nan"),
            )

        return inputs, targets, sample_ids

    def before_step(
        self,
        step: int,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        pass


def create_context(
    failure_step: int | None = FAILURE_STEP,
) -> ReplayContext:

    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(8, 1),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    detector = AnomalyDetector()

    return ReplayContext(
        model=model,
        optimizer=optimizer,
        detector=detector,
        adapter=DemoAdapter(failure_step),
        loss_fn=nn.MSELoss(),
        run_id=RUN_ID,
    )


def train_and_checkpoint(
    checkpoint_manager: CheckpointManager,
    total_steps: int = TOTAL_STEPS,
    failure_step: int | None = FAILURE_STEP,
) -> int | None:

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    context = create_context(failure_step)

    context.model.train()

    first_anomaly = None

    # Save the initial state before training.
    checkpoint_manager.save(
        model=context.model,
        optimizer=context.optimizer,
        detector=context.detector,
        step=0,
        first_anomaly=None,
    )

    with TrainingMonitor(
        context.model,
        context.run_id,
    ) as monitor:

        for step in range(1, total_steps + 1):

            context.adapter.before_step(
                step,
                context.optimizer,
            )

            inputs, targets, sample_ids = (
                context.adapter.batch_at(step)
            )

            context.optimizer.zero_grad(
                set_to_none=True
            )

            monitor.start_step(
                step=step,
                epoch=1,
                batch_id=step,
                sample_ids=sample_ids,
            )

            predictions = context.model(inputs)

            loss = context.loss_fn(
                predictions,
                targets,
            )

            gradients_computed = bool(
                torch.isfinite(loss).item()
            )

            if gradients_computed:
                loss.backward()

            metrics = monitor.collect(
                loss,
                gradients_computed=gradients_computed,
            )

            reports = context.detector.detect(metrics)

            if any(is_failure(r) for r in reports):

                first_anomaly = step

                # Stop before applying a failed update.
                break

            context.optimizer.step()

            if step % checkpoint_manager.interval == 0:

                checkpoint_manager.save(
                    model=context.model,
                    optimizer=context.optimizer,
                    detector=context.detector,
                    step=step,
                    first_anomaly=None,
                )

    return first_anomaly


def main():

    with TemporaryDirectory(
        prefix="trainbisect_demo_"
    ) as directory:

        checkpoint_manager = CheckpointManager(
            checkpoint_dir=Path(directory),
            interval=CHECKPOINT_INTERVAL,
        )

        print("Starting original training...")

        observed_failure = train_and_checkpoint(
            checkpoint_manager
        )

        print(
            f"Original training anomaly: "
            f"{observed_failure}"
        )

        replay_engine = ReplayEngine(
            checkpoint_manager=checkpoint_manager,
            context_factory=create_context,
        )

        probe = ReplayProbe(replay_engine)

        engine = BisectionEngine(probe)

        start = perf_counter()

        result = engine.bisect(
            low=0,
            high=TOTAL_STEPS,
        )

        elapsed = perf_counter() - start

        print("\n========== TRAINBISECT ==========")
        print(f"Failure found:      {result.failure_found}")
        print(f"First failing step: {result.first_failing_step}")
        print(f"Last healthy step:  {result.last_healthy_step}")
        print(f"Iterations:         {result.iterations}")
        print(f"Replay invocations: {result.replay_count}")
        print(f"Replayed steps:     {result.replayed_steps}")
        print(f"Elapsed seconds:    {elapsed:.4f}")
        print("=================================")

        assert result.first_failing_step == observed_failure

        print("\nFailure localization verified.")


if __name__ == "__main__":
    main()
