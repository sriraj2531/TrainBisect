
import random
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np
import torch

from .checkpoint import CheckpointManager
from .contracts import ReplayAdapter, ReplayResult
from .anomaly_detector import AnomalyDetector
from .monitor import TrainingMonitor
from .schemas import AnomalyReport


def is_failure(report: AnomalyReport) -> bool:
    """Shared failure policy for training and replay."""
    return report.severity in {"error", "critical"}


@dataclass
class ReplayContext:
    """Isolated objects required to reproduce training."""

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    detector: AnomalyDetector
    adapter: ReplayAdapter
    loss_fn: Callable
    run_id: str


class ReplayEngine:
    """Restore checkpoints and reproduce training steps."""

    def __init__(
        self,
        checkpoint_manager: CheckpointManager,
        context_factory: Callable[[], ReplayContext],
    ):
        self.checkpoint_manager = checkpoint_manager
        self.context_factory = context_factory

    def replay_to(
        self,
        target_step: int,
    ) -> ReplayResult:

        if type(target_step) is not int:
            raise TypeError("Target step must be an integer")

        if target_step < 0:
            raise ValueError("Target step cannot be negative")

        # Preserve the caller's random state.
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()

        try:
            return self._execute_replay(target_step)

        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)

    def _execute_replay(
        self,
        target_step: int,
    ) -> ReplayResult:

        checkpoint_path = (
            self.checkpoint_manager.nearest_checkpoint(
                target_step
            )
        )

        context = self.context_factory()

        start_step, first_anomaly = (
            self.checkpoint_manager.restore(
                checkpoint_path,
                context.model,
                context.optimizer,
                context.detector,
            )
        )

        if start_step > target_step:
            raise ValueError(
                "Checkpoint step exceeds replay target"
            )

        # The checkpoint already records a failure.
        if first_anomaly is not None:
            return ReplayResult(
                requested_step=target_step,
                last_completed_step=start_step,
                first_anomaly=first_anomaly,
                replayed_steps=0,
            )

        last_completed_step = start_step
        replayed_steps = 0

        with TrainingMonitor(
            context.model,
            context.run_id,
        ) as monitor:

            for step in range(
                start_step + 1,
                target_step + 1,
            ):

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

                replayed_steps += 1

                if any(is_failure(r) for r in reports):
                    return ReplayResult(
                        requested_step=target_step,
                        last_completed_step=last_completed_step,
                        first_anomaly=step,
                        replayed_steps=replayed_steps,
                    )

                context.optimizer.step()

                last_completed_step = step

        return ReplayResult(
            requested_step=target_step,
            last_completed_step=last_completed_step,
            first_anomaly=None,
            replayed_steps=replayed_steps,
        )

    def failure_predicate(
        self,
        target_step: int,
    ) -> bool:

        return self.replay_to(target_step).failed
