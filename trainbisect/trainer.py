"""Run an existing replay context through the public training session."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .checkpoint import CheckpointManager
from .counterfactual import CounterfactualConfig
from .replay import FailurePolicy, ReplayContext, is_failure
from .report import DiagnosticReport
from .root_cause import RootCauseConfig
from .session import TrainBisect


@dataclass
class TrainingResult:
    """Store the final result of a training run."""

    last_completed_step: int
    report: DiagnosticReport | None = None
    diagnosis_seconds: float | None = None


def train(
    context_factory: Callable[[], ReplayContext],
    checkpoint_manager: CheckpointManager,
    total_steps: int,
    output_dir: str | Path,
    *,
    root_cause_config: RootCauseConfig | None = None,
    counterfactual_config: CounterfactualConfig | None = None,
    failure_policy: FailurePolicy = is_failure,
    max_replayed_steps: int = 10_000,
) -> TrainingResult:
    """Execute training and automatically investigate stopping anomalies."""
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps must be a positive integer")
    if any(checkpoint_manager.checkpoint_dir.glob("checkpoint_*.pt")):
        raise ValueError("Use a fresh checkpoint directory for each run")

    context = context_factory()
    with TrainBisect(
        context.model, context.optimizer, context.loss_fn, detector=context.detector,
        run_dir=output_dir, run_id=context.run_id, checkpoint_manager=checkpoint_manager,
        scheduler=context.scheduler, replay_factory=context_factory, failure_policy=failure_policy,
        root_cause_config=root_cause_config, counterfactual_config=counterfactual_config,
        max_replayed_steps=max_replayed_steps,
    ) as session:
        for step in range(1, total_steps + 1):
            context.adapter.before_step(step, context.optimizer)
            batch = context.batch_at(step)
            observed = session.step(
                batch.inputs, batch.targets, epoch=batch.epoch, batch_id=batch.batch_id, sample_ids=batch.sample_ids,
            )
            if observed.should_stop:
                break

    return TrainingResult(session.last_completed_step, session.report, session.diagnosis_seconds)
