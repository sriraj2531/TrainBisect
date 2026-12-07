"""Run monitored training and investigate stopping anomalies."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .checkpoint import CheckpointManager
from .counterfactual import CounterfactualConfig
from .debugger import investigate_failure
from .monitor import TrainingMonitor
from .replay import ReplayBatch, ReplayContext, ReplayEngine, is_failure, observe_batch
from .report import DiagnosticReport
from .root_cause import RootCauseConfig


@dataclass
class TrainingResult:
    """Store the final result of a training run."""

    last_completed_step: int
    report: DiagnosticReport | None = None


def train(
    context_factory: Callable[[], ReplayContext],
    checkpoint_manager: CheckpointManager,
    total_steps: int,
    output_dir: str | Path,
    *,
    root_cause_config: RootCauseConfig | None = None,
    counterfactual_config: CounterfactualConfig | None = None,
) -> TrainingResult:
    """Execute training and automatically investigate stopping anomalies."""
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps must be a positive integer")
    manager = checkpoint_manager
    if any(manager.checkpoint_dir.glob("checkpoint_*.pt")):
        raise ValueError("Use a fresh checkpoint directory for each run")

    output_dir = Path(output_dir)
    if (output_dir / "diagnostic.json").exists():
        raise ValueError("Use a fresh output directory for each run")

    context = context_factory()
    manager.save(context.model, context.optimizer, context.detector, 0, None)
    replay = ReplayEngine(manager, context_factory)

    with TrainingMonitor(context.model, context.run_id) as monitor:
        for step in range(1, total_steps + 1):
            context.adapter.before_step(step, context.optimizer)
            batch = ReplayBatch(*context.adapter.batch_at(step))
            context.optimizer.zero_grad(set_to_none=True)
            observation = observe_batch(
                batch, step, context.model, context.loss_fn, context.detector, monitor,
            )
            if any(is_failure(anomaly) for anomaly in observation.anomalies):
                monitor.export_json(output_dir / "metrics.jsonl")
                report = investigate_failure(
                    replay, observation,
                    root_cause_config=root_cause_config,
                    counterfactual_config=counterfactual_config,
                )
                report.save(output_dir / "diagnostic.json")
                return TrainingResult(last_completed_step=step - 1, report=report)

            context.optimizer.step()
            if step % manager.interval == 0 or step == total_steps:
                manager.save(context.model, context.optimizer, context.detector, step, None)

        monitor.export_json(output_dir / "metrics.jsonl")

    return TrainingResult(last_completed_step=total_steps)
