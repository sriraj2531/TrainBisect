"""Run monitored training and investigate stopping anomalies."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

from .checkpoint import CheckpointManager
from .counterfactual import CounterfactualConfig
from .debugger import investigate_failure
from .monitor import TrainingMonitor
from .replay import FailurePolicy, ReplayContext, ReplayEngine, is_failure, observe_batch
from .report import DiagnosticReport
from .root_cause import RootCauseConfig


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
    replay = ReplayEngine(manager, context_factory, failure_policy=failure_policy)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (
        TrainingMonitor(context.model, context.run_id, retain_history=False) as monitor,
        (output_dir / "anomalies.jsonl").open("w", encoding="utf-8") as events,
        (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as metrics_log,
    ):
        for step in range(1, total_steps + 1):
            context.adapter.before_step(step, context.optimizer)
            batch = context.batch_at(step)
            context.optimizer.zero_grad(set_to_none=True)
            observation = observe_batch(
                batch, step, context.model, context.loss_fn, context.detector, monitor, optimizer=context.optimizer,
            )
            metrics_log.write(json.dumps(observation.metrics.to_dict(), allow_nan=False) + "\n")
            stopping = False
            for anomaly in observation.anomalies:
                stop = failure_policy(anomaly)
                event = {**anomaly.to_dict(), "stopping": stop}
                events.write(json.dumps(event, allow_nan=False) + "\n")
                stopping |= stop
            if stopping:
                metrics_log.flush()
                started_at = perf_counter()
                report = investigate_failure(
                    replay, observation,
                    root_cause_config=root_cause_config,
                    counterfactual_config=counterfactual_config,
                )
                diagnosis_seconds = perf_counter() - started_at
                report.save(output_dir / "diagnostic.json")
                return TrainingResult(step - 1, report, diagnosis_seconds)

            context.optimizer.step()
            if step % manager.interval == 0 or step == total_steps:
                manager.save(context.model, context.optimizer, context.detector, step, None)

    return TrainingResult(last_completed_step=total_steps)
