from dataclasses import dataclass
from pathlib import Path

import torch

from .bisect import BisectionEngine, ProbeResult
from .checkpoint import CheckpointManager
from .monitor import TrainingMonitor
from .replay import ReplayEngine, ReplayContext, is_failure
from .report import DiagnosticReport


@dataclass
class TrainingResult:
    """Store the final result of a training run."""

    last_completed_step: int
    report: DiagnosticReport | None = None


def train(
    context_factory,
    checkpoint_manager: CheckpointManager,
    total_steps: int,
    output_dir: str | Path
) -> TrainingResult:

    """Execute training and automatically localize failures."""

    # Validate the number of training steps.
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError(
            "total_steps must be a positive integer"
        )

    # Prevent checkpoints from previous runs being reused.
    if any(
        checkpoint_manager.checkpoint_dir.glob(
            "checkpoint_*.pt"
        )
    ):
        raise ValueError(
            "Use a fresh checkpoint directory for each run"
        )

    output_dir = Path(output_dir)

    if (output_dir / "diagnostic.json").exists():
        raise ValueError(
            "Use a fresh output directory for each run"
        )

    # Initialize training components.
    context: ReplayContext = context_factory()

    manager = checkpoint_manager

    # Save the initial training state.
    manager.save(
        context.model,
        context.optimizer,
        context.detector,
        0,
        None
    )

    # Initialize the replay engine.
    replay = ReplayEngine(
        manager,
        context_factory
    )

    # Connect the replay engine with the bisection engine.
    def probe(step):

        result = replay.replay_to(step)

        return ProbeResult(
            result.failed,
            result.replayed_steps
        )

    # Attach the training monitor.
    with TrainingMonitor(
        context.model,
        context.run_id
    ) as monitor:

        for step in range(1, total_steps + 1):

            # Apply scheduled configuration changes.
            context.adapter.before_step(
                step,
                context.optimizer
            )

            # Retrieve the training batch.
            inputs, targets, sample_ids = (
                context.adapter.batch_at(step)
            )

            # Clear previous gradients.
            context.optimizer.zero_grad(
                set_to_none=True
            )

            # Begin monitoring the current step.
            monitor.start_step(
                step=step,
                epoch=1,
                batch_id=step,
                sample_ids=sample_ids
            )

            # Forward propagation.
            predictions = context.model(inputs)

            loss = context.loss_fn(
                predictions,
                targets
            )

            # Check whether the loss is finite.
            finite = bool(
                torch.isfinite(loss).item()
            )

            # Perform backward propagation only
            # when the loss is valid.
            if finite:
                loss.backward()

            # Collect training metrics.
            metrics = monitor.collect(
                loss,
                gradients_computed=finite
            )

            # Detect anomalies.
            anomalies = context.detector.detect(
                metrics
            )

            # Check whether a failure has occurred.
            if any(
                is_failure(anomaly)
                for anomaly in anomalies
            ):

                # Export the collected training metrics.
                monitor.export_json(
                    output_dir / "metrics.jsonl"
                )

                # Locate the first failing step.
                localization = BisectionEngine(
                    probe
                ).bisect(
                    0,
                    step
                )

                # Generate the diagnostic report.
                report = DiagnosticReport(
                    metrics,
                    anomalies,
                    localization
                )

                report.save(
                    output_dir / "diagnostic.json"
                )

                # Stop training before the failed update.
                return TrainingResult(
                    last_completed_step=step - 1,
                    report=report
                )

            # Update the model only if no failure occurred.
            context.optimizer.step()

            # Save periodic and final checkpoints.
            if (
                step % manager.interval == 0
                or step == total_steps
            ):
                manager.save(
                    context.model,
                    context.optimizer,
                    context.detector,
                    step,
                    None
                )

        # Export metrics after successful training.
        monitor.export_json(
            output_dir / "metrics.jsonl"
        )

    return TrainingResult(
        last_completed_step=total_steps
    )