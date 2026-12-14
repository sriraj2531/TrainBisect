"""Restore and replay training attempts in isolated CPU contexts."""

import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
# from .bisect import ProbeResult

import numpy as np
import torch

from .anomaly_detector import AnomalyDetector
from .checkpoint import CheckpointManager
from .contracts import ReplayAdapter, ReplayResult
from .monitor import TrainingMonitor
from .schemas import AnomalyReport, TrainingMetrics
from .signals import observed_class_targets, summarize_inputs, summarize_sample_losses, summarize_spatial_roughness


def _capture_cpu_rng() -> Callable[[], None]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None

    def restore() -> None:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

    return restore


@contextmanager
def preserve_cpu_rng() -> Iterator[None]:
    """Restore caller RNG states after an isolated CPU experiment."""
    restore = _capture_cpu_rng()
    try:
        yield
    finally:
        restore()


def is_failure(report: AnomalyReport) -> bool:
    """Shared failure policy for training and replay."""
    return report.severity in {"error", "critical"}


FailurePolicy = Callable[[AnomalyReport], bool]


@dataclass
class ReplayContext:
    """Isolated objects required to reproduce training."""

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    detector: AnomalyDetector
    adapter: ReplayAdapter
    loss_fn: Callable
    run_id: str
    epoch_at: Callable[[int], int] | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

    def batch_at(self, step: int) -> "ReplayBatch":
        batch = self.adapter.batch_at(step)
        if isinstance(batch, ReplayBatch):
            return batch
        epoch = self.epoch_at(step) if self.epoch_at is not None else 1
        return ReplayBatch(*batch, epoch=epoch)


@dataclass(frozen=True)
class ReplayBatch:
    inputs: torch.Tensor
    targets: torch.Tensor
    sample_ids: torch.Tensor | Sequence[int] | None = None
    epoch: int = 1
    batch_id: int | str | None = None

    def _copy_tensors(self) -> "ReplayBatch":
        return replace(
            self,
            inputs=self.inputs.detach().clone().requires_grad_(self.inputs.requires_grad),
            targets=self.targets.detach().clone().requires_grad_(self.targets.requires_grad),
        )

    def without(self, index: int) -> "ReplayBatch":
        """Remove one row even when multiple rows share the same sample ID."""
        if not 0 <= index < len(self.inputs):
            raise IndexError("Sample index is outside the replay batch")
        ids = tuple(int(value) for value in self.sample_ids) if self.sample_ids is not None else None
        return ReplayBatch(
            torch.cat((self.inputs[:index], self.inputs[index + 1:])),
            torch.cat((self.targets[:index], self.targets[index + 1:])),
            ids[:index] + ids[index + 1:] if ids is not None else None,
            self.epoch,
            self.batch_id,
        )


@dataclass
class StepObservation:
    metrics: TrainingMetrics
    anomalies: list[AnomalyReport]


def observe_batch(
    batch: ReplayBatch, step: int, model: torch.nn.Module, loss_fn: Callable,
    detector: AnomalyDetector, monitor: TrainingMonitor,
    *, optimizer: torch.optim.Optimizer | None = None,
) -> StepObservation:
    """Measure an optimizer attempt after gradients are cleared and before any update."""
    batch_id = step if batch.batch_id is None else batch.batch_id
    monitor.start_step(step, epoch=batch.epoch, batch_id=batch_id, sample_ids=batch.sample_ids)
    config = detector.config
    hybrid = config.mode in {"v3", "v5"}
    input_rows = (
        summarize_inputs(batch.inputs, len(batch.inputs))
        if hybrid and config.adaptive.input_monitoring and batch.inputs.ndim else None
    )
    roughness = (
        summarize_spatial_roughness(batch.inputs, input_rows)
        if config.mode == "v5" and input_rows is not None and config.adaptive.roughness_score is not None else None
    )
    target_labels = (
        observed_class_targets(batch.targets, loss_fn, len(batch.sample_ids))
        if config.mode == "v5" and config.adaptive.target_history_size and batch.sample_ids is not None else None
    )
    predictions = model(batch.inputs)
    loss = loss_fn(predictions, batch.targets)
    gradients_computed = bool(torch.isfinite(loss).item())
    if gradients_computed:
        loss.backward()
    metrics = monitor.collect(loss, gradients_computed=gradients_computed)
    metrics.input_rows = input_rows
    metrics.input_roughness = roughness
    metrics.target_labels = target_labels
    if hybrid and config.adaptive.sample_loss_monitoring:
        metrics.sample_losses = summarize_sample_losses(predictions, batch.targets, loss_fn, metrics.sample_ids)
    if config.mode != "v1" and optimizer is not None:
        metrics.learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
    return StepObservation(metrics, detector.detect(metrics))


@dataclass
class PreparedStep:
    """Isolated state just before the failing batch's forward pass."""

    context: ReplayContext
    step: int
    batch: ReplayBatch
    failure_policy: FailurePolicy = is_failure
    _restore_rng: Callable[[], None] = field(default_factory=_capture_cpu_rng, init=False, repr=False)

    def evaluate(self, batch: ReplayBatch | None = None) -> StepObservation:
        """Apply the training detector to an attempt without an optimizer update."""
        batch = self.batch if batch is None else batch
        with preserve_cpu_rng(), torch.enable_grad():
            self._restore_rng()
            model = deepcopy(self.context.model)
            loss_fn = deepcopy(self.context.loss_fn)
            detector = deepcopy(self.context.detector)
            with TrainingMonitor(model, self.context.run_id, retain_history=False) as monitor:
                return observe_batch(
                    batch._copy_tensors(), self.step, model, loss_fn, detector, monitor, optimizer=self.context.optimizer,
                )


class ReplayBoundaryError(RuntimeError):
    """The requested attempt cannot be reached from its preceding checkpoint."""


class ReplayBudgetExceeded(RuntimeError):
    """The investigation has consumed its replayed-step budget."""


class ReplayEngine:
    """Restore checkpoints and reproduce training steps."""

    def __init__(
        self,
        checkpoint_manager: CheckpointManager,
        context_factory: Callable[[], ReplayContext],
        *,
        failure_policy: FailurePolicy = is_failure,
        max_replayed_steps: int | None = None,
        checkpoint_selected: Callable[[Path], None] | None = None,
    ):
        self.checkpoint_manager = checkpoint_manager
        self.context_factory = context_factory
        self.failure_policy = failure_policy
        self._remaining_steps = max_replayed_steps
        self._checkpoint_selected = checkpoint_selected

    def replay_to(self, target_step: int, *, from_initial: bool = False) -> ReplayResult:
        if type(target_step) is not int:
            raise TypeError("Target step must be an integer")
        if target_step < 0:
            raise ValueError("Target step cannot be negative")

        with preserve_cpu_rng(), torch.enable_grad():
            checkpoint_step = 0 if from_initial else target_step
            context, start_step, first_anomaly = self._restore(checkpoint_step)
            return self._advance(context, start_step, first_anomaly, target_step)

    def _restore(self, checkpoint_step: int) -> tuple[ReplayContext, int, int | None]:
        checkpoint_path = self.checkpoint_manager.nearest_checkpoint(checkpoint_step)
        if self._checkpoint_selected is not None:
            self._checkpoint_selected(checkpoint_path)
        context = self.context_factory()
        parameters = {"scheduler": context.scheduler} if context.scheduler is not None else {}
        start_step, first_anomaly = self.checkpoint_manager.restore(
            checkpoint_path, context.model, context.optimizer, context.detector, **parameters,
        )
        if start_step > checkpoint_step:
            raise ValueError("Checkpoint step exceeds replay target")
        return context, start_step, first_anomaly

    @contextmanager
    def prepare_step(self, step: int) -> Iterator[PreparedStep]:
        """Replay the healthy prefix and prepare the requested batch once."""
        if type(step) is not int or step < 1:
            raise ValueError("Prepared step must be a positive integer")
        with preserve_cpu_rng(), torch.enable_grad():
            context, start_step, first_anomaly = self._restore(step - 1)
            prefix = self._advance(context, start_step, first_anomaly, step - 1)
            if prefix.failed:
                raise ReplayBoundaryError(f"Replay stopped at step {prefix.first_anomaly} before step {step}")
            context.adapter.before_step(step, context.optimizer)
            batch = context.batch_at(step)
            context.optimizer.zero_grad(set_to_none=True)
            yield PreparedStep(context, step, batch, self.failure_policy)

    def _on_replayed_step(self) -> None:
        """Hook called after a replay observation completes."""
        pass
    
    def _advance(
        self, context: ReplayContext, start_step: int, first_anomaly: int | None, target_step: int,
    ) -> ReplayResult:
        last_completed_step = start_step
        replayed_steps = 0
        if first_anomaly is None:
            with TrainingMonitor(context.model, context.run_id, retain_history=False) as monitor:
                for step in range(start_step + 1, target_step + 1):
                    if self._remaining_steps is not None:
                        if self._remaining_steps <= 0:
                            raise ReplayBudgetExceeded("The configured replay step budget was exhausted.")
                        self._remaining_steps -= 1
                    context.adapter.before_step(step, context.optimizer)
                    # A replay adapter can return views of data still owned by training.
                    batch = context.batch_at(step)._copy_tensors()
                    context.optimizer.zero_grad(set_to_none=True)
                    observation = observe_batch(
                        batch, step, context.model, context.loss_fn, context.detector, monitor, optimizer=context.optimizer,
                    )
                    replayed_steps += 1
                    self._on_replayed_step()
                    if any(self.failure_policy(report) for report in observation.anomalies):
                        first_anomaly = step
                        break
                    context.optimizer.step()
                    if context.scheduler is not None:
                        context.scheduler.step()
                    last_completed_step = step

        return ReplayResult(target_step, last_completed_step, first_anomaly, replayed_steps)

    def failure_predicate(self, target_step: int) -> bool:
        return self.replay_to(target_step).failed
    
    
    # def probe(self, target_step: int) -> ProbeResult:
    # #"""Probe a training prefix and report replay statistics."""

    #     result = self.replay_to(target_step)

    #     return ProbeResult(
    #         failure_found=result.failed,
    #         replayed_steps=result.replayed_steps,
    #     )
        
