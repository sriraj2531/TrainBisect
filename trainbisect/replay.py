"""Restore and replay training attempts in isolated contexts."""

import math
import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .anomaly_detector import AnomalyDetector
from .checkpoint import CheckpointManager, CheckpointReplayDistanceError
from .contracts import ReplayAdapter, ReplayResult
from .monitor import TrainingMonitor, tensor_norm_and_flags
from .schemas import AnomalyReport, TrainingMetrics
from .signals import input_bounds, observed_class_targets, summarize_inputs, summarize_sample_losses, summarize_spatial_roughness
from .training_state import TrainingState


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
    training_state: TrainingState | None = None
    replay_step: "ReplayStep | None" = None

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
    micro_batch_id: int | str | None = None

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
        return replace(
            self,
            inputs=torch.cat((self.inputs[:index], self.inputs[index + 1:])),
            targets=torch.cat((self.targets[:index], self.targets[index + 1:])),
            sample_ids=ids[:index] + ids[index + 1:] if ids is not None else None,
        )


@dataclass
class StepObservation:
    metrics: TrainingMetrics
    anomalies: list[AnomalyReport]
    should_stop: bool = False
    stopping: tuple[bool, ...] | None = None
    metric_seconds: float = 0.0
    detector_seconds: float = 0.0
    suspicious_signals: tuple[str, ...] = ()


class StepObserver:
    """Observe a caller-managed training attempt before updating parameters.

    Enter before the forward pass to capture activations. Call exactly once
    after backward and optional unscale/clipping. During accumulation, pass
    ``gradient_scale`` to report unscaled norms without mutating pending
    scaled gradients. Apply updates only when ``should_stop`` is false.
    """

    def __init__(
        self, batch: ReplayBatch, step: int, detector: AnomalyDetector, monitor: TrainingMonitor,
        *, optimizer: torch.optim.Optimizer | None = None, loss_fn: Callable | None = None,
        training_state: TrainingState | None = None, failure_policy: FailurePolicy | None = is_failure,
        record_execution: bool = True,
    ) -> None:
        self.batch = batch
        self.step = step
        self.detector = detector
        self.monitor = monitor
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.training_state = training_state
        self.failure_policy = failure_policy
        self.record_execution = record_execution
        self._observation: StepObservation | None = None
        self._input_rows = None
        self._roughness = None
        self._target_labels = None
        self._statistical_sample = False

    def __enter__(self) -> "StepObserver":
        started = perf_counter() if self.monitor.measure_runtime else 0.0
        batch, config = self.batch, self.detector.config
        hybrid = config.mode in {"v3", "v5"}
        mode, detailed = self.detector.monitoring_collection(self.step)
        self._compact = config.monitoring is not None and config.monitoring.tiered and not detailed
        self._statistical_sample = self.detector.statistics_due(self.step)
        rule_sample = self.detector.rule_sample_due(self.step) if config.rules is not None else None
        hybrid = hybrid or self._statistical_sample
        if hybrid and config.adaptive.input_monitoring and batch.inputs.ndim:
            self._input_rows = (input_bounds(batch.inputs) if self._compact else
                                summarize_inputs(batch.inputs, len(batch.inputs)))
        if rule_sample and self._input_rows is None:
            self._input_rows = input_bounds(batch.inputs)
        if config.mode == "v5":
            if self._input_rows is not None and config.adaptive.roughness_score is not None:
                self._roughness = summarize_spatial_roughness(batch.inputs, self._input_rows)
        if config.monitors_stable_targets and batch.sample_ids is not None:
            self._target_labels = observed_class_targets(batch.targets, self.loss_fn, len(batch.sample_ids))
        if config.monitoring is not None or self.monitor.config is not None:
            self.monitor.config = config.monitoring
        self.monitor.start_step(
            self.step, epoch=batch.epoch, batch_id=self.step if batch.batch_id is None else batch.batch_id,
            sample_ids=batch.sample_ids, mode=mode, detailed=detailed, rule_sample=rule_sample,
        )
        self._setup_seconds = perf_counter() - started if started else 0.0
        return self

    def __exit__(self, *_exception: object) -> None:
        self.monitor.cancel_step()

    @property
    def observation(self) -> StepObservation:
        if self._observation is None:
            raise RuntimeError("The replay step callback did not record an observation")
        return self._observation

    def __call__(
        self, loss: float | torch.Tensor, *, gradients_computed: bool = True, optimizer_update: bool = True,
        amp_skipped: bool = False, pre_clip_grad_norm: float | torch.Tensor | None = None,
        post_clip_grad_norm: float | torch.Tensor | None = None, gradient_scale: float = 1.0,
        predictions: torch.Tensor | None = None,
        parameter_update_ratio: float | None = None,
    ) -> StepObservation:
        """Record loss, gradients and the intended optimizer update boundary."""
        if self._observation is not None:
            raise RuntimeError("An attempt can only be observed once")
        if any(type(value) is not bool for value in (gradients_computed, optimizer_update, amp_skipped)):
            raise TypeError("Gradient, optimizer boundary and AMP skip flags must be booleans")
        if not math.isfinite(gradient_scale) or gradient_scale <= 0:
            raise ValueError("Gradient scale must be positive and finite")
        if parameter_update_ratio is not None and (not math.isfinite(parameter_update_ratio) or parameter_update_ratio < 0):
            raise ValueError("Parameter update ratio must be finite and nonnegative")
        state = self.training_state
        scaler_enabled = state is not None and state.scaler is not None and state.scaler.is_enabled()
        if amp_skipped and (not optimizer_update or not scaler_enabled):
            raise ValueError("An AMP skip requires an enabled GradScaler at an optimizer update boundary")

        started = perf_counter() if self.monitor.measure_runtime else 0.0
        config = self.detector.config
        if self._compact:
            metrics = self.monitor.collect(loss, gradients_computed=gradients_computed,
                                           gradient_limit=config.gradient_explosion_threshold * gradient_scale)
        else:
            metrics = self.monitor.collect(loss, gradients_computed=gradients_computed)
        metrics.input_rows = self._input_rows
        metrics.input_roughness = self._roughness
        metrics.target_labels = self._target_labels
        metrics.micro_batch_id = self.batch.micro_batch_id
        metrics.parameter_update_ratio = parameter_update_ratio
        if (predictions is not None and (config.mode in {"v3", "v5"} or self._statistical_sample)
                and config.adaptive.sample_loss_monitoring and not self._compact):
            metrics.sample_losses = summarize_sample_losses(predictions, self.batch.targets, self.loss_fn, metrics.sample_ids)
        if config.mode != "v1" and self.optimizer is not None:
            metrics.learning_rates = [float(group["lr"]) for group in self.optimizer.param_groups]
        if gradient_scale != 1:
            if metrics.global_grad_norm is not None:
                metrics.global_grad_norm /= gradient_scale
            for parameter in metrics.parameters.values():
                if parameter.gradient_norm is not None:
                    parameter.gradient_norm /= gradient_scale

        overflow = scaler_enabled and any(row.gradient_has_nan or row.gradient_has_inf for row in metrics.parameters.values())
        if amp_skipped and not overflow:
            raise ValueError("An AMP skip requires measured non-finite gradients")
        pending_overflow = overflow and not optimizer_update
        if self.record_execution:
            metrics.optimizer_update_boundary = optimizer_update
            metrics.amp_skipped = amp_skipped
            metrics.amp_overflow_pending = True if pending_overflow else None
            metrics.pre_clip_grad_norm = float(pre_clip_grad_norm) if pre_clip_grad_norm is not None else None
            metrics.post_clip_grad_norm = float(post_clip_grad_norm) if post_clip_grad_norm is not None else None
            if state is not None:
                metrics.accumulation_step = state.accumulation_step + 1

        detector_metrics = metrics
        if amp_skipped or pending_overflow:
            # Keep the overflow in the observed metrics. Exclude skipped
            # or pending overflow gradients from detector references.
            detector_metrics = replace(metrics, global_grad_norm=None, parameters={
                name: replace(row, gradient_norm=None, gradient_has_nan=False, gradient_has_inf=False)
                for name, row in metrics.parameters.items()
            })

        metric_seconds = self._setup_seconds + perf_counter() - started if started else 0.0
        detect_started = perf_counter() if started else 0.0
        anomalies = self.detector.detect(detector_metrics)
        detector_seconds = perf_counter() - detect_started if detect_started else 0.0
        stopping = tuple(bool(self.failure_policy(report)) for report in anomalies) if self.failure_policy is not None else None
        should_stop = stopping is not None and any(stopping)
        if self.record_execution:
            metrics.optimizer_updated = optimizer_update and not amp_skipped and not should_stop
            if state is not None:
                metrics.optimizer_updates = state.optimizer_updates + int(metrics.optimizer_updated)
        self._observation = StepObservation(metrics, anomalies, should_stop, stopping, metric_seconds, detector_seconds,
                                            self.detector.suspicious_signals)
        return self._observation


ReplayStep = Callable[[ReplayContext, ReplayBatch, int, StepObserver], None]


def gradient_norm(model: torch.nn.Module) -> float:
    """Measure the global L2 norm without modifying gradients."""
    return math.hypot(*(
        tensor_norm_and_flags(parameter.grad)[0]
        for parameter in model.parameters() if parameter.grad is not None
    ))


def observe_batch(
    batch: ReplayBatch, step: int, model: torch.nn.Module, loss_fn: Callable,
    detector: AnomalyDetector, monitor: TrainingMonitor,
    *, optimizer: torch.optim.Optimizer | None = None,
    training_state: TrainingState | None = None, failure_policy: FailurePolicy | None = None,
) -> StepObservation:
    """Measure an optimizer attempt after gradients are cleared and before any update."""
    with StepObserver(
        batch, step, detector, monitor, optimizer=optimizer, loss_fn=loss_fn,
        training_state=training_state, failure_policy=failure_policy, record_execution=training_state is not None,
    ) as observe:
        predictions = model(batch.inputs)
        loss = loss_fn(predictions, batch.targets)
        config = detector.config
        if (config.rules is not None or (config.monitoring and config.monitoring.batch_scalar_transfers)) and (
            loss.numel() == 1 and not loss.is_complex()
        ):
            loss_reading = float(loss.detach())
            gradients_computed = math.isfinite(loss_reading)
        else:
            loss_reading = loss
            gradients_computed = bool(torch.isfinite(loss).item())
        if gradients_computed:
            loss.backward()
        return observe(loss_reading, gradients_computed=gradients_computed, predictions=predictions)


def run_training_attempt(
    context: ReplayContext, batch: ReplayBatch, step: int, monitor: TrainingMonitor,
    *,
    failure_policy: FailurePolicy = is_failure,
    on_interruption: Callable[[StepObserver, BaseException], None] | None = None,
) -> StepObservation:
    """Run one complete attempt with an isolated or caller-owned training context."""
    state = context.training_state
    if context.replay_step is None:
        if state is not None and (state.accumulation_step or (state.scaler is not None and state.scaler.is_enabled())):
            raise ReplayBoundaryError("AMP or gradient accumulation requires a replay step callback")
        context.optimizer.zero_grad(set_to_none=True)
        observation = observe_batch(
            batch, step, context.model, context.loss_fn, context.detector, monitor, optimizer=context.optimizer,
            training_state=state, failure_policy=failure_policy,
        )
        if not observation.should_stop:
            context.optimizer.step()
            if context.scheduler is not None:
                context.scheduler.step()
    else:
        with StepObserver(
            batch, step, context.detector, monitor, optimizer=context.optimizer, loss_fn=context.loss_fn,
            training_state=state, failure_policy=failure_policy,
        ) as observe:
            try:
                context.replay_step(context, batch, step, observe)
            except BaseException as error:
                if on_interruption is not None:
                    on_interruption(observe, error)
                raise
            observation = observe.observation
    if state is not None and not observation.should_stop:
        state.advance(observation.metrics)
    return observation


@dataclass
class PreparedStep:
    """Isolated state just before the failing batch's forward pass."""

    context: ReplayContext
    step: int
    batch: ReplayBatch
    failure_policy: FailurePolicy = is_failure
    _restore_rng: Callable[[], None] = field(default_factory=_capture_cpu_rng, init=False, repr=False)

    def evaluate(self, batch: ReplayBatch | None = None) -> StepObservation:
        """Apply the training detector to an attempt in a disposable context."""
        batch = self.batch if batch is None else batch
        with preserve_cpu_rng(), torch.enable_grad():
            self._restore_rng()
            if self.context.replay_step is not None:
                context = deepcopy(self.context)
                state = self.context.training_state
                if state is not None:
                    # Module deepcopy does not preserve pending parameter gradients.
                    context.training_state.load_state_dict(state.state_dict(self.context.model), context.model)
                with TrainingMonitor(context.model, context.run_id, retain_history=False) as monitor:
                    return run_training_attempt(
                        context, batch._copy_tensors(), self.step, monitor, failure_policy=self.failure_policy,
                    )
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
        self.max_replayed_steps = max_replayed_steps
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
        if context.training_state is not None:
            parameters["training_state"] = context.training_state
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
            self._check_replay_distance(start_step, step)
            prefix = self._advance(context, start_step, first_anomaly, step - 1)
            if prefix.failed:
                raise ReplayBoundaryError(f"Replay stopped at step {prefix.first_anomaly} before step {step}")
            context.adapter.before_step(step, context.optimizer)
            batch = context.batch_at(step)
            if context.replay_step is None:
                context.optimizer.zero_grad(set_to_none=True)
            yield PreparedStep(context, step, batch, self.failure_policy)

    def _on_replayed_step(self) -> None:
        """Hook called after a replay observation completes."""

    def _on_observation(self, observation: StepObservation) -> None:
        """Hook for fidelity checks that compare observed attempt trajectories."""

    def _check_replay_distance(self, start_step: int, target_step: int) -> None:
        limit = getattr(self.checkpoint_manager, "max_replay_distance", None)
        if limit is not None and target_step - start_step > limit:
            raise CheckpointReplayDistanceError(
                f"Checkpoint step {start_step} is too far from replay target {target_step} (limit {limit})"
            )

    def _advance(
        self, context: ReplayContext, start_step: int, first_anomaly: int | None, target_step: int,
    ) -> ReplayResult:
        self._check_replay_distance(start_step, target_step)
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
                    observation = run_training_attempt(
                        context, batch, step, monitor, failure_policy=self.failure_policy,
                    )
                    replayed_steps += 1
                    self._on_replayed_step()
                    self._on_observation(observation)
                    if observation.should_stop:
                        first_anomaly = step
                        break
                    last_completed_step = step

        return ReplayResult(target_step, last_completed_step, first_anomaly, replayed_steps)

    def failure_predicate(self, target_step: int) -> bool:
        return self.replay_to(target_step).failed
