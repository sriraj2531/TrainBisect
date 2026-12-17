"""Public training-loop integration for PyTorch users."""

from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from os import getenv
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from time import perf_counter, sleep
from typing import Literal, Self
from uuid import uuid4

import torch
from torch import Tensor, nn
from .instrumented_replay import InstrumentedReplayEngine
from .anomaly_detector import AnomalyDetector, DetectorConfig
from .checkpoint import CheckpointBudgetError, CheckpointManager
from .checkpoint_schedule import AdaptiveCheckpointConfig
from .presets import MonitoringPreset, checkpoint_policy, monitoring_detector
from .counterfactual import CounterfactualConfig
from .diagnosis import DiagnosisBudget
from .debugger import diagnose_stop
from .monitor import TrainingMonitor

from .replay import (
    FailurePolicy,
    ReplayBatch,
    ReplayBoundaryError,
    ReplayContext,
    ReplayEngine,
    ReplayStep,
    StepObservation,
    StepObserver,
    is_failure,
    observe_batch,
    run_training_attempt,
)
from .replay_factory import cpu_replay_factory
from .replay_fidelity import ReplayFidelityResult, self_test_replay
from .replay_provenance import fingerprint_replay_context

from .replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
)

from .report import DiagnosticReport
from .root_cause import RootCauseConfig
from .run_logging import BufferedMetrics, RunLogConfig
from .schemas import AnomalyReport, TrainingMetrics
from .training_state import TrainingState


def _create_run_dir(root: Path | None = None, *, prefix: str = "training") -> Path:
    root = root if root is not None else Path(getenv("TRAINBISECT_RUNS_DIR", "runs"))
    root.mkdir(parents=True, exist_ok=True)
    directory = root / f"{prefix}-{uuid4().hex}"
    directory.mkdir()
    return directory


@dataclass(frozen=True)
class TrainingStep:
    """Observed training attempt and its update decision."""

    metrics: TrainingMetrics
    anomalies: list[AnomalyReport]
    should_stop: bool
    report: DiagnosticReport | None = None


@dataclass(frozen=True)
class _BatchSource:

    reader: Callable[[int], ReplayBatch] | None

    schedule: Callable[
        [int, torch.optim.Optimizer], None
    ] | None

    def batch_at(self, step: int) -> ReplayBatch:
        if self.reader is None:
            raise RuntimeError("Live training has no replay batch source")
        return self.reader(step)

    def before_step(
        self,
        step: int,
        optimizer: torch.optim.Optimizer,
    ) -> None:

        if self.schedule is not None:
            self.schedule(step, optimizer)


def _training_component_ids(state: TrainingState) -> set[int]:
    return {
        id(component)
        for component in (state.scaler, state.sampler, *state.generators.values(), *state.custom.values())
        if component is not None
    }


class TrainBisect:
    """Monitor and update one PyTorch model.

    Supports deterministic replay, configurable localization
    strategies and optional bounded checkpoint caching.

    Use as a context manager and call step once per optimizer
    attempt. Replay callbacks must reconstruct the original
    training batches deterministically.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        *,
        detector: str | DetectorConfig | AnomalyDetector = "v3",
        run_dir: str | Path | None = None,
        checkpoint_interval: int | None = None,
        replay_batch: Callable[[int], ReplayBatch] | None = None,
        before_step: Callable[
            [int, torch.optim.Optimizer], None
        ] | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        replay_factory: Callable[[], ReplayContext] | None = None,
        replay_step: ReplayStep | None = None,
        training_state: TrainingState | None = None,
        max_replayed_steps: int = 10_000,
        failure_policy: FailurePolicy = is_failure,
        root_cause_config: RootCauseConfig | None = None,
        counterfactual_config: CounterfactualConfig | None = None,
        diagnosis_budget: DiagnosisBudget | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        run_id: str | None = None,
        logging: RunLogConfig | None = None,

        # Replay optimization configuration.
        replay_strategy: ReplayStrategy | str = ReplayStrategy.BINARY,
        replay_cost_model: ReplayCostModel | None = None,
        checkpoint_cache_entries: int | None = None,
        checkpoint_cache_bytes: int = 128 * 1024 * 1024,
        adaptive_checkpointing: AdaptiveCheckpointConfig | Literal[False] | None = None,
        checkpoint_storage_budget_bytes: int | None = None,
        max_checkpoints: int | None = None,
        max_replay_distance: int | None = None,
        checkpoint_async_queue_size: int | None = None,
        checkpoint_snapshot_budget_bytes: int | None = None,
        measure_runtime: bool = False,
        diagnostic_mode: Literal["on_demand", "localization"] | None = None,
        monitoring_mode: MonitoringPreset | None = None,
        checkpoint_on_exit: bool | None = None,
        checkpoint_stream_integrity: bool | None = None,
    ) -> None:
        if monitoring_mode is not None:
            base = (detector.config if isinstance(detector, AnomalyDetector) else
                    DetectorConfig(mode=detector) if isinstance(detector, str) else detector)
            configured = monitoring_detector(monitoring_mode, base)
            if isinstance(detector, AnomalyDetector):
                if detector.config != configured:
                    raise ValueError("Build a supplied detector with monitoring_detector() before starting a preset")
            else:
                detector = configured
            if adaptive_checkpointing is None:
                adaptive_checkpointing = checkpoint_policy(monitoring_mode)
            if checkpoint_storage_budget_bytes is None:
                checkpoint_storage_budget_bytes = 1024**3
            if checkpoint_snapshot_budget_bytes is None:
                checkpoint_snapshot_budget_bytes = 768 * 1024**2
            if max_checkpoints is None:
                max_checkpoints = 4
            if logging is None:
                metric_interval = {"lite": 16, "balanced": 8, "full": 1}[monitoring_mode]
                logging = RunLogConfig(metrics_interval=metric_interval)
            if diagnosis_budget is None and monitoring_mode == "balanced":
                diagnosis_budget = DiagnosisBudget(max_seconds=2, max_counterfactual_attempts=2)
        if adaptive_checkpointing is False:
            adaptive_checkpointing = None
        if checkpoint_interval is None:
            checkpoint_interval = {"lite": 96, "balanced": 48, "full": 8}.get(monitoring_mode, 25)
        if checkpoint_async_queue_size is None:
            checkpoint_async_queue_size = 1 if monitoring_mode is not None else 0
        if checkpoint_cache_entries is None:
            checkpoint_cache_entries = {"lite": 1, "balanced": 2, "full": 2}.get(monitoring_mode, 0)
        if diagnostic_mode is None:
            diagnostic_mode = "localization" if monitoring_mode == "lite" else "on_demand"
        if checkpoint_on_exit is None:
            checkpoint_on_exit = monitoring_mode not in {"lite", "balanced"}
        if checkpoint_stream_integrity is None:
            checkpoint_stream_integrity = monitoring_mode is not None
        if type(checkpoint_on_exit) is not bool or type(checkpoint_stream_integrity) is not bool:
            raise TypeError("Checkpoint exit and integrity flags must be boolean")
        if diagnostic_mode not in {"on_demand", "localization"}:
            raise ValueError("diagnostic_mode must be on_demand or localization")
        if type(measure_runtime) is not bool:
            raise TypeError("measure_runtime must be boolean")
        self._measure_runtime = measure_runtime
        self._diagnostic_mode = diagnostic_mode
        self._monitoring_preset = monitoring_mode
        self._checkpoint_on_exit = checkpoint_on_exit
        self._tier: str | None = None
        self._tier_events: deque[dict] = deque(maxlen=64)
        self._monitor_counts = {"suspicious_signals": 0, "warnings": 0, "confirmed_faults": 0, "tier_changes": 0}
        self._runtime = {name: 0.0 for name in ("metric_seconds", "detector_seconds", "logging_seconds",
                                                "checkpoint_blocking_seconds")}
        self._suspicion_anchor = None
        self._suspicious = False
        self._checkpoint_warning_streak = 0
        self._last_logged_metric_step = 0
        self._interval_changes = deque(maxlen=256)
        if logging is not None and not isinstance(logging, RunLogConfig):
            raise TypeError("logging must be a RunLogConfig")
        self._logging = logging
        self._last_status_step = 0

        if (
            type(max_replayed_steps) is not int
            or max_replayed_steps < 1
        ):
            raise ValueError(
                "max_replayed_steps must be a positive integer"
            )

        if (
            type(checkpoint_interval) is not int
            or checkpoint_interval < 1
        ):
            raise ValueError(
                "checkpoint_interval must be a positive integer"
            )

        if replay_batch is not None and replay_factory is not None:
            raise ValueError(
                "Provide replay_batch or replay_factory"
            )

        if adaptive_checkpointing is not None and not isinstance(adaptive_checkpointing, AdaptiveCheckpointConfig):
            raise TypeError("adaptive_checkpointing must be an AdaptiveCheckpointConfig")
        if replay_step is not None and not callable(replay_step):
            raise TypeError("replay_step must be callable")
        if training_state is not None and not isinstance(training_state, TrainingState):
            raise TypeError("training_state must be a TrainingState")

        if scheduler is not None and (
            scheduler.optimizer is not optimizer
            or isinstance(
                scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau,
            )
        ):
            raise ValueError(
                "Use a no-argument scheduler attached "
                "to the training optimizer"
            )

        # Validate replay configuration before creating files.
        try:
            selected_strategy = ReplayStrategy(replay_strategy)

        except ValueError as error:
            raise ValueError(
                "replay_strategy must be binary, sequential or auto"
            ) from error

        if (
            replay_cost_model is not None
            and not isinstance(replay_cost_model, ReplayCostModel)
        ):
            raise TypeError(
                "replay_cost_model must be a ReplayCostModel"
            )

        if (
            type(checkpoint_cache_entries) is not int
            or checkpoint_cache_entries < 0
        ):
            raise ValueError(
                "checkpoint_cache_entries must be "
                "a non-negative integer"
            )

        if (
            type(checkpoint_cache_bytes) is not int
            or checkpoint_cache_bytes < 0
        ):
            raise ValueError(
                "checkpoint_cache_bytes must be "
                "a non-negative integer"
            )

        # Custom managers own their cache configuration.
        if checkpoint_manager is not None and (
            checkpoint_cache_entries != 0
            or checkpoint_cache_bytes != 128 * 1024 * 1024
        ):
            raise ValueError("Configure caching directly on the supplied checkpoint_manager")
        if checkpoint_manager is not None and (
            checkpoint_storage_budget_bytes is not None
            or max_checkpoints is not None
            or max_replay_distance is not None
            or checkpoint_async_queue_size != 0
            or checkpoint_snapshot_budget_bytes is not None
        ):
            raise ValueError(
                "Configure storage and replay distance directly on the supplied "
                "checkpoint_manager"
            )

        if run_dir is None:
            run_dir = _create_run_dir()

        self.run_dir = Path(run_dir)

        self.run_id = (
            self.run_dir.name
            if run_id is None
            else run_id
        )

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn

        self.detector = (
            detector
            if isinstance(detector, AnomalyDetector)
            else AnomalyDetector(
                DetectorConfig(mode=detector)
                if isinstance(detector, str)
                else detector
            )
        )

        self.scheduler = scheduler

        self.checkpoint_interval = checkpoint_interval
        self.checkpoints = checkpoint_manager
        self._owns_checkpoints = checkpoint_manager is None
        self._checkpoint_options = {
            "storage_budget_bytes": checkpoint_storage_budget_bytes,
            "max_checkpoints": max_checkpoints,
            "max_replay_distance": max_replay_distance,
            "async_queue_size": checkpoint_async_queue_size,
            "snapshot_budget_bytes": checkpoint_snapshot_budget_bytes,
            "measure_runtime": measure_runtime,
            "stream_integrity": checkpoint_stream_integrity,
        }
        self._adaptive_checkpointing = adaptive_checkpointing

        self.replay_strategy = selected_strategy

        self.replay_cost_model = (
            replay_cost_model
            if replay_cost_model is not None
            else ReplayCostModel(
                restore_ms=8.0,
                step_ms=1.0,
            )
        )

        self.checkpoint_cache_entries = checkpoint_cache_entries
        self.checkpoint_cache_bytes = checkpoint_cache_bytes

        self._replay_batch = replay_batch
        self._replay_factory = replay_factory
        self._replay_step = replay_step
        self.training_state = training_state
        if self.training_state is None and replay_step is not None:
            self.training_state = TrainingState()
        self._source = _BatchSource(replay_batch, before_step)

        self._budget = max_replayed_steps
        self._policy = failure_policy

        self._root_config = root_cause_config
        self._counter_config = counterfactual_config
        self._diagnosis_budget = diagnosis_budget

        self._stack = ExitStack()
        self._phase = "new"

        self._last_checkpoint = 0
        self._last_checkpoint_requested = 0
        self._pending_checkpoints: deque[tuple[int, Future[Path]]] = deque()
        self._checkpoint_errors: list[dict] = []
        self._step_seconds: float | None = None
        self._save_seconds: float | None = None
        self._observing = False
        self._used_observer = False

        self._selected_checkpoint: str | None = None

        self._stages: list[dict] = []

        self._recent_anomalies: deque[AnomalyReport] = deque(
            maxlen=64
        )

        self._replay: ReplayEngine | None = None

        self.last_completed_step = 0

        self.latest_metrics: TrainingMetrics | None = None
        self.latest_attempt: TrainingStep | None = None

        self.report: DiagnosticReport | None = None

        self.diagnosis_seconds: float | None = None

    def __enter__(self) -> Self:

        if self._phase != "new":
            raise RuntimeError(
                "A TrainBisect session can only be started once"
            )

        self.run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        for name in (
            "metrics.jsonl",
            "anomalies.jsonl",
            "diagnostic.json",
            "status.json",
        ):

            if (self.run_dir / name).exists():
                raise ValueError(
                    "Use a fresh output directory for each run"
                )

        if self.checkpoints is None:

            self.checkpoints = CheckpointManager(
                self.run_dir / "checkpoints",
                interval=self.checkpoint_interval,
                cache_max_entries=self.checkpoint_cache_entries,
                cache_max_bytes=self.checkpoint_cache_bytes,
                **self._checkpoint_options,
            )

        if any(
            self.checkpoints.checkpoint_dir.glob(
                "checkpoint_*.pt"
            )
        ):
            raise ValueError(
                "Use a fresh checkpoint directory for each run"
            )

        factory = self._replay_factory

        if self._replay_batch is not None:
            factory = cpu_replay_factory(self._live_context())

        if factory is not None:
            live_modules = {id(module) for module in self.model.modules()}
            live_tensors = {id(tensor) for tensor in (*self.model.parameters(), *self.model.buffers())}

            def isolated_context() -> ReplayContext:

                context = factory()

                if (
                    context.model is self.model
                    or context.optimizer is self.optimizer
                    or context.detector is self.detector
                ):
                    raise ValueError(
                        "Replay contexts must own separate "
                        "model, optimizer, and detector instances"
                    )
                if any(id(module) in live_modules for module in context.model.modules()) or any(
                    id(tensor) in live_tensors
                    for tensor in (*context.model.parameters(), *context.model.buffers())
                ):
                    raise ValueError("Replay must own separate model modules and tensors")
                if any(id(parameter) in live_tensors for group in context.optimizer.param_groups for parameter in group["params"]):
                    raise ValueError("Replay optimizer must own separate parameters")
                if self.training_state is not None and context.training_state is not None:
                    if context.training_state is self.training_state or (
                        _training_component_ids(context.training_state) & _training_component_ids(self.training_state)
                    ):
                        raise ValueError("Replay must own separate training state objects")
                if context.scheduler is not None and context.scheduler.optimizer is not context.optimizer:
                    raise ValueError("Replay scheduler must be attached to the replay optimizer")
                if context.replay_step is None:
                    context.replay_step = self._replay_step
                if self._used_observer and context.replay_step is None:
                    raise ReplayBoundaryError("Caller-owned attempts require a replay_step callback for replay")

                return context

            self._replay = InstrumentedReplayEngine(
                self.checkpoints,
                isolated_context,
                failure_policy=self._policy,
                max_replayed_steps=self._budget,
                checkpoint_selected=self._checkpoint_selected,
            )

        try:

            if self._owns_checkpoints:
                self._stack.callback(self.checkpoints.close, raise_errors=False)
            self._metrics = self._stack.enter_context(
                (self.run_dir / "metrics.jsonl").open(
                    "x",
                    encoding="utf-8",
                )
            )
            if self._logging is not None and self._logging.buffer_bytes:
                self._metrics = BufferedMetrics(self._metrics, self._logging.buffer_bytes)

            self._events = self._stack.enter_context(
                (self.run_dir / "anomalies.jsonl").open(
                    "x",
                    encoding="utf-8",
                )
            )
            if self._logging is not None and self._logging.buffer_bytes and self._logging.metrics_interval > 1:
                self._events = BufferedMetrics(self._events, self._logging.buffer_bytes)

            config_path = self.run_dir / "config.json"

            cache = self.checkpoints.cache_statistics()

            replay_configuration = {
                "replay_strategy": self.replay_strategy.value,

                "replay_cost_model": asdict(
                    self.replay_cost_model
                ),

                "checkpoint_cache_entries": cache["max_entries"],

                "checkpoint_cache_bytes": cache["max_bytes"],
                "adaptive_checkpointing": (
                    asdict(self._adaptive_checkpointing) if self._adaptive_checkpointing is not None else None
                ),
                "max_replay_distance": self.checkpoints.max_replay_distance,
                "checkpoint_storage_budget_bytes": self.checkpoints.storage_budget_bytes,
                "max_checkpoints": self.checkpoints.max_checkpoints,
                "checkpoint_async_queue_size": self.checkpoints.async_queue_size,
            }
            if self._measure_runtime or self.checkpoints.snapshot_budget_bytes is not None or self._diagnostic_mode != "on_demand":
                replay_configuration.update(
                    checkpoint_snapshot_budget_bytes=self.checkpoints.snapshot_budget_bytes,
                    diagnostic_mode=self._diagnostic_mode, measure_runtime=self._measure_runtime,
                )
            if self._monitoring_preset:
                replay_configuration["monitoring_preset"] = self._monitoring_preset
                replay_configuration["checkpoint_on_exit"] = self._checkpoint_on_exit

            if not config_path.exists():

                self._write_json(
                    config_path,
                    {
                        "detector": self.detector.config.to_dict(),

                        "checkpoint_interval": (
                            self.checkpoints.interval
                        ),

                        "max_replayed_steps": self._budget,

                        **replay_configuration,
                    },
                )

            else:

                # Preserve externally supplied run metadata.
                configuration = json.loads(
                    config_path.read_text(encoding="utf-8")
                )

                if not isinstance(configuration, dict):
                    raise ValueError(
                        "config.json must contain a JSON object"
                    )

                configuration.update(replay_configuration)

                self._write_json(
                    config_path,
                    configuration,
                )

            self._save_checkpoint(0, None, required=True)

            self._monitor = self._stack.enter_context(
                TrainingMonitor(
                    self.model,
                    self.run_id,
                    retain_history=False,
                    measure_runtime=self._measure_runtime,
                )
            )

            self._phase = "running"

            self._write_status()

        except BaseException:

            self._stack.close()

            self._phase = "failed"

            raise

        return self

    def __exit__(
        self,
        exc_type,
        exc,
        _traceback,
    ) -> None:

        try:
            try:
                if self.latest_metrics is not None and self.latest_metrics.step != self._last_logged_metric_step:
                    self._write_metric(self.latest_metrics)
                self._metrics.flush()
                self._events.flush()
                self._collect_checkpoints(wait=True)
                if exc_type is not None:
                    self._phase = "failed"
                elif self._phase == "running":
                    if self._checkpoint_on_exit and self.last_completed_step != self._last_checkpoint_requested:
                        self._save_checkpoint(self.last_completed_step, self.latest_metrics.epoch)
                        self._collect_checkpoints(wait=True)
                    self._phase = "completed"
                self._write_status()
            finally:
                self._release_suspicion_anchor()
                self._stack.close()
        except BaseException as error:
            if exc is None:
                raise
            exc.add_note(f"TrainBisect cleanup failed: {error}")

    def _live_context(self) -> ReplayContext:
        return ReplayContext(
            self.model, self.optimizer, self.detector, self._source, self.loss_fn, self.run_id,
            scheduler=self.scheduler, training_state=self.training_state, replay_step=self._replay_step,
        )

    def _require_running(self) -> None:
        if self._phase != "running":
            raise RuntimeError("Training attempts require an active, running TrainBisect session")
        if self._observing:
            raise RuntimeError("Finish the open attempt before starting another")

    @contextmanager
    def observe_step(
        self,
        inputs: Tensor,
        targets: Tensor,
        *,
        epoch: int = 1,
        batch_id: int | str | None = None,
        sample_ids: Tensor | Sequence[int] | None = None,
        micro_batch_id: int | str | None = None,
    ) -> Iterator[StepObserver]:
        """Observe a micro-batch in a caller-owned training loop.

        Enter before forward and call the yielded observer once before an
        optimizer update. Honor its stop decision and finish any permitted
        scaler, optimizer and scheduler work before leaving the context.
        """
        self._require_running()
        self._observing = self._used_observer = True
        step = self.last_completed_step + 1
        batch = ReplayBatch(inputs, targets, sample_ids, epoch, batch_id, micro_batch_id)
        started = perf_counter()
        try:
            self._source.before_step(step, self.optimizer)
            with StepObserver(
                batch, step, self.detector, self._monitor, optimizer=self.optimizer, loss_fn=self.loss_fn,
                training_state=self.training_state, failure_policy=self._policy,
            ) as observe:
                try:
                    yield observe
                except BaseException as error:
                    self._log_interrupted_attempt(observe, error)
                    raise
                observation = observe.observation
            if self.training_state is not None and not observation.should_stop:
                self.training_state.advance(observation.metrics)
            self._finish_attempt(observation, started)
        except BaseException:
            if self._phase in {"running", "investigating"}:
                self._phase = "failed"
            raise
        finally:
            self._observing = False

    def step(
        self,
        inputs: Tensor,
        targets: Tensor,
        *,
        epoch: int = 1,
        batch_id: int | str | None = None,
        sample_ids: Tensor | Sequence[int] | None = None,
        micro_batch_id: int | str | None = None,
    ) -> TrainingStep:
        self._require_running()
        started = perf_counter()
        step = self.last_completed_step + 1
        batch = ReplayBatch(inputs, targets, sample_ids, epoch, batch_id, micro_batch_id)
        self._source.before_step(step, self.optimizer)
        if self._replay_step is not None or self.training_state is not None:
            self._observing = True
            try:
                observation = run_training_attempt(
                    self._live_context(), batch, step, self._monitor, failure_policy=self._policy,
                    on_interruption=self._log_interrupted_attempt,
                )
            except BaseException:
                self._phase = "failed"
                raise
            finally:
                self._observing = False
            return self._finish_attempt(observation, started)

        self.optimizer.zero_grad(set_to_none=True)
        observation = observe_batch(
            batch,
            step,
            self.model,
            self.loss_fn,
            self.detector,
            self._monitor,
            optimizer=self.optimizer,
        )
        return self._finish_attempt(observation, started, update=self._legacy_update)

    def _legacy_update(self) -> None:
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()

    def _log_observation(self, observation: StepObservation) -> bool:
        started = perf_counter() if self._measure_runtime else 0.0
        self.latest_metrics = observation.metrics
        step = observation.metrics.step
        interval = self._logging.metrics_interval if self._logging is not None else 1
        if step == 1 or step % interval == 0 or observation.anomalies:
            self._write_metric(observation.metrics)

        stopping_flags = observation.stopping
        if stopping_flags is None:
            stopping_flags = tuple(self._policy(anomaly) for anomaly in observation.anomalies)
        for anomaly, stopping in zip(observation.anomalies, stopping_flags, strict=True):
            metadata = {}
            if self.detector.config.rules is not None:
                metadata = {
                    "detector_version": self.detector.config.mode,
                    "detected_at": datetime.now(timezone.utc).isoformat(),
                    "triggered_rules": [(anomaly.details or {}).get("rule_id", anomaly.anomaly_type)],
                    "monitoring_mode": observation.metrics.monitoring_mode,
                }
            self._events.write(
                json.dumps(
                    {
                        **anomaly.to_dict(),
                        "stopping": stopping,
                        **metadata,
                    },
                    allow_nan=False,
                ) + "\n"
            )
        if started:
            self._runtime["metric_seconds"] += observation.metric_seconds
            self._runtime["detector_seconds"] += observation.detector_seconds
            self._runtime["logging_seconds"] += perf_counter() - started
        return any(stopping_flags)

    def _write_metric(self, metrics: TrainingMetrics) -> None:
        self._metrics.write(json.dumps(metrics.to_dict(), allow_nan=False) + "\n")
        self._last_logged_metric_step = metrics.step

    def _log_interrupted_attempt(self, observe: StepObserver, error: BaseException) -> None:
        try:
            observation = observe.observation
        except RuntimeError:
            return
        observation.metrics.optimizer_updated = None
        observation.metrics.optimizer_updates = None
        try:
            self._log_observation(observation)
        except Exception as log_error:
            error.add_note(f"Could not persist the interrupted observation: {log_error}")

    def _finish_attempt(
        self, observation: StepObservation, started: float, *, update: Callable[[], None] | None = None,
    ) -> TrainingStep:
        stop = self._log_observation(observation)
        step = observation.metrics.step
        if observation.metrics.monitoring_tier is not None:
            self._record_tier("diagnosis" if stop else observation.metrics.monitoring_tier, step)
            self._monitor_counts["suspicious_signals"] += len(observation.suspicious_signals)
            self._monitor_counts["warnings"] += sum(report.severity == "warning" for report in observation.anomalies)
            self._monitor_counts["confirmed_faults"] += int(stop)
        adaptive = self._adaptive_checkpointing
        if adaptive is not None and adaptive.prioritize_suspicion:
            mode, _ = self.detector.monitoring_collection(step + 1)
            if observation.anomalies:
                self._checkpoint_warning_streak = min(adaptive.warning_patience, self._checkpoint_warning_streak + 1)
            else:
                self._checkpoint_warning_streak = 0
            investigating = mode in {"investigation", "recovery"}
            suspicious = (
                stop or self._checkpoint_warning_streak >= adaptive.warning_patience
                or (investigating and (adaptive.warning_patience == 1 or self._suspicious))
            )
            if suspicious and not self._suspicious:
                for candidate in reversed(self.checkpoints.checkpoint_steps):
                    if self.checkpoints.hold(candidate):
                        self._suspicion_anchor = candidate
                        break
            elif not suspicious and self._suspicious:
                self._release_suspicion_anchor()
            self._suspicious = suspicious

        if stop:

            self._metrics.flush()
            self._events.flush()

            self._phase = "investigating"

            self._mark("anomaly_detected")
            self._collect_checkpoints(wait=True)
            if self._last_checkpoint:
                try:
                    self.checkpoints.protect(self._last_checkpoint)
                except (OSError, ValueError) as error:
                    self._record_checkpoint_error(self._last_checkpoint, error)

            started = perf_counter()

            # Forward public replay configuration.
            self.report = diagnose_stop(
                self._replay,
                observation,
                root_cause_config=self._root_config,
                counterfactual_config=self._counter_config,
                diagnosis_budget=self._diagnosis_budget,
                preceding_anomalies=tuple(
                    anomaly for anomaly in self._recent_anomalies
                    if step - anomaly.step <= 5 and anomaly.anomaly_type == "learning_rate_shift"
                ),
                progress=self._mark,
                replay_strategy=self.replay_strategy,
                replay_cost_model=self.replay_cost_model,
                checkpoint_interval=self._checkpoint_interval(),
                diagnose=self._diagnostic_mode == "on_demand",
            )

            self.diagnosis_seconds = (
                perf_counter() - started
            )

            self._write_json(
                self.run_dir / "diagnostic.json",
                self.report.to_dict(),
            )

            self._phase = "stopped"

            self._mark("investigation_finished")

        else:

            self._recent_anomalies.extend(
                observation.anomalies
            )

            if update is not None:
                update()
            self.last_completed_step = step
            if self._adaptive_checkpointing is not None:
                self._step_seconds = self._update_average(self._step_seconds, perf_counter() - started)
            self._collect_checkpoints()

            checkpoint_interval = self._checkpoint_interval()
            if self._measure_runtime and (not self._interval_changes or self._interval_changes[-1]["interval"] != checkpoint_interval):
                self._interval_changes.append({"step": step, "interval": checkpoint_interval})
            if step - self._last_checkpoint_requested >= checkpoint_interval:

                self._save_checkpoint(
                    step,
                    observation.metrics.epoch,
                )

                self._metrics.flush()
                self._events.flush()

                interval = self._logging.status_interval if self._logging is not None else 0
                if step - self._last_status_step >= interval:
                    self._write_status()
            elif self._logging is not None and step - self._last_status_step >= self._logging.status_interval:
                self._metrics.flush()
                self._events.flush()
                self._write_status()

        self.latest_attempt = TrainingStep(
            observation.metrics,
            observation.anomalies,
            stop,
            self.report,
        )
        return self.latest_attempt

    def replay_self_test(self, target_step: int, *, compare_live: bool = False) -> ReplayFidelityResult:
        """Compare two isolated replays and optionally the current live state."""
        if self._observing:
            raise RuntimeError("Finish the open attempt before testing replay fidelity")
        if self._replay is None:
            return ReplayFidelityResult("inconclusive", "No replay batch source or factory was supplied.", 0)
        if compare_live and (self._phase not in {"running", "completed"} or target_step != self.last_completed_step):
            raise ValueError("Live comparison requires the last completed attempt in a healthy session")
        self._collect_checkpoints(wait=True)
        try:
            expected = fingerprint_replay_context(self._live_context()) if compare_live else None
        except (RuntimeError, ValueError, TypeError) as error:
            return ReplayFidelityResult("inconclusive", str(error), 0)
        return self_test_replay(
            self.checkpoints, self._replay.context_factory, target_step, failure_policy=self._policy,
            max_replayed_steps=self._budget, expected_state=expected,
        )

    def _save_checkpoint(
        self,
        step: int,
        epoch: int | None,
        *,
        required: bool = False,
    ) -> None:

        options = {}

        if self.scheduler is not None:
            options["scheduler"] = self.scheduler

        if epoch is not None:
            options["epoch"] = epoch
        if self.training_state is not None:
            options["training_state"] = self.training_state

        args = (self.model, self.optimizer, self.detector, step, None)
        self._last_checkpoint_requested = step
        started = perf_counter() if self._measure_runtime else 0.0
        try:
            if self.checkpoints.async_queue_size and not required:
                if len(self._pending_checkpoints) >= self.checkpoints.effective_async_capacity:
                    self._consume_checkpoint(measure=False)
                future = self.checkpoints.save_async(*args, **options)
                self._pending_checkpoints.append((step, future))
            else:
                self.checkpoints.save(*args, **options)
                self._checkpoint_written(step)
        except CheckpointBudgetError as error:
            self._record_checkpoint_error(step, error)
            if required:
                raise
        finally:
            if started:
                self._runtime["checkpoint_blocking_seconds"] += perf_counter() - started

    def _checkpoint_written(self, step: int) -> None:
        self._last_checkpoint = step
        if self._adaptive_checkpointing is not None:
            stats = self.checkpoints.last_checkpoint_stats
            if stats.get("step") == step:
                cost = stats["capture_seconds"] + stats["persistence_seconds"]
                self._save_seconds = self._update_average(self._save_seconds, cost)

    @staticmethod
    def _update_average(average: float | None, observation: float) -> float:
        return observation if average is None else average * 0.8 + observation * 0.2

    def _checkpoint_interval(self) -> int:
        distance = self.checkpoints.max_replay_distance
        interval = self.checkpoints.interval
        if self._adaptive_checkpointing is not None:
            return self._adaptive_checkpointing.interval(
                initial_interval=interval, step_seconds=self._step_seconds, save_seconds=self._save_seconds,
                replay_step_ms=self.replay_cost_model.step_ms, max_replay_distance=distance,
                suspicious=self._suspicious,
            )
        return interval if distance is None else min(interval, max(1, distance))

    def _consume_checkpoint(self, *, measure: bool = True) -> None:
        started = perf_counter() if measure and self._measure_runtime else 0.0
        step, future = self._pending_checkpoints.popleft()
        try:
            future.result()
        except Exception as error:
            self._record_checkpoint_error(step, error)
        else:
            self._checkpoint_written(step)
        finally:
            self.checkpoints.acknowledge(future)
            if started:
                self._runtime["checkpoint_blocking_seconds"] += perf_counter() - started

    def _collect_checkpoints(self, *, wait: bool = False) -> None:
        while self._pending_checkpoints and (wait or self._pending_checkpoints[0][1].done()):
            self._consume_checkpoint()

    def _record_checkpoint_error(self, step: int, error: Exception) -> None:
        self._checkpoint_errors.append({"step": step, "error": type(error).__name__, "message": str(error)})

    def _release_suspicion_anchor(self) -> None:
        if self._suspicion_anchor is not None:
            self.checkpoints.release(self._suspicion_anchor)
            self._suspicion_anchor = None

    def _record_tier(self, tier: str, step: int) -> None:
        if tier != self._tier:
            self._tier_events.append({"step": step, "from": self._tier, "to": tier})
            self._monitor_counts["tier_changes"] += int(self._tier is not None)
            self._tier = tier

    def runtime_statistics(self) -> dict:
        storage = self.checkpoints.storage_statistics()
        replay = self.report.replay_performance if self.report is not None else None
        adaptive = self._adaptive_checkpointing is not None
        asynchronous = bool(self.checkpoints.async_queue_size)
        return {
            **self._runtime, "checkpoint_storage": storage,
            "checkpoint_writes": self.checkpoints.runtime_statistics(),
            "checkpoint_interval": self._checkpoint_interval(),
            "checkpoint_strategy": f"{'adaptive' if adaptive else 'fixed'}_{'async' if asynchronous else 'sync'}",
            "pending_writes": sum(not future.done() for _, future in self._pending_checkpoints),
            "interval_changes": list(self._interval_changes),
            "replay": replay.to_dict() if replay is not None else None,
            "diagnosis_seconds": self.diagnosis_seconds,
            **({"monitoring_signals": self._monitor_counts.copy()} if self._tier else {}),
        }

    def _checkpoint_selected(
        self,
        path: Path,
    ) -> None:

        first = self._selected_checkpoint is None

        self._selected_checkpoint = path.name

        if first:

            self._mark("checkpoint_selected")
            self._mark("replay_started")
            self._mark("localizing")

    def _mark(
        self,
        stage: str,
    ) -> None:

        self._stages.append({
            "stage": stage,
            "step": self.latest_metrics.step,
        })

        self._write_status()

    def _write_status(self) -> None:

        self._last_status_step = self.last_completed_step
        self._write_json(
            self.run_dir / "status.json",
            {
                "run_id": self.run_id,

                "phase": self._phase,

                "detector_mode": self.detector.config.mode,

                "last_completed_step": self.last_completed_step,

                "current_step": (
                    self.latest_metrics.step
                    if self.latest_metrics is not None
                    else 0
                ),

                "current_epoch": (
                    self.latest_metrics.epoch
                    if self.latest_metrics is not None
                    else None
                ),

                "detected_step": (
                    self.latest_metrics.step
                    if self._stages
                    else None
                ),

                "diagnosis_seconds": self.diagnosis_seconds,

                "localization_status": (
                    self.report.localization_status
                    if self.report is not None
                    else None
                ),

                "diagnosis_status": (
                    self.report.diagnosis_status
                    if self.report is not None
                    else None
                ),

                "selected_checkpoint": self._selected_checkpoint,

                "investigation_stages": self._stages,
                "checkpoint_errors": self._checkpoint_errors,
                **({"monitoring_preset": self._monitoring_preset, "monitoring_tier": self._tier,
                    "tier_events": list(self._tier_events), "monitoring_signals": self._monitor_counts.copy()}
                   if self._monitoring_preset or self._tier else {}),
                **({"monitoring_mode": self.latest_metrics.monitoring_mode if self.latest_metrics else None,
                    "runtime": self.runtime_statistics()} if self._measure_runtime else {}),

                "checkpoints": sorted(
                    path.relative_to(self.run_dir).as_posix()
                    if path.is_relative_to(self.run_dir)
                    else path.name

                    for path in self.checkpoints.checkpoint_dir.glob(
                        "checkpoint_*.pt"
                    )
                ),
            },
        )

    @staticmethod
    def _write_json(
        path: Path,
        payload: dict,
    ) -> None:

        with NamedTemporaryFile(
            dir=path.parent,
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as stream:

            temporary = Path(stream.name)

            try:

                stream.write(
                    json.dumps(
                        payload,
                        indent=2,
                        allow_nan=False,
                    ) + "\n"
                )

            except BaseException:

                stream.close()

                temporary.unlink(missing_ok=True)

                raise

        try:

            for attempt in range(6):
                try:
                    temporary.replace(path)
                    break
                except PermissionError as error:
                    # A Windows dashboard reader can briefly lock the previous file.
                    if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 5:
                        raise
                    sleep(0.002 * 2**attempt)

        finally:
            temporary.unlink(missing_ok=True)
