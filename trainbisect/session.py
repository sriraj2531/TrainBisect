"""Public training-loop integration for PyTorch users."""

from collections import deque
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from time import perf_counter
from typing import Self

import torch
from torch import Tensor, nn
from .instrumented_replay import InstrumentedReplayEngine
from .anomaly_detector import AnomalyDetector, DetectorConfig
from .checkpoint import CheckpointManager
from .counterfactual import CounterfactualConfig
from .debugger import diagnose_stop
from .monitor import TrainingMonitor

from .replay import (
    FailurePolicy,
    ReplayBatch,
    ReplayContext,
    ReplayEngine,
    is_failure,
    observe_batch,
)

from .replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
)

from .report import DiagnosticReport
from .root_cause import RootCauseConfig
from .schemas import AnomalyReport, TrainingMetrics


@dataclass(frozen=True)
class TrainingStep:
    """Observed training attempt and its update decision."""

    metrics: TrainingMetrics
    anomalies: list[AnomalyReport]
    should_stop: bool
    report: DiagnosticReport | None = None


@dataclass(frozen=True)
class _BatchSource:

    reader: Callable[[int], ReplayBatch]

    schedule: Callable[
        [int, torch.optim.Optimizer], None
    ] | None

    def batch_at(self, step: int) -> ReplayBatch:
        return self.reader(step)

    def before_step(
        self,
        step: int,
        optimizer: torch.optim.Optimizer,
    ) -> None:

        if self.schedule is not None:
            self.schedule(step, optimizer)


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
        checkpoint_interval: int = 25,
        replay_batch: Callable[[int], ReplayBatch] | None = None,
        before_step: Callable[
            [int, torch.optim.Optimizer], None
        ] | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        replay_factory: Callable[[], ReplayContext] | None = None,
        max_replayed_steps: int = 10_000,
        failure_policy: FailurePolicy = is_failure,
        root_cause_config: RootCauseConfig | None = None,
        counterfactual_config: CounterfactualConfig | None = None,
        checkpoint_manager: CheckpointManager | None = None,
        run_id: str | None = None,

        # Replay optimization configuration.
        replay_strategy: ReplayStrategy | str = ReplayStrategy.BINARY,
        replay_cost_model: ReplayCostModel | None = None,
        checkpoint_cache_entries: int = 0,
        checkpoint_cache_bytes: int = 128 * 1024 * 1024,
    ) -> None:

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
            raise ValueError(
                "Configure caching directly on the supplied "
                "checkpoint_manager"
            )

        if run_dir is None:
            root = Path("runs")
            root.mkdir(exist_ok=True)

            run_dir = mkdtemp(
                prefix="training-",
                dir=root,
            )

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
        self._before_step = before_step
        self._replay_factory = replay_factory

        self._budget = max_replayed_steps
        self._policy = failure_policy

        self._root_config = root_cause_config
        self._counter_config = counterfactual_config

        self._stack = ExitStack()
        self._phase = "new"

        self._last_checkpoint = 0

        self._selected_checkpoint: str | None = None

        self._stages: list[dict] = []

        self._recent_anomalies: deque[AnomalyReport] = deque(
            maxlen=64
        )

        self._replay: ReplayEngine | None = None

        self.last_completed_step = 0

        self.latest_metrics: TrainingMetrics | None = None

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

            template = deepcopy((
                self.model,
                self.optimizer,
                self.loss_fn,
                self.scheduler,
            ))

            source = _BatchSource(
                self._replay_batch,
                self._before_step,
            )

            def factory() -> ReplayContext:

                model, optimizer, criterion, scheduler = deepcopy(
                    template
                )

                if scheduler is not None:

                    torch.optim.lr_scheduler.LRScheduler.__init__(
                        scheduler,
                        optimizer,
                    )

                return ReplayContext(
                    model,
                    optimizer,
                    AnomalyDetector(self.detector.config),
                    source,
                    criterion,
                    self.run_id,
                    scheduler=scheduler,
                )

        if factory is not None:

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

                return context

            self._replay = InstrumentedReplayEngine(
                self.checkpoints,
                isolated_context,
                failure_policy=self._policy,
                max_replayed_steps=self._budget,
                checkpoint_selected=self._checkpoint_selected,
            )

        try:

            self._metrics = self._stack.enter_context(
                (self.run_dir / "metrics.jsonl").open(
                    "x",
                    encoding="utf-8",
                )
            )

            self._events = self._stack.enter_context(
                (self.run_dir / "anomalies.jsonl").open(
                    "x",
                    encoding="utf-8",
                )
            )

            config_path = self.run_dir / "config.json"

            cache = self.checkpoints.cache_statistics()

            replay_configuration = {
                "replay_strategy": self.replay_strategy.value,

                "replay_cost_model": asdict(
                    self.replay_cost_model
                ),

                "checkpoint_cache_entries": cache["max_entries"],

                "checkpoint_cache_bytes": cache["max_bytes"],
            }

            if not config_path.exists():

                self._write_json(
                    config_path,
                    {
                        "detector": asdict(self.detector.config),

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

            self._save_checkpoint(0, None)

            self._monitor = self._stack.enter_context(
                TrainingMonitor(
                    self.model,
                    self.run_id,
                    retain_history=False,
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
        _exc,
        _traceback,
    ) -> None:

        try:

            if exc_type is not None:

                self._phase = "failed"

            elif self._phase == "running":

                if self.last_completed_step != self._last_checkpoint:

                    self._save_checkpoint(
                        self.last_completed_step,
                        self.latest_metrics.epoch,
                    )

                self._phase = "completed"

            self._metrics.flush()
            self._events.flush()

            self._write_status()

        finally:

            self._stack.close()

    def step(
        self,
        inputs: Tensor,
        targets: Tensor,
        *,
        epoch: int = 1,
        batch_id: int | str | None = None,
        sample_ids: Tensor | Sequence[int] | None = None,
    ) -> TrainingStep:

        if self._phase != "running":
            raise RuntimeError(
                "Training attempts require an active, "
                "running TrainBisect session"
            )

        step = self.last_completed_step + 1

        if self._before_step is not None:

            self._before_step(
                step,
                self.optimizer,
            )

        self.optimizer.zero_grad(
            set_to_none=True
        )

        observation = observe_batch(
            ReplayBatch(
                inputs,
                targets,
                sample_ids,
                epoch,
                batch_id,
            ),
            step,
            self.model,
            self.loss_fn,
            self.detector,
            self._monitor,
            optimizer=self.optimizer,
        )

        self.latest_metrics = observation.metrics

        self._metrics.write(
            json.dumps(
                observation.metrics.to_dict(),
                allow_nan=False,
            ) + "\n"
        )

        stop = False

        for anomaly in observation.anomalies:

            stopping = self._policy(anomaly)

            self._events.write(
                json.dumps(
                    {
                        **anomaly.to_dict(),
                        "stopping": stopping,
                    },
                    allow_nan=False,
                ) + "\n"
            )

            stop |= stopping

        if stop:

            self._metrics.flush()
            self._events.flush()

            self._phase = "investigating"

            self._mark("anomaly_detected")

            started = perf_counter()

            # Forward public replay configuration.
            self.report = diagnose_stop(
                self._replay,
                observation,
                root_cause_config=self._root_config,
                counterfactual_config=self._counter_config,
                progress=self._mark,
                replay_strategy=self.replay_strategy,
                replay_cost_model=self.replay_cost_model,
                checkpoint_interval=self.checkpoints.interval,
            )

            self.report.preceding_anomalies = [
                anomaly
                for anomaly in self._recent_anomalies
                if (
                    step - anomaly.step <= 5
                    and anomaly.anomaly_type == "learning_rate_shift"
                )
            ]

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

            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            self.last_completed_step = step

            if step % self.checkpoints.interval == 0:

                self._save_checkpoint(
                    step,
                    epoch,
                )

                self._metrics.flush()
                self._events.flush()

                self._write_status()

        return TrainingStep(
            observation.metrics,
            observation.anomalies,
            stop,
            self.report,
        )

    def _save_checkpoint(
        self,
        step: int,
        epoch: int | None,
    ) -> None:

        options = {}

        if self.scheduler is not None:
            options["scheduler"] = self.scheduler

        if epoch is not None:
            options["epoch"] = epoch

        self.checkpoints.save(
            self.model,
            self.optimizer,
            self.detector,
            step,
            None,
            **options,
        )

        self._last_checkpoint = step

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

            temporary.replace(path)

        finally:

            temporary.unlink(missing_ok=True)