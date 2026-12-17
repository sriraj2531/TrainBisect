"""Application services for accessing TrainBisect runs."""

from collections.abc import Iterator
import json
from pathlib import Path
from typing import Any
import logging
import math
import os
from threading import Lock

from trainbisect.bisect import BisectionEngine, BisectionResult
from trainbisect.checkpoint import CheckpointIntegrityError, CheckpointManager
from trainbisect.checkpoint_index import CheckpointIndex
from trainbisect.replay import ReplayBudgetExceeded, ReplayEngine, is_failure
from trainbisect.replay_probe import ReplayProbe

from backend.registry import (
    ExperimentRegistry,
    create_default_registry,
)
from backend.digit_replay import digit_replay


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_RUNS_DIRECTORY = PROJECT_ROOT / "runs"

logger = logging.getLogger(__name__)

REPLAY_LOCK = Lock()
RUN_ARTIFACTS = ("metrics.jsonl", "anomalies.jsonl", "diagnostic.json")


def _is_direct_path(path: Path) -> bool:
    """Exclude symlinks, junctions, and filesystem aliases."""
    try:
        return not path.is_symlink() and path.resolve() == path
    except (OSError, RuntimeError):
        return False


def _valid_run_id(run_id: str) -> bool:
    return (
        bool(run_id)
        and run_id not in {".", ".."}
        and not any(character in run_id for character in "/\\:")
        and all(character.isprintable() for character in run_id)
    )


def _checkpoint_name(value: object) -> str | None:
    if isinstance(value, str) and CheckpointIndex.PATTERN.fullmatch(value):
        return value
    return None


class RunNotFoundError(Exception):
    """Raised when a requested training run does not exist."""
    


class ArtifactNotFoundError(Exception):
    """Raised when a required training artifact is missing."""


class ArtifactReadError(Exception):
    """Raised when a training artifact cannot be read or parsed."""

class ReplayUnavailableError(Exception):
    """Raised when a stored run cannot be replayed."""


class InvalidReplayRangeError(Exception):
    """Raised when the requested replay interval is invalid."""


class ReplayExecutionError(Exception):
    """Raised when replay execution fails."""


class ReplayConsistencyError(Exception):
    """Raised when replay results cannot be independently verified."""

class RunService:
    """Discover and retrieve stored training runs."""

    def __init__(
        self,
        runs_directory: str | Path | None = None,
    ) -> None:
        root = os.getenv("TRAINBISECT_RUNS_DIR", str(DEFAULT_RUNS_DIRECTORY)) if runs_directory is None else runs_directory
        self.runs_directory = Path(root).resolve()

    @staticmethod
    def _is_run_directory(directory: Path) -> bool:
        """Check whether a directory contains training artifacts."""

        return directory.is_dir() and (any(
            path.is_file() and _is_direct_path(path)
            for path in (directory / filename for filename in RUN_ARTIFACTS)
        ) or (
            directory.name.startswith("dashboard-")
            and (directory / "config.json").is_file()
            and _is_direct_path(directory / "config.json")
        ))

    def list_runs(self) -> list[str]:
        """Return the identifiers of available training runs."""

        if not self.runs_directory.exists():
            return []

        return sorted(
            directory.name
            for directory in self.runs_directory.iterdir()
            if _valid_run_id(directory.name) and _is_direct_path(directory)
            and self._is_run_directory(directory)
        )

    def get_run_directory(self, run_id: str) -> Path:
        """Resolve the directory belonging to a training run."""

        if not _valid_run_id(run_id):
            raise RunNotFoundError("Invalid run identifier")

        directory = self.runs_directory / run_id

        if not _is_direct_path(directory) or not self._is_run_directory(directory):
            raise RunNotFoundError(
                f"Training run '{run_id}' was not found"
            )

        return directory
    
    def _get_artifact(
        self,
        run_id: str,
        filename: str,
    ) -> Path:
        """Locate a required artifact belonging to a run."""

        directory = self.get_run_directory(run_id)

        artifact = directory / filename

        if not _is_direct_path(artifact):
            raise ArtifactReadError(
                f"Invalid artifact location: {filename}"
            )

        if not artifact.is_file():
            raise ArtifactNotFoundError(
                f"Artifact '{filename}' is missing "
                f"from run '{run_id}'"
            )

        return artifact
    
    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        """Read a JSON file containing an object."""

        try:
            with path.open("r", encoding="utf-8") as file:
                data = json.load(
                            file,
                            parse_constant=reject_json_constant,
                            parse_float=parse_finite_float,
                        )

        except (OSError, UnicodeError, ValueError) as error:
            raise ArtifactReadError(
                f"Unable to read JSON artifact '{path.name}'"
            ) from error

        if not isinstance(data, dict):
            raise ArtifactReadError(
                f"Expected a JSON object in '{path.name}'"
            )

        return data
    
    @staticmethod
    def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
        """Stream training records from a JSON Lines file."""

        try:
            with path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, start=1):

                    line = line.strip()

                    if not line:
                        continue

                    try:
                        record = json.loads(
                                    line,
                                    parse_constant=reject_json_constant,
                                    parse_float=parse_finite_float,
                                )

                    except ValueError as error:
                        raise ArtifactReadError(
                            f"Invalid JSON in '{path.name}' "
                            f"at line {line_number}"
                        ) from error

                    if not isinstance(record, dict):
                        raise ArtifactReadError(
                            f"Expected a JSON object in "
                            f"'{path.name}' at line {line_number}"
                        )

                    yield record

        except (OSError, UnicodeError) as error:
            raise ArtifactReadError(
                f"Unable to read JSONL artifact '{path.name}'"
            ) from error

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        return list(RunService._iter_jsonl(path))

    def iter_metrics(self, run_id: str) -> Iterator[dict[str, Any]]:
        return self._iter_jsonl(self._get_artifact(run_id, "metrics.jsonl"))

    def iter_anomalies(self, run_id: str) -> Iterator[dict[str, Any]]:
        return self._iter_jsonl(self._get_artifact(run_id, "anomalies.jsonl"))
    
    def get_metrics(
        self,
        run_id: str,
    ) -> list[dict[str, Any]]:
        """Return recorded training metrics."""

        path = self._get_artifact(
            run_id,
            "metrics.jsonl",
        )

        return self._read_jsonl(path)

    def get_anomalies(
        self,
        run_id: str,
    ) -> list[dict[str, Any]]:
        """Return recorded anomaly events."""

        path = self._get_artifact(
            run_id,
            "anomalies.jsonl",
        )

        return self._read_jsonl(path)

    def get_report(
        self,
        run_id: str,
    ) -> dict[str, Any]:
        """Return the stored diagnostic report."""

        path = self._get_artifact(
            run_id,
            "diagnostic.json",
        )

        return self._read_json(path)
    
    def get_run_config(self, run_id: str) -> dict[str, Any]:
        """Read a run's declarative configuration when it exists."""
        try:
            path = self._get_artifact(run_id, "config.json")
        except ArtifactNotFoundError:
            return {}
        return self._read_json(path)

    def get_digit_replay_plans(self, run_id: str, adapter: str) -> tuple[dict, dict | None]:
        batches = self._read_json(self._get_artifact(run_id, "batch_plan.json"))
        faults = (
            self._read_json(self._get_artifact(run_id, "replay_plan.json"))
            if adapter == "digit-faults" else None
        )
        return batches, faults

    def get_status(self, run_id: str) -> dict[str, Any]:
        summary = self.get_run(run_id)
        try:
            recorded = self._read_json(self._get_artifact(run_id, "status.json"))
        except ArtifactNotFoundError:
            recorded = {}
        config = self.get_run_config(run_id)
        detector = config.get("detector") or {}
        if not isinstance(detector, dict):
            raise ArtifactReadError("Invalid detector configuration")
        phase = recorded.get("phase")
        if phase is None:
            phase = "stopped" if summary["has_report"] else "running" if config.get("managed_run") else "unknown"
            if phase == "unknown" and "last_completed_step" in recorded:
                phase = "completed"
        fields = (
            "last_completed_step", "current_step", "current_epoch", "detected_step",
            "diagnosis_seconds", "localization_status", "diagnosis_status",
        )
        extra = {key: recorded[key] for key in ("monitoring_mode", "runtime", "error", "monitoring_preset",
                                                "monitoring_tier", "tier_events", "monitoring_signals")
                 if key in recorded}
        if config.get("fault_step") is not None:
            extra["fault_step"] = config["fault_step"]
        checkpoints = recorded.get("checkpoints", [])
        if not isinstance(checkpoints, list):
            raise ArtifactReadError("Invalid checkpoints in status.json")
        return {
            **extra,
            **{key: recorded.get(key) for key in fields},
            "run_id": run_id,
            "phase": phase,
            "detector_mode": recorded.get("detector_mode", detector.get("mode")),
            "detector_config": detector or None,
            "investigation_stages": recorded.get("investigation_stages", []),
            "selected_checkpoint": _checkpoint_name(recorded.get("selected_checkpoint")),
            "checkpoints": [name for item in checkpoints if (name := _checkpoint_name(item)) is not None],
            "checkpoint_count": summary["checkpoint_count"],
            "has_report": summary["has_report"],
            "experiment_id": config.get("experiment_id"),
        }

    def get_run(
        self,
        run_id: str,
    ) -> dict[str, Any]:
        """Return a summary of a stored training run."""

        directory = self.get_run_directory(run_id)

        artifacts = {}

        for filename in RUN_ARTIFACTS:
            path = directory / filename

            artifacts[filename] = (
                path.is_file()
                and _is_direct_path(path)
            )

        checkpoints_directory = directory / "checkpoints"

        checkpoint_count = 0

        if (
            checkpoints_directory.is_dir()
            and _is_direct_path(checkpoints_directory)
        ):
            checkpoint_count = sum(
                1
                for path in checkpoints_directory.glob(
                    "checkpoint_*.pt"
                )
                if _checkpoint_name(path.name) and path.is_file() and _is_direct_path(path)
            )

        return {
            "run_id": directory.name,
            "has_metrics": artifacts["metrics.jsonl"],
            "has_anomalies": artifacts["anomalies.jsonl"],
            "has_report": artifacts["diagnostic.json"],
            "checkpoint_count": checkpoint_count,
        }
        

class DebugService:
    """Coordinate replay-based failure localization."""

    def __init__(
        self,
        run_service: RunService | None = None,
        registry: ExperimentRegistry | None = None,
    ) -> None:

        self.run_service = (
            run_service
            if run_service is not None
            else RunService()
        )

        self.registry = (
            registry
            if registry is not None
            else create_default_registry()
        )

    def _get_checkpoint_directory(
        self,
        run_id: str,
    ) -> Path:
        """Locate checkpoints required for replay."""

        directory = self.run_service.get_run_directory(
            run_id
        )

        checkpoint_directory = directory / "checkpoints"

        if (
            not checkpoint_directory.is_dir()
            or not _is_direct_path(checkpoint_directory)
        ):
            raise ReplayUnavailableError(
                f"Checkpoints are unavailable for run '{run_id}'"
            )

        for path in checkpoint_directory.glob("checkpoint_*.pt"):
            if not _is_direct_path(path):
                raise ReplayUnavailableError(
                    "Invalid checkpoint location"
                )

        initial_checkpoint = (
            checkpoint_directory / "checkpoint_000000.pt"
        )

        if not initial_checkpoint.is_file():
            raise ReplayUnavailableError(
                "Initial checkpoint is missing"
            )

        return checkpoint_directory

    def _get_experiment_id(
        self,
        run_id: str,
    ) -> str:
        """Retrieve the internal experiment identifier."""

        metrics = self.run_service.get_metrics(run_id)

        if not metrics:
            raise ReplayUnavailableError(
                "Training metrics are unavailable"
            )

        experiment_id = metrics[0].get("run_id")

        if (
            not isinstance(experiment_id, str)
            or not experiment_id
        ):
            raise ReplayUnavailableError(
                "Experiment identifier is missing"
            )

        if any(
            record.get("run_id") != experiment_id
            for record in metrics
        ):
            raise ReplayUnavailableError(
                "Inconsistent experiment identifiers"
            )

        return experiment_id

    def _get_maximum_step(
        self,
        run_id: str,
    ) -> int:
        """Determine the maximum recorded training step."""

        metrics = self.run_service.get_metrics(run_id)

        steps = [
            record.get("step")
            for record in metrics
        ]

        if not steps or any(
            type(step) is not int or step < 1
            for step in steps
        ):
            raise ReplayUnavailableError(
                "Valid training steps are unavailable"
            )

        return max(steps)

    def bisect(
        self,
        run_id: str,
        start_step: int,
        end_step: int,
    ) -> BisectionResult:
        """Execute and verify replay-based failure localization."""

        if (
            type(start_step) is not int
            or type(end_step) is not int
            or start_step < 0
            or end_step <= start_step
        ):
            raise InvalidReplayRangeError(
                "Expected 0 <= start_step < end_step"
            )

        experiment_id = self._get_experiment_id(run_id)
        manifest = self.run_service.get_run_config(run_id)
        failure_policy = is_failure
        if manifest.get("experiment_id") == "digit-mlp":
            try:
                batch_plan, fault_plan = self.run_service.get_digit_replay_plans(run_id, manifest["replay_adapter"])
                data_dir = Path(os.getenv("TRAINBISECT_DATA_DIR") or (PROJECT_ROOT / "data")).resolve()
                context_factory, failure_policy = digit_replay(
                    experiment_id, manifest, batch_plan, fault_plan, data_dir,
                )
            except (ArtifactNotFoundError, OSError, RuntimeError, KeyError, TypeError, ValueError) as error:
                raise ReplayUnavailableError("Unable to reconstruct the saved digit run and its replay settings") from error
        else:
            context_factory = self.registry.get_factory(experiment_id)

        maximum_step = self._get_maximum_step(run_id)

        if end_step > maximum_step:
            raise InvalidReplayRangeError(
                f"End step cannot exceed recorded step "
                f"{maximum_step}"
            )

        checkpoint_directory = (
            self._get_checkpoint_directory(run_id)
        )

        checkpoint_manager = CheckpointManager(
            checkpoint_dir=checkpoint_directory,
            trusted_legacy=False,
        )

        replay_engine = ReplayEngine(
            checkpoint_manager=checkpoint_manager,
            context_factory=context_factory,
            failure_policy=failure_policy,
            max_replayed_steps=10_000,
        )

        probe = ReplayProbe(replay_engine)

        engine = BisectionEngine(probe)

        with REPLAY_LOCK:
            try:
                # Independently verify the lower boundary.
                lower = replay_engine.replay_to(
                    start_step,
                    from_initial=True,
                )

                if lower.failed:
                    raise InvalidReplayRangeError(
                        "Start step must be healthy"
                    )

                # Execute actual checkpoint-assisted bisection.
                result = engine.bisect(
                    low=start_step,
                    high=end_step,
                )

                # Independently verify the result from step zero.
                verification = replay_engine.replay_to(
                    end_step,
                    from_initial=True,
                )

                if (
                    result.failure_found != verification.failed
                    or result.first_failing_step
                    != verification.first_anomaly
                ):
                    raise ReplayConsistencyError(
                        "Bisection result does not match "
                        "independent replay"
                    )

                return result

            except (
                InvalidReplayRangeError,
                ReplayConsistencyError,
            ):
                raise

            except ReplayBudgetExceeded as error:
                raise ReplayUnavailableError(str(error)) from error

            except CheckpointIntegrityError as error:
                raise ReplayUnavailableError("A checkpoint could not be safely verified for replay") from error

            except Exception as error:
                logger.exception(
                    "Replay failed for run %s",
                    run_id,
                )

                raise ReplayExecutionError(
                    "Unable to execute training replay"
                ) from error
                

def reject_json_constant(value: str) -> None:
    """Reject non-standard JSON numeric constants."""

    raise ValueError(
        f"Invalid JSON numeric constant: {value}"
    )


def parse_finite_float(value: str) -> float:
    """Parse a JSON number and reject non-finite results."""

    number = float(value)

    if not math.isfinite(number):
        raise ValueError(
            "JSON number must be finite"
        )

    return number


class DashboardService:
    """Aggregate training run information for the dashboard."""

    def __init__(
        self,
        run_service: RunService | None = None,
        registry: ExperimentRegistry | None = None,
    ) -> None:

        self.run_service = (
            run_service
            if run_service is not None
            else RunService()
        )

        self.registry = (
            registry
            if registry is not None
            else create_default_registry()
        )

    def get_overview(self) -> dict[str, Any]:
        """Return aggregate dashboard information."""

        run_ids = self.run_service.list_runs()

        runs = [
            self.run_service.get_run(run_id)
            for run_id in run_ids
        ]

        summary = {
            "total_runs": len(runs),

            "runs_with_metrics": sum(
                run["has_metrics"]
                for run in runs
            ),

            "runs_with_anomalies": sum(
                run["has_anomalies"]
                for run in runs
            ),

            "runs_with_reports": sum(
                run["has_report"]
                for run in runs
            ),

            "total_checkpoints": sum(
                run["checkpoint_count"]
                for run in runs
            ),
        }

        return {
            "summary": summary,
            "runs": runs,
            "supported_experiments": (
                self.registry.list_experiments()
            ),
        }
