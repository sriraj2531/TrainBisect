"""Full-precision snapshots and checkpoint storage for training replay."""

import hashlib
import json
import logging
import os
import pickle
import random
import tempfile
import warnings
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, BinaryIO
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch

from .checkpoint_cache import CheckpointCache
from .checkpoint_index import CheckpointIndex
from .contracts import DetectorState
from .replay_provenance import collect_replay_environment
from .state_fingerprint import DEFAULT_CHUNK_SIZE, UnsupportedStateError

if TYPE_CHECKING:
    from .training_state import TrainingState


class CheckpointIntegrityError(ValueError):
    """A checkpoint could not be safely decoded or verified."""


class MissingCheckpointManifestError(CheckpointIntegrityError):
    """A current-format checkpoint is missing its integrity manifest."""


class LegacyCheckpointError(CheckpointIntegrityError):
    """A manifestless checkpoint requires an explicit trust decision."""


class CheckpointBudgetError(RuntimeError):
    """The storage policy cannot admit a checkpoint and preserve evidence."""


class CheckpointReplayDistanceError(ValueError):
    """No indexed checkpoint is close enough to the replay target."""


_MANIFEST_VERSION = 1
_MANIFEST_KEY = "integrity_manifest_version"
_ZIP_START_SIGNATURE = b"PK\x03\x04"
_ZIP_END_SIGNATURE = b"PK\x05\x06"
_ZIP_END_SIZE = 22
_REQUIRED_KEYS = frozenset({
    "step", "first_anomaly", "model_state_dict", "optimizer_state_dict",
    "detector_state_dict", "python_rng_state", "numpy_rng_state",
    "torch_rng_state", "model_training", "config_ref", "batch_plan_ref",
})


@dataclass
class _SnapshotMetrics:
    budget: int | None
    tensor_bytes: int = 0
    transfer_seconds: float = 0.0


def _snapshot_tensor_bytes(value: torch.Tensor) -> int:
    if value.layout == torch.sparse_coo:
        parts = (value._indices(), value._values())
    elif value.layout in {torch.sparse_csr, torch.sparse_bsr}:
        parts = (value.crow_indices(), value.col_indices(), value.values())
    elif value.layout in {torch.sparse_csc, torch.sparse_bsc}:
        parts = (value.ccol_indices(), value.row_indices(), value.values())
    else:
        parts = (value,)
    return sum(part.numel() * part.element_size() for part in parts)


def _snapshot(value, metrics: _SnapshotMetrics | None = None):
    """Copy safe state to CPU before the caller can resume model updates."""
    if type(value) in (torch.Tensor, torch.nn.Parameter):
        transfer = metrics is not None and value.device.type != "cpu"
        if metrics is not None:
            size = _snapshot_tensor_bytes(value)
            if metrics.budget is not None and metrics.tensor_bytes + size > metrics.budget:
                raise CheckpointBudgetError("Checkpoint tensor snapshot exceeds the configured memory budget")
            metrics.tensor_bytes += size
        started = perf_counter() if transfer else 0.0
        tensor = value.detach().to(device="cpu", copy=True)
        if transfer:
            metrics.transfer_seconds += perf_counter() - started
        if type(value) is torch.nn.Parameter:
            return torch.nn.Parameter(tensor, requires_grad=value.requires_grad)
        return tensor.requires_grad_(value.requires_grad)
    if type(value) in (dict, OrderedDict):
        result = type(value)((_snapshot(key, metrics), _snapshot(item, metrics)) for key, item in value.items())
        if hasattr(value, "_metadata"):
            result._metadata = _snapshot(value._metadata, metrics)
        return result
    if type(value) in (list, tuple, set, torch.Size):
        return type(value)(_snapshot(item, metrics) for item in value)
    if type(value) is bytearray:
        return value.copy()
    if value is None or type(value) in (bool, int, float, complex, str, bytes, torch.dtype, torch.device):
        return value
    raise UnsupportedStateError(
        f"Unsupported checkpoint state type: {type(value).__module__}.{type(value).__qualname__}"
    )


def _manifest_bytes(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")


def _archive_digest(stream: BinaryIO, metadata: dict) -> str:
    """Hash the archive up to the length field of its ZIP comment."""
    stream.seek(0)
    remaining = metadata["archive_bytes"] - 2
    digest = hashlib.sha256()
    while remaining:
        chunk = stream.read(min(remaining, DEFAULT_CHUNK_SIZE))
        if not chunk:
            raise CheckpointIntegrityError("Checkpoint archive is truncated")
        digest.update(chunk)
        remaining -= len(chunk)
    digest.update(_manifest_bytes(metadata))
    return digest.hexdigest()


def _read_manifest(stream: BinaryIO, *, verify: bool) -> dict | None:
    """Read the embedded manifest without deserializing the training state."""
    try:
        with ZipFile(stream) as archive:
            comment = archive.comment
            if any(name.rsplit("/", 1)[-1] == "constants.pkl" for name in archive.namelist()):
                raise CheckpointIntegrityError("TorchScript archives cannot be loaded as training checkpoints")
    except BadZipFile as error:
        stream.seek(0)
        if stream.read(2) == b"PK":
            raise CheckpointIntegrityError("Invalid checkpoint archive") from error
        return None
    if not comment:
        return None

    try:
        manifest = json.loads(comment)
        metadata = {key: manifest[key] for key in ("version", "step", "protected", "archive_bytes")}
        original_size = metadata["archive_bytes"]
        size = stream.seek(0, os.SEEK_END)
        valid = (
            type(metadata["version"]) is int and metadata["version"] == _MANIFEST_VERSION
            and type(metadata["step"]) is int and metadata["step"] >= 0
            and type(metadata["protected"]) is bool
            and type(original_size) is int and original_size >= _ZIP_END_SIZE
            and original_size + len(comment) == size
            and type(manifest["sha256"]) is str and len(manifest["sha256"]) == 64
            and _manifest_bytes({**metadata, "sha256": manifest["sha256"]}) == comment
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CheckpointIntegrityError("Invalid checkpoint integrity manifest") from error
    if not valid:
        raise CheckpointIntegrityError("Invalid checkpoint integrity manifest")

    stream.seek(original_size - _ZIP_END_SIZE)
    if stream.read(4) != _ZIP_END_SIGNATURE:
        raise CheckpointIntegrityError("Invalid checkpoint archive ending")
    if verify and _archive_digest(stream, metadata) != manifest["sha256"]:
        raise CheckpointIntegrityError("Checkpoint integrity checksum mismatch")
    return manifest


class _ArchiveWriter:
    """Hash the ZIP stream as PyTorch writes it, excluding its final two bytes."""

    def __init__(self, stream: BinaryIO):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.tail = b""
        self.size = 0

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        count = self.stream.write(view)
        if count != len(view):
            raise OSError("Incomplete checkpoint archive write")
        self.size += count
        if count >= 2:
            self.digest.update(self.tail)
            self.digest.update(view[:-2])
            self.tail = bytes(view[-2:])
        elif count:
            self.digest.update(self.tail[:-1])
            self.tail = self.tail[-1:] + bytes(view)
        return count

    def flush(self) -> None:
        self.stream.flush()


def _seal_archive(path: Path, step: int, protected: bool, writer: _ArchiveWriter | None = None) -> int:
    """Store integrity metadata inside the same atomically committed file."""
    with path.open("r+b") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(-_ZIP_END_SIZE, os.SEEK_END)
        ending = stream.read(_ZIP_END_SIZE)
        if not ending.startswith(_ZIP_END_SIGNATURE) or ending[-2:] != b"\0\0":
            raise CheckpointIntegrityError("Unexpected checkpoint archive ending")
        metadata = {
            "version": _MANIFEST_VERSION,
            "step": step,
            "protected": protected,
            "archive_bytes": size,
        }
        if writer is None:
            digest = _archive_digest(stream, metadata)
        else:
            if writer.size != size or writer.tail != b"\0\0":
                raise CheckpointIntegrityError("Written checkpoint archive does not match its digest")
            writer.digest.update(_manifest_bytes(metadata))
            digest = writer.digest.hexdigest()
            stream.seek(size - 2)
        comment = _manifest_bytes({**metadata, "sha256": digest})
        stream.write(len(comment).to_bytes(2, "little"))
        stream.write(comment)
        stream.flush()
        os.fsync(stream.fileno())
    return size + len(comment)


def _model_devices(model: torch.nn.Module) -> tuple[str, ...]:
    return tuple(sorted({str(tensor.device) for tensor in (*model.parameters(), *model.buffers())}))


class CheckpointManager:
    """Save, safely restore, and locate training checkpoints."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        checkpoint_dir: Path,
        interval: int = 25,
        *,
        cache_max_entries: int = 0,
        cache_max_bytes: int = 128 * 1024 * 1024,
        storage_budget_bytes: int | None = None,
        max_checkpoints: int | None = None,
        max_replay_distance: int | None = None,
        async_queue_size: int = 0,
        snapshot_budget_bytes: int | None = None,
        measure_runtime: bool = False,
        trusted_legacy: bool = False,
        stream_integrity: bool = False,
    ):
        if interval <= 0:
            raise ValueError("Checkpoint interval must be positive")
        for name, limit in (
            ("storage_budget_bytes", storage_budget_bytes),
            ("max_checkpoints", max_checkpoints),
            ("max_replay_distance", max_replay_distance),
            ("async_queue_size", async_queue_size),
            ("snapshot_budget_bytes", snapshot_budget_bytes),
        ):
            if limit is not None and (type(limit) is not int or limit < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if async_queue_size is None:
            raise ValueError("async_queue_size must be a nonnegative integer")
        if type(trusted_legacy) is not bool:
            raise TypeError("trusted_legacy must be a boolean")
        if type(stream_integrity) is not bool:
            raise TypeError("stream_integrity must be a boolean")

        self.checkpoint_dir = Path(checkpoint_dir)
        self.interval = interval
        self.storage_budget_bytes = storage_budget_bytes
        self.max_checkpoints = max_checkpoints
        self.max_replay_distance = max_replay_distance
        self.async_queue_size = async_queue_size
        self.snapshot_budget_bytes = snapshot_budget_bytes
        self.measure_runtime = measure_runtime
        self.trusted_legacy = trusted_legacy
        self.stream_integrity = stream_integrity
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self._index = CheckpointIndex(self.checkpoint_dir)
        self._cache = CheckpointCache(max_entries=cache_max_entries, max_bytes=cache_max_bytes)
        self._storage_lock = Lock()
        self._submission_lock = Lock()
        self._stats_lock = Lock()
        self._writer: ThreadPoolExecutor | None = None
        self._pending: list[Future[Path]] = []
        self._closed = False
        self._evicted_count = 0
        self._last_checkpoint_stats: dict = {}
        self._runtime_totals: dict[str, int | float] = {}
        self._held_steps: dict[int, int] = {}

    def _capture(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState,
        step: int,
        first_anomaly: int | None,
        *,
        scheduler=None,
        epoch: int | None = None,
        training_state: "TrainingState | None" = None,
        extra_state: dict | None = None,
        snapshot_metrics: _SnapshotMetrics | None = None,
    ) -> dict:
        if type(step) is not int or step < 0:
            raise ValueError("Training step must be a nonnegative integer")
        if first_anomaly is not None and (
            type(first_anomaly) is not int or not 1 <= first_anomaly <= step
        ):
            raise ValueError("Anomaly must belong to a completed step")

        kind, keys, position, cached, gaussian = np.random.get_state()
        checkpoint = {
            "format_version": self.FORMAT_VERSION,
            _MANIFEST_KEY: _MANIFEST_VERSION,
            "step": step,
            "first_anomaly": first_anomaly,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "detector_state_dict": detector.state_dict(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": (kind, keys.tolist(), position, cached, gaussian),
            "torch_rng_state": torch.get_rng_state(),
            "model_training": model.training,
            "module_training": {name: module.training for name, module in model.named_modules()},
            "replay_environment": collect_replay_environment(),
            "model_devices": _model_devices(model),
            "config_ref": "../config.json",
            "batch_plan_ref": "../batch_plan.json",
        }
        if epoch is not None:
            checkpoint["epoch"] = epoch
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        if torch.cuda.is_initialized():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        if training_state is not None:
            checkpoint["training_state"] = training_state.state_dict(model)
        if extra_state is not None:
            if not isinstance(extra_state, dict):
                raise TypeError("Extra checkpoint state must be a dictionary")
            checkpoint["extra_state"] = extra_state
        return _snapshot(checkpoint, snapshot_metrics)

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState,
        step: int,
        first_anomaly: int | None,
        *,
        scheduler=None,
        epoch: int | None = None,
        training_state: "TrainingState | None" = None,
        extra_state: dict | None = None,
        protected: bool = False,
    ) -> Path:
        """Capture training state and return its path after atomic publication."""
        with self._submission_lock:
            self._ensure_open()
            self._wait_for_pending()
            started = perf_counter()
            metrics = self._snapshot_metrics()
            checkpoint = self._capture(
                model, optimizer, detector, step, first_anomaly,
                scheduler=scheduler, epoch=epoch, training_state=training_state, extra_state=extra_state,
                snapshot_metrics=metrics,
            )
            return self._persist(checkpoint, protected, perf_counter() - started, metrics)

    def save_async(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState,
        step: int,
        first_anomaly: int | None,
        *,
        scheduler=None,
        epoch: int | None = None,
        training_state: "TrainingState | None" = None,
        extra_state: dict | None = None,
        protected: bool = False,
    ) -> Future[Path]:
        """Capture synchronously and queue persistence with bounded backpressure."""
        with self._submission_lock:
            self._ensure_open()
            if not self.async_queue_size:
                raise RuntimeError("Asynchronous checkpoint saving is disabled")
            while len(self._pending) >= self.effective_async_capacity:
                self._pending.pop(0).result()

            started = perf_counter()
            metrics = self._snapshot_metrics()
            checkpoint = self._capture(
                model, optimizer, detector, step, first_anomaly,
                scheduler=scheduler, epoch=epoch, training_state=training_state, extra_state=extra_state,
                snapshot_metrics=metrics,
            )
            captured = perf_counter() - started
            if self._writer is None:
                self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trainbisect-checkpoint")
            future = self._writer.submit(self._persist, checkpoint, protected, captured, metrics)
            self._pending.append(future)
            return future

    def acknowledge(self, future: Future[Path]) -> None:
        """Release a completed write whose caller has already handled its outcome."""
        with self._submission_lock:
            if future in self._pending:
                if not future.done():
                    raise ValueError("Asynchronous checkpoint write is still pending")
                self._pending.remove(future)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Checkpoint writer is closed")

    def _wait_for_pending(self) -> None:
        failure = None
        for future in self._pending:
            try:
                future.result()
            except Exception as error:
                if failure is None:
                    failure = error
        self._pending.clear()
        if failure is not None:
            raise failure

    def flush(self) -> None:
        """Wait for queued writes and surface any persistence error."""
        with self._submission_lock:
            self._wait_for_pending()

    def close(self, *, raise_errors: bool = True) -> None:
        """Drain and stop asynchronous writes. Persisted checkpoints remain readable."""
        writer = None
        try:
            with self._submission_lock:
                self._closed = True
                writer, self._writer = self._writer, None
                try:
                    self._wait_for_pending()
                except Exception:
                    if raise_errors:
                        raise
        finally:
            if writer is not None:
                writer.shutdown()

    def _snapshot_metrics(self) -> _SnapshotMetrics | None:
        if self.measure_runtime or self.snapshot_budget_bytes is not None:
            return _SnapshotMetrics(self.snapshot_budget_bytes)
        return None

    @property
    def effective_async_capacity(self) -> int:
        if self.snapshot_budget_bytes is not None:
            return min(1, self.async_queue_size)
        return self.async_queue_size

    def _persist(self, checkpoint: dict, protected: bool, capture_seconds: float,
                 metrics: _SnapshotMetrics | None = None) -> Path:
        started = perf_counter()
        step = checkpoint["step"]
        path = self.checkpoint_dir / f"checkpoint_{step:06d}.pt"
        with self._storage_lock:
            protected = bool(protected or step == 0 or checkpoint["first_anomaly"] is not None)
            if path.is_file():
                protected = protected or self._is_protected(path, step)
            with tempfile.NamedTemporaryFile(dir=self.checkpoint_dir, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                serialization_started = perf_counter()
                writer = None
                if self.stream_integrity:
                    with temporary.open("wb") as stream:
                        writer = _ArchiveWriter(stream)
                        torch.save(checkpoint, writer)
                else:
                    torch.save(checkpoint, temporary)
                serialization_seconds = perf_counter() - serialization_started
                integrity_started = perf_counter()
                size = (_seal_archive(temporary, step, protected, writer) if writer is not None
                        else _seal_archive(temporary, step, protected))
                integrity_seconds = perf_counter() - integrity_started
                evictions = self._plan_retention(path, size)
                self._publish(temporary, path, evictions)
                self._cache.invalidate(path)
                self._index.register(step, path)
                for old_step, old_path in evictions:
                    self._cache.invalidate(old_path)
                    self._index.remove(old_step)
                    self._evicted_count += 1
            finally:
                temporary.unlink(missing_ok=True)

            with self._stats_lock:
                self._last_checkpoint_stats = {
                    "step": step,
                    "bytes": size,
                    "capture_seconds": capture_seconds,
                    "persistence_seconds": perf_counter() - started,
                    "evicted_steps": tuple(old_step for old_step, _ in evictions),
                }
                if metrics is not None:
                    self._last_checkpoint_stats.update(
                        transfer_seconds=metrics.transfer_seconds, tensor_bytes=metrics.tensor_bytes,
                        serialization_seconds=serialization_seconds, integrity_seconds=integrity_seconds,
                    )
                if self.measure_runtime:
                    for name in ("capture_seconds", "transfer_seconds", "serialization_seconds", "integrity_seconds",
                                 "persistence_seconds"):
                        self._runtime_totals[name] = self._runtime_totals.get(name, 0.0) + self._last_checkpoint_stats[name]
                    self._runtime_totals["writes"] = self._runtime_totals.get("writes", 0) + 1
        return path

    @staticmethod
    def _publish(temporary: Path, path: Path, evictions: list[tuple[int, Path]]) -> None:
        """Stage reversible evictions before committing the new checkpoint."""
        retired = []
        try:
            for step, old_path in evictions:
                staging_path = temporary.with_name(f"{temporary.name}.{step}.retired")
                old_path.replace(staging_path)
                retired.append((old_path, staging_path))
            temporary.replace(path)
        except BaseException as error:
            for old_path, staging_path in reversed(retired):
                try:
                    staging_path.replace(old_path)
                except OSError as rollback_error:
                    error.add_note(f"Could not restore {old_path} from {staging_path}: {rollback_error}")
            raise

        for _, staging_path in retired:
            try:
                staging_path.unlink(missing_ok=True)
            except OSError as error:
                logging.getLogger(__name__).warning("Could not remove retired checkpoint %s: %s", staging_path, error)

    def _inventory(self) -> list[tuple[int, Path, int]]:
        entries = []
        for path in self.checkpoint_dir.glob("checkpoint_*.pt"):
            match = CheckpointIndex.PATTERN.fullmatch(path.name)
            if match is not None and path.is_file():
                entries.append((int(match.group(1)), path, path.stat().st_size))
        return sorted(entries)

    @staticmethod
    def _is_protected(path: Path, step: int, *, verify: bool = False) -> bool:
        if step == 0 or path.with_suffix(".pin").is_file():
            return True
        try:
            with path.open("rb") as stream:
                manifest = _read_manifest(stream, verify=verify)
        except (CheckpointIntegrityError, OSError):
            return True
        # Legacy or unrecognized files might contain diagnostic evidence.
        return manifest is None or manifest["step"] != step or manifest["protected"]

    def _plan_retention(self, destination: Path, size: int) -> list[tuple[int, Path]]:
        if self.storage_budget_bytes is None and self.max_checkpoints is None:
            return []
        existing = [entry for entry in self._inventory() if entry[1] != destination]
        total_bytes = size + sum(item[2] for item in existing)
        total_count = 1 + len(existing)
        evictions = []

        def fits() -> bool:
            return (
                (self.storage_budget_bytes is None or total_bytes <= self.storage_budget_bytes)
                and (self.max_checkpoints is None or total_count <= self.max_checkpoints)
            )

        for step, path, old_size in existing:
            if fits():
                break
            if step not in self._held_steps and not self._is_protected(path, step, verify=True):
                evictions.append((step, path))
                total_bytes -= old_size
                total_count -= 1
        if not fits():
            raise CheckpointBudgetError("Checkpoint limits would require removing protected evidence")
        return evictions

    def hold(self, step: int) -> bool:
        """Temporarily retain a published checkpoint while its interval is being investigated."""
        with self._storage_lock:
            if not (self.checkpoint_dir / f"checkpoint_{step:06d}.pt").is_file():
                return False
            self._held_steps[step] = self._held_steps.get(step, 0) + 1
            return True

    def release(self, step: int) -> None:
        with self._storage_lock:
            count = self._held_steps.get(step, 0)
            if count <= 1:
                self._held_steps.pop(step, None)
            else:
                self._held_steps[step] = count - 1

    def protect(self, step: int) -> Path:
        """Pin a persisted checkpoint so retention preserves it across restarts."""
        with self._storage_lock:
            path = self._index.nearest(step)
            if int(CheckpointIndex.PATTERN.fullmatch(path.name).group(1)) != step:
                raise FileNotFoundError(f"No checkpoint at step {step}")
            if self._is_protected(path, step):
                return path

            with tempfile.NamedTemporaryFile(dir=self.checkpoint_dir, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                # A separate pin preserves the archived bytes and thus any
                # replay certificate bound to the checkpoint digest.
                temporary.replace(path.with_suffix(".pin"))
            finally:
                temporary.unlink(missing_ok=True)
            return path

    @property
    def last_checkpoint_stats(self) -> dict:
        """Report capture, persistence, and retention for the last completed save."""
        with self._stats_lock:
            return self._last_checkpoint_stats.copy()

    def runtime_statistics(self) -> dict:
        with self._stats_lock:
            return self._runtime_totals.copy()

    def storage_statistics(self) -> dict:
        """Report committed storage usage and the configured retention limits."""
        with self._storage_lock:
            entries = self._inventory()
            return {
                "bytes": sum(size for _, _, size in entries),
                "checkpoints": len(entries),
                "protected_steps": tuple(step for step, path, _ in entries if self._is_protected(path, step)),
                "evicted_count": self._evicted_count,
                "storage_budget_bytes": self.storage_budget_bytes,
                "max_checkpoints": self.max_checkpoints,
                "max_replay_distance": self.max_replay_distance,
                "snapshot_budget_bytes": self.snapshot_budget_bytes,
                "earliest_recoverable_step": entries[0][0] if entries else None,
            }

    def _validate_checkpoint(self, checkpoint: dict, path: Path) -> None:
        if not isinstance(checkpoint, dict):
            raise CheckpointIntegrityError("Invalid checkpoint structure")
        if type(checkpoint.get("format_version")) is not int or checkpoint["format_version"] != self.FORMAT_VERSION:
            raise ValueError("Unsupported checkpoint format version")
        missing = _REQUIRED_KEYS - checkpoint.keys()
        if missing:
            raise ValueError(f"Incomplete checkpoint: {sorted(missing)}")

        step = checkpoint["step"]
        if type(step) is not int or step < 0:
            raise ValueError("Invalid checkpoint step")
        match = CheckpointIndex.PATTERN.fullmatch(path.name)
        if match is not None and step != int(match.group(1)):
            raise CheckpointIntegrityError("Checkpoint filename and stored step differ")
        anomaly = checkpoint["first_anomaly"]
        if anomaly is not None and (type(anomaly) is not int or not 1 <= anomaly <= step):
            raise ValueError("Invalid anomaly step")

    def _load_checkpoint(
        self, path: Path, *, trusted_legacy: bool = False, inspect_unmanifested: bool = False,
    ) -> dict:
        with path.open("rb") as stream:
            manifest = _read_manifest(stream, verify=True)
            stream.seek(0)
            is_zip = stream.read(len(_ZIP_START_SIGNATURE)) == _ZIP_START_SIGNATURE
            stream.seek(0)
            if not is_zip:
                if not trusted_legacy:
                    raise LegacyCheckpointError(
                        "Checkpoint is not a PyTorch ZIP archive. Set trusted_legacy=True only for an authentic legacy file."
                    )
                checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
            else:
                try:
                    checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
                except (pickle.UnpicklingError, RuntimeError, EOFError, TypeError, ValueError) as error:
                    if manifest is not None:
                        raise CheckpointIntegrityError("Safe checkpoint decoding failed") from error
                    if not trusted_legacy:
                        raise LegacyCheckpointError(
                            "Safe checkpoint decoding failed. Set trusted_legacy=True only for an authentic legacy file."
                        ) from error
                    stream.seek(0)
                    checkpoint = torch.load(stream, map_location="cpu", weights_only=False)

        self._validate_checkpoint(checkpoint, path)
        if manifest is not None:
            if checkpoint.get(_MANIFEST_KEY) != manifest["version"] or checkpoint["step"] != manifest["step"]:
                raise CheckpointIntegrityError("Checkpoint payload and integrity manifest differ")
        elif _MANIFEST_KEY in checkpoint and not inspect_unmanifested:
            raise MissingCheckpointManifestError("Checkpoint integrity manifest is missing")

        rng = checkpoint["numpy_rng_state"]
        if isinstance(rng, tuple) and len(rng) == 5 and isinstance(rng[1], list):
            checkpoint["numpy_rng_state"] = (rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:])
        return checkpoint

    def read(self, path: Path, *, trusted_legacy: bool | None = None) -> dict:
        """Read an isolated checkpoint after an integrity check and restricted decoding."""
        path = Path(path)
        trusted = self.trusted_legacy if trusted_legacy is None else trusted_legacy
        if type(trusted) is not bool:
            raise TypeError("trusted_legacy must be a boolean")
        with self._storage_lock:
            try:
                return self._cache.get(path, self._load_checkpoint)
            except LegacyCheckpointError:
                if not trusted:
                    raise
                # Never reuse an explicitly trusted pickle load for an ordinary reader.
                return self._load_checkpoint(path, trusted_legacy=True)

    def restore(
        self,
        path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState,
        *,
        scheduler=None,
        training_state: "TrainingState | None" = None,
        extra_state_loader: Callable[[dict], None] | None = None,
        trusted_legacy: bool | None = None,
    ) -> tuple[int, int | None]:
        """Restore a verified checkpoint and all configured training state."""
        checkpoint = self.read(path, trusted_legacy=trusted_legacy)
        for key, configured in (
            ("scheduler_state_dict", scheduler is not None),
            ("training_state", training_state is not None),
            ("extra_state", extra_state_loader is not None),
        ):
            if (key in checkpoint) != configured:
                component = "scheduler" if key == "scheduler_state_dict" else key
                raise ValueError(f"Checkpoint and replay {component} configurations differ")

        saved_environment = checkpoint.get("replay_environment")
        changes = []
        if saved_environment is not None:
            current_environment = collect_replay_environment()
            changes.extend(key for key, value in saved_environment.items() if current_environment.get(key) != value)
        if "model_devices" in checkpoint and checkpoint["model_devices"] != _model_devices(model):
            changes.append("model_devices")
        if changes:
            warnings.warn(
                f"Checkpoint replay environment differs in {', '.join(sorted(changes))}",
                RuntimeWarning, stacklevel=2,
            )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        detector.load_state_dict(checkpoint["detector_state_dict"])
        model.train(checkpoint["model_training"])
        modes = checkpoint.get("module_training", {})
        for name, module in model.named_modules():
            if name in modes:
                module.training = modes[name]
        if training_state is not None:
            training_state.load_state_dict(checkpoint["training_state"], model)
        if extra_state_loader is not None:
            extra_state_loader(checkpoint["extra_state"])

        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if "cuda_rng_state" in checkpoint and torch.cuda.is_initialized():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        return checkpoint["step"], checkpoint["first_anomaly"]

    @property
    def checkpoint_steps(self) -> tuple[int, ...]:
        """Return the sorted steps of indexed checkpoints."""
        with self._storage_lock:
            return self._index.steps

    def nearest_checkpoint(self, target_step: int) -> Path:
        """Find the latest checkpoint within the configured replay distance."""
        with self._storage_lock:
            path = self._index.nearest(target_step)
            if self.max_replay_distance is not None:
                step = int(CheckpointIndex.PATTERN.fullmatch(path.name).group(1))
                if target_step - step > self.max_replay_distance:
                    raise CheckpointReplayDistanceError(
                        f"Checkpoint step {step} is too far from replay target {target_step} "
                        f"(limit {self.max_replay_distance})"
                    )
            return path

    def refresh_index(self) -> None:
        """Refresh checkpoints after external changes."""
        with self._storage_lock:
            self._index.refresh()
            self._cache.clear()

    def cache_statistics(self) -> dict:
        """Return checkpoint cache performance metrics."""
        with self._storage_lock:
            return self._cache.statistics()

    def clear_cache(self) -> None:
        """Release all cached checkpoint snapshots."""
        with self._storage_lock:
            self._cache.clear()

    def reset_cache_statistics(self) -> None:
        """Reset checkpoint cache performance counters."""
        with self._storage_lock:
            self._cache.reset_statistics()
