import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .contracts import DetectorState
from .checkpoint_index import CheckpointIndex
from .checkpoint_cache import CheckpointCache


class CheckpointManager:
    """Save, restore and locate training checkpoints."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        checkpoint_dir: Path,
        interval: int = 25,
        *,
        cache_max_entries: int = 0,
        cache_max_bytes: int = 128 * 1024 * 1024,
    ):
        if interval <= 0:
            raise ValueError(
                "Checkpoint interval must be positive"
            )

        self.checkpoint_dir = Path(checkpoint_dir)
        self.interval = interval

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._index = CheckpointIndex(
            self.checkpoint_dir
        )

        self._cache = CheckpointCache(
            max_entries=cache_max_entries,
            max_bytes=cache_max_bytes,
        )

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
    ) -> Path:
        """Persist the complete training state."""

        if step < 0:
            raise ValueError(
                "Training step cannot be negative"
            )

        if first_anomaly is not None:
            if not 1 <= first_anomaly <= step:
                raise ValueError(
                    "Anomaly must belong to a completed step"
                )

        checkpoint = {
            "format_version": self.FORMAT_VERSION,
            "step": step,
            "first_anomaly": first_anomaly,

            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "detector_state_dict": detector.state_dict(),

            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),

            "model_training": model.training,

            "config_ref": "../config.json",
            "batch_plan_ref": "../batch_plan.json",
        }

        checkpoint["module_training"] = {
            name: module.training
            for name, module in model.named_modules()
        }

        if epoch is not None:
            checkpoint["epoch"] = epoch

        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = (
                scheduler.state_dict()
            )

        if torch.cuda.is_initialized():
            checkpoint["cuda_rng_state"] = (
                torch.cuda.get_rng_state_all()
            )

        path = (
            self.checkpoint_dir
            / f"checkpoint_{step:06d}.pt"
        )

        # Create a temporary file in the same directory.
        with tempfile.NamedTemporaryFile(
            dir=self.checkpoint_dir,
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

        try:
            torch.save(checkpoint, temp_path)

            # Replace only after successful serialization.
            temp_path.replace(path)

        finally:
            temp_path.unlink(missing_ok=True)

        # Invalidate any previously cached snapshot.
        self._cache.invalidate(path)

        # Register the successfully persisted checkpoint.
        self._index.register(step, path)

        return path

    @staticmethod
    def _load_checkpoint(path: Path) -> dict:
        """Load a trusted, locally generated checkpoint."""

        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

    def restore(
        self,
        path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState,
        *,
        scheduler=None,
    ) -> tuple[int, int | None]:
        """Restore a previously saved training state."""

        path = Path(path)

        if not path.is_file():
            self._cache.invalidate(path)

            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        # Obtain an isolated checkpoint snapshot.
        checkpoint = self._cache.get(
            path,
            self._load_checkpoint,
        )

        if checkpoint.get("format_version") != (
            self.FORMAT_VERSION
        ):
            raise ValueError(
                "Unsupported checkpoint format version"
            )

        required_keys = {
            "step",
            "first_anomaly",
            "model_state_dict",
            "optimizer_state_dict",
            "detector_state_dict",
            "python_rng_state",
            "numpy_rng_state",
            "torch_rng_state",
            "model_training",
            "config_ref",
            "batch_plan_ref",
        }

        missing_keys = (
            required_keys - checkpoint.keys()
        )

        if missing_keys:
            raise ValueError(
                f"Incomplete checkpoint: {missing_keys}"
            )

        step = checkpoint["step"]
        first_anomaly = checkpoint["first_anomaly"]

        if (
            "scheduler_state_dict" in checkpoint
        ) != (scheduler is not None):
            raise ValueError(
                "Checkpoint and replay scheduler "
                "configurations differ"
            )

        if not isinstance(step, int) or step < 0:
            raise ValueError(
                "Invalid checkpoint step"
            )

        if first_anomaly is not None:
            if not isinstance(first_anomaly, int):
                raise ValueError(
                    "Invalid anomaly step"
                )

            if not 1 <= first_anomaly <= step:
                raise ValueError(
                    "Invalid anomaly step"
                )

        # Restore model parameters and buffers.
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # Restore optimizer history and configuration.
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        # Restore scheduler state when configured.
        if scheduler is not None:
            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        # Restore detector history.
        detector.load_state_dict(
            checkpoint["detector_state_dict"]
        )

        # Restore training or evaluation mode.
        model.train(
            checkpoint["model_training"]
        )

        modes = checkpoint.get(
            "module_training",
            {},
        )

        for name, module in model.named_modules():
            if name in modes:
                module.training = modes[name]

        # Restore Python randomness.
        random.setstate(
            checkpoint["python_rng_state"]
        )

        # Restore NumPy randomness.
        np.random.set_state(
            checkpoint["numpy_rng_state"]
        )

        # Restore PyTorch CPU randomness.
        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        # Restore CUDA randomness when available.
        if (
            "cuda_rng_state" in checkpoint
            and torch.cuda.is_initialized()
        ):
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        return step, first_anomaly

    def nearest_checkpoint(
        self,
        target_step: int,
    ) -> Path:
        """Find the latest checkpoint at or before a step."""

        return self._index.nearest(
            target_step
        )

    def refresh_index(self) -> None:
        """Refresh checkpoints after external changes."""

        self._index.refresh()
        self._cache.clear()

    def cache_statistics(self) -> dict:
        """Return checkpoint cache performance metrics."""

        return self._cache.statistics()

    def clear_cache(self) -> None:
        """Release all cached checkpoint snapshots."""

        self._cache.clear()

    def reset_cache_statistics(self) -> None:
        """Reset checkpoint cache performance counters."""

        self._cache.reset_statistics()