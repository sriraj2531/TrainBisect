
import random
import re
import tempfile
from pathlib import Path

import numpy as np
import torch

from .contracts import DetectorState


class CheckpointManager:
    """Save, restore and locate training checkpoints."""

    FORMAT_VERSION = 1    # Supports future format changes

    def __init__(
        self,
        checkpoint_dir: Path,
        interval: int = 25
    ):
        if interval <= 0:
            raise ValueError(
                "Checkpoint interval must be positive"
            )

        self.checkpoint_dir = Path(checkpoint_dir)
        self.interval = interval

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState,
        step: int,   
        first_anomaly: int | None   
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
            "format_version": self.FORMAT_VERSION,  # Supports future format changes

            "step": step,  # Last completed training step

            "first_anomaly": first_anomaly,  # First anomaly observed by that step

            "model_state_dict": model.state_dict(),  # Model parameters and buffers

            "optimizer_state_dict": optimizer.state_dict(),  # Optimizer history and settings

            "detector_state_dict": detector.state_dict(),   # Internal detector history

            "python_rng_state": random.getstate(),         # Python random state

            "numpy_rng_state": np.random.get_state(),      # NumPy random state

            "torch_rng_state": torch.get_rng_state(),      # PyTorch CPU random state

            "model_training": model.training,              # Training or evaluation mode

            "config_ref": "../config.json",                # Training configuration reference

            "batch_plan_ref": "../batch_plan.json"         # Batch sequence reference
        }

        path = (
            self.checkpoint_dir
            / f"checkpoint_{step:06d}.pt"
        )

        # Use a temporary file in the same directory.
        with tempfile.NamedTemporaryFile(
            dir=self.checkpoint_dir,
            suffix=".tmp",
            delete=False
        ) as temp_file:
            temp_path = Path(temp_file.name)

        try:
            torch.save(checkpoint, temp_path)

            # Replace only after successful serialization.
            temp_path.replace(path)

        finally:
            temp_path.unlink(missing_ok=True)

        return path

    def restore(
        self,
        path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState
    ) -> tuple[int, int | None]:
        """Restore a previously saved training state."""

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        # Only load trusted, locally generated checkpoints.
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False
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
            "batch_plan_ref"
        }

        missing_keys = required_keys - checkpoint.keys()

        if missing_keys:
            raise ValueError(
                f"Incomplete checkpoint: {missing_keys}"
            )

        step = checkpoint["step"]
        first_anomaly = checkpoint["first_anomaly"]

        if not isinstance(step, int) or step < 0:
            raise ValueError("Invalid checkpoint step")

        if first_anomaly is not None:
            if not isinstance(first_anomaly, int):
                raise ValueError("Invalid anomaly step")

            if not 1 <= first_anomaly <= step:
                raise ValueError("Invalid anomaly step")

        # Restore training objects.
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        detector.load_state_dict(
            checkpoint["detector_state_dict"]
        )

        # Restore training or evaluation mode.
        model.train(
            checkpoint["model_training"]
        )

        # Restore randomness after loading training objects.
        random.setstate(
            checkpoint["python_rng_state"]
        )

        np.random.set_state(
            checkpoint["numpy_rng_state"]
        )

        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        return step, first_anomaly

    def nearest_checkpoint(
        self,
        target_step: int
    ) -> Path:
        """Find the latest checkpoint at or before a step."""

        if target_step < 0:
            raise ValueError(
                "Target step cannot be negative"
            )

        candidates = []

        for path in self.checkpoint_dir.glob(
            "checkpoint_*.pt"
        ):
            if not path.is_file():
                continue

            match = re.fullmatch(
                r"checkpoint_(\d+)\.pt",
                path.name
            )

            if match is None:
                continue

            step = int(match.group(1))

            if step <= target_step:
                candidates.append((step, path))

        if not candidates:
            raise FileNotFoundError(
                f"No checkpoint at or before step "
                f"{target_step}"
            )

        _, nearest_path = max(
            candidates,
            key=lambda item: item[0]
        )

        return nearest_path
