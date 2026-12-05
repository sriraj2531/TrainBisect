from pathlib import Path

import torch

from .contracts import DetectorState


class CheckpointManager:

    def __init__(  
        self,
        checkpoint_dir: Path,
        interval: int = 25
    ): #Configure checkpoint storage and saving interval
        self.checkpoint_dir = Path(checkpoint_dir)
        self.interval = interval

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState,
        step: int,
        first_anomaly: int | None
    ) -> Path: # Persist the complete training state

        raise NotImplementedError

    def restore(
        self,
        path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        detector: DetectorState
    ) -> tuple[int, int | None]: # Restore a previously saved state

        raise NotImplementedError

    def nearest_checkpoint(
        self,
        target_step: int
    ) -> Path:  #  Find the closest valid checkpoint at or before a target step

        raise NotImplementedError