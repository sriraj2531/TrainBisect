from __future__ import annotations

from dataclasses import dataclass # @dataclass : automatically generates common methods
                                  #              for a class that stores data.
from typing import TYPE_CHECKING, Protocol # Protocol : describes the methods that a compatible object must provide.

import torch

if TYPE_CHECKING:
    from .replay import ReplayBatch

@dataclass
class ReplayResult: # stores the output of a replay operation.
    requested_step: int
    last_completed_step: int
    first_anomaly: int | None
    replayed_steps: int
    
    @property
    def failed(self)->bool:
        return self.first_anomaly is not None
    
class DetectorState(Protocol): # describes how your friend's detector should expose and restore its state.

    def state_dict(self) -> dict:
        ...  #  ... indicates that we are defining an interface rather than 
             #  implementing the actual behaviour.

    def load_state_dict(self, state: dict) -> None:
        ...
        

class ReplayAdapter(Protocol): # describes how the experiment supplies the exact batch 
                               # and reproduces scheduled configuration changes.

    def batch_at(
        self,
        step: int
    ) -> ReplayBatch | tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None
    ]:
        ...

    def before_step(
        self,
        step: int,
        optimizer: torch.optim.Optimizer
    ) -> None:
        ...
