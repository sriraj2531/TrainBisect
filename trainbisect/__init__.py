"""Public TrainBisect interface for external PyTorch training runs."""

from .adaptive import AdaptiveConfig

from .anomaly_detector import DetectorConfig
from .checkpoint_schedule import AdaptiveCheckpointConfig
from .diagnosis import DiagnosisBudget

from .replay import (
    ReplayBatch,
    ReplayContext,
    ReplayStep,
    StepObservation,
    StepObserver,
    gradient_norm,
)
from .replay_fidelity import ReplayFidelityResult

from .replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
)

from .session import (
    TrainBisect,
    TrainingStep,
)
from .training_state import TrainingState


__all__ = [
    "AdaptiveConfig",
    "AdaptiveCheckpointConfig",
    "DetectorConfig",
    "DiagnosisBudget",
    "ReplayBatch",
    "ReplayContext",
    "ReplayCostModel",
    "ReplayFidelityResult",
    "ReplayStep",
    "ReplayStrategy",
    "StepObservation",
    "StepObserver",
    "TrainBisect",
    "TrainingStep",
    "TrainingState",
    "gradient_norm",
]
