"""Public TrainBisect interface for external PyTorch training runs."""

from .adaptive import AdaptiveConfig, V3RefinementConfig

from .anomaly_detector import DetectorConfig
from .calibration import CalibrationConfig
from .checkpoint_schedule import AdaptiveCheckpointConfig
from .diagnosis import DiagnosisBudget
from .monitoring import HybridMonitoringConfig, MonitoringConfig
from .presets import MonitoringPreset, monitoring_detector
from .rule_detection import RuleConfig, RuleDetector, TaskContract

from .replay import (
    ReplayBatch,
    ReplayContext,
    ReplayStep,
    StepObservation,
    StepObserver,
    gradient_norm,
)
from .replay_fidelity import ReplayFidelityResult
from .run_logging import RunLogConfig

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
    "CalibrationConfig",
    "DetectorConfig",
    "DiagnosisBudget",
    "HybridMonitoringConfig",
    "MonitoringConfig",
    "MonitoringPreset",
    "ReplayBatch",
    "ReplayContext",
    "ReplayCostModel",
    "ReplayFidelityResult",
    "ReplayStep",
    "ReplayStrategy",
    "RunLogConfig",
    "RuleConfig",
    "RuleDetector",
    "StepObservation",
    "StepObserver",
    "TrainBisect",
    "TaskContract",
    "TrainingStep",
    "TrainingState",
    "V3RefinementConfig",
    "monitoring_detector",
    "gradient_norm",
]
