"""Operational policies built from the existing detector and replay settings."""

from dataclasses import replace
from typing import Literal

from .adaptive import V3RefinementConfig
from .anomaly_detector import DetectorConfig
from .checkpoint_schedule import AdaptiveCheckpointConfig
from .monitoring import MonitoringConfig


MonitoringPreset = Literal["lite", "balanced", "full"]


def monitoring_detector(mode: MonitoringPreset, config: DetectorConfig | None = None) -> DetectorConfig:
    """Apply a preset to V3 while retaining task contracts and explicit refinements."""
    config = config or DetectorConfig(mode="v3")
    if config.mode != "v3":
        raise ValueError("Monitoring presets require detector mode v3")
    settings = {
        "lite": ("lightweight", 32),
        "balanced": ("adaptive", 12),
        "full": ("full", 1),
    }
    if mode not in settings:
        raise ValueError("Monitoring mode must be lite, balanced, or full")
    collection, interval = settings[mode]
    return replace(
        config,
        monitoring=MonitoringConfig(mode=collection, detail_interval=interval, tiered=True,
                                    batch_activation_checks=True),
        v3_refinement=config.v3_refinement or V3RefinementConfig(
            collapse_loss_floor=0.25, transient_collapse_ratio=1e-8,
            warning_confirmation_steps=3, warning_cooldown=8,
        ),
    )


def checkpoint_policy(mode: MonitoringPreset) -> AdaptiveCheckpointConfig | None:
    if mode != "balanced":
        return None
    return AdaptiveCheckpointConfig(min_interval=24, max_interval=96, target_replay_ms=1800,
                                    prioritize_suspicion=True, warning_patience=2, warning_interval_floor=24)
