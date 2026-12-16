"""Opt-in monitoring configuration and replayable collection scheduling."""

from dataclasses import dataclass
from typing import Literal

MonitorMode = Literal["full", "lightweight", "adaptive", "investigation"]


@dataclass(frozen=True)
class MonitoringConfig:
    """Control sampling and collection costs without changing the training update."""

    mode: MonitorMode = "full"
    detail_interval: int = 4
    escalation_steps: int = 2
    cooldown_steps: int = 4
    recovery_steps: int = 4
    batch_scalar_transfers: bool = True
    fast_norms: bool = True
    fast_activation_hooks: bool = True
    batch_activation_checks: bool = False
    tiered: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"full", "lightweight", "adaptive", "investigation"}:
            raise ValueError("Unsupported monitoring mode")
        for name in ("batch_activation_checks", "tiered"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("detail_interval", "escalation_steps", "cooldown_steps", "recovery_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass
class MonitoringSchedule:
    """Track escalation based on prior observations in global step order."""

    warning_streak: int = 0
    intensive_until: int = 0
    last_step: int = 0

    def collection(self, config: MonitoringConfig, step: int) -> tuple[str, bool]:
        if config.mode in {"full", "investigation"}:
            return config.mode, True
        if config.mode == "adaptive" and self.intensive_until:
            if step <= self.intensive_until:
                return "investigation", True
            if step <= self.intensive_until + config.recovery_steps:
                interval = max(1, config.detail_interval // 2)
                return "recovery", step % interval == 0
        return config.mode, step == 1 or step % config.detail_interval == 0

    def observe(self, config: MonitoringConfig, step: int, warned: bool, hard_failure: bool) -> None:
        if config.mode != "adaptive":
            return
        previous = self.warning_streak if step == self.last_step + 1 else 0
        self.warning_streak = min(previous + 1, config.escalation_steps) if warned else 0
        self.last_step = step
        recovering = (config.tiered and self.intensive_until < step
                      <= self.intensive_until + config.recovery_steps and self.intensive_until > 0)
        if hard_failure or (not recovering and self.warning_streak >= config.escalation_steps):
            self.intensive_until = step + config.cooldown_steps


@dataclass(frozen=True)
class HybridMonitoringConfig:
    statistics_interval: int = 4
    adaptive: bool = True
    cooldown_steps: int = 4
    recovery_steps: int = 4

    def __post_init__(self) -> None:
        for name in ("statistics_interval", "cooldown_steps", "recovery_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.adaptive) is not bool:
            raise ValueError("adaptive must be boolean")
