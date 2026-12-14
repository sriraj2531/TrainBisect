"""Persistence and recovery rules for V3's finite, distribution-based evidence."""

from dataclasses import dataclass, replace
import math

from .schemas import AnomalyReport, TrainingMetrics


_SOFT_EVIDENCE = {
    "adaptive_loss_spike", "adaptive_gradient_shift", "corroborated_training_shift",
    "input_distribution_shift", "learning_rate_shift",
}


@dataclass(frozen=True)
class CalibrationConfig:
    persistence: int = 2
    warmup_steps: int = 4
    lr_transition_steps: int = 2
    lr_change_ratio: float = 1.5
    warning_interval: int = 4
    recovery_steps: int = 2

    def __post_init__(self) -> None:
        for name in ("persistence", "warning_interval", "recovery_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("warmup_steps", "lr_transition_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not math.isfinite(self.lr_change_ratio) or self.lr_change_ratio <= 1:
            raise ValueError("lr_change_ratio must be finite and greater than 1")


class Calibration:
    def __init__(self, config: CalibrationConfig):
        self.config = config
        self.last_rates: list[float] | None = None
        self.transition_until = 0
        self.last_seen: dict[str, int] = {}
        self.streaks: dict[str, int] = {}
        self.last_warning: dict[str, int] = {}

    def state_dict(self) -> dict:
        return {
            "last_rates": None if self.last_rates is None else self.last_rates.copy(),
            "transition_until": self.transition_until,
            "last_seen": self.last_seen.copy(),
            "streaks": self.streaks.copy(),
            "last_warning": self.last_warning.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        rates = state["last_rates"]
        self.last_rates = None if rates is None else list(rates)
        self.transition_until = state["transition_until"]
        self.last_seen = dict(state["last_seen"])
        self.streaks = dict(state["streaks"])
        self.last_warning = dict(state["last_warning"])

    def apply(self, metrics: TrainingMetrics, reports: list[AnomalyReport]) -> list[AnomalyReport]:
        step, cfg = metrics.step, self.config
        rates = metrics.learning_rates
        if rates and self.last_rates and len(rates) == len(self.last_rates):
            changed = any(
                max(before, now) > cfg.lr_change_ratio * min(before, now)
                for before, now in zip(self.last_rates, rates, strict=True)
                if math.isfinite(now) and now >= 0.0
            )
            if changed:
                self.transition_until = step + cfg.lr_transition_steps - 1
        self.last_rates = rates.copy() if rates and all(math.isfinite(rate) and rate >= 0 for rate in rates) else None
        recent = {
            kind for kind, last in self.last_seen.items() if step - last <= cfg.recovery_steps
        }
        self.last_seen = {kind: self.last_seen[kind] for kind in recent}
        self.last_warning = {kind: last for kind, last in self.last_warning.items() if kind in recent}
        self.streaks = {kind: self.streaks[kind] for kind in recent}

        filtered = []
        counted = set()
        for report in reports:
            kind = report.anomaly_type
            if kind not in _SOFT_EVIDENCE:
                filtered.append(report)
                continue
            if kind not in counted:
                self.streaks[kind] = self.streaks.get(kind, 0) + 1 if self.last_seen.get(kind) == step - 1 else 1
                self.last_seen[kind] = step
                counted.add(kind)
            streak = self.streaks[kind]
            transitional = step <= max(cfg.warmup_steps, self.transition_until)
            required = cfg.persistence + int(transitional)
            confirmed = report.severity == "critical" and streak >= required
            if not confirmed and step - self.last_warning.get(kind, -cfg.warning_interval) < cfg.warning_interval:
                continue
            if not confirmed:
                self.last_warning[kind] = step
            filtered.append(replace(
                report, severity="critical" if confirmed else "warning",
                details={
                    **(report.details or {}),
                    "consecutive_calibration_steps": streak,
                    "confirmation_steps": required,
                    "expected_transition": transitional,
                    "amp_gradient_evidence_available": not (metrics.amp_skipped or metrics.amp_overflow_pending),
                    "evidence_confidence": "high" if confirmed else "provisional",
                },
            ))
        return filtered
