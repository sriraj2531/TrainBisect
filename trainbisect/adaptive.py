"""Bounded, causal reference statistics for scalar training signals."""

from collections import deque
from dataclasses import dataclass
import math
from statistics import fmean, median, pstdev


@dataclass(frozen=True)
class V3RefinementConfig:
    """Opt-in confirmation and declared learning-rate limits for V3."""

    gradient_collapse_ratio: float = 1e-4
    collapse_persistence: int = 2
    shock_loss_ratio: float = 4.0
    shock_gradient_ratio: float = 3.0
    max_learning_rate_jump: float | None = None
    collapse_loss_floor: float = 0.8
    transient_collapse_ratio: float | None = None
    warning_confirmation_steps: int = 1
    warning_cooldown: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.gradient_collapse_ratio) or not 0 < self.gradient_collapse_ratio < 1:
            raise ValueError("gradient_collapse_ratio must lie strictly between zero and one")
        if type(self.collapse_persistence) is not int or self.collapse_persistence < 2:
            raise ValueError("collapse_persistence must be an integer of at least two")
        if not math.isfinite(self.collapse_loss_floor) or not 0 < self.collapse_loss_floor <= 1:
            raise ValueError("collapse_loss_floor must be in (0, 1]")
        ratio = self.transient_collapse_ratio
        if ratio is not None and (not math.isfinite(ratio) or not 0 < ratio < self.gradient_collapse_ratio):
            raise ValueError("transient_collapse_ratio must be below gradient_collapse_ratio")
        for name, minimum in (("warning_confirmation_steps", 1), ("warning_cooldown", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        for name in ("shock_loss_ratio", "shock_gradient_ratio", "max_learning_rate_jump"):
            value = getattr(self, name)
            if value is None and name == "max_learning_rate_jump":
                continue
            if not math.isfinite(value) or value <= 1:
                raise ValueError(f"{name} must be finite and greater than one")


@dataclass(frozen=True)
class AdaptiveConfig:
    window: int = 16
    warmup: int = 6
    method: str = "robust"
    score_threshold: float = 4.0
    relative_floor: float = 0.12
    short_alpha: float = 0.35
    long_alpha: float = 0.12
    persistence: int = 2
    input_range: tuple[float, float] | None = None
    input_range_tolerance: float = 1e-5
    blank_rms: float | None = None
    input_shift_score: float = 4.0
    input_ratio: float = 1.5
    sample_confidence: float = 0.65
    mature_loss: float = 0.95
    sample_loss_floor: float = 1.6
    minimum_fraction: float = 0.125
    sample_loss_monitoring: bool = True
    input_monitoring: bool = True
    roughness_score: float | None = None
    roughness_ratio: float = 1.35
    target_history_size: int = 0
    target_min_observations: int = 1

    def __post_init__(self) -> None:
        if type(self.window) is not int or type(self.warmup) is not int or not 2 <= self.warmup <= self.window:
            raise ValueError("Require 2 <= warmup <= window")
        if self.method not in {"robust", "zscore", "ema"}:
            raise ValueError("method must be robust, zscore, or ema")
        if type(self.persistence) is not int or self.persistence < 1:
            raise ValueError("persistence must be a positive integer")
        if not 0 < self.long_alpha < self.short_alpha <= 1:
            raise ValueError("EMA rates must satisfy 0 < long_alpha < short_alpha <= 1")
        for value in (
            self.score_threshold, self.relative_floor, self.input_shift_score, self.input_ratio,
            self.mature_loss, self.sample_loss_floor,
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Adaptive thresholds must be positive and finite")
        if self.input_ratio <= 1 or not 0 < self.sample_confidence <= 1 or not 0 < self.minimum_fraction <= 1:
            raise ValueError("Invalid input ratio, confidence, or minimum fraction")
        if not math.isfinite(self.input_range_tolerance) or self.input_range_tolerance < 0:
            raise ValueError("Input range tolerance must be finite and nonnegative")
        if self.blank_rms is not None and (not math.isfinite(self.blank_rms) or self.blank_rms < 0):
            raise ValueError("blank_rms must be finite and nonnegative")
        if self.roughness_score is not None and (not math.isfinite(self.roughness_score) or self.roughness_score <= 0):
            raise ValueError("roughness_score must be positive and finite")
        if not math.isfinite(self.roughness_ratio) or self.roughness_ratio <= 1:
            raise ValueError("roughness_ratio must be finite and greater than one")
        if type(self.target_history_size) is not int or self.target_history_size < 0:
            raise ValueError("target_history_size must be a nonnegative integer")
        if type(self.target_min_observations) is not int or self.target_min_observations < 1:
            raise ValueError("target_min_observations must be a positive integer")
        if self.input_range is not None:
            bounds = tuple(self.input_range)
            if len(bounds) != 2 or not all(map(math.isfinite, bounds)) or bounds[0] >= bounds[1]:
                raise ValueError("input_range must contain two increasing finite bounds")
            object.__setattr__(self, "input_range", bounds)


@dataclass(frozen=True)
class Reference:
    center: float
    scale: float
    unit: float

    @property
    def baseline(self) -> float:
        return self.center * self.unit

    def score(self, value: float) -> float:
        return (value / self.unit - self.center) / self.scale

    def limit(self, threshold: float) -> float:
        return (self.center + threshold * self.scale) * self.unit


def robust_reference(values: list[float], relative_floor: float, epsilon: float) -> Reference:
    unit = max(1.0, max(map(abs, values)))
    scaled = [value / unit for value in values]
    center = median(scaled)
    mad = median(abs(value - center) for value in scaled)
    return Reference(center, max(1.4826 * mad, relative_floor * abs(center), epsilon / unit, math.ulp(0.0)), unit)


class RollingSignal:
    """Score against previous accepted values, then update independently."""

    def __init__(self, config: AdaptiveConfig):
        self.config = config
        self.values: deque[float] = deque(maxlen=config.window)
        self.short: float | None = None
        self.long: float | None = None

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            return
        self.values.append(value)
        self.short = self._ema(self.short, value, self.config.short_alpha)
        self.long = self._ema(self.long, value, self.config.long_alpha)

    @staticmethod
    def _ema(previous: float | None, value: float, alpha: float) -> float:
        return value if previous is None else (1 - alpha) * previous + alpha * value

    def reference(self, epsilon: float) -> Reference | None:
        if len(self.values) < self.config.warmup:
            return None
        if self.config.method == "robust":
            return robust_reference(list(self.values), self.config.relative_floor, epsilon)
        unit = max(1.0, max(map(abs, self.values)))
        scaled = [value / unit for value in self.values]
        center = self.short / unit if self.config.method == "ema" else fmean(scaled)
        return Reference(
            center, max(pstdev(scaled), abs(center) * self.config.relative_floor, epsilon / unit, math.ulp(0.0)), unit,
        )

    def trend(self, epsilon: float) -> float | None:
        if len(self.values) < self.config.warmup or self.short is None or self.long is None:
            return None
        unit = max(1.0, abs(self.short), abs(self.long))
        return (self.short / unit - self.long / unit) / max(abs(self.long) / unit, epsilon / unit, math.ulp(0.0))

    def state_dict(self) -> dict:
        return {"values": list(self.values), "short": self.short, "long": self.long}

    def load_state_dict(self, state: dict) -> None:
        self.values.extend(state["values"])
        self.short, self.long = state["short"], state["long"]
