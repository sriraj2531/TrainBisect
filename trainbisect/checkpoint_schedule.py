"""Optional cost-based scheduling for periodic training checkpoints."""

from dataclasses import dataclass
from math import ceil, floor, isfinite


@dataclass(frozen=True)
class AdaptiveCheckpointConfig:
    """Bound periodic checkpoint spacing by overhead and expected replay cost."""

    min_interval: int = 1
    max_interval: int = 100
    max_overhead_fraction: float = 0.05
    target_replay_ms: float = 100.0
    prioritize_suspicion: bool = False
    warning_patience: int = 1
    warning_interval_floor: int | None = None

    def __post_init__(self) -> None:
        if (
            type(self.min_interval) is not int
            or type(self.max_interval) is not int
            or not 1 <= self.min_interval <= self.max_interval
        ):
            raise ValueError("Adaptive checkpoint intervals must be ordered positive integers")
        if not 0 < self.max_overhead_fraction < 1:
            raise ValueError("Checkpoint overhead fraction must be between zero and one")
        if not isfinite(self.target_replay_ms) or self.target_replay_ms <= 0:
            raise ValueError("Target replay time must be finite and positive")
        if type(self.warning_patience) is not int or self.warning_patience < 1:
            raise ValueError("warning_patience must be a positive integer")
        floor_value = self.warning_interval_floor
        if floor_value is not None and (type(floor_value) is not int or not self.min_interval <= floor_value <= self.max_interval):
            raise ValueError("warning_interval_floor must lie within the checkpoint bounds")

    def interval(
        self,
        *,
        initial_interval: int,
        step_seconds: float | None,
        save_seconds: float | None,
        replay_step_ms: float,
        max_replay_distance: int | None = None,
        suspicious: bool = False,
    ) -> int:
        """Estimate a spacing, prioritizing the replay bound when costs conflict."""
        upper = self.max_interval
        if replay_step_ms > 0:
            upper = min(upper, max(self.min_interval, floor(self.target_replay_ms / replay_step_ms)))
        if max_replay_distance is not None:
            upper = min(upper, max(1, max_replay_distance))
        lower = min(self.min_interval, upper)
        if self.prioritize_suspicion and suspicious:
            return min(upper, self.warning_interval_floor or lower)
        desired = initial_interval
        if step_seconds and save_seconds is not None:
            ratio = (1 - self.max_overhead_fraction) / self.max_overhead_fraction
            desired = ceil(save_seconds / step_seconds * ratio)
        return min(upper, max(lower, desired))
