"""Structured performance evidence for replay localization."""

from dataclasses import asdict, dataclass
from math import isfinite

from .replay_strategy import (
    ReplayStrategy,
    StrategyDecision,
)


@dataclass(frozen=True)
class ReplayPerformance:
    """Comparable replay localization performance measurements.

    Counts include localization and anchored verification,
    but exclude root-cause and counterfactual analysis.

    None indicates that a measurement was unavailable.
    """

    requested_strategy: str

    selected_strategy: str | None = None

    selection_reason: str | None = None

    estimated_binary_cost_ms: float | None = None

    estimated_sequential_cost_ms: float | None = None

    checkpoint_restorations: int | None = None

    replayed_steps: int | None = None

    localization_duration_ms: float | None = None

    cache_hits: int | None = None

    cache_misses: int | None = None

    cache_evictions: int | None = None

    anchored_verification_completed: bool = False

    verified: bool = False

    status: str = "unavailable"

    note: str | None = None

    schema_version: int = 1

    def __post_init__(self) -> None:

        ReplayStrategy(self.requested_strategy)

        if self.selected_strategy is not None:

            selected = ReplayStrategy(
                self.selected_strategy
            )

            if selected == ReplayStrategy.AUTO:
                raise ValueError(
                    "Selected strategy must be executable"
                )

        if self.schema_version != 1:
            raise ValueError(
                "Unsupported replay performance schema"
            )

        counts = {
            "checkpoint_restorations": (
                self.checkpoint_restorations
            ),
            "replayed_steps": self.replayed_steps,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_evictions": self.cache_evictions,
        }

        for name, value in counts.items():

            if value is not None and (
                type(value) is not int or value < 0
            ):
                raise ValueError(
                    f"{name} must be a non-negative integer"
                )

        durations = {
            "estimated_binary_cost_ms": (
                self.estimated_binary_cost_ms
            ),
            "estimated_sequential_cost_ms": (
                self.estimated_sequential_cost_ms
            ),
            "localization_duration_ms": (
                self.localization_duration_ms
            ),
        }

        for name, value in durations.items():

            if value is not None and (
                not isfinite(value) or value < 0
            ):
                raise ValueError(
                    f"{name} must be finite and non-negative"
                )

        if self.verified != (self.status == "verified"):
            raise ValueError(
                "Verification flag and status must agree"
            )

        if (
            self.verified
            and not self.anchored_verification_completed
        ):
            raise ValueError(
                "Verified localization requires "
                "anchored verification"
            )

        if (
            self.verified
            and self.selected_strategy is None
        ):
            raise ValueError(
                "Verified localization requires "
                "a selected strategy"
            )

    @classmethod
    def from_decision(
        cls,
        decision: StrategyDecision,
        **measurements,
    ) -> "ReplayPerformance":

        return cls(
            requested_strategy=decision.requested.value,

            selected_strategy=decision.selected.value,

            selection_reason=decision.reason,

            estimated_binary_cost_ms=(
                decision.binary_cost_ms
            ),

            estimated_sequential_cost_ms=(
                decision.sequential_cost_ms
            ),

            **measurements,
        )

    def to_dict(self) -> dict:
        """Return JSON-compatible performance evidence."""

        return asdict(self)