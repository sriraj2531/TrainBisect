"""Replay strategy selection and verified localization."""

from dataclasses import dataclass
from enum import Enum
from math import ceil, isfinite, log2

from .bisect import BisectionEngine, BisectionResult
from .replay import ReplayEngine
from .replay_probe import ReplayProbe


class ReplayStrategy(str, Enum):
    BINARY = "binary"
    SEQUENTIAL = "sequential"
    AUTO = "auto"


@dataclass(frozen=True)
class ReplayCostModel:
    """Estimated costs in milliseconds."""

    restore_ms: float
    step_ms: float

    def __post_init__(self):
        for value in (self.restore_ms, self.step_ms):
            if not isfinite(value) or value < 0:
                raise ValueError(
                    "Replay costs must be finite and non-negative"
                )

    def estimate(
        self,
        restorations: int,
        replayed_steps: int,
    ) -> float:

        if (
            type(restorations) is not int
            or type(replayed_steps) is not int
        ):
            raise TypeError(
                "Operation counts must be integers"
            )

        if restorations < 0 or replayed_steps < 0:
            raise ValueError(
                "Operation counts cannot be negative"
            )

        return (
            restorations * self.restore_ms
            + replayed_steps * self.step_ms
        )


@dataclass(frozen=True)
class StrategyDecision:
    requested: ReplayStrategy
    selected: ReplayStrategy

    sequential_cost_ms: float
    binary_cost_ms: float

    estimated_binary_probes: int
    estimated_binary_steps: int

    reason: str


@dataclass(frozen=True)
class VerifiedLocalization:
    localization: BisectionResult
    decision: StrategyDecision

    status: str
    note: str

    restorations: int
    replayed_steps: int

    @property
    def verified(self) -> bool:
        return self.status == "verified"


def select_strategy(
    target_step: int,
    checkpoint_interval: int,
    cost_model: ReplayCostModel,
    requested: ReplayStrategy | str = ReplayStrategy.AUTO,
) -> StrategyDecision:
    """Select a strategy including anchored verification cost."""

    if type(target_step) is not int or target_step < 1:
        raise ValueError(
            "Target step must be a positive integer"
        )

    if (
        type(checkpoint_interval) is not int
        or checkpoint_interval < 1
    ):
        raise ValueError(
            "Checkpoint interval must be positive"
        )

    requested = ReplayStrategy(requested)

    # Two endpoint probes plus estimated midpoint probes.
    probes = 2 + ceil(log2(target_step))

    # Approximation assuming regularly spaced checkpoints.
    average_distance = min(
        target_step,
        (checkpoint_interval - 1) / 2,
    )

    binary_steps = ceil(
        probes * average_distance
    )

    # Sequential replay starts at checkpoint zero.
    sequential_cost = cost_model.estimate(
        restorations=1,
        replayed_steps=target_step,
    )

    # Binary search also requires anchored verification.
    binary_cost = cost_model.estimate(
        restorations=probes + 1,
        replayed_steps=binary_steps + target_step,
    )

    if requested == ReplayStrategy.AUTO:

        if sequential_cost <= binary_cost:
            selected = ReplayStrategy.SEQUENTIAL

            reason = (
                "Anchored sequential replay avoids "
                "redundant binary probes."
            )

        else:
            selected = ReplayStrategy.BINARY

            reason = (
                "Binary replay has lower estimated cost."
            )

    else:
        selected = requested
        reason = "Strategy explicitly requested by caller."

    return StrategyDecision(
        requested=requested,
        selected=selected,
        sequential_cost_ms=sequential_cost,
        binary_cost_ms=binary_cost,
        estimated_binary_probes=probes,
        estimated_binary_steps=binary_steps,
        reason=reason,
    )


def localize_verified(
    replay: ReplayEngine,
    target_step: int,
    *,
    checkpoint_interval: int,
    cost_model: ReplayCostModel,
    strategy: ReplayStrategy | str = ReplayStrategy.AUTO,
) -> VerifiedLocalization:
    """Localize a failure without trusting later checkpoints."""

    decision = select_strategy(
        target_step,
        checkpoint_interval,
        cost_model,
        strategy,
    )

    outcomes: dict[int, bool] = {}

    restorations = 0
    replayed_steps = 0

    localization = BisectionResult(False)

    if decision.selected == ReplayStrategy.BINARY:

        probe = ReplayProbe(replay)

        def track_probe(target):
            nonlocal restorations, replayed_steps

            result = probe(target)

            outcomes[target] = result.failure_found

            restorations += 1
            replayed_steps += result.replayed_steps

            return result

        try:
            localization = BisectionEngine(
                track_probe
            ).bisect(0, target_step)

        except ValueError:
            if not outcomes.get(0):
                raise

            return VerifiedLocalization(
                localization=BisectionResult(
                    False,
                    replay_count=restorations,
                    replayed_steps=replayed_steps,
                ),
                decision=decision,
                status="inconsistent_replay",
                note="Checkpoint zero was reported as failing.",
                restorations=restorations,
                replayed_steps=replayed_steps,
            )

    # Mandatory anchored replay for both strategies.
    anchored = replay.replay_to(
        target_step,
        from_initial=True,
    )

    ReplayProbe._validate_result(
        anchored,
        target_step,
    )

    restorations += 1
    replayed_steps += anchored.replayed_steps

    first = anchored.first_anomaly

    def finish(
        status,
        note,
        failure_found=False,
    ):
        return VerifiedLocalization(
            localization=BisectionResult(
                failure_found=failure_found,

                first_failing_step=(
                    first if failure_found else None
                ),

                last_healthy_step=(
                    first - 1 if failure_found else None
                ),

                iterations=localization.iterations,
                replay_count=restorations,
                replayed_steps=replayed_steps,
            ),

            decision=decision,
            status=status,
            note=note,
            restorations=restorations,
            replayed_steps=replayed_steps,
        )

    if decision.selected == ReplayStrategy.BINARY:

        if any(
            outcome != (
                first is not None and target >= first
            )
            for target, outcome in outcomes.items()
        ):
            return finish(
                "inconsistent_replay",
                "Binary probes disagreed with anchored replay.",
            )

        if localization.first_failing_step != first:
            return finish(
                "inconsistent_replay",
                "Binary and anchored boundaries differed.",
            )

    if first is None:
        return finish(
            "not_reproduced",
            "Anchored replay did not reproduce the failure.",
        )

    if first != target_step:
        return finish(
            "inconsistent_replay",
            "Replay failed at a different step than observed.",
        )

    if anchored.last_completed_step != first - 1:
        return finish(
            "inconsistent_replay",
            "Replay returned an invalid healthy boundary.",
        )

    return finish(
        "verified",
        "Anchored replay verified the failure boundary.",
        failure_found=True,
    )