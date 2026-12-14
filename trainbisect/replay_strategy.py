"""Replay strategy selection and verified localization."""

from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from math import ceil, isfinite, log2

from .bisect import BisectionEngine, BisectionResult, ProbeResult
from .checkpoint import CheckpointIntegrityError, CheckpointReplayDistanceError
from .prefix_replay import CertifiedPrefixReplayEngine
from .replay import ReplayBoundaryError, ReplayBudgetExceeded, ReplayEngine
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
    trusted_prefix_step: int | None = None
    binary_probe_restorations: int = 0
    binary_probe_steps: int = 0

    @property
    def verified(self) -> bool:
        return self.status == "verified"


def select_strategy(
    target_step: int,
    checkpoint_interval: int,
    cost_model: ReplayCostModel,
    requested: ReplayStrategy | str = ReplayStrategy.AUTO,
    *,
    checkpoint_steps: Sequence[int] | None = None,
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

    if checkpoint_steps is None:
        average_distance = min(target_step, (checkpoint_interval - 1) / 2)
    else:
        # Estimate uniform probe cost from the sorted index, including retention gaps.
        end = bisect_right(checkpoint_steps, target_step)
        boundaries = (0, *checkpoint_steps[:end], target_step + 1)
        gaps = (right - left for left, right in zip(boundaries, boundaries[1:]))
        average_distance = sum(gap * (gap - 1) for gap in gaps) / (2 * (target_step + 1))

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
    use_trusted_prefix: bool = False,
    on_verification: Callable[[], None] | None = None,
) -> VerifiedLocalization:
    """Verify a candidate from the initial anchor or an independently certified prefix."""
    if use_trusted_prefix and not isinstance(replay, CertifiedPrefixReplayEngine):
        raise TypeError("Trusted-prefix localization requires a CertifiedPrefixReplayEngine")
    manager = getattr(replay, "checkpoint_manager", None)
    decision = select_strategy(
        target_step, checkpoint_interval, cost_model, strategy,
        checkpoint_steps=getattr(manager, "checkpoint_steps", None),
    )

    outcomes: dict[int, ProbeResult] = {}
    restorations = 0
    replayed_steps = 0
    binary_probe_steps = 0
    candidate = None
    trusted_prefix_step = None

    def finish(status, note, first=None):
        return VerifiedLocalization(
            localization=BisectionResult(
                failure_found=first is not None,
                first_failing_step=first,
                last_healthy_step=first - 1 if first is not None else None,
                iterations=candidate.iterations if candidate is not None else 0,
                replay_count=restorations,
                replayed_steps=replayed_steps,
            ),
            decision=decision,
            status=status,
            note=note,
            restorations=restorations,
            replayed_steps=replayed_steps,
            trusted_prefix_step=trusted_prefix_step,
            binary_probe_restorations=len(outcomes),
            binary_probe_steps=binary_probe_steps,
        )

    if decision.selected == ReplayStrategy.BINARY:
        probe = ReplayProbe(replay)

        def track_probe(target):
            nonlocal restorations, replayed_steps, binary_probe_steps
            result = probe(target)
            outcomes[target] = result
            restorations += 1
            replayed_steps += result.replayed_steps
            binary_probe_steps += result.replayed_steps
            return result

        try:
            candidate = BisectionEngine(track_probe).bisect(0, target_step)
        except ReplayBudgetExceeded as error:
            return finish("replay_budget_exhausted", str(error))
        except (CheckpointIntegrityError, CheckpointReplayDistanceError, FileNotFoundError, ReplayBoundaryError):
            # Candidate probes are optional when independent verification is still possible.
            pass
        except ValueError:
            if 0 not in outcomes or not outcomes[0].failure_found:
                raise
            return finish("inconsistent_replay", "Checkpoint zero was reported as failing.")

    if on_verification is not None:
        on_verification()
    verified_replay = None
    if use_trusted_prefix:
        suffix = replay.replay_from_prefix(target_step)
        restorations += suffix.checkpoint_restorations
        replayed_steps += suffix.replayed_steps
        if suffix.completed:
            verified_replay = suffix.replay_result
            trusted_prefix_step = suffix.reused_steps
        elif suffix.status == "replay_budget_exhausted":
            return finish(suffix.status, suffix.note or "The replay step budget was exhausted.")

    if verified_replay is None:
        try:
            verified_replay = replay.replay_to(target_step, from_initial=True)
        except ReplayBudgetExceeded as error:
            return finish("replay_budget_exhausted", str(error))
        except (CheckpointIntegrityError, CheckpointReplayDistanceError, ReplayBoundaryError) as error:
            return finish("inconclusive", str(error))
        except FileNotFoundError:
            return finish("unavailable", "A checkpoint or replay input was unavailable.")
        restorations += 1
        replayed_steps += verified_replay.replayed_steps

    ReplayProbe._validate_result(verified_replay, target_step)
    first = verified_replay.first_anomaly
    for target, probe in outcomes.items():
        expected_failure = first is not None and target >= first
        if probe.failure_found and not expected_failure:
            return finish("inconsistent_replay", "Binary probes disagreed with independent replay.")
        if expected_failure and not probe.failure_found and (
            not isinstance(replay, ReplayEngine) or probe.restored_step is None or probe.restored_step < first
        ):
            return finish("inconsistent_replay", "An executed binary probe disagreed with independent replay.")
    if candidate is not None and candidate.failure_found and candidate.first_failing_step != first:
        return finish("inconsistent_replay", "Binary and independently replayed boundaries differed.")
    if first is None:
        return finish("not_reproduced", "Independent replay did not reproduce the failure.")
    if first != target_step:
        return finish("inconsistent_replay", "Replay failed at a different step than observed.")
    if verified_replay.last_completed_step != first - 1:
        return finish("inconsistent_replay", "Replay returned an invalid healthy boundary.")

    note = (
        "A certified prefix and its replayed suffix verified the failure boundary."
        if trusted_prefix_step is not None else "Anchored replay verified the failure boundary."
    )
    return finish("verified", note, first)
