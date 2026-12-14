"""Coordinate measured and verified replay localization."""

from dataclasses import asdict, dataclass
import logging

from .bisect import BisectionResult

from .replay import ReplayBudgetExceeded

from .replay_performance import ReplayPerformance

from .replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
    select_strategy,
)


@dataclass
class MeasuredLocalization:

    localization: BisectionResult
    status: str
    note: str | None

    performance: ReplayPerformance | None = None


def measure_localization(
    replay,
    target_step,
    operation,
    *,
    strategy=ReplayStrategy.BINARY,
    cost_model=None,
    checkpoint_interval=25,
):

    strategy = ReplayStrategy(strategy)

    if cost_model is None:

        cost_model = ReplayCostModel(
            restore_ms=8.0,
            step_ms=1.0,
        )

    decision = select_strategy(
        target_step=target_step,
        checkpoint_interval=checkpoint_interval,
        cost_model=cost_model,
        requested=strategy,
        checkpoint_steps=getattr(getattr(replay, "checkpoint_manager", None), "checkpoint_steps", None),
    )

    measurement_factory = getattr(
        replay,
        "measure_localization",
        None,
    )

    # Preserve compatibility with the original
    # replay engine and existing custom engines.
    if not callable(measurement_factory):

        localization, status, note = operation()

        return MeasuredLocalization(
            localization=localization,
            status=status,
            note=note,
        )

    collector = None

    try:

        with measurement_factory() as collector:

            localization, status, note = operation()

    except FileNotFoundError:

        localization = BisectionResult(False)

        status = "unavailable"

        note = (
            "A checkpoint or replay input "
            "was unavailable."
        )

    except ReplayBudgetExceeded as error:

        localization = BisectionResult(False)

        status = "replay_budget_exhausted"

        note = str(error)

    except Exception:

        logging.getLogger(__name__).exception(
            "Measured localization failed at step %s",
            target_step,
        )

        localization = BisectionResult(False)

        status = "investigation_error"

        note = (
            "Investigation failed. "
            "See the training log for details."
        )

    measurements = (
        asdict(collector.finish())
        if collector is not None
        else {}
    )

    # Final verification is performed later by
    # the debugger using the restored failing batch.
    performance_status = (
        "pending_batch_verification"
        if status == "verified"
        else status
    )

    performance = ReplayPerformance.from_decision(
        decision,
        **measurements,
        verified=False,
        status=performance_status,
        note=note,
    )

    return MeasuredLocalization(
        localization=localization,
        status=status,
        note=note,
        performance=performance,
    )
