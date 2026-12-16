"""Tests for cost-aware replay strategy selection."""

import pytest

from trainbisect.contracts import ReplayResult

from trainbisect.replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
    localize_verified,
    select_strategy,
)


class FakeReplay:
    """Deterministic replay provider for strategy tests."""

    def __init__(
        self,
        failure_step=None,
        probe_failure_step=None,
    ):
        self.failure_step = failure_step

        self.probe_failure_step = (
            failure_step
            if probe_failure_step is None
            else probe_failure_step
        )

        self.calls = []

    def replay_to(
        self,
        target_step,
        *,
        from_initial=False,
    ):
        self.calls.append(
            (target_step, from_initial)
        )

        failure = (
            self.failure_step
            if from_initial
            else self.probe_failure_step
        )

        if failure is not None and failure <= target_step:

            return ReplayResult(
                requested_step=target_step,
                last_completed_step=failure - 1,
                first_anomaly=failure,
                replayed_steps=failure,
            )

        return ReplayResult(
            requested_step=target_step,
            last_completed_step=target_step,
            first_anomaly=None,
            replayed_steps=target_step,
        )


COST = ReplayCostModel(
    restore_ms=8.0,
    step_ms=1.0,
)


def test_cost_estimation():

    assert COST.estimate(2, 10) == 26.0


@pytest.mark.parametrize(
    "restore_ms,step_ms",
    [
        (-1, 1),
        (1, -1),
        (float("inf"), 1),
        (1, float("nan")),
    ],
)
def test_invalid_costs(restore_ms, step_ms):

    with pytest.raises(ValueError):
        ReplayCostModel(
            restore_ms,
            step_ms,
        )


def test_negative_operation_count():

    with pytest.raises(ValueError):
        COST.estimate(-1, 10)


def test_auto_selects_sequential():

    decision = select_strategy(
        73,
        10,
        COST,
    )

    assert decision.selected == (
        ReplayStrategy.SEQUENTIAL
    )

    assert (
        decision.sequential_cost_ms
        < decision.binary_cost_ms
    )


def test_explicit_binary_selection():

    decision = select_strategy(
        73,
        10,
        COST,
        requested="binary",
    )

    assert decision.selected == (
        ReplayStrategy.BINARY
    )


def test_explicit_sequential_selection():

    decision = select_strategy(
        73,
        10,
        COST,
        requested="sequential",
    )

    assert decision.selected == (
        ReplayStrategy.SEQUENTIAL
    )


def test_invalid_strategy():

    with pytest.raises(ValueError):
        select_strategy(
            73,
            10,
            COST,
            requested="invalid",
        )


@pytest.mark.parametrize(
    "target,interval",
    [
        (0, 10),
        (-1, 10),
        (73, 0),
        (73, -1),
    ],
)
def test_invalid_bounds(target, interval):

    with pytest.raises(ValueError):
        select_strategy(
            target,
            interval,
            COST,
        )


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_verified_boundary(strategy):

    replay = FakeReplay(
        failure_step=73,
    )

    result = localize_verified(
        replay,
        73,
        checkpoint_interval=10,
        cost_model=COST,
        strategy=strategy,
    )

    assert result.verified

    assert result.localization.failure_found

    assert (
        result.localization.first_failing_step
        == 73
    )

    assert (
        result.localization.last_healthy_step
        == 72
    )


def test_sequential_uses_single_restoration():

    replay = FakeReplay(
        failure_step=73,
    )

    result = localize_verified(
        replay,
        73,
        checkpoint_interval=10,
        cost_model=COST,
        strategy="sequential",
    )

    assert result.restorations == 1
    assert result.replayed_steps == 73

    assert replay.calls == [(73, True)]


def test_binary_uses_anchored_verification():

    replay = FakeReplay(
        failure_step=73,
    )

    result = localize_verified(
        replay,
        73,
        checkpoint_interval=10,
        cost_model=COST,
        strategy="binary",
    )

    assert result.verified
    assert result.restorations > 1

    assert replay.calls[-1] == (73, True)


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_failure_not_reproduced(strategy):

    replay = FakeReplay()

    result = localize_verified(
        replay,
        73,
        checkpoint_interval=10,
        cost_model=COST,
        strategy=strategy,
    )

    assert not result.verified
    assert result.status == "not_reproduced"

    assert (
        result.localization.first_failing_step
        is None
    )


def test_earlier_failure_is_inconsistent():

    replay = FakeReplay(
        failure_step=50,
    )

    result = localize_verified(
        replay,
        73,
        checkpoint_interval=10,
        cost_model=COST,
    )

    assert not result.verified

    assert result.status == (
        "inconsistent_replay"
    )

    assert (
        result.localization.first_failing_step
        is None
    )


def test_binary_probe_disagreement():

    replay = FakeReplay(
        failure_step=73,
        probe_failure_step=50,
    )

    result = localize_verified(
        replay,
        73,
        checkpoint_interval=10,
        cost_model=COST,
        strategy="binary",
    )

    assert not result.verified

    assert result.status == (
        "inconsistent_replay"
    )


def test_first_training_step_failure():

    replay = FakeReplay(
        failure_step=1,
    )

    result = localize_verified(
        replay,
        1,
        checkpoint_interval=10,
        cost_model=COST,
    )

    assert result.verified

    assert (
        result.localization.first_failing_step
        == 1
    )

    assert (
        result.localization.last_healthy_step
        == 0
    )


def test_zero_cost_model():

    decision = select_strategy(
        73,
        10,
        ReplayCostModel(0, 0),
    )

    assert decision.selected == (
        ReplayStrategy.SEQUENTIAL
    )