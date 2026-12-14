"""Validate measured diagnostic replay performance."""

import pytest

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    FAILURE_STEP,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager

from trainbisect.debugger import diagnose_stop

from trainbisect.instrumented_replay import (
    InstrumentedReplayEngine,
)


@pytest.fixture
def investigation(tmp_path):

    manager = CheckpointManager(
        tmp_path,
        interval=CHECKPOINT_INTERVAL,
        cache_max_entries=4,
    )

    assert train_and_checkpoint(manager) == FAILURE_STEP

    replay = InstrumentedReplayEngine(
        manager,
        create_context,
    )

    with replay.prepare_step(FAILURE_STEP) as prepared:

        observed = prepared.evaluate()

    manager.clear_cache()
    manager.reset_cache_statistics()

    return manager, replay, observed


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_verified_performance(
    investigation,
    strategy,
):

    manager, replay, observed = investigation

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy=strategy,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    performance = report.replay_performance

    assert report.localization_status == "verified"

    assert performance is not None

    assert performance.requested_strategy == strategy

    assert performance.verified

    assert performance.status == "verified"

    assert performance.anchored_verification_completed

    assert performance.checkpoint_restorations >= 1

    assert performance.replayed_steps >= FAILURE_STEP

    assert performance.localization_duration_ms >= 0


@pytest.mark.parametrize(
    "strategy",
    ["sequential", "auto"],
)
def test_sequential_operation_counts(
    investigation,
    strategy,
):

    manager, replay, observed = investigation

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy=strategy,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    performance = report.replay_performance

    assert performance is not None

    assert performance.selected_strategy == "sequential"

    assert performance.checkpoint_restorations == 1

    assert performance.replayed_steps == FAILURE_STEP


def test_binary_operation_counts(investigation):

    manager, replay, observed = investigation

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="binary",
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    performance = report.replay_performance

    assert performance is not None

    assert performance.selected_strategy == "binary"

    assert performance.checkpoint_restorations == (
        report.localization.replay_count + 1
    )

    assert performance.replayed_steps == (
        report.localization.replayed_steps
        + FAILURE_STEP
    )


def test_estimated_costs(investigation):

    manager, replay, observed = investigation

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="auto",
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    performance = report.replay_performance

    assert performance is not None

    assert performance.selection_reason

    assert performance.estimated_binary_cost_ms >= (
        performance.estimated_sequential_cost_ms
    )


def test_partial_budget_measurements(investigation):

    manager, _, observed = investigation

    replay = InstrumentedReplayEngine(
        manager,
        create_context,
        max_replayed_steps=5,
    )

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="sequential",
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    performance = report.replay_performance

    assert performance is not None

    assert (
        report.localization_status
        == "replay_budget_exhausted"
    )

    assert not performance.verified

    assert performance.checkpoint_restorations == 1

    assert performance.replayed_steps == 5

    assert not performance.anchored_verification_completed

    assert not report.localization.failure_found


def test_cache_measurements(investigation):

    manager, replay, observed = investigation

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="sequential",
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    performance = report.replay_performance

    assert performance is not None

    assert performance.cache_hits == 0

    assert performance.cache_misses == 1

    assert performance.cache_evictions == 0


def test_performance_serialization(investigation):

    manager, replay, observed = investigation

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="auto",
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    payload = report.to_dict()

    assert "replay_performance" in payload

    assert (
        payload["replay_performance"]["schema_version"]
        == 1
    )

    assert (
        payload["replay_performance"]["verified"]
        is True
    )


def test_missing_checkpoint_measurements(investigation):

    manager, replay, observed = investigation

    initial = manager.nearest_checkpoint(0)

    assert initial is not None

    initial.unlink()

    manager.clear_cache()

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="sequential",
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    performance = report.replay_performance

    assert performance is not None

    assert report.localization_status == "unavailable"

    assert not performance.verified

    assert performance.checkpoint_restorations == 0

    assert performance.replayed_steps == 0

    assert not performance.anchored_verification_completed