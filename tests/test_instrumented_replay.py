"""Integration tests for instrumented replay execution."""

import pytest

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    FAILURE_STEP,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager

from trainbisect.instrumented_replay import (
    InstrumentedReplayEngine,
)

from trainbisect.replay import (
    ReplayBudgetExceeded,
    ReplayEngine,
)


@pytest.fixture
def manager(tmp_path):

    checkpoints = CheckpointManager(
        tmp_path,
        interval=CHECKPOINT_INTERVAL,
        cache_max_entries=4,
    )

    assert train_and_checkpoint(checkpoints) == FAILURE_STEP

    checkpoints.clear_cache()
    checkpoints.reset_cache_statistics()

    return checkpoints


def create_engine(manager, **options):

    return InstrumentedReplayEngine(
        checkpoint_manager=manager,
        context_factory=create_context,
        **options,
    )


def test_anchored_replay_measurements(manager):

    replay = create_engine(manager)

    with replay.measure_localization() as collector:

        result = replay.replay_to(
            FAILURE_STEP,
            from_initial=True,
        )

    measurements = collector.finish()

    assert result.first_anomaly == FAILURE_STEP

    assert measurements.checkpoint_restorations == 1

    assert measurements.replayed_steps == FAILURE_STEP

    assert measurements.anchored_verification_completed

    assert measurements.localization_duration_ms >= 0


def test_checkpoint_replay_measurements(manager):

    replay = create_engine(manager)

    with replay.measure_localization() as collector:

        result = replay.replay_to(FAILURE_STEP)

    measurements = collector.finish()

    assert result.first_anomaly == FAILURE_STEP

    assert measurements.checkpoint_restorations == 1

    assert measurements.replayed_steps == result.replayed_steps

    assert not measurements.anchored_verification_completed


def test_multiple_replay_invocations(manager):

    replay = create_engine(manager)

    with replay.measure_localization() as collector:

        first = replay.replay_to(35)

        second = replay.replay_to(55)

        third = replay.replay_to(FAILURE_STEP)

    measurements = collector.finish()

    assert measurements.checkpoint_restorations == 3

    assert measurements.replayed_steps == (
        first.replayed_steps
        + second.replayed_steps
        + third.replayed_steps
    )


def test_partial_budget_measurements(manager):

    replay = create_engine(
        manager,
        max_replayed_steps=5,
    )

    with pytest.raises(ReplayBudgetExceeded):

        with replay.measure_localization() as collector:

            replay.replay_to(
                FAILURE_STEP,
                from_initial=True,
            )

    measurements = collector.finish()

    assert measurements.checkpoint_restorations == 1

    assert measurements.replayed_steps == 5

    assert not measurements.anchored_verification_completed


def test_cache_measurements(manager):

    replay = create_engine(manager)

    with replay.measure_localization() as collector:

        replay.replay_to(35)

        replay.replay_to(35)

    measurements = collector.finish()

    assert measurements.cache_hits == 1

    assert measurements.cache_misses == 1

    assert measurements.cache_evictions == 0


def test_empty_measurement_window(manager):

    replay = create_engine(manager)

    with replay.measure_localization() as collector:
        pass

    measurements = collector.finish()

    assert measurements.checkpoint_restorations == 0

    assert measurements.replayed_steps == 0

    assert not measurements.anchored_verification_completed


def test_nested_measurement_rejected(manager):

    replay = create_engine(manager)

    with replay.measure_localization():

        with pytest.raises(RuntimeError):

            with replay.measure_localization():
                pass


def test_independent_measurement_windows(manager):

    replay = create_engine(manager)

    with replay.measure_localization() as first:

        replay.replay_to(35)

    with replay.measure_localization() as second:

        replay.replay_to(55)

    assert first.finish().checkpoint_restorations == 1

    assert second.finish().checkpoint_restorations == 1


def test_replay_without_measurement(manager):

    replay = create_engine(manager)

    result = replay.replay_to(FAILURE_STEP)

    assert result.first_anomaly == FAILURE_STEP


def test_original_engine_parity(manager):

    original = ReplayEngine(
        checkpoint_manager=manager,
        context_factory=create_context,
    )

    instrumented = create_engine(manager)

    expected = original.replay_to(
        FAILURE_STEP,
        from_initial=True,
    )

    with instrumented.measure_localization():

        actual = instrumented.replay_to(
            FAILURE_STEP,
            from_initial=True,
        )

    assert actual == expected


def test_prepared_step_outside_measurement(manager):

    replay = create_engine(manager)

    with replay.measure_localization() as collector:

        replay.replay_to(
            FAILURE_STEP,
            from_initial=True,
        )

    before = collector.finish()

    with replay.prepare_step(FAILURE_STEP) as prepared:

        observation = prepared.evaluate()

    assert observation.metrics.step == FAILURE_STEP

    assert collector.finish() == before


def test_measurement_cleanup_after_exception(manager):

    replay = create_engine(manager)

    with pytest.raises(RuntimeError):

        with replay.measure_localization() as collector:

            replay.replay_to(35)

            raise RuntimeError("Simulated interruption")

    assert collector.finish().checkpoint_restorations == 1

    with replay.measure_localization() as next_collector:

        replay.replay_to(55)

    assert next_collector.finish().checkpoint_restorations == 1