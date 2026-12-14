"""Tests for runtime replay instrumentation."""

from dataclasses import FrozenInstanceError

import pytest

from trainbisect.replay_instrumentation import (
    ReplayInstrumentation,
    ReplayMeasurements,
)


class FakeClock:

    def __init__(self):

        self.value = 0.0

    def __call__(self):

        return self.value

    def advance(self, seconds):

        self.value += seconds


@pytest.fixture
def clock():

    return FakeClock()


@pytest.fixture
def cache():

    return {
        "hits": 0,
        "misses": 0,
        "evictions": 0,
    }


def test_initial_state(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    assert not instrumentation.active


def test_start_measurement(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    assert instrumentation.active


def test_double_start_rejected(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    with pytest.raises(RuntimeError):

        instrumentation.start()


def test_restoration_count(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    for _ in range(5):

        instrumentation.record_restoration()

    result = instrumentation.finish()

    assert result.checkpoint_restorations == 5


def test_replayed_step_count(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    for _ in range(73):

        instrumentation.record_replayed_step()

    result = instrumentation.finish()

    assert result.replayed_steps == 73


def test_duration_measurement(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    clock.advance(0.125)

    result = instrumentation.finish()

    assert result.localization_duration_ms == pytest.approx(
        125.0
    )


def test_anchor_completed(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    instrumentation.record_anchor_completed()

    result = instrumentation.finish()

    assert result.anchored_verification_completed


def test_anchor_not_completed(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    result = instrumentation.finish()

    assert not result.anchored_verification_completed


def test_cache_deltas(clock, cache):

    cache.update({
        "hits": 10,
        "misses": 5,
        "evictions": 2,
    })

    instrumentation = ReplayInstrumentation(
        cache_statistics=lambda: cache,
        clock=clock,
    )

    instrumentation.start()

    cache["hits"] += 4
    cache["misses"] += 3
    cache["evictions"] += 1

    result = instrumentation.finish()

    assert result.cache_hits == 4

    assert result.cache_misses == 3

    assert result.cache_evictions == 1


def test_zero_cache_activity(clock, cache):

    instrumentation = ReplayInstrumentation(
        cache_statistics=lambda: cache,
        clock=clock,
    )

    instrumentation.start()

    result = instrumentation.finish()

    assert result.cache_hits == 0

    assert result.cache_misses == 0

    assert result.cache_evictions == 0


def test_unavailable_cache_statistics(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    result = instrumentation.finish()

    assert result.cache_hits is None

    assert result.cache_misses is None

    assert result.cache_evictions is None


def test_missing_cache_fields(clock):

    instrumentation = ReplayInstrumentation(
        cache_statistics=lambda: {"hits": 0},
        clock=clock,
    )

    instrumentation.start()

    result = instrumentation.finish()

    assert result.cache_hits == 0

    assert result.cache_misses is None

    assert result.cache_evictions is None


def test_cache_reset_detected(clock, cache):

    cache["hits"] = 10

    instrumentation = ReplayInstrumentation(
        cache_statistics=lambda: cache,
        clock=clock,
    )

    instrumentation.start()

    cache["hits"] = 0

    result = instrumentation.finish()

    assert result.cache_hits is None


def test_partial_measurements_preserved(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    instrumentation.record_restoration()

    for _ in range(10):

        instrumentation.record_replayed_step()

    clock.advance(0.05)

    # Simulate an investigation interrupted before
    # anchored verification completed.

    result = instrumentation.finish()

    assert result.checkpoint_restorations == 1

    assert result.replayed_steps == 10

    assert result.localization_duration_ms == pytest.approx(
        50.0
    )

    assert not result.anchored_verification_completed


def test_finish_is_idempotent(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    clock.advance(0.1)

    first = instrumentation.finish()

    clock.advance(1.0)

    second = instrumentation.finish()

    assert first is second

    assert second.localization_duration_ms == pytest.approx(
        100.0
    )


def test_inactive_after_finish(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    instrumentation.finish()

    assert not instrumentation.active


@pytest.mark.parametrize(
    "method",
    [
        "record_restoration",
        "record_replayed_step",
        "record_anchor_completed",
        "finish",
    ],
)
def test_operations_before_start_rejected(
    clock,
    method,
):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    with pytest.raises(RuntimeError):

        getattr(instrumentation, method)()


@pytest.mark.parametrize(
    "method",
    [
        "record_restoration",
        "record_replayed_step",
        "record_anchor_completed",
    ],
)
def test_recording_after_finish_rejected(
    clock,
    method,
):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    instrumentation.finish()

    with pytest.raises(RuntimeError):

        getattr(instrumentation, method)()


def test_measurement_snapshot_immutable(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    result = instrumentation.finish()

    with pytest.raises(FrozenInstanceError):

        result.replayed_steps = 100


def test_measurement_snapshot_type(clock):

    instrumentation = ReplayInstrumentation(
        clock=clock
    )

    instrumentation.start()

    result = instrumentation.finish()

    assert isinstance(
        result,
        ReplayMeasurements,
    )


def test_independent_measurement_windows(clock):

    first = ReplayInstrumentation(
        clock=clock
    )

    second = ReplayInstrumentation(
        clock=clock
    )

    first.start()

    first.record_restoration()

    first.record_replayed_step()

    first_result = first.finish()

    second.start()

    second_result = second.finish()

    assert first_result.checkpoint_restorations == 1

    assert first_result.replayed_steps == 1

    assert second_result.checkpoint_restorations == 0

    assert second_result.replayed_steps == 0