import json

import pytest

from examples.benchmark_replay import (
    benchmark_interval,
    run_benchmark,
)


@pytest.mark.parametrize(
    "interval",
    [5, 10, 25, 50, 100],
)
def test_benchmark_localization(interval):
    """Verify localization across checkpoint intervals."""

    result = benchmark_interval(interval)

    assert result.first_failing_step == 73
    assert result.linear_replayed_steps == 73
    assert result.checkpoint_count >= 1
    assert result.checkpoint_bytes > 0
    assert result.replay_count >= 2
    assert result.localization_seconds >= 0
    assert result.linear_seconds >= 0


def test_frequent_checkpoint_efficiency():
    """Frequent checkpoints should reduce replay work."""

    frequent = benchmark_interval(5)
    infrequent = benchmark_interval(100)

    assert (
        frequent.replayed_steps
        < infrequent.replayed_steps
    )


def test_replay_reduction():
    """Verify the replay reduction calculation."""

    result = benchmark_interval(10)

    expected = 100 * (
        1 - result.replayed_steps
        / result.linear_replayed_steps
    )

    assert result.replay_reduction_percent == (
        pytest.approx(expected)
    )


def test_benchmark_serialization():
    """Ensure benchmark results support strict JSON."""

    result = benchmark_interval(10)

    payload = result.to_dict()

    encoded = json.dumps(
        payload,
        allow_nan=False,
    )

    decoded = json.loads(encoded)

    assert decoded["first_failing_step"] == 73

    assert (
        "replay_reduction_percent"
        in decoded
    )


def test_multiple_intervals():
    """Verify execution of multiple benchmark cases."""

    results = run_benchmark(
        intervals=(5, 10, 25)
    )

    assert len(results) == 3

    assert [
        result.checkpoint_interval
        for result in results
    ] == [5, 10, 25]


@pytest.mark.parametrize(
    "interval",
    [0, -1],
)
def test_invalid_interval(interval):

    with pytest.raises(ValueError):
        benchmark_interval(interval)


@pytest.mark.parametrize(
    "failure_step",
    [0, -1, 101],
)
def test_invalid_failure_step(failure_step):

    with pytest.raises(ValueError):
        benchmark_interval(
            checkpoint_interval=10,
            failure_step=failure_step,
        )