
import pytest

from trainbisect.bisect import (
    BisectionEngine,
    BisectionResult,
    ProbeResult,
)


def test_bisection_result_success():
    result = BisectionResult(
        failure_found=True,
        first_failing_step=73,
        last_healthy_step=72,
        iterations=7,
        replay_count=9,
        replayed_steps=19,
    )

    assert result.failure_found is True
    assert result.first_failing_step == 73
    assert result.last_healthy_step == 72
    assert result.iterations == 7
    assert result.replay_count == 9
    assert result.replayed_steps == 19


def test_bisection_result_no_failure():
    result = BisectionResult(failure_found=False)

    assert result.failure_found is False
    assert result.first_failing_step is None
    assert result.last_healthy_step is None
    assert result.iterations == 0
    assert result.replay_count == 0
    assert result.replayed_steps == 0


def test_basic_bisection():
    engine = BisectionEngine(lambda step: step >= 73)

    result = engine.bisect(0, 100)

    assert result.failure_found is True
    assert result.first_failing_step == 73
    assert result.last_healthy_step == 72


def test_failure_at_first_step():
    engine = BisectionEngine(lambda step: step >= 1)

    result = engine.bisect(0, 100)

    assert result.first_failing_step == 1
    assert result.last_healthy_step == 0


def test_failure_at_last_step():
    engine = BisectionEngine(lambda step: step >= 100)

    result = engine.bisect(0, 100)

    assert result.first_failing_step == 100
    assert result.last_healthy_step == 99


def test_no_failure():
    engine = BisectionEngine(lambda step: False)

    result = engine.bisect(0, 100)

    assert result.failure_found is False
    assert result.first_failing_step is None
    assert result.last_healthy_step == 100
    assert result.iterations == 0
    assert result.replay_count == 2


def test_single_step_interval():
    engine = BisectionEngine(lambda step: step >= 11)

    result = engine.bisect(10, 11)

    assert result.first_failing_step == 11
    assert result.last_healthy_step == 10
    assert result.iterations == 0
    assert result.replay_count == 2


@pytest.mark.parametrize(
    "low, high",
    [
        (-1, 100),
        (100, 0),
        (50, 50),
    ],
)
def test_invalid_bounds(low, high):
    engine = BisectionEngine(lambda step: False)

    with pytest.raises(ValueError):
        engine.bisect(low, high)


@pytest.mark.parametrize(
    "low, high",
    [
        (0.5, 100),
        (0, 100.5),
        ("0", 100),
        (False, 100),
    ],
)
def test_invalid_bound_types(low, high):
    engine = BisectionEngine(lambda step: False)

    with pytest.raises(TypeError):
        engine.bisect(low, high)


def test_unhealthy_lower_boundary():
    engine = BisectionEngine(lambda step: step >= 10)

    with pytest.raises(
        ValueError,
        match="Lower boundary must be healthy",
    ):
        engine.bisect(20, 100)


def test_nonzero_lower_boundary():
    engine = BisectionEngine(lambda step: step >= 73)

    result = engine.bisect(50, 100)

    assert result.first_failing_step == 73
    assert result.last_healthy_step == 72


def test_bisection_efficiency():
    engine = BisectionEngine(lambda step: step >= 777)

    result = engine.bisect(0, 1024)

    assert result.first_failing_step == 777
    assert result.iterations <= 10
    assert result.replay_count <= 12


def test_bisection_statistics():
    engine = BisectionEngine(lambda step: step >= 73)

    result = engine.bisect(0, 100)

    assert result.iterations == 7
    assert result.replay_count == 9


def test_deterministic_bisection():
    engine = BisectionEngine(lambda step: step >= 73)

    assert engine.bisect(0, 100) == engine.bisect(0, 100)


def test_structured_probe():
    def probe(step):
        return ProbeResult(
            failure_found=step >= 73,
            replayed_steps=step,
        )

    engine = BisectionEngine(probe)
    result = engine.bisect(0, 100)

    assert result.first_failing_step == 73
    assert result.replayed_steps == 571


def test_replayed_steps_tracking():
    calls = []

    def probe(step):
        calls.append(step)

        return ProbeResult(
            failure_found=step >= 73,
            replayed_steps=step,
        )

    result = BisectionEngine(probe).bisect(0, 100)

    assert result.replayed_steps == sum(calls)
    assert result.replay_count == len(calls)
    assert result.replayed_steps == 571
    assert result.replay_count == 9


def test_healthy_replay_statistics():
    def probe(step):
        return ProbeResult(False, step)

    result = BisectionEngine(probe).bisect(0, 100)

    assert result.failure_found is False
    assert result.replayed_steps == 100
    assert result.replay_count == 2


def test_invalid_probe_result():
    engine = BisectionEngine(lambda step: None)

    with pytest.raises(TypeError, match="Invalid probe result"):
        engine.bisect(0, 100)


def test_invalid_probe_callable():
    with pytest.raises(TypeError):
        BisectionEngine(None)


def test_negative_replayed_steps():
    with pytest.raises(ValueError):
        ProbeResult(False, -1)


def test_invalid_replayed_steps_type():
    with pytest.raises(TypeError):
        ProbeResult(False, 2.5)


def test_invalid_failure_status():
    with pytest.raises(TypeError):
        ProbeResult("False", 0)


def test_replay_error():
    def probe(step):
        raise RuntimeError("Replay failed")

    engine = BisectionEngine(probe)

    with pytest.raises(RuntimeError, match="Replay failed"):
        engine.bisect(0, 100)


@pytest.mark.parametrize("failure_step", range(1, 101))
def test_all_failure_positions(failure_step):
    engine = BisectionEngine(
        lambda step: step >= failure_step
    )

    result = engine.bisect(0, 100)

    assert result.first_failing_step == failure_step
    assert result.last_healthy_step == failure_step - 1
    assert result.iterations <= 7
