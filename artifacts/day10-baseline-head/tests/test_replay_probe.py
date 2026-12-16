
from unittest.mock import Mock

import pytest

from trainbisect.bisect import ProbeResult
from trainbisect.contracts import ReplayResult
from trainbisect.replay_probe import ReplayProbe


def make_probe(result):
    replay_engine = Mock()
    replay_engine.replay_to.return_value = result

    return ReplayProbe(replay_engine), replay_engine


def test_probe_healthy():
    probe, replay = make_probe(
        ReplayResult(
            requested_step=50,
            last_completed_step=50,
            first_anomaly=None,
            replayed_steps=25,
        )
    )

    assert probe(50) == ProbeResult(False, 25)

    replay.replay_to.assert_called_once_with(50)


def test_probe_failure():
    probe, _ = make_probe(
        ReplayResult(
            requested_step=100,
            last_completed_step=73,
            first_anomaly=73,
            replayed_steps=23,
        )
    )

    assert probe(100) == ProbeResult(True, 23)


def test_probe_initial_checkpoint():
    probe, _ = make_probe(
        ReplayResult(0, 0, None, 0)
    )

    assert probe(0) == ProbeResult(False, 0)


def test_probe_checkpoint_with_anomaly():
    probe, _ = make_probe(
        ReplayResult(100, 100, 73, 0)
    )

    assert probe(100) == ProbeResult(True, 0)


def test_failure_before_optimizer_update():
    probe, _ = make_probe(
        ReplayResult(100, 72, 73, 23)
    )

    assert probe(100) == ProbeResult(True, 23)


def test_negative_target():
    probe, replay = make_probe(None)

    with pytest.raises(ValueError):
        probe(-1)

    replay.replay_to.assert_not_called()


@pytest.mark.parametrize("target", [1.5, "50", True])
def test_invalid_target_type(target):
    probe, replay = make_probe(None)

    with pytest.raises(TypeError):
        probe(target)

    replay.replay_to.assert_not_called()


def test_invalid_replay_result():
    probe, _ = make_probe(None)

    with pytest.raises(TypeError):
        probe(50)


def test_mismatched_target():
    probe, _ = make_probe(
        ReplayResult(40, 40, None, 10)
    )

    with pytest.raises(
        ValueError,
        match="Replay target does not match",
    ):
        probe(50)


def test_incomplete_healthy_replay():
    probe, _ = make_probe(
        ReplayResult(50, 40, None, 10)
    )

    with pytest.raises(
        ValueError,
        match="Replay ended before reaching target",
    ):
        probe(50)


@pytest.mark.parametrize("anomaly", [0, -1, 51])
def test_invalid_anomaly_step(anomaly):
    probe, _ = make_probe(
        ReplayResult(50, 50, anomaly, 25)
    )

    with pytest.raises(ValueError):
        probe(50)


def test_anomaly_beyond_replay_progress():
    probe, _ = make_probe(
        ReplayResult(100, 50, 73, 10)
    )

    with pytest.raises(
        ValueError,
        match="Anomaly occurs beyond replay progress",
    ):
        probe(100)


@pytest.mark.parametrize("completed", [-1, 51])
def test_invalid_completed_step(completed):
    probe, _ = make_probe(
        ReplayResult(50, completed, None, 10)
    )

    with pytest.raises(ValueError):
        probe(50)


@pytest.mark.parametrize("replayed", [-1, 51])
def test_invalid_replayed_steps(replayed):
    probe, _ = make_probe(
        ReplayResult(50, 50, None, replayed)
    )

    with pytest.raises(ValueError):
        probe(50)


def test_invalid_replayed_steps_type():
    probe, _ = make_probe(
        ReplayResult(50, 50, None, 2.5)
    )

    with pytest.raises(TypeError):
        probe(50)


def test_invalid_anomaly_type():
    probe, _ = make_probe(
        ReplayResult(50, 50, 25.5, 25)
    )

    with pytest.raises(TypeError):
        probe(50)


def test_replay_exception():
    replay = Mock()

    replay.replay_to.side_effect = RuntimeError(
        "Checkpoint restoration failed"
    )

    probe = ReplayProbe(replay)

    with pytest.raises(
        RuntimeError,
        match="Checkpoint restoration failed",
    ):
        probe(50)
