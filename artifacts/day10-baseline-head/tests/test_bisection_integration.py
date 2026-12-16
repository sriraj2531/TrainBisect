
import pytest

from trainbisect.bisect import BisectionEngine
from trainbisect.contracts import ReplayResult
from trainbisect.replay_probe import ReplayProbe


class FakeReplayEngine:
    """Simulate deterministic checkpoint-based replay."""

    def __init__(
        self,
        failure_step: int | None = None,
        checkpoint_interval: int = 10,
    ):
        self.failure_step = failure_step
        self.checkpoint_interval = checkpoint_interval
        self.calls = []

    def replay_to(
        self,
        target_step: int,
    ) -> ReplayResult:

        self.calls.append(target_step)

        checkpoint_step = (
            target_step // self.checkpoint_interval
        ) * self.checkpoint_interval

        # The checkpoint already contains failure history.
        if (
            self.failure_step is not None
            and self.failure_step <= checkpoint_step
        ):
            return ReplayResult(
                requested_step=target_step,
                last_completed_step=checkpoint_step,
                first_anomaly=self.failure_step,
                replayed_steps=0,
            )

        # Failure occurs while replaying training.
        if (
            self.failure_step is not None
            and self.failure_step <= target_step
        ):
            return ReplayResult(
                requested_step=target_step,
                last_completed_step=self.failure_step,
                first_anomaly=self.failure_step,
                replayed_steps=(
                    self.failure_step - checkpoint_step
                ),
            )

        # Training reaches the target without failure.
        return ReplayResult(
            requested_step=target_step,
            last_completed_step=target_step,
            first_anomaly=None,
            replayed_steps=target_step - checkpoint_step,
        )


def test_bisection_integration():
    replay = FakeReplayEngine(failure_step=73)

    engine = BisectionEngine(ReplayProbe(replay))

    result = engine.bisect(0, 100)

    assert result.failure_found is True
    assert result.first_failing_step == 73
    assert result.last_healthy_step == 72
    assert result.iterations == 7
    assert result.replay_count == 9
    assert result.replayed_steps == 19


def test_probe_sequence():
    replay = FakeReplayEngine(failure_step=73)

    engine = BisectionEngine(ReplayProbe(replay))
    engine.bisect(0, 100)

    assert replay.calls == [
        0, 100, 50, 75, 62, 68, 71, 73, 72
    ]


@pytest.mark.parametrize(
    "failure_step",
    [1, 10, 25, 50, 73, 99, 100],
)
def test_different_failure_positions(failure_step):
    replay = FakeReplayEngine(
        failure_step=failure_step
    )

    engine = BisectionEngine(ReplayProbe(replay))

    result = engine.bisect(0, 100)

    assert result.failure_found is True
    assert result.first_failing_step == failure_step
    assert result.last_healthy_step == failure_step - 1


@pytest.mark.parametrize(
    "interval",
    [1, 5, 10, 25, 100],
)
def test_different_checkpoint_intervals(interval):
    replay = FakeReplayEngine(
        failure_step=73,
        checkpoint_interval=interval,
    )

    result = BisectionEngine(
        ReplayProbe(replay)
    ).bisect(0, 100)

    assert result.first_failing_step == 73
    assert result.last_healthy_step == 72


def test_integration_no_failure():
    replay = FakeReplayEngine()

    engine = BisectionEngine(ReplayProbe(replay))

    result = engine.bisect(0, 100)

    assert result.failure_found is False
    assert result.first_failing_step is None
    assert result.last_healthy_step == 100
    assert result.replay_count == 2


def test_integration_determinism():
    replay = FakeReplayEngine(failure_step=73)

    engine = BisectionEngine(ReplayProbe(replay))

    first = engine.bisect(0, 100)
    second = engine.bisect(0, 100)

    assert first == second


def test_integration_efficiency():
    replay = FakeReplayEngine(failure_step=777)

    engine = BisectionEngine(ReplayProbe(replay))

    result = engine.bisect(0, 1024)

    assert result.first_failing_step == 777
    assert result.iterations <= 10
    assert result.replay_count <= 12
    assert result.replayed_steps <= 108


def test_transient_anomaly_history():
    replay = FakeReplayEngine(failure_step=73)

    probe = ReplayProbe(replay)

    assert probe(72).failure_found is False
    assert probe(73).failure_found is True
    assert probe(90).failure_found is True

    result = BisectionEngine(probe).bisect(0, 100)

    assert result.first_failing_step == 73


def test_checkpoint_reduces_simulated_replay_work():
    frequent = FakeReplayEngine(
        failure_step=73,
        checkpoint_interval=10,
    )

    infrequent = FakeReplayEngine(
        failure_step=73,
        checkpoint_interval=100,
    )

    frequent_result = BisectionEngine(
        ReplayProbe(frequent)
    ).bisect(0, 100)

    infrequent_result = BisectionEngine(
        ReplayProbe(infrequent)
    ).bisect(0, 100)

    assert frequent_result.first_failing_step == 73
    assert infrequent_result.first_failing_step == 73

    assert (
        frequent_result.replayed_steps
        < infrequent_result.replayed_steps
    )
