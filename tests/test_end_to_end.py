
import pytest
import torch

from examples.bisection_demo import (
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayEngine
from trainbisect.replay_probe import ReplayProbe
from trainbisect.bisect import BisectionEngine


def build_engine(
    directory,
    failure_step=73,
    interval=10,
    total_steps=100,
):

    manager = CheckpointManager(
        checkpoint_dir=directory,
        interval=interval,
    )

    observed_failure = train_and_checkpoint(
        manager,
        total_steps=total_steps,
        failure_step=failure_step,
    )

    replay = ReplayEngine(
        checkpoint_manager=manager,
        context_factory=lambda: create_context(
            failure_step
        ),
    )

    engine = BisectionEngine(
        ReplayProbe(replay)
    )

    return engine, observed_failure


def test_end_to_end_failure_localization(tmp_path):

    engine, observed_failure = build_engine(
        tmp_path
    )

    result = engine.bisect(0, 100)

    assert observed_failure == 73
    assert result.failure_found is True
    assert result.first_failing_step == 73
    assert result.last_healthy_step == 72
    assert result.iterations == 7
    assert result.replay_count == 9
    assert result.replayed_steps == 22


@pytest.mark.parametrize(
    "failure_step",
    [1, 25, 50, 73, 100],
)
def test_real_failure_positions(
    tmp_path,
    failure_step,
):

    engine, observed_failure = build_engine(
        tmp_path,
        failure_step=failure_step,
    )

    result = engine.bisect(0, 100)

    assert observed_failure == failure_step
    assert result.first_failing_step == failure_step
    assert result.last_healthy_step == failure_step - 1


def test_real_training_without_failure(tmp_path):

    engine, observed_failure = build_engine(
        tmp_path,
        failure_step=None,
    )

    result = engine.bisect(0, 100)

    assert observed_failure is None
    assert result.failure_found is False
    assert result.first_failing_step is None
    assert result.last_healthy_step == 100


def test_end_to_end_determinism(tmp_path):

    engine, _ = build_engine(tmp_path)

    first = engine.bisect(0, 100)
    second = engine.bisect(0, 100)

    assert first == second


@pytest.mark.parametrize(
    "interval",
    [5, 10, 25, 50],
)
def test_real_checkpoint_intervals(
    tmp_path,
    interval,
):

    engine, _ = build_engine(
        tmp_path,
        interval=interval,
    )

    result = engine.bisect(0, 100)

    assert result.first_failing_step == 73


def test_checkpoint_replay_efficiency(tmp_path):

    frequent, _ = build_engine(
        tmp_path / "frequent",
        interval=10,
    )

    infrequent, _ = build_engine(
        tmp_path / "infrequent",
        interval=100,
    )

    first = frequent.bisect(0, 100)
    second = infrequent.bisect(0, 100)

    assert first.first_failing_step == 73
    assert second.first_failing_step == 73

    assert (
        first.replayed_steps
        < second.replayed_steps
    )


def test_replay_does_not_modify_original_model(
    tmp_path,
):

    original = create_context()

    before = {
        name: tensor.clone()
        for name, tensor
        in original.model.state_dict().items()
    }

    engine, _ = build_engine(tmp_path)

    engine.bisect(0, 100)

    for name, tensor in (
        original.model.state_dict().items()
    ):
        assert torch.equal(
            before[name],
            tensor,
        )
