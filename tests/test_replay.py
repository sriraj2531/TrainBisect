
import random

import numpy as np
import pytest
import torch

from examples.bisection_demo import (
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayEngine


@pytest.fixture
def replay_engine(tmp_path):

    manager = CheckpointManager(
        checkpoint_dir=tmp_path,
        interval=10,
    )

    train_and_checkpoint(
        manager,
        total_steps=100,
        failure_step=73,
    )

    return ReplayEngine(
        checkpoint_manager=manager,
        context_factory=create_context,
    )


def test_initial_checkpoint(replay_engine):

    result = replay_engine.replay_to(0)

    assert result.failed is False
    assert result.last_completed_step == 0
    assert result.replayed_steps == 0


def test_healthy_replay(replay_engine):

    result = replay_engine.replay_to(55)

    assert result.failed is False
    assert result.requested_step == 55
    assert result.last_completed_step == 55
    assert result.replayed_steps == 5


def test_exact_checkpoint(replay_engine):

    result = replay_engine.replay_to(50)

    assert result.failed is False
    assert result.last_completed_step == 50
    assert result.replayed_steps == 0


def test_failure_replay(replay_engine):

    result = replay_engine.replay_to(100)

    assert result.failed is True
    assert result.first_anomaly == 73
    assert result.last_completed_step == 72
    assert result.replayed_steps == 3


def test_before_failure(replay_engine):

    result = replay_engine.replay_to(72)

    assert result.failed is False
    assert result.last_completed_step == 72
    assert result.replayed_steps == 2


def test_exact_failure_step(replay_engine):

    result = replay_engine.replay_to(73)

    assert result.failed is True
    assert result.first_anomaly == 73


def test_failure_predicate(replay_engine):

    assert replay_engine.failure_predicate(72) is False
    assert replay_engine.failure_predicate(73) is True
    assert replay_engine.failure_predicate(100) is True


def test_deterministic_replay(replay_engine):

    first = replay_engine.replay_to(100)
    second = replay_engine.replay_to(100)

    assert first == second


def test_negative_target(replay_engine):

    with pytest.raises(ValueError):
        replay_engine.replay_to(-1)


@pytest.mark.parametrize(
    "target",
    [True, 2.5, "50"],
)
def test_invalid_target(replay_engine, target):

    with pytest.raises(TypeError):
        replay_engine.replay_to(target)


def test_missing_checkpoint(tmp_path):

    manager = CheckpointManager(tmp_path)

    engine = ReplayEngine(
        manager,
        create_context,
    )

    with pytest.raises(FileNotFoundError):
        engine.replay_to(10)


def test_python_rng_preserved(replay_engine):

    state = random.getstate()

    replay_engine.replay_to(100)

    assert random.getstate() == state


def test_numpy_rng_preserved(replay_engine):

    before = np.random.get_state()

    replay_engine.replay_to(100)

    after = np.random.get_state()

    assert before[0] == after[0]
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_torch_rng_preserved(replay_engine):

    before = torch.get_rng_state().clone()

    replay_engine.replay_to(100)

    assert torch.equal(
        before,
        torch.get_rng_state(),
    )


def test_historical_anomaly(tmp_path):

    manager = CheckpointManager(tmp_path)

    context = create_context()

    manager.save(
        model=context.model,
        optimizer=context.optimizer,
        detector=context.detector,
        step=100,
        first_anomaly=73,
    )

    engine = ReplayEngine(
        manager,
        create_context,
    )

    result = engine.replay_to(100)

    assert result.failed is True
    assert result.first_anomaly == 73
    assert result.replayed_steps == 0
