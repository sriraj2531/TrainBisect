"""Public session replay strategy integration tests."""

import json
import math
from unittest.mock import Mock

import pytest
import torch

from torch import nn

from trainbisect import (
    ReplayBatch,
    ReplayCostModel,
    ReplayStrategy,
    TrainBisect,
)

from trainbisect.checkpoint import CheckpointManager
from trainbisect.debugger import diagnose_stop


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def create_session(run_dir, **options):

    model = nn.Linear(
        1,
        1,
        bias=False,
    )

    with torch.no_grad():
        model.weight.fill_(1.0)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01,
    )

    return TrainBisect(
        model,
        optimizer,
        nn.MSELoss(),
        run_dir=run_dir,
        **options,
    )


def batch_at(step):

    inputs = torch.ones(3, 1)

    targets = torch.zeros(3, 1)

    if step == 4:
        targets[1, 0] = math.nan

    return ReplayBatch(
        inputs,
        targets,
        [0, 1, 2],
        1,
        f"batch-{step}",
    )


def run_failure(run_dir, **options):

    session = create_session(
        run_dir,
        replay_batch=batch_at,
        checkpoint_interval=2,
        **options,
    )

    with session:

        for step in range(1, 5):

            batch = batch_at(step)

            result = session.step(
                batch.inputs,
                batch.targets,
                sample_ids=batch.sample_ids,
                epoch=batch.epoch,
                batch_id=batch.batch_id,
            )

            if result.should_stop:
                break

    return session


def test_default_strategy_is_binary(tmp_path):

    session = create_session(
        tmp_path / "default"
    )

    assert (
        session.replay_strategy
        == ReplayStrategy.BINARY
    )


def test_default_cache_disabled(tmp_path):

    with create_session(
        tmp_path / "default-cache"
    ) as session:

        stats = session.checkpoints.cache_statistics()

        assert stats["max_entries"] == 0


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_valid_strategy_configuration(
    tmp_path,
    strategy,
):

    session = create_session(
        tmp_path / strategy,
        replay_strategy=strategy,
    )

    assert (
        session.replay_strategy.value
        == strategy
    )


def test_enum_strategy_configuration(tmp_path):

    session = create_session(
        tmp_path / "enum",
        replay_strategy=ReplayStrategy.AUTO,
    )

    assert (
        session.replay_strategy
        == ReplayStrategy.AUTO
    )


def test_invalid_strategy_rejected(tmp_path):

    run_dir = tmp_path / "invalid"

    with pytest.raises(
        ValueError,
        match="replay_strategy",
    ):

        create_session(
            run_dir,
            replay_strategy="unsupported",
        )

    assert not run_dir.exists()


def test_custom_cost_model(tmp_path):

    model = ReplayCostModel(
        restore_ms=12.0,
        step_ms=2.5,
    )

    session = create_session(
        tmp_path / "cost",
        replay_cost_model=model,
    )

    assert session.replay_cost_model == model


def test_invalid_cost_model_type(tmp_path):

    with pytest.raises(
        TypeError,
        match="replay_cost_model",
    ):

        create_session(
            tmp_path / "invalid-cost",
            replay_cost_model={"restore_ms": 8},
        )


@pytest.mark.parametrize(
    "entries",
    [-1, 1.5, True],
)
def test_invalid_cache_entries(
    tmp_path,
    entries,
):

    with pytest.raises(
        ValueError,
        match="checkpoint_cache_entries",
    ):

        create_session(
            tmp_path / "invalid-entries",
            checkpoint_cache_entries=entries,
        )


@pytest.mark.parametrize(
    "size",
    [-1, 1.5, True],
)
def test_invalid_cache_bytes(
    tmp_path,
    size,
):

    with pytest.raises(
        ValueError,
        match="checkpoint_cache_bytes",
    ):

        create_session(
            tmp_path / "invalid-bytes",
            checkpoint_cache_bytes=size,
        )


def test_configured_cache_capacity(tmp_path):

    with create_session(
        tmp_path / "cache",
        checkpoint_cache_entries=4,
        checkpoint_cache_bytes=1024 * 1024,
    ) as session:

        stats = session.checkpoints.cache_statistics()

        assert stats["max_entries"] == 4

        assert stats["max_bytes"] == 1024 * 1024


def test_configuration_persisted(tmp_path):

    run = tmp_path / "configuration"

    with create_session(
        run,
        replay_strategy="auto",
        replay_cost_model=ReplayCostModel(
            restore_ms=10.0,
            step_ms=2.0,
        ),
        checkpoint_cache_entries=4,
        checkpoint_cache_bytes=1024 * 1024,
    ):
        pass

    configuration = load_json(
        run / "config.json"
    )

    assert configuration["replay_strategy"] == "auto"

    assert configuration["replay_cost_model"] == {
        "restore_ms": 10.0,
        "step_ms": 2.0,
    }

    assert configuration["checkpoint_cache_entries"] == 4

    assert (
        configuration["checkpoint_cache_bytes"]
        == 1024 * 1024
    )


def test_existing_metadata_preserved(tmp_path):

    run = tmp_path / "metadata"

    run.mkdir()

    (run / "config.json").write_text(
        json.dumps({
            "experiment_name": "external-training",
            "dataset": "synthetic",
        }),
        encoding="utf-8",
    )

    with create_session(
        run,
        replay_strategy="sequential",
    ):
        pass

    configuration = load_json(
        run / "config.json"
    )

    assert (
        configuration["experiment_name"]
        == "external-training"
    )

    assert configuration["dataset"] == "synthetic"

    assert (
        configuration["replay_strategy"]
        == "sequential"
    )


def test_custom_checkpoint_manager_preserved(tmp_path):

    manager = CheckpointManager(
        tmp_path / "custom-checkpoints",
        interval=3,
        cache_max_entries=2,
        cache_max_bytes=4096,
    )

    run = tmp_path / "custom-run"

    with create_session(
        run,
        checkpoint_manager=manager,
    ) as session:

        assert session.checkpoints is manager

        stats = manager.cache_statistics()

        assert stats["max_entries"] == 2

        assert stats["max_bytes"] == 4096

    configuration = load_json(
        run / "config.json"
    )

    assert configuration["checkpoint_interval"] == 3

    assert configuration["checkpoint_cache_entries"] == 2

    assert configuration["checkpoint_cache_bytes"] == 4096


@pytest.mark.parametrize(
    "options",
    [
        {"checkpoint_cache_entries": 4},
        {"checkpoint_cache_bytes": 4096},
    ],
)
def test_custom_manager_conflicting_options(
    tmp_path,
    options,
):

    manager = CheckpointManager(
        tmp_path / "checkpoints"
    )

    with pytest.raises(
        ValueError,
        match="Configure caching directly",
    ):

        create_session(
            tmp_path / "conflict",
            checkpoint_manager=manager,
            **options,
        )


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_real_training_failure_localization(
    tmp_path,
    strategy,
):

    session = run_failure(
        tmp_path / strategy,
        replay_strategy=strategy,
    )

    assert session.last_completed_step == 3

    assert session.report is not None

    assert (
        session.report.localization_status
        == "verified"
    )

    assert (
        session.report.localization.first_failing_step
        == 4
    )

    assert (
        session.report.localization.last_healthy_step
        == 3
    )


@pytest.mark.parametrize(
    "strategy",
    ["sequential", "auto"],
)
def test_strategy_forwarded_to_debugger(
    tmp_path,
    monkeypatch,
    strategy,
):

    tracked = Mock(
        wraps=diagnose_stop
    )

    monkeypatch.setattr(
        "trainbisect.session.diagnose_stop",
        tracked,
    )

    cost = ReplayCostModel(
        restore_ms=15.0,
        step_ms=2.0,
    )

    run_failure(
        tmp_path / strategy,
        replay_strategy=strategy,
        replay_cost_model=cost,
    )

    tracked.assert_called_once()

    options = tracked.call_args.kwargs

    assert (
        options["replay_strategy"]
        == ReplayStrategy(strategy)
    )

    assert options["replay_cost_model"] == cost

    assert options["checkpoint_interval"] == 2


def test_diagnostic_parity(tmp_path):
    """Verify diagnostic equivalence across replay strategies."""

    sessions = [
        run_failure(
            tmp_path / strategy,
            replay_strategy=strategy,
        )
        for strategy in (
            "binary",
            "sequential",
            "auto",
        )
    ]

    reference = sessions[0].report

    assert reference is not None
    assert reference.localization_status == "verified"

    for session in sessions[1:]:

        report = session.report

        assert report is not None

        assert (
            report.localization_status
            == reference.localization_status
        )

        assert (
            report.diagnosis_status
            == reference.diagnosis_status
        )

        assert (
            report.localization.failure_found
            == reference.localization.failure_found
        )

        assert (
            report.localization.first_failing_step
            == reference.localization.first_failing_step
        )

        assert (
            report.localization.last_healthy_step
            == reference.localization.last_healthy_step
        )

        if reference.root_cause is None:

            assert report.root_cause is None

        else:

            assert report.root_cause is not None

            actual = report.root_cause.to_dict()
            expected = reference.root_cause.to_dict()

            # Independent sessions must retain their own IDs.
            assert actual["run_id"] == session.run_id

            assert (
                expected["run_id"]
                == sessions[0].run_id
            )

            assert actual["run_id"] != expected["run_id"]

            # Run identity is metadata, not diagnostic evidence.
            actual = {
                key: value
                for key, value in actual.items()
                if key != "run_id"
            }

            expected = {
                key: value
                for key, value in expected.items()
                if key != "run_id"
            }

            assert actual == expected


def test_auto_strategy_with_cache(tmp_path):

    session = run_failure(
        tmp_path / "cached-auto",
        replay_strategy="auto",
        checkpoint_cache_entries=4,
        checkpoint_cache_bytes=1024 * 1024,
    )

    assert (
        session.report.localization_status
        == "verified"
    )

    stats = session.checkpoints.cache_statistics()

    assert stats["max_entries"] == 4

    assert (
        stats["estimated_bytes"]
        <= 1024 * 1024
    )


def test_auto_without_replay_source(tmp_path):

    with create_session(
        tmp_path / "no-replay",
        replay_strategy="auto",
    ) as session:

        batch = batch_at(4)

        result = session.step(
            batch.inputs,
            batch.targets,
            sample_ids=batch.sample_ids,
        )

        assert result.should_stop

        assert (
            result.report.localization_status
            == "unavailable"
        )


def test_auto_replay_budget_exhaustion(tmp_path):

    session = run_failure(
        tmp_path / "budget",
        replay_strategy="auto",
        max_replayed_steps=1,
    )

    assert (
        session.report.localization_status
        == "replay_budget_exhausted"
    )

    assert (
        session.report.localization.first_failing_step
        is None
    )


@pytest.mark.parametrize(
    "interval",
    [0, -1, True],
)
def test_invalid_checkpoint_interval(
    tmp_path,
    interval,
):

    with pytest.raises(
        ValueError,
        match="checkpoint_interval",
    ):

        create_session(
            tmp_path / "invalid-interval",
            checkpoint_interval=interval,
        )
        
        