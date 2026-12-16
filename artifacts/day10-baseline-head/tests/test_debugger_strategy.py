"""Regression tests for debugger replay strategy integration."""

from unittest.mock import Mock

import pytest

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager

from trainbisect.debugger import (
    diagnose_stop,
    investigate_failure,
)

from trainbisect.replay import ReplayEngine

from trainbisect.replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
)


@pytest.fixture
def replay_case(tmp_path):
    """Create a reproducible training failure."""

    manager = CheckpointManager(
        checkpoint_dir=tmp_path,
        interval=CHECKPOINT_INTERVAL,
        cache_max_entries=4,
    )

    failure_step = train_and_checkpoint(
        manager
    )

    assert failure_step == 73

    replay = ReplayEngine(
        checkpoint_manager=manager,
        context_factory=create_context,
    )

    # Obtain the deterministic observation associated
    # with the failing training step.
    with replay.prepare_step(failure_step) as prepared:

        observed = prepared.evaluate()

    manager.clear_cache()

    return replay, observed


@pytest.mark.parametrize(
    "strategy",
    [
        "binary",
        "sequential",
        "auto",
    ],
)
def test_strategy_verified_boundary(
    replay_case,
    strategy,
):

    replay, observed = replay_case

    report = investigate_failure(
        replay,
        observed,
        replay_strategy=strategy,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    assert report.localization_status == "verified"


def test_default_strategy_matches_binary(
    replay_case,
):

    replay, observed = replay_case

    default_report = investigate_failure(
        replay,
        observed,
    )

    binary_report = investigate_failure(
        replay,
        observed,
        replay_strategy="binary",
    )

    assert (
        default_report.to_dict()
        == binary_report.to_dict()
    )


@pytest.mark.parametrize(
    "strategy",
    ["sequential", "auto"],
)
def test_optimized_strategy_uses_anchored_replay(
    replay_case,
    monkeypatch,
    strategy,
):

    replay, observed = replay_case

    original_replay = replay.replay_to

    tracked_replay = Mock(
        wraps=original_replay
    )

    monkeypatch.setattr(
        replay,
        "replay_to",
        tracked_replay,
    )

    report = investigate_failure(
        replay,
        observed,
        replay_strategy=strategy,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    assert report.localization_status == "verified"

    tracked_replay.assert_called_once_with(
        73,
        from_initial=True,
    )


def test_custom_replay_cost_model(
    replay_case,
):

    replay, observed = replay_case

    report = investigate_failure(
        replay,
        observed,
        replay_strategy=ReplayStrategy.AUTO,
        replay_cost_model=ReplayCostModel(
            restore_ms=15.0,
            step_ms=2.0,
        ),
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    assert report.localization_status == "verified"


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_progress_callbacks(
    replay_case,
    strategy,
):

    replay, observed = replay_case

    events = []

    report = investigate_failure(
        replay,
        observed,
        replay_strategy=strategy,
        progress=events.append,
        checkpoint_interval=CHECKPOINT_INTERVAL,
    )

    assert report.localization_status == "verified"

    assert "verifying_replay" in events

    assert "root_cause" in events

    assert (
        events.index("verifying_replay")
        < events.index("root_cause")
    )


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_diagnose_stop_without_replay(
    replay_case,
    strategy,
):

    _, observed = replay_case

    report = diagnose_stop(
        None,
        observed,
        replay_strategy=strategy,
    )

    assert report.localization_status == "unavailable"


def test_invalid_strategy_rejected(
    replay_case,
):

    replay, observed = replay_case

    with pytest.raises(ValueError):

        investigate_failure(
            replay,
            observed,
            replay_strategy="invalid",
        )


def test_missing_checkpoint_handled(
    replay_case,
    monkeypatch,
):

    replay, observed = replay_case

    monkeypatch.setattr(
        replay,
        "replay_to",
        Mock(
            side_effect=FileNotFoundError(
                "Missing checkpoint"
            )
        ),
    )

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="sequential",
    )

    assert report.localization_status == "unavailable"


def test_unexpected_replay_error_handled(
    replay_case,
    monkeypatch,
):

    replay, observed = replay_case

    monkeypatch.setattr(
        replay,
        "replay_to",
        Mock(
            side_effect=RuntimeError(
                "Unexpected replay failure"
            )
        ),
    )

    report = diagnose_stop(
        replay,
        observed,
        replay_strategy="auto",
    )

    assert (
        report.localization_status
        == "investigation_error"
    )


def test_optimized_strategy_diagnosis_parity(
    replay_case,
):

    replay, observed = replay_case

    reports = [
        investigate_failure(
            replay,
            observed,
            replay_strategy=strategy,
            checkpoint_interval=CHECKPOINT_INTERVAL,
        )
        for strategy in (
            "binary",
            "sequential",
            "auto",
        )
    ]

    reference = reports[0]

    for report in reports[1:]:

        assert (
            report.localization_status
            == reference.localization_status
        )

        assert (
            report.diagnosis_status
            == reference.diagnosis_status
        )

        if reference.root_cause is None:

            assert report.root_cause is None

        else:

            assert report.root_cause is not None

            assert (
                report.root_cause.to_dict()
                == reference.root_cause.to_dict()
            )