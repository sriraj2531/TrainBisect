import json

import pytest

from examples.fault_injection import make_factory
from trainbisect.checkpoint import CheckpointManager
from trainbisect.trainer import train


@pytest.mark.parametrize(
    "fault",
    [1, 3, 4, 7, 12]
)
def test_localization(tmp_path, fault):
    """Verify failure localization at different steps."""

    manager = CheckpointManager(
        tmp_path / "cp",
        interval=3
    )

    result = train(
        context_factory=make_factory(fault),
        checkpoint_manager=manager,
        total_steps=12,
        output_dir=tmp_path
    )

    # Verify that the failed optimizer update
    # was not counted as completed.
    assert result.last_completed_step == fault - 1

    # Verify that a diagnostic report was generated.
    assert result.report is not None

    # Verify the first failing step.
    assert (
        result.report.localization.first_failing_step
        == fault
    )

    # Verify the last healthy step.
    assert (
        result.report.localization.last_healthy_step
        == fault - 1
    )

    # Verify that bisection performed replay probes.
    assert (
        result.report.localization.replay_count >= 2
    )

    # Read the generated diagnostic report.
    payload = json.loads(
        (tmp_path / "diagnostic.json").read_text()
    )

    # Verify strict JSON serialization of NaN.
    assert payload["metrics"]["loss"] is None

    assert (
        payload["metrics"]["non_finite_values"]["/loss"]
        == "nan"
    )

    # Verify the number of recorded training steps.
    assert len(
        (tmp_path / "metrics.jsonl")
        .read_text()
        .splitlines()
    ) == fault


def test_healthy_run(tmp_path):
    """Verify that normal training finishes successfully."""

    manager = CheckpointManager(
        tmp_path / "cp",
        interval=3
    )

    result = train(
        context_factory=make_factory(None),
        checkpoint_manager=manager,
        total_steps=12,
        output_dir=tmp_path
    )

    # All training steps must complete.
    assert result.last_completed_step == 12

    # No failure report should be generated.
    assert result.report is None

    assert not (
        tmp_path / "diagnostic.json"
    ).exists()


def test_reject_stale_checkpoints(tmp_path):
    """Verify that old checkpoints cannot corrupt a new run."""

    manager = CheckpointManager(
        tmp_path / "cp",
        interval=3
    )

    # Execute the first training run.
    train(
        context_factory=make_factory(None),
        checkpoint_manager=manager,
        total_steps=2,
        output_dir=tmp_path
    )

    # Attempt to reuse the same checkpoint directory.
    with pytest.raises(
        ValueError,
        match="fresh checkpoint"
    ):

        train(
            context_factory=make_factory(None),
            checkpoint_manager=manager,
            total_steps=2,
            output_dir=tmp_path
        )
        
    