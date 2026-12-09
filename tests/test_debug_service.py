"""Integration tests for replay-based debugging services."""

import json
import random

import numpy as np
import pytest
import torch

from backend.registry import UnsupportedExperimentError

from backend.services import (
    DebugService,
    RunService,
    RunNotFoundError,
    ReplayUnavailableError,
    InvalidReplayRangeError,
)

from examples.root_cause_demo import create_context

from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import preserve_cpu_rng
from trainbisect.trainer import train


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """Generate a real training run with checkpoints."""

    runs_directory = tmp_path_factory.mktemp("runs")

    output = runs_directory / "integration-run"
    output.mkdir()

    with preserve_cpu_rng():
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        manager = CheckpointManager(
            output / "checkpoints",
            interval=2,
        )

        result = train(
            create_context,
            manager,
            12,
            output,
        )

    assert result.report is not None

    assert (
        result.report.localization.first_failing_step
        == 7
    )

    return runs_directory


@pytest.fixture
def debug_service(trained_run):
    return DebugService(
        run_service=RunService(trained_run)
    )


def test_localize_actual_failure(debug_service):
    result = debug_service.bisect(
        "integration-run",
        0,
        7,
    )

    assert result.failure_found is True
    assert result.first_failing_step == 7
    assert result.last_healthy_step == 6


def test_healthy_interval(debug_service):
    result = debug_service.bisect(
        "integration-run",
        0,
        6,
    )

    assert result.failure_found is False
    assert result.first_failing_step is None
    assert result.last_healthy_step == 6


def test_narrower_interval(debug_service):
    result = debug_service.bisect(
        "integration-run",
        4,
        7,
    )

    assert result.failure_found is True
    assert result.first_failing_step == 7
    assert result.last_healthy_step == 6


def test_replay_statistics(debug_service):
    result = debug_service.bisect(
        "integration-run",
        0,
        7,
    )

    assert result.iterations > 0
    assert result.replay_count >= 2
    assert result.replayed_steps > 0


def test_repeated_replay_is_consistent(debug_service):
    first = debug_service.bisect(
        "integration-run", 0, 7
    )

    second = debug_service.bisect(
        "integration-run", 0, 7
    )

    assert first == second


@pytest.mark.parametrize(
    "start_step,end_step",
    [
        (-1, 7),
        (7, 3),
        (0, 0),
        (5, 5),
        (0, 100),
        (True, 7),
        (0, 7.5),
    ],
)
def test_invalid_replay_ranges(
    debug_service,
    start_step,
    end_step,
):
    with pytest.raises(InvalidReplayRangeError):
        debug_service.bisect(
            "integration-run",
            start_step,
            end_step,
        )


def test_nonexistent_run(debug_service):
    with pytest.raises(RunNotFoundError):
        debug_service.bisect(
            "missing-run",
            0,
            7,
        )


def test_unsupported_experiment(tmp_path):
    directory = tmp_path / "unknown-run"
    directory.mkdir()

    record = {
        "run_id": "unsupported-experiment",
        "step": 7,
    }

    (directory / "metrics.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    service = DebugService(
        run_service=RunService(tmp_path)
    )

    with pytest.raises(UnsupportedExperimentError):
        service.bisect("unknown-run", 0, 7)


def test_missing_checkpoints(tmp_path):
    directory = tmp_path / "sample-run"
    directory.mkdir()

    record = {
        "run_id": "root-cause-demo",
        "step": 7,
    }

    (directory / "metrics.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    service = DebugService(
        run_service=RunService(tmp_path)
    )

    with pytest.raises(ReplayUnavailableError):
        service.bisect("sample-run", 0, 7)


def test_empty_metrics(tmp_path):
    directory = tmp_path / "sample-run"
    directory.mkdir()

    (directory / "metrics.jsonl").touch()

    service = DebugService(
        run_service=RunService(tmp_path)
    )

    with pytest.raises(ReplayUnavailableError):
        service.bisect("sample-run", 0, 7)