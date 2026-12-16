"""End-to-end performance reporting through TrainBisect."""

import json

import pytest
import torch
from torch import nn

from trainbisect import TrainBisect, ReplayBatch


def batch_at(step):

    inputs = torch.ones(3, 1)

    targets = torch.zeros(3, 1)

    if step == 4:

        targets[1, 0] = float("nan")

    return ReplayBatch(
        inputs=inputs,
        targets=targets,
        sample_ids=[0, 1, 2],
        epoch=1,
        batch_id=f"batch-{step}",
    )


def run_training(run_dir, strategy):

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

    session = TrainBisect(
        model=model,
        optimizer=optimizer,
        loss_fn=nn.MSELoss(),
        run_dir=run_dir,
        replay_batch=batch_at,
        checkpoint_interval=2,
        replay_strategy=strategy,
        checkpoint_cache_entries=4,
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

            if session.report is not None:

                break

    return session


@pytest.mark.parametrize(
    "strategy",
    ["binary", "sequential", "auto"],
)
def test_public_performance_reporting(
    tmp_path,
    strategy,
):

    session = run_training(
        tmp_path / strategy,
        strategy,
    )

    assert session.report is not None

    performance = session.report.replay_performance

    assert performance is not None

    assert performance.requested_strategy == strategy

    assert performance.verified

    assert performance.anchored_verification_completed

    assert (
        session.report.localization.first_failing_step
        == 4
    )


def test_public_strategy_comparison(tmp_path):

    binary = run_training(
        tmp_path / "binary",
        "binary",
    )

    sequential = run_training(
        tmp_path / "sequential",
        "sequential",
    )

    binary_performance = binary.report.replay_performance

    sequential_performance = (
        sequential.report.replay_performance
    )

    assert (
        sequential_performance.checkpoint_restorations
        < binary_performance.checkpoint_restorations
    )

    assert (
        sequential_performance.replayed_steps
        <= binary_performance.replayed_steps
    )

    assert binary_performance.verified

    assert sequential_performance.verified


def test_public_report_json(tmp_path):

    session = run_training(
        tmp_path / "auto",
        "auto",
    )

    path = tmp_path / "performance_report.json"

    session.report.save(path)

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    performance = payload["replay_performance"]

    assert performance["requested_strategy"] == "auto"

    assert performance["selected_strategy"] == "sequential"

    assert performance["verified"] is True

    assert performance["checkpoint_restorations"] == 1

    assert performance["replayed_steps"] == 4