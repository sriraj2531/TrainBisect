import json

import pytest
import torch
from torch import nn

from trainbisect import AdaptiveCheckpointConfig, ReplayBatch, ReplayContext, TrainBisect, TrainingState
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointManager


def make_model():
    model = nn.Linear(2, 1, bias=False)
    nn.init.constant_(model.weight, 0.25)
    return model, torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)


def batch_at(step):
    return ReplayBatch(
        torch.tensor([[1.0, 0.5]]),
        torch.tensor([[float(step % 2)]]),
        micro_batch_id=f"micro-{step}",
    )


def accumulate(context, batch, step, observe):
    if context.training_state.accumulation_step == 0:
        context.optimizer.zero_grad(set_to_none=True)
    predictions = context.model(batch.inputs)
    loss = context.loss_fn(predictions, batch.targets) / 2
    loss.backward()
    boundary = step % 2 == 0
    observation = observe(loss, optimizer_update=boundary, predictions=predictions)
    if boundary and not observation.should_stop:
        context.optimizer.step()


def test_public_observer_accumulates_and_matches_replay_with_async_checkpoints(tmp_path):
    model, optimizer = make_model()
    state = TrainingState()
    with TrainBisect(
        model, optimizer, nn.MSELoss(), run_dir=tmp_path, replay_batch=batch_at, replay_step=accumulate,
        training_state=state, checkpoint_interval=1, checkpoint_async_queue_size=2, max_checkpoints=3,
    ) as session:
        for step in range(1, 5):
            batch = batch_at(step)
            if state.accumulation_step == 0:
                optimizer.zero_grad(set_to_none=True)
            with session.observe_step(batch.inputs, batch.targets, micro_batch_id=batch.micro_batch_id) as observe:
                predictions = model(batch.inputs)
                loss = nn.functional.mse_loss(predictions, batch.targets) / 2
                loss.backward()
                boundary = step % 2 == 0
                observation = observe(loss, optimizer_update=boundary, predictions=predictions)
                if boundary and not observation.should_stop:
                    optimizer.step()
            assert session.latest_attempt.metrics.micro_batch_id == batch.micro_batch_id
            assert session.latest_attempt.metrics.optimizer_updated == boundary
            assert state.optimizer_updates == step // 2
        fidelity = session.replay_self_test(4, compare_live=True)
        assert fidelity.verified, fidelity.note
        assert fidelity.replayed_steps == 8
        assert fidelity.trajectory_fingerprint
        assert session.checkpoints.checkpoint_steps == (0, 3, 4)
        assert session.checkpoints.read(tmp_path / "checkpoints/checkpoint_000003.pt")["training_state"]["gradients"]


def test_adaptive_interval_respects_replay_distance_and_costs():
    policy = AdaptiveCheckpointConfig(min_interval=2, max_interval=20, max_overhead_fraction=0.1, target_replay_ms=40)
    costs = {"initial_interval": 10, "step_seconds": 0.01, "replay_step_ms": 5}
    assert policy.interval(**costs, save_seconds=0.001) == 2
    assert policy.interval(**costs, save_seconds=0.05) == 8
    assert policy.interval(**costs, save_seconds=0.05, max_replay_distance=4) == 4


def test_session_reports_budget_rejection_without_losing_anchor(tmp_path):
    model, optimizer = make_model()
    directory = tmp_path / "checkpoints"
    manager = CheckpointManager(directory, interval=1, max_checkpoints=1, async_queue_size=1)
    with TrainBisect(model, optimizer, nn.MSELoss(), run_dir=tmp_path, checkpoint_manager=manager) as session:
        batch = batch_at(1)
        assert not session.step(batch.inputs, batch.targets).should_stop
        assert not session.step(batch.inputs, batch.targets).should_stop
    manager.close()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["phase"] == "completed"
    assert status["checkpoints"] == ["checkpoints/checkpoint_000000.pt"]
    assert [item["step"] for item in status["checkpoint_errors"]] == [1, 2]
    assert all(item["error"] == "CheckpointBudgetError" for item in status["checkpoint_errors"])


def test_fidelity_detects_changing_batches_even_when_both_replays_complete(tmp_path):
    model, optimizer = make_model()
    calls = 0

    def changing_batch(step):
        nonlocal calls
        calls += 1
        return ReplayBatch(torch.ones(1, 2), torch.full((1, 1), float(calls)))

    with TrainBisect(
        model, optimizer, nn.MSELoss(), run_dir=tmp_path, replay_batch=changing_batch,
    ) as session:
        result = session.replay_self_test(1)
        assert result.status == "mismatch"
        assert result.replayed_steps == 2


def test_observer_rejects_unobserved_attempt(tmp_path):
    model, optimizer = make_model()
    with pytest.raises(RuntimeError, match="did not record an observation"):
        with TrainBisect(model, optimizer, nn.MSELoss(), run_dir=tmp_path) as session:
            batch = batch_at(1)
            with session.observe_step(batch.inputs, batch.targets):
                pass
    assert session.last_completed_step == 0


@pytest.mark.parametrize("callback_owned", [False, True])
def test_observer_preserves_metrics_and_original_exception_on_interruption(tmp_path, callback_owned):
    model, optimizer = make_model()

    def interrupted_attempt(context, batch, step, observe):
        loss = context.loss_fn(context.model(batch.inputs), batch.targets)
        loss.backward()
        observe(loss)
        raise RuntimeError("training interrupted")

    with pytest.raises(RuntimeError, match="training interrupted"):
        with TrainBisect(
            model, optimizer, nn.MSELoss(), run_dir=tmp_path,
            replay_step=interrupted_attempt if callback_owned else None,
        ) as session:
            batch = batch_at(1)
            if callback_owned:
                session.step(batch.inputs, batch.targets)
            else:
                with session.observe_step(batch.inputs, batch.targets) as observe:
                    interrupted_attempt(session._live_context(), batch, 1, observe)
    metrics = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert metrics["step"] == 1
    assert metrics.get("optimizer_updated") is None
    assert session.last_completed_step == 0


def test_replay_rejects_fresh_training_state_wrapping_a_live_generator(tmp_path):
    model, optimizer = make_model()
    generator = torch.Generator().manual_seed(4)
    state = TrainingState(generators={"live": generator})

    def factory():
        replay_model, replay_optimizer = make_model()
        return ReplayContext(
            replay_model, replay_optimizer, AnomalyDetector(), None, nn.MSELoss(), "example",
            training_state=TrainingState(generators={"renamed": generator}),
        )

    with TrainBisect(
        model, optimizer, nn.MSELoss(), run_dir=tmp_path, training_state=state, replay_factory=factory,
    ) as session:
        before = generator.get_state()
        result = session.replay_self_test(1)
        assert result.status == "inconclusive"
        assert "separate training state" in result.note
        assert torch.equal(generator.get_state(), before)
