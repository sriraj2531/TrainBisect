"""Exercise the optional callback through a real, offline Hugging Face Trainer."""

import json

import pytest
import torch
from torch import nn

pytest.importorskip("accelerate")
pytest.importorskip("transformers")
from transformers import Trainer, TrainingArguments

from trainbisect.integrations.huggingface import TrainBisectCallback
from trainbisect.session import TrainBisect


class _TinyRegressor(nn.Module):
    def __init__(self, *, fault=False, training_error=None):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.fault = fault
        self.training_error = training_error
        self.weights_at_forward = []

    def forward(self, features, labels):
        self.weights_at_forward.append(self.linear.weight.detach().clone())
        logits = self.linear(features)
        loss = nn.functional.mse_loss(logits, labels)
        if len(self.weights_at_forward) == 2:
            if self.training_error is not None:
                raise self.training_error
            if self.fault:
                loss = loss * float("nan")
        return {"loss": loss, "logits": logits}


def _trainer(tmp_path, model, callback, **overrides):
    train_args = {
        "output_dir": str(tmp_path / "trainer"),
        "use_cpu": True,
        "per_device_train_batch_size": 2,
        "max_steps": 3,
        "save_strategy": "no",
        "report_to": "none",
        "disable_tqdm": True,
    }
    train_args.update(overrides)
    return Trainer(
        model=model,
        args=TrainingArguments(**train_args),
        train_dataset=[
            {"features": torch.tensor([float(i)]), "labels": torch.tensor([float(2 * i)])}
            for i in range(1, 7)
        ],
        callbacks=[callback],
    )


def _records(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def test_trainer_callback_finishes_healthy_steps(tmp_path):
    callback = TrainBisectCallback(tmp_path / "run", input_name="features", checkpoint_interval=1)
    model = _TinyRegressor()
    trainer = _trainer(tmp_path, model, callback)
    with callback:
        result = trainer.train()

    assert result.global_step == callback.session.last_completed_step == 3
    assert callback.session.report is None
    assert not torch.equal(model.weights_at_forward[-1], model.linear.weight)
    records = _records(callback.run_dir / "metrics.jsonl")
    assert [row["step"] for row in records] == [1, 2, 3]
    assert all(row["optimizer_updated"] for row in records)
    assert records[0]["parameters"]["linear.weight"]["gradient_norm"] > 0
    assert records[0]["activations"]["linear"]
    assert (callback.run_dir / "checkpoints" / "checkpoint_000003.pt").is_file()
    assert not model._forward_hooks and not model._forward_pre_hooks and not model.linear._forward_hooks


def test_trainer_callback_skips_faulting_update_and_records_unverified_report(tmp_path):
    callback = TrainBisectCallback(tmp_path / "run", input_name="features")
    model = _TinyRegressor(fault=True)
    trainer = _trainer(tmp_path, model, callback)
    with callback:
        trainer.train()

    assert trainer.state.global_step == callback.session.last_completed_step == 1
    assert torch.equal(model.weights_at_forward[-1], model.linear.weight)
    records = _records(callback.run_dir / "metrics.jsonl")
    assert [row["optimizer_updated"] for row in records] == [True, False]
    report = json.loads((callback.run_dir / "diagnostic.json").read_text(encoding="utf-8"))
    assert report["localization_status"] == "unavailable"
    assert report.get("root_cause") is None
    assert not model._forward_hooks and not model._forward_pre_hooks and not model.linear._forward_hooks


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_trainer_callback_preserves_original_training_exception(tmp_path, monkeypatch, cleanup_fails):
    callback = TrainBisectCallback(tmp_path / "run", input_name="features")
    error = LookupError("model forward failed")
    model = _TinyRegressor(training_error=error)
    if cleanup_fails:
        write_status = TrainBisect._write_status

        def fail_to_write_status(session):
            if session._phase == "failed":
                raise OSError("diagnostic disk unavailable")
            write_status(session)

        monkeypatch.setattr(TrainBisect, "_write_status", fail_to_write_status)
    trainer = _trainer(tmp_path, model, callback)
    with pytest.raises(LookupError) as raised:
        with callback:
            trainer.train()

    assert raised.value is error
    if cleanup_fails:
        assert any("diagnostic disk unavailable" in note for note in error.__notes__)
    assert callback.session.last_completed_step == 1
    assert len(_records(callback.run_dir / "metrics.jsonl")) == 1
    assert not model._forward_hooks and not model._forward_pre_hooks and not model.linear._forward_hooks


def test_trainer_callback_rejects_accumulation_before_creating_artifacts(tmp_path):
    callback = TrainBisectCallback(tmp_path / "run", input_name="features")
    trainer = _trainer(tmp_path, _TinyRegressor(), callback, gradient_accumulation_steps=2)
    with pytest.raises(ValueError, match="gradient accumulation"):
        with callback:
            trainer.train()
    assert not callback.run_dir.exists()
