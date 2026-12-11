import json
import math
import random

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torch import nn

from backend.main import app, get_run_service
from backend.services import RunService
from examples.external_training import train_external
from trainbisect import ReplayBatch, TrainBisect
from trainbisect.schemas import json_payload


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_public_api_defaults_to_v3_and_updates_only_clean_batches(tmp_path):
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run = tmp_path / "clean"
    with TrainBisect(model, optimizer, nn.MSELoss(), run_dir=run) as debugger:
        one = debugger.step(torch.ones(3, 1), torch.zeros(3, 1), epoch=2, batch_id="external")
        assert not one.should_stop
        assert one.metrics.batch_id == "external"
        assert one.metrics.sample_ids is None
        assert one.metrics.sample_losses is not None
        assert one.metrics.sample_losses.values == [1.0] * 3
    assert model.weight.item() == pytest.approx(0.8)
    status = load(run / "status.json")
    assert status["phase"] == "completed"
    assert status["detector_mode"] == "v3"
    assert status["current_epoch"] == 2
    assert status["checkpoints"] == ["checkpoints/checkpoint_000000.pt", "checkpoints/checkpoint_000001.pt"]
    with pytest.raises(ValueError, match="fresh output"):
        with TrainBisect(model, optimizer, nn.MSELoss(), run_dir=run):
            pass


@pytest.mark.parametrize(("options", "localization", "diagnosis"), [
    ({}, "verified", "completed"),
    ({"sample_ids": False}, "verified", "unavailable"),
    ({"drop_checkpoint": True}, "unavailable", None),
    ({"replay": "disabled"}, "unavailable", None),
    ({"replay": "different"}, "not_reproduced", None),
    ({"replay": "error"}, "investigation_error", None),
])
def test_failure_evidence_survives_replay_outcomes(tmp_path, options, localization, diagnosis):
    run = tmp_path / "fault"
    session = train_external(run, fault="nan", **options)
    assert session.last_completed_step == 3
    report = load(run / "diagnostic.json")
    assert report["detected_step"] == 4
    assert report["localization_status"] == localization
    assert report.get("diagnosis_status") == diagnosis
    expected_origin = 4 if localization == "verified" else None
    assert report["investigation"]["estimated_failure_origin"] == expected_origin
    assert report["metrics"]["non_finite_values"]["/loss"] == "nan"
    assert load(run / "status.json")["phase"] == "stopped"
    if diagnosis == "completed":
        assert report["root_cause"]["batch_id"] == "batch-4"
        assert report["root_cause"]["ranked_samples"][0]["sample_id"] == 33


def test_replay_budget_is_bounded_and_preserves_original_rng_and_parameters(tmp_path):
    class InPlaceLinear(nn.Linear):
        def forward(self, inputs):
            return super().forward(inputs.add_(1))

    model = InPlaceLinear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    source_inputs = torch.ones(3, 1)

    def batch_at(step):
        targets = torch.full((3, 1), math.nan if step == 2 else 1.0)
        return ReplayBatch(source_inputs, targets, [0, 1, 2])

    with TrainBisect(
        model, optimizer, nn.MSELoss(), replay_batch=batch_at, max_replayed_steps=1, run_dir=tmp_path / "budget",
    ) as debugger:
        first = batch_at(1)
        debugger.step(first.inputs.clone(), first.targets, sample_ids=first.sample_ids)
        weights = model.weight.detach().clone()
        torch_state, python_state = torch.get_rng_state(), random.getstate()
        numpy_state = np.random.get_state()
        second = batch_at(2)
        result = debugger.step(second.inputs.clone(), second.targets, sample_ids=second.sample_ids)
        assert result.should_stop
        assert result.report.localization_status == "replay_budget_exhausted"
        assert result.report.localization.first_failing_step is None
        assert torch.equal(torch.get_rng_state(), torch_state)
        assert random.getstate() == python_state
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        assert torch.equal(model.weight, weights)
        assert torch.equal(source_inputs, torch.ones_like(source_inputs))


def test_public_run_status_and_actual_artifacts_are_isolated(tmp_path):
    ordinary = tmp_path / "ordinary"
    failed = tmp_path / "failed"
    train_external(ordinary)
    train_external(failed, fault="inf", detector="v5")
    app.dependency_overrides[get_run_service] = lambda: RunService(tmp_path)
    try:
        with TestClient(app) as client:
            totals = client.get("/api/runs").json()
            assert totals["total"] == 2
            clean_status = client.get("/api/runs/ordinary/status").json()
            failed_status = client.get("/api/runs/failed/status").json()
            assert clean_status["phase"] == "completed"
            assert failed_status["phase"] == "stopped"
            assert failed_status["detector_mode"] == "v5"
            assert failed_status["selected_checkpoint"] == "checkpoint_000002.pt"
            assert [stage["stage"] for stage in failed_status["investigation_stages"]] == [
                "anomaly_detected", "checkpoint_selected", "replay_started", "localizing",
                "verifying_replay", "root_cause", "investigation_finished",
            ]
            assert client.get("/api/runs/ordinary/report").status_code == 404
            assert client.get("/api/runs/failed/report").json()["detected_step"] == 4
            assert client.get("/api/runs/failed/loss").json()["points"][-1]["non_finite_kind"] == "inf"
    finally:
        app.dependency_overrides.pop(get_run_service, None)


def test_json_supports_tensor_and_numpy_diagnostics():
    encoded = json_payload({"tensor": torch.tensor([1.0, math.nan]), "array": np.array([np.inf]), "n": np.int64(3)})
    assert json.loads(json.dumps(encoded, allow_nan=False)) == {
        "tensor": [1.0, None], "array": [None], "n": 3,
        "non_finite_values": {"/tensor/1": "nan", "/array/0": "inf"},
    }
