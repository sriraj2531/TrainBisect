import json

import pytest
import torch
from fastapi.testclient import TestClient

from backend.main import app, get_run_service
from backend.services import RunService
from examples.mnist_mlp import MLPConfig, digit_detector
from experiments.data_faults import DataFault
from experiments.run_fault_evaluation import run_experiment


@pytest.fixture
def client(tmp_path):
    app.dependency_overrides[get_run_service] = lambda: RunService(tmp_path)
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.pop(get_run_service, None)


def write_artifact(path, payload, *, jsonl=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(item, allow_nan=False) for item in payload) if jsonl else json.dumps(payload, allow_nan=False)
    path.write_text(content + "\n", encoding="utf-8")


def test_loss_and_gradient_projections_preserve_missing_values_and_legacy_metrics(client, tmp_path):
    train = tmp_path / "train"
    rows = [
        {"step": 1, "epoch": 1, "loss": 2.0, "parameters": {
            "layer.weight": {"gradient_norm": 3.0}, "head.weight": {"gradient_norm": 4.0},
        }},
        {"step": 2, "epoch": 1, "loss": None, "parameters": {"head/1": {"gradient_norm": None}},
         "non_finite_values": {"/loss": "-inf", "/parameters/head~11/gradient_norm": "inf"}},
        {"step": 3, "loss": 1.0},
    ]
    write_artifact(train / "metrics.jsonl", rows, jsonl=True)
    base = "/api/runs/train"
    assert client.get(f"{base}/metrics").json() == rows
    response = client.get(f"{base}/loss", params={"start_step": 2, "limit": 1})
    assert response.json() == {
        "run_id": "train", "points": [{"step": 2, "epoch": 1, "loss": None, "non_finite_kind": "-inf"}],
    }
    gradients = client.get(f"{base}/gradients").json()["points"]
    assert [point["global_norm"] for point in gradients] == [5.0, None, None]
    assert gradients[1]["non_finite_parameters"] == ["head/1"]
    assert client.get(f"{base}/loss", params={"end_step": 1, "start_step": 2}).status_code == 422
    assert client.get(f"{base}/gradients", params={"limit": 5001}).status_code == 422
    assert client.get("/api/runs/unknown/loss").status_code == 404


def test_samples_projection_preserves_non_finite_markers_and_missing_diagnosis(client, tmp_path):
    path = tmp_path / "report"
    write_artifact(path / "metrics.jsonl", [{"step": 3, "loss": None}], jsonl=True)
    target = "/api/runs/report/samples"
    assert client.get(target).status_code == 404
    root = {"suspicious_sample_ids": [10, 11], "ranked_samples": [
        {"sample_id": 10, "rank": 1, "loss": None, "gradient_norm": None, "suspicion_score": 3.0},
        {"sample_id": 11, "rank": 2, "loss": None, "gradient_norm": None, "suspicion_score": 2.0},
    ], "non_finite_values": {"/ranked_samples/0/loss": "nan", "/ranked_samples/1/loss": "inf"}}
    write_artifact(path / "diagnostic.json", {"detected_step": 3, "root_cause": root})
    response = client.get(target, params={"limit": 1})
    assert response.status_code == 200
    assert response.json()["samples"][0]["sample_id"] == 10
    assert response.json()["non_finite_values"] == {"/samples/0/loss": "nan"}
    assert client.get("/api/runs/report/report").json()["root_cause"] == root


@pytest.mark.parametrize(("endpoint", "record"), [
    ("loss", {"step": 1, "loss": "broken"}),
    ("gradients", {"step": 1, "parameters": {"head": {"gradient_norm": "broken"}}}),
])
def test_malformed_history_returns_standard_error(client, tmp_path, endpoint, record):
    write_artifact(tmp_path / "bad" / "metrics.jsonl", [record], jsonl=True)
    response = client.get(f"/api/runs/bad/{endpoint}")
    assert response.status_code == 500
    assert set(response.json()) == {"detail"}


def test_benchmark_endpoints_and_openapi(client):
    runs = client.get("/api/benchmarks").json()
    assert "detection-v3" in {row["benchmark_id"] for row in runs}
    assert client.get("/api/benchmarks/detection-v3").json()["summary"]["detection"]["tp"] == 49
    assert client.get("/api/benchmarks/day7").json()["held_out"]["modes"]["v5"]["summary"]["detection"]["tp"] > 0
    assert client.get("/api/benchmarks/unknown").status_code == 404
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/runs/{run_id}/samples" in paths
    assert "/api/runs/{run_id}/bisect" in paths


def test_api_reconstructs_a_digit_failure_then_rejects_a_changed_batch_plan(client, tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        output = tmp_path / "digit-failure"
        config = MLPConfig(samples=32, batch_size=8, epochs=2, checkpoint_interval=3, detector=digit_detector("v5"))
        result = run_experiment(config, output, "label", (DataFault("label", 5, count=1),), fault_seed=21)
        assert result["detected_step"] == 5
        base = "/api/runs/digit-failure"
        response = client.post(f"{base}/bisect", json={"start_step": 0, "end_step": 5})
        assert response.status_code == 200
        assert response.json()["first_failing_step"] == 5
        assert client.get(f"{base}/samples").json()["samples"][0]["rank"] == 1

        recorded = json.loads((output / "batch_plan.json").read_text(encoding="utf-8"))
        recorded["batches"][0]["sample_ids"].reverse()
        write_artifact(output / "batch_plan.json", recorded)
        response = client.post(f"{base}/bisect", json={"start_step": 0, "end_step": 5})
        assert response.status_code == 409
    finally:
        torch.set_num_threads(previous)
