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


def test_compact_gradient_norms_are_used_for_history_and_comparison(client, tmp_path):
    rows = [
        {"step": 1, "global_grad_norm": 9.0, "parameters": {"head": {"gradient_norm": 2.0}}},
        {"step": 2, "global_grad_norm": None, "parameters": {"head": {"gradient_norm": 2.0}},
         "non_finite_values": {"/global_grad_norm": "inf"}},
        {"step": 3, "global_grad_norm": 7.0, "parameters": {}},
    ]
    write_artifact(tmp_path / "compact" / "metrics.jsonl", rows, jsonl=True)
    write_artifact(tmp_path / "reference" / "metrics.jsonl", [{"step": 1}], jsonl=True)
    base = "/api/runs/compact"
    points = client.get(f"{base}/gradients").json()["points"]
    assert [point["global_norm"] for point in points] == [9.0, None, 7.0]
    comparison = client.get(f"{base}/compare", params={"other_run_id": "reference"}).json()
    assert comparison["left"]["latest_global_gradient_norm"] == 7.0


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
    second = client.get(target, params={"limit": 1, "offset": 1}).json()
    assert second["samples"][0]["sample_id"] == 11
    assert second["non_finite_values"] == {"/samples/0/loss": "inf"}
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


def test_filters_apply_before_pagination_and_small_pages_stream(client, tmp_path):
    rows = [{"step": step, "loss": 1.0} for step in range(1, 10_001)]
    run = tmp_path / "train-a"
    write_artifact(run / "metrics.jsonl", rows, jsonl=True)
    write_artifact(run / "anomalies.jsonl", [
        {"step": 2, "severity": "warning", "anomaly_type": "loss_spike"},
        {"step": 5, "severity": "critical", "anomaly_type": "non_finite_loss"},
        {"step": 6, "severity": "critical", "anomaly_type": "non_finite_loss"},
    ], jsonl=True)
    write_artifact(tmp_path / "train-b" / "metrics.jsonl", [], jsonl=True)
    write_artifact(tmp_path / "train-b" / "diagnostic.json", {})

    page = client.get("/api/runs", params={"q": "TRAIN", "limit": 1, "offset": 1}).json()
    assert page["total"] == 2
    assert [entry["run_id"] for entry in page["runs"]] == ["train-b"]
    assert client.get("/api/runs", params={"has_report": True}).json()["total"] == 1
    assert client.get("/api/runs", params={"offset": -1}).status_code == 422

    base = "/api/runs/train-a"
    query = {"start_step": 9995, "end_step": 9999, "offset": 2, "limit": 1}
    assert client.get(f"{base}/metrics", params=query).json() == [rows[9996]]
    assert client.get(f"{base}/loss", params=query).json()["points"][0]["step"] == 9997
    assert client.get(f"{base}/anomalies", params={
        "severity": "critical", "anomaly_type": "non_finite_loss", "offset": 1, "limit": 1,
    }).json()[0]["step"] == 6
    assert client.get(f"{base}/metrics", params={"limit": 5001}).status_code == 422
    assert client.get(f"{base}/metrics", params={"start_step": 2, "end_step": 1}).status_code == 422

    with (run / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("invalid trailing row\n")
    assert client.get(f"{base}/metrics", params={"limit": 1}).json() == rows[:1]
    assert client.get(f"{base}/metrics").status_code == 500


def test_run_comparison_shows_only_verified_windows_and_available_values(client, tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    write_artifact(left / "metrics.jsonl", [
        {"step": 4, "loss": None, "parameters": {
            "first.weight": {"gradient_norm": 3.0}, "last.weight": {"gradient_norm": 4.0},
         }, "learning_rates": [0.002, 0.001, None]},
        {"step": 2, "loss": 0.5, "learning_rates": [0.1, 0.2, 0.3]},
    ], jsonl=True)
    write_artifact(left / "diagnostic.json", {
        "detected_step": 4,
        "localization_status": "verified",
        "localization": {"failure_found": True, "first_failing_step": 4, "last_healthy_step": 3},
        "replay_performance": {"selected_strategy": "sequential", "replayed_steps": 4},
        "root_cause": {"raw_samples": ["raw-private-value"]},
    })
    write_artifact(right / "diagnostic.json", {
        "localization_status": "inconsistent_replay",
        "localization": {"failure_found": True, "first_failing_step": 5, "last_healthy_step": 4},
    })
    base = "/api/runs/left/compare"
    response = client.get(base, params={"other_run_id": "right"})
    assert response.status_code == 200
    assert "raw-private-value" not in response.text
    left_result, right_result = (response.json()[key] for key in ("left", "right"))
    assert left_result["latest_step"] == 4
    assert left_result["latest_loss"] is None
    assert left_result["latest_global_gradient_norm"] == 5.0
    assert left_result["latest_learning_rates"] == [0.002, 0.001, None]
    assert left_result["recorded_steps"] == 2
    assert left_result["first_failing_step"] == 4
    assert left_result["replayed_steps"] == 4
    assert right_result["first_failing_step"] is None
    assert right_result["recorded_steps"] is None
    assert right_result["latest_global_gradient_norm"] is None
    assert right_result["latest_learning_rates"] is None
    assert client.get(base, params={"other_run_id": "left"}).status_code == 422
    assert client.get(base, params={"other_run_id": "../right"}).status_code == 404


def test_run_comparison_uses_filesystem_identity(client, tmp_path):
    write_artifact(tmp_path / "Run" / "diagnostic.json", {})
    differently_cased_directory = tmp_path / "run"
    case_insensitive = differently_cased_directory.exists()
    if not case_insensitive:
        write_artifact(differently_cased_directory / "diagnostic.json", {})

    response = client.get("/api/runs/Run/compare", params={"other_run_id": "run"})
    if case_insensitive:
        assert response.status_code == 422
    else:
        assert response.status_code == 200
        assert response.json()["left"]["run_id"] == "Run"
        assert response.json()["right"]["run_id"] == "run"


def test_report_export_escapes_evidence_and_omits_unprojected_payloads(client, tmp_path):
    run_id = "fault run"
    report = {
        "run_id": run_id,
        "detected_step": 9,
        "localization_status": "verified",
        "localization": {"failure_found": True, "first_failing_step": 9, "last_healthy_step": 8},
        "root_cause": {"suspected_root_cause": "<script>alert(1)</script>"},
        "replay_fidelity": {"status": "matched", "basis": "Metrics matched."},
        "investigation_budget": {"max_replayed_steps": 10_000},
        "missing_evidence": ["No matched control"],
        "metrics": {"raw_samples": ["raw-private-value"]},
    }
    write_artifact(tmp_path / run_id / "diagnostic.json", report)
    base = "/api/runs/fault%20run/report"
    assert client.get(base).json() == report
    for export_format in ("markdown", "html"):
        response = client.get(f"{base}/export", params={"format": export_format})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(f"text/{export_format}")
        assert "filename*=UTF-8''fault%20run-diagnostic" in response.headers["content-disposition"]
        assert response.headers["x-content-type-options"] == "nosniff"
        assert "<script>" not in response.text
        assert "raw-private-value" not in response.text
        assert "Metrics matched" in response.text
        assert "No matched control" in response.text
    assert client.get(f"{base}/export", params={"format": "json"}).status_code == 422
    assert client.get("/api/runs/unknown/report/export").status_code == 404


def test_status_keeps_recorded_artifact_paths_private(client, tmp_path):
    run = tmp_path / "train"
    write_artifact(run / "metrics.jsonl", [], jsonl=True)
    write_artifact(run / "status.json", {
        "selected_checkpoint": "C:/private/checkpoint_000001.pt",
        "checkpoints": ["checkpoint_000000.pt", "../private/checkpoint_000001.pt"],
    })
    response = client.get("/api/runs/train/status")
    assert response.status_code == 200
    assert response.json()["selected_checkpoint"] is None
    assert response.json()["checkpoints"] == ["checkpoint_000000.pt"]
    assert "private" not in response.text


def test_manual_replay_rejects_legacy_pickle_checkpoint_without_loading(client, tmp_path, monkeypatch):
    run = tmp_path / "legacy"
    write_artifact(run / "metrics.jsonl", [{"run_id": "root-cause-demo", "step": 1}], jsonl=True)
    checkpoints = run / "checkpoints"
    checkpoints.mkdir()
    torch.save({"step": 0}, checkpoints / "checkpoint_000000.pt", _use_new_zipfile_serialization=False)

    def unexpected_load(*args, **kwargs):
        pytest.fail("A legacy pickle checkpoint reached torch.load")

    monkeypatch.setattr(torch, "load", unexpected_load)
    response = client.post("/api/runs/legacy/bisect", json={"start_step": 0, "end_step": 1})
    assert response.status_code == 409
    assert "safely verified" in response.json()["detail"]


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
