"""Automated tests for TrainBisect REST API endpoints."""

import json
import random

import numpy as np
import pytest
import torch

from fastapi.testclient import TestClient

from backend.main import app, get_run_service
from backend.services import RunService

from examples.root_cause_demo import create_context

from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import preserve_cpu_rng
from trainbisect.trainer import train


@pytest.fixture(scope="module")
def api_runs_directory(tmp_path_factory):
    """Create isolated training artifacts for API testing."""

    directory = tmp_path_factory.mktemp("api-runs")

    output = directory / "api-test-run"
    output.mkdir()

    with preserve_cpu_rng():
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        result = train(
            create_context,
            CheckpointManager(
                output / "checkpoints",
                interval=2,
            ),
            12,
            output,
        )

    assert result.report is not None

    return directory


@pytest.fixture
def client(api_runs_directory):
    """Inject an isolated RunService into FastAPI."""

    def override_run_service():
        return RunService(api_runs_directory)

    previous_overrides = app.dependency_overrides.copy()

    app.dependency_overrides[get_run_service] = (
        override_run_service
    )

    try:
        with TestClient(app) as test_client:
            yield test_client

    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(
            previous_overrides
        )


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Welcome to TrainBisect API"
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "healthy",
        "service": "TrainBisect",
    }


def test_list_runs_endpoint(client):
    response = client.get("/api/runs")

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 1
    assert len(data["runs"]) == 1

    assert data["runs"][0]["run_id"] == "api-test-run"


def test_get_run_endpoint(client):
    response = client.get(
        "/api/runs/api-test-run"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["run_id"] == "api-test-run"
    assert data["has_metrics"] is True
    assert data["has_anomalies"] is True
    assert data["has_report"] is True
    assert data["checkpoint_count"] == 4


def test_metrics_endpoint(client):
    response = client.get(
        "/api/runs/api-test-run/metrics"
    )

    assert response.status_code == 200

    metrics = response.json()

    assert isinstance(metrics, list)
    assert len(metrics) == 7
    assert metrics[0]["step"] == 1
    assert metrics[-1]["step"] == 7


def test_anomalies_endpoint(client):
    response = client.get(
        "/api/runs/api-test-run/anomalies"
    )

    assert response.status_code == 200

    anomalies = response.json()

    assert isinstance(anomalies, list)

    assert any(
        anomaly["step"] == 7
        and anomaly.get("stopping") is True
        for anomaly in anomalies
    )


def test_report_endpoint(client):
    response = client.get(
        "/api/runs/api-test-run/report"
    )

    assert response.status_code == 200

    report = response.json()

    assert report["detected_step"] == 7
    assert report["localization_status"] == "verified"

    assert (
        report["localization"]["first_failing_step"]
        == 7
    )


def test_bisection_endpoint(client):
    response = client.post(
        "/api/runs/api-test-run/bisect",
        json={
            "start_step": 0,
            "end_step": 7,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["failure_found"] is True
    assert data["first_failing_step"] == 7
    assert data["last_healthy_step"] == 6


def test_healthy_bisection_endpoint(client):
    response = client.post(
        "/api/runs/api-test-run/bisect",
        json={
            "start_step": 0,
            "end_step": 6,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["failure_found"] is False
    assert data["first_failing_step"] is None
    assert data["last_healthy_step"] == 6


def test_default_start_step(client):
    response = client.post(
        "/api/runs/api-test-run/bisect",
        json={"end_step": 7},
    )

    assert response.status_code == 200

    assert response.json()["first_failing_step"] == 7


@pytest.mark.parametrize(
    "payload",
    [
        {"start_step": -1, "end_step": 7},
        {"start_step": 7, "end_step": 3},
        {"start_step": 0, "end_step": 0},
        {"start_step": 0, "end_step": "7"},
        {"start_step": 0},
        {"start_step": 0, "end_step": 7, "extra": True},
        {"start_step": True, "end_step": 7},
    ],
)
def test_invalid_bisection_requests(client, payload):
    response = client.post(
        "/api/runs/api-test-run/bisect",
        json=payload,
    )

    assert response.status_code == 422


def test_end_step_exceeds_training(client):
    response = client.post(
        "/api/runs/api-test-run/bisect",
        json={
            "start_step": 0,
            "end_step": 100,
        },
    )

    assert response.status_code == 422

    assert "End step" in response.json()["detail"]


@pytest.mark.parametrize(
    "endpoint",
    [
        "/api/runs/missing-run",
        "/api/runs/missing-run/metrics",
        "/api/runs/missing-run/anomalies",
        "/api/runs/missing-run/report",
    ],
)
def test_missing_run_endpoints(client, endpoint):
    response = client.get(endpoint)

    assert response.status_code == 404

    assert "detail" in response.json()


def test_missing_run_bisection(client):
    response = client.post(
        "/api/runs/missing-run/bisect",
        json={"start_step": 0, "end_step": 7},
    )

    assert response.status_code == 404


def test_missing_artifact_endpoint(tmp_path):
    directory = tmp_path / "sample-run"
    directory.mkdir()

    (directory / "metrics.jsonl").touch()

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            app.dependency_overrides,
            get_run_service,
            lambda: RunService(tmp_path),
        )

        with TestClient(app) as test_client:
            response = test_client.get(
                "/api/runs/sample-run/report"
            )

    assert response.status_code == 404


def test_corrupted_report_endpoint(tmp_path):
    directory = tmp_path / "sample-run"
    directory.mkdir()

    (directory / "diagnostic.json").write_text(
        "{invalid json}",
        encoding="utf-8",
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            app.dependency_overrides,
            get_run_service,
            lambda: RunService(tmp_path),
        )

        with TestClient(app) as test_client:
            response = test_client.get(
                "/api/runs/sample-run/report"
            )

    assert response.status_code == 500


def test_unsupported_experiment_endpoint(tmp_path):
    directory = tmp_path / "sample-run"
    directory.mkdir()

    record = {
        "run_id": "unsupported-experiment",
        "step": 7,
    }

    (directory / "metrics.jsonl").write_text(
        json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            app.dependency_overrides,
            get_run_service,
            lambda: RunService(tmp_path),
        )

        with TestClient(app) as test_client:
            response = test_client.post(
                "/api/runs/sample-run/bisect",
                json={
                    "start_step": 0,
                    "end_step": 7,
                },
            )

    assert response.status_code == 409


def test_openapi_documentation(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/health" in paths
    assert "/api/runs" in paths
    assert "/api/runs/{run_id}/bisect" in paths

    assert (
        "post"
        in paths["/api/runs/{run_id}/bisect"]
    )