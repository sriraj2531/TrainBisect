"""Tests for dashboard responses and frontend integration."""

import json

import pytest

from fastapi.testclient import TestClient

from backend.config import ALLOWED_ORIGINS

from backend.main import app, get_run_service

from backend.services import (
    RunService,
    DashboardService,
    ArtifactReadError,
)


@pytest.fixture
def dashboard_runs(tmp_path):

    first = tmp_path / "run-one"
    first.mkdir()

    (first / "metrics.jsonl").write_text(
        '{"step": 1, "loss": 0.5}\n',
        encoding="utf-8",
    )

    (first / "diagnostic.json").write_text(
        json.dumps({"detected_step": 1}),
        encoding="utf-8",
    )

    checkpoints = first / "checkpoints"
    checkpoints.mkdir()

    (checkpoints / "checkpoint_000000.pt").touch()
    (checkpoints / "checkpoint_000001.pt").touch()

    second = tmp_path / "run-two"
    second.mkdir()

    (second / "metrics.jsonl").touch()
    (second / "anomalies.jsonl").touch()

    return tmp_path


@pytest.fixture
def client(dashboard_runs, monkeypatch):

    monkeypatch.setitem(
        app.dependency_overrides,
        get_run_service,
        lambda: RunService(dashboard_runs),
    )

    with TestClient(app) as test_client:
        yield test_client


def test_dashboard_summary(dashboard_runs):

    service = DashboardService(
        run_service=RunService(dashboard_runs)
    )

    overview = service.get_overview()

    assert overview["summary"] == {
        "total_runs": 2,
        "runs_with_metrics": 2,
        "runs_with_anomalies": 1,
        "runs_with_reports": 1,
        "total_checkpoints": 2,
    }


def test_dashboard_run_list(dashboard_runs):

    service = DashboardService(
        run_service=RunService(dashboard_runs)
    )

    overview = service.get_overview()

    assert len(overview["runs"]) == 2

    assert overview["runs"][0]["run_id"] == "run-one"
    assert overview["runs"][1]["run_id"] == "run-two"


def test_empty_dashboard(tmp_path):

    service = DashboardService(
        run_service=RunService(tmp_path)
    )

    overview = service.get_overview()

    assert overview["summary"] == {
        "total_runs": 0,
        "runs_with_metrics": 0,
        "runs_with_anomalies": 0,
        "runs_with_reports": 0,
        "total_checkpoints": 0,
    }

    assert overview["runs"] == []


def test_supported_experiments(dashboard_runs):

    service = DashboardService(
        run_service=RunService(dashboard_runs)
    )

    overview = service.get_overview()

    assert (
        "root-cause-demo"
        in overview["supported_experiments"]
    )


def test_dashboard_endpoint(client):

    response = client.get("/api/dashboard")

    assert response.status_code == 200

    data = response.json()

    assert data["summary"]["total_runs"] == 2
    assert len(data["runs"]) == 2


def test_dashboard_openapi(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert (
        "/api/dashboard"
        in response.json()["paths"]
    )


def test_allowed_cors_origin(client):

    origin = ALLOWED_ORIGINS[0]

    response = client.get(
        "/api/dashboard",
        headers={"Origin": origin},
    )

    assert response.status_code == 200

    assert (
        response.headers["access-control-allow-origin"]
        == origin
    )


def test_disallowed_cors_origin(client):

    response = client.get(
        "/api/dashboard",
        headers={
            "Origin": "https://untrusted.example"
        },
    )

    assert (
        "access-control-allow-origin"
        not in response.headers
    )


def test_cors_preflight(client):

    origin = ALLOWED_ORIGINS[0]

    response = client.options(
        "/api/runs/run-one/bisect",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )

    assert response.status_code == 200

    assert (
        response.headers["access-control-allow-origin"]
        == origin
    )


@pytest.mark.parametrize(
    "value",
    ["NaN", "Infinity", "-Infinity", "1e999"],
)
def test_reject_invalid_json_numbers(tmp_path, value):

    directory = tmp_path / "sample-run"
    directory.mkdir()

    (directory / "diagnostic.json").write_text(
        '{"loss": ' + value + '}',
        encoding="utf-8",
    )

    service = RunService(tmp_path)

    with pytest.raises(ArtifactReadError):
        service.get_report("sample-run")


@pytest.mark.parametrize(
    "value",
    ["NaN", "Infinity", "-Infinity", "1e999"],
)
def test_reject_invalid_jsonl_numbers(tmp_path, value):

    directory = tmp_path / "sample-run"
    directory.mkdir()

    (directory / "metrics.jsonl").write_text(
        '{"loss": ' + value + '}\n',
        encoding="utf-8",
    )

    service = RunService(tmp_path)

    with pytest.raises(ArtifactReadError):
        service.get_metrics("sample-run")


def test_accept_null_measurement(tmp_path):

    directory = tmp_path / "sample-run"
    directory.mkdir()

    (directory / "metrics.jsonl").write_text(
        '{"step": 1, "loss": null}\n',
        encoding="utf-8",
    )

    service = RunService(tmp_path)

    assert service.get_metrics("sample-run") == [
        {"step": 1, "loss": None}
    ]