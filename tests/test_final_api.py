import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.mark.parametrize("mode", ["lite", "balanced", "full"])
def test_dashboard_presets_export_tier_and_exact_boundary(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("TRAINBISECT_RUNS_DIR", str(tmp_path))
    with TestClient(app) as client:
        response = client.post("/api/runs", json={"monitoring_preset": mode, "fault": "nan", "steps": 10})
        assert response.status_code == 202, response.text
        run = response.json()["run_id"]
        status = client.get(f"/api/runs/{run}/status").json()
        assert status["phase"] == "stopped", status
        assert status["monitoring_preset"] == mode
        assert status["monitoring_tier"] == "diagnosis"
        assert status["tier_events"][-1]["step"] == 5
        assert status["monitoring_signals"]["confirmed_faults"] == 1
        report = client.get(f"/api/runs/{run}/report").json()
        assert report["localization"]["first_failing_step"] == 5


@pytest.mark.parametrize("strategy", ["fixed_sync", "fixed_async"])
def test_balanced_respects_an_explicit_fixed_checkpoint_strategy(tmp_path, monkeypatch, strategy):
    monkeypatch.setenv("TRAINBISECT_RUNS_DIR", str(tmp_path))
    with TestClient(app) as client:
        response = client.post("/api/runs", json={
            "monitoring_preset": "balanced", "checkpoint_strategy": strategy,
            "checkpoint_interval": 2, "steps": 4,
        })
        assert response.status_code == 202, response.text
        run = response.json()["run_id"]
        status = client.get(f"/api/runs/{run}/status").json()
        assert status["phase"] == "completed", status
        assert status["monitoring_preset"] == "balanced"
        assert status["runtime"]["checkpoint_strategy"] == strategy
        assert status["runtime"]["checkpoint_interval"] == 2
