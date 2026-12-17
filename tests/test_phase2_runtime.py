import json
from contextlib import closing

import pytest
import torch
from fastapi.testclient import TestClient

from backend.main import app
from trainbisect import AdaptiveCheckpointConfig, TrainBisect
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointBudgetError, CheckpointManager


def test_snapshot_memory_budget_bounds_owned_tensors_and_keeps_published_history(tmp_path):
    model = torch.nn.Linear(128, 128)
    optimizer = torch.optim.AdamW(model.parameters())
    detector = AnomalyDetector()
    with closing(CheckpointManager(tmp_path, snapshot_budget_bytes=1, async_queue_size=2)) as manager:
        assert manager.effective_async_capacity == 1
        with pytest.raises(CheckpointBudgetError, match="memory budget"):
            manager.save_async(model, optimizer, detector, 0, None)
        assert manager.checkpoint_steps == ()
        assert not list(tmp_path.glob("*.tmp"))


def test_retention_holds_suspicion_anchor_until_release(tmp_path):
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    detector = AnomalyDetector()
    with closing(CheckpointManager(tmp_path, max_checkpoints=3, measure_runtime=True)) as manager:
        manager.save(model, optimizer, detector, 0, None)
        manager.save(model, optimizer, detector, 2, None)
        assert manager.hold(2)
        assert not manager.hold(3)
        manager.save(model, optimizer, detector, 4, None)
        manager.save(model, optimizer, detector, 6, None)
        assert manager.checkpoint_steps == (0, 2, 6)
        manager.release(2)
        manager.save(model, optimizer, detector, 8, None)
        assert manager.checkpoint_steps == (0, 6, 8)
        stats = manager.runtime_statistics()
        assert stats["writes"] == 5
        assert stats["serialization_seconds"] > 0
        assert stats["transfer_seconds"] == 0


def test_adaptive_checkpoint_suspicion_can_override_the_cost_target():
    options = AdaptiveCheckpointConfig(min_interval=2, max_interval=10, prioritize_suspicion=True)
    costs = {"initial_interval": 8, "step_seconds": 0.01, "save_seconds": 0.04, "replay_step_ms": 1}
    assert options.interval(**costs) == 10
    assert options.interval(**costs, suspicious=True) == 2


@pytest.mark.parametrize(("model", "fault", "phase"), [("mlp", None, "completed"), ("cnn", "nan", "stopped")])
def test_dashboard_launch_and_replay(tmp_path, monkeypatch, model, fault, phase):
    monkeypatch.setenv("TRAINBISECT_RUNS_DIR", str(tmp_path))
    with TestClient(app) as client:
        response = client.post("/api/runs", json={
            "model": model, "fault": fault, "detector": "v7", "steps": 10,
            "checkpoint_strategy": "adaptive_async", "checkpoint_interval": 2,
            "diagnostic_mode": "localization",
        })
        assert response.status_code == 202, response.text
        run_id = response.json()["run_id"]
        status = client.get(f"/api/runs/{run_id}/status").json()
        assert status["phase"] == phase, status
        assert status["runtime"]["checkpoint_strategy"] == "adaptive_async"
        assert status["runtime"]["pending_writes"] == 0
        assert status["runtime"]["checkpoint_storage"]["earliest_recoverable_step"] == 0
        assert status["monitoring_mode"] == "normal"
        if fault:
            report = client.get(f"/api/runs/{run_id}/report").json()
            assert report["localization"]["first_failing_step"] == 5
            assert report["localization_status"] == "verified"
            events = client.get(f"/api/runs/{run_id}/anomalies").json()
            assert events[0]["triggered_rules"] == ["nan_loss"]
            assert events[0]["detector_version"] == "v7"
            assert events[0]["detected_at"].endswith("+00:00")
            replay = client.post(f"/api/runs/{run_id}/bisect", json={"start_step": 0, "end_step": 5})
            assert replay.status_code == 200, replay.text
            assert replay.json()["first_failing_step"] == 5
        else:
            assert not status["has_report"]
        saved = json.loads((tmp_path / run_id / "config.json").read_text(encoding="utf-8"))
        assert saved["model_name"] == model


def test_launcher_rejects_invalid_detector_configuration(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAINBISECT_RUNS_DIR", str(tmp_path))
    with TestClient(app) as client:
        response = client.post("/api/runs", json={"detector": "v6", "rules": {"warning_persistence": 0}})
    assert response.status_code == 422
    assert not list(tmp_path.iterdir())


def test_status_publication_retries_a_transient_windows_reader_lock(tmp_path, monkeypatch):
    destination = tmp_path / "status.json"
    destination.write_text('{"phase": "running"}', encoding="utf-8")
    original = type(destination).replace
    attempts = []

    def replace(source, target):
        attempts.append(source)
        if len(attempts) == 1:
            error = PermissionError("The previous status file is open")
            error.winerror = 32
            raise error
        return original(source, target)

    monkeypatch.setattr(type(destination), "replace", replace)
    TrainBisect._write_json(destination, {"phase": "completed"})
    assert len(attempts) == 2
    assert json.loads(destination.read_text(encoding="utf-8")) == {"phase": "completed"}
