import json
import math

import pytest
import torch

from trainbisect import AdaptiveCheckpointConfig, MonitoringConfig, RunLogConfig, TrainBisect
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.monitor import TrainingMonitor
from trainbisect.schemas import AnomalyReport


def make_session(tmp_path, **kwargs):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    return TrainBisect(model, optimizer, torch.nn.MSELoss(), run_dir=tmp_path, **kwargs)


def alert_at(monkeypatch, steps):
    original = AnomalyDetector.detect

    def detect(detector, metrics):
        if metrics.step in steps:
            return [AnomalyReport(metrics.run_id, metrics.step, None, "test_warning", "warning", 1.0)]
        original(detector, metrics)
        return []

    monkeypatch.setattr(AnomalyDetector, "detect", detect)


def test_checkpoint_debounce_caps_warning_writes_and_preserves_bounds(tmp_path, monkeypatch):
    alert_at(monkeypatch, {2, 6, 7})
    config = AdaptiveCheckpointConfig(2, 12, prioritize_suspicion=True, warning_patience=2, warning_interval_floor=8)
    values = torch.ones(2, 2), torch.ones(2, 1)
    with make_session(tmp_path, checkpoint_interval=12, adaptive_checkpointing=config, max_replay_distance=9) as run:
        for _ in range(7):
            run.step(*values)
            if run.last_completed_step == 2:
                assert not run._suspicious
        assert run._suspicious
        assert run._checkpoint_interval() == 8
    assert config.interval(initial_interval=12, step_seconds=None, save_seconds=None, replay_step_ms=1,
                           max_replay_distance=4, suspicious=True) == 4


def test_sampled_log_keeps_first_periodic_anomaly_and_last(tmp_path, monkeypatch):
    alert_at(monkeypatch, {3})
    with make_session(tmp_path, logging=RunLogConfig(metrics_interval=4)) as run:
        for _ in range(6):
            run.step(torch.ones(2, 2), torch.ones(2, 1))
    assert [json.loads(line)["step"] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()] == [1, 3, 4, 6]
    assert [json.loads(line)["step"] for line in (tmp_path / "anomalies.jsonl").read_text().splitlines()] == [3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_unsampled_activation_flags_survive_multiple_calls():
    class Reuse(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = torch.nn.Identity()

        def forward(self, values):
            for value in values.unbind():
                self.activation(value.reshape(1))

    graph = Reuse().cuda()
    config = MonitoringConfig(mode="adaptive", batch_activation_checks=True)
    with TrainingMonitor(graph, "phase3", config=config) as monitor:
        monitor.start_step(2, 1, detailed=False)
        graph(torch.tensor([math.nan, math.inf, 0.0], device="cuda"))
        result = monitor.collect(torch.tensor(1.0, device="cuda"))
        flags = result.activations["activation"]
        assert flags.has_nan and flags.has_inf
        monitor.start_step(3, 1, detailed=False)
        graph(torch.zeros(3, device="cuda"))
        recovered = monitor.collect(torch.tensor(1.0, device="cuda")).activations.get("activation")
        assert recovered is None or not (recovered.has_nan or recovered.has_inf)
    assert not monitor.attached
