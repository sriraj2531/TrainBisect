"""Regression coverage for opt-in collection, calibration and run logging."""

from dataclasses import replace
from io import StringIO
import json
import math
from sys import float_info

import pytest
import torch
from torch import nn

from trainbisect import CalibrationConfig, DetectorConfig, MonitoringConfig, RunLogConfig, TrainBisect
from trainbisect.adaptive import AdaptiveConfig
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.metric_collection import tensor_norms
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import ReplayBatch, is_failure, observe_batch
from trainbisect.run_logging import BufferedMetrics
from trainbisect.schemas import ParameterMetrics, TrainingMetrics


@pytest.mark.parametrize("fast,batch", [(False, True), (True, False), (True, True)])
def test_norm_reductions_keep_extreme_values_and_finiteness_distinct(fast, batch):
    sparse = torch.sparse_coo_tensor([[0, 0, 2]], [1.0, 2.0, 4.0], (4,), check_invariants=True)
    values = [
        torch.tensor([3.0, 4.0], dtype=dtype)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    ] + [
        sparse, torch.tensor([3 + 4j], dtype=torch.complex128), torch.empty(0),
        torch.tensor([3e38, 3e38]), torch.tensor([1e300, 1e300], dtype=torch.float64),
        torch.tensor([1.6e308, 1.6e308], dtype=torch.float64),
        torch.tensor([1e-30]), torch.tensor([float("nan"), float("inf")]), torch.tensor([float("inf")]),
    ]
    results = tensor_norms(values, fast=fast, batch=batch)
    assert results[:7] == [(5.0, False, False)] * 6 + [(0.0, False, False)]
    assert results[7][0] == pytest.approx(math.hypot(*values[7].tolist()), rel=1e-6)
    assert results[8][0] == pytest.approx(math.hypot(1e300, 1e300), rel=1e-12)
    assert results[9] == (float_info.max, False, False)
    assert results[10][0] == pytest.approx(1e-30, rel=1e-6, abs=0)
    assert math.isnan(results[11][0]) and results[11][1:] == (True, True)
    assert results[12] == (math.inf, False, True)


def test_lightweight_observes_missing_details_and_catches_a_transient_activation_fault():
    class ReusedLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Identity()
            self.layer = nn.Linear(2, 1)

        def forward(self, batch):
            self.shared(torch.full_like(batch, torch.nan))
            return self.layer(self.shared(batch))

    model = ReusedLayer()
    detector = AnomalyDetector(DetectorConfig(mode="v3", monitoring=MonitoringConfig(mode="lightweight")))
    batch = ReplayBatch(torch.ones(2, 2), torch.ones(2, 1))
    with TrainingMonitor(model, "light") as monitor:
        first = observe_batch(batch, 1, model, nn.MSELoss(), detector, monitor)
        model.zero_grad(set_to_none=True)
        second = observe_batch(batch, 2, model, nn.MSELoss(), detector, monitor)
        assert first.metrics.activation_details_sampled
        assert second.metrics.activation_details_sampled is False
        assert second.metrics.activations["layer"].mean is None
        assert second.metrics.activations["shared"].has_nan
        assert any(report.anomaly_type == "non_finite_activation" and is_failure(report) for report in second.anomalies)
    assert not model.shared._forward_hooks


def test_adaptive_state_escalates_and_recovers_deterministically():
    config = DetectorConfig(mode="v3", monitoring=MonitoringConfig(
        mode="adaptive", detail_interval=4, cooldown_steps=2, recovery_steps=2,
    ))
    detector = AnomalyDetector(config)
    detector.detect(TrainingMetrics("resume", 1, 1, 1.0))
    detector.detect(TrainingMetrics("resume", 2, 1, math.inf))
    restored = AnomalyDetector()
    restored.load_state_dict(detector.state_dict())
    for step, expected in [(3, ("investigation", True)), (4, ("investigation", True)),
                           (5, ("recovery", False)), (6, ("recovery", True)), (7, ("adaptive", False))]:
        assert detector.monitoring_collection(step) == expected == restored.monitoring_collection(step)
        metrics = TrainingMetrics("resume", step, 1, 1.0)
        assert detector.detect(metrics) == restored.detect(metrics)
    assert detector.state_dict() == restored.state_dict()


def test_calibration_warns_on_isolated_spikes_confirms_persistence_and_keeps_hard_stops():
    config = DetectorConfig(mode="v3", adaptive=AdaptiveConfig(warmup=2, relative_floor=0.1),
                            v3_calibration=CalibrationConfig(warmup_steps=0, lr_transition_steps=2))
    detector = AnomalyDetector(config)

    def snapshot(step, loss=1.0, gradient=1.0, lr=0.1):
        return TrainingMetrics("calibrated", step, 1, loss, parameters={"w": ParameterMetrics(1.0, gradient)},
                               learning_rates=[lr])

    for step in (1, 2, 3):
        assert detector.detect(snapshot(step)) == []
    transient = detector.detect(snapshot(4, 20, 20, 0.2))
    assert any(report.anomaly_type == "corroborated_training_shift" for report in transient)
    assert all(not is_failure(report) for report in transient)
    assert not any(is_failure(report) for report in detector.detect(snapshot(5, lr=0.2)))
    first_persistent = detector.detect(snapshot(6, 20, 20, 0.2))
    assert not any(report.anomaly_type == "corroborated_training_shift" for report in first_persistent)
    resumed = AnomalyDetector()
    resumed.load_state_dict(detector.state_dict())
    stop = detector.detect(snapshot(7, 20, 20, 0.2))
    assert stop == resumed.detect(snapshot(7, 20, 20, 0.2))
    assert any(report.anomaly_type == "corroborated_training_shift" and is_failure(report) for report in stop)
    assert any(report.anomaly_type == "non_finite_loss" and is_failure(report)
               for report in detector.detect(snapshot(8, math.nan, 1, 0.2)))
    assert any(report.anomaly_type == "exploding_gradient" and is_failure(report)
               for report in detector.detect(snapshot(9, 1, 1200, 0.2)))


def test_calibration_uses_pre_clip_norm_and_excludes_amp_overflow():
    config = DetectorConfig(
        mode="v3", adaptive=AdaptiveConfig(warmup=2), v3_calibration=CalibrationConfig(warmup_steps=0),
    )
    detector = AnomalyDetector(config)
    metrics = TrainingMetrics("clip", 1, 1, 1.0, parameters={"w": ParameterMetrics(1.0, 1.0)},
                              pre_clip_grad_norm=1.0, post_clip_grad_norm=1.0)
    for step in (1, 2, 3):
        detector.detect(replace(metrics, step=step))
    overflow = replace(metrics, step=4, amp_skipped=True, pre_clip_grad_norm=math.inf,
                       parameters={"w": ParameterMetrics(1.0, None)})
    assert detector.detect(overflow) == []
    observed = detector.detect(replace(metrics, step=5, pre_clip_grad_norm=12.0))
    assert any(report.anomaly_type == "adaptive_gradient_shift" and report.observed_value == 12.0
               for report in observed)


def test_metric_buffer_stays_bounded_and_writes_utf8_records_in_order():
    stream = StringIO()
    buffer = BufferedMetrics(stream, 32)
    lines = ["é\n", "abc\n", "x" * 64 + "\n"] * 100
    for line in lines:
        buffer.write(line)
        assert 0 <= buffer.pending_bytes <= 32
    buffer.flush()
    assert stream.getvalue() == "".join(lines)


@pytest.mark.parametrize("exit_kind", ["close", "stop", "exception"])
def test_session_flushes_ordered_records_and_final_status(tmp_path, exit_kind):
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    run = TrainBisect(model, optimizer, nn.MSELoss(), run_dir=tmp_path / "run",
                      checkpoint_interval=2, logging=RunLogConfig(64 * 1024, 6))
    batch, target = torch.ones(2, 2), torch.zeros(2, 1)

    def train(active):
        for _ in range(4):
            active.step(batch, target)
        assert json.loads((active.run_dir / "status.json").read_text())["last_completed_step"] == 0
        if exit_kind == "stop":
            assert active.step(batch, target + math.inf).should_stop
        elif exit_kind == "exception":
            raise ValueError("from training")

    if exit_kind == "exception":
        with pytest.raises(ValueError, match="from training"), run as active:
            train(active)
    else:
        with run as active:
            train(active)
    metrics = [json.loads(line) for line in (run.run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == list(range(1, 6 if exit_kind == "stop" else 5))
    status = json.loads((run.run_dir / "status.json").read_text())
    assert status["phase"] == {"close": "completed", "stop": "stopped", "exception": "failed"}[exit_kind]
    assert not model._forward_hooks
    if exit_kind == "stop":
        events = [json.loads(line) for line in (run.run_dir / "anomalies.jsonl").read_text().splitlines()]
        assert any(row["step"] == 5 and row["stopping"] for row in events)


def test_cleanup_error_preserves_training_exception(tmp_path, monkeypatch):
    model = nn.Linear(2, 1)
    run = TrainBisect(model, torch.optim.SGD(model.parameters(), lr=0.01), nn.MSELoss(),
                      run_dir=tmp_path / "run", logging=RunLogConfig())

    def flush_fails():
        raise OSError("stopped writing")

    with pytest.raises(ValueError, match="training error") as caught:
        with run as active:
            monkeypatch.setattr(active._metrics, "flush", flush_fails)
            raise ValueError("training error")
    assert any("stopped writing" in note for note in caught.value.__notes__)
    assert not model._forward_hooks
