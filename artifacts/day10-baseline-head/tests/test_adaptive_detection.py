import json
import math

import pytest
import torch
from torch import nn

from examples.mnist_mlp import MLPConfig, digit_detector, read_jsonl
from experiments.data_faults import DataFault
from experiments.run_fault_evaluation import run_experiment
from trainbisect.adaptive import AdaptiveConfig, RollingSignal, robust_reference
from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.schemas import ParameterMetrics, TrainingMetrics
from trainbisect.signals import summarize_inputs, summarize_sample_losses


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def metrics(step, loss=1.0, norm=2.0):
    return TrainingMetrics("adaptive", step, 1, loss, parameters={"linear.weight": ParameterMetrics(1.0, norm)})


@pytest.mark.parametrize(("method", "center", "scale"), [
    ("zscore", 3.0, math.sqrt(2 / 3)),
    ("robust", 3.0, 1.4826),
    ("ema", 3.25, math.sqrt(2 / 3)),
])
def test_rolling_methods_score_before_update(method, center, scale):
    signal = RollingSignal(AdaptiveConfig(window=3, warmup=3, method=method, short_alpha=0.5, long_alpha=0.25))
    for value in (2.0, 3.0):
        signal.update(value)
        assert signal.reference(1e-12) is None
    signal.update(4.0)
    ref = signal.reference(1e-12)
    assert ref.baseline == pytest.approx(center)
    assert ref.score(center + 2 * scale) == pytest.approx(2.0)
    assert list(signal.values) == [2, 3, 4]
    signal.update(5)
    assert list(signal.values) == [3, 4, 5]


def test_ema_trend_and_robust_constant_or_extreme_values():
    signal = RollingSignal(AdaptiveConfig(warmup=2, short_alpha=0.5, long_alpha=0.25))
    signal.update(2.0)
    signal.update(4.0)
    signal.update(math.nan)
    assert signal.short == 3.0
    assert signal.long == 2.5
    assert signal.trend(1e-12) == pytest.approx(0.2)
    assert list(signal.values) == [2.0, 4.0]
    assert robust_reference([0.0] * 5, 0.1, 1e-8).score(1e-8) == 1.0
    assert math.isfinite(robust_reference([9e307] * 5, 0.1, 1e-8).score(1e308))


def test_invalid_configuration_and_old_checkpoint_are_supported():
    with pytest.raises(ValueError, match="mode"):
        DetectorConfig(mode="other")
    with pytest.raises(ValueError, match="warmup"):
        AdaptiveConfig(window=5, warmup=8)
    original = AnomalyDetector()
    original.detect(metrics(1))
    old_state = original.state_dict()
    del old_state["config"]["adaptive"], old_state["config"]["mode"]
    restored = AnomalyDetector(DetectorConfig(mode="v3"))
    restored.load_state_dict(old_state)
    assert restored.config.mode == "v1"
    assert restored.detect(metrics(2)) == original.detect(metrics(2))


def test_adaptive_warmup_and_gradient_only_warning():
    detector = AnomalyDetector(DetectorConfig(mode="v2", adaptive=AdaptiveConfig(warmup=3)))
    assert detector.detect(metrics(1, loss=2)) == []
    assert detector.detect(metrics(2)) == []
    assert detector.detect(metrics(3)) == []
    reports = detector.detect(metrics(4, norm=20))
    shift, = reports
    assert shift.anomaly_type == "adaptive_gradient_shift"
    assert shift.severity == "warning"
    assert shift.details["layer_gradient_norms"]["linear.weight"] == 20


def test_joint_persistence_survives_state_restore_and_excludes_stopping_reading():
    cfg = DetectorConfig(mode="v2", adaptive=AdaptiveConfig(warmup=3, persistence=2))
    detector = AnomalyDetector(cfg)
    for step in range(1, 4):
        detector.detect(metrics(step))
    assert not detector.detect(metrics(4, loss=1.42, norm=2.84))
    snapshot = json.loads(json.dumps(detector.state_dict(), allow_nan=False))
    restored = AnomalyDetector()
    restored.load_state_dict(snapshot)
    observed = metrics(5, loss=1.42, norm=2.84)
    first = restored.detect(observed)
    assert first == detector.detect(observed)
    assert first[-1].severity == "critical"
    assert first[-1].anomaly_type == "corroborated_training_shift"
    assert restored.state_dict()["adaptive"]["series"]["loss"]["values"] == [1.0, 1.0, 1.0, 1.42]
    skipped = AnomalyDetector()
    skipped.load_state_dict(snapshot)
    assert not any(report.severity == "critical" for report in skipped.detect(metrics(7, loss=1.42, norm=2.84)))


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_input_bypasses_warmup_and_serializes(value):
    row = metrics(1)
    row.sample_ids = [7, 11, 13, 17]
    inputs = torch.ones(4, 3)
    inputs[2, 0] = value
    row.input_rows = summarize_inputs(inputs, 4)
    report, = AnomalyDetector(DetectorConfig(mode="v3")).detect(row)
    assert report.anomaly_type == "non_finite_input"
    assert report.severity == "critical"
    assert report.details["sample_ids"] == [13]
    assert json.loads(json.dumps(row.to_dict(), allow_nan=False))["non_finite_values"]


def test_blank_input_and_explicit_range_are_domain_controls():
    row = metrics(1)
    row.sample_ids = list(range(8))
    inputs = torch.tensor([[0, 0], [0.01, 0.01], [0.0, 0.3]] + [[0.2, 0.5]] * 5)
    row.input_rows = summarize_inputs(inputs, 8)
    assert AnomalyDetector(DetectorConfig(mode="v3")).detect(row) == []
    detector = AnomalyDetector(digit_detector("v3"))
    blank, = detector.detect(row)
    assert blank.anomaly_type == "blank_input"
    assert blank.details["sample_ids"] == [0]
    inputs[0, 0] = -0.5
    row.input_rows = summarize_inputs(inputs, 8)
    out_of_range, = AnomalyDetector(digit_detector("v3")).detect(row)
    assert out_of_range.anomaly_type == "input_range_violation"


def test_sample_loss_summary_handles_ignore_index_and_unknown_callable():
    outputs = torch.tensor([[8.0, 0.0], [8.0, 0.0], [8.0, 0.0], [8.0, 0.0], [2.0, 0.0]], requires_grad=True)
    targets = torch.tensor([0, 0, 0, 1, -100])
    stats = summarize_sample_losses(outputs, targets, nn.CrossEntropyLoss(), [10, 20, 30, 40, 50])
    assert stats.suspicious_sample_ids == [40]
    assert stats.values[-1] is None
    assert stats.maximum > 8
    assert stats.high_loss_fraction == 0.25
    assert set(stats.upper_quantiles) == {"p90", "p95"}
    assert stats.disagreements[3] is True
    assert outputs.grad is None
    assert summarize_sample_losses(outputs, targets, lambda a, b: a.mean(), [10, 20, 30, 40, 50]) is None
    assert summarize_inputs({"inputs": outputs}, 5) is None


def test_prediction_disagreement_can_stop_only_after_learning():
    cfg = DetectorConfig(mode="v3", adaptive=AdaptiveConfig(warmup=3, mature_loss=0.8))
    detector = AnomalyDetector(cfg)
    targets = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1])
    logits = torch.tensor([[5.0, 0.0]] * 8)
    ids = list(range(8))
    def sample(step):
        row = metrics(step, loss=0.5)
        row.sample_ids = ids
        row.sample_losses = summarize_sample_losses(logits, targets, nn.CrossEntropyLoss(), ids)
        return row
    assert detector.detect(sample(1))[0].severity == "warning"
    detector.detect(metrics(2, loss=0.5))
    detector.detect(metrics(3, loss=0.5))
    report, = detector.detect(sample(4))
    assert report.anomaly_type == "sample_loss_disagreement"
    assert report.severity == "critical"
    assert report.details["sample_ids"] == [6, 7]


def test_lr_step_is_warning_without_corroboration():
    detector = AnomalyDetector(DetectorConfig(mode="v2"))
    first, second = metrics(1), metrics(2)
    first.learning_rates, second.learning_rates = [0.01], [0.1]
    detector.detect(first)
    report, = detector.detect(second)
    assert report.anomaly_type == "learning_rate_shift"
    assert report.severity == "warning"


@pytest.mark.parametrize("fault", ["blank", "inf", "abnormal"])
def test_hybrid_checkpoint_replay_and_root_cause_on_single_step_fault(tmp_path, fault):
    output = tmp_path / fault
    config = MLPConfig(samples=64, batch_size=16, epochs=3, checkpoint_interval=3, detector=digit_detector("v3"))
    result = run_experiment(config, output, fault, (DataFault(fault, 8, count=2),), fault_seed=103)
    assert result["replay_status"] == "verified"
    assert result["failure_window"] == [7, 8]
    assert result["sample_identification"]["top_k_hit"]
    expected_ids = set(result["injected_faults"][0]["sample_ids"])
    diagnosis = json.loads((output / "diagnostic.json").read_text(encoding="utf-8"))
    assert diagnosis["root_cause"]["ranked_samples"][0]["sample_id"] in expected_ids
    assert not any("ground_truth" in row for row in read_jsonl(output / "anomalies.jsonl"))
    assert "scheduled" not in json.loads((output / "config.json").read_text(encoding="utf-8"))
    saved = torch.load(output / "checkpoints" / "checkpoint_000006.pt", weights_only=False)
    assert saved["detector_state_dict"]["adaptive"]["series"]["loss"]["values"]


def test_one_forward_and_one_backward_when_per_sample_observations_enabled():
    class Counted(nn.Linear):
        def forward(self, value):
            calls["forward"] += 1
            logits = super().forward(value)
            logits.register_hook(lambda gradient: record_backward(gradient))
            return logits

    def record_backward(gradient):
        calls["backward"] += 1
        return gradient

    from trainbisect.monitor import TrainingMonitor
    from trainbisect.replay import ReplayBatch, observe_batch

    calls = {"forward": 0, "backward": 0}
    model = Counted(2, 3)
    batch = ReplayBatch(torch.ones(4, 2), torch.zeros(4, dtype=torch.long), [3, 4, 5, 6])
    with TrainingMonitor(model, "one-pass", retain_history=False) as monitor:
        observed = observe_batch(batch, 1, model, nn.CrossEntropyLoss(), AnomalyDetector(digit_detector("v3")), monitor)
        assert monitor.history == ()
    assert observed.metrics.sample_losses is not None
    assert calls == {"forward": 1, "backward": 1}


@pytest.mark.parametrize("mode", ["v1", "v2", "v3"])
def test_non_finite_gradient_remains_a_hard_safety_failure(mode):
    report, = AnomalyDetector(DetectorConfig(mode=mode)).detect(metrics(1, norm=math.nan))
    assert report.anomaly_type == "non_finite_gradient"
    assert report.severity == "critical"
    assert report.to_dict()["non_finite_values"] == {"/observed_value": "nan"}
