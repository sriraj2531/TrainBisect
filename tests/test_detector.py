import json
import math

import pytest
import torch
from torch import nn

from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.monitor import TrainingMonitor
from trainbisect.schemas import ActivationStats, ParameterMetrics, TrainingMetrics


def snapshot(
    step, loss=1.0, gradient=0.5, *, weight=2.0, activation=None, run_id="test-run"
):
    return TrainingMetrics(
        run_id=run_id,
        step=step,
        epoch=1,
        loss=loss,
        parameters={"encoder.weight": ParameterMetrics(weight, gradient)},
        activations={"encoder": activation} if activation is not None else {},
    )


def test_normal_training_has_no_anomalies():
    detector = AnomalyDetector()

    for step in range(1, 41):
        jitter = (step % 3 - 1) * 0.02
        activation = ActivationStats(0.75 + jitter, 0.2, 0.25, 1.25)
        assert detector.detect(
            snapshot(step, 1.0 - step * 0.003 + jitter, 0.5 + jitter, activation=activation)
        ) == []


def test_nan_loss_produces_standard_json_report():
    report, = AnomalyDetector().detect(snapshot(7, math.nan))
    assert report.run_id == "test-run"
    assert report.step == 7
    assert report.anomaly_type == "non_finite_loss"
    assert report.severity == "critical"
    assert report.affected_target is None
    assert math.isnan(report.observed_value)
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["observed_value"] is None
    assert payload["non_finite_values"] == {"/observed_value": "nan"}
    assert payload["details"]["metric_name"] == "loss"
    assert payload["details"]["layer_name"] is None
    assert payload["details"]["explanation"]


@pytest.mark.parametrize(("value", "kind"), [(math.inf, "inf"), (-math.inf, "-inf")])
def test_reports_both_infinity_signs(value, kind):
    reports = AnomalyDetector().detect(
        snapshot(1, value, value, weight=value, activation=ActivationStats(minimum=value))
    )
    assert {report.anomaly_type for report in reports} == {
        "non_finite_loss", "non_finite_gradient", "non_finite_weight", "non_finite_activation",
    }
    for report in reports:
        assert report.severity == "critical"
        payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
        assert payload["non_finite_values"]["/observed_value"] == kind
        assert payload["details"]["non_finite_kinds"] == [kind]
    assert reports[-1].details["metric_name"] == "activation_minimum"


def test_reports_flags_even_when_scalar_summaries_are_finite_or_missing():
    metrics = snapshot(1, activation=ActivationStats(mean=1.25, has_nan=True, has_inf=True))
    metrics.parameters["encoder.weight"].weight_has_nan = True
    metrics.parameters["encoder.weight"].gradient_has_inf = True
    weight, gradient, activation = AnomalyDetector().detect(metrics)
    assert weight.observed_value == 2.0
    assert weight.details["non_finite_kinds"] == ["nan"]
    assert gradient.details["non_finite_kinds"] == ["infinity"]
    assert activation.observed_value is None
    assert activation.details["activation_statistics"]["activation_mean"] == 1.25
    assert activation.details["non_finite_kinds"] == ["nan", "infinity"]
    assert all(report.details["layer_name"] == "encoder" for report in (weight, gradient, activation))


def test_loss_spike_uses_only_earlier_values_and_reports_mad():
    detector = AnomalyDetector()
    for step, loss in enumerate((0.9, 1.0, 1.1, 0.95, 1.05), start=1):
        assert detector.detect(snapshot(step, loss)) == []
    report, = detector.detect(snapshot(6, 2.0))
    assert report.anomaly_type == "loss_spike"
    assert report.severity == "warning"
    assert report.details["expected_baseline"] == pytest.approx(1.0)
    assert report.details["mad"] == pytest.approx(0.05)
    assert report.details["detection_threshold"] == pytest.approx(1.0 + 6.0 * 1.4826 * 0.05)


def test_rolling_loss_window_evicts_old_samples():
    detector = AnomalyDetector(DetectorConfig(window_size=3, min_history=3))
    for step, loss in enumerate((100.0, 100.0, 1.0, 1.0, 1.0), start=1):
        assert detector.detect(snapshot(step, loss)) == []
    report, = detector.detect(snapshot(6, 2.0))
    assert report.details["expected_baseline"] == 1.0


def test_insufficient_history_suppresses_statistical_reports():
    detector = AnomalyDetector()
    for step in range(1, 5):
        assert detector.detect(snapshot(step)) == []
    assert detector.detect(snapshot(5, loss=4.0, gradient=2.5, weight=20.0)) == []


def test_constant_loss_and_zero_mad_allow_small_noise_and_detect_a_spike():
    detector = AnomalyDetector()
    for step in range(1, 9):
        assert detector.detect(snapshot(step)) == []
    assert detector.detect(snapshot(9, 1.02)) == []
    report, = detector.detect(snapshot(10, 1.5))
    assert report.details["mad"] == 0.0
    assert report.details["detection_threshold"] == pytest.approx(1.3)


def test_large_finite_history_does_not_overflow_median():
    detector = AnomalyDetector(
        DetectorConfig(window_size=2, min_history=2, loss_spike_sensitivity=1.0)
    )
    assert detector.detect(snapshot(1, loss=1e308)) == []
    assert detector.detect(snapshot(2, loss=1e308)) == []
    report, = detector.detect(snapshot(3, loss=1.7e308))
    assert report.details["expected_baseline"] == 1e308
    assert report.details["detection_threshold"] == pytest.approx(1.05e308)


def test_absolute_gradient_explosion_during_warmup():
    report, = AnomalyDetector().detect(snapshot(1, gradient=1500.0))
    assert report.anomaly_type == "exploding_gradient"
    assert report.affected_target == "encoder.weight"
    assert report.details["layer_name"] == "encoder"
    assert report.details["expected_baseline"] is None
    assert report.details["detection_threshold"] == 1000.0


def test_relative_gradient_explosion_below_absolute_limit():
    detector = AnomalyDetector()
    for step in range(1, 6):
        assert detector.detect(snapshot(step, gradient=0.5)) == []
    report, = detector.detect(snapshot(6, gradient=1.5))
    assert report.anomaly_type == "exploding_gradient"
    assert report.details["expected_baseline"] == 0.5
    assert report.details["relative_threshold"] == pytest.approx(0.7)
    assert report.details["absolute_threshold"] == 1000.0


def test_recovery_from_persistent_zero_gradients_is_not_an_explosion():
    detector = AnomalyDetector()
    for step in range(1, 6):
        detector.detect(snapshot(step, gradient=0.0))
    assert detector.detect(snapshot(6, gradient=0.5)) == []


def test_vanishing_gradient_reports_once_per_streak_and_rearms():
    detector = AnomalyDetector()
    for step, gradient in enumerate((0.0, 1e-12), start=1):
        assert detector.detect(snapshot(step, gradient=gradient)) == []
    report, = detector.detect(snapshot(3, gradient=1e-8))
    assert report.anomaly_type == "vanishing_gradient"
    assert report.details["detection_threshold"] == 1e-8
    assert report.details["consecutive_steps"] == 3
    assert detector.detect(snapshot(4, gradient=0.0)) == []
    assert detector.detect(snapshot(5, gradient=0.5)) == []
    assert detector.detect(snapshot(6, gradient=0.0)) == []
    assert detector.detect(snapshot(7, gradient=0.0)) == []
    assert [report.anomaly_type for report in detector.detect(snapshot(8, gradient=0.0))] == [
        "vanishing_gradient"
    ]


@pytest.mark.parametrize("interruption", ["missing", "absent", "skipped", "non-finite"])
def test_vanishing_streak_requires_consecutive_available_gradients(interruption):
    detector = AnomalyDetector(DetectorConfig(vanishing_gradient_persistence=2))
    assert detector.detect(snapshot(1, gradient=0.0)) == []
    if interruption != "skipped":
        metrics = snapshot(2, gradient=None)
        if interruption == "absent":
            metrics.parameters.clear()
        elif interruption == "non-finite":
            metrics.parameters["encoder.weight"].gradient_norm = math.nan
        reports = detector.detect(metrics)
        expected = ["non_finite_gradient"] if interruption == "non-finite" else []
        assert [report.anomaly_type for report in reports] == expected
    assert detector.detect(snapshot(3, gradient=0.0)) == []
    assert [report.anomaly_type for report in detector.detect(snapshot(4, gradient=0.0))] == [
        "vanishing_gradient"
    ]


def test_suspicious_layer_includes_weight_and_activation_evidence():
    detector = AnomalyDetector()
    initial = ActivationStats(mean=1.0, std=0.5)
    for step in range(1, 6):
        assert detector.detect(snapshot(step, activation=initial)) == []
    reports = detector.detect(snapshot(6, weight=12.0, activation=ActivationStats(mean=-6.0, std=0.5)))
    assert {report.affected_target for report in reports} == {"encoder", "encoder.weight"}
    assert {report.anomaly_type for report in reports} == {"suspicious_layer"}
    assert {report.details["layer_name"] for report in reports} == {"encoder"}
    by_metric = {report.details["metric_name"]: report for report in reports}
    assert by_metric["weight_norm"].observed_value == 12.0
    assert by_metric["activation_mean"].observed_value == -6.0
    assert by_metric["activation_mean"].details["detection_threshold"] == pytest.approx(0.6)


def test_multiple_anomalies_at_one_step_remain_distinct():
    detector = AnomalyDetector()
    for step in range(1, 6):
        assert detector.detect(snapshot(step)) == []
    metrics = snapshot(6, loss=10.0, gradient=2000.0, activation=ActivationStats(mean=math.nan))
    metrics.parameters["decoder.bias"] = ParameterMetrics(1.0, gradient_norm=-math.inf)
    reports = detector.detect(metrics)
    assert [report.anomaly_type for report in reports] == [
        "loss_spike", "exploding_gradient", "non_finite_gradient", "non_finite_activation",
    ]
    assert {report.step for report in reports} == {6}
    assert reports[2].details["layer_name"] == "decoder"


def test_custom_thresholds_change_decisions():
    standard = AnomalyDetector()
    configured = AnomalyDetector(DetectorConfig(
        min_history=2,
        loss_spike_sensitivity=2.0,
        gradient_explosion_threshold=2.0,
        vanishing_gradient_threshold=0.1,
        vanishing_gradient_persistence=1,
        epsilon=0.02,
    ))
    for step in (1, 2):
        metrics = snapshot(step, loss=0.0)
        assert standard.detect(metrics) == configured.detect(metrics) == []
    metrics = snapshot(3, loss=0.2, gradient=3.0)
    assert standard.detect(metrics) == []
    spike, explosion = configured.detect(metrics)
    assert spike.anomaly_type == "loss_spike"
    assert spike.details["detection_threshold"] == pytest.approx(0.04)
    assert explosion.anomaly_type == "exploding_gradient"
    vanish, = configured.detect(snapshot(4, loss=0.0, gradient=0.05))
    assert vanish.anomaly_type == "vanishing_gradient"


@pytest.mark.parametrize("options", [
    {"window_size": 0},
    {"min_history": 30},
    {"loss_spike_sensitivity": math.nan},
    {"gradient_explosion_threshold": math.inf},
    {"gradient_explosion_sensitivity": 0},
    {"vanishing_gradient_threshold": 1000.0},
    {"vanishing_gradient_persistence": 1.5},
    {"epsilon": 0},
    {"suspicious_layer_sensitivity": -1},
])
def test_invalid_detector_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        DetectorConfig(**options)


def test_reset_clears_run_and_history_but_keeps_configuration():
    config = DetectorConfig(min_history=2, vanishing_gradient_persistence=3)
    detector = AnomalyDetector(config)
    detector.detect(snapshot(1, gradient=0.0))
    detector.detect(snapshot(2, gradient=0.0))
    detector.reset()
    assert detector.config == config
    assert detector.detect(snapshot(1, loss=10.0, gradient=0.0, run_id="new-run")) == []


def test_state_round_trip_restores_configuration_history_and_partial_streak():
    detector = AnomalyDetector(DetectorConfig(min_history=2))
    for step in (1, 2):
        detector.detect(snapshot(step, gradient=0.0 if step == 2 else 0.5))
    state = detector.state_dict()
    restored = AnomalyDetector()
    restored.load_state_dict(json.loads(json.dumps(state, allow_nan=False)))
    later = [snapshot(3, gradient=0.0), snapshot(4, loss=4.0, gradient=0.0)]

    expected = [detector.detect(metrics) for metrics in later]
    assert [restored.detect(metrics) for metrics in later] == expected
    assert [report.anomaly_type for report in expected[-1]] == ["loss_spike", "vanishing_gradient"]
    assert restored.config == detector.config
    assert state["last_step"] == 2
    assert state["low_gradients"] == {"encoder.weight": 1}
    assert all(len(entry["values"]) == 2 for entry in state["history"])


def test_rejects_duplicate_steps_and_accidental_run_changes():
    detector = AnomalyDetector()
    detector.detect(snapshot(1))
    with pytest.raises(ValueError, match="strictly increasing"):
        detector.detect(snapshot(1))
    with pytest.raises(ValueError, match="different run"):
        detector.detect(snapshot(2, run_id="other-run"))
    assert detector.detect(snapshot(2)) == []


def test_invalid_observations_are_excluded_from_each_rolling_baseline():
    detector = AnomalyDetector(DetectorConfig(window_size=3, min_history=3))
    for step in (1, 2):
        assert detector.detect(snapshot(step, activation=ActivationStats(mean=1.0))) == []
    invalid = snapshot(
        3, loss=math.nan, gradient=99.0, weight=99.0,
        activation=ActivationStats(mean=99.0, has_inf=True),
    )
    invalid.parameters["encoder.weight"].gradient_has_nan = True
    invalid.parameters["encoder.weight"].weight_has_inf = True
    assert len(detector.detect(invalid)) == 4
    assert detector.detect(snapshot(4, activation=ActivationStats(mean=1.0))) == []
    reports = detector.detect(
        snapshot(5, loss=3.0, gradient=2.0, weight=10.0, activation=ActivationStats(mean=3.0))
    )
    assert {report.details["metric_name"]: report.details["expected_baseline"] for report in reports} == {
        "loss": 1.0, "gradient_norm": 0.5, "weight_norm": 2.0, "activation_mean": 1.0,
    }


def test_monitor_preserves_actual_zero_and_ignores_frozen_stale_gradients():
    model = nn.Linear(1, 1)
    model.bias.requires_grad_(False)
    model.bias.grad = torch.zeros_like(model.bias)
    detector = AnomalyDetector(DetectorConfig(vanishing_gradient_persistence=2))
    with TrainingMonitor(model, "cpu-run") as monitor:
        for step in (1, 2):
            model.weight.grad = None
            monitor.start_step(step, epoch=1)
            loss = model(torch.zeros(1, 1)).square().mean()
            loss.backward()
            metrics = monitor.collect(loss)
            assert metrics.parameters["bias"].gradient_norm is None
            assert metrics.parameters["weight"].gradient_norm == 0.0
            assert "<root>" in metrics.activations
            reports = detector.detect(metrics)
            assert [report.affected_target for report in reports] == ([] if step == 1 else ["weight"])
        assert torch.equal(model.bias.grad, torch.zeros_like(model.bias))


def test_monitor_flags_mixed_non_finite_activation_without_raw_signs():
    model = nn.Sequential(nn.Identity())
    with TrainingMonitor(model, "cpu-run") as monitor:
        monitor.start_step(1, epoch=1)
        model(torch.tensor([1.0, math.nan, math.inf, -math.inf]))
        metrics = monitor.collect(1.0, gradients_computed=False)
    report, = AnomalyDetector().detect(metrics)
    assert report.anomaly_type == "non_finite_activation"
    assert report.affected_target == "0"
    assert report.details["non_finite_kinds"] == ["nan", "infinity"]
    assert report.details["activation_statistics"]["activation_mean"] == 1.0
