import math
from dataclasses import replace

import pytest
import torch

from trainbisect import AdaptiveConfig, DetectorConfig, HybridMonitoringConfig, RuleConfig, TaskContract, TrainBisect
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import ReplayBatch, StepObserver
from trainbisect.schemas import ActivationStats, InputRow, ParameterMetrics, TrainingMetrics


def snapshot(step, **changes):
    return TrainingMetrics("phase2", step, 1, **({"loss": 1.0} | changes))


@pytest.mark.parametrize(("changes", "rule"), [
    ({"loss": math.nan}, "nan_loss"),
    ({"loss": -math.inf}, "infinite_loss"),
    ({"parameters": {"p": ParameterMetrics(1, math.inf)}}, "non_finite_gradient"),
    ({"parameters": {"p": ParameterMetrics(math.nan)}}, "non_finite_weight"),
    ({"activations": {"relu": ActivationStats(has_nan=True)}}, "non_finite_activation"),
    ({"input_rows": [InputRow(None, None, math.nan, math.nan, None)]}, "non_finite_input"),
])
def test_invalid_values_are_critical_even_during_warmup(changes, rule):
    detector = AnomalyDetector(DetectorConfig(mode="v6", rules=RuleConfig(monitoring_interval=10)))
    detector.detect(snapshot(1))
    report, = detector.detect(snapshot(2, **changes))
    assert report.severity == "critical"
    assert report.details["rule_id"] == rule


@pytest.mark.parametrize(("changes", "rule"), [
    ({"parameters": {"p": ParameterMetrics(1, 1001)}}, "exploding_gradient"),
    ({"parameters": {"p": ParameterMetrics(1, 1e-8)}}, "vanishing_gradient"),
    ({"relu_zero_fractions": {"relu": 0.99}}, "dying_relu"),
    ({"input_rows": [InputRow(None, None, 0, 2, None)]}, "abnormal_input"),
    ({"parameter_update_ratio": 2}, "abnormal_parameter_update"),
])
def test_sampled_heuristics_persist_and_promote_without_counting_warmup(changes, rule):
    detector = AnomalyDetector(DetectorConfig(mode="v6", rules=RuleConfig(
        warmup_steps=1, monitoring_interval=2, critical_rules=(rule,), input_range=(0, 1), max_update_ratio=1,
    )))
    for step in range(1, 4):
        assert detector.detect(snapshot(step, **changes)) == []
    warning, = detector.detect(snapshot(4, **changes))
    assert warning.severity == "warning"
    state = detector.state_dict()
    restored = AnomalyDetector()
    restored.load_state_dict(state)
    for instance in (restored, detector):
        assert instance.detect(snapshot(5)) == []
        report, = instance.detect(snapshot(6, **changes))
        assert report.severity == "critical"
        assert report.details["consecutive_observations"] == 3
        assert instance.detect(snapshot(7)) == []
        assert instance.detect(snapshot(8)) == []
        assert instance.detect(snapshot(9)) == []
        assert instance.detect(snapshot(10, **changes)) == []


@pytest.mark.parametrize(("losses", "rule"), [
    ([1, 1, 1], "training_stagnation"),
    ([1, 3, 1], "oscillating_loss"),
])
def test_windowed_loss_rules(losses, rule):
    detector = AnomalyDetector(DetectorConfig(mode="v6", rules=RuleConfig(
        warmup_steps=0, loss_window=3, warning_persistence=1,
    )))
    for step, loss in enumerate(losses, 1):
        reports = detector.detect(snapshot(step, loss=loss))
    assert [report.anomaly_type for report in reports] == [rule]


def test_task_contract_can_be_indeterminate_valid_or_mismatched():
    rules = RuleConfig(warmup_steps=0, warning_persistence=1, task=TaskContract(
        output_activation="sigmoid", allowed_activations=["logits"],
        loss_function="cross_entropy", allowed_losses=["cross_entropy"],
    ))
    detector = AnomalyDetector(DetectorConfig(mode="v6", rules=rules))
    assert detector.configuration_checks() == {"incorrect_activation": "mismatch", "incorrect_loss": "valid"}
    assert detector.detect(snapshot(1))[0].anomaly_type == "incorrect_activation"
    unknown = AnomalyDetector(DetectorConfig(mode="v6"))
    assert set(unknown.configuration_checks().values()) == {"indeterminate"}
    changed = replace(rules, task=TaskContract(loss_function="mse", allowed_losses=("cross_entropy",)))
    assert AnomalyDetector(DetectorConfig(mode="v6", rules=changed)).detect(snapshot(1))[0].anomaly_type == "incorrect_loss"


@pytest.mark.parametrize("config", [
    {"warmup_steps": -1}, {"monitoring_interval": 0}, {"critical_rules": ["typo"]},
    {"warning_persistence": 4, "critical_persistence": 2}, {"input_range": [2, 1]},
    {"oscillation_turn_fraction": 1.1}, {"max_update_ratio": math.inf},
])
def test_invalid_configuration(config):
    with pytest.raises(ValueError):
        RuleConfig(**config)


def test_periodic_v7_statistics_detect_without_a_rule_and_recover():
    detector = AnomalyDetector(DetectorConfig(
        mode="v7", rules=RuleConfig(warmup_steps=0, monitoring_interval=7),
        adaptive=AdaptiveConfig(warmup=3),
        hybrid_monitoring=HybridMonitoringConfig(statistics_interval=4, cooldown_steps=2, recovery_steps=2),
    ))
    for step in (1, 2, 3):
        assert detector.detect(snapshot(step)) == []
    warning, = detector.detect(snapshot(4, loss=3))
    assert warning.anomaly_type == "adaptive_loss_spike"
    assert detector.monitoring_collection(5) == ("investigation", True)
    assert detector.statistics_due(5)
    for step in range(5, 9):
        detector.detect(snapshot(step))
    assert detector.monitoring_collection(7) == ("recovery", False)
    assert detector.monitoring_collection(9) == ("normal", False)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_amp_observation_is_read_only_with_relu_sampling(device):
    torch.manual_seed(17)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    detector = AnomalyDetector(DetectorConfig(mode="v6"))
    inputs = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
    batch = ReplayBatch(inputs, torch.zeros(4, 2, device=device))
    with TrainingMonitor(model, "phase2", retain_history=False) as monitor:
        with StepObserver(batch, 1, detector, monitor, optimizer=optimizer) as observe:
            with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
                loss = (model(batch.inputs) - batch.targets).square().mean()
            loss.backward()
            prior = [(parameter.detach().clone(), parameter.grad.clone()) for parameter in model.parameters()]
            observed = observe(loss)
    assert not observed.should_stop
    assert "1" in observed.metrics.relu_zero_fractions
    assert not optimizer.state
    for expected, parameter in zip(prior, model.parameters(), strict=True):
        torch.testing.assert_close(expected[0], parameter)
        torch.testing.assert_close(expected[1], parameter.grad)


def test_v7_public_failure_evidence_and_transient_replay(tmp_path):
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    good = torch.ones(4, 3)
    targets = torch.zeros(4, 1)

    def batch_at(step):
        inputs = torch.full_like(good, math.nan) if step == 5 else good
        return ReplayBatch(inputs, targets, (0, 1, 2, 3))

    with TrainBisect(model, optimizer, torch.nn.MSELoss(), detector="v7", run_dir=tmp_path,
                     replay_batch=batch_at, checkpoint_interval=2, checkpoint_async_queue_size=2,
                     measure_runtime=True, diagnostic_mode="localization") as session:
        for step in range(1, 6):
            batch = batch_at(step)
            result = session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids)
        assert result.should_stop
        assert session.report.localization_status == "verified"
        assert session.report.localization.first_failing_step == 5
        assert session.report.diagnosis_status == "disabled"
    assert '"triggered_rules": ["nan_loss"]' in (tmp_path / "anomalies.jsonl").read_text()
    assert session.runtime_statistics()["pending_writes"] == 0
