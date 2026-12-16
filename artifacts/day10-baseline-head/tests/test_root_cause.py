import json
import math
import random
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from trainbisect.anomaly_detector import DetectorConfig
from trainbisect.replay import ReplayBatch
from trainbisect.root_cause import AnalysisUnavailable, RootCauseAnalyzer, RootCauseConfig
from trainbisect.schemas import AnomalyReport, ParameterMetrics, TrainingMetrics


def linear_model():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    return model


def batch_with_targets(targets, ids=None):
    size = len(targets)
    return ReplayBatch(torch.ones(size, 1), torch.tensor(targets).reshape(size, 1), ids or range(size))


def test_healthy_batch_holds_zero_scores_and_ties_use_original_ids():
    batch = batch_with_targets([0.0] * 4, [91, 12, 12, 5])
    report = RootCauseAnalyzer().analyze(linear_model(), nn.MSELoss(), batch)
    assert report.suspicious_sample_ids == []
    assert report.problematic_layers == []
    assert [(item.sample_id, item.batch_index) for item in report.ranked_samples] == [
        (5, 3), (12, 1), (12, 2), (91, 0),
    ]
    assert [item.rank for item in report.ranked_samples] == [1, 2, 3, 4]
    assert all(item.loss == 1.0 and item.gradient_norm == 2.0 for item in report.ranked_samples)


def test_high_loss_and_large_gradient_rank_the_original_sample_id():
    report = RootCauseAnalyzer().analyze(
        linear_model(), nn.MSELoss(), batch_with_targets([0.0, 0.0, 21.0, 0.0], [91, 23, 76, 19]),
        detector_config=DetectorConfig(gradient_explosion_threshold=30.0),
    )
    candidate = report.ranked_samples[0]
    assert report.suspicious_sample_ids == [76]
    assert (candidate.rank, candidate.sample_id, candidate.loss, candidate.gradient_norm) == (1, 76, 400.0, 40.0)
    assert "high relative" in candidate.explanation
    layer, = report.problematic_layers
    assert layer.layer_name == "<root>"
    assert layer.exploding_gradient and layer.severity == "warning"
    assert layer.sample_gradient_evidence[0]["sample_id"] == 76
    assert layer.sample_gradient_evidence[0]["gradient_norm"] == 40.0


def test_relative_small_gradient_is_sample_evidence_without_a_layer_failure():
    report = RootCauseAnalyzer().analyze(
        linear_model(), nn.MSELoss(), batch_with_targets([0.0, 0.0, 1.0, 0.0]),
    )
    assert report.suspicious_sample_ids == [2]
    assert "small relative" in report.ranked_samples[0].explanation
    assert report.problematic_layers == []


def test_layer_vanishing_requires_training_detector_evidence():
    metrics = TrainingMetrics("run", 5, 1, 0.0, {"0.weight": ParameterMetrics(1.0, 0.0)})
    batch = batch_with_targets([1.0] * 4)
    model = nn.Sequential(linear_model())
    analyzer = RootCauseAnalyzer()
    assert analyzer.analyze(model, nn.MSELoss(), batch, metrics=metrics).problematic_layers == []
    vanishing = AnomalyReport("run", 5, "0.weight", "vanishing_gradient", "warning", 0.0)
    layer, = analyzer.analyze(model, nn.MSELoss(), batch, metrics=metrics, anomalies=[vanishing]).problematic_layers
    assert layer.layer_name == "0"
    assert layer.gradient_norm == 0.0
    assert layer.vanishing_gradient and layer.severity == "warning"


def test_mislabeled_sample_using_cross_entropy():
    model = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0], [-2.0]]))
    report = RootCauseAnalyzer().analyze(
        model, nn.CrossEntropyLoss(),
        ReplayBatch(torch.ones(4, 1), torch.tensor([0, 0, 0, 1]), [101, 103, 107, 109]),
    )
    assert report.suspicious_sample_ids == [109]
    assert report.ranked_samples[0].loss > 4.0
    assert "candidate" in report.suspected_root_cause


@pytest.mark.parametrize(("corruption", "kind"), [(math.nan, "nan"), (math.inf, "inf"), (-math.inf, "inf")])
def test_corrupted_feature_ranks_first_and_serializes_strict_json(corruption, kind):
    model = nn.Sequential(linear_model())
    inputs = torch.tensor([[1.0], [corruption], [1.0], [1.0]])
    batch = ReplayBatch(inputs, torch.zeros_like(inputs), [5, 27, 6, 8])
    anomaly = AnomalyReport("run", 2, None, "non_finite_loss", "critical", corruption)
    report = RootCauseAnalyzer().analyze(model, nn.MSELoss(), batch, anomalies=[anomaly])
    assert report.ranked_samples[0].sample_id == 27
    assert report.problematic_layers[0].layer_name == "0"
    assert report.problematic_layers[0].severity == "critical"
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["run_id"] == "run"
    assert payload["ranked_samples"][0]["loss"] is None
    assert payload["non_finite_values"]["/ranked_samples/0/loss"] == kind
    if kind == "nan":
        assert report.problematic_layers[0].has_nan
    else:
        assert report.problematic_layers[0].has_inf


@pytest.mark.parametrize(("reduction", "expected_loss", "expected_norm"), [
    ("mean", 1.0, math.sqrt(2.0)),
    ("none", 1.0, math.sqrt(2.0)),
    ("sum", 2.0, math.sqrt(8.0)),
])
def test_loss_reduction_is_applied_to_each_sample(reduction, expected_loss, expected_norm):
    model = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    report = RootCauseAnalyzer().analyze(
        model, nn.MSELoss(reduction=reduction),
        ReplayBatch(torch.ones(2, 1), torch.zeros(2, 2), [1, 2]),
    )
    assert all(item.loss == expected_loss for item in report.ranked_samples)
    assert all(item.gradient_norm == pytest.approx(expected_norm) for item in report.ranked_samples)


class RandomizedLoss(nn.Module):
    def forward(self, predictions, targets):
        jitter = torch.rand(()) + random.random() + np.random.random()
        return nn.functional.mse_loss(predictions, targets) + jitter


def test_scores_reproduce_and_preserve_model_buffers_gradients_optimizer_modes_and_rng():
    model = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.Dropout(), nn.Linear(4, 1))
    model[-1].eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    inputs = torch.arange(8, dtype=torch.float32).reshape(4, 2).div(8)
    targets = torch.ones(4, 1)
    model(inputs).square().mean().backward()
    optimizer.step()
    gradients = [param.grad.clone() for param in model.parameters()]
    before_model = deepcopy(model.state_dict())
    before_optimizer = deepcopy(optimizer.state_dict())
    modes = [module.training for module in model.modules()]
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    batch = ReplayBatch(inputs, targets, torch.arange(4))
    analyzer = RootCauseAnalyzer()
    with torch.no_grad():
        first = analyzer.analyze(model, RandomizedLoss(), batch)
        second = analyzer.analyze(model, RandomizedLoss(), batch)
    assert first == second
    torch.testing.assert_close(before_model, model.state_dict())
    torch.testing.assert_close(before_optimizer, optimizer.state_dict())
    for param, gradient in zip(model.parameters(), gradients, strict=True):
        torch.testing.assert_close(param.grad, gradient)
    assert [module.training for module in model.modules()] == modes
    assert random.getstate() == states[0]
    np.testing.assert_equal(np.random.get_state(), states[1])
    assert torch.equal(torch.get_rng_state(), states[2])


def test_empty_and_single_sample_batches_and_configurable_warmup():
    analyzer = RootCauseAnalyzer(RootCauseConfig(min_samples=4))
    model = linear_model()
    assert analyzer.analyze(model, nn.MSELoss(), batch_with_targets([])).ranked_samples == []
    single, = analyzer.analyze(model, nn.MSELoss(), batch_with_targets([100.0])).ranked_samples
    assert single.suspicion_score == 0
    assert single.loss == 9801.0
    small = analyzer.analyze(model, nn.MSELoss(), batch_with_targets([0.0, 0.0, 20.0]))
    assert small.suspicious_sample_ids == []
    assert analyzer.analyze(model, nn.MSELoss(), batch_with_targets([math.nan])).suspicious_sample_ids == [0]


def test_rejects_unaligned_rows():
    with pytest.raises(AnalysisUnavailable, match="same length"):
        RootCauseAnalyzer().analyze(
            linear_model(), nn.MSELoss(), ReplayBatch(torch.ones(2, 1), torch.ones(2, 1), [0]),
        )
