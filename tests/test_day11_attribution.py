from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from trainbisect import sample_attribution
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.counterfactual import CounterfactualAnalyzer
from trainbisect.replay import PreparedStep, ReplayBatch, ReplayContext
from trainbisect.report import SampleEvidence
from trainbisect.root_cause import AnalysisUnavailable, RootCauseAnalyzer, RootCauseConfig
from trainbisect.schemas import AnomalyReport


def _by_row(report):
    return sorted(report.ranked_samples, key=lambda sample: sample.batch_index)


def _assert_vectorized_matches_reference(model, loss_fn, batch):
    vectorized = RootCauseAnalyzer().analyze(model, loss_fn, batch)
    reference = RootCauseAnalyzer(RootCauseConfig(use_vectorized_gradients=False)).analyze(model, loss_fn, batch)
    assert vectorized.gradient_statistics["gradient_method"] == "vmap"
    assert reference.gradient_statistics["gradient_method"] == "original_batch"
    for actual, expected in zip(_by_row(vectorized), _by_row(reference), strict=True):
        assert actual.batch_index == expected.batch_index
        assert actual.loss == pytest.approx(expected.loss)
        assert actual.gradient_norm == pytest.approx(expected.gradient_norm)
    return vectorized


def test_vectorized_gradients_keep_shared_weights_and_frozen_parameters():
    shared = nn.Linear(3, 3, dtype=torch.float64)
    frozen = nn.Linear(3, 1, dtype=torch.float64).requires_grad_(False)
    model = nn.Sequential(shared, nn.Tanh(), shared, frozen)
    inputs = torch.arange(18, dtype=torch.float64).reshape(6, 3).div(4)
    batch = ReplayBatch(inputs, torch.zeros(6, 1, dtype=torch.float64), range(6))
    _assert_vectorized_matches_reference(model, nn.MSELoss(reduction="none"), batch)


def test_vectorized_weighted_cross_entropy_matches_original_row_losses():
    model = nn.Linear(2, 3, dtype=torch.float64).eval()
    inputs = torch.arange(12, dtype=torch.float64).reshape(6, 2).div(8)
    targets = torch.arange(6) % 3
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    _assert_vectorized_matches_reference(model, loss_fn, ReplayBatch(inputs, targets, range(6)))


def test_vectorized_convolution_matches_sum_reduced_gradients():
    model = nn.Sequential(nn.Conv2d(1, 2, 3, dtype=torch.float64), nn.ReLU(), nn.Flatten())
    inputs = torch.arange(45, dtype=torch.float64).reshape(5, 1, 3, 3).div(18)
    targets = torch.ones(5, 2, dtype=torch.float64)
    _assert_vectorized_matches_reference(model, nn.MSELoss(reduction="sum"), ReplayBatch(inputs, targets, range(5)))


def test_transform_failure_reuses_the_original_batch_graph(monkeypatch):
    model = nn.Linear(1, 1)
    batch = ReplayBatch(torch.ones(4, 1), torch.zeros(4, 1), range(4))
    reference = RootCauseAnalyzer(RootCauseConfig(use_vectorized_gradients=False)).analyze(model, nn.MSELoss(), batch)

    def unsupported_transform(*args):
        raise RuntimeError("The selected operator does not support vmap")

    monkeypatch.setattr(sample_attribution, "_vectorized_readings", unsupported_transform)
    assert RootCauseAnalyzer().analyze(model, nn.MSELoss(), batch) == reference


def test_in_place_activation_keeps_original_batch_input_semantics():
    model = nn.Sequential(nn.SiLU(inplace=True), nn.Linear(1, 1))
    inputs = torch.tensor([[-2.0], [0.0], [1.0], [2.0]])
    original = inputs.clone()
    batch = ReplayBatch(inputs, torch.zeros(4, 1), range(4))
    report = RootCauseAnalyzer().analyze(model, nn.MSELoss(), batch)
    assert report.gradient_statistics["gradient_method"] == "original_batch"
    torch.testing.assert_close(inputs, original)


def test_loss_shortlist_keeps_all_losses_and_explicitly_marks_unmeasured_norms():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    inputs = torch.ones(12, 1)
    targets = torch.zeros_like(inputs)
    targets[2] = 99
    batch = ReplayBatch(inputs, targets, range(12))
    loss_anomaly = AnomalyReport("run", 4, None, "loss_spike", "critical", 200)
    gradient_anomaly = AnomalyReport("run", 4, "weight", "exploding_gradient", "critical", 200)
    analyzer = RootCauseAnalyzer(RootCauseConfig(max_gradient_samples=4))
    report = analyzer.analyze(model, nn.MSELoss(), batch, anomalies=[loss_anomaly])
    assert report.ranked_samples[0].sample_id == 2
    assert len(report.ranked_samples) == 12
    assert report.gradient_statistics["gradient_rows_measured"] == 4
    assert report.gradient_statistics["sample_gradient_norms"] is None
    omitted = [sample for sample in report.ranked_samples if sample.gradient_norm is None]
    assert len(omitted) == 8
    assert all("was not measured" in sample.explanation for sample in omitted)
    gradient_report = analyzer.analyze(model, nn.MSELoss(), batch, anomalies=[loss_anomaly, gradient_anomaly])
    assert gradient_report.gradient_statistics["gradient_rows_measured"] == 12


def test_gradient_budget_produces_loss_evidence_without_claiming_a_gradient_reading():
    model = nn.Linear(1, 1)
    batch = ReplayBatch(torch.ones(4, 1), torch.zeros(4, 1), range(4))
    report = RootCauseAnalyzer().analyze(model, nn.MSELoss(), batch, can_continue=lambda: False)
    assert all(sample.gradient_norm is None for sample in report.ranked_samples)
    assert report.gradient_statistics["gradient_rows_measured"] == 0
    assert report.gradient_statistics["gradient_budget_exhausted"]


def test_custom_loss_budget_does_not_schedule_further_loss_calls():
    model = nn.Linear(1, 1)
    batch = ReplayBatch(torch.ones(4, 1), torch.zeros(4, 1), range(4))
    calls = []

    def custom_loss(predictions, targets):
        calls.append(None)
        return nn.functional.mse_loss(predictions, targets)

    report = RootCauseAnalyzer().analyze(model, custom_loss, batch, can_continue=lambda: len(calls) < 2)
    assert len(report.ranked_samples) == len(calls) == 2
    assert report.gradient_statistics["loss_rows_measured"] == 2
    assert report.gradient_statistics["total_rows"] == 4
    assert report.gradient_statistics["gradient_budget_exhausted"]


def test_batch_norm_with_running_statistics_vectorizes_only_in_eval_mode():
    model = nn.Sequential(nn.BatchNorm1d(2, dtype=torch.float64), nn.Linear(2, 1, dtype=torch.float64))
    inputs = torch.arange(12, dtype=torch.float64).reshape(6, 2)
    batch = ReplayBatch(inputs, torch.zeros(6, 1, dtype=torch.float64), range(6))
    original = deepcopy(model.state_dict())
    analyzer = RootCauseAnalyzer()
    report = analyzer.analyze(model, nn.MSELoss(), batch)
    assert report.gradient_statistics["gradient_method"] == "original_batch"
    assert report.gradient_statistics["gradient_rows_measured"] == 6
    torch.testing.assert_close(model.state_dict(), original)
    _assert_vectorized_matches_reference(model.eval(), nn.MSELoss(), batch)


def test_sparse_embedding_and_integer_inputs_use_original_batch_gradients():
    model = nn.Sequential(nn.Embedding(6, 2, sparse=True), nn.Flatten())
    batch = ReplayBatch(torch.arange(6).reshape(6, 1), torch.zeros(6, 2), range(6))
    report = RootCauseAnalyzer().analyze(model, nn.MSELoss(), batch)
    assert report.gradient_statistics["gradient_method"] == "original_batch"
    assert all(sample.gradient_norm is not None for sample in report.ranked_samples)


@pytest.mark.parametrize("wrap", [tuple, lambda output: {"logits": output}])
def test_non_tensor_predictions_explain_why_ranking_is_unavailable(wrap):
    class CustomOutput(nn.Linear):
        def forward(self, inputs):
            return wrap(super().forward(inputs))

    batch = ReplayBatch(torch.ones(4, 1), torch.zeros(4, 1), range(4))
    with pytest.raises(AnalysisUnavailable, match="requires tensor predictions"):
        RootCauseAnalyzer().analyze(CustomOutput(1, 1), nn.MSELoss(), batch)


def _prepared_batch_norm(loss_fn, targets):
    model = nn.Sequential(nn.BatchNorm1d(1), nn.Linear(1, 1))
    batch = ReplayBatch(torch.arange(4.0).reshape(4, 1), targets, range(4))
    context = ReplayContext(model, torch.optim.SGD(model.parameters(), lr=0.1), AnomalyDetector(),
                            SimpleNamespace(), loss_fn, "test")
    return PreparedStep(context, 1, batch)


def _candidate_pair():
    return [
        SampleEvidence(0, 0, 10, 2, 10, 1, "Outlying loss."),
        SampleEvidence(1, 1, 1, 1, 0, 2, "Typical loss."),
    ]


def test_matched_batch_norm_control_flags_generic_effect_of_smaller_batch():
    def batch_size_fault(predictions, targets):
        loss = nn.functional.mse_loss(predictions, targets)
        return loss * torch.nan if len(targets) == 4 else loss

    prepared = _prepared_batch_norm(batch_size_fault, torch.zeros(4, 1))
    baseline = prepared.evaluate()
    result, = CounterfactualAnalyzer().analyze(prepared, _candidate_pair(), baseline=baseline)
    assert result.outcome == "ambiguous"
    assert result.control_outcome == "disappeared"
    assert result.control_sample_id == 1
    assert result.baseline.batch_size == 4
    assert result.control.batch_size == result.counterfactual.batch_size == 3
    assert result.replay_attempts == 2
    assert prepared.context.model[0].num_batches_tracked.item() == 0


def test_matched_batch_norm_control_preserves_specific_effect_and_respects_budget():
    targets = torch.tensor([[torch.nan], [0.0], [0.0], [0.0]])
    prepared = _prepared_batch_norm(nn.MSELoss(), targets)
    baseline = prepared.evaluate()
    analyzer = CounterfactualAnalyzer()
    supported, = analyzer.analyze(prepared, _candidate_pair(), baseline=baseline, max_attempts=2)
    assert supported.outcome == "disappeared"
    assert supported.control_outcome == "persisted"
    assert supported.replay_attempts == 2
    limited, = analyzer.analyze(prepared, _candidate_pair(), baseline=baseline, max_attempts=1)
    assert limited.outcome == "ambiguous"
    assert limited.control is None
    assert limited.replay_attempts == 1
