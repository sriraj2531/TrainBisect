"""Verify ranked evidence, diagnosis bounds, and portable report rendering."""

from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.day9_metrics import diagnosis_metrics
from trainbisect import DiagnosisBudget, ReplayBatch, TrainBisect
from trainbisect.diagnosis import rank_causes
from trainbisect.report import BatchReplayEvidence, CounterfactualResult, render_report
from trainbisect.root_cause import RootCauseAnalyzer
from trainbisect.schemas import AnomalyReport


def test_ranked_causes_use_distinct_evidence_and_limit_the_list():
    torch.manual_seed(17)
    batch = ReplayBatch(torch.ones(4, 1), torch.zeros(4, 1), sample_ids=[1, 2, 3, 4])
    anomalies = [
        AnomalyReport("run", 2, None, "learning_rate_shift", "warning", 1.0),
        AnomalyReport("run", 3, "layer", "non_finite_activation", "critical", None),
        AnomalyReport("run", 3, "layer.weight", "exploding_gradient", "critical", 50.0),
        AnomalyReport("run", 3, None, "input_distribution_shift", "warning", 50.0),
    ]
    report = RootCauseAnalyzer().analyze(nn.Linear(1, 1), nn.MSELoss(), batch, anomalies=anomalies)
    assert [candidate.category for candidate in report.ranked_causes] == [
        "learning_rate_evidence", "activation_evidence", "layer_gradient_anomaly",
    ]
    assert [candidate.rank for candidate in report.ranked_causes] == [1, 2, 3]
    assert report.cause_category == "learning_rate_evidence"
    assert all(candidate.status == "suspected" for candidate in report.ranked_causes)
    assert all(candidate.supporting_evidence and candidate.conflicting_evidence and candidate.recommended_actions
               for candidate in report.ranked_causes)


def test_abstention_and_intervention_require_actual_evidence():
    model = nn.Linear(1, 1)
    inputs = torch.zeros(5, 1)
    ids = [0, 1, 2, 3, 4]
    loss = nn.MSELoss()
    analyzer = RootCauseAnalyzer()
    benign = analyzer.analyze(model, loss, ReplayBatch(inputs, inputs, sample_ids=ids))
    assert benign.ranked_causes == []
    assert benign.abstention_reason
    bad_targets = inputs.clone()
    bad_targets[2] = 50
    report = analyzer.analyze(model, loss, ReplayBatch(inputs, bad_targets, sample_ids=ids))
    trial = CounterfactualResult(2, 2, "disappeared", None, None, "Removal changed a symptom.")
    report.counterfactual_results = [trial]
    rank_causes(report, None, [])
    assert report.ranked_causes[0].status == "suspected"
    trial.control_outcome = "persisted"
    trial.control_sample_id = 0
    trial.baseline = BatchReplayEvidence(5, 50, 1, 50, 1, ["loss_spike"], ["loss_spike"])
    trial.counterfactual = BatchReplayEvidence(4, 1, 1, 1, 1, [], [])
    trial.control = BatchReplayEvidence(4, 50, 1, 50, 1, ["non_finite_gradient"], ["non_finite_gradient"])
    rank_causes(report, None, [])
    assert report.ranked_causes[0].status == "suspected"
    trial.control = BatchReplayEvidence(4, 50, 1, 50, 1, ["loss_spike"], ["loss_spike"])
    rank_causes(report, None, [])
    assert report.ranked_causes[0].status == "intervention_supported"


@pytest.mark.parametrize("seconds, attempts", [(0.0, 6), (30.0, 0), (30.0, 1)])
def test_post_localization_budget_keeps_verified_boundary(tmp_path, seconds, attempts):
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)

    def batch_at(step):
        inputs = torch.ones(4, 1)
        if step == 2:
            inputs[1] = float("nan")
        return ReplayBatch(inputs, torch.zeros(4, 1), sample_ids=[5, 6, 7, 8])

    with TrainBisect(
        model, optimizer, nn.MSELoss(), run_dir=tmp_path / "budget", replay_batch=batch_at,
        diagnosis_budget=DiagnosisBudget(seconds, attempts),
    ) as session:
        for step in (1, 2):
            batch = batch_at(step)
            session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids)
    report = session.report.to_dict()
    assert report["localization"]["first_failing_step"] == 2
    assert report["replay_fidelity"]["status"] == "matched"
    assert report["investigation_budget"]["counterfactual_attempts"] <= attempts
    assert report["missing_evidence"]
    if not seconds:
        assert report["diagnosis_status"] == "budget_exhausted"
        assert "root_cause" not in report
    assert "First verified failing step" in render_report(report)


def test_exports_escape_content_and_suppress_unverified_boundaries():
    malicious = "<img src=x onerror=alert(1)> [image](https://example.invalid)"
    report = {
        "run_id": malicious, "detected_step": 18, "localization_status": "inconclusive",
        "localization": {"failure_found": True, "first_failing_step": 29},
        "root_cause": {"suspected_root_cause": malicious},
        "metrics": {"parameters": {"private_weight": [7, 8]}},
    }
    for format in ("markdown", "html"):
        output = render_report(report, format)
        assert "<img" not in output
        assert "29" not in output
        assert "private_weight" not in output
    assert "[image](" not in render_report(report)


def test_top_three_counts_unproposed_cases_and_missed_stops():
    row = {
        "executed": True, "symptom_step": 3, "stop_step": 3, "match_end": 4, "expected_policy": "stop",
        "warning_steps": [],
        "acceptable_causes": ["input_distribution"], "candidate_cause": "sample_outlier",
        "cause_support": "plausible", "affected_layers": [], "ranked_causes": ["sample_outlier", "input_distribution"],
        "counterfactual_attempts": 2, "counterfactual_outcomes": ["ambiguous"],
    }
    result = diagnosis_metrics([row, {**row, "stop_step": None, "ranked_causes": []}])
    assert result["top1_correct"] == 0
    assert result["top3_accuracy"] == 1.0
    assert result["top3_end_to_end_known"] == 0.5
    assert result["mean_counterfactual_attempts"] == 2


def test_json_publication_retries_a_windows_sharing_violation(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    path.write_text("previous", encoding="utf-8")
    replace = Path.replace
    attempts = []

    def replace_once_blocked(temporary, destination):
        attempts.append(temporary)
        if len(attempts) == 1:
            assert destination.read_text(encoding="utf-8") == "previous"
            error = PermissionError("File is temporarily in use")
            error.winerror = 32
            raise error
        return replace(temporary, destination)

    monkeypatch.setattr(Path, "replace", replace_once_blocked)
    TrainBisect._write_json(path, {"phase": "running"})
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert '"running"' in path.read_text(encoding="utf-8")
    assert list(tmp_path.iterdir()) == [path]
