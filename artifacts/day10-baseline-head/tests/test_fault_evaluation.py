from collections import defaultdict
import json

import pytest
import torch

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, load_digits, read_jsonl
from experiments.data_faults import DataFault, FaultAdapter
from experiments.fault_evaluation import count_steps, evaluate, match_incidents, score_ranked_samples, summarize
from experiments.run_fault_evaluation import run_experiment, scenario_faults


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def setup_plan():
    config = MLPConfig(samples=16, batch_size=8, epochs=2)
    return MLPBatchPlan(config, *load_digits(config, "data"))


def test_label_replacements_and_sample_metadata_are_deterministic():
    plan = setup_plan()
    images, labels, ids = plan.batch_at(3)
    adapter = FaultAdapter(plan, (DataFault("label", 3, fraction=0.26),), seed=12)
    after_images, after_labels, after_ids = adapter.batch_at(3)
    event, = adapter.ground_truth({1, 2, 3, 4})
    assert len(event.sample_ids) == 3
    assert event.sample_ids == ids[event.batch_rows].tolist()
    assert event.original_labels == labels[event.batch_rows].tolist()
    assert event.modified_labels == after_labels[event.batch_rows].tolist()
    assert all(original != modified for original, modified in zip(event.original_labels, event.modified_labels))
    assert torch.equal(after_images, images)
    assert torch.equal(after_ids, ids)
    assert torch.equal(plan.batch_at(3)[1], labels)
    assert torch.equal(adapter.batch_at(3)[1], after_labels)
    assert adapter.ground_truth({1, 2}) == []
    assert adapter.ground_truth({3}) == [event]


@pytest.mark.parametrize(("kind", "severity"), [("gaussian", 0.35), ("blank", 1), ("abnormal", 5), ("nan", None)])
def test_image_corruption_changes_only_selected_rows_and_preserves_source(kind, severity):
    plan = setup_plan()
    clean, labels, ids = plan.batch_at(2)
    adapter = FaultAdapter(plan, (DataFault(kind, 2, count=2, severity=severity),), seed=42)
    modified, modified_labels, modified_ids = adapter.batch_at(2)
    event, = adapter.ground_truth({2})
    remaining = list(set(range(len(clean))) - set(event.batch_rows))
    injected = modified[event.batch_rows]
    assert torch.equal(modified[remaining], clean[remaining])
    assert torch.equal(modified_labels, labels)
    assert torch.equal(modified_ids, ids)
    assert event.sample_ids == ids[event.batch_rows].tolist()
    assert torch.equal(clean, plan.batch_at(2)[0])
    torch.testing.assert_close(modified, adapter.batch_at(2)[0], equal_nan=True)
    if kind == "gaussian":
        assert injected.min() >= 0 and injected.max() <= 1
        assert not torch.equal(injected, clean[event.batch_rows])
    elif kind == "blank":
        assert torch.count_nonzero(injected) == 0
    elif kind == "abnormal":
        assert injected.min() > 1
    else:
        assert torch.isnan(injected[:, 0, 0]).all()


def test_clean_and_multi_fault_schedules_remain_step_specific():
    plan = setup_plan()
    clean = FaultAdapter(plan, (), seed=2)
    for step in range(1, 5):
        assert all(torch.equal(before, after) for before, after in zip(plan.batch_at(step), clean.batch_at(step)))
    assert clean.ground_truth({1, 2, 3, 4}) == []
    adapter = FaultAdapter(plan, (DataFault("label", 2), DataFault("blank", 2, count=2)), seed=6)
    assert [fault.kind for fault in adapter.ground_truth({2})] == ["label", "blank"]
    assert all(torch.equal(before, after) for before, after in zip(plan.batch_at(3), adapter.batch_at(3)))


@pytest.mark.parametrize("options", [{"count": 1, "fraction": 0.5}, {"count": 0}, {"fraction": 1.2}, {"severity": 2}])
def test_invalid_fault_options_are_rejected(options):
    with pytest.raises(ValueError):
        DataFault("blank", 1, **options)


def test_step_counts_and_delayed_incident_matching_use_distinct_rules():
    counts = count_steps(set(range(1, 7)), {2, 5, 99}, {3, 5, 6})
    assert counts.to_dict() == {
        "tp": 1, "fp": 2, "tn": 2, "fn": 1, "precision": 1 / 3, "recall": 0.5, "f1": 0.4,
    }
    assert match_incidents([2, 4, 5], [1, 3, 5], 1) == [
        {"injected_step": 2, "detected_step": 3, "latency_steps": 1},
        {"injected_step": 4, "detected_step": 5, "latency_steps": 1},
    ]
    assert count_steps({1}, set(), set()).to_dict() == {
        "tp": 0, "fp": 0, "tn": 1, "fn": 0, "precision": None, "recall": None, "f1": None,
    }


def test_sample_ranking_uses_unique_positive_score_ids_and_handles_no_candidates():
    ranked = [
        {"sample_id": 1, "suspicion_score": 10},
        {"sample_id": 1, "suspicion_score": 9},
        {"sample_id": 2, "suspicion_score": 8},
        {"sample_id": 3, "suspicion_score": 0},
    ]
    assert score_ranked_samples(ranked, {2, 3}, 1) == {
        "affected_sample_ids": [2, 3], "ranked_suspicious_ids": [1, 2], "identified_sample_ids": [2],
        "precision": 0.5, "recall": 0.5, "top_k": 1, "top_k_hit": False,
    }
    scores = score_ranked_samples([], {2}, 3)
    assert scores["precision"] is None and scores["recall"] == 0


def test_unverified_and_unreached_injections_are_not_given_localization_credit():
    event = {"step": 2, "anomaly_type": "exploding_gradient", "stopping": True}
    diagnostic = {"detected_step": 2, "localization_status": "inconsistent_replay"}
    result = evaluate([1, 2], {4: {12}}, [event], diagnostic, 0.25)
    assert result["injected_steps"] == []
    assert result["detection"]["fp"] == 1
    assert result["failure_window"] is None
    assert result["sample_identification"] is None
    assert summarize([result])["mean_diagnosis_seconds"] == 0.25


def test_clean_and_nan_pipeline_scores_ground_truth_after_replay(tmp_path):
    config = MLPConfig(samples=24, batch_size=6, epochs=2, checkpoint_interval=3)
    clean = run_experiment(config, tmp_path / "clean", "clean", (), fault_seed=7)
    assert clean["status"] == "pass"
    assert clean["detection"]["tn"] == 8
    output = tmp_path / "nan"
    faults = scenario_faults("nan", 5, count=1)
    injected = run_experiment(config, output, "nan", faults, fault_seed=7)
    assert injected["status"] == "pass"
    assert injected["failure_window"] == [4, 5]
    assert injected["replay_status"] == "verified"
    sample_id, = injected["injected_faults"][0]["sample_ids"]
    assert injected["sample_identification"]["ranked_suspicious_ids"] == [sample_id]
    assert injected["sample_identification"]["top_k_hit"]
    assert injected["counterfactual_outcomes"][str(sample_id)] == "disappeared"
    assert injected["detection"]["tp"] == 1
    assert injected["diagnosis_seconds"] > 0
    assert summarize([clean, injected])["top_k_accuracy"] == 1.0
    truth = json.loads((output / "ground_truth.json").read_text(encoding="utf-8"))
    assert truth["applied"][0]["sample_ids"] == [sample_id]
    diagnostic = json.loads((output / "diagnostic.json").read_text(encoding="utf-8"))
    config_data = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert "ground_truth" not in diagnostic
    assert "scheduled" not in config_data


def test_transient_finite_fault_uses_same_warning_policy_for_training_and_bisection(tmp_path):
    output = tmp_path / "abnormal"
    fault = DataFault("abnormal", 30, count=4)
    result = run_experiment(MLPConfig(), output, "abnormal", (fault,), fault_seed=73)
    assert "loss_spike" in result["stopping_types"]
    assert "exploding_gradient" in result["stopping_types"]
    assert result["replay_status"] == "verified"
    assert result["failure_window"] == [29, 30]
    assert result["localization_error_steps"] == 0
    assert result["sample_identification"]["recall"] == 1
    assert any(event["stopping"] for event in read_jsonl(output / "anomalies.jsonl"))
