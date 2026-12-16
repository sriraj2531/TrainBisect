from experiments.detection_study import CALIBRATION_SEEDS, HELD_OUT_SEEDS, paired_faults, study_faults, study_summary
from experiments.fault_evaluation import evaluate


def _trial(steps, ground, events, *, diagnostic=None, seconds=None, scenario="label", scheduled=(2,)):
    report = evaluate(steps, ground, events, diagnostic, seconds)
    return {
        **report, "experiment": scenario, "severity": "moderate", "seed": 5,
        "scheduled_steps": list(scheduled), "warning_total": 0, "run_seconds": 1.0,
        "status": "pass" if report["fault_in_window"] else "fail",
    }


def test_study_separates_delayed_events_warnings_and_stopping_false_alarms():
    delayed = _trial(
        [1, 2, 3], {2: {14}}, [
            {"step": 2, "stopping": False, "severity": "warning", "anomaly_type": "suspicious_layer"},
            {"step": 3, "stopping": True, "severity": "critical", "anomaly_type": "loss_spike"},
        ],
    )
    unreached = _trial(
        [1], {}, [{"step": 1, "stopping": True, "severity": "warning", "anomaly_type": "gradient_shift"}],
    )
    clean = _trial([1, 2, 3], {}, [], scenario="clean", scheduled=())
    summary = study_summary([delayed, unreached, clean])
    levels = summary["levels"]
    assert levels["stopping"]["steps"]["tp"] == 0
    assert levels["stopping"]["steps"]["fp"] == 2
    assert levels["stopping"]["events"] == {"tp": 1, "fp": 1, "fn": 0, "precision": 0.5, "recall": 1, "f1": 2 / 3}
    assert levels["warning"]["steps"]["tp"] == 1
    assert levels["critical"]["steps"]["fp"] == 1
    assert summary["unreached_fault_runs"] == 1
    assert summary["detection_by_fault"]["label"] == {"planned": 2, "executed": 1, "detected": 1, "rate": 1}
    assert summary["mean_latency_steps"] == 1
    assert summary["clean_false_alarms_per_run"] == 0
    assert summary["top_3_accuracy_conditional"] is None
    assert summary["top_3_accuracy_overall"] == 0


def test_root_cause_accuracy_keeps_the_missed_fault_in_overall_denominator():
    diagnostic = {
        "detected_step": 2, "localization_status": "verified",
        "localization": {"last_healthy_step": 1, "first_failing_step": 2},
        "root_cause": {
            "ranked_samples": [
                {"sample_id": 10, "suspicion_score": 3},
                {"sample_id": 14, "suspicion_score": 2},
            ],
            "cause_category": "label_or_difficult_sample", "supporting_evidence": [], "counterfactual_results": [],
        },
    }
    identified = _trial(
        [1, 2], {2: {14}}, [{"step": 2, "stopping": True, "severity": "critical", "anomaly_type": "sample"}],
        diagnostic=diagnostic, seconds=0.2,
    )
    missed = _trial([1, 2], {2: {14}}, [])
    summary = study_summary([identified, missed])
    assert summary["fault_family_accuracy_conditional"] == 1
    assert summary["fault_family_accuracy_overall"] == 0.5
    assert summary["top_1_accuracy_conditional"] == 0
    assert summary["top_3_accuracy_conditional"] == 1
    assert summary["top_3_accuracy_overall"] == 0.5
    assert summary["end_to_end_success_rate"] == 0.5


def test_calibration_seeds_are_disjoint_and_fault_levels_are_real():
    assert len(HELD_OUT_SEEDS) == 5
    assert set(HELD_OUT_SEEDS).isdisjoint(CALIBRATION_SEEDS)
    levels = [study_faults("gaussian", 9, label)[0] for label in ("mild", "moderate", "severe")]
    assert [fault.count for fault in levels] == [2, 4, 6]
    assert [fault.effective_severity for fault in levels] == [0.2, 0.75, 1.1]


def test_paired_recall_uses_only_faults_reached_in_all_modes():
    trial = {"dataset": "synthetic", "seed": 1, "experiment": "label", "injected_steps": [30], "matches": []}
    unreached = {**trial, "seed": 2, "injected_steps": []}
    found = {**trial, "matches": [{"injected_step": 30}]}
    modes = {
        "v1": {"experiments": [trial, unreached]},
        "v3": {"experiments": [found, {**found, "seed": 2}]},
    }
    assert paired_faults(modes) == {
        "executed_in_all_modes": 1,
        "by_mode": {"v1": {"detected": 0, "recall": 0.0}, "v3": {"detected": 1, "recall": 1.0}},
    }
