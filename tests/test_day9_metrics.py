"""Day 9 metric definitions and result-verifier regressions."""

from dataclasses import asdict
from hashlib import sha256
import json
from types import SimpleNamespace
import zipfile

import pytest
import torch

from experiments.day9_benchmark import append_record, make_config, plan_cases, read_journal
from experiments.day9_metrics import detection_metrics, diagnosis_metrics, localization_metrics, sample_metrics, summarize
from experiments.day9_performance import run_replay
from experiments.day9_results import METADATA_FILES, RAW_FILES, TABLES, compute_summary, csv_text
from experiments.day9_verify_gpu_results import DEVICE_CHECKS, verify_archive


def observation(**changes):
    return {
        "status": "completed", "detector": "v3", "architecture": "mlp", "fault": "corrupt_input",
        "severity": "severe", "seed": 11, "expected_policy": "stop", "symptom_step": 11, "stop_step": 12,
        "match_end": 14, "executed": True, "localization_status": "verified", "boundary": 12, "last_healthy": 11,
        "warning_steps": [9, 9, 10, 12], "bisection_queries": 4, "replayed_attempts": 19, "restores": 6,
        "distinct_checkpoints": 3, "investigation_seconds": 0.5, "acceptable_causes": ["input_distribution"],
        "candidate_cause": "input_distribution", "cause_support": "supported", "affected_layers": [],
        "reported_layers": [], "faulty_ids": [7, 8], "ranked_ids": [3, 7, 8],
        **changes,
    }


def test_off_window_false_stop_is_also_missed_and_early_fault_is_unexecuted():
    rows = [
        observation(),
        observation(stop_step=15),
        observation(executed=False, stop_step=5),
        observation(expected_policy="healthy", executed=False, stop_step=None, symptom_step=None, warning_steps=[]),
    ]
    result = detection_metrics(rows)
    assert [result[key] for key in ("tp", "fp", "fn", "tn")] == [1, 2, 1, 1]
    assert result["precision"] == pytest.approx(1 / 3)
    assert result["recall"] == 0.5
    assert result["f1"] == 0.4
    assert result["specificity"] == 1
    assert result["mean_latency_steps"] == 1
    assert result["unexecuted_faults"] == 1


def test_warning_events_deduplicate_and_coalesce_by_adjacent_step():
    result = detection_metrics([observation(expected_policy="warning", stop_step=None, warning_steps=[10, 11, 11, 12, 14])])
    assert result["warning_episodes"] == 2
    assert result["warning_event_tp"] == 1
    assert result["warning_event_precision"] == 0.5
    assert result["warning_event_recall"] == 1.0
    assert result["recall"] is None
    assert result["clean_false_stop_rate"] is None


def test_localization_measures_symptom_and_live_boundary_separately():
    result = localization_metrics([observation(), observation(localization_status="not_reproduced", boundary=None)])
    assert result["reproducibility_rate"] == 0.5
    assert result["exact_live_boundary_rate"] == 0.5
    assert result["exact_symptom_rate"] == 0
    assert result["mean_absolute_symptom_error_steps"] == 1
    assert result["mean_window_width_steps"] == 1
    assert result["completion_rate"] == 1


def test_diagnosis_separates_unknown_causes_abstentions_and_supported_errors():
    rows = [
        observation(),
        observation(candidate_cause=None, cause_support="unverified"),
        observation(candidate_cause="sample_outlier"),
        observation(acceptable_causes=[], candidate_cause="sample_numerical_anomaly"),
        observation(stop_step=None),
    ]
    result = diagnosis_metrics(rows)
    assert result["top1_accuracy_among_proposals"] == 0.5
    assert result["conditional_on_detected_known"] == pytest.approx(1 / 3)
    assert result["end_to_end_known"] == 0.25
    assert result["unknown_target_cases"] == 1
    assert result["coverage_on_detected"] == 0.75
    assert result["abstention_on_detected"] == 0.25
    assert result["incorrect_confident_rate"] == 0.5
    assert result["top3_accuracy"] is None


def test_sample_ranking_uses_faulty_ids_and_deduplicates_reports():
    rows = [observation(ranked_ids=[3, 3, 7, 8]), observation(ranked_ids=[])]
    groups = summarize(rows)["sample_ranking"]
    summary = next(row for row in groups if row["group"] == "detector")
    assert summary["ranking_coverage"] == 0.5
    assert summary["mrr"] == 0.5
    assert summary["hit_at_1"] == 0
    assert summary["hit_at_3"] == 1
    assert summary["precision_at_3"] == pytest.approx(2 / 3)
    assert summary["recall_at_5"] == 1
    assert sample_metrics([])["mrr"] is None


def test_held_out_plan_has_paired_seeds_and_unavailable_mode_recorded():
    config = make_config()
    cases = plan_cases(config)
    assert len({case.experiment_id for case in cases}) == len(cases)
    assert len(config["seeds"]) == 5
    assert "v4" in config["unavailable_detectors"]
    assert "v4" not in {case.detector for case in cases}
    assert set(make_config(mode="smoke")["seeds"]).isdisjoint(config["seeds"])
    assert all(set(case.detector for case in cases if case.seed == seed) == set(config["detectors"])
               for seed in config["seeds"])


def test_journal_resumes_after_an_unterminated_write(tmp_path):
    journal = tmp_path / "raw.jsonl"
    append_record(journal, {"experiment_id": "first"})
    with journal.open("ab") as stream:
        stream.write(b'{"experiment_id":')
    assert read_journal(journal) == [{"experiment_id": "first"}]
    append_record(journal, {"experiment_id": "second"})
    assert read_journal(journal) == [{"experiment_id": "first"}, {"experiment_id": "second"}]


def test_replay_methods_use_the_same_checkpoint_run_identity(tmp_path):
    config = make_config(mode="smoke", overrides={"models": ["mlp"]})
    dataset = SimpleNamespace(data=torch.zeros(16, 28, 28, dtype=torch.uint8), targets=torch.arange(16) % 10)
    class Dataset:
        data, targets = dataset.data, dataset.targets

        def __len__(self):
            return len(self.targets)

    rows = run_replay(tmp_path, config, tmp_path, dataset=Dataset())
    assert len(rows) == 3
    for row in rows:
        assert row["status"] == "completed", (
            f"Replay method failed: {row}"
        )

        assert row["boundary_correct"], (
            f"Incorrect replay boundary: {row}"
        )
    assert {row["boundary"] for row in rows} == {7}


def fixture_archive(path, *, altered=None, duplicate_trial=False):
    # Deliberately incomplete CPU fixture. It can be consistent, but never final GPU evidence.
    config = make_config(mode="smoke")
    cases = plan_cases(config)
    case = cases[0]
    raw = [{**observation(), **asdict(case), "experiment_id": case.experiment_id, "device": "cpu",
            "started_at": "start", "finished_at": "end", "executed": False, "stop_step": None,
            "symptom_step": None, "localization_status": None, "boundary": None}]
    if duplicate_trial:
        raw = raw * 2
    environment = {
        "source": {"revision": "a" * 40, "method": "git", "tracked_worktree_dirty": False},
        "requested_device": "cpu", "cpu": "CPU fixture", "python": "3.13", "versions": {"torch": "fixture"},
        "cuda_available": False, "cuda_version": None, "gpu": None,
    }
    manifest = {"schema": 1, "expected": len(cases), "expected_ids": [item.experiment_id for item in cases]}
    log = {"started_at": "start", "finished_at": "end", "dataset": config["dataset"], "attempted": len(raw),
           "missing": len(cases) - len(raw), "counts": {"completed": len(raw)}, "dataset_sha256": "b" * 64}
    device = {"device": "cpu", "verified": True, "executed_at": "end", "checks": dict.fromkeys(DEVICE_CHECKS, True)}
    summary = compute_summary(config, manifest, raw, [], [], device)
    metadata = dict(zip(METADATA_FILES, (environment, config, manifest, log, device), strict=True))
    data = {name: json.dumps(value) for name, value in metadata.items()}
    data.update({RAW_FILES[0]: "\n".join(json.dumps(row) for row in raw), RAW_FILES[1]: "", RAW_FILES[2]: ""})
    data.update({name: csv_text(summary[table]) for name, table in TABLES.items()})
    data.update({"summary.json": json.dumps(summary), "gpu_evaluation_report.md": "Fixture"})
    if altered == "metrics":
        data["detection_metrics.csv"] += "invented\n"
    hashes = {name: sha256(value.encode()).hexdigest() for name, value in data.items()}
    if altered == "checksum":
        data["summary.json"] += " "
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in data.items():
            archive.writestr(name, value)
        archive.writestr("integrity_manifest.json", json.dumps({"schema": 1, "created_at": "start", "sha256": hashes}))


def test_verifier_distinguishes_consistency_from_completion_and_gpu_execution(tmp_path):
    path = tmp_path / "fixture.zip"
    fixture_archive(path)
    checked = verify_archive(path, expect_device="cpu", source_revision="a" * 40)
    assert checked["artifact_consistency_verified"]
    assert not checked["complete"]
    assert checked["coverage"]["detection"]["recorded"] == 1
    assert not verify_archive(path)["artifact_consistency_verified"]


@pytest.mark.parametrize(("altered", "duplicates", "needle"), [
    ("checksum", False, "Integrity check failed"),
    ("metrics", False, "differs from recomputed metrics"),
    (None, True, "duplicate experiment"),
])
def test_verifier_detects_tampering_and_duplicate_ids(tmp_path, altered, duplicates, needle):
    path = tmp_path / "fixture.zip"
    fixture_archive(path, altered=altered, duplicate_trial=duplicates)
    checked = verify_archive(path, expect_device="cpu")
    assert not checked["artifact_consistency_verified"]
    assert any(needle in error for error in checked["errors"])
