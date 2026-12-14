import json
from types import SimpleNamespace

import pytest
import torch

from experiments import day10_cuda_replay as suite


@pytest.fixture(scope="module")
def baseline():
    return suite.load_baseline()


def test_reference_matches_the_frozen_cuda_roster(baseline):
    comparison = suite.compare_replay(baseline.rows, baseline, baseline.environment["gpu"]["total_memory_bytes"])
    assert comparison["complete"]
    assert comparison["matched_controls"] == 36
    assert comparison["maximum_boundary_error"] == 0
    assert len(comparison["paired_medians"]) == 9


def test_changed_boundary_and_invalid_cuda_measurement_fail_parity(baseline):
    rows = [dict(row) for row in baseline.rows]
    rows[0]["boundary"] += 1
    rows[1]["gpu_peak_allocated_bytes"] = 0
    comparison = suite.compare_replay(rows, baseline, baseline.environment["gpu"]["total_memory_bytes"])
    assert not comparison["complete"]
    assert comparison["matched_controls"] == 34
    assert comparison["maximum_boundary_error"] == 1
    assert "incorrect failure boundary" in comparison["errors"][0]
    assert "invalid replay timing" in comparison["errors"][1]


def test_duplicate_missing_and_unexpected_controls_are_not_verified(baseline):
    rows = baseline.rows[1:] + [
        dict(baseline.rows[1]), {**baseline.rows[0], "experiment_id": "unexpected"},
    ]
    comparison = suite.compare_replay(rows, baseline, baseline.environment["gpu"]["total_memory_bytes"])
    assert not comparison["complete"]
    assert comparison["coverage"]["missing_ids"] == [baseline.rows[0]["experiment_id"]]
    assert comparison["coverage"]["duplicate_ids"] == [baseline.rows[1]["experiment_id"]]
    assert comparison["coverage"]["unexpected_ids"] == ["unexpected"]


def test_cpu_runtime_is_rejected_before_creating_results(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "campaign"
    with pytest.raises(RuntimeError, match="requires a CUDA accelerator"):
        suite.run_cuda(output, tmp_path)
    assert not output.exists()


def test_mismatched_dataset_is_rejected_before_creating_results(tmp_path, baseline, monkeypatch):
    monkeypatch.setattr(suite, "configure_device", lambda device: None)
    monkeypatch.setattr("torchvision.datasets.MNIST", lambda **kwargs: SimpleNamespace(
        data=torch.zeros(2, 3, dtype=torch.uint8), targets=torch.zeros(2, dtype=torch.int64),
    ))
    output = tmp_path / "campaign"
    with pytest.raises(ValueError, match="differs from the frozen"):
        suite.run_cuda(output, tmp_path)
    assert not output.exists()


def test_artifact_verifier_recomputes_parity_and_detects_changes(tmp_path, baseline, monkeypatch):
    def write_replay(output, config, data_root, *, dataset):
        (output / "replay_raw.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in baseline.rows), encoding="utf-8",
        )

    def write_preflight(output, device):
        checks = {"device": device, "executed_at": suite.now(), "verified": True,
                  "checks": dict.fromkeys(suite.DEVICE_CHECKS, True)}
        suite.write_json(output / "cuda_verification.json", checks)
        return checks

    monkeypatch.setattr(suite, "configure_device", lambda device: None)
    monkeypatch.setattr("torchvision.datasets.MNIST", lambda **kwargs: object())
    monkeypatch.setattr(suite, "dataset_fingerprint", lambda dataset: baseline.dataset_sha256)
    monkeypatch.setattr(suite, "environment", lambda device, source: {**baseline.environment, "source": source})
    monkeypatch.setattr(suite, "verify_device", write_preflight)
    monkeypatch.setattr(suite, "run_replay", write_replay)
    output = tmp_path / "campaign"
    comparison = suite.run_cuda(output, tmp_path)
    assert comparison["complete"]
    assert suite.verify_results(output, baseline) == comparison

    metadata = suite.json_read(output / "comparison.json")
    metadata["matched_controls"] = 35
    suite.write_json(output / "comparison.json", metadata)
    with pytest.raises(ValueError, match="integrity check failed"):
        suite.verify_results(output, baseline)

    suite.write_json(output / "integrity.json", {
        name: suite._file_sha256(output / name) for name in suite.RESULT_FILES
    })
    with pytest.raises(ValueError, match="differs from the recomputed"):
        suite.verify_results(output, baseline)
