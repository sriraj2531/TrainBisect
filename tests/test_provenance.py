import json

import pytest
import torch

from examples.mnist_mlp import MLPConfig, digit_detector
from experiments.data_faults import DataFault
from experiments.run_fault_evaluation import run_experiment
from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.schemas import TrainingMetrics
from trainbisect.signals import summarize_inputs, summarize_spatial_roughness


def snapshot(step, labels, ids=None):
    return TrainingMetrics("labels", step, 1, 1.0, sample_ids=ids or list(range(len(labels))), target_labels=labels)


def test_target_change_is_opt_in_bounded_and_deterministic_after_restore():
    from dataclasses import replace

    config = digit_detector("v5")
    config = replace(config, adaptive=replace(config.adaptive, target_history_size=2))
    detector = AnomalyDetector(config)
    assert detector.detect(snapshot(1, [1, 2], [10, 11])) == []
    assert detector.detect(snapshot(2, [3], [12])) == []
    saved = json.loads(json.dumps(detector.state_dict(), allow_nan=False))
    assert saved["provenance"]["targets"] == [[11, 2, 1], [12, 3, 1]]
    restored = AnomalyDetector()
    restored.load_state_dict(saved)
    observed = snapshot(3, [4, 4], [11, 12])
    reports = restored.detect(observed)
    assert reports == detector.detect(observed)
    assert reports[0].severity == "critical"
    assert reports[0].details["target_changes"]["11"] == {"previous_target": 2, "observed_target": 4, "prior_visits": 1}
    assert restored.state_dict()["provenance"]["targets"] == saved["provenance"]["targets"]
    generic = AnomalyDetector(DetectorConfig(mode="v5"))
    assert generic.detect(snapshot(1, [3])) == []
    assert generic.detect(snapshot(2, [4])) == []


def test_roughness_detects_a_spatial_change_with_unchanged_bulk_statistics():
    image = torch.zeros(8, 8)
    image[:, 4:] = 1
    alternating = (torch.arange(8)[None, :] + torch.arange(8)[:, None]) % 2
    inputs = torch.stack([image] * 6 + [alternating.float()] * 2)
    metrics = snapshot(1, [0] * 8)
    metrics.input_rows = summarize_inputs(inputs, 8)
    metrics.input_roughness = summarize_spatial_roughness(inputs, metrics.input_rows)
    assert len({row.variance for row in metrics.input_rows}) == 1
    assert len({row.rms for row in metrics.input_rows}) == 1
    assert AnomalyDetector(digit_detector("v3")).detect(metrics) == []
    anomaly, = AnomalyDetector(digit_detector("v5")).detect(metrics)
    assert anomaly.anomaly_type == "input_texture_shift"
    assert anomaly.details["sample_ids"] == [6, 7]
    assert anomaly.severity == "critical"


def test_roughness_ignores_rank_two_inputs_and_non_finite_rows():
    images = torch.zeros(3, 4, 4)
    images[0, 0, 0] = float("inf")
    assert summarize_spatial_roughness(images, summarize_inputs(images, 3)) == [None, 0.0, 0.0]
    vectors = torch.ones(3, 4)
    assert summarize_spatial_roughness(vectors, summarize_inputs(vectors, 3)) is None


def test_v5_uses_checkpoint_provenance_and_verified_diagnosis(tmp_path):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        config = MLPConfig(samples=32, batch_size=8, epochs=2, checkpoint_interval=3, detector=digit_detector("v5"))
        output = tmp_path / "label"
        outcome = run_experiment(config, output, "label", (DataFault("label", 5, count=1),), fault_seed=31)
    finally:
        torch.set_num_threads(previous)
    assert outcome["fault_in_window"]
    assert outcome["failure_window"] == [4, 5]
    assert outcome["cause_category"] == "target_label_change"
    assert outcome["sample_identification"]["top_k_hit"]
    report = json.loads((output / "diagnostic.json").read_text(encoding="utf-8"))
    assert report["investigation"]["estimated_failure_origin"] == 5
    assert report["investigation"]["cause_evidence"] == "supported"
    assert "dataset version" in " ".join(report["investigation"]["corrective_actions"])
    assert all("scheduled_step" not in anomaly["details"] for anomaly in report["anomalies"])
