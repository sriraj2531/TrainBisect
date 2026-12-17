from dataclasses import replace
import json

from trainbisect import V3RefinementConfig
from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.schemas import ParameterMetrics, TrainingMetrics


def metrics(step, *, gradient=1.0, loss=2.0, **kwargs):
    return TrainingMetrics("phase3", step, 1, loss, {"weight": ParameterMetrics(1, gradient)}, **kwargs)


def stops(detector, snapshot):
    return {report.anomaly_type for report in detector.detect(snapshot) if report.severity in {"error", "critical"}}


def warm(detector):
    for step in range(1, 7):
        assert not stops(detector, metrics(step, learning_rates=[0.1]))


def test_refinement_collapse_state_roundtrip_and_frozen_default():
    default = AnomalyDetector(DetectorConfig(mode="v3"))
    config = DetectorConfig(mode="v3", v3_refinement=V3RefinementConfig())
    detector = AnomalyDetector(config)
    for current in (default, detector):
        warm(current)
        assert not stops(current, metrics(7, gradient=1e-10))
    state = json.loads(json.dumps(detector.state_dict(), allow_nan=False))
    restored = AnomalyDetector(config)
    restored.load_state_dict(state)
    for current in (detector, restored):
        assert "vanishing_gradient" in stops(current, metrics(8, gradient=1e-10))
    assert not stops(default, metrics(8, gradient=1e-10))


def test_refinement_requires_warm_complete_updates():
    detector = AnomalyDetector(DetectorConfig(mode="v3", v3_refinement=V3RefinementConfig()))
    for step in (1, 2):
        assert not stops(detector, metrics(step, gradient=1e-10))
    detector = AnomalyDetector(detector.config)
    warm(detector)
    for step, fields in enumerate(({}, {"amp_skipped": True}, {}, {"optimizer_update_boundary": False}, {},
                                   {"amp_overflow_pending": True}, {}, {}), 7):
        detected = stops(detector, metrics(step, gradient=1e-10, **fields))
        assert ("vanishing_gradient" in detected) == (step == 14)


def test_refined_shock_and_rate_contract():
    config = DetectorConfig(mode="v3", v3_refinement=V3RefinementConfig(max_learning_rate_jump=8))
    detector = AnomalyDetector(config)
    warm(detector)
    assert not stops(detector, metrics(7, learning_rates=[0.2]))
    assert "learning_rate_shift" in stops(detector, metrics(8, learning_rates=[2.0]))
    detector = AnomalyDetector(config)
    warm(detector)
    assert "corroborated_training_shift" in stops(detector, metrics(7, gradient=3.5, loss=8.5))
    detector = AnomalyDetector(replace(config, v3_refinement=V3RefinementConfig()))
    warm(detector)
    assert not stops(detector, metrics(7, learning_rates=[2.0]))


def test_declared_lr_multiplier_can_be_below_ordinary_warning_threshold():
    config = DetectorConfig(mode="v3", v3_refinement=V3RefinementConfig(max_learning_rate_jump=1.5))
    detector = AnomalyDetector(config)
    warm(detector)
    assert "learning_rate_shift" in stops(detector, metrics(7, learning_rates=[0.16]))


def test_stable_target_contract_is_opt_in_and_bounded():
    config = DetectorConfig(mode="v3")
    config = replace(config, adaptive=replace(config.adaptive, target_history_size=2))
    for enabled in (False, True):
        detector = AnomalyDetector(replace(config, v3_refinement=V3RefinementConfig() if enabled else None))
        assert not stops(detector, metrics(1, sample_ids=[11, 12], target_labels=[0, 1]))
        assert not stops(detector, metrics(2, sample_ids=[13], target_labels=[2]))
        assert not stops(detector, metrics(3, sample_ids=[11], target_labels=[1]))
        assert bool(stops(detector, metrics(4, sample_ids=[13], target_labels=[3]))) == enabled
