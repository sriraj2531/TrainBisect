import json

from experiments.day7_study import CALIBRATION, HELD_OUT, strict_subtype_accuracy


def test_strict_subtype_scoring_uses_numeric_input_evidence_and_keeps_gaussian_uncertain(tmp_path):
    assert set(HELD_OUT).isdisjoint(CALIBRATION)
    assert len(HELD_OUT) == 5
    directory = tmp_path / "synthetic" / "97" / "inf"
    directory.mkdir(parents=True)
    (directory / "diagnostic.json").write_text(json.dumps({
        "metrics": {"non_finite_values": {"/loss": "nan", "/input_rows/0/maximum": "inf"}},
    }), encoding="utf-8")
    common = {"matches": [{"injected_step": 12}], "replay_status": "verified", "dataset": "synthetic",
              "seed": 97, "injected_steps": [12]}
    rows = [
        {**common, "experiment": "inf", "stopping_types": ["non_finite_input"], "injected_faults": [{"kind": "inf"}]},
        {**common, "experiment": "gaussian", "stopping_types": ["input_texture_shift"], "injected_faults": [{"kind": "gaussian"}]},
        {**common, "experiment": "label", "matches": [], "stopping_types": [], "injected_faults": [{"kind": "label"}]},
    ]
    assert strict_subtype_accuracy(rows, tmp_path) == {
        "correct": 1, "verified_matched": 2, "executed_faults": 3, "conditional": 0.5, "overall": 1 / 3,
    }
