"""Measure the Day 7 data signals on fresh calibration and held-out seeds."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import torch

from examples.mnist_mlp import write_json
from experiments.detection_study import DATASETS, Study, paired_faults, restore_config, study_summary
from experiments.fault_evaluation import ratio
from experiments.run_fault_evaluation import EXTENDED_SCENARIOS


CALIBRATION = (13, 47)
HELD_OUT = (3, 17, 29, 67, 97)
PREVIOUS = Path("docs/results/detection_calibration.json")


def calibrate(study: Study) -> dict:
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    hybrid = restore_config(previous["frozen"]["v3"])
    results = {}
    for label, score, ratio in (("conservative", 3.5, 1.35), ("balanced", 2.75, 1.30), ("sensitive", 2.0, 1.22)):
        config = replace(hybrid, mode="v5", adaptive=replace(
            hybrid.adaptive, roughness_score=score, roughness_ratio=ratio, target_history_size=4096,
        ))
        rows = study.run(label, config, CALIBRATION, ("clean", "label", "gaussian", "multiple"))
        results[label] = {"config": asdict(config), "summary": study_summary(rows)}

    def objective(label):
        scores = results[label]["summary"]["levels"]["stopping"]["steps"]
        return ((scores["precision"] or 0) >= 0.95, scores["f1"] or 0, -scores["fp"], scores["recall"] or 0)

    selected = max(results, key=objective)
    return {
        "datasets": list(study.datasets), "calibration_seeds": CALIBRATION,
        "revision_rule": "Prefer >=95% stopping precision, then higher F1, fewer false stops, then recall.",
        "candidate_results": results, "selected": selected,
        "frozen": {**previous["frozen"], "v5": results[selected]["config"]},
    }


def evaluate(study: Study, calibration: dict) -> dict:
    if set(calibration["calibration_seeds"]) & set(HELD_OUT):
        raise ValueError("Held-out seeds overlap calibration")
    modes = {}
    for name, config in calibration["frozen"].items():
        rows = study.run(name, restore_config(config), HELD_OUT, EXTENDED_SCENARIOS)
        modes[name] = {
            "summary": study_summary(rows),
            "by_dataset": {dataset: study_summary([row for row in rows if row["dataset"] == dataset])
                           for dataset in study.datasets},
            "experiments": [
                {**{key: value for key, value in row.items() if key != "evidence"}, "selected_evidence": row["evidence"][:2]}
                for row in rows
            ],
        }
        modes[name]["strict_subtype"] = strict_subtype_accuracy(modes[name]["experiments"], study.output / name)
        write_json(study.output / f"{name}.json", modes[name])
    return {"seeds": HELD_OUT, "datasets": list(study.datasets), "paired": paired_faults(modes), "modes": modes}


def strict_subtype_accuracy(rows: list[dict], directory: Path) -> dict:
    """Credit specific observed fault signatures without inferring Gaussian noise from texture."""
    signature = {
        "target_label_change": "label", "blank_input": "blank", "input_range_violation": "abnormal",
    }
    verified = 0
    correct = 0
    for row in rows:
        if not row["matches"] or row["replay_status"] != "verified":
            continue
        verified += 1
        evidence = {signature[name] for name in row["stopping_types"] if name in signature}
        if "non_finite_input" in row["stopping_types"]:
            path = directory / row["dataset"] / str(row["seed"]) / row["experiment"] / "diagnostic.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            markers = {
                value for key, value in report["metrics"]["non_finite_values"].items()
                if key.startswith("/input_rows/") and key.endswith(("/minimum", "/maximum"))
            }
            evidence.update("inf" if value in {"inf", "-inf"} else "nan" for value in markers)
        expected = {fault["kind"] for fault in row["injected_faults"]}
        correct += bool(expected) and evidence == expected
    executed = sum(bool(row["injected_steps"]) for row in rows)
    return {
        "correct": correct, "verified_matched": verified, "executed_faults": executed,
        "conditional": ratio(correct, verified), "overall": ratio(correct, executed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    if args.phase == "evaluate" and args.frozen is None:
        parser.error("Evaluation requires a frozen calibration artifact")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose a fresh output directory")
    study = Study(args.output, Path("data"), tuple(args.datasets))
    if args.phase == "calibrate":
        write_json(args.output / "calibration.json", calibrate(study))
    else:
        artifact = json.loads(args.frozen.read_text(encoding="utf-8"))
        write_json(args.output / "evaluation.json", evaluate(study, artifact))


if __name__ == "__main__":
    main()
