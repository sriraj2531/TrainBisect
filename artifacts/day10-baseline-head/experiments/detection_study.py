"""Calibrate detector settings, then score a disjoint paired CPU fault matrix."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median, pstdev

import torch

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, digit_detector, load_digits, write_json
from experiments.data_faults import DataFault
from experiments.fault_evaluation import DetectionCounts, match_incidents, ratio, summarize
from experiments.run_fault_evaluation import EXTENDED_SCENARIOS, STOP_ON, run_experiment
from trainbisect.adaptive import AdaptiveConfig
from trainbisect.anomaly_detector import DetectorConfig


CALIBRATION_SEEDS = (7, 53)
HELD_OUT_SEEDS = (11, 23, 37, 59, 83)
DATASETS = ("synthetic", "mnist")
SLOTS = ((9, "mild"), (18, "moderate"), (25, "severe"), (30, "moderate"), (34, "severe"))
CALIBRATION_SCENARIOS = ("clean", "label", "gaussian", "blank", "abnormal")
ACCEPTED_FAMILIES = {
    "label": {"label_or_difficult_sample", "target_label_change"},
    "gaussian": {"input_distribution"},
    "blank": {"input_distribution"},
    "abnormal": {"input_distribution"},
    "multiple": {"input_distribution", "label_or_difficult_sample", "target_label_change"},
    "nan": {"input_numerical_anomaly", "sample_numerical_anomaly"},
    "inf": {"input_numerical_anomaly", "sample_numerical_anomaly"},
}


def study_faults(scenario: str, step: int, level: str) -> tuple[DataFault, ...]:
    if scenario == "clean":
        return ()
    if scenario in {"nan", "inf"}:
        return (DataFault(scenario, step, count=1),)
    count = {"mild": 2, "moderate": 4, "severe": 6}[level]
    severity = {
        "gaussian": {"mild": 0.20, "moderate": 0.75, "severe": 1.10}[level],
        "abnormal": {"mild": 0.10, "moderate": 8.0, "severe": 16.0}[level],
    }
    kinds = ("label", "gaussian") if scenario == "multiple" else (scenario,)
    return tuple(DataFault(kind, step, count=count, severity=severity.get(kind)) for kind in kinds)


def fault_rates(runs: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in runs:
        if row["scheduled_steps"]:
            groups[row[key]].append(row)
    return {
        name: {
            "planned": len(rows), "executed": (executed := sum(bool(row["injected_steps"]) for row in rows)),
            "detected": (hits := sum(bool(row["matches"]) for row in rows)),
            "rate": ratio(hits, executed),
        }
        for name, rows in sorted(groups.items())
    }


def study_summary(runs: list[dict], *, max_delay: int = 2) -> dict:
    base = summarize(runs)
    executed = [row for row in runs if row["injected_steps"]]
    clean = [row for row in runs if not row["scheduled_steps"]]
    diagnosed = [row for row in runs if row["sample_identification"] is not None]
    categories = sum(row["cause_category"] in ACCEPTED_FAMILIES[row["experiment"]] for row in diagnosed)
    top_one = sum(
        bool(set(row["sample_identification"]["ranked_suspicious_ids"][:1])
             & set(row["sample_identification"]["affected_sample_ids"]))
        for row in diagnosed
    )
    top_three = sum(bool(row["sample_identification"]["top_k_hit"]) for row in diagnosed)
    top_five = sum(
        bool(set(row["sample_identification"]["ranked_suspicious_ids"][:5])
             & set(row["sample_identification"]["affected_sample_ids"]))
        for row in diagnosed
    )
    success = sum(row["status"] == "pass" for row in executed)
    diagnosis_times = [row["diagnosis_seconds"] for row in runs if row["diagnosis_seconds"] is not None]

    level = {}
    for name, step_key, counts_key in (
        ("stopping", "alert_steps", "detection"), ("warning", "warning_steps", "warning_alerts"),
        ("critical", "critical_steps", "critical_alerts"), ("any", "all_alert_steps", "all_alerts"),
    ):
        counts = DetectionCounts(**{key: sum(row[counts_key][key] for row in runs) for key in ("tp", "fp", "tn", "fn")})
        pairs = sum(len(match_incidents(row["injected_steps"], row[step_key], max_delay)) for row in runs)
        actual = sum(len(row["injected_steps"]) for row in runs)
        alarms = sum(len(row[step_key]) for row in runs)
        level[name] = {
            "steps": {**counts.to_dict(), "false_positive_rate": ratio(counts.fp, counts.fp + counts.tn)},
            "events": {
                "tp": pairs, "fp": alarms - pairs, "fn": actual - pairs,
                "precision": ratio(pairs, alarms), "recall": ratio(pairs, actual),
                "f1": ratio(2 * pairs, actual + alarms),
            },
        }

    by_seed = []
    for seed in sorted({row["seed"] for row in runs}):
        trials = [row for row in executed if row["seed"] == seed]
        hits = sum(bool(row["matches"]) for row in trials)
        by_seed.append({"seed": seed, "executed": len(trials), "detected": hits, "recall": ratio(hits, len(trials))})
    recalls = [row["recall"] for row in by_seed if row["recall"] is not None]
    clean_alerts = sum(len(row["alert_steps"]) for row in clean)
    return {
        **base,
        "levels": level,
        "runs": len(runs),
        "executed_fault_runs": len(executed),
        "unreached_fault_runs": sum(bool(row["scheduled_steps"]) and not row["injected_steps"] for row in runs),
        "clean_runs": len(clean),
        "clean_premature_stops": sum(bool(row["alert_steps"]) for row in clean),
        "clean_informational_warning_count": sum(row["warning_total"] for row in clean),
        "clean_false_alarms_per_run": ratio(clean_alerts, len(clean)),
        "clean_stopping_false_positive_rate": ratio(clean_alerts, sum(row["attempted_steps"] for row in clean)),
        "median_clean_run_seconds": median(row["run_seconds"] for row in clean) if clean else None,
        "median_diagnosis_seconds": median(diagnosis_times) if diagnosis_times else None,
        "fault_family_accuracy_conditional": ratio(categories, len(diagnosed)),
        "fault_family_accuracy_overall": ratio(categories, len(executed)),
        "top_1_accuracy_conditional": ratio(top_one, len(diagnosed)),
        "top_3_accuracy_conditional": ratio(top_three, len(diagnosed)),
        "top_5_accuracy_conditional": ratio(top_five, len(diagnosed)),
        "top_1_accuracy_overall": ratio(top_one, len(executed)),
        "top_3_accuracy_overall": ratio(top_three, len(executed)),
        "top_5_accuracy_overall": ratio(top_five, len(executed)),
        "end_to_end_success_rate": ratio(success, len(executed)),
        "detection_by_fault": fault_rates(runs, "experiment"),
        "detection_by_severity": fault_rates(runs, "severity"),
        "by_seed": by_seed,
        "seed_recall_sd": pstdev(recalls) if len(recalls) > 1 else None,
    }


class Study:
    def __init__(self, output: Path, data_dir: Path, datasets: tuple[str, ...]):
        self.output, self.data_dir, self.datasets = output, data_dir, datasets
        self.plans: dict[tuple[str, int], MLPBatchPlan] = {}

    def run(self, label: str, config, seeds: tuple[int, ...], scenarios: tuple[str, ...]) -> list[dict]:
        results = []
        for dataset in self.datasets:
            for index, seed in enumerate(seeds):
                training = MLPConfig(dataset=dataset, seed=seed, detector=config)
                key = (dataset, seed)
                if key not in self.plans:
                    self.plans[key] = MLPBatchPlan(training, *load_digits(training, self.data_dir))
                for number, scenario in enumerate(scenarios):
                    step, level = SLOTS[(index + number) % len(SLOTS)]
                    if seeds == CALIBRATION_SEEDS and scenario == "label":
                        step = 30 + index * 4
                    if scenario in {"nan", "inf"}:
                        level = "one_pixel"
                    elif scenario == "clean":
                        level = "clean"
                    output = self.output / label / dataset / str(seed) / scenario
                    row = run_experiment(
                        training, output, scenario, study_faults(scenario, step, level),
                        fault_seed=10_000 + seed, data_dir=self.data_dir, batch_plan=self.plans[key],
                    )
                    results.append({
                        **row, "severity": level, "position": "early" if step <= 12 else "middle" if step <= 24 else "late",
                    })
        print(f"{label}: {len(results)} runs", flush=True)
        return results


def calibrate(study: Study) -> dict:
    v2, v3 = digit_detector("v2"), digit_detector("v3")
    candidates = {}
    selection = {}

    def measure(label, config):
        rows = study.run(label, config, CALIBRATION_SEEDS, CALIBRATION_SCENARIOS)
        summary = study_summary(rows)
        candidates[label] = {"config": asdict(config), "summary": summary}
        return summary

    def score(summary):
        counts = summary["levels"]["stopping"]["steps"]
        return ((counts["precision"] or 0) >= 0.95, counts["f1"] or 0, -counts["fp"], counts["recall"] or 0)

    adaptives = {
        method: replace(v2, adaptive=replace(v2.adaptive, method=method)) for method in ("robust", "zscore", "ema")
    }
    selected = max(adaptives, key=lambda method: score(measure(f"v2-{method}", adaptives[method])))
    selection["v2"] = f"v2-{selected}"
    v3 = replace(v3, adaptive=replace(v3.adaptive, method=selected))
    hybrids = {
        "conservative": v3,
        "balanced": replace(v3, adaptive=replace(v3.adaptive, sample_confidence=0.50, mature_loss=1.35)),
        "sensitive": replace(v3, adaptive=replace(
            v3.adaptive, sample_confidence=0.45, mature_loss=1.75, input_shift_score=3.5, input_ratio=1.4,
        )),
    }
    selected_hybrid = max(hybrids, key=lambda name: score(measure(f"v3-{name}", hybrids[name])))
    selection["v3"] = f"v3-{selected_hybrid}"
    chosen = hybrids[selected_hybrid]
    measure("input-only", replace(chosen, adaptive=replace(chosen.adaptive, sample_loss_monitoring=False)))
    measure("sample-only", replace(chosen, adaptive=replace(chosen.adaptive, input_monitoring=False)))
    return {
        "calibration_seeds": list(CALIBRATION_SEEDS), "datasets": list(study.datasets),
        "scenarios": list(CALIBRATION_SCENARIOS),
        "criterion": "Prefer precision >= 0.95, then F1, fewer false alarms, and recall. Ties retain declaration order.",
        "candidates": candidates, "selected": selection,
        "frozen": {"v1": asdict(digit_detector("v1")), "v2": asdict(adaptives[selected]), "v3": asdict(chosen)},
    }


def restore_config(values: dict) -> DetectorConfig:
    return DetectorConfig(**{**values, "adaptive": AdaptiveConfig(**values["adaptive"])})


def paired_faults(modes: dict) -> dict:
    """Compare only faults that were actually injected in every mode."""
    by_mode = {
        mode: {
            (row["dataset"], row["seed"], row["experiment"]): row
            for row in results["experiments"] if row["injected_steps"]
        }
        for mode, results in modes.items()
    }
    common = set.intersection(*(set(rows) for rows in by_mode.values()))
    return {
        "executed_in_all_modes": len(common),
        "by_mode": {
            mode: {"detected": (hits := sum(bool(rows[key]["matches"]) for key in common)),
                   "recall": ratio(hits, len(common))}
            for mode, rows in by_mode.items()
        },
    }


def held_out(study: Study, frozen: dict) -> dict:
    if set(HELD_OUT_SEEDS) & set(frozen["calibration_seeds"]):
        raise ValueError("Calibration and held-out seeds overlap")
    data = {}
    for label, values in frozen["frozen"].items():
        config = restore_config(values)
        rows = study.run(label, config, HELD_OUT_SEEDS, EXTENDED_SCENARIOS)
        data[label] = {
            "config": asdict(config), "summary": study_summary(rows),
            "by_dataset": {
                name: study_summary([row for row in rows if row["dataset"] == name]) for name in study.datasets
            },
            "experiments": rows,
        }
        write_json(study.output / f"{label}.json", data[label])
    return {
        "held_out_seeds": list(HELD_OUT_SEEDS), "datasets": list(study.datasets), "slots": SLOTS,
        "legacy_promoted_warnings": list(STOP_ON), "dataset_samples": 192, "batch_size": 16,
        "epochs": 3, "checkpoint_interval": 8, "learning_rate": 0.001,
        "fault_seed": "10000 + training seed", "device": "cpu", "torch_version": torch.__version__,
        "modes": data, "paired_faults": paired_faults(data),
    }


def historical_mnist(study: Study, frozen: dict) -> dict:
    """Recheck the known premature-stop scenario outside the held-out matrix."""
    result = {}
    for label, values in frozen["frozen"].items():
        config = MLPConfig(dataset="mnist", samples=128, epochs=2, detector=restore_config(values))
        result[label] = run_experiment(
            config, study.output / label, "nan", (DataFault("nan", 12, count=1),),
            fault_seed=73, data_dir=study.data_dir,
        )
    return {"historical_probe_seed": 42, "planned_step": 12, "modes": result}


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate", "historical"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    if args.phase != "calibrate" and args.frozen is None:
        parser.error("evaluate and historical require a calibration artifact via --frozen")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("the output directory must be fresh")
    study = Study(args.output, args.data_dir, tuple(args.datasets))
    if args.phase == "calibrate":
        write_json(args.output / "calibration.json", calibrate(study))
    else:
        frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
        report = held_out(study, frozen) if args.phase == "evaluate" else historical_mnist(study, frozen)
        write_json(args.output / "evaluation.json", report)


if __name__ == "__main__":
    main()
