"""Recompute Phase 2 campaign coverage and localization scores from raw records."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median


CLASSIFIER_LAYERS = {
    "mlp": "0.5",
    "cnn": "0.6",
    "resnet18": "0.fc",
    "resnet50": "0.fc",
    "transformer": "0.classifier",
}


def score_localization(row):
    diagnostic = row.get("diagnostic") or {}
    boundary = diagnostic.get("localization", {}).get("first_failing_step")
    injected = row.get("injection_step")
    verification = diagnostic.get("localization_status")
    root = diagnostic.get("root_cause") or {}
    # The output-gradient injection contaminates the classifier's gradients.
    # Its insertion site is a separate, parameter-free probe module.
    expected_layer = CLASSIFIER_LAYERS[row["model"]] if row["fault"] == "inf_gradient" else None
    reported_layers = [layer["layer_name"] for layer in root.get("problematic_layers", ())]
    samples = [sample["sample_id"] for sample in root.get("ranked_samples", ())]
    expected_samples = set(row.get("injected_sample_ids", ()))
    causes = set(row.get("expected_causes", ()))
    classified = {anomaly["anomaly_type"] for anomaly in diagnostic.get("anomalies", ())}
    performance = diagnostic.get("replay_performance", {})
    exact = verification == "verified" and injected is not None and boundary == injected
    return {
        "id": row["id"],
        "model": row["model"],
        "arm": row["arm"],
        "fault": row["fault"],
        "status": verification or ("no_stop" if row["status"] == "completed" else row["status"]),
        "expected_step": injected,
        "reported_step": boundary,
        "exact_step": exact,
        "step_error": abs(boundary - injected) if verification == "verified" and boundary is not None else None,
        "expected_affected_layer": expected_layer,
        "reported_layers": "|".join(reported_layers),
        "affected_layer_hit": expected_layer in reported_layers if expected_layer is not None and root else None,
        "expected_samples": "|".join(map(str, sorted(expected_samples))),
        "reported_samples": "|".join(map(str, samples)),
        "sample_top1_hit": bool(set(samples[:1]) & expected_samples) if expected_samples and samples else None,
        "sample_top3_hit": bool(set(samples[:3]) & expected_samples) if expected_samples and samples else None,
        "anomaly_category_match": bool(classified & causes) if classified and causes else None,
        "replay_ms": performance.get("localization_duration_ms"),
        "replayed_steps": performance.get("replayed_steps"),
        "checkpoint_loads": performance.get("checkpoint_restorations"),
    }


def analyze(campaign: Path) -> dict:
    manifest = json.loads((campaign / "manifest.json").read_text(encoding="utf-8"))
    expected = {job["id"]: job for job in manifest["jobs"]}
    if len(expected) != len(manifest["jobs"]) or len(expected) != manifest["expected_count"]:
        raise ValueError("The experiment manifest contains duplicate or inconsistent jobs")
    with (campaign / "raw.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    identifiers = Counter(row["id"] for row in rows)
    if set(identifiers) != set(expected) or any(count != 1 for count in identifiers.values()):
        raise ValueError("The raw campaign does not match the experiment manifest")
    for row in rows:
        if any(row.get(key) != value for key, value in expected[row["id"]].items()):
            raise ValueError(f"Raw trial fields differ from the manifest for {row['id']}")
        if row["status"] not in {"completed", "skipped", "error"}:
            raise ValueError(f"Unrecognized trial status for {row['id']}")

    replay = [score_localization(row) for row in rows if row["group"] == "replay"]
    with (campaign / "diagnosis.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(replay[0]))
        writer.writeheader()
        writer.writerows(replay)
    groups = {}
    for strategy in ("binary", "sequential", "auto"):
        arms = [row for row in replay if row["arm"] == strategy]
        values = {key: [row[key] for row in arms if row[key] is not None]
                  for key in ("step_error", "replay_ms", "replayed_steps", "checkpoint_loads")}
        groups[strategy] = {
            "trials": len(arms), "exact_step": sum(row["exact_step"] for row in arms),
            "localization_status": Counter(row["status"] for row in arms),
            **{f"{key}_median": median(measurements) if measurements else None for key, measurements in values.items()},
        }
    errors = [row["step_error"] for row in replay if row["step_error"] is not None]
    scores = {
        "revision": manifest["revision"], "baseline": manifest["baseline"], "recorded": len(rows),
        "campaign_status": Counter(row["status"] for row in rows), "replay_trials": len(replay),
        "verified_exact_step": sum(row["exact_step"] for row in replay),
        "verified_mean_absolute_error": mean(errors) if errors else None, "by_strategy": groups,
    }
    for key in ("affected_layer_hit", "sample_top1_hit", "sample_top3_hit", "anomaly_category_match"):
        measured = [row[key] for row in replay if row[key] is not None]
        scores[key] = {"hits": sum(measured), "scored": len(measured)}
    (campaign / "diagnosis_summary.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.campaign), indent=2))


if __name__ == "__main__":
    main()
