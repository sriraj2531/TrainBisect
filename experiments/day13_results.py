"""Audit the Day 12 V3 misses and plot a Day 13 campaign."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from experiments.day13_benchmark import write_csv


def audit_day12(root, output):
    files = {"cpu": root / "cpu/raw.jsonl.gz", "cuda": root / "gpu/full/raw.jsonl.gz"}
    misses = []
    for device, path in files.items():
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = [row for line in stream if (row := json.loads(line))["group"] == "detection"
                    and row["arm"] == "v3" and row["status"] == "completed"]
        for row in rows:
            start = row["injection_step"]
            if start is None or any(event["severity"] in {"critical", "error"} for event in row["events"]):
                continue
            warnings = [event for event in row["events"] if event["severity"] == "warning" and event["step"] >= start]
            kinds = {event["anomaly_type"] for event in warnings}
            if row["fault"] == "label":
                finding = "V3 target history disabled and custom loss excluded from classification telemetry"
                cause = "insufficient monitored signals"
                confidence = "confirmed by configuration"
            elif row["fault"] == "learning_rate" and "learning_rate_shift" in kinds:
                finding = "Learning-rate warning emitted without a stop"
                cause = "warning-to-stop escalation"
                confidence = "observed"
            elif row["fault"] == "vanishing_gradient" and "vanishing_gradient" in kinds:
                finding = "Low gradient persisted to the vanishing-gradient warning without a stop"
                cause = "warning-to-stop escalation"
                confidence = "observed"
            elif warnings:
                finding = "Warnings available, no critical corroboration recorded"
                cause = "escalation or insufficient corroboration"
                confidence = "candidate cause; no per-step reference trace"
            else:
                finding = "No warning during or after the injection"
                cause = "insufficient evidence to separate thresholds, duration and natural variance"
                confidence = "undetermined; no per-step reference trace"
            misses.append(dict(device=device, id=row["id"], model=row["model"], seed=row["seed"],
                               fault=row["fault"], injection_step=start, executed=row["injection_executed"],
                               last_attempt=row["attempts"], warning_types="; ".join(sorted(kinds)),
                               first_warning_delay_steps=min((event["step"] - start for event in warnings), default=None),
                               first_warning_ms=min((event["elapsed_from_injection_ms"] for event in warnings), default=None),
                               evidence=finding, cause=cause, confidence=confidence))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, misses)


def plot(directory):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    settings = {"day10": "Day 10 V3", "day12": "Day 12 V3", "runtime": "Runtime",
                "refined": "V3 refinements", "combined": "Combined"}
    rows = summary["detection"]
    chart, axis = plt.subplots(figsize=(8, 3.8), layout="constrained")
    axis.bar([settings[row["arm"]] for row in rows], [row["recall"] * 100 for row in rows], color="#266c92")
    axis.axhline(90, linestyle="--", color="#923c27", label="90% target")
    axis.set(ylim=(0, 105), ylabel="Stop recall (%)")
    axis.legend(loc="upper left")
    chart.savefig(directory / "detection.png", dpi=150)
    plt.close(chart)

    with (directory / "timings.csv").open(encoding="utf-8", newline="") as file:
        timing = [row for row in csv.DictReader(file) if row["arm"] in settings and row["group"] == "timing"]
    models = list(dict.fromkeys(row["model"] for row in timing))
    chart, axes = plt.subplots(1, len(models), figsize=(max(4.5, len(models) * 2.65), 4.3), layout="constrained")
    if len(models) == 1:
        axes = [axes]
    for axis, model in zip(axes, models, strict=True):
        values = [row for row in timing if row["model"] == model]
        centers = [float(row["median"]) for row in values]
        bounds = [[mid - float(row["min"]) for mid, row in zip(centers, values, strict=True)],
                  [float(row["max"]) - mid for mid, row in zip(centers, values, strict=True)]]
        axis.errorbar(range(len(centers)), centers, yerr=bounds, fmt="o", color="#266c92", capsize=3)
        axis.axhline(0, color="0.4", linewidth=0.7)
        axis.set_title(model)
        axis.set_xticks(range(len(centers)), [settings[row["arm"]] for row in values], rotation=50, ha="right")
    axes[0].set_ylabel("Overhead above native (%)")
    chart.savefig(directory / "overhead.png", dpi=150)
    plt.close(chart)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day12", type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.day12 and args.audit_output:
        audit_day12(args.day12, args.audit_output)
    if args.plot:
        plot(args.plot)


if __name__ == "__main__":
    main()
