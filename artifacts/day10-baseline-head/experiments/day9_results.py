"""Export actual Day 9 records, tables, figures, and a checksummed result bundle."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import zipfile

from experiments.day9_benchmark import json_read, now, read_records, write_json
from experiments.day9_metrics import assessment, summarize
from experiments.day9_performance import aggregate_performance, pending_ids


RAW_FILES = ("raw_results.jsonl", "performance_raw.jsonl", "replay_raw.jsonl")
METADATA_FILES = ("environment.json", "benchmark_config.json", "experiment_manifest.json",
                  "execution_log.json", "cuda_verification.json")
TABLES = {"detection_metrics.csv": "detection", "localization_metrics.csv": "localization",
          "diagnosis_metrics.csv": "diagnosis", "sample_ranking_metrics.csv": "sample_ranking",
          "performance_metrics.csv": "performance", "replay_efficiency.csv": "replay"}
VERSION = 1


def summarize_replay(records):
    groups = defaultdict(list)
    for row in records:
        if row["status"] == "completed":
            groups[row["architecture"], row["method"]].append(row)
    fields = ("wall_seconds", "queries", "replayed_attempts", "checkpoint_restores", "distinct_checkpoints",
              "rss_after_bytes", "gpu_peak_allocated_bytes")
    return [
        {"architecture": arch, "method": method, "cases": len(rows),
         "correct": sum(row["boundary_correct"] for row in rows),
         **{field: median([row[field] for row in rows if row[field] is not None])
            if any(row[field] is not None for row in rows) else None for field in fields}}
        for (arch, method), rows in sorted(groups.items())
    ]


def coverage(rows, expected_ids):
    counts = Counter(row["status"] for row in rows)
    expected, actual = set(expected_ids), {row["experiment_id"] for row in rows}
    return {
        "expected": len(expected), "recorded": len(rows), "completed": counts["completed"],
        "errors": counts["error"], "skipped": counts["skipped"], "missing_ids": sorted(expected - actual),
        "unexpected_ids": sorted(actual - expected), "duplicate_ids": sorted(
            key for key, count in Counter(row["experiment_id"] for row in rows).items() if count > 1
        ),
    }


def compute_summary(config, manifest, trials, timed, replay, device_check):
    planned = pending_ids(config)
    counts = {"detection": coverage(trials, manifest["expected_ids"]),
              "performance": coverage(timed, planned["performance"]), "replay": coverage(replay, planned["replay"])}
    replay_correct = all(row.get("boundary_correct") for row in replay if row["status"] == "completed")
    return {
        "schema": VERSION, "device": config["device"], "mode": config["mode"], "coverage": counts,
        **summarize(trials), "performance": aggregate_performance(timed), "replay": summarize_replay(replay),
        "device_verification_passed": device_check["verified"],
        "complete": (device_check["verified"] and replay_correct and all(
            item["expected"] == item["completed"] and not item["unexpected_ids"] and not item["duplicate_ids"]
            for item in counts.values()
        )),
    }


def csv_text(rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    if not keys:
        return ""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()})
    return stream.getvalue()


def charts(directory, summary, raw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "figure.dpi": 140, "axes.axisbelow": True})
    palette = ["#2166ac", "#d6604d", "#4393c3", "#5c7c3f", "#724da1"]
    device = summary["device"].upper()

    def grouped(filename, labels, series, title, ylabel, *, bounded=False):
        if not labels or not any(value is not None for values in series.values() for value in values):
            return
        figure, axis = plt.subplots(figsize=(max(6, min(15, len(labels) * 0.8 + 2)), 3.8), layout="constrained")
        coords = np.arange(len(labels))
        width = 0.8 / len(series)
        for index, (name, values) in enumerate(series.items()):
            axis.bar(coords + (index - (len(series) - 1) / 2) * width,
                     [float("nan") if value is None else value for value in values], width,
                     label=name, color=palette[index % len(palette)])
        axis.set_xticks(coords, labels, rotation=32 if len(labels) > 4 else 0, ha="right" if len(labels) > 4 else "center")
        figure.suptitle(f"Day 9 {device} · {title}")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.24)
        if bounded:
            axis.set_ylim(0, 1.03)
        if len(series) > 1:
            axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=min(4, len(series)), frameon=False)
        figure.savefig(directory / f"{filename}.png", dpi=200)
        plt.close(figure)

    def distribution(filename, values, title, xlabel):
        if not values:
            return
        fig, axis = plt.subplots(figsize=(6, 3.4), layout="constrained")
        bins = np.arange(min(values) - 0.5, max(values) + 1.5)
        axis.hist(values, bins=bins, color=palette[0], edgecolor="white")
        axis.set_title(f"Day 9 {device} · {title}")
        axis.set_xlabel(xlabel)
        axis.set_ylabel("Verified runs" if filename == "localization_error" else "Matched stops")
        fig.savefig(directory / f"{filename}.png", dpi=200)
        plt.close(fig)

    detection = [row for row in summary["detection"] if row["group"] == "detector"]
    modes = [row["detector"] for row in detection]
    grouped("precision_recall_f1", modes, {metric: [row[metric] for row in detection]
            for metric in ("precision", "recall", "f1")}, "Stopping-event precision, recall, and F1", "Fraction", bounded=True)
    grouped("clean_false_stops", modes, {"False stops": [row["clean_false_stop_rate"] for row in detection]},
            "Healthy-run false stops", "Fraction of healthy runs", bounded=True)
    for key, filename, title in (("architecture", "architecture_recall", "Recall across architectures"),
                                 ("fault", "fault_recall", "Recall by fault type")):
        relevant = {(row[key], row["detector"]): row["recall"] for row in summary["detection"]
                    if row["group"] == f"detector/{key}" and row["recall"] is not None}
        labels = sorted({label for label, _ in relevant})
        grouped(filename, [name.replace("_", " ") for name in labels],
                {mode: [relevant.get((label, mode)) for label in labels] for mode in modes}, title, "Recall", bounded=True)
    matched = [row for row in raw if row["status"] == "completed" and assessment(row)["matched"]]
    distribution("detection_latency", [row["stop_step"] - row["symptom_step"] for row in matched],
                 "Stopping latency", "Steps after the first measured symptom")
    distribution("localization_error", [abs(row["boundary"] - row["symptom_step"]) for row in matched
                 if row["boundary"] is not None], "Localization error", "Absolute error (training steps)")
    diagnosis = [row for row in summary["diagnosis"] if row["group"] == "detector"]
    grouped("diagnosis_accuracy", modes, {label: [row[key] for row in diagnosis] for label, key in
            (("Conditional success", "conditional_on_detected_known"), ("End-to-end success", "end_to_end_known"))},
            "Strict underlying-cause diagnosis", "Fraction", bounded=True)
    rankings = [row for row in summary["sample_ranking"] if row["group"] == "detector"]
    grouped("sample_ranking", modes, {metric: [row[key] for row in rankings] for metric, key in
            (("Hit@1", "hit_at_1"), ("Hit@3", "hit_at_3"), ("Hit@5", "hit_at_5"), ("Coverage", "ranking_coverage"))},
            "Faulty sample ranking", "Fraction", bounded=True)
    performance = {(row["architecture"], row["mode"]): row for row in summary["performance"]}
    models = sorted({arch for arch, _ in performance})
    grouped("runtime_overhead", models, {mode: [performance.get((arch, mode), {}).get("paired_overhead_percent")
            for arch in models] for mode in ("monitor", "v3", "v5")}, "Paired training overhead", "Change vs. PyTorch (%)")
    replay = {(row["architecture"], row["method"]): row["wall_seconds"] for row in summary["replay"]}
    grouped("replay_efficiency", sorted({arch for arch, _ in replay}),
            {mode: [replay.get((arch, mode)) for arch in sorted({arch for arch, _ in replay})]
             for mode in ("sequential", "bisection", "bisection_verified")},
            "Replay search and verification", "Median wall time (seconds)")
    if summary["device"] == "cuda":
        grouped("gpu_peak_memory", models, {mode: [
            (performance.get((arch, mode), {}).get("gpu_peak_allocated_bytes") or 0) / 2**20
            if (arch, mode) in performance else None for arch in models
        ] for mode in ("pytorch", "monitor", "v3", "v5")}, "Peak GPU allocated memory", "MiB")


def export_results(output, archive):
    output, archive = Path(output), Path(archive)
    config = json_read(output / "benchmark_config.json")
    manifest = json_read(output / "experiment_manifest.json")
    verification = json_read(output / "cuda_verification.json")
    for filename in RAW_FILES:
        (output / filename).touch(exist_ok=True)
    raw, timed, replay = (read_records(output / filename) for filename in RAW_FILES)
    summary = compute_summary(config, manifest, raw, timed, replay, verification)
    write_json(output / "summary.json", summary)
    for filename, table in TABLES.items():
        (output / filename).write_text(csv_text(summary[table]), encoding="utf-8", newline="")
    charts(output / "figures", summary, raw)
    overview = [
        f"# TrainBisect Day 9 {config['device'].upper()} results", "",
        f"Mode **{config['mode']}**. Device verification **{verification['verified']}**.",
        f"Campaign complete **{summary['complete']}**.", "",
        "| Area | Expected | Completed | Errors | Skipped | Missing |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in summary["coverage"].items():
        overview.append(f"| {name} | {row['expected']} | {row['completed']} | {row['errors']} | "
                        f"{row['skipped']} | {len(row['missing_ids'])} |")
    overview.extend(["", "The JSONL files contain experimental observations. The CSV files present the derived metrics.",
                     "A verified stopping symptom can follow its underlying cause.", ""])
    (output / "gpu_evaluation_report.md").write_text("\n".join(overview), encoding="utf-8")
    files = [output / name for name in (*RAW_FILES, *METADATA_FILES, *TABLES,
                                       "summary.json", "gpu_evaluation_report.md")]
    files += sorted((output / "figures").glob("*.png"))
    integrity = {path.relative_to(output).as_posix(): sha256(path.read_bytes()).hexdigest() for path in files}
    write_json(output / "integrity_manifest.json", {"schema": VERSION, "created_at": now(), "sha256": integrity})
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path in files + [output / "integrity_manifest.json"]:
            package.write(path, path.relative_to(output).as_posix())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    summary = export_results(args.output, args.archive)
    print(json.dumps(summary["coverage"], indent=2))
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
