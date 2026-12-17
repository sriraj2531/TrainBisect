"""Export plots directly from Phase 2 result tables."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def plot_results(summary, output):
    rows = [row for row in summary["detection"] if row["level"] == "stop" and row["runs"]]
    if rows:
        figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
        positions = list(range(len(rows)))
        axis.bar([number - 0.16 for number in positions], [row["precision"] or 0 for row in rows], 0.32,
                 label="Precision")
        axis.bar([number + 0.16 for number in positions], [row["recall"] or 0 for row in rows], 0.32,
                 label="Recall")
        axis.set(xticks=positions, xticklabels=[row["detector"].upper() for row in rows], ylim=(0, 1.04),
                 ylabel="Fraction", title="Stop-level detection on held-out synthetic runs")
        axis.legend()
        figure.savefig(output / "detection.png", dpi=160)
        plt.close(figure)

    timings = [row for row in summary["timings"] if row["arm"] in {"v7", "day12", "frozen_day10"}
               and row["overhead_pct_median"] is not None]
    if timings:
        figure, axis = plt.subplots(figsize=(8, max(3, len(timings) * 0.32)), layout="constrained")
        axis.barh([f"{row['model']} / {row['arm']}" for row in timings],
                  [row["overhead_pct_median"] for row in timings])
        axis.invert_yaxis()
        axis.set(xlabel="Median paired end-to-end overhead (%)", title="Healthy training overhead")
        figure.savefig(output / "overhead.png", dpi=160)
        plt.close(figure)
