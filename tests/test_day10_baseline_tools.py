from copy import deepcopy

import pytest

from experiments.day10_baseline import aggregate_trials, summarize_steps
from experiments.day10_differential import differences


def test_step_latency_uses_pooled_nearest_rank_p95():
    seconds = [0.001, 0.002, 0.003, 0.004]
    summary = summarize_steps(seconds)
    assert summary["mean_step_ms"] == 2.5
    assert summary["median_step_ms"] == 2.5
    assert summary["stdev_step_ms"] == pytest.approx(1.11803399)
    assert summary["p95_step_ms"] == 4


def test_overhead_pairs_repetitions_instead_of_dividing_aggregate_times():
    basic = {
        "architecture": "mlp", "step_seconds": [1], "samples_per_second": 1,
        "checkpoint_seconds": 0, "process_lifetime_peak_rss_bytes": 1,
        "peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None,
    }
    trials = [dict(basic, mode=mode, rep=rep, total_seconds=total)
              for mode, rep, total in [("pytorch", 0, 1), ("pytorch", 1, 4),
                                       ("frozen_v3", 0, 2), ("frozen_v3", 1, 6)]]
    baseline = next(row for row in aggregate_trials(trials) if row["mode"] == "frozen_v3")
    assert baseline["paired_overhead_percent"] == 75.0
    assert baseline["peak_gpu_allocated_bytes"] is None


def test_diff_tolerance_applies_to_observations_only():
    frozen = {"environment": {"device": "cpu"}, "fixtures": {
        "healthy": {"dtype": "float32", "observations": {"norm": 1.0, "has_nan": False},
                    "decisions": [False], "state": {"weight": 1.0}},
    }}
    candidate = deepcopy(frozen)
    candidate["fixtures"]["healthy"]["observations"]["norm"] += 5e-7
    assert differences(frozen, candidate) == []
    candidate["fixtures"]["healthy"]["observations"]["has_nan"] = True
    candidate["fixtures"]["healthy"]["state"]["weight"] += 5e-7
    issues = differences(frozen, candidate)
    assert [issue.split(":")[0] for issue in issues] == [
        "healthy/observations/has_nan", "healthy/state/weight",
    ]


def test_diff_rejects_a_different_runtime():
    frozen = {"environment": {"device": "cpu"}}
    candidate = {"environment": {"device": "cuda"}}
    assert differences(frozen, candidate)[0].startswith("environment differs")
