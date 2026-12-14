"""Tests for end-to-end diagnostic benchmarking."""

import csv
import json

import pytest

from experiments.day10_diagnostic_benchmark import (
    STRATEGIES,
    cache_hit_rate,
    compare_strategies,
    evidence_digest,
    export_results,
    percentile,
    percentage_reduction,
    profile_diagnostic,
    rotated_strategies,
    run_benchmark,
    summarize,
    summarize_strategy,
)


@pytest.fixture(scope="module")
def records():

    return {
        strategy: profile_diagnostic(strategy)
        for strategy in STRATEGIES
    }


def test_percentile_minimum():

    assert percentile([1, 2, 3], 0) == 1


def test_percentile_maximum():

    assert percentile([1, 2, 3], 100) == 3


def test_percentile_median():

    assert percentile([1, 2, 3], 50) == 2


def test_percentile_interpolation():

    assert percentile(
        [10, 20],
        95,
    ) == pytest.approx(19.5)


def test_percentile_single_value():

    assert percentile([7], 99) == 7


def test_empty_percentile():

    with pytest.raises(ValueError):

        percentile([], 95)


@pytest.mark.parametrize(
    "percentage",
    [-1, 101],
)
def test_invalid_percentile(percentage):

    with pytest.raises(ValueError):

        percentile([1, 2], percentage)


def test_summary_statistics():

    result = summarize([10, 20, 30])

    assert result["count"] == 3
    assert result["mean"] == 20
    assert result["median"] == 20
    assert result["minimum"] == 10
    assert result["maximum"] == 30


def test_empty_summary():

    with pytest.raises(ValueError):

        summarize([])


def test_single_value_standard_deviation():

    assert (
        summarize([10])["standard_deviation"]
        == 0
    )


def test_percentage_reduction():

    assert percentage_reduction(
        100,
        40,
    ) == pytest.approx(60)


def test_negative_reduction():

    assert percentage_reduction(
        100,
        120,
    ) == pytest.approx(-20)


def test_zero_reference():

    assert percentage_reduction(0, 10) is None


def test_cache_hit_rate():

    assert cache_hit_rate(
        3,
        1,
    ) == pytest.approx(0.75)


def test_empty_cache_hit_rate():

    assert cache_hit_rate(0, 0) == 0


def test_unavailable_cache_hit_rate():

    assert cache_hit_rate(None, 1) is None


def test_stable_evidence_digest():

    first = {
        "a": 1,
        "b": 2,
    }

    second = {
        "b": 2,
        "a": 1,
    }

    assert (
        evidence_digest(first)
        == evidence_digest(second)
    )


def test_changed_evidence_digest():

    assert evidence_digest(
        {"step": 73}
    ) != evidence_digest(
        {"step": 74}
    )


def test_strategy_rotation():

    assert rotated_strategies(0) == (
        "binary",
        "sequential",
        "auto",
    )

    assert rotated_strategies(1) == (
        "sequential",
        "auto",
        "binary",
    )

    assert rotated_strategies(2) == (
        "auto",
        "binary",
        "sequential",
    )


@pytest.mark.parametrize(
    "strategy",
    STRATEGIES,
)
def test_verified_boundary(records, strategy):

    record = records[strategy]

    assert record["verified"]

    assert record["first_failing_step"] == 73

    assert record["last_healthy_step"] == 72

    assert record["boundary_error"] == 0


@pytest.mark.parametrize(
    "strategy",
    STRATEGIES,
)
def test_diagnostic_timing(records, strategy):

    record = records[strategy]

    assert record["total_diagnostic_ms"] >= 0

    assert record["localization_ms"] >= 0

    assert (
        record["total_diagnostic_ms"]
        >= record["localization_ms"]
    )

    assert record["non_localization_ms"] >= 0


def test_diagnostic_parity(records):

    digests = {
        record["diagnostic_digest"]
        for record in records.values()
    }

    assert len(digests) == 1


def test_diagnosis_completed(records):

    assert all(
        record["diagnosis_status"] == "completed"
        for record in records.values()
    )


def test_sequential_restoration_reduction(records):

    assert (
        records["sequential"]["checkpoint_restorations"]
        < records["binary"]["checkpoint_restorations"]
    )


def test_sequential_step_reduction(records):

    assert (
        records["sequential"]["replayed_steps"]
        < records["binary"]["replayed_steps"]
    )


def test_auto_strategy_selection(records):

    assert (
        records["auto"]["selected_strategy"]
        == "sequential"
    )


def test_auto_operation_parity(records):

    for field in (
        "checkpoint_restorations",
        "replayed_steps",
    ):

        assert (
            records["auto"][field]
            == records["sequential"][field]
        )


def test_strategy_summary(records):

    summary = summarize_strategy([
        records["binary"]
    ])

    assert summary["runs"] == 1

    assert summary["verified_runs"] == 1

    assert summary["verification_rate"] == 1

    assert summary["maximum_boundary_error"] == 0


def test_strategy_comparisons(records):

    summaries = {
        strategy: summarize_strategy([
            records[strategy]
        ])
        for strategy in STRATEGIES
    }

    comparisons = compare_strategies(
        summaries
    )

    assert (
        comparisons["sequential"][
            "checkpoint_restorations_reduction_pct"
        ] > 0
    )


def test_export_results(tmp_path, records):

    results = {
        "records": list(records.values())
    }

    json_path, csv_path = export_results(
        results,
        tmp_path / "benchmark.json",
    )

    assert json_path.is_file()
    assert csv_path.is_file()

    payload = json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    )

    assert len(payload["records"]) == 3

    with csv_path.open(
        encoding="utf-8",
        newline="",
    ) as handle:

        rows = list(csv.DictReader(handle))

    assert len(rows) == 3

    assert "diagnostic_digest" in rows[0]

    assert "diagnostic_evidence" not in rows[0]


def test_benchmark_smoke():

    results = run_benchmark(
        repeats=1,
        warmup=0,
    )

    correctness = results["correctness"]

    assert correctness["total_runs"] == 3

    assert correctness["verified_runs"] == 3

    assert correctness["all_verified"]

    assert correctness["diagnostic_parity"]

    assert correctness["all_diagnoses_completed"]


@pytest.mark.parametrize(
    "options",
    [
        {"repeats": 0},
        {"warmup": -1},
        {"cache_entries": -1},
        {"cache_bytes": -1},
    ],
)
def test_invalid_benchmark_configuration(options):

    with pytest.raises(ValueError):

        run_benchmark(**options)