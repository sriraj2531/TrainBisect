"""Benchmark complete TrainBisect diagnostic investigations."""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import tempfile

from pathlib import Path
from time import perf_counter

import torch

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    FAILURE_STEP,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager
from trainbisect.debugger import diagnose_stop
from trainbisect.instrumented_replay import (
    InstrumentedReplayEngine,
)

from trainbisect.replay_strategy import (
    ReplayStrategy,
    ReplayCostModel,
)


STRATEGIES = (
    "binary",
    "sequential",
    "auto",
)


def percentile(values, percentage):
    """Calculate a linearly interpolated percentile."""

    if not values:
        raise ValueError("Values cannot be empty")

    if not 0 <= percentage <= 100:
        raise ValueError("Invalid percentile")

    ordered = sorted(values)

    position = (
        len(ordered) - 1
    ) * percentage / 100

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (
            ordered[upper] - ordered[lower]
        )
    )


def summarize(values):
    """Summarize a collection of numeric measurements."""

    if not values:
        raise ValueError("Values cannot be empty")

    return {
        "count": len(values),
        "minimum": min(values),
        "maximum": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "standard_deviation": (
            statistics.stdev(values)
            if len(values) > 1
            else 0.0
        ),
    }


def diagnostic_evidence(report):
    """Extract deterministic diagnostic evidence.

    Exclude execution timing, strategy-specific operation
    counts and generated run identifiers.
    """

    payload = report.to_dict()

    root_cause = payload.get("root_cause")

    if root_cause is not None:

        root_cause = {
            key: value
            for key, value in root_cause.items()
            if key != "run_id"
        }

    metrics = {
        key: value
        for key, value in payload["metrics"].items()
        if key != "run_id"
    }

    anomalies = [
        {
            key: value
            for key, value in anomaly.items()
            if key != "run_id"
        }
        for anomaly in payload["anomalies"]
    ]

    return {
        "metrics": metrics,
        "anomalies": anomalies,

        "localization_status": (
            report.localization_status
        ),

        "diagnosis_status": (
            report.diagnosis_status
        ),

        "failure_found": (
            report.localization.failure_found
        ),

        "first_failing_step": (
            report.localization.first_failing_step
        ),

        "last_healthy_step": (
            report.localization.last_healthy_step
        ),

        "root_cause": root_cause,
    }


def evidence_digest(evidence):
    """Generate a stable fingerprint of diagnostic evidence."""

    encoded = json.dumps(
        evidence,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def cache_hit_rate(hits, misses):

    if hits is None or misses is None:
        return None

    total = hits + misses

    if total == 0:
        return 0.0

    return hits / total


def profile_diagnostic(
    strategy,
    *,
    cache_entries=4,
    cache_bytes=128 * 1024 * 1024,
    restore_ms=8.0,
    step_ms=1.0,
):
    """Execute one isolated diagnostic investigation."""

    strategy = ReplayStrategy(strategy)

    with tempfile.TemporaryDirectory(
        prefix="trainbisect-diagnostic-"
    ) as temporary:

        manager = CheckpointManager(
            Path(temporary) / "checkpoints",
            interval=CHECKPOINT_INTERVAL,
            cache_max_entries=cache_entries,
            cache_max_bytes=cache_bytes,
        )

        observed_failure = train_and_checkpoint(
            manager
        )

        if observed_failure != FAILURE_STEP:

            raise RuntimeError(
                "Original training failure did not "
                "match the expected failure step"
            )

        replay = InstrumentedReplayEngine(
            manager,
            create_context,
        )

        # Construct the recorded failure observation
        # outside the measured investigation.
        with replay.prepare_step(
            FAILURE_STEP
        ) as prepared:

            observed = prepared.evaluate()

        manager.clear_cache()
        manager.reset_cache_statistics()

        started = perf_counter()

        report = diagnose_stop(
            replay,
            observed,
            replay_strategy=strategy,
            replay_cost_model=ReplayCostModel(
                restore_ms=restore_ms,
                step_ms=step_ms,
            ),
            checkpoint_interval=CHECKPOINT_INTERVAL,
        )

        total_ms = (
            perf_counter() - started
        ) * 1000.0

        performance = report.replay_performance

        if performance is None:

            raise RuntimeError(
                "Replay performance metadata is missing"
            )

        localization_ms = (
            performance.localization_duration_ms
        )

        if localization_ms is None:

            raise RuntimeError(
                "Localization duration is unavailable"
            )

        first_failure = (
            report.localization.first_failing_step
        )

        last_healthy = (
            report.localization.last_healthy_step
        )

        boundary_error = (
            abs(first_failure - observed_failure)
            if first_failure is not None
            else None
        )

        verified = (
            report.localization_status == "verified"
            and report.localization.failure_found
            and performance.verified
            and performance.anchored_verification_completed
            and first_failure == observed_failure
            and last_healthy == observed_failure - 1
        )

        evidence = diagnostic_evidence(report)

        return {
            "requested_strategy": strategy.value,

            "selected_strategy": (
                performance.selected_strategy
            ),

            "selection_reason": (
                performance.selection_reason
            ),

            "observed_failure": observed_failure,

            "first_failing_step": first_failure,

            "last_healthy_step": last_healthy,

            "boundary_error": boundary_error,

            "verified": verified,

            "localization_status": (
                report.localization_status
            ),

            "diagnosis_status": (
                report.diagnosis_status
            ),

            "total_diagnostic_ms": total_ms,

            "localization_ms": localization_ms,

            "non_localization_ms": (
                total_ms - localization_ms
            ),

            "checkpoint_restorations": (
                performance.checkpoint_restorations
            ),

            "replayed_steps": (
                performance.replayed_steps
            ),

            "cache_hits": performance.cache_hits,

            "cache_misses": performance.cache_misses,

            "cache_evictions": (
                performance.cache_evictions
            ),

            "cache_hit_rate": cache_hit_rate(
                performance.cache_hits,
                performance.cache_misses,
            ),

            "estimated_binary_cost_ms": (
                performance.estimated_binary_cost_ms
            ),

            "estimated_sequential_cost_ms": (
                performance.estimated_sequential_cost_ms
            ),

            "diagnostic_digest": (
                evidence_digest(evidence)
            ),

            "diagnostic_evidence": evidence,
        }


def summarize_strategy(records):

    if not records:
        raise ValueError("No benchmark records")

    verified = [
        record
        for record in records
        if record["verified"]
    ]

    errors = [
        record["boundary_error"]
        for record in records
        if record["boundary_error"] is not None
    ]

    digests = {
        record["diagnostic_digest"]
        for record in records
    }

    summary = {
        "runs": len(records),

        "verified_runs": len(verified),

        "verification_rate": (
            len(verified) / len(records)
        ),

        "maximum_boundary_error": (
            max(errors) if errors else None
        ),

        "completed_diagnoses": sum(
            record["diagnosis_status"] == "completed"
            for record in records
        ),

        "unique_diagnostic_digests": len(digests),
    }

    fields = (
        "total_diagnostic_ms",
        "localization_ms",
        "non_localization_ms",
        "checkpoint_restorations",
        "replayed_steps",
        "cache_hits",
        "cache_misses",
        "cache_evictions",
        "cache_hit_rate",
    )

    for field in fields:

        values = [
            record[field]
            for record in records
            if record[field] is not None
        ]

        summary[field] = (
            summarize(values)
            if values
            else None
        )

    return summary


def percentage_reduction(reference, candidate):

    if reference <= 0:
        return None

    return (
        (reference - candidate)
        / reference
        * 100.0
    )


def compare_strategies(summaries):

    baseline = summaries["binary"]

    comparisons = {}

    for strategy in ("sequential", "auto"):

        candidate = summaries[strategy]

        comparison = {}

        for field in (
            "total_diagnostic_ms",
            "localization_ms",
            "checkpoint_restorations",
            "replayed_steps",
        ):

            reference_values = baseline[field]
            candidate_values = candidate[field]

            comparison[field + "_reduction_pct"] = (
                percentage_reduction(
                    reference_values["median"],
                    candidate_values["median"],
                )
                if reference_values is not None
                and candidate_values is not None
                else None
            )

        comparisons[strategy] = comparison

    return comparisons


def rotated_strategies(index):

    offset = index % len(STRATEGIES)

    return (
        STRATEGIES[offset:]
        + STRATEGIES[:offset]
    )


def run_benchmark(
    *,
    repeats=20,
    warmup=3,
    cache_entries=4,
    cache_bytes=128 * 1024 * 1024,
    restore_ms=8.0,
    step_ms=1.0,
):

    if repeats < 1:
        raise ValueError("Repeats must be positive")

    if warmup < 0:
        raise ValueError("Warmup cannot be negative")

    if cache_entries < 0 or cache_bytes < 0:
        raise ValueError("Invalid cache configuration")

    options = {
        "cache_entries": cache_entries,
        "cache_bytes": cache_bytes,
        "restore_ms": restore_ms,
        "step_ms": step_ms,
    }

    for index in range(warmup):

        for strategy in rotated_strategies(index):

            profile_diagnostic(
                strategy,
                **options,
            )

    records = []

    for index in range(repeats):

        for strategy in rotated_strategies(
            index + warmup
        ):

            record = profile_diagnostic(
                strategy,
                **options,
            )

            record["run_index"] = index + 1

            records.append(record)

            print(
                f"[{index + 1:02d}/{repeats:02d}] "
                f"{strategy:10s} "
                f"total={record['total_diagnostic_ms']:.2f} ms "
                f"localization={record['localization_ms']:.2f} ms "
                f"verified={record['verified']}"
            )

    summaries = {
        strategy: summarize_strategy([
            record
            for record in records
            if record["requested_strategy"] == strategy
        ])
        for strategy in STRATEGIES
    }

    digests = {
        record["diagnostic_digest"]
        for record in records
    }

    return {
        "schema_version": 1,

        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "torch_threads": torch.get_num_threads(),
            "device": "cpu",
        },

        "configuration": {
            "repeats": repeats,
            "warmup": warmup,
            "failure_step": FAILURE_STEP,
            "checkpoint_interval": CHECKPOINT_INTERVAL,
            **options,
        },

        "correctness": {
            "total_runs": len(records),

            "verified_runs": sum(
                record["verified"]
                for record in records
            ),

            "all_verified": all(
                record["verified"]
                for record in records
            ),

            "diagnostic_parity": len(digests) == 1,

            "unique_diagnostic_digests": len(digests),

            "all_diagnoses_completed": all(
                record["diagnosis_status"] == "completed"
                for record in records
            ),
        },

        "summaries": summaries,

        "comparisons": compare_strategies(
            summaries
        ),

        "records": records,
    }


def export_results(results, output):

    output = Path(output)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            results,
            indent=2,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )

    csv_path = output.with_suffix(".csv")

    records = results["records"]

    fields = [
        key
        for key in records[0]
        if key != "diagnostic_evidence"
    ]

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(records)

    return output, csv_path


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark complete TrainBisect "
            "diagnostic investigations"
        )
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--cache-entries",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--cache-mb",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--restore-ms",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--step-ms",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "runs/day10/diagnostic_comparison.json"
        ),
    )

    args = parser.parse_args()

    results = run_benchmark(
        repeats=args.repeats,
        warmup=args.warmup,
        cache_entries=args.cache_entries,
        cache_bytes=args.cache_mb * 1024 * 1024,
        restore_ms=args.restore_ms,
        step_ms=args.step_ms,
    )

    json_path, csv_path = export_results(
        results,
        args.output,
    )

    print("\n========== CORRECTNESS ==========")

    print(json.dumps(
        results["correctness"],
        indent=2,
    ))

    print("\n========== COMPARISONS ==========")

    print(json.dumps(
        results["comparisons"],
        indent=2,
    ))

    print(f"\nJSON: {json_path}")
    print(f"CSV:  {csv_path}")

    correctness = results["correctness"]

    if not (
        correctness["all_verified"]
        and correctness["diagnostic_parity"]
        and correctness["all_diagnoses_completed"]
    ):

        raise SystemExit(
            "Diagnostic correctness gate failed. "
            "Inspect the exported results."
        )


if __name__ == "__main__":
    main()