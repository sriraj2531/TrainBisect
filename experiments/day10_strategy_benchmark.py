"""Compare verified replay localization strategies."""

import argparse
import json
import statistics

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter

import psutil

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayEngine, is_failure
from trainbisect.replay_fidelity import self_test_replay

from trainbisect.replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
    localize_verified,
)


def profile_strategy(
    strategy,
    cache_entries=4,
    restore_ms=8.0,
    step_ms=1.0,
):
    """Measure one verified localization experiment."""

    with TemporaryDirectory(
        prefix="trainbisect_strategy_"
    ) as directory:

        manager = CheckpointManager(
            checkpoint_dir=Path(directory),
            interval=CHECKPOINT_INTERVAL,
            cache_max_entries=cache_entries,
        )

        observed_failure = train_and_checkpoint(
            manager
        )

        if observed_failure is None:
            raise RuntimeError(
                "Original failure was not reproduced."
            )

        manager.clear_cache()
        manager.reset_cache_statistics()

        replay = ReplayEngine(
            checkpoint_manager=manager,
            context_factory=create_context,
        )

        cost_model = ReplayCostModel(
            restore_ms=restore_ms,
            step_ms=step_ms,
        )

        process = psutil.Process()
        baseline_rss = peak_rss = process.memory_info().rss
        stopped = Event()

        def measure_memory():
            nonlocal peak_rss
            while not stopped.wait(0.002):
                peak_rss = max(peak_rss, process.memory_info().rss)

        sampler = Thread(target=measure_memory)
        sampler.start()
        start = perf_counter()
        try:
            result = localize_verified(
                replay,
                observed_failure,
                checkpoint_interval=CHECKPOINT_INTERVAL,
                cost_model=cost_model,
                strategy=strategy,
            )
        finally:
            elapsed_ms = (perf_counter() - start) * 1000
            stopped.set()
            sampler.join()
        peak_rss = max(peak_rss, process.memory_info().rss)

        if not result.verified:
            raise RuntimeError(
                f"Verification failed: {result.note}"
            )

        boundary_error = abs(
            result.localization.first_failing_step
            - observed_failure
        )
        cache_stats = manager.cache_statistics()
        fidelity = self_test_replay(
            manager, create_context, observed_failure, failure_policy=is_failure,
            max_replayed_steps=2 * observed_failure,
        )

        return {
            "requested_strategy": strategy,

            "selected_strategy": (
                result.decision.selected.value
            ),

            "elapsed_ms": elapsed_ms,

            "verified": result.verified,

            "first_failing_step": (
                result.localization.first_failing_step
            ),

            "boundary_error": boundary_error,

            "restorations": result.restorations,

            "replayed_steps": result.replayed_steps,
            "replay_invocations": result.localization.replay_count,
            "baseline_rss_bytes": baseline_rss,
            "sampled_peak_rss_bytes": peak_rss,
            "checkpoint_storage_bytes": manager.storage_statistics()["bytes"],
            "fidelity": asdict(fidelity),

            "decision": asdict(result.decision),

            "cache": cache_stats,
        }


def summarize(records):

    return {
        "median_elapsed_ms": statistics.median(
            record["elapsed_ms"]
            for record in records
        ),

        "median_restorations": statistics.median(
            record["restorations"]
            for record in records
        ),

        "median_replayed_steps": statistics.median(
            record["replayed_steps"]
            for record in records
        ),
        "median_replay_invocations": statistics.median(record["replay_invocations"] for record in records),
        "max_sampled_peak_rss_bytes": max(record["sampled_peak_rss_bytes"] for record in records),
        "max_sampled_rss_growth_bytes": max(
            record["sampled_peak_rss_bytes"] - record["baseline_rss_bytes"] for record in records
        ),
        "median_checkpoint_storage_bytes": statistics.median(record["checkpoint_storage_bytes"] for record in records),
        "fidelity_verified_runs": sum(record["fidelity"]["status"] == "verified" for record in records),

        "verified_runs": sum(
            record["verified"]
            for record in records
        ),

        "maximum_boundary_error": max(
            record["boundary_error"]
            for record in records
        ),

        "selected_strategies": sorted({
            record["selected_strategy"]
            for record in records
        }),
    }


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark replay strategies"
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
            "runs/day10/strategy_comparison.json"
        ),
    )

    args = parser.parse_args()

    if args.repeats < 1 or args.warmup < 0:
        parser.error("Invalid repeat or warmup count")

    if args.cache_entries < 0:
        parser.error("Invalid cache capacity")

    try:
        ReplayCostModel(
            args.restore_ms,
            args.step_ms,
        )
    except ValueError as error:
        parser.error(str(error))

    strategies = [
        ReplayStrategy.BINARY.value,
        ReplayStrategy.SEQUENTIAL.value,
        ReplayStrategy.AUTO.value,
    ]

    options = {
        "cache_entries": args.cache_entries,
        "restore_ms": args.restore_ms,
        "step_ms": args.step_ms,
    }

    records = {
        strategy: []
        for strategy in strategies
    }

    # Warm up all strategies.
    for _ in range(args.warmup):
        for strategy in strategies:
            profile_strategy(
                strategy,
                **options,
            )

    # Rotate execution order to reduce ordering bias.
    for index in range(args.repeats):

        offset = index % len(strategies)

        order = (
            strategies[offset:]
            + strategies[:offset]
        )

        for strategy in order:

            record = profile_strategy(
                strategy,
                **options,
            )

            records[strategy].append(record)

            print(
                f"Run {index + 1:02d} | "
                f"{strategy:10s} | "
                f"{record['elapsed_ms']:.2f} ms | "
                f"restores={record['restorations']} | "
                f"steps={record['replayed_steps']} | "
                f"verified={record['verified']}"
            )

    summary = {
        strategy: summarize(values)
        for strategy, values in records.items()
    }

    binary_ms = summary[
        "binary"
    ]["median_elapsed_ms"]

    for strategy in strategies:

        elapsed = summary[
            strategy
        ]["median_elapsed_ms"]

        summary[strategy][
            "latency_reduction_percent"
        ] = (
            100 * (1 - elapsed / binary_ms)
            if binary_ms > 0
            else 0.0
        )

    report = {
        "configuration": {
            "repeats": args.repeats,
            "warmup": args.warmup,
            **options,
        },

        "summary": summary,
        "records": records,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(
        "\n========== STRATEGY COMPARISON =========="
    )

    print(
        json.dumps(summary, indent=2)
    )

    print(
        f"\nReport saved to: {args.output}"
    )


if __name__ == "__main__":
    main()
