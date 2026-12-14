"""Measure Day 10 replay performance against the Day 9 baseline."""

import argparse
import json
import platform
import statistics

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    TOTAL_STEPS,
    create_context,
    train_and_checkpoint,
)

from trainbisect.bisect import BisectionEngine
from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayEngine
from trainbisect.replay_probe import ReplayProbe


class ProfiledReplayEngine(ReplayEngine):
    """Measure replay operations without changing results."""

    def __init__(self, *args, **kwargs):

        self.timings = {
            "checkpoint_lookup": [],
            "context_construction": [],
            "checkpoint_restore": [],
            "restore_total": [],
            "replay_execution": [],
        }

        super().__init__(*args, **kwargs)

        original_factory = self.context_factory

        def timed_factory():

            start = perf_counter()

            try:
                return original_factory()

            finally:
                self.timings[
                    "context_construction"
                ].append(
                    perf_counter() - start
                )

        self.context_factory = timed_factory

    def _restore(self, checkpoint_step):

        start = perf_counter()

        try:
            return super()._restore(
                checkpoint_step
            )

        finally:
            self.timings["restore_total"].append(
                perf_counter() - start
            )

    def _advance(
        self,
        context,
        start_step,
        first_anomaly,
        target_step,
    ):

        start = perf_counter()

        try:
            return super()._advance(
                context,
                start_step,
                first_anomaly,
                target_step,
            )

        finally:
            self.timings[
                "replay_execution"
            ].append(
                perf_counter() - start
            )


class ProfiledCheckpointManager(CheckpointManager):
    """Measure checkpoint lookup and restoration."""

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.lookup_times = []
        self.restore_times = []

    def nearest_checkpoint(self, *args, **kwargs):

        start = perf_counter()

        try:
            return super().nearest_checkpoint(
                *args,
                **kwargs,
            )

        finally:
            self.lookup_times.append(
                perf_counter() - start
            )

    def restore(self, *args, **kwargs):

        start = perf_counter()

        try:
            return super().restore(
                *args,
                **kwargs,
            )

        finally:
            self.restore_times.append(
                perf_counter() - start
            )


def summarize(values):
    """Summarize timing samples in milliseconds."""

    if not values:

        return {
            "count": 0,
            "total_ms": 0.0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "max_ms": 0.0,
        }

    return {
        "count": len(values),
        "total_ms": sum(values) * 1000,
        "mean_ms": statistics.mean(values) * 1000,
        "median_ms": statistics.median(values) * 1000,
        "max_ms": max(values) * 1000,
    }


def profile_once(
    cache_entries: int = 0,
    cache_bytes: int = 128 * 1024 * 1024,
):
    """Execute one complete replay profiling experiment."""

    with TemporaryDirectory(
        prefix="trainbisect_day10_"
    ) as directory:

        manager = ProfiledCheckpointManager(
            checkpoint_dir=Path(directory),
            interval=CHECKPOINT_INTERVAL,
            cache_max_entries=cache_entries,
            cache_max_bytes=cache_bytes,
        )

        # Execute original training.
        observed_failure = train_and_checkpoint(
            manager
        )

        if observed_failure is None:

            raise RuntimeError(
                "Original training did not "
                "reproduce the failure."
            )

        # Clear original training measurements.
        manager.lookup_times.clear()
        manager.restore_times.clear()

        # Start the experiment with an empty cache.
        manager.clear_cache()
        manager.reset_cache_statistics()

        # Construct the replay engine.
        replay = ProfiledReplayEngine(
            checkpoint_manager=manager,
            context_factory=create_context,
        )

        probe = ReplayProbe(replay)

        engine = BisectionEngine(probe)

        # Measure bisection search.
        start = perf_counter()

        result = engine.bisect(
            low=0,
            high=TOTAL_STEPS,
        )

        search_elapsed = (
            perf_counter() - start
        )

        if (
            result.first_failing_step
            != observed_failure
        ):

            raise RuntimeError(
                "Bisection produced an "
                "incorrect boundary."
            )

        search_timings = {
            **replay.timings,

            "checkpoint_lookup": (
                manager.lookup_times
            ),

            "checkpoint_restore": (
                manager.restore_times
            ),
        }

        search_components = {
            name: summarize(values)
            for name, values
            in search_timings.items()
        }

        # Capture cache statistics before verification.
        search_cache_statistics = (
            manager.cache_statistics()
        )

        # Independent verification starts without
        # previously cached checkpoint snapshots.
        manager.clear_cache()

        # Verify the failure from checkpoint zero.
        start = perf_counter()

        anchored = replay.replay_to(
            observed_failure,
            from_initial=True,
        )

        verification_elapsed = (
            perf_counter() - start
        )

        if (
            anchored.first_anomaly
            != observed_failure
        ):

            raise RuntimeError(
                "Independent replay "
                "verification failed."
            )

        if (
            anchored.last_completed_step
            != observed_failure - 1
        ):

            raise RuntimeError(
                "Independent replay returned "
                "an invalid boundary."
            )

        return {
            "observed_failure": observed_failure,

            "first_failing_step": (
                result.first_failing_step
            ),

            "last_healthy_step": (
                result.last_healthy_step
            ),

            "boundary_error": abs(
                result.first_failing_step
                - observed_failure
            ),

            "iterations": result.iterations,

            "replay_invocations": (
                result.replay_count
            ),

            "replayed_steps": (
                result.replayed_steps
            ),

            "search_ms": (
                search_elapsed * 1000
            ),

            "verification_ms": (
                verification_elapsed * 1000
            ),

            "verification_steps": (
                anchored.replayed_steps
            ),

            "verified": True,

            "components": search_components,

            "cache": search_cache_statistics,
        }


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Profile TrainBisect replay performance"
        )
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--cache-entries",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--cache-mb",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "runs/day10/replay_baseline.json"
        ),
    )

    args = parser.parse_args()

    if args.repeats < 1 or args.warmup < 0:

        parser.error(
            "Repeats must be positive "
            "and warmup non-negative."
        )

    if (
        args.cache_entries < 0
        or args.cache_mb < 0
    ):

        parser.error(
            "Cache limits must be non-negative."
        )

    profile_options = {
        "cache_entries": args.cache_entries,

        "cache_bytes": (
            args.cache_mb * 1024 * 1024
        ),
    }

    print("\nReplay profiling configuration")

    print(
        f"Measured runs: {args.repeats}"
    )

    print(
        f"Warmup runs: {args.warmup}"
    )

    print(
        f"Cache entries: {args.cache_entries}"
    )

    print(
        f"Cache budget: {args.cache_mb} MiB"
    )

    print()

    # Execute warmup runs.
    for _ in range(args.warmup):

        profile_once(
            **profile_options
        )

    records = []

    # Execute measured runs.
    for index in range(args.repeats):

        record = profile_once(
            **profile_options
        )

        records.append(record)

        print(
            f"Run {index + 1:02d}: "
            f"search={record['search_ms']:.2f} ms, "
            f"verification="
            f"{record['verification_ms']:.2f} ms, "
            f"boundary="
            f"{record['first_failing_step']}, "
            f"verified={record['verified']}, "
            f"hits={record['cache']['hits']}, "
            f"misses={record['cache']['misses']}"
        )

    report = {

        "environment": {

            "python": (
                platform.python_version()
            ),

            "platform": (
                platform.platform()
            ),

            "torch": str(torch.__version__),

            "cuda_available": (
                torch.cuda.is_available()
            ),

            "device": "cpu",

            "torch_threads": (
                torch.get_num_threads()
            ),
        },

        "configuration": {

            "repeats": args.repeats,

            "warmup": args.warmup,

            "checkpoint_interval": (
                CHECKPOINT_INTERVAL
            ),

            "total_steps": TOTAL_STEPS,

            "cache_entries": args.cache_entries,

            "cache_mb": args.cache_mb,
        },

        "summary": {

            "median_search_ms": statistics.median(
                r["search_ms"]
                for r in records
            ),

            "median_verification_ms": (
                statistics.median(
                    r["verification_ms"]
                    for r in records
                )
            ),

            "verified_runs": sum(
                r["verified"]
                for r in records
            ),

            "maximum_boundary_error": max(
                r["boundary_error"]
                for r in records
            ),

            "total_cache_hits": sum(
                r["cache"]["hits"]
                for r in records
            ),

            "total_cache_misses": sum(
                r["cache"]["misses"]
                for r in records
            ),

            "total_cache_evictions": sum(
                r["cache"]["evictions"]
                for r in records
            ),

            "median_cache_hit_rate": (
                statistics.median(
                    r["cache"]["hit_rate"]
                    for r in records
                )
            ),

            "maximum_estimated_cache_bytes": max(
                r["cache"]["estimated_bytes"]
                for r in records
            ),
        },

        "records": records,
    }

    # Create output directory.
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save raw measurements.
    args.output.write_text(
        json.dumps(
            report,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\n========== REPLAY PROFILE =========="
    )

    print(
        json.dumps(
            report["summary"],
            indent=2,
        )
    )

    print("\nMedian component totals:")

    for name in records[0]["components"]:

        median = statistics.median(
            record["components"][name]["total_ms"]
            for record in records
        )

        print(
            f"{name:25s}: {median:.3f} ms"
        )

    print("\nCache statistics:")

    print(
        f"Total hits: "
        f"{report['summary']['total_cache_hits']}"
    )

    print(
        f"Total misses: "
        f"{report['summary']['total_cache_misses']}"
    )

    print(
        f"Total evictions: "
        f"{report['summary']['total_cache_evictions']}"
    )

    print(
        f"Median hit rate: "
        f"{report['summary']['median_cache_hit_rate']:.2%}"
    )

    print(
        f"Maximum observed retained cache bytes: "
        f"{report['summary']['maximum_estimated_cache_bytes']}"
    )

    print(
        f"\nReport saved to: {args.output}"
    )


if __name__ == "__main__":
    main()