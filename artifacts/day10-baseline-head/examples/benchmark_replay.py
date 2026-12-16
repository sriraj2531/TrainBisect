"""Benchmark checkpoint-based failure localization."""

import json

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from examples.bisection_demo import (
    create_context,
    train_and_checkpoint,
)

from trainbisect.bisect import BisectionEngine
from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayEngine
from trainbisect.replay_probe import ReplayProbe


@dataclass
class BenchmarkResult:
    checkpoint_interval: int
    checkpoint_count: int
    checkpoint_bytes: int
    first_failing_step: int
    bisection_iterations: int
    replay_count: int
    replayed_steps: int
    linear_replayed_steps: int
    localization_seconds: float
    linear_seconds: float

    @property
    def replay_reduction_percent(self) -> float:
        return 100 * (
            1 - self.replayed_steps
            / self.linear_replayed_steps
        )

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "replay_reduction_percent":
                self.replay_reduction_percent,
        }


def benchmark_interval(
    checkpoint_interval: int,
    total_steps: int = 100,
    failure_step: int = 73,
) -> BenchmarkResult:

    if not 1 <= failure_step <= total_steps:
        raise ValueError("Invalid failure step")

    with TemporaryDirectory() as directory:

        manager = CheckpointManager(
            checkpoint_dir=Path(directory),
            interval=checkpoint_interval,
        )

        observed_failure = train_and_checkpoint(
            checkpoint_manager=manager,
            total_steps=total_steps,
            failure_step=failure_step,
        )

        replay = ReplayEngine(
            checkpoint_manager=manager,
            context_factory=lambda: create_context(
                failure_step
            ),
        )

        # Baseline: sequential replay from step zero.
        start = perf_counter()

        linear = replay.replay_to(
            total_steps,
            from_initial=True,
        )

        linear_seconds = perf_counter() - start

        # Optimized checkpoint-based localization.
        engine = BisectionEngine(
            ReplayProbe(replay)
        )

        start = perf_counter()

        localized = engine.bisect(
            low=0,
            high=total_steps,
        )

        localization_seconds = (
            perf_counter() - start
        )

        if not (
            observed_failure
            == linear.first_anomaly
            == localized.first_failing_step
            == failure_step
        ):
            raise RuntimeError(
                "Benchmark localization mismatch"
            )

        checkpoints = list(
            Path(directory).glob("checkpoint_*.pt")
        )

        checkpoint_bytes = sum(
            path.stat().st_size
            for path in checkpoints
        )

        return BenchmarkResult(
            checkpoint_interval=checkpoint_interval,
            checkpoint_count=len(checkpoints),
            checkpoint_bytes=checkpoint_bytes,
            first_failing_step=(
                localized.first_failing_step
            ),
            bisection_iterations=localized.iterations,
            replay_count=localized.replay_count,
            replayed_steps=localized.replayed_steps,
            linear_replayed_steps=linear.replayed_steps,
            localization_seconds=localization_seconds,
            linear_seconds=linear_seconds,
        )


def run_benchmark(
    intervals=(5, 10, 25, 50, 100),
) -> list[BenchmarkResult]:

    return [
        benchmark_interval(interval)
        for interval in intervals
    ]


def main():

    results = run_benchmark()

    print("\n========== REPLAY BENCHMARK ==========")

    print(
        f"{'Interval':>8}"
        f"{'Files':>8}"
        f"{'Replay':>9}"
        f"{'Linear':>9}"
        f"{'Reduction':>12}"
        f"{'Time(s)':>12}"
    )

    for result in results:

        print(
            f"{result.checkpoint_interval:>8}"
            f"{result.checkpoint_count:>8}"
            f"{result.replayed_steps:>9}"
            f"{result.linear_replayed_steps:>9}"
            f"{result.replay_reduction_percent:>11.2f}%"
            f"{result.localization_seconds:>12.4f}"
        )

    output = Path("runs/benchmark.json")

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            [result.to_dict() for result in results],
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"\nBenchmark saved to: {output}")


if __name__ == "__main__":
    main()