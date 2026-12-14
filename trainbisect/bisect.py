
from dataclasses import dataclass, field
from collections.abc import Callable


@dataclass
class BisectionResult:
    """Result of a training failure localization operation."""

    failure_found: bool
    first_failing_step: int | None = None
    last_healthy_step: int | None = None
    iterations: int = 0
    replay_count: int = 0
    replayed_steps: int = 0


@dataclass(frozen=True)
class ProbeResult:
    """Result of probing a training interval."""

    failure_found: bool
    replayed_steps: int = 0
    restored_step: int | None = field(default=None, compare=False)

    def __post_init__(self):
        if type(self.failure_found) is not bool:
            raise TypeError("Failure status must be a boolean")

        if type(self.replayed_steps) is not int:
            raise TypeError("Replayed steps must be an integer")

        if self.replayed_steps < 0:
            raise ValueError("Replayed steps cannot be negative")


class BisectionEngine:
    """Find a candidate on a failure-by-step predicate.

    A checkpoint-assisted probe can miss events before its checkpoint.
    Publish boundaries through independent replay verification.
    """

    def __init__(
        self,
        probe: Callable[[int], bool | ProbeResult],
    ):
        if not callable(probe):
            raise TypeError("Probe must be callable")

        self.probe = probe

    def _run_probe(self, step: int) -> ProbeResult:
        """Normalize boolean and structured probe results."""

        result = self.probe(step)

        if isinstance(result, bool):
            return ProbeResult(failure_found=result)

        if isinstance(result, ProbeResult):
            return result

        raise TypeError("Invalid probe result")

    def bisect(
        self,
        low: int,
        high: int,
    ) -> BisectionResult:
        """Find the first failing step in the interval (low, high]."""

        if type(low) is not int or type(high) is not int:
            raise TypeError("Bisection bounds must be integers")

        if low < 0 or high <= low:
            raise ValueError("Invalid bisection bounds")

        iterations = 0
        replay_count = 0
        replayed_steps = 0

        def run_probe(step: int) -> bool:
            nonlocal replay_count, replayed_steps

            result = self._run_probe(step)

            replay_count += 1
            replayed_steps += result.replayed_steps

            return result.failure_found

        # The lower boundary must be healthy.
        if run_probe(low):
            raise ValueError("Lower boundary must be healthy")

        # Check whether any failure exists in the interval.
        if not run_probe(high):
            return BisectionResult(
                failure_found=False,
                last_healthy_step=high,
                iterations=iterations,
                replay_count=replay_count,
                replayed_steps=replayed_steps,
            )

        # Binary search for the earliest failing step.
        while high - low > 1:
            mid = (low + high) // 2

            iterations += 1

            if run_probe(mid):
                high = mid
            else:
                low = mid

        return BisectionResult(
            failure_found=True,
            first_failing_step=high,
            last_healthy_step=low,
            iterations=iterations,
            replay_count=replay_count,
            replayed_steps=replayed_steps,
        )
