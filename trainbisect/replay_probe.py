
from typing import Protocol

from .bisect import ProbeResult
from .contracts import ReplayResult


class ReplayProvider(Protocol):
    """Interface required from a replay engine."""

    def replay_to(
        self,
        target_step: int,
    ) -> ReplayResult:
        ...


class ReplayProbe:
    """Adapt replay results for the bisection engine."""

    def __init__(
        self,
        replay_engine: ReplayProvider,
    ):
        self.replay_engine = replay_engine

    def __call__(
        self,
        target_step: int,
    ) -> ProbeResult:

        if type(target_step) is not int:
            raise TypeError("Target step must be an integer")

        if target_step < 0:
            raise ValueError("Target step cannot be negative")

        result = self.replay_engine.replay_to(target_step)

        self._validate_result(result, target_step)

        return ProbeResult(
            failure_found=result.failed,
            replayed_steps=result.replayed_steps,
            restored_step=target_step - result.replayed_steps if not result.failed else None,
        )

    @staticmethod
    def _validate_result(
        result: ReplayResult,
        target_step: int,
    ) -> None:

        if not isinstance(result, ReplayResult):
            raise TypeError("Invalid replay result")

        for value in (
            result.requested_step,
            result.last_completed_step,
            result.replayed_steps,
        ):
            if type(value) is not int:
                raise TypeError("Replay step fields must be integers")

        if result.requested_step != target_step:
            raise ValueError(
                "Replay target does not match requested step"
            )

        if not 0 <= result.last_completed_step <= target_step:
            raise ValueError("Invalid last completed step")

        if not 0 <= result.replayed_steps <= target_step:
            raise ValueError("Invalid replayed steps")

        if result.first_anomaly is not None:

            if type(result.first_anomaly) is not int:
                raise TypeError("Anomaly step must be an integer")

            if not 1 <= result.first_anomaly <= target_step:
                raise ValueError("Invalid first anomaly step")

            if result.first_anomaly > result.last_completed_step + 1:
                raise ValueError(
                    "Anomaly occurs beyond replay progress"
                )

        elif result.last_completed_step != target_step:
            raise ValueError(
                "Replay ended before reaching target"
            )
