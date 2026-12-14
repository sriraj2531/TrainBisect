"""An optional bounded replay self-test with exact state comparisons."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

import torch

from .checkpoint import CheckpointManager
from .contracts import ReplayResult
from .replay import FailurePolicy, ReplayContext, ReplayEngine, StepObservation, preserve_cpu_rng
from .replay_provenance import fingerprint_replay_context
from .state_fingerprint import fingerprint_state


@dataclass(frozen=True)
class ReplayFidelityResult:
    """Outcome of independent runs from the initial checkpoint."""

    status: str
    note: str
    replayed_steps: int
    state_fingerprint: str | None = None
    trajectory_fingerprint: str | None = None

    @property
    def verified(self) -> bool:
        return self.status == "verified"


class _FidelityReplay(ReplayEngine):
    observed_steps = 0

    def _on_replayed_step(self) -> None:
        self.observed_steps += 1

    def _on_observation(self, observation: StepObservation) -> None:
        fingerprint = fingerprint_state((
            observation.metrics.to_dict(),
            [anomaly.to_dict() for anomaly in observation.anomalies],
        ))
        self.trajectory.update(bytes.fromhex(fingerprint))

    def inspect(self, target_step: int) -> tuple[ReplayResult, str, str]:
        with preserve_cpu_rng(), torch.enable_grad():
            self.trajectory = sha256()
            context, start, anomaly = self._restore(0)
            result = self._advance(context, start, anomaly, target_step)
            return result, fingerprint_replay_context(context), self.trajectory.hexdigest()


def self_test_replay(
    checkpoints: CheckpointManager,
    factory: Callable[[], ReplayContext],
    target_step: int,
    *,
    failure_policy: FailurePolicy,
    max_replayed_steps: int,
    expected_state: str | None = None,
) -> ReplayFidelityResult:
    """Replay twice from step zero and compare observations, state and boundary."""
    if type(target_step) is not int or target_step < 1:
        raise ValueError("Replay self-test requires a positive target step")
    if type(max_replayed_steps) is not int or max_replayed_steps < 1:
        raise ValueError("Replay self-test requires a positive step budget")
    replay = _FidelityReplay(
        checkpoints, factory, failure_policy=failure_policy,
        max_replayed_steps=max_replayed_steps,
    )
    try:
        first = replay.inspect(target_step)
        second = replay.inspect(target_step)
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        return ReplayFidelityResult("inconclusive", str(error), replay.observed_steps)
    result, state, trajectory = first
    if result.replayed_steps == 0:
        return ReplayFidelityResult("inconclusive", "No training attempt was replayed.", replay.observed_steps)
    if first != second:
        return ReplayFidelityResult("mismatch", "Independent replays diverged.", replay.observed_steps)
    if expected_state is not None and state != expected_state:
        return ReplayFidelityResult(
            "mismatch", "Replay state differed from live training.", replay.observed_steps, state, trajectory,
        )
    return ReplayFidelityResult("verified", "Independent replays matched.", replay.observed_steps, state, trajectory)
