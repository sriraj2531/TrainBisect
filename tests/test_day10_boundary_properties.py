from itertools import combinations
from types import SimpleNamespace

from trainbisect.checkpoint import CheckpointReplayDistanceError
from trainbisect.contracts import ReplayResult
from trainbisect.replay import ReplayEngine
from trainbisect.replay_strategy import ReplayCostModel, localize_verified, select_strategy


class TransientReplay(ReplayEngine):
    """Simulate per-attempt events, including events a later restore would miss."""

    def __init__(self, events, checkpoints=(0, 2, 4)):
        self.events = events
        self.checkpoint_manager = SimpleNamespace(checkpoint_steps=checkpoints)

    def replay_to(self, target_step, *, from_initial=False):
        start = 0 if from_initial else max(
            step for step in self.checkpoint_manager.checkpoint_steps if step <= target_step
        )
        first = next((step for step in self.events if start < step <= target_step), None)
        if first is None:
            return ReplayResult(target_step, target_step, None, target_step - start)
        return ReplayResult(target_step, first - 1, first, first - start)


def localize(replay, target, strategy):
    return localize_verified(
        replay, target, checkpoint_interval=2, cost_model=ReplayCostModel(8, 1), strategy=strategy,
    )


def test_strategies_equally_verify_every_small_transient_event_pattern():
    possible_steps = range(1, 6)
    for count in possible_steps:
        for events in combinations(possible_steps, count):
            for target in events:
                binary = localize(TransientReplay(events), target, "binary")
                sequential = localize(TransientReplay(events), target, "sequential")
                assert binary.status == sequential.status
                if target == events[0]:
                    assert binary.verified and sequential.verified
                    assert binary.localization.first_failing_step == sequential.localization.first_failing_step == target
                    assert binary.localization.last_healthy_step == sequential.localization.last_healthy_step == target - 1
                else:
                    assert binary.status == "inconsistent_replay"
                    assert binary.localization.first_failing_step is sequential.localization.first_failing_step is None


def test_distance_limit_never_publishes_a_checkpoint_only_boundary():
    class LimitedReplay(TransientReplay):
        def replay_to(self, target_step, *, from_initial=False):
            if from_initial:
                raise CheckpointReplayDistanceError("Initial anchor exceeds maximum replay distance")
            return super().replay_to(target_step)

    for strategy in ("binary", "sequential"):
        result = localize(LimitedReplay((5,)), 5, strategy)
        assert result.status == "inconclusive"
        assert "maximum replay distance" in result.note
        assert result.localization.first_failing_step is None


def test_cost_estimates_account_for_retention_gaps():
    cost = ReplayCostModel(8, 1)
    dense = select_strategy(16, 4, cost, checkpoint_steps=(0, 4, 8, 12, 16))
    sparse = select_strategy(16, 4, cost, checkpoint_steps=(0, 16))
    assert dense.estimated_binary_steps < sparse.estimated_binary_steps
    assert dense.binary_cost_ms < sparse.binary_cost_ms
    assert dense.sequential_cost_ms == sparse.sequential_cost_ms
