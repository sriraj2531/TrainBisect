from typing import Callable

from .checkpoint import CheckpointManager 
from .contracts import ReplayResult


class ReplayEngine:

    def __init__(
        self,
        checkpoint_manager: CheckpointManager,
        context_factory: Callable
    ):
        self.checkpoint_manager = checkpoint_manager 
        # context_factory will create an isolated replay context containing 
        # a fresh model, optimizer, detector and training adapter.
        self.context_factory = context_factory

    def replay_to(
        self,
        target_step: int
    ) -> ReplayResult:

        raise NotImplementedError

    def failure_predicate(
        self,
        target_step: int
    ) -> bool:

        result = self.replay_to(target_step)

        return result.failed