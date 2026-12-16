"""Registry of supported replay experiment contexts."""

from collections.abc import Callable

from trainbisect.replay import ReplayContext

from examples.root_cause_demo import (
    create_context as create_root_cause_context,
)


ContextFactory = Callable[[], ReplayContext]


class UnsupportedExperimentError(Exception):
    """Raised when an experiment has no registered replay context."""


class ExperimentRegistry:
    """Manage supported experiment context factories."""

    def __init__(self) -> None:
        self._factories: dict[str, ContextFactory] = {}

    def register(
        self,
        experiment_id: str,
        factory: ContextFactory,
    ) -> None:

        if not experiment_id:
            raise ValueError("Experiment ID cannot be empty")

        if not callable(factory):
            raise TypeError("Context factory must be callable")

        if experiment_id in self._factories:
            raise ValueError(
                f"Experiment '{experiment_id}' is already registered"
            )

        self._factories[experiment_id] = factory

    def get_factory(
        self,
        experiment_id: str,
    ) -> ContextFactory:

        if experiment_id not in self._factories:
            raise UnsupportedExperimentError(
                f"Experiment '{experiment_id}' does not support replay"
            )

        return self._factories[experiment_id]

    def list_experiments(self) -> list[str]:
        return sorted(self._factories)


def create_default_registry() -> ExperimentRegistry:
    """Register supported built-in experiments."""

    registry = ExperimentRegistry()

    registry.register(
        "root-cause-demo",
        create_root_cause_context,
    )

    return registry