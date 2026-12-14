"""Replay engine with optional runtime instrumentation."""

from contextlib import contextmanager
from collections.abc import Iterator

from .replay import ReplayEngine
from .replay_instrumentation import ReplayInstrumentation


class InstrumentedReplayEngine(ReplayEngine):
    """Collect localization measurements without changing replay behavior."""

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self._instrumentation: ReplayInstrumentation | None = None

    @contextmanager
    def measure_localization(
        self,
    ) -> Iterator[ReplayInstrumentation]:

        if self._instrumentation is not None:
            raise RuntimeError(
                "A replay measurement window is already active"
            )

        collector = ReplayInstrumentation(
            cache_statistics=getattr(
                self.checkpoint_manager,
                "cache_statistics",
                None,
            )
        )

        collector.start()

        self._instrumentation = collector

        try:
            yield collector

        finally:
            self._instrumentation = None
            collector.finish()

    def _restore(self, checkpoint_step):

        result = super()._restore(checkpoint_step)

        if self._instrumentation is not None:
            self._instrumentation.record_restoration()

        return result

    def _on_replayed_step(self) -> None:

        if self._instrumentation is not None:
            self._instrumentation.record_replayed_step()

    def replay_to(
        self,
        target_step,
        *,
        from_initial=False,
    ):

        result = super().replay_to(
            target_step,
            from_initial=from_initial,
        )

        if (
            from_initial
            and self._instrumentation is not None
        ):
            self._instrumentation.record_anchor_completed()

        return result