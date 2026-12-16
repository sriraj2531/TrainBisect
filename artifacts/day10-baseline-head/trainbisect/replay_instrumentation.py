"""Runtime measurements for replay localization."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True)
class ReplayMeasurements:
    """Immutable snapshot of measured replay work."""

    checkpoint_restorations: int
    replayed_steps: int
    localization_duration_ms: float

    cache_hits: int | None
    cache_misses: int | None
    cache_evictions: int | None

    anchored_verification_completed: bool


class ReplayInstrumentation:
    """Collect runtime measurements for one localization attempt.

    Restoration counts represent successful checkpoint restores.

    Replay step counts represent completed observations,
    including observations that detect a stopping anomaly.

    Cache measurements represent changes during the
    instrumentation window.
    """

    def __init__(
        self,
        *,
        cache_statistics: Callable[
            [], Mapping[str, int | float]
        ] | None = None,
        clock: Callable[[], float] = perf_counter,
    ) -> None:

        self._clock = clock
        self._cache_statistics = cache_statistics

        self._started_at: float | None = None

        self._initial_cache: dict | None = None

        self._restorations = 0
        self._replayed_steps = 0

        self._anchor_completed = False

        self._snapshot: ReplayMeasurements | None = None

    @property
    def active(self) -> bool:

        return (
            self._started_at is not None
            and self._snapshot is None
        )

    def start(self) -> None:
        """Begin a single measurement window."""

        if self._started_at is not None:

            raise RuntimeError(
                "Instrumentation can only be started once"
            )

        if self._cache_statistics is not None:

            self._initial_cache = dict(
                self._cache_statistics()
            )

        self._started_at = self._clock()

    def _require_active(self) -> None:

        if not self.active:

            raise RuntimeError(
                "Replay instrumentation is not active"
            )

    def record_restoration(self) -> None:
        """Record one successful checkpoint restoration."""

        self._require_active()

        self._restorations += 1

    def record_replayed_step(self) -> None:
        """Record one completed training observation."""

        self._require_active()

        self._replayed_steps += 1

    def record_anchor_completed(self) -> None:
        """Record completion of replay from the initial anchor."""

        self._require_active()

        self._anchor_completed = True

    def _cache_delta(
        self,
        final_cache: Mapping[str, int | float] | None,
        key: str,
    ) -> int | None:

        if (
            self._initial_cache is None
            or final_cache is None
        ):
            return None

        before = self._initial_cache.get(key)

        after = final_cache.get(key)

        if (
            type(before) is not int
            or type(after) is not int
        ):
            return None

        if before < 0 or after < before:

            # Statistics were invalid or reset during
            # the measurement window.
            return None

        return after - before

    def finish(self) -> ReplayMeasurements:
        """Finalize measurements, including partial replay work."""

        if self._snapshot is not None:

            return self._snapshot

        self._require_active()

        finished_at = self._clock()

        final_cache = (
            dict(self._cache_statistics())
            if self._cache_statistics is not None
            else None
        )

        duration_ms = (
            finished_at - self._started_at
        ) * 1000.0

        self._snapshot = ReplayMeasurements(
            checkpoint_restorations=self._restorations,

            replayed_steps=self._replayed_steps,

            localization_duration_ms=duration_ms,

            cache_hits=self._cache_delta(
                final_cache,
                "hits",
            ),

            cache_misses=self._cache_delta(
                final_cache,
                "misses",
            ),

            cache_evictions=self._cache_delta(
                final_cache,
                "evictions",
            ),

            anchored_verification_completed=(
                self._anchor_completed
            ),
        )

        return self._snapshot