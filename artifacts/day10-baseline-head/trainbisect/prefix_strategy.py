"""Experimental certified-prefix localization strategy."""

from dataclasses import dataclass
from time import perf_counter

from .contracts import ReplayResult

from .prefix_registry import PrefixRegistry

from .prefix_replay import (
    CertifiedPrefixReplayEngine,
    PrefixReplayResult,
)

from .replay import ReplayBudgetExceeded

from .replay_probe import ReplayProbe


@dataclass(frozen=True)
class PrefixStrategyResult:
    """Outcome of experimental prefix localization."""

    status: str

    target_step: int

    prefix_result: PrefixReplayResult | None = None

    anchored_result: ReplayResult | None = None

    reused_steps: int = 0

    suffix_replayed_steps: int = 0

    anchored_replayed_steps: int = 0

    anchored_verification_completed: bool = False

    duration_ms: float = 0.0

    note: str | None = None

    @property
    def verified(self) -> bool:

        return (
            self.status == "verified"
            and self.anchored_verification_completed
        )

    @property
    def first_failing_step(self) -> int | None:

        if not self.verified:
            return None

        if self.anchored_result is None:
            return None

        return self.anchored_result.first_anomaly

    @property
    def last_healthy_step(self) -> int | None:

        if not self.verified:
            return None

        if self.anchored_result is None:
            return None

        return self.anchored_result.last_completed_step

    @property
    def total_replayed_steps(self) -> int:

        return (
            self.suffix_replayed_steps
            + self.anchored_replayed_steps
        )

    @property
    def suffix_reduction_ratio(self) -> float:

        if not self.verified:
            return 0.0

        return self.reused_steps / self.target_step


class ExperimentalPrefixStrategy:
    """Compare certified-prefix replay with anchored replay.

    This strategy is experimental and deliberately does not
    replace independent anchored verification.

    The suffix and anchored replay phases consume the same
    cumulative replay budget.
    """

    def __init__(
        self,
        registry: PrefixRegistry,
        *,
        max_replayed_steps: int | None = None,
    ):

        if not isinstance(registry, PrefixRegistry):

            raise TypeError(
                "A PrefixRegistry is required"
            )

        self.registry = registry

        self._engine = CertifiedPrefixReplayEngine(
            registry,

            max_replayed_steps=max_replayed_steps,
        )

    def localize(
        self,
        target_step: int,
    ) -> PrefixStrategyResult:

        if (
            type(target_step) is not int
            or target_step < 1
        ):

            raise ValueError(
                "Target step must be a positive integer"
            )

        started = perf_counter()

        prefix_result = None

        anchored_result = None

        anchored_steps = 0

        anchor_completed = False

        def finish(status, note=None):

            return PrefixStrategyResult(
                status=status,

                target_step=target_step,

                prefix_result=prefix_result,

                anchored_result=anchored_result,

                reused_steps=(
                    prefix_result.reused_steps
                    if prefix_result is not None
                    else 0
                ),

                suffix_replayed_steps=(
                    prefix_result.replayed_steps
                    if prefix_result is not None
                    else 0
                ),

                anchored_replayed_steps=(
                    anchored_steps
                ),

                anchored_verification_completed=(
                    anchor_completed
                ),

                duration_ms=(
                    perf_counter() - started
                ) * 1000.0,

                note=note,
            )

        def invalidate_certificate():

            if prefix_result is None:
                return

            certificate = prefix_result.certificate

            if certificate is not None:

                self.registry.invalidate(
                    certificate.checkpoint_step
                )

        # Phase 1: experimental suffix replay.
        prefix_result = (
            self._engine.replay_from_prefix(
                target_step
            )
        )

        if not prefix_result.completed:

            return finish(
                prefix_result.status,

                prefix_result.note,
            )

        # Phase 2: independent initial anchored replay.
        #
        # Reusing the same engine ensures that the remaining
        # execution budget is not reset between phases.
        attempts_before_anchor = (
            self._engine._attempts
        )

        try:

            self._engine._validate_binding()

            anchored_result = self._engine.replay_to(
                target_step,

                from_initial=True,
            )

            anchored_steps = (
                self._engine._attempts
                - attempts_before_anchor
            )

            ReplayProbe._validate_result(
                anchored_result,

                target_step,
            )

            if (
                anchored_steps
                != anchored_result.replayed_steps
            ):

                invalidate_certificate()

                return finish(
                    "inconsistent_replay",

                    "Anchored replay attempt counts differed",
                )

            anchor_completed = True

        except ReplayBudgetExceeded as error:

            anchored_steps = (
                self._engine._attempts
                - attempts_before_anchor
            )

            return finish(
                "replay_budget_exhausted",

                str(error),
            )

        except Exception as error:

            anchored_steps = (
                self._engine._attempts
                - attempts_before_anchor
            )

            invalidate_certificate()

            return finish(
                "anchored_replay_error",

                f"{type(error).__name__}: {error}",
            )

        # Phase 3: compare the two independently
        # reproduced boundaries.
        if (
            prefix_result.first_anomaly
            != anchored_result.first_anomaly
        ):

            invalidate_certificate()

            return finish(
                "inconsistent_replay",

                "Certified and anchored failure "
                "boundaries differed",
            )

        if (
            prefix_result.last_completed_step
            != anchored_result.last_completed_step
        ):

            invalidate_certificate()

            return finish(
                "inconsistent_replay",

                "Certified and anchored healthy "
                "boundaries differed",
            )

        if (
            prefix_result.reused_steps
            + prefix_result.replayed_steps
            != anchored_result.replayed_steps
        ):

            invalidate_certificate()

            return finish(
                "inconsistent_replay",

                "Certified and anchored logical "
                "attempt counts differed",
            )

        # Phase 4: ensure the certificate remains valid.
        validation = self.registry._validator.validate(
            prefix_result.certificate
        )

        if not validation.valid:

            invalidate_certificate()

            return finish(
                "certificate_invalidated",

                f"{validation.status}: {validation.note}",
            )

        first = anchored_result.first_anomaly

        if first is None:

            return finish(
                "not_reproduced",

                "Neither replay reproduced a failure",
            )

        if first != target_step:

            return finish(
                "inconsistent_replay",

                "Reproduced failure differs from "
                "the originally observed failure",
            )

        if (
            anchored_result.last_completed_step
            != first - 1
        ):

            invalidate_certificate()

            return finish(
                "inconsistent_replay",

                "Invalid final healthy boundary",
            )

        return finish(
            "verified",

            "Certified-prefix and independent anchored "
            "replay agreed on the observed failure boundary",
        )