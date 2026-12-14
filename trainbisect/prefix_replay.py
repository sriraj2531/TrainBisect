"""Experimental replay from independently certified prefixes."""

from dataclasses import dataclass
from time import perf_counter

import torch

from .contracts import ReplayResult

from .prefix_registry import PrefixRegistry

from .replay import (
    ReplayEngine,
    ReplayBudgetExceeded,
    preserve_cpu_rng,
)

from .replay_provenance import (
    fingerprint_replay_context,
)

from .state_fingerprint import (
    fingerprint_file,
)

from .trusted_prefix import (
    TrustedPrefixCertificate,
)


class PrefixReplayError(RuntimeError):
    """A certified prefix could not be safely reused."""


@dataclass(frozen=True)
class PrefixReplayResult:
    """Experimental certified-prefix replay outcome."""

    status: str

    target_step: int

    replay_result: ReplayResult | None = None

    certificate: TrustedPrefixCertificate | None = None

    reused_steps: int = 0

    replayed_steps: int = 0

    checkpoint_restorations: int = 0

    duration_ms: float = 0.0

    note: str | None = None

    @property
    def completed(self) -> bool:

        return (
            self.status == "completed"
            and self.replay_result is not None
        )

    @property
    def first_anomaly(self) -> int | None:

        if self.replay_result is None:
            return None

        return self.replay_result.first_anomaly

    @property
    def last_completed_step(self) -> int | None:

        if self.replay_result is None:
            return None

        return self.replay_result.last_completed_step

    @property
    def reduction_ratio(self) -> float:

        if not self.completed or self.target_step == 0:
            return 0.0

        return self.reused_steps / self.target_step


class CertifiedPrefixReplayEngine(ReplayEngine):
    """Experimental CPU replay using an internal prefix registry.

    This engine does not replace mandatory anchored verification.

    Only trusted local checkpoints and controlled deterministic
    workloads are supported.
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

        if max_replayed_steps is not None:

            if (
                type(max_replayed_steps) is not int
                or max_replayed_steps < 0
            ):

                raise ValueError(
                    "Replay budget must be a "
                    "nonnegative integer"
                )

        self.registry = registry

        # Bind execution to the same verifier that
        # independently issued the certificates.
        self._verifier = registry._verifier

        super().__init__(
            self._verifier.checkpoint_manager,

            self._verifier.context_factory,

            failure_policy=(
                self._verifier.failure_policy
            ),

            max_replayed_steps=max_replayed_steps,
        )

        self._attempts = 0

        self._restorations = 0

    def _on_replayed_step(self) -> None:

        self._attempts += 1

    def _validate_binding(self) -> None:

        if (
            self.checkpoint_manager
            is not self._verifier.checkpoint_manager
        ):

            raise PrefixReplayError(
                "Checkpoint manager binding changed"
            )

        if (
            self.context_factory
            is not self._verifier.context_factory
        ):

            raise PrefixReplayError(
                "Replay context factory binding changed"
            )

        if (
            self.failure_policy
            is not self._verifier.failure_policy
        ):

            raise PrefixReplayError(
                "Failure policy binding changed"
            )

        if torch.cuda.is_initialized():

            raise PrefixReplayError(
                "Certified replay currently supports "
                "CPU-only execution"
            )

    def _restore_certified(
        self,
        certificate: TrustedPrefixCertificate,
    ):

        self._validate_binding()

        validation = self.registry._validator.validate(
            certificate
        )

        if not validation.valid:

            raise PrefixReplayError(
                f"Certificate rejected: {validation.status}"
            )

        step = certificate.checkpoint_step

        path = (
            self.checkpoint_manager.checkpoint_dir
            / f"checkpoint_{step:06d}.pt"
        )

        before_digest = fingerprint_file(path)

        if before_digest != certificate.checkpoint_digest:

            raise PrefixReplayError(
                "Certified checkpoint fingerprint changed"
            )

        # Construct a fresh isolated training context.
        context = self.context_factory()

        if context.run_id != certificate.run_id:

            raise PrefixReplayError(
                "Replay run identity does not match certificate"
            )

        tensors = (
            list(context.model.parameters())
            + list(context.model.buffers())
        )

        if any(
            tensor.device.type != "cpu"
            for tensor in tensors
        ):

            raise PrefixReplayError(
                "Certified replay requires a CPU model"
            )

        # Avoid restoring an outdated cached checkpoint.
        self.checkpoint_manager.clear_cache()

        parameters = {}

        if context.scheduler is not None:

            parameters["scheduler"] = context.scheduler

        # Restore the exact certified path rather than
        # selecting an arbitrary nearest checkpoint.
        restored_step, first_anomaly = (
            self.checkpoint_manager.restore(
                path,

                context.model,

                context.optimizer,

                context.detector,

                **parameters,
            )
        )

        self._restorations += 1

        if restored_step != step:

            raise PrefixReplayError(
                "Restored checkpoint boundary is incorrect"
            )

        if first_anomaly is not None:

            raise PrefixReplayError(
                "Certified checkpoint contains an anomaly"
            )

        restored_digest = fingerprint_replay_context(
            context
        )

        if (
            restored_digest
            != certificate.replay_state_digest
        ):

            raise PrefixReplayError(
                "Restored training state differs from "
                "independently verified state"
            )

        after_digest = fingerprint_file(path)

        if after_digest != before_digest:

            raise PrefixReplayError(
                "Checkpoint changed during restoration"
            )

        validation = self.registry._validator.validate(
            certificate
        )

        if not validation.valid:

            raise PrefixReplayError(
                "Certificate became invalid during restoration: "
                f"{validation.status}"
            )

        self._validate_binding()

        return context, restored_step

    def replay_from_prefix(
        self,
        target_step: int,
    ) -> PrefixReplayResult:
        """Experimentally reproduce a suffix from a certificate."""

        if (
            type(target_step) is not int
            or target_step < 1
        ):

            raise ValueError(
                "Target step must be a positive integer"
            )

        started = perf_counter()

        self._attempts = 0

        self._restorations = 0

        certificate = None

        def finish(
            status,
            *,
            result=None,
            reused_steps=0,
            note=None,
        ):

            return PrefixReplayResult(
                status=status,

                target_step=target_step,

                replay_result=result,

                certificate=certificate,

                reused_steps=reused_steps,

                replayed_steps=self._attempts,

                checkpoint_restorations=(
                    self._restorations
                ),

                duration_ms=(
                    perf_counter() - started
                ) * 1000.0,

                note=note,
            )

        try:

            self._validate_binding()

            with preserve_cpu_rng(), torch.enable_grad():

                lookup = self.registry.find_nearest(
                    target_step
                )

                if not lookup.found:

                    return finish(
                        "no_eligible_prefix",

                        note=(
                            "No valid certified prefix "
                            "exists before the target"
                        ),
                    )

                certificate = lookup.certificate

                context, start_step = (
                    self._restore_certified(
                        certificate
                    )
                )

                result = self._advance(
                    context,

                    start_step,

                    None,

                    target_step,
                )

                if result.first_anomaly is None:

                    expected_attempts = (
                        target_step - start_step
                    )

                    expected_completed = target_step

                else:

                    if not (
                        start_step
                        < result.first_anomaly
                        <= target_step
                    ):

                        raise PrefixReplayError(
                            "Invalid reproduced failure boundary"
                        )

                    expected_attempts = (
                        result.first_anomaly - start_step
                    )

                    expected_completed = (
                        result.first_anomaly - 1
                    )

                if (
                    result.last_completed_step
                    != expected_completed
                    or result.replayed_steps
                    != expected_attempts
                    or self._attempts
                    != expected_attempts
                ):

                    raise PrefixReplayError(
                        "Incomplete or inconsistent suffix replay"
                    )

                self._validate_binding()

            # Revalidate after execution before returning
            # an experimental successful result.
            validation = self.registry._validator.validate(
                certificate
            )

            if not validation.valid:

                raise PrefixReplayError(
                    "Certificate became invalid during replay: "
                    f"{validation.status}"
                )

            return finish(
                "completed",

                result=result,

                reused_steps=start_step,
            )

        except ReplayBudgetExceeded as error:

            return finish(
                "replay_budget_exhausted",

                note=str(error),
            )

        except Exception as error:

            if certificate is not None:

                self.registry.invalidate(
                    certificate.checkpoint_step
                )

            return finish(
                "prefix_replay_error",

                note=(
                    f"{type(error).__name__}: {error}"
                ),
            )