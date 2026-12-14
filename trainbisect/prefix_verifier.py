"""Independent verification of healthy training prefixes."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch

from .checkpoint import MissingCheckpointManifestError
from .replay import (
    ReplayEngine,
    ReplayBudgetExceeded,
    preserve_cpu_rng,
    is_failure,
)

from .replay_provenance import (
    fingerprint_checkpoint_state,
    fingerprint_replay_context,
)

from .state_fingerprint import (
    fingerprint_file,
    UnsupportedStateError,
    StateChangedError,
)

from .trusted_prefix import (
    ReplayProvenance,
    TrustedPrefixCertificate,
)


@dataclass(frozen=True)
class PrefixVerificationResult:
    """Outcome of an independent prefix verification."""

    status: str

    requested_step: int

    certificate: TrustedPrefixCertificate | None = None

    replayed_steps: int | None = None

    first_anomaly: int | None = None

    duration_ms: float = 0.0

    note: str | None = None

    @property
    def verified(self) -> bool:

        return (
            self.status == "verified"
            and self.certificate is not None
        )


class PrefixVerifier(ReplayEngine):
    """Issue certificates after independent anchored replay.

    Experimental implementation for controlled CPU workloads.

    Checkpoints must originate from trusted local training.
    Provenance providers must describe the complete workload.
    """

    def __init__(
        self,
        checkpoint_manager,
        context_factory,
        *,
        provenance_provider: Callable[[], ReplayProvenance],
        max_replayed_steps: int | None = None,
    ):

        if not callable(provenance_provider):

            raise TypeError(
                "Provenance provider must be callable"
            )

        if max_replayed_steps is not None:

            if (
                type(max_replayed_steps) is not int
                or max_replayed_steps < 0
            ):

                raise ValueError(
                    "Replay budget must be "
                    "a nonnegative integer"
                )

        super().__init__(
            checkpoint_manager,
            context_factory,
            failure_policy=is_failure,
            max_replayed_steps=max_replayed_steps,
        )

        self.provenance_provider = (
            provenance_provider
        )

        self._verification_steps = 0

    def _on_replayed_step(self) -> None:

        self._verification_steps += 1

    def _get_provenance(self) -> ReplayProvenance:

        provenance = self.provenance_provider()

        if not isinstance(
            provenance,
            ReplayProvenance,
        ):

            raise TypeError(
                "Invalid replay provenance"
            )

        return provenance

    def _checkpoint_path(self, step: int) -> Path:

        path = (
            self.checkpoint_manager.checkpoint_dir
            / f"checkpoint_{step:06d}.pt"
        )

        if not path.is_file():

            raise FileNotFoundError(path)

        return path

    def _read_checkpoint(
        self,
        path: Path,
        expected_step: int,
        *,
        inspect_candidate: bool = False,
    ) -> tuple[dict, bool]:
        manifest_valid = True
        try:
            checkpoint = self.checkpoint_manager.read(path)
        except MissingCheckpointManifestError:
            if not inspect_candidate:
                raise
            # Restricted comparison can explain a mismatch with an unsealed
            # candidate. Issuing a certificate still requires its manifest.
            checkpoint = self.checkpoint_manager._load_checkpoint(path, inspect_unmanifested=True)
            manifest_valid = False

        if not isinstance(checkpoint, dict):

            raise ValueError(
                "Invalid checkpoint structure"
            )

        if (
            type(checkpoint.get("format_version"))
            is not int
            or checkpoint["format_version"]
            != self.checkpoint_manager.FORMAT_VERSION
        ):

            raise ValueError(
                "Unsupported checkpoint format"
            )

        if (
            type(checkpoint.get("step")) is not int
            or checkpoint["step"] != expected_step
        ):

            raise ValueError(
                "Checkpoint step does not match "
                "the requested prefix boundary"
            )

        if "first_anomaly" not in checkpoint:

            raise ValueError(
                "Missing checkpoint anomaly metadata"
            )

        if checkpoint["first_anomaly"] is not None:

            raise ValueError(
                "Checkpoint contains an anomaly"
            )

        if "cuda_rng_state" in checkpoint:

            raise UnsupportedStateError(
                "CUDA prefix verification is not "
                "supported by this implementation"
            )

        if "extra_state" in checkpoint or "training_state" in checkpoint:

            raise UnsupportedStateError(
                "Custom checkpoint state requires "
                "an explicit restoration contract"
            )

        return checkpoint, manifest_valid

    def verify_prefix(
        self,
        target_step: int,
    ) -> PrefixVerificationResult:
        """Verify every attempt from step zero to target."""

        if (
            type(target_step) is not int
            or target_step < 0
        ):

            raise ValueError(
                "Prefix boundary must be "
                "a nonnegative integer"
            )

        started = perf_counter()

        self._verification_steps = 0

        def finish(
            status,
            *,
            certificate=None,
            first_anomaly=None,
            note=None,
        ):

            return PrefixVerificationResult(
                status=status,

                requested_step=target_step,

                certificate=certificate,

                replayed_steps=(
                    self._verification_steps
                ),

                first_anomaly=first_anomaly,

                duration_ms=(
                    perf_counter() - started
                ) * 1000.0,

                note=note,
            )

        try:

            if torch.cuda.is_initialized():

                return finish(
                    "unsupported_state",
                    note=(
                        "CPU-only prefix verification "
                        "requires CUDA to remain uninitialized"
                    ),
                )

            provenance = self._get_provenance()

            initial_path = self._checkpoint_path(0)

            candidate_path = self._checkpoint_path(
                target_step
            )

            initial_digest = fingerprint_file(
                initial_path
            )

            candidate_digest = fingerprint_file(
                candidate_path
            )

            if (
                initial_digest
                != provenance.initial_checkpoint_digest
            ):

                return finish(
                    "provenance_mismatch",
                    note=(
                        "Initial checkpoint does not "
                        "match replay provenance"
                    ),
                )

            with preserve_cpu_rng(), torch.enable_grad():
                # Bind certificates to snapshots loaded during this verification.
                self.checkpoint_manager.clear_cache()
                initial_checkpoint, _ = (
                    self._read_checkpoint(
                        initial_path,
                        expected_step=0,
                    )
                )

                initial_state_digest = (
                    fingerprint_checkpoint_state(
                        initial_checkpoint
                    )
                )

                del initial_checkpoint

                candidate_checkpoint, candidate_manifest_valid = (
                    self._read_checkpoint(
                        candidate_path,
                        expected_step=target_step,
                        inspect_candidate=True,
                    )
                )

                candidate_state_digest = (
                    fingerprint_checkpoint_state(
                        candidate_checkpoint
                    )
                )

                del candidate_checkpoint

                context, start_step, first_anomaly = (
                    self._restore(0)
                )

                if (
                    start_step != 0
                    or first_anomaly is not None
                ):

                    return finish(
                        "invalid_initial_checkpoint",
                        note=(
                            "Verification must start "
                            "from a healthy step-zero state"
                        ),
                    )

                if context.run_id != provenance.run_id:

                    return finish(
                        "provenance_mismatch",
                        note="Replay run identity changed",
                    )

                model_tensors = (
                    list(context.model.parameters())
                    + list(context.model.buffers())
                )

                if any(
                    tensor.device.type != "cpu"
                    for tensor in model_tensors
                ):

                    return finish(
                        "unsupported_state",
                        note="Replay model must use CPU",
                    )

                if (
                    fingerprint_replay_context(context)
                    != initial_state_digest
                ):

                    return finish(
                        "initial_state_mismatch",
                        note=(
                            "Restored initial state differs "
                            "from the initial checkpoint"
                        ),
                    )

                result = self._advance(
                    context,
                    start_step,
                    first_anomaly,
                    target_step,
                )

                if result.first_anomaly is not None:

                    return finish(
                        "failure_detected",
                        first_anomaly=(
                            result.first_anomaly
                        ),
                        note=(
                            "An anomaly occurred inside "
                            "the candidate healthy prefix"
                        ),
                    )

                if (
                    result.last_completed_step
                    != target_step
                    or result.replayed_steps
                    != target_step
                    or self._verification_steps
                    != target_step
                ):

                    return finish(
                        "incomplete_replay",
                        note=(
                            "Not every prefix attempt "
                            "was successfully reproduced"
                        ),
                    )

                replay_state_digest = (
                    fingerprint_replay_context(
                        context
                    )
                )

                if (
                    replay_state_digest
                    != candidate_state_digest
                ):

                    return finish(
                        "state_mismatch",
                        note=(
                            "Independently replayed state "
                            "differs from candidate checkpoint"
                        ),
                    )

                if torch.cuda.is_initialized():

                    return finish(
                        "unsupported_state",
                        note=(
                            "CUDA was initialized "
                            "during CPU replay"
                        ),
                    )

            if not candidate_manifest_valid:
                return finish(
                    "checkpoint_unverified",
                    note="Candidate checkpoint integrity manifest is missing",
                )

            if (
                fingerprint_file(initial_path)
                != initial_digest
                or fingerprint_file(candidate_path)
                != candidate_digest
            ):

                return finish(
                    "checkpoint_changed",
                    note=(
                        "Checkpoint contents changed "
                        "during verification"
                    ),
                )

            if self._get_provenance() != provenance:

                return finish(
                    "provenance_mismatch",
                    note=(
                        "Replay provenance changed "
                        "during verification"
                    ),
                )

            certificate = TrustedPrefixCertificate(
                provenance=provenance,

                verified_through=target_step,

                checkpoint_step=target_step,

                checkpoint_digest=candidate_digest,

                replay_state_digest=replay_state_digest,

                verified_attempts=(
                    self._verification_steps
                ),
            )

            return finish(
                "verified",
                certificate=certificate,
            )

        except ReplayBudgetExceeded as error:

            return finish(
                "replay_budget_exhausted",
                note=str(error),
            )

        except FileNotFoundError as error:

            return finish(
                "checkpoint_unavailable",
                note=str(error),
            )

        except UnsupportedStateError as error:

            return finish(
                "unsupported_state",
                note=str(error),
            )

        except StateChangedError as error:

            return finish(
                "checkpoint_changed",
                note=str(error),
            )

        except Exception as error:

            return finish(
                "verification_error",
                note=(
                    f"{type(error).__name__}: {error}"
                ),
            )
