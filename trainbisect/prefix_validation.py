"""Revalidate previously issued healthy-prefix certificates."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from .state_fingerprint import (
    fingerprint_file,
    StateChangedError,
)

from .trusted_prefix import (
    ReplayProvenance,
    TrustedPrefixCertificate,
)


@dataclass(frozen=True)
class PrefixValidationResult:
    """Result of certificate consistency validation."""

    status: str
    certificate: TrustedPrefixCertificate
    note: str | None = None

    @property
    def valid(self) -> bool:
        return self.status == "valid"


class PrefixValidator:
    """Validate certificate consistency against current files.

    This validator does not establish certificate authenticity.
    Only certificates issued through a trusted verification
    workflow should be considered for reuse.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        provenance_provider: Callable[[], ReplayProvenance],
    ):
        if not callable(provenance_provider):
            raise TypeError(
                "Provenance provider must be callable"
            )

        self.checkpoint_dir = Path(
            checkpoint_dir
        ).resolve()

        self.provenance_provider = provenance_provider

    def checkpoint_path(self, step: int) -> Path:

        if type(step) is not int or step < 0:
            raise ValueError(
                "Checkpoint step must be a nonnegative integer"
            )

        return (
            self.checkpoint_dir
            / f"checkpoint_{step:06d}.pt"
        )

    def validate(
        self,
        certificate: TrustedPrefixCertificate,
    ) -> PrefixValidationResult:

        if not isinstance(
            certificate,
            TrustedPrefixCertificate,
        ):
            raise TypeError(
                "Invalid trusted-prefix certificate"
            )

        def finish(status, note=None):

            return PrefixValidationResult(
                status=status,
                certificate=certificate,
                note=note,
            )

        try:

            if torch.cuda.is_initialized():

                return finish(
                    "unsupported_environment",
                    "CPU-only prefix validation required",
                )

            provenance = self.provenance_provider()

            if not isinstance(
                provenance,
                ReplayProvenance,
            ):

                return finish(
                    "invalid_provenance",
                    "Provider returned invalid provenance",
                )

            if provenance != certificate.provenance:

                return finish(
                    "provenance_mismatch",
                    "Replay provenance has changed",
                )

            initial_path = self.checkpoint_path(0)

            candidate_path = self.checkpoint_path(
                certificate.checkpoint_step
            )

            if not initial_path.is_file():

                return finish(
                    "initial_checkpoint_missing",
                    "Initial checkpoint is unavailable",
                )

            if not candidate_path.is_file():

                return finish(
                    "checkpoint_missing",
                    "Certified checkpoint is unavailable",
                )

            initial_digest = fingerprint_file(
                initial_path
            )

            if (
                initial_digest
                != provenance.initial_checkpoint_digest
            ):

                return finish(
                    "initial_checkpoint_mismatch",
                    "Initial checkpoint contents changed",
                )

            if candidate_path == initial_path:

                candidate_digest = initial_digest

            else:

                candidate_digest = fingerprint_file(
                    candidate_path
                )

            if (
                candidate_digest
                != certificate.checkpoint_digest
            ):

                return finish(
                    "checkpoint_mismatch",
                    "Certified checkpoint contents changed",
                )

            final_provenance = (
                self.provenance_provider()
            )

            if final_provenance != provenance:

                return finish(
                    "provenance_changed",
                    "Provenance changed during validation",
                )

            if torch.cuda.is_initialized():

                return finish(
                    "unsupported_environment",
                    "CUDA initialized during validation",
                )

            return finish("valid")

        except FileNotFoundError as error:

            return finish(
                "checkpoint_missing",
                str(error),
            )

        except StateChangedError as error:

            return finish(
                "checkpoint_changed",
                str(error),
            )

        except Exception as error:

            return finish(
                "validation_error",
                f"{type(error).__name__}: {error}",
            )