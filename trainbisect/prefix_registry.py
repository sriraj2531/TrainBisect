"""Bounded registry for independently verified healthy prefixes."""

from collections import OrderedDict
from dataclasses import dataclass

from .prefix_validation import (
    PrefixValidator,
    PrefixValidationResult,
)

from .prefix_verifier import (
    PrefixVerifier,
    PrefixVerificationResult,
)

from .trusted_prefix import (
    TrustedPrefixCertificate,
)


@dataclass(frozen=True)
class PrefixLookupResult:
    """Result of searching for an eligible verified prefix."""

    status: str

    target_step: int

    certificate: TrustedPrefixCertificate | None = None

    rejected: tuple[PrefixValidationResult, ...] = ()

    @property
    def found(self) -> bool:

        return (
            self.status == "found"
            and self.certificate is not None
        )

    @property
    def prefix_step(self) -> int | None:

        if self.certificate is None:
            return None

        return self.certificate.verified_through


class PrefixRegistry:
    """Store certificates issued by a bound prefix verifier.

    The registry is process-local and intended for sequential,
    trusted application execution.

    Arbitrary external certificates cannot be registered through
    the public API.
    """

    def __init__(
        self,
        verifier: PrefixVerifier,
        *,
        max_entries: int = 16,
    ):

        if type(verifier) is not PrefixVerifier:

            raise TypeError(
                "Registry requires a PrefixVerifier"
            )

        if (
            type(max_entries) is not int
            or max_entries < 0
        ):

            raise ValueError(
                "Maximum entries must be "
                "a nonnegative integer"
            )

        self._verifier = verifier

        self.max_entries = max_entries

        self._validator = PrefixValidator(
            verifier.checkpoint_manager.checkpoint_dir,
            verifier.provenance_provider,
        )

        self._entries: OrderedDict[
            int,
            TrustedPrefixCertificate,
        ] = OrderedDict()

        self._hits = 0

        self._misses = 0

        self._evictions = 0

        self._invalidations = 0

        self._issuances = 0

        self._verification_failures = 0

    def __len__(self) -> int:

        return len(self._entries)

    @property
    def steps(self) -> tuple[int, ...]:

        return tuple(
            sorted(self._entries)
        )

    def _store(
        self,
        certificate: TrustedPrefixCertificate,
    ) -> None:

        if self.max_entries == 0:
            return

        step = certificate.verified_through

        self._entries[step] = certificate

        self._entries.move_to_end(step)

        while len(self._entries) > self.max_entries:

            self._entries.popitem(last=False)

            self._evictions += 1

    def verify_and_register(
        self,
        target_step: int,
    ) -> PrefixVerificationResult:
        """Independently verify a prefix before storing it."""

        result = self._verifier.verify_prefix(
            target_step
        )

        if not result.verified:

            self._verification_failures += 1

            self.invalidate(target_step)

            return result

        certificate = result.certificate

        if (
            certificate is None
            or certificate.verified_through != target_step
            or result.replayed_steps != target_step
            or result.first_anomaly is not None
        ):

            self._verification_failures += 1

            self.invalidate(target_step)

            return PrefixVerificationResult(
                status="invalid_verification_result",

                requested_step=target_step,

                replayed_steps=result.replayed_steps,

                duration_ms=result.duration_ms,

                note=(
                    "Verification result does not establish "
                    "the requested healthy prefix"
                ),
            )

        validation = self._validator.validate(
            certificate
        )

        if not validation.valid:

            self._verification_failures += 1

            self.invalidate(target_step)

            return PrefixVerificationResult(
                status="certificate_validation_failed",

                requested_step=target_step,

                replayed_steps=result.replayed_steps,

                duration_ms=result.duration_ms,

                note=(
                    f"{validation.status}: "
                    f"{validation.note}"
                ),
            )

        self._issuances += 1

        self._store(certificate)

        return result

    def invalidate(self, step: int) -> bool:
        """Remove a specific registered certificate."""

        if type(step) is not int or step < 0:

            raise ValueError(
                "Prefix step must be a nonnegative integer"
            )

        if step not in self._entries:

            return False

        del self._entries[step]

        self._invalidations += 1

        return True

    def invalidate_all(self) -> int:
        """Remove every registered certificate."""

        removed = len(self._entries)

        self._entries.clear()

        self._invalidations += removed

        return removed

    def validate_all(
        self,
    ) -> tuple[PrefixValidationResult, ...]:
        """Revalidate all registered certificates."""

        results = []

        for step in tuple(self._entries):

            certificate = self._entries[step]

            result = self._validator.validate(
                certificate
            )

            results.append(result)

            if not result.valid:

                self.invalidate(step)

        return tuple(results)

    def find_nearest(
        self,
        target_step: int,
    ) -> PrefixLookupResult:
        """Find the largest valid prefix before target_step.

        The target attempt itself must not be skipped.
        Step-zero certificates provide no replay savings.
        """

        if (
            type(target_step) is not int
            or target_step < 0
        ):

            raise ValueError(
                "Target step must be a nonnegative integer"
            )

        candidates = sorted(
            (
                step
                for step in self._entries
                if 0 < step < target_step
            ),
            reverse=True,
        )

        rejected = []

        for step in candidates:

            certificate = self._entries[step]

            validation = self._validator.validate(
                certificate
            )

            if not validation.valid:

                rejected.append(validation)

                self.invalidate(step)

                continue

            self._entries.move_to_end(step)

            self._hits += 1

            return PrefixLookupResult(
                status="found",

                target_step=target_step,

                certificate=certificate,

                rejected=tuple(rejected),
            )

        self._misses += 1

        return PrefixLookupResult(
            status="not_found",

            target_step=target_step,

            rejected=tuple(rejected),
        )

    def statistics(self) -> dict:

        lookups = self._hits + self._misses

        return {
            "entries": len(self._entries),

            "max_entries": self.max_entries,

            "hits": self._hits,

            "misses": self._misses,

            "evictions": self._evictions,

            "invalidations": self._invalidations,

            "issuances": self._issuances,

            "verification_failures": (
                self._verification_failures
            ),

            "hit_rate": (
                self._hits / lookups
                if lookups
                else 0.0
            ),
        }

    def reset_statistics(self) -> None:

        self._hits = 0

        self._misses = 0

        self._evictions = 0

        self._invalidations = 0

        self._issuances = 0

        self._verification_failures = 0