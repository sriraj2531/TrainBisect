"""Versioned metadata for independently verified replay prefixes."""

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import re
from collections.abc import Mapping


SCHEMA_VERSION = 1

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _validate_digest(name: str, value: str) -> None:
    """Validate a canonical SHA-256 hexadecimal digest."""

    if (
        not isinstance(value, str)
        or _SHA256_PATTERN.fullmatch(value) is None
    ):
        raise ValueError(
            f"{name} must be a lowercase SHA-256 digest"
        )


def _validate_identifier(name: str, value: str) -> None:
    """Validate a nonempty identifier."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{name} must be a nonempty string"
        )


def _validate_step(name: str, value: int) -> None:
    """Reject invalid and boolean step values."""

    if type(value) is not int or value < 0:
        raise ValueError(
            f"{name} must be a nonnegative integer"
        )


def canonical_digest(payload: Mapping) -> str:
    """Hash JSON-compatible metadata deterministically."""

    if not isinstance(payload, Mapping):
        raise TypeError(
            "Digest payload must be a mapping"
        )

    encoded = json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ReplayProvenance:
    """Identity of the replay environment and its inputs.

    Digests must be supplied by the provenance collection
    layer. This structure does not independently establish
    their completeness or authenticity.
    """

    run_id: str

    initial_checkpoint_digest: str

    training_config_digest: str

    batch_plan_digest: str

    replay_environment_digest: str

    failure_policy_digest: str

    def __post_init__(self) -> None:

        _validate_identifier(
            "run_id",
            self.run_id,
        )

        for field in fields(self):

            if field.name == "run_id":
                continue

            _validate_digest(
                field.name,
                getattr(self, field.name),
            )

    def to_dict(self) -> dict:

        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        payload: Mapping,
    ) -> "ReplayProvenance":

        if not isinstance(payload, Mapping):
            raise TypeError(
                "Provenance payload must be a mapping"
            )

        expected = {
            field.name
            for field in fields(cls)
        }

        if set(payload) != expected:
            raise ValueError(
                "Invalid replay provenance fields"
            )

        return cls(**dict(payload))

    @property
    def fingerprint(self) -> str:

        return canonical_digest(
            self.to_dict()
        )


@dataclass(frozen=True)
class TrustedPrefixCertificate:
    """Metadata describing a verified healthy replay prefix.

    A certificate covers completed training attempts
    from step 1 through verified_through, inclusive.

    Constructing or deserializing this object does not
    prove that verification actually occurred.
    """

    provenance: ReplayProvenance

    verified_through: int

    checkpoint_step: int

    checkpoint_digest: str

    replay_state_digest: str

    verified_attempts: int

    verification_method: str = "initial_anchored_replay"

    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:

        if (
            type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
        ):
            raise ValueError(
                "Unsupported trusted-prefix schema version"
            )

        if not isinstance(
            self.provenance,
            ReplayProvenance,
        ):
            raise TypeError(
                "Invalid replay provenance"
            )

        _validate_step(
            "verified_through",
            self.verified_through,
        )

        _validate_step(
            "checkpoint_step",
            self.checkpoint_step,
        )

        _validate_step(
            "verified_attempts",
            self.verified_attempts,
        )

        if self.checkpoint_step != self.verified_through:

            raise ValueError(
                "Checkpoint step must equal the "
                "verified prefix boundary"
            )

        if self.verified_attempts != self.verified_through:

            raise ValueError(
                "Every attempt in the prefix "
                "must be accounted for"
            )

        _validate_digest(
            "checkpoint_digest",
            self.checkpoint_digest,
        )

        _validate_digest(
            "replay_state_digest",
            self.replay_state_digest,
        )

        if (
            self.verification_method
            != "initial_anchored_replay"
        ):

            raise ValueError(
                "Unsupported prefix verification method"
            )

        if (
            self.verified_through == 0
            and self.checkpoint_digest
            != self.provenance.initial_checkpoint_digest
        ):

            raise ValueError(
                "Step-zero checkpoint must match "
                "the initial checkpoint"
            )

    @property
    def run_id(self) -> str:

        return self.provenance.run_id

    @property
    def next_step(self) -> int:

        return self.verified_through + 1

    def covers(self, step: int) -> bool:
        """Check whether a training attempt is in the range."""

        _validate_step("step", step)

        return 1 <= step <= self.verified_through

    def to_dict(self) -> dict:

        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        payload: Mapping,
    ) -> "TrustedPrefixCertificate":

        if not isinstance(payload, Mapping):
            raise TypeError(
                "Certificate payload must be a mapping"
            )

        expected = {
            field.name
            for field in fields(cls)
        }

        if set(payload) != expected:

            raise ValueError(
                "Invalid trusted-prefix certificate fields"
            )

        values = dict(payload)

        values["provenance"] = (
            ReplayProvenance.from_dict(
                values["provenance"]
            )
        )

        return cls(**values)

    @property
    def fingerprint(self) -> str:
        """Return a metadata fingerprint, not a signature."""

        return canonical_digest(
            self.to_dict()
        )