"""Tests for trusted-prefix certificate metadata."""

import json

from dataclasses import (
    FrozenInstanceError,
    replace,
)

import pytest

from trainbisect.trusted_prefix import (
    SCHEMA_VERSION,
    ReplayProvenance,
    TrustedPrefixCertificate,
    canonical_digest,
)


@pytest.fixture
def provenance():

    return ReplayProvenance(
        run_id="test-run",

        initial_checkpoint_digest="a" * 64,

        training_config_digest="b" * 64,

        batch_plan_digest="c" * 64,

        replay_environment_digest="d" * 64,

        failure_policy_digest="e" * 64,
    )


@pytest.fixture
def certificate(provenance):

    return TrustedPrefixCertificate(
        provenance=provenance,

        verified_through=100,

        checkpoint_step=100,

        checkpoint_digest="f" * 64,

        replay_state_digest="1" * 64,

        verified_attempts=100,
    )


def test_canonical_digest_order():

    first = {"a": 1, "b": 2}

    second = {"b": 2, "a": 1}

    assert canonical_digest(first) == (
        canonical_digest(second)
    )


def test_canonical_digest_nested_order():

    first = {
        "config": {"a": 1, "b": 2}
    }

    second = {
        "config": {"b": 2, "a": 1}
    }

    assert canonical_digest(first) == (
        canonical_digest(second)
    )


def test_canonical_digest_changes():

    assert canonical_digest(
        {"step": 100}
    ) != canonical_digest(
        {"step": 101}
    )


def test_canonical_digest_length():

    assert len(
        canonical_digest({"step": 1})
    ) == 64


def test_digest_rejects_nan():

    with pytest.raises(ValueError):

        canonical_digest({
            "loss": float("nan")
        })


def test_digest_rejects_infinity():

    with pytest.raises(ValueError):

        canonical_digest({
            "loss": float("inf")
        })


def test_digest_rejects_non_mapping():

    with pytest.raises(TypeError):

        canonical_digest([1, 2])


def test_valid_provenance(provenance):

    assert provenance.run_id == "test-run"

    assert len(provenance.fingerprint) == 64


@pytest.mark.parametrize(
    "run_id",
    ["", " ", None, 123],
)
def test_invalid_run_id(provenance, run_id):

    with pytest.raises(ValueError):

        replace(
            provenance,
            run_id=run_id,
        )


@pytest.mark.parametrize(
    "field",
    [
        "initial_checkpoint_digest",
        "training_config_digest",
        "batch_plan_digest",
        "replay_environment_digest",
        "failure_policy_digest",
    ],
)
def test_invalid_provenance_digest(
    provenance,
    field,
):

    with pytest.raises(ValueError):

        replace(
            provenance,
            **{field: "invalid"},
        )


def test_provenance_immutable(provenance):

    with pytest.raises(FrozenInstanceError):

        provenance.run_id = "changed"


def test_provenance_round_trip(provenance):

    restored = ReplayProvenance.from_dict(
        provenance.to_dict()
    )

    assert restored == provenance


def test_provenance_fingerprint_changes(provenance):

    modified = replace(
        provenance,
        training_config_digest="9" * 64,
    )

    assert (
        modified.fingerprint
        != provenance.fingerprint
    )


def test_provenance_missing_field(provenance):

    payload = provenance.to_dict()

    del payload["batch_plan_digest"]

    with pytest.raises(ValueError):

        ReplayProvenance.from_dict(payload)


def test_provenance_unknown_field(provenance):

    payload = provenance.to_dict()

    payload["unknown"] = True

    with pytest.raises(ValueError):

        ReplayProvenance.from_dict(payload)


def test_valid_certificate(certificate):

    assert certificate.verified_through == 100

    assert certificate.checkpoint_step == 100

    assert certificate.verified_attempts == 100

    assert certificate.next_step == 101

    assert certificate.run_id == "test-run"

    assert certificate.schema_version == (
        SCHEMA_VERSION
    )


def test_certificate_immutable(certificate):

    with pytest.raises(FrozenInstanceError):

        certificate.verified_through = 200


@pytest.mark.parametrize(
    "step",
    [1, 50, 100],
)
def test_covered_steps(certificate, step):

    assert certificate.covers(step)


@pytest.mark.parametrize(
    "step",
    [0, 101, 1000],
)
def test_uncovered_steps(certificate, step):

    assert not certificate.covers(step)


@pytest.mark.parametrize(
    "step",
    [-1, 1.5, True, None],
)
def test_invalid_coverage_step(certificate, step):

    with pytest.raises(ValueError):

        certificate.covers(step)


@pytest.mark.parametrize(
    "field",
    [
        "verified_through",
        "checkpoint_step",
        "verified_attempts",
    ],
)
@pytest.mark.parametrize(
    "value",
    [-1, 1.5, True],
)
def test_invalid_certificate_steps(
    certificate,
    field,
    value,
):

    with pytest.raises(ValueError):

        replace(
            certificate,
            **{field: value},
        )


def test_checkpoint_boundary_mismatch(certificate):

    with pytest.raises(ValueError):

        replace(
            certificate,
            checkpoint_step=99,
        )


def test_incomplete_verified_attempts(certificate):

    with pytest.raises(ValueError):

        replace(
            certificate,
            verified_attempts=99,
        )


def test_excess_verified_attempts(certificate):

    with pytest.raises(ValueError):

        replace(
            certificate,
            verified_attempts=101,
        )


@pytest.mark.parametrize(
    "field",
    [
        "checkpoint_digest",
        "replay_state_digest",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        "invalid",
        "a" * 63,
        "A" * 64,
        "g" * 64,
        None,
    ],
)
def test_invalid_certificate_digests(
    certificate,
    field,
    value,
):

    with pytest.raises(ValueError):

        replace(
            certificate,
            **{field: value},
        )


@pytest.mark.parametrize(
    "version",
    [0, 2, True, "1"],
)
def test_invalid_schema_version(
    certificate,
    version,
):

    with pytest.raises(ValueError):

        replace(
            certificate,
            schema_version=version,
        )


def test_invalid_verification_method(certificate):

    with pytest.raises(ValueError):

        replace(
            certificate,
            verification_method="checkpoint_exists",
        )


def test_invalid_provenance_type(certificate):

    with pytest.raises(TypeError):

        replace(
            certificate,
            provenance={},
        )


def test_certificate_round_trip(certificate):

    restored = TrustedPrefixCertificate.from_dict(
        certificate.to_dict()
    )

    assert restored == certificate


def test_certificate_json_round_trip(certificate):

    encoded = json.dumps(
        certificate.to_dict()
    )

    restored = TrustedPrefixCertificate.from_dict(
        json.loads(encoded)
    )

    assert restored == certificate

    assert (
        restored.fingerprint
        == certificate.fingerprint
    )


def test_certificate_fingerprint_changes(certificate):

    modified = replace(
        certificate,
        checkpoint_digest="9" * 64,
    )

    assert (
        modified.fingerprint
        != certificate.fingerprint
    )


def test_certificate_missing_field(certificate):

    payload = certificate.to_dict()

    del payload["checkpoint_digest"]

    with pytest.raises(ValueError):

        TrustedPrefixCertificate.from_dict(
            payload
        )


def test_certificate_unknown_field(certificate):

    payload = certificate.to_dict()

    payload["unknown"] = True

    with pytest.raises(ValueError):

        TrustedPrefixCertificate.from_dict(
            payload
        )


def test_certificate_invalid_nested_provenance(
    certificate,
):

    payload = certificate.to_dict()

    payload["provenance"][
        "failure_policy_digest"
    ] = "invalid"

    with pytest.raises(ValueError):

        TrustedPrefixCertificate.from_dict(
            payload
        )


def test_initial_prefix(provenance):

    certificate = TrustedPrefixCertificate(
        provenance=provenance,

        verified_through=0,

        checkpoint_step=0,

        checkpoint_digest=(
            provenance.initial_checkpoint_digest
        ),

        replay_state_digest="1" * 64,

        verified_attempts=0,
    )

    assert certificate.next_step == 1

    assert not certificate.covers(0)

    assert not certificate.covers(1)


def test_initial_prefix_checkpoint_mismatch(
    provenance,
):

    with pytest.raises(ValueError):

        TrustedPrefixCertificate(
            provenance=provenance,

            verified_through=0,

            checkpoint_step=0,

            checkpoint_digest="f" * 64,

            replay_state_digest="1" * 64,

            verified_attempts=0,
        )