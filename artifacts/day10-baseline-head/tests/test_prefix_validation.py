"""Tests for healthy-prefix certificate revalidation."""

from dataclasses import replace

import pytest

from trainbisect.prefix_validation import (
    PrefixValidator,
    PrefixValidationResult,
)

from trainbisect.state_fingerprint import (
    fingerprint_file,
)

from trainbisect.trusted_prefix import (
    ReplayProvenance,
    TrustedPrefixCertificate,
)


@pytest.fixture
def validation_data(tmp_path):

    initial = (
        tmp_path / "checkpoint_000000.pt"
    )

    candidate = (
        tmp_path / "checkpoint_000020.pt"
    )

    initial.write_bytes(b"initial-state")

    candidate.write_bytes(b"candidate-state")

    provenance = ReplayProvenance(
        run_id="validation-test",

        initial_checkpoint_digest=(
            fingerprint_file(initial)
        ),

        training_config_digest="a" * 64,

        batch_plan_digest="b" * 64,

        replay_environment_digest="c" * 64,

        failure_policy_digest="d" * 64,
    )

    certificate = TrustedPrefixCertificate(
        provenance=provenance,

        verified_through=20,

        checkpoint_step=20,

        checkpoint_digest=(
            fingerprint_file(candidate)
        ),

        replay_state_digest="e" * 64,

        verified_attempts=20,
    )

    return {
        "directory": tmp_path,

        "initial": initial,

        "candidate": candidate,

        "provenance": provenance,

        "certificate": certificate,
    }


def make_validator(data, provider=None):

    if provider is None:

        provider = lambda: data["provenance"]

    return PrefixValidator(
        data["directory"],
        provider,
    )


def test_valid_certificate(validation_data):

    validator = make_validator(validation_data)

    result = validator.validate(
        validation_data["certificate"]
    )

    assert result.valid

    assert result.status == "valid"


def test_result_invalid(validation_data):

    result = PrefixValidationResult(
        status="checkpoint_mismatch",

        certificate=validation_data["certificate"],
    )

    assert not result.valid


def test_candidate_modified(validation_data):

    validation_data["candidate"].write_bytes(
        b"modified"
    )

    result = make_validator(
        validation_data
    ).validate(
        validation_data["certificate"]
    )

    assert result.status == "checkpoint_mismatch"

    assert not result.valid


def test_initial_modified(validation_data):

    validation_data["initial"].write_bytes(
        b"modified-initial"
    )

    result = make_validator(
        validation_data
    ).validate(
        validation_data["certificate"]
    )

    assert (
        result.status
        == "initial_checkpoint_mismatch"
    )


def test_candidate_missing(validation_data):

    validation_data["candidate"].unlink()

    result = make_validator(
        validation_data
    ).validate(
        validation_data["certificate"]
    )

    assert result.status == "checkpoint_missing"


def test_initial_missing(validation_data):

    validation_data["initial"].unlink()

    result = make_validator(
        validation_data
    ).validate(
        validation_data["certificate"]
    )

    assert (
        result.status
        == "initial_checkpoint_missing"
    )


@pytest.mark.parametrize(
    "field",
    [
        "training_config_digest",
        "batch_plan_digest",
        "replay_environment_digest",
        "failure_policy_digest",
        "initial_checkpoint_digest",
    ],
)
def test_provenance_mismatch(
    validation_data,
    field,
):

    modified = replace(
        validation_data["provenance"],
        **{field: "0" * 64},
    )

    validator = make_validator(
        validation_data,
        provider=lambda: modified,
    )

    result = validator.validate(
        validation_data["certificate"]
    )

    assert result.status == "provenance_mismatch"


def test_run_identity_changed(validation_data):

    modified = replace(
        validation_data["provenance"],
        run_id="different-run",
    )

    result = make_validator(
        validation_data,
        provider=lambda: modified,
    ).validate(
        validation_data["certificate"]
    )

    assert result.status == "provenance_mismatch"


def test_provenance_changes_during_validation(
    validation_data,
):

    original = validation_data["provenance"]

    modified = replace(
        original,
        batch_plan_digest="0" * 64,
    )

    values = iter([
        original,
        modified,
    ])

    validator = make_validator(
        validation_data,
        provider=lambda: next(values),
    )

    result = validator.validate(
        validation_data["certificate"]
    )

    assert result.status == "provenance_changed"


def test_invalid_provenance_provider(
    validation_data,
):

    validator = make_validator(
        validation_data,
        provider=lambda: {},
    )

    result = validator.validate(
        validation_data["certificate"]
    )

    assert result.status == "invalid_provenance"


def test_provider_exception(validation_data):

    def provider():

        raise RuntimeError(
            "Provider unavailable"
        )

    validator = make_validator(
        validation_data,
        provider=provider,
    )

    result = validator.validate(
        validation_data["certificate"]
    )

    assert result.status == "validation_error"

    assert "Provider unavailable" in result.note


def test_invalid_provider(validation_data):

    with pytest.raises(TypeError):

        PrefixValidator(
            validation_data["directory"],
            None,
        )


def test_invalid_certificate_type(validation_data):

    validator = make_validator(validation_data)

    with pytest.raises(TypeError):

        validator.validate({})


@pytest.mark.parametrize(
    "step",
    [-1, True, 1.5, None],
)
def test_invalid_checkpoint_step(
    validation_data,
    step,
):

    validator = make_validator(validation_data)

    with pytest.raises(ValueError):

        validator.checkpoint_path(step)


def test_checkpoint_path(validation_data):

    validator = make_validator(validation_data)

    assert validator.checkpoint_path(20) == (
        validation_data["candidate"].resolve()
    )


def test_step_zero_certificate(validation_data):

    provenance = validation_data["provenance"]

    certificate = TrustedPrefixCertificate(
        provenance=provenance,

        verified_through=0,

        checkpoint_step=0,

        checkpoint_digest=(
            provenance.initial_checkpoint_digest
        ),

        replay_state_digest="e" * 64,

        verified_attempts=0,
    )

    result = make_validator(
        validation_data
    ).validate(certificate)

    assert result.valid


def test_validation_does_not_deserialize(
    validation_data,
    monkeypatch,
):

    def forbidden_load(*args, **kwargs):

        pytest.fail(
            "Certificate validation must not "
            "deserialize checkpoint files"
        )

    monkeypatch.setattr(
        "torch.load",
        forbidden_load,
    )

    result = make_validator(
        validation_data
    ).validate(
        validation_data["certificate"]
    )

    assert result.valid


def test_cuda_environment_rejected(
    validation_data,
    monkeypatch,
):

    monkeypatch.setattr(
        "torch.cuda.is_initialized",
        lambda: True,
    )

    result = make_validator(
        validation_data
    ).validate(
        validation_data["certificate"]
    )

    assert (
        result.status
        == "unsupported_environment"
    )