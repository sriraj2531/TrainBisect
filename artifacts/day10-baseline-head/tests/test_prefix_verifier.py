"""Tests for independent healthy-prefix verification."""

from dataclasses import replace

import pytest
import torch

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    FAILURE_STEP,
    RUN_ID,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager

from trainbisect.prefix_verifier import (
    PrefixVerifier,
    PrefixVerificationResult,
)

from trainbisect.replay import preserve_cpu_rng

from trainbisect.replay_provenance import (
    build_replay_provenance,
)

from trainbisect.state_fingerprint import (
    fingerprint_file,
    fingerprint_state,
)


@pytest.fixture
def workload(tmp_path):

    with preserve_cpu_rng():

        manager = CheckpointManager(
            tmp_path / "checkpoints",
            interval=CHECKPOINT_INTERVAL,
            cache_max_entries=4,
        )

        observed_failure = train_and_checkpoint(
            manager
        )

        assert observed_failure == FAILURE_STEP

        options = {
            "run_id": RUN_ID,

            "initial_checkpoint": (
                manager.checkpoint_dir
                / "checkpoint_000000.pt"
            ),

            "training_config": {
                "model": "demo-mlp",
                "optimizer": "Adam",
                "learning_rate": 0.001,
            },

            "batch_plan": {
                "seed": 42,
                "failure_step": FAILURE_STEP,
                "batch_size": 16,
            },

            "failure_policy": {
                "severity": [
                    "error",
                    "critical",
                ],
            },

            "implementation_manifest": {
                "implementation": (
                    "bisection-demo-test"
                ),
            },
        }

        def provenance_provider():

            return build_replay_provenance(
                **options
            )

        yield (
            manager,
            provenance_provider,
        )


def create_verifier(
    workload,
    *,
    budget=None,
    factory=create_context,
    provider=None,
):

    manager, default_provider = workload

    return PrefixVerifier(
        manager,

        factory,

        provenance_provider=(
            default_provider
            if provider is None
            else provider
        ),

        max_replayed_steps=budget,
    )


def checkpoint_path(workload, step):

    manager, _ = workload

    return (
        manager.checkpoint_dir
        / f"checkpoint_{step:06d}.pt"
    )


def read_checkpoint(path):

    # Trusted local test fixture only.
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )


def test_result_without_certificate():

    result = PrefixVerificationResult(
        status="state_mismatch",
        requested_step=10,
    )

    assert not result.verified

    assert result.certificate is None


@pytest.mark.parametrize(
    "step",
    [0, 10, 20, 50, 70],
)
def test_verified_prefix(workload, step):

    verifier = create_verifier(workload)

    result = verifier.verify_prefix(step)

    assert result.verified, result.note

    assert result.status == "verified"

    assert result.replayed_steps == step

    assert result.first_anomaly is None

    certificate = result.certificate

    assert certificate.verified_through == step

    assert certificate.checkpoint_step == step

    assert certificate.verified_attempts == step

    assert certificate.next_step == step + 1

    assert certificate.run_id == RUN_ID


def test_checkpoint_digest_binding(workload):

    verifier = create_verifier(workload)

    result = verifier.verify_prefix(20)

    assert result.verified, result.note

    assert (
        result.certificate.checkpoint_digest
        == fingerprint_file(
            checkpoint_path(workload, 20)
        )
    )


def test_provenance_binding(workload):

    _, provider = workload

    verifier = create_verifier(workload)

    result = verifier.verify_prefix(20)

    assert result.verified, result.note

    assert (
        result.certificate.provenance
        == provider()
    )


def test_repeatable_certificate(workload):

    first = create_verifier(
        workload
    ).verify_prefix(20)

    second = create_verifier(
        workload
    ).verify_prefix(20)

    assert first.verified, first.note

    assert second.verified, second.note

    assert first.certificate == second.certificate


def test_missing_candidate_checkpoint(workload):

    result = create_verifier(
        workload
    ).verify_prefix(11)

    assert (
        result.status
        == "checkpoint_unavailable"
    )

    assert result.certificate is None


def test_missing_initial_checkpoint(workload):

    checkpoint_path(
        workload,
        0,
    ).unlink()

    result = create_verifier(
        workload
    ).verify_prefix(10)

    assert (
        result.status
        == "checkpoint_unavailable"
    )

    assert result.certificate is None


def test_corrupted_candidate_checkpoint(workload):

    path = checkpoint_path(workload, 10)

    path.write_bytes(b"invalid checkpoint")

    result = create_verifier(
        workload
    ).verify_prefix(10)

    assert not result.verified

    assert result.certificate is None


def test_wrong_checkpoint_step(workload):

    path = checkpoint_path(workload, 10)

    checkpoint = read_checkpoint(path)

    checkpoint["step"] = 9

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(10)

    assert not result.verified

    assert result.certificate is None


def test_missing_anomaly_metadata(workload):

    path = checkpoint_path(workload, 10)

    checkpoint = read_checkpoint(path)

    del checkpoint["first_anomaly"]

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(10)

    assert not result.verified

    assert result.certificate is None


def test_checkpoint_with_anomaly(workload):

    path = checkpoint_path(workload, 10)

    checkpoint = read_checkpoint(path)

    checkpoint["first_anomaly"] = 5

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(10)

    assert not result.verified

    assert result.certificate is None


def test_modified_model_state(workload):

    path = checkpoint_path(workload, 20)

    checkpoint = read_checkpoint(path)

    weights = next(
        iter(
            checkpoint[
                "model_state_dict"
            ].values()
        )
    )

    weights.add_(1.0)

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(20)

    assert result.status == "state_mismatch"

    assert result.certificate is None


def test_modified_optimizer_state(workload):

    path = checkpoint_path(workload, 20)

    checkpoint = read_checkpoint(path)

    checkpoint[
        "optimizer_state_dict"
    ]["param_groups"][0]["lr"] = 0.5

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(20)

    assert result.status == "state_mismatch"

    assert result.certificate is None


def test_modified_rng_state(workload):

    path = checkpoint_path(workload, 20)

    checkpoint = read_checkpoint(path)

    generator = torch.Generator()

    generator.manual_seed(999)

    checkpoint["torch_rng_state"] = (
        generator.get_state()
    )

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(20)

    assert result.status == "state_mismatch"

    assert result.certificate is None


def test_modified_training_mode(workload):

    path = checkpoint_path(workload, 20)

    checkpoint = read_checkpoint(path)

    checkpoint["model_training"] = False

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(20)

    assert result.status == "state_mismatch"

    assert result.certificate is None


def test_failure_inside_prefix(workload):

    # Introduce an earlier failure in replay.
    # An existing healthy checkpoint must not
    # hide this newly reproduced failure.

    verifier = create_verifier(
        workload,
        factory=lambda: create_context(
            failure_step=7
        ),
    )

    result = verifier.verify_prefix(20)

    assert result.status == "failure_detected"

    assert result.first_anomaly == 7

    assert result.replayed_steps == 7

    assert result.certificate is None


def test_budget_exhaustion(workload):

    verifier = create_verifier(
        workload,
        budget=5,
    )

    result = verifier.verify_prefix(20)

    assert (
        result.status
        == "replay_budget_exhausted"
    )

    assert result.replayed_steps == 5

    assert result.certificate is None


def test_exact_budget(workload):

    verifier = create_verifier(
        workload,
        budget=20,
    )

    result = verifier.verify_prefix(20)

    assert result.verified, result.note

    assert result.replayed_steps == 20


def test_zero_budget(workload):

    verifier = create_verifier(
        workload,
        budget=0,
    )

    result = verifier.verify_prefix(10)

    assert (
        result.status
        == "replay_budget_exhausted"
    )

    assert result.replayed_steps == 0


def test_zero_prefix_with_zero_budget(workload):

    verifier = create_verifier(
        workload,
        budget=0,
    )

    result = verifier.verify_prefix(0)

    assert result.verified, result.note

    assert result.replayed_steps == 0


def test_wrong_run_identity(workload):

    def factory():

        context = create_context()

        context.run_id = "different-run"

        return context

    verifier = create_verifier(
        workload,
        factory=factory,
    )

    result = verifier.verify_prefix(10)

    assert (
        result.status
        == "provenance_mismatch"
    )

    assert result.certificate is None


def test_initial_checkpoint_provenance_mismatch(
    workload,
):

    _, provider = workload

    provenance = provider()

    incorrect = replace(
        provenance,
        initial_checkpoint_digest="0" * 64,
    )

    verifier = create_verifier(
        workload,
        provider=lambda: incorrect,
    )

    result = verifier.verify_prefix(10)

    assert (
        result.status
        == "provenance_mismatch"
    )


def test_provenance_changes_during_verification(
    workload,
):

    _, provider = workload

    original = provider()

    modified = replace(
        original,
        training_config_digest="0" * 64,
    )

    values = iter([
        original,
        modified,
    ])

    verifier = create_verifier(
        workload,
        provider=lambda: next(values),
    )

    result = verifier.verify_prefix(10)

    assert (
        result.status
        == "provenance_mismatch"
    )

    assert result.certificate is None


def test_candidate_changes_during_verification(
    workload,
):

    path = checkpoint_path(workload, 20)

    def factory():

        context = create_context()

        with path.open("ab") as handle:

            handle.write(b"changed")

        return context

    verifier = create_verifier(
        workload,
        factory=factory,
    )

    result = verifier.verify_prefix(20)

    assert (
        result.status
        == "checkpoint_changed"
    )

    assert result.certificate is None


def test_unsupported_extra_state(workload):

    path = checkpoint_path(workload, 10)

    checkpoint = read_checkpoint(path)

    checkpoint["extra_state"] = {
        "custom_counter": 10,
    }

    torch.save(checkpoint, path)

    result = create_verifier(
        workload
    ).verify_prefix(10)

    assert (
        result.status
        == "unsupported_state"
    )


def test_rng_preserved(workload):

    import random
    import numpy as np

    def rng_digest():

        return fingerprint_state({
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        })

    verifier = create_verifier(workload)

    before = rng_digest()

    result = verifier.verify_prefix(20)

    after = rng_digest()

    assert result.verified, result.note

    assert before == after


def test_rng_preserved_on_budget_failure(workload):

    verifier = create_verifier(
        workload,
        budget=5,
    )

    before = torch.get_rng_state().clone()

    result = verifier.verify_prefix(20)

    assert not result.verified

    assert torch.equal(
        before,
        torch.get_rng_state(),
    )


@pytest.mark.parametrize(
    "step",
    [-1, True, 1.5, None],
)
def test_invalid_target_step(workload, step):

    verifier = create_verifier(workload)

    with pytest.raises(ValueError):

        verifier.verify_prefix(step)


@pytest.mark.parametrize(
    "budget",
    [-1, True, 1.5],
)
def test_invalid_budget(workload, budget):

    with pytest.raises(ValueError):

        create_verifier(
            workload,
            budget=budget,
        )


def test_duration_recorded(workload):

    result = create_verifier(
        workload
    ).verify_prefix(10)

    assert result.duration_ms >= 0


def test_budget_is_cumulative(workload):

    verifier = create_verifier(
        workload,
        budget=15,
    )

    first = verifier.verify_prefix(10)

    second = verifier.verify_prefix(10)

    assert first.verified, first.note

    assert (
        second.status
        == "replay_budget_exhausted"
    )

    assert second.replayed_steps == 5