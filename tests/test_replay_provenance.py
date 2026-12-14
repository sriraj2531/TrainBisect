"""Tests for replay provenance and checkpoint state binding."""

import random

import numpy as np
import pytest
import torch

from examples.bisection_demo import create_context

from trainbisect.checkpoint import CheckpointManager

from trainbisect.replay import preserve_cpu_rng

from trainbisect.replay_provenance import (
    build_replay_provenance,
    checkpoint_replay_state,
    collect_replay_environment,
    collect_replay_state,
    fingerprint_checkpoint_state,
    fingerprint_replay_context,
)


@pytest.fixture
def context():

    with preserve_cpu_rng():

        random.seed(42)

        np.random.seed(42)

        torch.manual_seed(42)

        yield create_context()


@pytest.fixture
def provenance_options(tmp_path):

    initial = tmp_path / "checkpoint_000000.pt"

    initial.write_bytes(
        b"test initial checkpoint"
    )

    return {
        "run_id": "test-run",

        "initial_checkpoint": initial,

        "training_config": {
            "learning_rate": 0.001,
            "optimizer": "Adam",
        },

        "batch_plan": {
            "dataset_digest": "a" * 64,
            "seed": 42,
            "batch_size": 32,
        },

        "failure_policy": {
            "severity": [
                "error",
                "critical",
            ],
        },

        "implementation_manifest": {
            "revision": "test-revision",
        },

        "environment": {
            "device": "cpu",
            "version": "test",
        },
    }


def test_collect_state(context):

    state = collect_replay_state(context)

    assert "model_state_dict" in state

    assert "optimizer_state_dict" in state

    assert "detector_state_dict" in state

    assert "python_rng_state" in state

    assert "numpy_rng_state" in state

    assert "torch_rng_state" in state

    assert "module_training" in state


def test_context_fingerprint_stability(context):

    assert fingerprint_replay_context(
        context
    ) == fingerprint_replay_context(
        context
    )


def test_model_parameter_change(context):

    original = fingerprint_replay_context(
        context
    )

    with torch.no_grad():

        parameter = next(
            context.model.parameters()
        )

        parameter.add_(1.0)

    assert fingerprint_replay_context(
        context
    ) != original


def test_optimizer_configuration_change(context):

    original = fingerprint_replay_context(
        context
    )

    context.optimizer.param_groups[0]["lr"] *= 2

    assert fingerprint_replay_context(
        context
    ) != original


def test_model_training_mode_change(context):

    original = fingerprint_replay_context(
        context
    )

    context.model.eval()

    assert fingerprint_replay_context(
        context
    ) != original


def test_python_rng_change(context):

    original = fingerprint_replay_context(
        context
    )

    random.random()

    assert fingerprint_replay_context(
        context
    ) != original


def test_numpy_rng_change(context):

    original = fingerprint_replay_context(
        context
    )

    np.random.random()

    assert fingerprint_replay_context(
        context
    ) != original


def test_torch_rng_change(context):

    original = fingerprint_replay_context(
        context
    )

    torch.rand(1)

    assert fingerprint_replay_context(
        context
    ) != original


def test_extra_state_change(context):

    first = fingerprint_replay_context(
        context,
        extra_state={"epoch": 1},
    )

    second = fingerprint_replay_context(
        context,
        extra_state={"epoch": 2},
    )

    assert first != second


def test_invalid_extra_state(context):

    with pytest.raises(TypeError):

        collect_replay_state(
            context,
            extra_state=[1, 2],
        )


def test_checkpoint_state_equivalence(
    tmp_path,
    context,
):

    manager = CheckpointManager(tmp_path)

    path = manager.save(
        context.model,
        context.optimizer,
        context.detector,
        step=0,
        first_anomaly=None,
        scheduler=context.scheduler,
    )

    # Trusted checkpoint created locally by this test.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    assert fingerprint_checkpoint_state(
        checkpoint
    ) == fingerprint_replay_context(
        context
    )


def test_checkpoint_metadata_excluded(context):

    state = collect_replay_state(context)

    first = {
        **state,
        "step": 0,
        "config_ref": "config.json",
    }

    second = {
        **state,
        "step": 10,
        "config_ref": "different.json",
    }

    assert fingerprint_checkpoint_state(
        first
    ) == fingerprint_checkpoint_state(
        second
    )


def test_checkpoint_missing_state(context):

    state = collect_replay_state(context)

    del state["torch_rng_state"]

    with pytest.raises(ValueError):

        checkpoint_replay_state(state)


def test_invalid_checkpoint_mapping():

    with pytest.raises(TypeError):

        checkpoint_replay_state([])


def test_environment_collection():

    environment = collect_replay_environment()

    assert "python_version" in environment

    assert "torch_version" in environment

    assert "numpy_version" in environment

    assert "deterministic_algorithms" in environment

    assert "fingerprint_version" in environment


def test_provenance_creation(provenance_options):

    provenance = build_replay_provenance(
        **provenance_options
    )

    assert provenance.run_id == "test-run"

    assert len(provenance.fingerprint) == 64


def test_provenance_stability(provenance_options):

    first = build_replay_provenance(
        **provenance_options
    )

    second = build_replay_provenance(
        **provenance_options
    )

    assert first == second


def test_initial_checkpoint_change(
    provenance_options,
):

    first = build_replay_provenance(
        **provenance_options
    )

    provenance_options[
        "initial_checkpoint"
    ].write_bytes(b"changed checkpoint")

    second = build_replay_provenance(
        **provenance_options
    )

    assert (
        first.initial_checkpoint_digest
        != second.initial_checkpoint_digest
    )


@pytest.mark.parametrize(
    "field,digest_field",
    [
        (
            "training_config",
            "training_config_digest",
        ),
        (
            "batch_plan",
            "batch_plan_digest",
        ),
        (
            "failure_policy",
            "failure_policy_digest",
        ),
        (
            "implementation_manifest",
            "replay_environment_digest",
        ),
        (
            "environment",
            "replay_environment_digest",
        ),
    ],
)
def test_provenance_manifest_changes(
    provenance_options,
    field,
    digest_field,
):

    first = build_replay_provenance(
        **provenance_options
    )

    provenance_options[field]["changed"] = True

    second = build_replay_provenance(
        **provenance_options
    )

    assert getattr(first, digest_field) != (
        getattr(second, digest_field)
    )

    assert first.fingerprint != second.fingerprint


@pytest.mark.parametrize(
    "field",
    [
        "training_config",
        "batch_plan",
        "failure_policy",
        "implementation_manifest",
        "environment",
    ],
)
def test_empty_manifest(
    provenance_options,
    field,
):

    provenance_options[field] = {}

    with pytest.raises(ValueError):

        build_replay_provenance(
            **provenance_options
        )


@pytest.mark.parametrize(
    "field",
    [
        "training_config",
        "batch_plan",
        "failure_policy",
        "implementation_manifest",
        "environment",
    ],
)
def test_invalid_manifest(
    provenance_options,
    field,
):

    provenance_options[field] = "invalid"

    with pytest.raises(TypeError):

        build_replay_provenance(
            **provenance_options
        )


def test_missing_initial_checkpoint(
    provenance_options,
):

    provenance_options[
        "initial_checkpoint"
    ].unlink()

    with pytest.raises(FileNotFoundError):

        build_replay_provenance(
            **provenance_options
        )


def test_automatic_environment_collection(
    provenance_options,
):

    provenance_options["environment"] = None

    provenance = build_replay_provenance(
        **provenance_options
    )

    assert len(
        provenance.replay_environment_digest
    ) == 64