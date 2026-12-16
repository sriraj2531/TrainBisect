"""Tests for experimental certified-prefix replay."""

import pytest
import torch

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    FAILURE_STEP,
    RUN_ID,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import (
    CheckpointManager,
)

from trainbisect.prefix_registry import (
    PrefixRegistry,
)

from trainbisect.prefix_verifier import (
    PrefixVerifier,
)

from trainbisect.prefix_replay import (
    CertifiedPrefixReplayEngine,
    PrefixReplayResult,
)

from trainbisect.replay import (
    ReplayEngine,
    preserve_cpu_rng,
)

from trainbisect.replay_provenance import (
    build_replay_provenance,
)


@pytest.fixture
def workload(tmp_path):

    with preserve_cpu_rng():

        manager = CheckpointManager(
            tmp_path / "checkpoints",

            interval=CHECKPOINT_INTERVAL,

            cache_max_entries=4,
        )

        failure = train_and_checkpoint(manager)

        assert failure == FAILURE_STEP

        options = {
            "run_id": RUN_ID,

            "initial_checkpoint": (
                manager.checkpoint_dir
                / "checkpoint_000000.pt"
            ),

            "training_config": {
                "model": "demo-mlp",
                "optimizer": "Adam",
            },

            "batch_plan": {
                "seed": 42,
                "failure_step": FAILURE_STEP,
            },

            "failure_policy": {
                "severity": [
                    "error",
                    "critical",
                ],
            },

            "implementation_manifest": {
                "implementation": "prefix-replay-test",
            },
        }

        def provider():

            return build_replay_provenance(
                **options
            )

        verifier = PrefixVerifier(
            manager,

            create_context,

            provenance_provider=provider,
        )

        registry = PrefixRegistry(verifier)

        yield {
            "manager": manager,

            "verifier": verifier,

            "registry": registry,

            "options": options,
        }


def register(workload, step):

    result = workload[
        "registry"
    ].verify_and_register(step)

    assert result.verified, result.note

    return result.certificate


def make_engine(workload, budget=None):

    return CertifiedPrefixReplayEngine(
        workload["registry"],

        max_replayed_steps=budget,
    )


def checkpoint_path(workload, step):

    return (
        workload["manager"].checkpoint_dir
        / f"checkpoint_{step:06d}.pt"
    )


def test_no_eligible_prefix(workload):

    engine = make_engine(workload)

    result = engine.replay_from_prefix(73)

    assert result.status == "no_eligible_prefix"

    assert not result.completed

    assert result.replayed_steps == 0


def test_replay_from_step_70(workload):

    register(workload, 70)

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert result.first_anomaly == 73

    assert result.last_completed_step == 72

    assert result.reused_steps == 70

    assert result.replayed_steps == 3

    assert result.checkpoint_restorations == 1


@pytest.mark.parametrize(
    "prefix",
    [10, 20, 40, 60, 70],
)
def test_replay_from_multiple_prefixes(
    workload,
    prefix,
):

    register(workload, prefix)

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert result.first_anomaly == 73

    assert result.last_completed_step == 72

    assert result.reused_steps == prefix

    assert result.replayed_steps == (
        73 - prefix
    )


def test_nearest_certificate_selected(workload):

    register(workload, 20)

    register(workload, 40)

    register(workload, 70)

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert result.reused_steps == 70


def test_healthy_target(workload):

    register(workload, 20)

    result = make_engine(
        workload
    ).replay_from_prefix(25)

    assert result.completed, result.note

    assert result.first_anomaly is None

    assert result.last_completed_step == 25

    assert result.replayed_steps == 5


def test_failure_before_target(workload):

    register(workload, 70)

    result = make_engine(
        workload
    ).replay_from_prefix(80)

    assert result.completed, result.note

    assert result.first_anomaly == 73

    assert result.last_completed_step == 72

    assert result.replayed_steps == 3


def test_target_attempt_not_skipped(workload):

    register(workload, 20)

    register(workload, 30)

    result = make_engine(
        workload
    ).replay_from_prefix(30)

    assert result.completed, result.note

    assert result.reused_steps == 20

    assert result.replayed_steps == 10


def test_exact_certified_checkpoint_used(
    workload,
    monkeypatch,
):

    register(workload, 70)

    manager = workload["manager"]

    original_restore = manager.restore

    restored_paths = []

    def tracked_restore(path, *args, **kwargs):

        restored_paths.append(path)

        return original_restore(
            path,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        manager,
        "restore",
        tracked_restore,
    )

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert restored_paths == [
        checkpoint_path(workload, 70)
    ]


def test_modified_checkpoint_rejected(workload):

    register(workload, 70)

    checkpoint_path(
        workload,
        70,
    ).write_bytes(b"modified")

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert not result.completed

    assert result.status == "no_eligible_prefix"

    assert len(workload["registry"]) == 0


def test_missing_checkpoint_rejected(workload):

    register(workload, 70)

    checkpoint_path(
        workload,
        70,
    ).unlink()

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert not result.completed

    assert result.status == "no_eligible_prefix"


def test_earlier_certificate_selected(workload):

    register(workload, 40)

    register(workload, 70)

    checkpoint_path(
        workload,
        70,
    ).unlink()

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert result.reused_steps == 40

    assert result.replayed_steps == 33


def test_provenance_change_rejected(workload):

    register(workload, 70)

    workload["options"][
        "training_config"
    ]["optimizer"] = "SGD"

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert not result.completed

    assert result.status == "no_eligible_prefix"


def test_restored_state_mismatch(
    workload,
    monkeypatch,
):

    register(workload, 70)

    manager = workload["manager"]

    original_restore = manager.restore

    def modified_restore(
        path,
        model,
        optimizer,
        detector,
        **kwargs,
    ):

        result = original_restore(
            path,

            model,

            optimizer,

            detector,

            **kwargs,
        )

        with torch.no_grad():

            next(
                model.parameters()
            ).add_(1.0)

        return result

    monkeypatch.setattr(
        manager,
        "restore",
        modified_restore,
    )

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert not result.completed

    assert result.status == "prefix_replay_error"

    assert "Restored training state" in result.note

    assert len(workload["registry"]) == 0


def test_checkpoint_changes_during_restore(
    workload,
    monkeypatch,
):

    register(workload, 70)

    manager = workload["manager"]

    original_restore = manager.restore

    def modified_restore(path, *args, **kwargs):

        result = original_restore(
            path,
            *args,
            **kwargs,
        )

        with path.open("ab") as handle:

            handle.write(b"changed")

        return result

    monkeypatch.setattr(
        manager,
        "restore",
        modified_restore,
    )

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert not result.completed

    assert result.status == "prefix_replay_error"

    assert len(workload["registry"]) == 0


def test_exact_replay_budget(workload):

    register(workload, 70)

    result = make_engine(
        workload,
        budget=3,
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert result.replayed_steps == 3


def test_insufficient_replay_budget(workload):

    register(workload, 70)

    result = make_engine(
        workload,
        budget=2,
    ).replay_from_prefix(73)

    assert not result.completed

    assert result.status == (
        "replay_budget_exhausted"
    )

    assert result.replayed_steps == 2

    # Budget exhaustion alone does not establish
    # that the certificate is invalid.
    assert len(workload["registry"]) == 1


def test_zero_replay_budget(workload):

    register(workload, 70)

    result = make_engine(
        workload,
        budget=0,
    ).replay_from_prefix(73)

    assert result.status == (
        "replay_budget_exhausted"
    )

    assert result.replayed_steps == 0


def test_cumulative_replay_budget(workload):

    register(workload, 70)

    engine = make_engine(
        workload,
        budget=5,
    )

    first = engine.replay_from_prefix(73)

    second = engine.replay_from_prefix(73)

    assert first.completed, first.note

    assert first.replayed_steps == 3

    assert second.status == (
        "replay_budget_exhausted"
    )

    assert second.replayed_steps == 2


@pytest.mark.parametrize(
    "prefix",
    [10, 40, 70],
)
def test_anchored_boundary_parity(
    workload,
    prefix,
):

    register(workload, prefix)

    anchored_engine = ReplayEngine(
        workload["manager"],

        create_context,
    )

    anchored = anchored_engine.replay_to(
        73,
        from_initial=True,
    )

    optimized = make_engine(
        workload
    ).replay_from_prefix(73)

    assert optimized.completed, optimized.note

    assert (
        optimized.first_anomaly
        == anchored.first_anomaly
    )

    assert (
        optimized.last_completed_step
        == anchored.last_completed_step
    )

    assert (
        optimized.replayed_steps
        + optimized.reused_steps
        == anchored.replayed_steps
    )


def test_rng_preserved(workload):

    register(workload, 70)

    before = torch.get_rng_state().clone()

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert torch.equal(
        before,
        torch.get_rng_state(),
    )


def test_reduction_ratio(workload):

    register(workload, 70)

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.completed, result.note

    assert result.reduction_ratio == (
        pytest.approx(70 / 73)
    )


def test_duration_recorded(workload):

    register(workload, 70)

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert result.duration_ms >= 0


def test_result_without_replay():

    result = PrefixReplayResult(
        status="no_eligible_prefix",

        target_step=73,
    )

    assert not result.completed

    assert result.first_anomaly is None

    assert result.last_completed_step is None

    assert result.reduction_ratio == 0.0


def test_context_factory_binding_changed(
    workload,
):

    register(workload, 70)

    engine = make_engine(workload)

    engine.context_factory = (
        lambda: create_context()
    )

    result = engine.replay_from_prefix(73)

    assert not result.completed

    assert result.status == "prefix_replay_error"


def test_cuda_environment_rejected(
    workload,
    monkeypatch,
):

    register(workload, 70)

    monkeypatch.setattr(
        "torch.cuda.is_initialized",

        lambda: True,
    )

    result = make_engine(
        workload
    ).replay_from_prefix(73)

    assert not result.completed

    assert result.status == "prefix_replay_error"


@pytest.mark.parametrize(
    "step",
    [0, -1, True, 1.5, None],
)
def test_invalid_target(workload, step):

    engine = make_engine(workload)

    with pytest.raises(ValueError):

        engine.replay_from_prefix(step)


@pytest.mark.parametrize(
    "budget",
    [-1, True, 1.5],
)
def test_invalid_budget(workload, budget):

    with pytest.raises(ValueError):

        make_engine(
            workload,
            budget=budget,
        )


def test_invalid_registry():

    with pytest.raises(TypeError):

        CertifiedPrefixReplayEngine(
            object()
        )