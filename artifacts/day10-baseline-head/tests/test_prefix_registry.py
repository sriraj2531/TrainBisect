"""Tests for the bounded trusted-prefix registry."""

import pytest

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
    PrefixLookupResult,
)

from trainbisect.prefix_verifier import (
    PrefixVerifier,
)

from trainbisect.replay import (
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

        failure = train_and_checkpoint(
            manager
        )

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
                "implementation": "registry-test",
            },
        }

        def provider():

            return build_replay_provenance(
                **options
            )

        yield {
            "manager": manager,

            "provider": provider,

            "options": options,
        }


def make_registry(
    workload,
    *,
    max_entries=16,
    budget=None,
):

    verifier = PrefixVerifier(
        workload["manager"],

        create_context,

        provenance_provider=(
            workload["provider"]
        ),

        max_replayed_steps=budget,
    )

    return PrefixRegistry(
        verifier,

        max_entries=max_entries,
    )


def register(registry, step):

    result = registry.verify_and_register(
        step
    )

    assert result.verified, result.note

    return result.certificate


def checkpoint_path(workload, step):

    return (
        workload["manager"].checkpoint_dir
        / f"checkpoint_{step:06d}.pt"
    )


def test_empty_registry(workload):

    registry = make_registry(workload)

    assert len(registry) == 0

    assert registry.steps == ()


def test_empty_lookup(workload):

    registry = make_registry(workload)

    result = registry.find_nearest(73)

    assert not result.found

    assert result.status == "not_found"

    assert result.prefix_step is None


def test_register_verified_prefix(workload):

    registry = make_registry(workload)

    certificate = register(
        registry,
        20,
    )

    assert len(registry) == 1

    assert registry.steps == (20,)

    assert certificate.verified_through == 20


def test_multiple_certificates(workload):

    registry = make_registry(workload)

    register(registry, 10)

    register(registry, 30)

    register(registry, 20)

    assert registry.steps == (
        10,
        20,
        30,
    )


def test_nearest_prefix(workload):

    registry = make_registry(workload)

    register(registry, 10)

    register(registry, 40)

    register(registry, 70)

    result = registry.find_nearest(73)

    assert result.found

    assert result.prefix_step == 70


def test_target_step_not_skipped(workload):

    registry = make_registry(workload)

    register(registry, 10)

    register(registry, 20)

    result = registry.find_nearest(20)

    assert result.prefix_step == 10


def test_prefix_after_target_not_selected(workload):

    registry = make_registry(workload)

    register(registry, 30)

    result = registry.find_nearest(20)

    assert not result.found


def test_step_zero_not_selected(workload):

    registry = make_registry(workload)

    register(registry, 0)

    result = registry.find_nearest(73)

    assert not result.found

    assert registry.steps == (0,)


def test_zero_target(workload):

    registry = make_registry(workload)

    register(registry, 10)

    assert not registry.find_nearest(0).found


def test_duplicate_registration(workload):

    registry = make_registry(workload)

    register(registry, 20)

    register(registry, 20)

    assert len(registry) == 1

    assert registry.steps == (20,)


def test_registry_capacity(workload):

    registry = make_registry(
        workload,
        max_entries=2,
    )

    register(registry, 10)

    register(registry, 20)

    register(registry, 30)

    assert registry.steps == (20, 30)

    assert (
        registry.statistics()["evictions"]
        == 1
    )


def test_lru_eviction(workload):

    registry = make_registry(
        workload,
        max_entries=2,
    )

    register(registry, 10)

    register(registry, 20)

    assert registry.find_nearest(
        15
    ).prefix_step == 10

    register(registry, 30)

    assert registry.steps == (10, 30)


def test_disabled_registry(workload):

    registry = make_registry(
        workload,
        max_entries=0,
    )

    register(registry, 10)

    assert len(registry) == 0

    assert not registry.find_nearest(73).found


def test_missing_checkpoint_not_registered(
    workload,
):

    registry = make_registry(workload)

    result = registry.verify_and_register(
        11
    )

    assert not result.verified

    assert len(registry) == 0

    assert (
        registry.statistics()[
            "verification_failures"
        ]
        == 1
    )


def test_budget_failure_not_registered(
    workload,
):

    registry = make_registry(
        workload,
        budget=5,
    )

    result = registry.verify_and_register(
        20
    )

    assert (
        result.status
        == "replay_budget_exhausted"
    )

    assert len(registry) == 0


def test_modified_checkpoint_invalidated(
    workload,
):

    registry = make_registry(workload)

    register(registry, 20)

    checkpoint_path(
        workload,
        20,
    ).write_bytes(b"changed")

    result = registry.find_nearest(73)

    assert not result.found

    assert len(registry) == 0

    assert len(result.rejected) == 1

    assert (
        result.rejected[0].status
        == "checkpoint_mismatch"
    )


def test_deleted_checkpoint_invalidated(
    workload,
):

    registry = make_registry(workload)

    register(registry, 20)

    checkpoint_path(
        workload,
        20,
    ).unlink()

    result = registry.find_nearest(73)

    assert not result.found

    assert len(registry) == 0


def test_fallback_to_earlier_certificate(
    workload,
):

    registry = make_registry(workload)

    register(registry, 20)

    register(registry, 40)

    register(registry, 70)

    checkpoint_path(
        workload,
        70,
    ).write_bytes(b"changed")

    result = registry.find_nearest(73)

    assert result.found

    assert result.prefix_step == 40

    assert registry.steps == (20, 40)

    assert len(result.rejected) == 1


def test_multiple_invalid_certificates(
    workload,
):

    registry = make_registry(workload)

    register(registry, 20)

    register(registry, 40)

    register(registry, 70)

    checkpoint_path(workload, 70).unlink()

    checkpoint_path(workload, 40).unlink()

    result = registry.find_nearest(73)

    assert result.prefix_step == 20

    assert len(result.rejected) == 2

    assert registry.steps == (20,)


def test_changed_provenance_invalidates(
    workload,
):

    registry = make_registry(workload)

    register(registry, 10)

    register(registry, 20)

    workload["options"][
        "training_config"
    ]["optimizer"] = "SGD"

    result = registry.find_nearest(73)

    assert not result.found

    assert len(registry) == 0

    assert len(result.rejected) == 2


def test_changed_initial_checkpoint(
    workload,
):

    registry = make_registry(workload)

    register(registry, 20)

    checkpoint_path(
        workload,
        0,
    ).write_bytes(b"changed-initial")

    result = registry.find_nearest(73)

    assert not result.found

    assert len(registry) == 0


def test_manual_invalidation(workload):

    registry = make_registry(workload)

    register(registry, 20)

    assert registry.invalidate(20)

    assert len(registry) == 0

    assert not registry.invalidate(20)


def test_invalidate_all(workload):

    registry = make_registry(workload)

    register(registry, 10)

    register(registry, 20)

    assert registry.invalidate_all() == 2

    assert len(registry) == 0

    assert (
        registry.statistics()["invalidations"]
        == 2
    )


def test_validate_all(workload):

    registry = make_registry(workload)

    register(registry, 10)

    register(registry, 20)

    results = registry.validate_all()

    assert len(results) == 2

    assert all(
        result.valid
        for result in results
    )


def test_validate_all_removes_invalid(
    workload,
):

    registry = make_registry(workload)

    register(registry, 10)

    register(registry, 20)

    checkpoint_path(workload, 20).unlink()

    results = registry.validate_all()

    assert len(results) == 2

    assert sum(
        result.valid
        for result in results
    ) == 1

    assert registry.steps == (10,)


def test_statistics(workload):

    registry = make_registry(workload)

    register(registry, 20)

    registry.find_nearest(73)

    registry.find_nearest(10)

    stats = registry.statistics()

    assert stats["entries"] == 1

    assert stats["issuances"] == 1

    assert stats["hits"] == 1

    assert stats["misses"] == 1

    assert stats["hit_rate"] == 0.5


def test_reset_statistics(workload):

    registry = make_registry(workload)

    register(registry, 20)

    registry.find_nearest(73)

    registry.reset_statistics()

    stats = registry.statistics()

    assert stats["hits"] == 0

    assert stats["misses"] == 0

    assert stats["issuances"] == 0

    assert stats["hit_rate"] == 0.0

    assert stats["entries"] == 1


def test_lookup_result():

    result = PrefixLookupResult(
        status="not_found",

        target_step=73,
    )

    assert not result.found

    assert result.prefix_step is None


@pytest.mark.parametrize(
    "capacity",
    [-1, True, 1.5, None],
)
def test_invalid_capacity(
    workload,
    capacity,
):

    with pytest.raises(ValueError):

        make_registry(
            workload,
            max_entries=capacity,
        )


@pytest.mark.parametrize(
    "step",
    [-1, True, 1.5, None],
)
def test_invalid_lookup_step(
    workload,
    step,
):

    registry = make_registry(workload)

    with pytest.raises(ValueError):

        registry.find_nearest(step)


@pytest.mark.parametrize(
    "step",
    [-1, True, 1.5, None],
)
def test_invalid_invalidation_step(
    workload,
    step,
):

    registry = make_registry(workload)

    with pytest.raises(ValueError):

        registry.invalidate(step)


def test_invalid_verifier():

    with pytest.raises(TypeError):

        PrefixRegistry(object())


def test_no_external_registration_api(
    workload,
):

    registry = make_registry(workload)

    assert not hasattr(
        registry,
        "register_certificate",
    )

    assert not hasattr(
        registry,
        "load_certificate",
    )


def test_lookup_does_not_replay(
    workload,
    monkeypatch,
):

    registry = make_registry(workload)

    register(registry, 20)

    def forbidden_replay(*args, **kwargs):

        pytest.fail(
            "Registry lookup must not independently "
            "replay the verified prefix"
        )

    monkeypatch.setattr(
        PrefixVerifier,
        "verify_prefix",
        forbidden_replay,
    )

    result = registry.find_nearest(73)

    assert result.prefix_step == 20