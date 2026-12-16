"""Tests for experimental certified-prefix localization."""

from dataclasses import replace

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
)

from trainbisect.prefix_verifier import (
    PrefixVerifier,
)

from trainbisect.prefix_strategy import (
    ExperimentalPrefixStrategy,
    PrefixStrategyResult,
)

from trainbisect.replay import (
    preserve_cpu_rng,
)

from trainbisect.replay_provenance import (
    build_replay_provenance,
)

from trainbisect.replay_strategy import (
    ReplayStrategy,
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
                "implementation": (
                    "prefix-strategy-test"
                ),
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

        registry = PrefixRegistry(
            verifier
        )

        yield {
            "manager": manager,

            "registry": registry,

            "options": options,
        }


def register(workload, step):

    result = workload[
        "registry"
    ].verify_and_register(step)

    assert result.verified, result.note

    return result.certificate


def make_strategy(workload, budget=None):

    return ExperimentalPrefixStrategy(
        workload["registry"],

        max_replayed_steps=budget,
    )


def checkpoint_path(workload, step):

    return (
        workload["manager"].checkpoint_dir
        / f"checkpoint_{step:06d}.pt"
    )


def test_verified_localization(workload):

    register(workload, 70)

    result = make_strategy(
        workload
    ).localize(73)

    assert result.verified, result.note

    assert result.status == "verified"

    assert result.first_failing_step == 73

    assert result.last_healthy_step == 72

    assert result.anchored_verification_completed


def test_replay_accounting(workload):

    register(workload, 70)

    result = make_strategy(
        workload
    ).localize(73)

    assert result.verified, result.note

    assert result.reused_steps == 70

    assert result.suffix_replayed_steps == 3

    assert result.anchored_replayed_steps == 73

    assert result.total_replayed_steps == 76


@pytest.mark.parametrize(
    "prefix",
    [10, 20, 40, 60, 70],
)
def test_multiple_prefix_boundaries(
    workload,
    prefix,
):

    register(workload, prefix)

    result = make_strategy(
        workload
    ).localize(73)

    assert result.verified, result.note

    assert result.first_failing_step == 73

    assert result.last_healthy_step == 72

    assert result.reused_steps == prefix

    assert result.suffix_replayed_steps == (
        73 - prefix
    )

    assert result.anchored_replayed_steps == 73

    assert result.total_replayed_steps == (
        146 - prefix
    )


def test_nearest_prefix(workload):

    register(workload, 20)

    register(workload, 40)

    register(workload, 70)

    result = make_strategy(
        workload
    ).localize(73)

    assert result.verified, result.note

    assert result.reused_steps == 70


def test_no_certificate(workload):

    result = make_strategy(
        workload
    ).localize(73)

    assert result.status == "no_eligible_prefix"

    assert not result.verified

    assert not result.anchored_verification_completed

    assert result.total_replayed_steps == 0


def test_exact_shared_budget(workload):

    register(workload, 70)

    result = make_strategy(
        workload,

        budget=76,
    ).localize(73)

    assert result.verified, result.note

    assert result.total_replayed_steps == 76


def test_insufficient_anchor_budget(workload):

    register(workload, 70)

    result = make_strategy(
        workload,

        budget=75,
    ).localize(73)

    assert not result.verified

    assert result.status == (
        "replay_budget_exhausted"
    )

    assert result.suffix_replayed_steps == 3

    assert result.anchored_replayed_steps == 72

    assert result.total_replayed_steps == 75

    assert not result.anchored_verification_completed


def test_suffix_budget_exhausted(workload):

    register(workload, 70)

    result = make_strategy(
        workload,

        budget=2,
    ).localize(73)

    assert not result.verified

    assert result.status == (
        "replay_budget_exhausted"
    )

    assert result.suffix_replayed_steps == 2

    assert result.anchored_replayed_steps == 0

    assert result.total_replayed_steps == 2


def test_budget_exhausted_before_anchor(workload):

    register(workload, 70)

    result = make_strategy(
        workload,

        budget=3,
    ).localize(73)

    assert not result.verified

    assert result.status == (
        "replay_budget_exhausted"
    )

    assert result.suffix_replayed_steps == 3

    assert result.anchored_replayed_steps == 0


def test_zero_budget(workload):

    register(workload, 70)

    result = make_strategy(
        workload,

        budget=0,
    ).localize(73)

    assert not result.verified

    assert result.status == (
        "replay_budget_exhausted"
    )

    assert result.total_replayed_steps == 0


def test_cumulative_budget(workload):

    register(workload, 70)

    strategy = make_strategy(
        workload,

        budget=80,
    )

    first = strategy.localize(73)

    second = strategy.localize(73)

    assert first.verified, first.note

    assert first.total_replayed_steps == 76

    assert not second.verified

    assert second.status == (
        "replay_budget_exhausted"
    )

    assert second.total_replayed_steps == 4


def test_budget_failure_retains_certificate(
    workload,
):

    register(workload, 70)

    result = make_strategy(
        workload,

        budget=10,
    ).localize(73)

    assert not result.verified

    assert workload["registry"].steps == (70,)


def test_healthy_target(workload):

    register(workload, 20)

    result = make_strategy(
        workload
    ).localize(25)

    assert not result.verified

    assert result.status == "not_reproduced"

    assert result.anchored_verification_completed

    assert result.first_failing_step is None

    assert result.suffix_replayed_steps == 5

    assert result.anchored_replayed_steps == 25


def test_failure_before_observed_target(
    workload,
):

    register(workload, 70)

    result = make_strategy(
        workload
    ).localize(80)

    assert not result.verified

    assert result.status == "inconsistent_replay"

    assert result.anchored_verification_completed

    assert result.first_failing_step is None

    assert result.anchored_result.first_anomaly == 73


def test_deleted_certificate(workload):

    register(workload, 70)

    checkpoint_path(
        workload,
        70,
    ).unlink()

    result = make_strategy(
        workload
    ).localize(73)

    assert not result.verified

    assert result.status == "no_eligible_prefix"

    assert len(workload["registry"]) == 0


def test_earlier_certificate_fallback(workload):

    register(workload, 40)

    register(workload, 70)

    checkpoint_path(
        workload,
        70,
    ).unlink()

    result = make_strategy(
        workload
    ).localize(73)

    assert result.verified, result.note

    assert result.reused_steps == 40

    assert result.suffix_replayed_steps == 33

    assert result.total_replayed_steps == 106


def test_changed_provenance(workload):

    register(workload, 70)

    workload["options"][
        "training_config"
    ]["optimizer"] = "SGD"

    result = make_strategy(
        workload
    ).localize(73)

    assert not result.verified

    assert result.status == "no_eligible_prefix"


def test_independent_anchor_is_required(
    workload,
    monkeypatch,
):

    register(workload, 70)

    strategy = make_strategy(workload)

    original = strategy._engine.replay_to

    calls = []

    def tracked_replay(
        target_step,
        *,
        from_initial=False,
    ):

        calls.append(
            (target_step, from_initial)
        )

        return original(
            target_step,

            from_initial=from_initial,
        )

    monkeypatch.setattr(
        strategy._engine,

        "replay_to",

        tracked_replay,
    )

    result = strategy.localize(73)

    assert result.verified, result.note

    assert calls == [(73, True)]


def test_conflicting_failure_boundary(
    workload,
    monkeypatch,
):

    register(workload, 70)

    strategy = make_strategy(workload)

    original = (
        strategy._engine.replay_from_prefix
    )

    def conflicting_suffix(target_step):

        result = original(target_step)

        assert result.completed

        modified = replace(
            result.replay_result,

            first_anomaly=72,

            last_completed_step=71,

            replayed_steps=2,
        )

        return replace(
            result,

            replay_result=modified,

            replayed_steps=2,
        )

    monkeypatch.setattr(
        strategy._engine,

        "replay_from_prefix",

        conflicting_suffix,
    )

    result = strategy.localize(73)

    assert not result.verified

    assert result.status == "inconsistent_replay"

    assert len(workload["registry"]) == 0


def test_conflicting_healthy_boundary(
    workload,
    monkeypatch,
):

    register(workload, 70)

    strategy = make_strategy(workload)

    original = (
        strategy._engine.replay_from_prefix
    )

    def conflicting_suffix(target_step):

        result = original(target_step)

        modified = replace(
            result.replay_result,

            last_completed_step=71,
        )

        return replace(
            result,

            replay_result=modified,
        )

    monkeypatch.setattr(
        strategy._engine,

        "replay_from_prefix",

        conflicting_suffix,
    )

    result = strategy.localize(73)

    assert not result.verified

    assert result.status == "inconsistent_replay"

    assert len(workload["registry"]) == 0


def test_conflicting_attempt_count(
    workload,
    monkeypatch,
):

    register(workload, 70)

    strategy = make_strategy(workload)

    original = (
        strategy._engine.replay_from_prefix
    )

    def conflicting_suffix(target_step):

        result = original(target_step)

        return replace(
            result,

            replayed_steps=4,
        )

    monkeypatch.setattr(
        strategy._engine,

        "replay_from_prefix",

        conflicting_suffix,
    )

    result = strategy.localize(73)

    assert not result.verified

    assert result.status == "inconsistent_replay"

    assert len(workload["registry"]) == 0


def test_anchor_exception(
    workload,
    monkeypatch,
):

    register(workload, 70)

    strategy = make_strategy(workload)

    def failing_anchor(*args, **kwargs):

        raise RuntimeError(
            "Simulated anchored replay error"
        )

    monkeypatch.setattr(
        strategy._engine,

        "replay_to",

        failing_anchor,
    )

    result = strategy.localize(73)

    assert not result.verified

    assert result.status == "anchored_replay_error"

    assert result.suffix_replayed_steps == 3

    assert not result.anchored_verification_completed

    assert len(workload["registry"]) == 0


def test_certificate_changed_during_anchor(
    workload,
    monkeypatch,
):

    register(workload, 70)

    strategy = make_strategy(workload)

    original = strategy._engine.replay_to

    def modified_anchor(*args, **kwargs):

        result = original(
            *args,
            **kwargs,
        )

        with checkpoint_path(
            workload,
            70,
        ).open("ab") as handle:

            handle.write(b"changed")

        return result

    monkeypatch.setattr(
        strategy._engine,

        "replay_to",

        modified_anchor,
    )

    result = strategy.localize(73)

    assert not result.verified

    assert result.status == (
        "certificate_invalidated"
    )

    assert len(workload["registry"]) == 0


def test_suffix_reduction_ratio(workload):

    register(workload, 70)

    result = make_strategy(
        workload
    ).localize(73)

    assert result.verified, result.note

    assert result.suffix_reduction_ratio == (
        pytest.approx(70 / 73)
    )


def test_duration(workload):

    register(workload, 70)

    result = make_strategy(
        workload
    ).localize(73)

    assert result.duration_ms >= 0


def test_unverified_result():

    result = PrefixStrategyResult(
        status="no_eligible_prefix",

        target_step=73,
    )

    assert not result.verified

    assert result.first_failing_step is None

    assert result.last_healthy_step is None

    assert result.total_replayed_steps == 0

    assert result.suffix_reduction_ratio == 0.0


@pytest.mark.parametrize(
    "step",
    [0, -1, True, 1.5, None],
)
def test_invalid_target(workload, step):

    strategy = make_strategy(workload)

    with pytest.raises(ValueError):

        strategy.localize(step)


@pytest.mark.parametrize(
    "budget",
    [-1, True, 1.5],
)
def test_invalid_budget(workload, budget):

    with pytest.raises(ValueError):

        make_strategy(
            workload,

            budget=budget,
        )


def test_invalid_registry():

    with pytest.raises(TypeError):

        ExperimentalPrefixStrategy(
            object()
        )


def test_production_strategies_unchanged():

    assert {
        strategy.value
        for strategy in ReplayStrategy
    } == {
        "binary",
        "sequential",
        "auto",
    }