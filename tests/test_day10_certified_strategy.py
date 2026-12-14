import pytest

from examples.bisection_demo import RUN_ID, create_context, train_and_checkpoint
from trainbisect.checkpoint import CheckpointManager
from trainbisect.prefix_registry import PrefixRegistry
from trainbisect.prefix_replay import CertifiedPrefixReplayEngine
from trainbisect.prefix_verifier import PrefixVerifier
from trainbisect.replay_provenance import build_replay_provenance
from trainbisect.replay_strategy import ReplayCostModel, localize_verified


def test_verified_localization_can_reuse_an_independently_certified_prefix(tmp_path):
    manager = CheckpointManager(tmp_path, interval=10)
    observed = train_and_checkpoint(manager)
    prefix_step = 70

    def provenance():
        return build_replay_provenance(
            run_id=RUN_ID,
            initial_checkpoint=tmp_path / "checkpoint_000000.pt",
            training_config={"interval": manager.interval},
            batch_plan={"demo": "transient failure"},
            failure_policy={"stopping": ["error", "critical"]},
            implementation_manifest={"demo": "test"},
        )

    registry = PrefixRegistry(PrefixVerifier(manager, create_context, provenance_provider=provenance))
    assert registry.verify_and_register(prefix_step).verified
    engine = CertifiedPrefixReplayEngine(registry, max_replayed_steps=observed - prefix_step)
    result = localize_verified(
        engine, observed, checkpoint_interval=10, cost_model=ReplayCostModel(8, 1),
        strategy="sequential", use_trusted_prefix=True,
    )
    assert result.verified, result.note
    assert result.trusted_prefix_step == prefix_step
    assert result.localization.first_failing_step == observed
    assert result.localization.last_healthy_step == observed - 1
    assert result.restorations == 1
    assert result.replayed_steps == observed - prefix_step

    # A damaged candidate invalidates certificate reuse. The exhausted budget
    # prevents the fallback from supplying an independently verified boundary.
    (tmp_path / "checkpoint_000070.pt").unlink()
    missing = localize_verified(
        engine, observed, checkpoint_interval=10, cost_model=ReplayCostModel(8, 1),
        strategy="sequential", use_trusted_prefix=True,
    )
    assert missing.status == "replay_budget_exhausted"
    assert missing.localization.first_failing_step is None


def test_uncertified_replay_cannot_opt_in_to_prefix_trust():
    with pytest.raises(TypeError, match="CertifiedPrefixReplayEngine"):
        localize_verified(
            object(), 1, checkpoint_interval=1, cost_model=ReplayCostModel(8, 1), use_trusted_prefix=True,
        )
