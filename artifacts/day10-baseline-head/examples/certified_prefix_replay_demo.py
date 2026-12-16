"""Compare anchored and experimental certified-prefix replay."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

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
)

from trainbisect.replay import (
    ReplayEngine,
)

from trainbisect.replay_provenance import (
    build_replay_provenance,
)


def main():

    with TemporaryDirectory(
        prefix="trainbisect-certified-replay-"
    ) as directory:

        manager = CheckpointManager(
            Path(directory),

            interval=CHECKPOINT_INTERVAL,

            cache_max_entries=4,
        )

        observed_failure = train_and_checkpoint(
            manager
        )

        def provider():

            return build_replay_provenance(
                run_id=RUN_ID,

                initial_checkpoint=(
                    manager.checkpoint_dir
                    / "checkpoint_000000.pt"
                ),

                training_config={
                    "model": "demo-mlp",
                    "optimizer": "Adam",
                },

                batch_plan={
                    "seed": 42,
                    "failure_step": FAILURE_STEP,
                },

                failure_policy={
                    "severity": [
                        "error",
                        "critical",
                    ],
                },

                implementation_manifest={
                    "implementation": (
                        "certified-replay-demo-v1"
                    ),
                },
            )

        verifier = PrefixVerifier(
            manager,

            create_context,

            provenance_provider=provider,
        )

        registry = PrefixRegistry(verifier)

        # Measure the complete registration cost.
        started = perf_counter()

        issuance = registry.verify_and_register(
            70
        )

        issuance_ms = (
            perf_counter() - started
        ) * 1000.0

        if not issuance.verified:

            raise SystemExit(
                f"Certificate issuance failed: "
                f"{issuance.note}"
            )

        manager.clear_cache()

        anchored_engine = ReplayEngine(
            manager,

            create_context,
        )

        started = perf_counter()

        anchored = anchored_engine.replay_to(
            observed_failure,

            from_initial=True,
        )

        anchored_ms = (
            perf_counter() - started
        ) * 1000.0

        manager.clear_cache()

        prefix_engine = CertifiedPrefixReplayEngine(
            registry
        )

        optimized = prefix_engine.replay_from_prefix(
            observed_failure
        )

        if not optimized.completed:

            raise SystemExit(
                f"Certified replay failed: "
                f"{optimized.note}"
            )

        parity = (
            optimized.first_anomaly
            == anchored.first_anomaly
            == observed_failure

            and optimized.last_completed_step
            == anchored.last_completed_step
            == observed_failure - 1

            and (
                optimized.reused_steps
                + optimized.replayed_steps
            )
            == anchored.replayed_steps
        )

        print(
            "\n========== CERTIFICATE ISSUANCE =========="
        )

        print(
            "Certified prefix:",
            issuance.certificate.verified_through,
        )

        print(
            "Issuance replay steps:",
            issuance.replayed_steps,
        )

        print(
            "Registration duration (ms):",
            round(issuance_ms, 3),
        )

        print(
            "\n========== ANCHORED REPLAY =========="
        )

        print(
            "First failing step:",
            anchored.first_anomaly,
        )

        print(
            "Last healthy step:",
            anchored.last_completed_step,
        )

        print(
            "Replayed steps:",
            anchored.replayed_steps,
        )

        print(
            "Duration (ms):",
            round(anchored_ms, 3),
        )

        print(
            "\n========== CERTIFIED PREFIX REPLAY =========="
        )

        print(
            "Status:",
            optimized.status,
        )

        print(
            "First failing step:",
            optimized.first_anomaly,
        )

        print(
            "Last healthy step:",
            optimized.last_completed_step,
        )

        print(
            "Reused prefix steps:",
            optimized.reused_steps,
        )

        print(
            "Replayed steps:",
            optimized.replayed_steps,
        )

        print(
            "Checkpoint restorations:",
            optimized.checkpoint_restorations,
        )

        print(
            "Duration (ms):",
            round(optimized.duration_ms, 3),
        )

        print(
            "\n========== COMPARISON =========="
        )

        print(
            "Boundary parity:",
            parity,
        )

        print(
            "Replay reduction (%):",
            round(
                optimized.reduction_ratio * 100,
                2,
            ),
        )

        print(
            "Issuance plus certified replay (ms):",
            round(
                issuance_ms + optimized.duration_ms,
                3,
            ),
        )

        print(
            "Total experimental replay attempts:",
            issuance.replayed_steps
            + anchored.replayed_steps
            + optimized.replayed_steps,
        )

        if not parity:

            raise SystemExit(
                "Replay correctness comparison failed"
            )

        print(
            "\nExperimental boundary comparison passed."
        )


if __name__ == "__main__":
    main()