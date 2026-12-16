"""Demonstrate independent healthy-prefix verification."""

import json

from pathlib import Path
from tempfile import TemporaryDirectory

from examples.bisection_demo import (
    CHECKPOINT_INTERVAL,
    FAILURE_STEP,
    RUN_ID,
    create_context,
    train_and_checkpoint,
)

from trainbisect.checkpoint import CheckpointManager

from trainbisect.prefix_verifier import PrefixVerifier

from trainbisect.replay_provenance import (
    build_replay_provenance,
)


def main():

    with TemporaryDirectory(
        prefix="trainbisect-prefix-"
    ) as directory:

        manager = CheckpointManager(
            Path(directory),
            interval=CHECKPOINT_INTERVAL,
            cache_max_entries=4,
        )

        failure = train_and_checkpoint(manager)

        print("Original training failure:", failure)

        def provenance_provider():

            return build_replay_provenance(
                run_id=RUN_ID,

                initial_checkpoint=(
                    manager.checkpoint_dir
                    / "checkpoint_000000.pt"
                ),

                training_config={
                    "model": "demo-mlp",
                    "optimizer": "Adam",
                    "learning_rate": 0.001,
                },

                batch_plan={
                    "seed": 42,
                    "failure_step": FAILURE_STEP,
                    "batch_size": 16,
                },

                failure_policy={
                    "severity": [
                        "error",
                        "critical",
                    ],
                },

                implementation_manifest={
                    "implementation": (
                        "trusted-prefix-demo-v1"
                    ),
                },
            )

        verifier = PrefixVerifier(
            manager,
            create_context,
            provenance_provider=provenance_provider,
        )

        result = verifier.verify_prefix(70)

        print("\n========== PREFIX VERIFICATION ==========")

        print("Status:", result.status)

        print("Requested step:", result.requested_step)

        print("Replayed steps:", result.replayed_steps)

        print("Verified:", result.verified)

        print(
            "Duration (ms):",
            round(result.duration_ms, 3),
        )

        if not result.verified:

            print("Reason:", result.note)

            raise SystemExit(
                "Prefix verification failed"
            )

        print("\n========== CERTIFICATE ==========")

        print(
            json.dumps(
                result.certificate.to_dict(),
                indent=2,
            )
        )

        print(
            "\nCertificate fingerprint:",
            result.certificate.fingerprint,
        )


if __name__ == "__main__":
    main()