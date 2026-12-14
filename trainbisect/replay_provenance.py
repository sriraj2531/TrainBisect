"""Collect state and provenance for replay verification."""

import platform
import random
import sys

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from .state_fingerprint import (
    FINGERPRINT_VERSION,
    fingerprint_file,
    fingerprint_state,
)

from .trusted_prefix import ReplayProvenance


REQUIRED_STATE_FIELDS = frozenset({
    "model_state_dict",
    "optimizer_state_dict",
    "detector_state_dict",
    "python_rng_state",
    "numpy_rng_state",
    "torch_rng_state",
    "model_training",
    "module_training",
})


OPTIONAL_STATE_FIELDS = frozenset({
    "scheduler_state_dict",
    "cuda_rng_state",
    "training_state",
})


def collect_replay_state(
    context,
    *,
    extra_state: Mapping | None = None,
) -> dict:
    """Collect state represented by the current replay context.

    Returned model and optimizer state may reference live
    tensors. Fingerprint it immediately while training is paused.
    """

    state = {
        "model_state_dict": (
            context.model.state_dict()
        ),

        "optimizer_state_dict": (
            context.optimizer.state_dict()
        ),

        "detector_state_dict": (
            context.detector.state_dict()
        ),

        "python_rng_state": random.getstate(),

        "numpy_rng_state": np.random.get_state(),

        "torch_rng_state": torch.get_rng_state(),

        "model_training": context.model.training,

        "module_training": {
            name: module.training

            for name, module
            in context.model.named_modules()
        },
    }

    if context.scheduler is not None:

        state["scheduler_state_dict"] = (
            context.scheduler.state_dict()
        )

    if getattr(context, "training_state", None) is not None:
        state["training_state"] = context.training_state.state_dict(context.model)

    if torch.cuda.is_initialized():

        state["cuda_rng_state"] = (
            torch.cuda.get_rng_state_all()
        )

    if extra_state is not None:

        if not isinstance(extra_state, Mapping):

            raise TypeError(
                "Extra state must be a mapping"
            )

        state["extra_state"] = dict(extra_state)

    return state


def fingerprint_replay_context(
    context,
    *,
    extra_state: Mapping | None = None,
) -> str:
    """Fingerprint the currently collected replay state."""

    state = collect_replay_state(
        context,
        extra_state=extra_state,
    )

    return fingerprint_state(state)


def checkpoint_replay_state(
    checkpoint: Mapping,
) -> dict:
    """Extract comparable state from a checkpoint mapping.

    This function does not deserialize checkpoint files.
    """

    if not isinstance(checkpoint, Mapping):

        raise TypeError(
            "Checkpoint must be a mapping"
        )

    missing = (
        REQUIRED_STATE_FIELDS
        - checkpoint.keys()
    )

    if missing:

        raise ValueError(
            "Incomplete checkpoint state: "
            f"{sorted(missing)}"
        )

    state = {
        key: checkpoint[key]

        for key in REQUIRED_STATE_FIELDS
    }

    numpy_rng = state["numpy_rng_state"]
    if isinstance(numpy_rng[1], (list, tuple)):
        state["numpy_rng_state"] = (numpy_rng[0], np.asarray(numpy_rng[1], dtype=np.uint32), *numpy_rng[2:])

    for key in OPTIONAL_STATE_FIELDS:

        if key in checkpoint:

            state[key] = checkpoint[key]

    if "extra_state" in checkpoint:

        state["extra_state"] = (
            checkpoint["extra_state"]
        )

    return state


def fingerprint_checkpoint_state(
    checkpoint: Mapping,
) -> str:
    """Fingerprint comparable state from a checkpoint."""

    return fingerprint_state(
        checkpoint_replay_state(checkpoint)
    )


def collect_replay_environment() -> dict:
    """Collect observable replay environment information."""

    environment = {
        "fingerprint_version": FINGERPRINT_VERSION,

        "python_version": platform.python_version(),

        "python_implementation": (
            platform.python_implementation()
        ),

        "platform": platform.platform(),

        "machine": platform.machine(),

        "byte_order": sys.byteorder,

        "torch_version": str(torch.__version__),

        "numpy_version": str(np.__version__),

        "torch_threads": torch.get_num_threads(),

        "torch_interop_threads": (
            torch.get_num_interop_threads()
        ),

        "default_dtype": str(
            torch.get_default_dtype()
        ),

        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),

        "deterministic_warn_only": (
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),

        "float32_matmul_precision": (
            torch.get_float32_matmul_precision()
        ),

        "mkldnn_enabled": (
            torch.backends.mkldnn.enabled
        ),

        "cuda_initialized": (
            torch.cuda.is_initialized()
        ),

        "cuda_version": torch.version.cuda,
    }

    if torch.cuda.is_initialized():

        environment["cuda_devices"] = [
            {
                "name": torch.cuda.get_device_name(index),

                "capability": (
                    torch.cuda.get_device_capability(index)
                ),
            }

            for index in range(
                torch.cuda.device_count()
            )
        ]

        environment["cudnn_version"] = (
            torch.backends.cudnn.version()
        )

        environment["cudnn_deterministic"] = (
            torch.backends.cudnn.deterministic
        )

        environment["cudnn_benchmark"] = (
            torch.backends.cudnn.benchmark
        )

        environment["cudnn_allow_tf32"] = (
            torch.backends.cudnn.allow_tf32
        )

        environment["cuda_matmul_allow_tf32"] = (
            torch.backends.cuda.matmul.allow_tf32
        )

    return environment


def build_replay_provenance(
    *,
    run_id: str,
    initial_checkpoint: str | Path,
    training_config: Mapping,
    batch_plan: Mapping,
    failure_policy: Mapping,
    implementation_manifest: Mapping,
    environment: Mapping | None = None,
) -> ReplayProvenance:
    """Bind supplied replay metadata to the initial checkpoint.

    Callers must provide complete and accurate manifests.
    This function cannot establish their completeness.
    """

    manifests = {
        "training_config": training_config,

        "batch_plan": batch_plan,

        "failure_policy": failure_policy,

        "implementation_manifest": (
            implementation_manifest
        ),
    }

    for name, manifest in manifests.items():

        if not isinstance(manifest, Mapping):

            raise TypeError(
                f"{name} must be a mapping"
            )

        if not manifest:

            raise ValueError(
                f"{name} cannot be empty"
            )

    if environment is None:

        environment = collect_replay_environment()

    if not isinstance(environment, Mapping):

        raise TypeError(
            "Environment must be a mapping"
        )

    if not environment:

        raise ValueError(
            "Environment cannot be empty"
        )

    environment_manifest = {
        "environment": dict(environment),

        "implementation": dict(
            implementation_manifest
        ),
    }

    return ReplayProvenance(
        run_id=run_id,

        initial_checkpoint_digest=(
            fingerprint_file(initial_checkpoint)
        ),

        training_config_digest=(
            fingerprint_state(
                dict(training_config)
            )
        ),

        batch_plan_digest=(
            fingerprint_state(
                dict(batch_plan)
            )
        ),

        replay_environment_digest=(
            fingerprint_state(
                environment_manifest
            )
        ),

        failure_policy_digest=(
            fingerprint_state(
                dict(failure_policy)
            )
        ),
    )
