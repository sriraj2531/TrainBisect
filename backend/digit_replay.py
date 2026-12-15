"""Reconstruct a saved digit run from its declared experiment artifacts."""

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, load_digits, make_digit_context
from experiments.data_faults import DataFault, FaultAdapter
from trainbisect.adaptive import AdaptiveConfig
from trainbisect.anomaly_detector import DetectorConfig
from trainbisect.replay import FailurePolicy, ReplayContext, is_failure


def digit_replay(
    run_id: str, manifest: dict, recorded_batches: dict, replay_plan: dict | None, data_dir: Path,
) -> tuple[Callable[[], ReplayContext], FailurePolicy]:
    """Restore only known data, optimizer, model, and adapter configurations."""
    detector = manifest["detector"]
    adaptive = AdaptiveConfig(**detector.get("adaptive", {}))
    settings = {item.name: manifest[item.name] for item in fields(MLPConfig)
                if item.name not in {"detector", "model_name"}}
    settings["model_name"] = manifest.get("model_name", "mlp")
    config = MLPConfig(**settings, detector=DetectorConfig(**{**detector, "adaptive": adaptive}))
    batches = recorded_batches["batches"]
    per_epoch = (config.samples + config.batch_size - 1) // config.batch_size
    expected_batches = per_epoch * config.epochs
    if (
        not isinstance(batches, list) or len(batches) != expected_batches
        or sum(len(batch["sample_ids"]) for batch in batches[:per_epoch]) != config.samples
    ):
        raise ValueError("Recorded batch count differs from the training configuration")
    plan = MLPBatchPlan(config, *load_digits(config, data_dir))
    if plan.to_dict() != recorded_batches:
        raise ValueError("Recorded sample order differs from the reconstructed dataset")

    adapter = manifest["replay_adapter"]
    faults = ()
    if adapter == "digit-faults" and replay_plan is not None:
        faults = tuple(DataFault(**item) for item in replay_plan["faults"])
        if any(fault.step > expected_batches for fault in faults):
            raise ValueError("A replay fault is outside the recorded batch plan")
        seed = replay_plan["seed"]
        # Validate the schedule before entering the replay engine.
        FaultAdapter(plan, faults, seed=seed)
    elif adapter != "digit-clean":
        raise ValueError("Unsupported digit replay adapter")

    additional = manifest.get("additional_stopping_types", [])
    if not isinstance(additional, list) or any(not isinstance(item, str) for item in additional):
        raise ValueError("Invalid stopping policy in the run configuration")

    def context_factory() -> ReplayContext:
        batch_adapter = FaultAdapter(plan, faults, seed=seed) if adapter == "digit-faults" else plan
        return make_digit_context(config, plan, run_id, batch_adapter)

    def policy(report) -> bool:
        return is_failure(report) or report.anomaly_type in additional

    return context_factory, policy
