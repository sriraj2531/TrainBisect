"""Measure inclusive component times separately from uninstrumented benchmark timings."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from experiments.day12_benchmark import run_trial
from experiments.day9_benchmark import configure_device
from trainbisect import checkpoint, monitor, replay, session
from trainbisect.adaptive_detection import AdaptiveSignals
from trainbisect.instrumented_replay import InstrumentedReplayEngine
from trainbisect.training_state import TrainingState


def capture(name, device, arm, runner=run_trial, operator_trace=True):
    elapsed, calls = Counter(), Counter()

    def watch(owner, method, label):
        original = getattr(owner, method)

        @wraps(original)
        def timed(*args, **kwargs):
            started = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed[label] += perf_counter() - started
                calls[label] += 1

        stack.enter_context(patch.object(owner, method, timed))

    scenario = {
        "id": f"profile-{name}-{arm}", "model": name, "arm": arm, "seed": 557, "batch_size": 8,
        "group": "replay" if arm == "sequential" else "timing",
        "fault": "corrupt_input" if arm == "sequential" else "clean", "steps": 12,
        "optimizer": "sgd", "strategy": "binary",
    }
    with TemporaryDirectory() as directory, ExitStack() as stack:
        for target, method, label in (
            (monitor.TrainingMonitor, "_capture_activation", "forward_hooks"),
            (torch.Tensor, "backward", "backward"),
            (monitor, "_scalar_loss", "loss_scalar"),
            (monitor, "_parameter_metrics", "per_parameter_norms"),
            (monitor, "_collect_parameter_metrics", "batched_parameter_norms"),
            (replay, "summarize_inputs", "input_statistics"),
            (replay, "summarize_sample_losses", "sample_statistics"),
            (AdaptiveSignals, "detect", "adaptive_statistics"),
            (session.TrainBisect, "_log_observation", "logging"),
            (session.TrainBisect, "_save_checkpoint", "checkpoint_submission"),
            (checkpoint.CheckpointManager, "_capture", "snapshot"),
            (torch.nn.Module, "state_dict", "model_state_dict"),
            (torch.optim.SGD, "state_dict", "optimizer_state_dict"),
            (torch, "get_rng_state", "torch_rng_state"),
            (torch.cuda, "get_rng_state_all", "cuda_rng_state"),
            (np.random, "get_state", "numpy_rng_state"),
            (TrainingState, "state_dict", "registered_training_state"),
            (torch.amp.GradScaler, "state_dict", "amp_scaler_state"),
            (torch, "save", "torch_serialization_and_write"),
            (checkpoint, "_seal_archive", "checkpoint_integrity"),
            (checkpoint.CheckpointManager, "_plan_retention", "checkpoint_retention"),
            (InstrumentedReplayEngine, "_restore", "replay_checkpoint_prepare"),
            (InstrumentedReplayEngine, "_advance", "replay_execution"),
        ):
            if hasattr(target, method):
                watch(target, method, label)
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        profiler = stack.enter_context(torch.profiler.profile(activities=activities)) if operator_trace else None
        row = runner(scenario, device, Path(directory))

    operators = Counter(event.name for event in profiler.events()) if profiler is not None else Counter()
    return {"trial": row, "inclusive_seconds": dict(elapsed), "calls": dict(calls),
            "operators": {name: operators[name] for name in ("aten::item", "aten::_to_copy", "aten::_foreach_norm")}
            if profiler is not None else None,
            "cuda_sync_events": sum(count for name, count in operators.items() if "synchronize" in name.lower())
            if device == "cuda" and profiler is not None else None,
            "cuda_d2h_events": sum(count for name, count in operators.items() if "dtoh" in name.lower())
            if device == "cuda" and profiler is not None else None,
            "monitor_backward_hooks": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase3", action="store_true")
    args = parser.parse_args()
    configure_device(args.device)
    if args.phase3:
        from experiments.day13_benchmark import run_trial as phase3_trial

        rows = [capture(model, args.device, arm, runner=phase3_trial)
                for model in ("mlp", "cnn") for arm in ("legacy_warnings", "runtime", "combined")]
    else:
        rows = [capture(model, args.device, arm, operator_trace=model != "resnet50")
                for model, arm in (("mlp", "v3"), ("cnn", "v3"), ("resnet50", "day12"), ("mlp", "sequential"))]
    scaler = torch.amp.GradScaler(args.device, enabled=True)
    scaler.scale(torch.ones((), device=args.device))
    started = perf_counter()
    for _ in range(100):
        scaler.state_dict()
    rows.append({"device": args.device, "amp_scaler_state_dict_samples": 100,
                 "amp_scaler_state_dict_seconds": perf_counter() - started})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
