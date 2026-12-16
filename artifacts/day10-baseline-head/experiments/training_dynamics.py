"""Replayable training-dynamics fault fixtures for the CPU digit model."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch
from torch import nn

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, build_mlp, load_digits, read_jsonl, write_json
from experiments.detection_study import restore_config
from experiments.fault_evaluation import evaluate, summarize
from experiments.run_fault_evaluation import STOP_ON
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayContext, is_failure, preserve_cpu_rng
from trainbisect.trainer import train


SCENARIOS = (
    "clean", "exploding_gradient", "vanishing_gradient", "learning_rate_spike", "loss_spike",
    "training_stagnation", "gradual_degradation", "non_finite_weight", "non_finite_activation",
)
SEEDS = (202, 303)
FAULT_STEP = 10


class GradientScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, factor):
        ctx.factor = factor
        return value

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.factor, None


class DynamicsProbe(nn.Module):
    """A terminal layer whose injected state is controlled by the adapter."""

    def __init__(self, scenario: str):
        super().__init__()
        self.scenario = scenario
        self.step = 0

    def forward(self, logits):
        active = self.step >= FAULT_STEP
        onset = self.step == FAULT_STEP
        if active and self.scenario == "vanishing_gradient":
            return GradientScale.apply(logits, 0.0)
        if onset and self.scenario == "exploding_gradient":
            return GradientScale.apply(logits, 1e6)
        if onset and self.scenario == "non_finite_activation":
            return logits + float("inf")
        if onset and self.scenario == "loss_spike":
            return logits * -35
        if active and self.scenario == "gradual_degradation":
            return logits * (1 - (self.step - FAULT_STEP + 1) * 0.7)
        return logits


class DynamicsAdapter:
    def __init__(self, base: MLPBatchPlan, model: nn.Sequential, scenario: str, lr: float):
        self.base, self.model, self.scenario, self.lr = base, model, scenario, lr

    def before_step(self, step, optimizer):
        self.model[-1].step = step
        active = step >= FAULT_STEP
        rate = self.lr
        if active and self.scenario == "training_stagnation":
            rate = 0.0
        if step == FAULT_STEP and self.scenario == "learning_rate_spike":
            rate *= 300
        optimizer.param_groups[0]["lr"] = rate
        if step == FAULT_STEP and self.scenario == "non_finite_weight":
            with torch.no_grad():
                self.model[1].weight[0, 0] = float("nan")

    def batch_at(self, step):
        if self.scenario == "training_stagnation" and step >= FAULT_STEP:
            return self.base.batch_at(FAULT_STEP)
        return self.base.batch_at(step)


def run_case(path: Path, settings, seed: int, scenario: str) -> dict:
    config = MLPConfig(samples=128, epochs=3, seed=seed, checkpoint_interval=6)
    plan = MLPBatchPlan(config, *load_digits(config, "data"))
    settings = replace(settings, stagnation_window=3)
    manager = CheckpointManager(path / "checkpoints", interval=config.checkpoint_interval)

    def factory():
        model = build_mlp()
        model.append(DynamicsProbe(scenario))
        return ReplayContext(
            model, torch.optim.Adam(model.parameters(), lr=config.learning_rate),
            AnomalyDetector(settings), DynamicsAdapter(plan, model, scenario, config.learning_rate),
            nn.CrossEntropyLoss(), path.name, plan.epoch_at,
        )

    def failure_policy(report):
        return is_failure(report) or (settings.mode == "v1" and report.anomaly_type in STOP_ON)

    with preserve_cpu_rng():
        torch.manual_seed(seed)
        result = train(factory, manager, len(plan.batches), path, failure_policy=failure_policy)
    observations = read_jsonl(path / "metrics.jsonl")
    steps = [row["step"] for row in observations]
    events = read_jsonl(path / "anomalies.jsonl")
    fault = {FAULT_STEP: set()} if scenario != "clean" and FAULT_STEP in steps else {}
    diagnostic = result.report.to_dict() if result.report else None
    summary = evaluate(steps, fault, events, diagnostic, result.diagnosis_seconds, max_delay=3)
    return {
        "scenario": scenario, "seed": seed,
        "planned_step": None if scenario == "clean" else FAULT_STEP,
        "at_fault_signals": sorted({event["anomaly_type"] for event in events if FAULT_STEP <= event["step"] <= FAULT_STEP + 3}),
        **{key: value for key, value in summary.items() if key != "evidence"},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose a fresh output directory")
    calibration = json.loads(args.frozen.read_text(encoding="utf-8"))
    modes = {}
    for mode, values in calibration["frozen"].items():
        settings = restore_config(values)
        rows = [
            run_case(args.output / mode / str(seed) / scenario, settings, seed, scenario)
            for seed in SEEDS for scenario in SCENARIOS
        ]
        modes[mode] = {"summary": summarize(rows), "experiments": rows}
        print(f"{mode}: {len(rows)} training-dynamics runs", flush=True)
    write_json(args.output / "evaluation.json", {
        "architecture": "MLP 784-128-64-10", "device": "cpu", "seeds": SEEDS,
        "step": FAULT_STEP, "max_delay": 3, "time_budget_steps": 24,
        "stagnation_window": 3, "modes": modes,
    })


if __name__ == "__main__":
    main()
