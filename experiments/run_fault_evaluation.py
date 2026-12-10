"""Inject controlled digit-data faults and measure TrainBisect on CPU."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, digit_detector, new_run_dir, read_jsonl, run_mlp, write_json
from experiments.data_faults import DataFault, FaultAdapter
from experiments.fault_evaluation import evaluate, summarize
from trainbisect.anomaly_detector import DETECTOR_MODES


SCENARIOS = ("clean", "label", "gaussian", "blank", "abnormal", "multiple", "nan")
EXTENDED_SCENARIOS = (*SCENARIOS, "inf")
STOP_ON = ("loss_spike", "exploding_gradient")


def scenario_faults(
    scenario: str, step: int, *,
    count: int | None = None, fraction: float | None = None, severity: float | None = None,
) -> tuple[DataFault, ...]:
    if scenario not in EXTENDED_SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario}")
    kinds = {
        "clean": (), "multiple": ("label", "gaussian"),
    }.get(scenario, (scenario,))
    return tuple(
        DataFault(
            kind, step, count if count is not None or fraction is not None else 1 if kind in {"nan", "inf"} else 4,
            fraction, severity if kind in {"gaussian", "blank", "abnormal"} else None,
        )
        for kind in kinds
    )


def run_experiment(
    config: MLPConfig, output: Path, scenario: str, faults: tuple[DataFault, ...],
    *, fault_seed: int, max_delay: int = 2, top_k: int = 3, data_dir: str | Path = "data",
    batch_plan: MLPBatchPlan | None = None,
) -> dict:
    total_steps = ((config.samples + config.batch_size - 1) // config.batch_size) * config.epochs
    if any(fault.step > total_steps for fault in faults):
        raise ValueError(f"Fault step exceeds the {total_steps}-step batch plan")
    ground_truth_adapter: FaultAdapter | None = None

    def adapt(plan: MLPBatchPlan) -> FaultAdapter:
        nonlocal ground_truth_adapter
        adapter = FaultAdapter(plan, faults, seed=fault_seed)
        if ground_truth_adapter is None:
            ground_truth_adapter = adapter
        return adapter

    started = perf_counter()
    result = run_mlp(
        config, output, data_dir=data_dir, adapt=adapt,
        stop_on=STOP_ON if config.detector.mode == "v1" else (),
        batch_plan=batch_plan,
        replay_plan={"seed": fault_seed, "faults": [asdict(fault) for fault in faults]},
    )
    runtime = perf_counter() - started
    metrics = read_jsonl(output / "metrics.jsonl")
    events = read_jsonl(output / "anomalies.jsonl")
    attempted = {row["step"] for row in metrics}
    assert ground_truth_adapter is not None
    truth = ground_truth_adapter.ground_truth(attempted)
    write_json(output / "ground_truth.json", {
        "seed": fault_seed, "scheduled": [asdict(fault) for fault in faults],
        "applied": [asdict(event) for event in truth],
    })
    by_step: dict[int, set[int]] = {}
    for event in truth:
        by_step.setdefault(event.step, set()).update(event.sample_ids)
    diagnostic = result.report.to_dict() if result.report is not None else None
    measurements = evaluate(attempted, by_step, events, diagnostic, result.diagnosis_seconds,
                            max_delay=max_delay, top_k=top_k)

    if not faults:
        passed = result.last_completed_step == total_steps and measurements["detection"]["fp"] == 0
    else:
        ranking = measurements["sample_identification"]
        passed = bool(
            set(by_step) == {fault.step for fault in faults}
            and measurements["fault_in_window"]
            and ranking is not None and ranking["top_k_hit"]
        )
    experiment = {
        "experiment": scenario, "architecture": "MLP 784-128-64-10", "dataset": config.dataset,
        "injected_faults": [asdict(event) for event in truth],
        "scheduled_steps": sorted({fault.step for fault in faults}),
        "last_completed_step": result.last_completed_step,
        "run_seconds": runtime,
        "seed": config.seed,
        "event_total": len(events),
        "warning_total": sum(event["severity"] == "warning" and not event["stopping"] for event in events),
        "first_loss": metrics[0]["loss"], "last_loss": metrics[-1]["loss"],
        **measurements,
        "status": "pass" if passed else "fail",
    }
    write_json(output / "evaluation.json", experiment)
    return experiment


def write_summary(output: Path, payload: dict) -> None:
    write_json(output / "evaluation.json", payload)
    lines = [
        "# CPU digit fault evaluation",
        "",
        "Pass means a clean run finished without stopping, or a fault was localized and an affected sample ranked in the top K.",
        "",
        "| Experiment | Architecture | Injected fault | Injected step | Detected step | Failure window | Identified sample IDs | Diagnosis (s) | Result |",
        "| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for row in payload["experiments"]:
        faults = ", ".join(event["kind"] for event in row["injected_faults"]) or "None"
        alarm = row["detected_step"] if row["detected_step"] is not None else "Not Measured"
        window = row["failure_window"]
        window = f"({window[0]}, {window[1]}]" if window else "Not Measured"
        ranking = row["sample_identification"]
        samples = ranking["identified_sample_ids"] if ranking is not None else "Not Measured"
        elapsed = row["diagnosis_seconds"]
        elapsed = f"{elapsed:.4f}" if elapsed is not None else "Not Measured"
        steps = ", ".join(map(str, row["injected_steps"])) or "None"
        lines.append(
            f"| {row['experiment']} | {row['architecture']} | {faults} | {steps} | {alarm} | "
            f"{window} | {samples} | {elapsed} | {row['status']} |"
        )
    lines.extend(["", "The accompanying JSON includes fault metadata, alert counts, and ranking evidence."])
    (output / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=(*EXTENDED_SCENARIOS, "all", "extended"), default="all")
    parser.add_argument("--detector-mode", choices=DETECTOR_MODES, default="v1")
    parser.add_argument("--step", type=int, default=30)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--count", type=int)
    size.add_argument("--fraction", type=float)
    parser.add_argument("--severity", type=float)
    parser.add_argument("--fault-seed", type=int, default=73)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=("synthetic", "mnist"), default="synthetic")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--checkpoint-interval", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-delay", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = MLPConfig(
        dataset=args.dataset, samples=args.samples, batch_size=args.batch_size, epochs=args.epochs,
        learning_rate=args.learning_rate, seed=args.seed, checkpoint_interval=args.checkpoint_interval,
        detector=digit_detector(args.detector_mode),
    )
    output = args.output if args.output is not None else new_run_dir("fault-suite-")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh output directory for each fault suite")
    scenarios = {"all": SCENARIOS, "extended": EXTENDED_SCENARIOS}.get(args.scenario, (args.scenario,))
    results = []
    for name in scenarios:
        faults = scenario_faults(name, args.step, count=args.count, fraction=args.fraction, severity=args.severity)
        result = run_experiment(
            config, output / name, name, faults, fault_seed=args.fault_seed,
            data_dir=args.data_dir, max_delay=args.max_delay, top_k=args.top_k,
        )
        results.append(result)
        print(f"{name}: detected={result['detected_step']} window={result['failure_window']} {result['status']}")
    payload = {
        "config": asdict(config), "device": "cpu", "torch_version": torch.__version__,
        "cpu_threads": args.threads, "fault_seed": args.fault_seed,
        "max_delay": args.max_delay, "top_k": args.top_k,
        "additional_stopping_types": list(STOP_ON) if args.detector_mode == "v1" else [],
        "summary": summarize(results), "experiments": results,
    }
    write_summary(output, payload)
    print(f"Evaluation {output / 'evaluation.json'}")


if __name__ == "__main__":
    main()
