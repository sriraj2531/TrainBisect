"""Measure diagnosis costs and exercise image, tabular, and long-running replay."""

import argparse
from hashlib import sha256
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

from experiments.day9_benchmark import configure_device, environment, git_source, make_config, plan_cases, run_campaign, write_json
from experiments.day9_metrics import summarize
from experiments.day9_performance import pending_ids, run_performance, run_replay, verify_device
from experiments.day9_results import coverage
from experiments.day10_cuda_replay import source_fingerprint
from trainbisect import ReplayBatch, TrainBisect
from trainbisect.root_cause import RootCauseAnalyzer, RootCauseConfig
from trainbisect.schemas import AnomalyReport


def _measure(operation):
    process = psutil.Process()
    start_rss = peak_rss = process.memory_info().rss
    finished = Event()

    def sample_memory():
        nonlocal peak_rss
        while not finished.wait(0.002):
            peak_rss = max(peak_rss, process.memory_info().rss)

    sampler = Thread(target=sample_memory, daemon=True)
    sampler.start()
    start = perf_counter()
    try:
        result = operation()
        wall_ms = (perf_counter() - start) * 1000
    finally:
        finished.set()
        sampler.join()
    peak_rss = max(peak_rss, process.memory_info().rss)
    return result, {"wall_ms": wall_ms, "peak_rss_bytes": peak_rss, "rss_growth_bytes": peak_rss - start_rss}


def attribution_profile(repeats):
    torch.manual_seed(971)
    model = nn.Sequential(nn.Linear(48, 128), nn.ReLU(), nn.Linear(128, 6))
    inputs = torch.randn(384, 48)
    targets = torch.randint(6, (384,))
    inputs[17] *= 30
    with torch.no_grad():
        targets[17] = model(inputs[17:18]).argmin()
    batch = ReplayBatch(inputs, targets, sample_ids=list(range(len(inputs))))
    anomaly = AnomalyReport("profile", 1, None, "loss_spike", "critical", 1.0)
    variants = {
        "exact": RootCauseConfig(max_gradient_samples=None, use_vectorized_gradients=False),
        "vectorized": RootCauseConfig(max_gradient_samples=None, use_vectorized_gradients=True),
        "shortlisted": RootCauseConfig(max_gradient_samples=32, use_vectorized_gradients=True),
    }
    reports, rows = {}, []
    for variant, config in variants.items():
        analyze = RootCauseAnalyzer(config).analyze

        def run():
            return analyze(model, nn.CrossEntropyLoss(), batch, anomalies=[anomaly])

        reports[variant] = run()
        for _ in range(repeats):
            report, timing = _measure(run)
            rows.append({
                "variant": variant, **timing,
                "gradient_method": report.gradient_statistics["gradient_method"],
                "gradient_rows_measured": report.gradient_statistics["gradient_rows_measured"],
                "first_ranked_id": report.ranked_samples[0].sample_id,
            })

    def sample_norms(report):
        return {item.sample_id: item.gradient_norm for item in report.ranked_samples if item.gradient_norm is not None}

    exact = sample_norms(reports["exact"])
    comparisons = {}
    for variant in ("vectorized", "shortlisted"):
        measured = sample_norms(reports[variant])
        comparisons[variant] = {
            "compared_rows": len(measured),
            "gradient_norms_match_exact": bool(np.allclose(
                [measured[key] for key in sorted(measured)], [exact[key] for key in sorted(measured)],
                rtol=2e-5, atol=2e-6,
            )),
            "same_top_1": reports[variant].ranked_samples[0].sample_id == reports["exact"].ranked_samples[0].sample_id,
        }
    summary = {}
    for variant in variants:
        subset = [row for row in rows if row["variant"] == variant]
        times = sorted(row["wall_ms"] for row in subset)
        summary[variant] = {
            "median_ms": median(times), "p95_ms": times[ceil(0.95 * len(times)) - 1],
            "max_peak_rss_bytes": max(row["peak_rss_bytes"] for row in subset),
            "max_rss_growth_bytes": max(row["rss_growth_bytes"] for row in subset),
        }
    return {"raw": rows, "summary": summary, "comparisons": comparisons}


def run_case(output, name, model, loss, batches, *, fault_step, total_steps, interval, max_checkpoints=None):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005)
    row_with_fault = 2

    def batch_at(step):
        batch = batches[(step - 1) % len(batches)]
        if step != fault_step:
            return batch
        faulty = batch.inputs.clone()
        faulty[row_with_fault].fill_(float("nan"))
        return ReplayBatch(faulty, batch.targets, sample_ids=batch.sample_ids, batch_id=step)

    def train():
        with TrainBisect(
            model, optimizer, loss, run_dir=output / name, replay_batch=batch_at,
            checkpoint_interval=interval, replay_strategy="sequential", max_checkpoints=max_checkpoints,
            max_replayed_steps=total_steps * 4,
        ) as session:
            started = perf_counter()
            for step in range(1, total_steps + 1):
                batch = batch_at(step)
                attempt = session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids, batch_id=step)
                if attempt.should_stop:
                    break
        return session, step, perf_counter() - started

    (session, step, training_seconds), timing = _measure(train)
    payload = session.report.to_dict() if session.report else {}
    root = payload.get("root_cause") or {}
    statistics = root.get("gradient_statistics") or {}
    budget = payload.get("investigation_budget") or {}
    performance = payload.get("replay_performance") or {}
    localization = payload.get("localization") or {}
    first = (root.get("ranked_samples") or [{}])[0].get("sample_id")
    return {
        "name": name, "parameters": sum(tensor.numel() for tensor in model.parameters()), **timing,
        "processed_steps": step, "steps_per_second": step / training_seconds,
        "injected_step": fault_step, "expected_sample_id": batch_at(fault_step).sample_ids[row_with_fault],
        "verified_step": localization.get("first_failing_step"), "ranked_first_sample_id": first,
        "fidelity": payload.get("replay_fidelity"), "cause_category": root.get("cause_category"),
        "gradient_method": statistics.get("gradient_method"), "diagnosis_seconds": session.diagnosis_seconds,
        "counterfactual_attempts": budget.get("counterfactual_attempts", 0),
        "counterfactual_outcomes": [trial["outcome"] for trial in root.get("counterfactual_results", [])],
        "checkpoint_storage": session.checkpoints.storage_statistics(),
        "localization_replayed_steps": performance.get("replayed_steps"),
        "localization_checkpoint_restores": performance.get("checkpoint_restorations"),
        "missing_evidence": payload.get("missing_evidence", []),
    }


def data_cases(output, data_root, wine):
    from torchvision.datasets import MNIST
    from torchvision.models import resnet18

    generator = torch.Generator().manual_seed(983)
    digits = MNIST(root=data_root, train=True, download=False)
    digit_ids = torch.randperm(len(digits), generator=generator)[:32]
    images = digits.data[digit_ids, None].float() / 255
    image_batches = [
        ReplayBatch(x, y, sample_ids=ids.tolist())
        for x, y, ids in zip(images.split(8), digits.targets[digit_ids].split(8), digit_ids.split(8), strict=True)
    ]
    torch.manual_seed(983)
    image = resnet18(weights=None, num_classes=10)
    image.conv1 = nn.Conv2d(1, 64, 3, stride=1, padding=1, bias=False)
    image.maxpool = nn.Identity()
    results = [run_case(output, "mnist-resnet18", image, nn.CrossEntropyLoss(), image_batches,
                        fault_step=6, total_steps=8, interval=3)]
    if wine is not None:
        data = torch.tensor(np.loadtxt(wine, delimiter=";", skiprows=1, dtype=np.float32))
        row_ids = torch.randperm(len(data), generator=generator)[:128]
        inputs = data[row_ids, :-1]
        inputs = (inputs - inputs.mean(0)) / inputs.std(0).clamp_min(1e-6)
        regressions = [
            ReplayBatch(x, y, sample_ids=ids.tolist())
            for x, y, ids in zip(inputs.split(16), (data[row_ids, -1:] / 10).split(16), row_ids.split(16), strict=True)
        ]
        tabular = run_case(output, "tabular-wine", nn.Sequential(nn.Linear(11, 64), nn.Tanh(), nn.Linear(64, 1)),
                           nn.MSELoss(), regressions, fault_step=9, total_steps=12, interval=4)
        tabular["dataset_sha256"] = sha256(wine.read_bytes()).hexdigest()
        results.append(tabular)
    x = torch.linspace(-1, 1, 16).reshape(8, 2)
    regression = ReplayBatch(x, x[:, :1], sample_ids=list(range(len(x))))
    results.append(run_case(output, "retention-soak", nn.Linear(2, 1), nn.MSELoss(), [regression],
                            fault_step=600, total_steps=600, interval=83, max_checkpoints=4))
    return results


def campaign_acceptance(config, raw, timed, replay=None):
    """Require each planned trial exactly once, including failed replay boundaries."""
    planned = pending_ids(config)
    counts = {
        "diagnosis": coverage(raw, [case.experiment_id for case in plan_cases(config)]),
        "performance": coverage(timed, planned["performance"]),
    }
    if replay is not None:
        counts["replay"] = coverage(replay, planned["replay"])
    complete = all(
        item["expected"] == item["recorded"] == item["completed"]
        and not item["missing_ids"] and not item["unexpected_ids"] and not item["duplicate_ids"]
        for item in counts.values()
    ) and (replay is None or all(row.get("boundary_correct") is True for row in replay))
    return {"coverage": counts, "complete": complete}


def held_out_campaign(output, data_root, source):
    from torchvision.datasets import MNIST

    config = make_config("cpu", "standard", {"detectors": ["v3", "v5"]})
    raw = run_campaign(output, config, source, data_root)
    dataset = MNIST(root=data_root, train=True, download=False)
    timed = run_performance(output, config, data_root, dataset=dataset)
    replay = run_replay(output, config, data_root, dataset=dataset)
    device = verify_device(output, "cpu")
    baseline_path = Path(__file__).resolve().parent.parent / "docs/results/day9/cpu/raw_results/raw_results.jsonl.gz"
    with gzip.open(baseline_path, "rt", encoding="utf-8") as stream:
        baseline = {
            row["experiment_id"]: row for row in map(json.loads, stream)
            if row["detector"] in config["detectors"] and row["status"] == "completed"
        }
    comparison = {
        "historical_cases": len(baseline),
        "paired_cases": sum(row["experiment_id"] in baseline and row["status"] == "completed" for row in raw),
        "stopping_step_changes": sum(
            row["stop_step"] != baseline[row["experiment_id"]]["stop_step"]
            for row in raw if row["experiment_id"] in baseline and row["status"] == "completed"
        ),
    }
    report_times = sorted(row["investigation_seconds"] for row in raw
                          if row["status"] == "completed" and row["investigation_seconds"] is not None)
    result = {
        **summarize(raw), "historical_comparison": comparison, "device_preflight": device,
        **campaign_acceptance(config, raw, timed, replay),
        "median_report_seconds": median(report_times) if report_times else None,
        "p95_report_seconds": report_times[ceil(0.95 * len(report_times)) - 1] if report_times else None,
        "timed_repetitions": len(timed), "replay_trials": len(replay),
        "verified_replay_trials": sum(row["status"] == "completed" and row["boundary_correct"] for row in replay),
    }
    result["complete"] = result["complete"] and device["verified"]
    write_json(output / "diagnosis-summary.json", result)
    if not result["complete"]:
        raise SystemExit("Some CPU controls did not complete. Consult diagnosis-summary.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--wine-csv", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--held-out", action="store_true", help="Run the frozen CPU V3/V5 campaign and replay controls")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    configure_device("cpu")
    source = {**git_source(), "source_sha256": source_fingerprint()}
    if args.held_out:
        held_out_campaign(args.output, args.data, source)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    results = {
        "environment": environment("cpu", source),
        "attribution": attribution_profile(args.repeats),
        "case_studies": data_cases(args.output, args.data, args.wine_csv),
    }
    write_json(args.output / "results.json", results)
    if any(case["verified_step"] != case["injected_step"] for case in results["case_studies"]):
        raise SystemExit("A case study failed to verify the injected boundary. Consult results.json.")


if __name__ == "__main__":
    main()
