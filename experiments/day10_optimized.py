"""Run matched Day 10 monitoring arms against the frozen Day 9 workload."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from day10_baseline import (
    ARCHITECTURES, aggregate_trials, measure_trial, profile_trial, run_training, write_json, write_table,
)
from day10_source import DAY9_BASELINE, activated_source, file_sha256

FROZEN = ("pytorch", "frozen_v3")
CANDIDATE = (
    "pytorch", "current_v3", "batching", "accumulation", "hooks", "logging",
    "full", "lightweight", "adaptive", "calibrated", "v5",
)
DETECTION = ("current_v3", "full", "lightweight", "adaptive", "calibrated", "v5")
HELD_OUT = (419, 431, 449, 463, 479, 491)
SELECTED_FAULTS = (
    "nan_loss", "inf_gradient", "loss_spike", "exploding_gradient", "vanishing_gradient",
    "corrupt_input", "activation_shift", "intermittent",
)


def configure(context, arm):
    if arm in {*FROZEN, "current_v3", "v5"}:
        return context, None
    from trainbisect import CalibrationConfig, MonitoringConfig, RunLogConfig
    from trainbisect.anomaly_detector import AnomalyDetector

    combined = arm in {"full", "lightweight", "adaptive", "calibrated"}
    mode = arm if arm in {"lightweight", "adaptive"} else "full"
    monitoring = MonitoringConfig(
        mode=mode, batch_scalar_transfers=combined or arm == "batching",
        fast_norms=combined or arm == "accumulation", fast_activation_hooks=combined or arm == "hooks",
    ) if arm != "logging" else None
    config = replace(
        context.detector.config, monitoring=monitoring,
        v3_calibration=CalibrationConfig() if arm == "calibrated" else None,
    )
    context.detector = AnomalyDetector(config)
    return context, RunLogConfig() if combined or arm == "logging" else None


def timing(args, config, dataset, arms):
    from experiments.day9_benchmark import make_context, make_plan, seed_all
    from experiments.day9_performance import performance_case

    output = args.output
    traces = output / "traces"
    traces.mkdir()
    rows, components, counters = [], [], []
    with TemporaryDirectory(dir=output, prefix="timing-") as temporary:
        work = Path(temporary)
        for architecture in args.models:
            active_arms = arms if args.device == "cuda" or architecture != "resnet18" else tuple(
                arm for arm in arms if arm in {"pytorch", "frozen_v3", "current_v3", "full", "lightweight", "adaptive"}
            )
            print(f"{architecture}: {', '.join(active_arms)}", flush=True)
            for rep in range(config["performance_repetitions"]):
                case = performance_case(architecture, config, rep)
                plan = make_plan(case, config, args.data, dataset=dataset)

                def prepare(arm, steps):
                    seed_all(case.seed)
                    variant = replace(case, detector="v5") if arm == "v5" else case
                    context, log = configure(make_context(variant, config, plan), arm)
                    return context, [context.batch_at(step) for step in range(1, steps + 1)], log

                offset = rep % len(active_arms)
                for arm in active_arms[offset:] + active_arms[:offset]:
                    mode = "pytorch" if arm == "pytorch" else "frozen_v3"
                    directory = work / f"{architecture}-{rep}-{arm}"
                    context, batches, log = prepare(arm, config["performance_warmup_steps"])
                    run_training(context, config, batches, mode, directory.with_name(directory.name + "-warm"),
                                 log_config=log)
                    context, batches, log = prepare(arm, config["performance_steps"])
                    result = measure_trial(context, config, batches, mode, directory, log_config=log)
                    rows.append({"architecture": architecture, "mode": arm, "rep": rep, "seed": case.seed,
                                 "batch_size": case.batch_size, **result})
                if rep == 0:
                    for arm in active_arms:
                        mode = "pytorch" if arm == "pytorch" else "frozen_v3"
                        directory = work / f"{architecture}-{arm}-profile"
                        context, batches, log = prepare(arm, config["performance_warmup_steps"])
                        run_training(context, config, batches, mode, directory.with_name(directory.name + "-warm"),
                                     log_config=log)
                        context, batches, log = prepare(arm, min(args.profile_steps, config["performance_steps"]))
                        events, counts = profile_trial(
                            context, config, batches, mode, directory, traces / f"{architecture}-{arm}.json.gz",
                            architecture, label=arm, log_config=log,
                        )
                        components.extend(events)
                        counters.append(counts)
    write_json(output / "timing_raw.json", rows)
    write_table(output / "timing_summary.csv", aggregate_trials(rows, arms))
    write_table(output / "profiler_components.csv", components)
    write_table(output / "profiler_counts.csv", counters)


def detection(args, config, dataset):
    from experiments import day9_benchmark as benchmark
    from experiments.day9_metrics import assessment, detection_metrics, localization_metrics, ratio

    if args.smoke or args.historical_faults:
        settings = {**config, "models": list(args.models), "detectors": ["v3"]}
    else:
        settings = {**config, "models": list(args.models), "detectors": ["v3"], "seeds": list(HELD_OUT),
                    "fault_categories": list(SELECTED_FAULTS), "max_severities": 1}
    cases = benchmark.plan_cases(settings)
    if not args.smoke and not args.historical_faults:
        cases = [case for case in cases if case.injection_step is None or case.seed in HELD_OUT[:2]]
    arms = ("frozen_v3",) if args.arm == "frozen" else DETECTION
    if args.smoke and args.arm != "frozen":
        arms = ("full", "adaptive", "calibrated")
    rows = []
    factory = benchmark.make_context
    with TemporaryDirectory(dir=args.output, prefix="faults-") as temporary:
        for index, case in enumerate(cases):
            plan = benchmark.make_plan(case, settings, args.data, dataset=dataset)
            reference = (
                benchmark.reference_trace(case, settings, plan, enabled=False),
                benchmark.reference_trace(case, settings, plan, enabled=True),
            )
            for arm in arms:
                def make_context(*params, **kwargs):
                    return configure(factory(*params, **kwargs), arm)[0]

                variant = replace(case, detector="v5") if arm == "v5" else case
                with patch.object(benchmark, "make_context", make_context):
                    result = benchmark.run_case(variant, settings, plan, reference, Path(temporary) / f"{index}-{arm}")
                rows.append({"arm": arm, **result})
            if (index + 1) % 16 == 0:
                print(f"Detection cases: {index + 1}/{len(cases)}", flush=True)
    summaries = {}
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
        planned = [row for row in group if row["expected_policy"] == "stop"]
        transient = [
            row for row in planned if row["duration"] == 1
            and row["executed"] and row["symptom_step"] is not None and not assessment(row)["matched"]
        ]
        summaries[arm] = {
            **detection_metrics(group), "planned_stop_faults": len(planned),
            "planned_stop_recall": ratio(sum(assessment(row)["matched"] for row in planned), len(planned)),
            "missed_observable_transient_faults": dict(Counter(row["fault"] for row in transient)),
            "replay": localization_metrics(group),
        }
    write_json(args.output / "detection_raw.json", rows)
    write_json(args.output / "detection_summary.json", summaries)


def run(args, source):
    from torchvision.datasets import MNIST
    from experiments.day9_benchmark import configure_device, environment, make_config

    configure_device(args.device)
    config = make_config(args.device, "smoke" if args.smoke else "standard")
    dataset = MNIST(root=args.data, train=True, download=args.download)
    data_hash = sha256()
    for tensor in (dataset.data, dataset.targets):
        data_hash.update(tensor.numpy().tobytes())
    args.output.mkdir(parents=True)
    write_json(args.output / "environment.json", {
        **environment(args.device, source), "dataset_sha256": data_hash.hexdigest(),
        "runner_sha256": file_sha256(__file__), "frozen_day9_commit": DAY9_BASELINE,
    })
    write_json(args.output / "configuration.json", {
        "day9": config, "models": args.models, "profile_steps": args.profile_steps, "arm": args.arm,
        "held_out_seeds": HELD_OUT, "historical_faults": args.historical_faults,
    })
    if not args.detection_only:
        timing(args, config, dataset, FROZEN if args.arm == "frozen" else CANDIDATE)
    if args.detection_only or not args.timing_only:
        detection(args, config, dataset)
    if args.replay:
        from experiments import day9_performance

        factory = day9_performance.make_context

        def make_context(*params, **kwargs):
            return configure(factory(*params, **kwargs), "full" if args.arm == "candidate" else "frozen_v3")[0]

        with patch.object(day9_performance, "make_context", make_context):
            rows = day9_performance.run_replay(args.output, {**config, "models": list(args.models)}, args.data, dataset=dataset)
        write_json(args.output / "replay_summary.json", {
            "controls": len(rows), "verified_boundaries": sum(bool(row.get("boundary_correct")) for row in rows),
            "statuses": dict(Counter(row["status"] for row in rows)),
        })


def compare(frozen, candidate, output):
    def read(directory, file):
        return json.loads((directory / file).read_text(encoding="utf-8"))

    old_env, new_env = (read(path, "environment.json") for path in (frozen, candidate))
    for key in ("versions", "requested_device", "gpu", "dataset_sha256", "runner_sha256"):
        if old_env[key] != new_env[key]:
            raise ValueError(f"Paired runs differ in {key}")
    before, after = (read(path, "timing_raw.json") for path in (frozen, candidate))
    paired = {(row["architecture"], row["rep"]): row for row in before if row["mode"] == "frozen_v3"}
    old_pytorch = {(row["architecture"], row["rep"]): row for row in before if row["mode"] == "pytorch"}
    old = {(row["architecture"], row["mode"]): row for row in aggregate_trials(before, FROZEN)}
    rows = []
    for row in aggregate_trials(after, CANDIDATE):
        baseline = old[row["architecture"], "frozen_v3"]
        rows.append({**row, "frozen_median_ms": baseline["total_median_ms"],
                     "frozen_paired_overhead_percent": baseline["paired_overhead_percent"],
                     "speedup_over_frozen": baseline["total_median_ms"] / row["total_median_ms"]})
    write_table(output / "comparison.csv", rows)
    mismatches = []
    for row in after:
        key = row["architecture"], row["rep"]
        ref = paired[key]
        if any(row[name] != ref[name] for name in ("state_sha256", "seed", "batch_size", "steps", "samples")):
            mismatches.append((key, row["mode"]))
        if ref["state_sha256"] != old_pytorch[key]["state_sha256"]:
            mismatches.append((key, "frozen_pytorch"))
    write_json(output / "parity.json", {"comparisons": len(after), "mismatches": mismatches,
                                       "reference": old_env["source"], "candidate": new_env["source"]})
    if mismatches:
        raise RuntimeError(f"Paired workload or training state differed: {mismatches}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", choices=("frozen", "candidate"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    parser.add_argument("--profile-steps", type=int, default=4)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--historical-faults", action="store_true")
    parser.add_argument("--replay", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--timing-only", action="store_true")
    group.add_argument("--detection-only", action="store_true")
    args = parser.parse_args()
    if args.arm == "frozen" and args.revision != DAY9_BASELINE:
        parser.error("Frozen runs require the exact Day 9 revision.")
    if len(set(args.models)) != len(args.models) or args.profile_steps < 1:
        parser.error("Use distinct models and positive profiler steps.")
    with activated_source(args.source, args.revision) as source:
        run(args, source)


if __name__ == "__main__":
    main()
