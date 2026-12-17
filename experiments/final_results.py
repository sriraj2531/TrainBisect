"""Audit the returned Day 13 archive and render final benchmark evidence."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from xml.etree import ElementTree
from zipfile import ZipFile

from experiments.day13_benchmark import campaign as day13_campaign
from experiments.day13_benchmark import detection_records, run_trial, write_csv, write_json
from experiments.day13_profile import capture
from experiments.day9_benchmark import configure_device
from experiments.final_benchmark import BASELINE, configuration_for, options_for


def audit(archive_path, output, cpu_path):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        digests = json.loads(archive.read("checksums.json"))
        if sorted(archive.namelist()) != sorted([*digests, "checksums.json"]):
            raise ValueError("Day 13 archive inventory differs from its manifest")
        for name, digest in digests.items():
            if sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
        execution = json.loads(archive.read("execution_manifest.json"))
        hardware = json.loads(archive.read("hardware.json"))
        if (execution["revisions"]["candidate"] != BASELINE or execution["device"] != "cuda"
                or hardware["gpu_name"] != "Tesla T4" or not hardware["cuda_verified"]):
            raise ValueError("Unexpected Day 13 baseline source or device")
        tests = list(ElementTree.fromstring(archive.read("correctness.xml")).iter("testcase"))
        passed = sum(all(test.find(tag) is None for tag in ("failure", "error", "skipped")) for test in tests)
        profiles = {}
        for profile in ("pilot", "full"):
            rows = [json.loads(line) for line in gzip.decompress(archive.read(f"{profile}/raw.jsonl.gz")).splitlines()]
            roster = day13_campaign(profile)
            if [{key: row[key] for key in expected} for row, expected in zip(rows, roster, strict=True)] != roster:
                raise ValueError(f"Unexpected {profile} roster")
            exact = [r["replay"] for r in rows if r["group"] == "replay"
                     and (r["replay"] or {}).get("localization_status") == "verified"
                     and r["replay"]["localization"]["first_failing_step"] == r["planned"][0]]
            profiles[profile] = dict(completed=sum(r["status"] == "completed" for r in rows), trials=len(rows),
                                     errors=sum(r["status"] != "completed" for r in rows),
                                     exact_replay=len(exact), replay_trials=sum(r["group"] == "replay" for r in rows))
        operator = json.loads(archive.read("operator_profile.json"))
    with gzip.open(cpu_path, "rt", encoding="utf-8") as stream:
        cpu = {r["id"]: r["stops"] for line in stream if (r := json.loads(line))["group"] == "detection"}
    gpu = {r["id"]: r["stops"] for r in rows if r["group"] == "detection"}
    if gpu != cpu:
        raise ValueError("Archived CPU and GPU stop outcomes differ")
    events = detection_records(rows)
    scores = {}
    for arm in ("day12", "combined"):
        items = [r for r in events if r["arm"] == arm]
        tp, fp, fn, warnings, stops = (sum(r[key] for r in items)
                                       for key in ("tp", "fp", "fn", "clean_warning", "clean_stop"))
        scores[arm] = dict(tp=tp, fn=fn, fp=fp, recall=tp/(tp+fn), precision=tp/(tp+fp), f1=2*tp/(2*tp+fp+fn),
                           healthy=sum(r["fault"] in {"clean","schedule"} for r in items),
                           healthy_warned=warnings, false_stops=stops)
    raw = {r["id"]:r for r in rows}
    misses = []
    for record in events:
        if record["arm"] != "combined" or not record["fn"]:
            continue
        trial = raw[record["id"]]
        fault, injection = record["fault"], record["injection"]
        warnings = sorted({e["anomaly_type"] for e in trial["events"] if e["observed_step"] >= injection
                           and e["severity"] == "warning"})
        if not record["executed"]:
            evidence = "Earlier stop interrupted training before this episode"
        elif fault == "transient_collapse":
            evidence = "Single attempt could not meet the two-attempt confirmation requirement"
        else:
            evidence = ("Vanishing-gradient advisory did not escalate. Archived events do not contain "
                        "all reference values needed to distinguish the loss gate from the norm gate")
        misses.append({key:record[key] for key in ("id", "model", "seed", "fault", "injection", "executed")} |
                      {"warning_types": ", ".join(warnings), "evidence": evidence})
    write_csv(output / "day13_misses.csv", misses)
    models = {}
    for model in dict.fromkeys(r["model"] for r in rows if r["group"] == "timing"):
        related = [r for r in rows if r["group"] == "timing" and r["model"] == model]
        arms = {name:{r["seed"]:r for r in related if r["arm"] == name} for name in ("native","day12","combined")}
        native, previous, combined = (arms[key] for key in ("native","day12","combined"))
        checkpoints = {key:median(r["runtime"]["checkpoint_writes"].get(key, 0) for r in combined.values())
                       for key in ("writes","capture_seconds","transfer_seconds","persistence_seconds",
                                   "serialization_seconds","integrity_seconds")}
        models[model] = dict(overhead=median(100*(r["wall_seconds"]/native[seed]["wall_seconds"]-1)
                                             for seed,r in combined.items()),
                             day12_speedup=median(previous[seed]["wall_seconds"]/r["wall_seconds"]
                                                  for seed,r in combined.items()), checkpoint_totals=checkpoints,
                             checkpoint_blocking_seconds=median(r["runtime"]["checkpoint_blocking_seconds"]
                                                                for r in combined.values()))
    write_json(output / "day13_baseline.json", dict(revision=BASELINE, result_sha256=sha256(archive_path.read_bytes()).hexdigest(),
               files_verified=len(digests), tests_passed=passed, tests=len(tests), profiles=profiles,
               cpu_gpu_detection_agreement=len(gpu), detection=scores, timing=models, misses=dict(Counter(r["fault"] for r in misses)),
               operator_counts=[dict(model=r["trial"]["model"], arm=r["trial"]["arm"], **r["operators"],
                                     cuda_sync_events=r["cuda_sync_events"], cuda_d2h_events=r["cuda_d2h_events"])
                                for r in operator if "trial" in r]))


def profile(device, output, quick):
    configure_device(device)

    def runner(row, selected_device, directory):
        return run_trial(row, selected_device, directory, detector_config=configuration_for(row["arm"]),
                         session_options=options_for(row))

    models = ("mlp", "cnn") if quick else ("mlp", "cnn", "resnet18", "resnet50")
    data = [capture(model, device, arm, runner, operator_trace=not model.startswith("resnet"))
            for model in models for arm in ("day13", "balanced")]
    write_json(output, data)


def plot(directory):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    names = {"day13": "Day 13", "runtime": "Runtime", "improved": "Detection", "lite": "Lite",
             "balanced": "Balanced", "full": "Full"}
    rows = [r for r in summary["detection"] if r["recall"] is not None]
    figure, axis = plt.subplots(figsize=(7, 3.5), layout="constrained")
    axis.bar([names[r["arm"]] for r in rows], [100*r["recall"] for r in rows], color="#236981")
    axis.set(ylim=(0, 103), ylabel="Recall over planned episodes (%)")
    axis.axhline(90, linestyle="--", color="#a1402e", label="90% target")
    axis.legend(loc="lower right")
    figure.savefig(directory / "detection.png", dpi=150)
    plt.close(figure)

    models = list(dict.fromkeys(r["model"] for r in summary["timing"] if r["group"] == "timing"))
    figure, axes = plt.subplots(1, len(models), figsize=(max(5,len(models)*2.6), 4), layout="constrained", squeeze=False)
    for axis, model in zip(axes[0], models, strict=True):
        rows = [r for r in summary["timing"] if r["group"] == "timing" and r["model"] == model and r["arm"] in names]
        axis.errorbar(range(len(rows)), [r["median"] for r in rows],
                      yerr=[[r["median"]-r["min"] for r in rows],[r["max"]-r["median"] for r in rows]],
                      fmt="o", color="#236981", capsize=3)
        axis.set_title(model)
        axis.set_xticks(range(len(rows)), [names[r["arm"]] for r in rows], rotation=45, ha="right")
    axes[0,0].set_ylabel("Wall time overhead above native (%)")
    figure.savefig(directory / "overhead.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day13", type=Path)
    parser.add_argument("--baseline-cpu", type=Path, default=Path("docs/results/day13/cpu/full/raw.jsonl.gz"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.day13:
        audit(args.day13, args.output, args.baseline_cpu)
    if args.profile:
        profile(args.device, args.output, args.quick)
    if args.plot:
        plot(args.plot)


if __name__ == "__main__":
    main()
