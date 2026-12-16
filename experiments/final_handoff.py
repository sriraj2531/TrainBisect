"""Build the final Colab and Kaggle notebook and its pinned offline source ZIP."""

import argparse
import json
from pathlib import Path
import subprocess

from experiments.day12_handoff import code
from experiments.day13_handoff import notebook, pack
from experiments.final_benchmark import BASELINE


KAGGLE_SOURCE_LIMIT_BYTES = 1_000_000
SOURCE_CHUNK_SIZE = 4096


def build(revision, archive, output):
    pins = {"day13": BASELINE}
    source_hash = pack(archive, revision, pins=pins)
    document = notebook(revision, source_hash, archive.read_bytes(), pins=pins, source_chunk_size=SOURCE_CHUNK_SIZE)
    cells = {cell["id"]: cell for cell in document["cells"]}
    cells["instructions"]["source"] = [
        "# TrainBisect final GPU benchmark\n",
        "Select a Tesla T4 accelerator in Colab or Kaggle and run all cells. "
        "Keep the executed notebook and downloaded results ZIP.\n",
        "The offline source is embedded. Use `PROFILE = 'pilot'` to validate the setup. "
        "The default `full` runs the pilot before the full benchmark.\n",
    ]
    cells["setup"]["source"] = [line.replace("trainbisect-day13-", "trainbisect-final-")
                                for line in cells["setup"]["source"]]
    correctness = cells["correctness"]["source"]
    index = next(i for i, line in enumerate(correctness) if '"tests/test_phase3_detection.py"' in line)
    correctness.insert(index, '    "tests/test_final_monitoring.py", "tests/test_detector.py",\n')
    cells["benchmark"].update(code("benchmark", """
        def run_campaign(profile):
            directory = output / profile
            ran = stage(profile, ["-m", "experiments.final_benchmark", "--output", directory,
                                 "--profile", profile, "--device", device, "--baseline", workspace / "day13",
                                 "--revision", REVISIONS["candidate"]])
            if not ran:
                return False
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            exact = summary["exact_replay"] == summary["replay_runs"] and summary["replay_runs"] > 0
            parity = summary["state_parity"] == summary["timing_matches"]
            execution[profile].update(exact_replay=exact, training_state_parity=parity,
                                      mixed_precision_replay_trials=summary["amp_replay_runs"])
            plotted = stage(f"{profile}_plots", ["-m", "experiments.final_results", "--plot", directory])
            return exact and parity and plotted

        pilot_ok = preflight_ok and correctness_ok and run_campaign("pilot")
        full_ok = False
        if pilot_ok:
            stage("operator_profile", ["-m", "experiments.final_results", "--profile", "--device", device,
                                       "--output", output / "operator_profile.json",
                                       *(["--quick"] if PROFILE == "pilot" else [])])
            if PROFILE == "full":
                full_ok = run_campaign("full")
        if PROFILE == "full" and not pilot_ok:
            execution["full"] = {"status": "skipped", "reason": "Pilot or correctness checks failed"}
    """))
    payload = (json.dumps(document, indent=1) + "\n").encode("utf-8")
    if len(payload) >= KAGGLE_SOURCE_LIMIT_BYTES:
        raise ValueError(f"Notebook size {len(payload):,} bytes exceeds Kaggle's source limit")
    output.write_bytes(payload)
    return source_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, default=Path("notebooks/final_gpu_benchmark.ipynb"))
    parser.add_argument("--source", type=Path, default=Path("notebooks/trainbisect_final_source.zip"))
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", f"{args.revision}^{{commit}}"], text=True).strip()
    for path in (args.output, args.source):
        path.parent.mkdir(parents=True, exist_ok=True)
    print(revision, build(revision, args.source, args.output))


if __name__ == "__main__":
    main()
