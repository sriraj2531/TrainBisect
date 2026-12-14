"""Run and verify the 36 frozen Day 9 replay controls on a CUDA device."""

import argparse
from dataclasses import dataclass
import gzip
from hashlib import sha256
import math
from pathlib import Path
from statistics import median

from experiments.day9_benchmark import (
    configure_device,
    environment,
    json_read,
    make_config,
    now,
    read_records,
    write_json,
)
from experiments.day9_performance import pending_ids, run_replay, verify_device
from experiments.day9_results import coverage
from experiments.day9_verify_gpu_results import DEVICE_CHECKS, read_object


ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = ROOT / "docs/results/day9/gpu"
BASELINE_REVISION = "af078425b31dedad0c3287d091ed4fefaadc5050"
CONTROL_COUNT = 36
SCENARIO_FIELDS = ("architecture", "method", "seed", "length", "fault_position")
MEASUREMENT_FIELDS = (
    "wall_seconds", "queries", "replayed_attempts", "checkpoint_restores",
    "checkpoint_storage_bytes", "gpu_peak_allocated_bytes",
)
RESULT_FILES = ("run.json", "replay_raw.jsonl", "cuda_verification.json", "comparison.json")


@dataclass(frozen=True)
class Baseline:
    config: dict
    environment: dict
    dataset_sha256: str
    replay_sha256: str
    rows: list[dict]


def source_fingerprint(root: Path = ROOT) -> str:
    """Identify the precise Python sources and protocol in a checkout or source bundle."""
    paths = [root / "experiments/day9_protocol.json"]
    for directory in ("trainbisect", "examples", "experiments"):
        paths.extend((root / directory).rglob("*.py"))
    digest = sha256()
    for path in sorted(paths, key=lambda candidate: candidate.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(name + b"\0" + sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_baseline(directory: Path = BASELINE_DIR) -> Baseline:
    """Load the tracked reference only after checking its archived digests and roster."""
    checksums = json_read(directory / "archive_integrity_manifest.json")["sha256"]
    metadata = {}
    for name in ("benchmark_config.json", "environment.json", "execution_log.json"):
        content = (directory / name).read_bytes()
        if sha256(content).hexdigest() != checksums[name]:
            raise ValueError(f"Day 9 baseline checksum mismatch for {name}")
        metadata[name] = read_object(content)

    replay_sha256 = checksums["replay_raw.jsonl"]
    with gzip.open(directory / "raw_results/replay_raw.jsonl.gz", "rb") as stream:
        content = stream.read()
    if sha256(content).hexdigest() != replay_sha256:
        raise ValueError("Day 9 baseline checksum mismatch for replay records")

    config = metadata["benchmark_config.json"]
    baseline_environment = metadata["environment.json"]
    if config != make_config("cuda", "standard"):
        raise ValueError("The current protocol differs from the frozen Day 9 CUDA configuration")
    if (baseline_environment["source"]["revision"] != BASELINE_REVISION
        or baseline_environment["requested_device"] != "cuda"):
        raise ValueError("Unexpected Day 9 replay baseline source or device")

    rows = [read_object(line) for line in content.splitlines()]
    planned = pending_ids(config)["replay"]
    actual = {row["experiment_id"] for row in rows}
    if len(rows) != CONTROL_COUNT or actual != set(planned) or any(
        row.get("device") != "cuda" or row.get("status") != "completed"
        or row.get("boundary_correct") is not True or row.get("boundary") != row.get("injected_step")
        for row in rows
    ):
        raise ValueError("The archived baseline does not contain all 36 correct CUDA controls")

    return Baseline(
        config, baseline_environment, metadata["execution_log.json"]["dataset_sha256"], replay_sha256, rows,
    )


def _valid_measurements(row: dict, gpu_bytes: int) -> bool:
    elapsed = row.get("wall_seconds")
    gpu = [row.get(f"gpu_{stage}_allocated_bytes") for stage in ("start", "end", "peak")]
    counts = [row.get(field) for field in MEASUREMENT_FIELDS[1:-1]]
    if (type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0
        or not all(type(value) is int and value > 0 for value in counts)
        or not all(type(value) is int and value >= 0 for value in gpu)):
        return False
    return (
        row["queries"] == row["checkpoint_restores"]
        and 0 < gpu[2] <= gpu_bytes
        and max(gpu[:2]) <= gpu[2]
    )


def compare_replay(rows: list[dict], baseline: Baseline, gpu_bytes: int) -> dict:
    """Check every candidate against its paired scenario and report timing and allocation."""
    reference = {row["experiment_id"]: row for row in baseline.rows}
    counts = coverage(rows, reference)
    errors = []
    matched = {}
    duplicates = set(counts["duplicate_ids"])
    for row in rows:
        identity = row["experiment_id"]
        original = reference.get(identity)
        if original is None or identity in duplicates:
            continue
        if row["status"] != "completed":
            errors.append(f"{identity}: {row['status']}: {row.get('reason', 'reason unavailable')}")
        elif row.get("device") != "cuda" or any(row.get(key) != original[key] for key in SCENARIO_FIELDS):
            errors.append(f"{identity}: scenario or device differs from the baseline")
        elif (
            type(row.get("boundary")) is not int
            or row["boundary"] != original["boundary"]
            or row.get("injected_step") != original["injected_step"]
            or row.get("boundary_correct") is not True
        ):
            errors.append(f"{identity}: incorrect failure boundary")
        elif not row.get("started_at") or not row.get("finished_at") or not _valid_measurements(row, gpu_bytes):
            errors.append(f"{identity}: invalid replay timing, counters or CUDA allocation")
        else:
            matched[identity] = row

    grouped = []
    for architecture, method in sorted({(row["architecture"], row["method"]) for row in matched.values()}):
        pairs = [(reference[key], row) for key, row in matched.items()
                 if row["architecture"] == architecture and row["method"] == method]
        grouped.append({
            "architecture": architecture, "method": method, "paired_controls": len(pairs),
            **{field: {"baseline": median(old[field] for old, _ in pairs),
                       "candidate": median(new[field] for _, new in pairs)}
               for field in MEASUREMENT_FIELDS},
        })
    return {
        "coverage": counts, "matched_controls": len(matched),
        "maximum_boundary_error": max(
            (abs(row["boundary"] - reference[row["experiment_id"]]["boundary"])
             for row in rows if row["experiment_id"] in reference and type(row.get("boundary")) is int),
            default=None,
        ),
        "complete": len(matched) == CONTROL_COUNT and not (
            counts["unexpected_ids"] or counts["duplicate_ids"]
        ),
        "errors": errors, "paired_medians": grouped,
    }


def dataset_fingerprint(dataset) -> str:
    """Match the original benchmark's hash of the MNIST training tensors."""
    digest = sha256()
    for tensor in (dataset.data, dataset.targets):
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _comparison(output: Path, baseline: Baseline) -> dict:
    metadata = json_read(output / "run.json")
    device = json_read(output / "cuda_verification.json")
    recorded = metadata["environment"]
    gpu = recorded.get("gpu") or {}
    gpu_bytes = gpu.get("total_memory_bytes", 0)
    if (
        recorded.get("requested_device") != "cuda" or recorded.get("cuda_available") is not True
        or not recorded.get("cuda_version") or not gpu.get("name")
        or type(gpu_bytes) is not int or gpu_bytes <= 0
        or len(gpu.get("capability", ())) != 2 or not recorded.get("versions", {}).get("torch")
    ):
        raise ValueError("The result metadata does not identify a CUDA device and runtime")
    if (
        metadata.get("baseline_revision") != BASELINE_REVISION
        or metadata.get("replay_sha256") != baseline.replay_sha256
        or metadata.get("dataset_sha256") != baseline.dataset_sha256
        or metadata.get("config") != baseline.config
    ):
        raise ValueError("The candidate uses a different baseline, dataset or protocol")
    if recorded.get("source", {}).get("fingerprint") != source_fingerprint():
        raise ValueError("Candidate source fingerprint differs from the current checkout or bundle")

    comparison = compare_replay(read_records(output / "replay_raw.jsonl"), baseline, gpu_bytes)
    checks = device.get("checks", {})
    preflight = (
        device.get("device") == "cuda" and bool(device.get("executed_at")) and device.get("verified") is True
        and all(checks.get(check) is True for check in DEVICE_CHECKS)
    )
    comparison["device_preflight"] = preflight
    comparison["complete"] = comparison["complete"] and preflight
    comparison["baseline_gpu_name"] = baseline.environment["gpu"]["name"]
    comparison["candidate_gpu_name"] = gpu["name"]
    comparison["same_gpu_model"] = comparison["baseline_gpu_name"] == comparison["candidate_gpu_name"]
    return comparison


def verify_results(output: Path, baseline: Baseline) -> dict:
    """Check output digests and independently recompute the CUDA parity result."""
    manifest = json_read(output / "integrity.json")
    if manifest != {name: _file_sha256(output / name) for name in RESULT_FILES}:
        raise ValueError("CUDA replay result integrity check failed")
    comparison = _comparison(output, baseline)
    if comparison != json_read(output / "comparison.json"):
        raise ValueError("Stored comparison differs from the recomputed result")
    return comparison


def run_cuda(output: Path, data_root: Path, *, download: bool = False) -> dict:
    """Run the CUDA preflight and the frozen replay controls in a fresh output directory."""
    configure_device("cuda")
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    baseline = load_baseline()
    from torchvision.datasets import MNIST

    dataset = MNIST(root=data_root, train=True, download=download)
    dataset_sha256 = dataset_fingerprint(dataset)
    if dataset_sha256 != baseline.dataset_sha256:
        raise ValueError("MNIST training data differs from the frozen Day 9 dataset")

    output.mkdir(parents=True, exist_ok=False)
    (output / "work").mkdir()
    (output / "replay_raw.jsonl").touch()
    write_json(output / "run.json", {
        "created_at": now(), "baseline_revision": BASELINE_REVISION, "replay_sha256": baseline.replay_sha256,
        "dataset_sha256": dataset_sha256, "config": baseline.config,
        "environment": environment("cuda", {"method": "source_fingerprint", "fingerprint": source_fingerprint()}),
    })
    device = verify_device(output, "cuda")
    if device["verified"]:
        print(f"Running {CONTROL_COUNT} CUDA replay controls. Completed cases are recorded in replay_raw.jsonl.", flush=True)
        run_replay(output, baseline.config, data_root, dataset=dataset)
    comparison = _comparison(output, baseline)
    write_json(output / "comparison.json", comparison)
    write_json(output / "integrity.json", {name: _file_sha256(output / name) for name in RESULT_FILES})
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute the frozen controls on CUDA")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--data", type=Path, default=Path("data"))
    run.add_argument("--download", action="store_true")
    verify = commands.add_parser("verify", help="recompute parity from a completed result directory")
    verify.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = (
            run_cuda(args.output, args.data, download=args.download)
            if args.command == "run"
            else verify_results(args.output, load_baseline())
        )
    except (OSError, RuntimeError, TypeError, KeyError, ValueError) as error:
        parser.exit(1, f"CUDA replay validation failed. {error}\n")
    status = "verified" if result["complete"] else "incomplete"
    print(f"CUDA replay validation {status}. Matched {result['matched_controls']}/{CONTROL_COUNT} controls.")
    raise SystemExit(0 if result["complete"] else 1)


if __name__ == "__main__":
    main()
