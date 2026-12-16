"""Verify a Day 9 result ZIP and recompute metrics without running GPU experiments."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re
import zipfile

from experiments.day9_benchmark import plan_cases
from experiments.day9_results import METADATA_FILES, RAW_FILES, TABLES, compute_summary, csv_text


REQUIRED = set(METADATA_FILES + RAW_FILES + tuple(TABLES) + ("summary.json", "gpu_evaluation_report.md"))
SHA1 = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
DEVICE_CHECKS = {
    "on_requested_device", "metrics_collected", "verified_boundary", "training_weights_isolated",
    "optimizer_isolated", "live_rng_advanced_for_dropout", "checkpoint_contains_device_rng",
    "device_rng_restored", "checkpoint_restored_step", "restored_optimizer_device",
}
STATUSES = {"completed", "error", "skipped"}


def check_member(name):
    path = PurePosixPath(name)
    return (
        not path.is_absolute() and "\\" not in name and path.as_posix() == name
        and not any(part in {"..", "."} or ":" in part for part in path.parts)
    )


def read_object(data):
    def invalid(token):
        raise ValueError(f"Non-finite JSON token {token}")
    return json.loads(data, parse_constant=invalid)


def check_rows(records, device, errors, filename):
    seen = set()
    for row in records:
        identity = row["experiment_id"]
        if not isinstance(identity, str) or not identity:
            errors.append(f"{filename}: invalid experiment identifier")
        if identity in seen:
            errors.append(f"{filename}: duplicate experiment {identity}")
        seen.add(identity)
        if row["device"] != device or row["status"] not in STATUSES:
            errors.append(f"{filename}: inconsistent status or device for {identity}")
        if not row["started_at"] or not row["finished_at"]:
            errors.append(f"{filename}: missing timestamps for {identity}")


def verify_archive(path, *, source_revision=None, expect_device="cuda", require_standard=False):
    """Return a structured consistency report for a possibly incomplete campaign."""
    errors, notes = [], []
    recomputed = None
    revision = None
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)) or any(not check_member(name) for name in names):
                raise ValueError("Archive has duplicate or unsafe paths")
            if any(info.file_size > 256 * 1024**2 for info in infos) or sum(
                info.file_size for info in infos
            ) > 512 * 1024**2:
                raise ValueError("Archive exceeds the supported result size")
            integrity = read_object(archive.read("integrity_manifest.json"))
            if integrity["schema"] != 1 or not integrity["created_at"]:
                raise ValueError("Invalid integrity metadata")
            checksums = integrity["sha256"]
            if set(names) != set(checksums) | {"integrity_manifest.json"} or not REQUIRED <= set(checksums):
                raise ValueError("Integrity manifest and required artifact files differ")
            for name, expected in checksums.items():
                if not isinstance(expected, str) or SHA256.fullmatch(expected) is None:
                    errors.append(f"Invalid SHA-256 for {name}")
                elif sha256(archive.read(name)).hexdigest() != expected:
                    errors.append(f"Integrity check failed for {name}")
            if errors:
                return report(path, expect_device, revision, errors, notes, None)
            config, environment, manifest, log, device_check = (
                read_object(archive.read(name)) for name in ("benchmark_config.json", "environment.json",
                "experiment_manifest.json", "execution_log.json", "cuda_verification.json")
            )
            revision = environment["source"]["revision"]
            if not SHA1.fullmatch(revision):
                errors.append("Source revision is missing or malformed")
            if source_revision and revision != source_revision:
                errors.append("Source revision differs from the requested pin")
            if environment["source"].get("tracked_worktree_dirty"):
                errors.append("Source metadata declares changes outside the pinned commit")
            archive_hash = environment["source"].get("archive_sha256")
            if environment["source"].get("method") == "zip" and (
                not archive_hash or not SHA256.fullmatch(archive_hash)
            ):
                errors.append("Offline source checksum is missing or malformed")
            mode = config["mode"]
            if mode not in {"smoke", "standard", "extended"} or (require_standard and mode == "smoke"):
                errors.append("Experiment mode does not provide the required final coverage")
            if require_standard and (len(config["seeds"]) < 3 or set(config["models"]) != {"mlp", "cnn", "resnet18"}
                                     or set(config["detectors"]) != {"v3", "v5"}):
                errors.append("Final comparison requires three seeds, MLP/CNN/ResNet-18 and both detector modes")
            if config["device"] != expect_device or environment["requested_device"] != expect_device:
                errors.append("Recorded device differs from the expected device")
            if not environment["cpu"] or not environment["python"] or not environment["versions"]["torch"]:
                errors.append("Required environment metadata is missing")
            if expect_device == "cuda":
                gpu = environment.get("gpu") or {}
                if not (environment["cuda_available"] and environment["cuda_version"] and gpu.get("name")
                        and gpu.get("total_memory_bytes", 0) > 0 and len(gpu.get("capability", [])) == 2):
                    errors.append("No recorded CUDA hardware evidence")
            if device_check["device"] != expect_device:
                errors.append("Device verification was recorded for a different device")
            if (not device_check.get("executed_at") or not device_check["verified"]
                or not DEVICE_CHECKS <= device_check["checks"].keys()
                or any(device_check["checks"][check] is not True for check in DEVICE_CHECKS if check in device_check["checks"])):
                errors.append("Device correctness verification is incomplete")
            expected_cases = {case.experiment_id: case for case in plan_cases(config)}
            if manifest["schema"] != 1 or manifest["expected"] != len(expected_cases) or (
                len(manifest["expected_ids"]) != len(expected_cases) or set(manifest["expected_ids"]) != set(expected_cases)
            ):
                errors.append("Manifest does not match the configured scenarios")
            recordings = [[read_object(line) for line in archive.read(name).splitlines()] for name in RAW_FILES]
            for name, rows in zip(RAW_FILES, recordings, strict=True):
                check_rows(rows, expect_device, errors, name)
            for row in recordings[0]:
                case = expected_cases.get(row["experiment_id"])
                if case is None or any(row.get(field) != getattr(case, field) for field in (
                    "architecture", "detector", "seed", "fault", "severity", "injection_step", "expected_policy",
                )):
                    errors.append(f"Raw trial differs from the registered scenario: {row['experiment_id']}")
                if row["status"] == "completed" and row["localization_status"] == "verified" and (
                    row["stop_step"] != row["boundary"] or row["last_healthy"] + 1 != row["boundary"]
                ):
                    errors.append(f"Verified boundary is inconsistent: {row['experiment_id']}")
            for row in recordings[2]:
                if row["status"] == "completed" and row["boundary_correct"] != (row["boundary"] == row["injected_step"]):
                    errors.append(f"Replay boundary flag is inconsistent: {row['experiment_id']}")
            if expect_device == "cuda":
                for row in recordings[1]:
                    if row["status"] == "completed" and not (
                        0 < row["gpu_peak_allocated_bytes"] <= (environment["gpu"] or {}).get("total_memory_bytes", 0)
                        and math.isfinite(row["total_seconds"]) and row["total_seconds"] > 0
                    ):
                        errors.append(f"Invalid GPU memory or timing for {row['experiment_id']}")
            actual = recordings[0]
            if (not log.get("started_at") or not log.get("finished_at") or log.get("attempted") != len(actual)
                or log.get("counts") != dict(Counter(row["status"] for row in actual))
                or log.get("missing") != manifest["expected"] - len(actual)
                or log.get("dataset") != config["dataset"]):
                errors.append("Execution log disagrees with the recorded scenarios")
            if actual and any(row["status"] == "completed" for row in actual):
                if not log.get("dataset_sha256") or not SHA256.fullmatch(log["dataset_sha256"]):
                    errors.append("Dataset checksum is missing")
            recomputed = compute_summary(config, manifest, *recordings, device_check)
            if recomputed != read_object(archive.read("summary.json")):
                errors.append("Reported summary differs from recomputed metrics")
            for filename, key in TABLES.items():
                if archive.read(filename).decode("utf-8") != csv_text(recomputed[key]):
                    errors.append(f"Reported {filename} differs from recomputed metrics")
            if not recomputed["complete"]:
                notes.append("Campaign is incomplete. See coverage and failed/skipped raw records.")
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, RuntimeError, OverflowError) as error:
        errors.append(f"{type(error).__name__}: {error}")
    return report(path, expect_device, revision, errors, notes, recomputed)


def report(path, device, revision, errors, notes, summary):
    return {
        "archive": str(path), "expected_device": device, "source_revision": revision,
        "artifact_consistency_verified": not errors, "complete": bool(summary and summary["complete"] and not errors),
        "errors": errors, "notes": notes, "coverage": summary["coverage"] if summary else None,
        "verification_scope": "Checksums, metadata, scenario coverage, and recomputed metrics. No experiments were rerun.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source-revision")
    parser.add_argument("--expect-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--require-standard", action="store_true")
    args = parser.parse_args()
    results = verify_archive(args.archive, source_revision=args.source_revision, expect_device=args.expect_device,
                             require_standard=args.require_standard)
    print(json.dumps(results, indent=2))
    if not results["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
