"""Package the current TrainBisect source for the Day 10 CUDA runner."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


SOURCE_DIRECTORIES = ("examples", "experiments", "trainbisect")
BASELINE_DIRECTORY = Path("docs/results/day9/gpu")
EXTRA_FILES = (
    Path("experiments/day9_protocol.json"),
    Path("tests/test_replay_training_compatibility.py"),
    *(BASELINE_DIRECTORY / name for name in (
        "archive_integrity_manifest.json",
        "benchmark_config.json",
        "environment.json",
        "execution_log.json",
        "raw_results/replay_raw.jsonl.gz",
    )),
)


def build_source_archive(root: Path, output: Path) -> str:
    """Write a deterministic archive of the source and frozen control inputs."""
    root = root.resolve()
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or checksum_path.exists():
        raise FileExistsError("Use a fresh output path for the candidate archive")

    paths = set(EXTRA_FILES)
    for directory in SOURCE_DIRECTORIES:
        paths.update(
            path.relative_to(root)
            for path in (root / directory).rglob("*.py")
        )
    if Path("experiments/day10_cuda_replay.py") not in paths:
        raise FileNotFoundError("The Day 10 CUDA campaign source is missing")

    buffer = BytesIO()
    with ZipFile(buffer, "w") as package:
        for relative in sorted(paths):
            path = root / relative
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError(f"Source archive entry escapes the checkout: {relative}")
            entry = ZipInfo(relative.as_posix())
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            entry.compress_type = ZIP_DEFLATED
            package.writestr(entry, path.read_bytes())

    payload = buffer.getvalue()
    digest = sha256(payload).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as archive:
        archive.write(payload)
    with checksum_path.open("x", encoding="ascii") as checksum:
        checksum.write(f"{digest}  {output.name}\n")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = build_source_archive(Path(__file__).resolve().parent.parent, args.output)
    print(f"Candidate archive {args.output}")
    print(f"SHA-256 {digest}")


if __name__ == "__main__":
    main()
