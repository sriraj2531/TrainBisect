"""Validate release archives without importing the source checkout."""

import hashlib
from email.parser import BytesParser
from pathlib import Path
import tarfile
import zipfile


BENCHMARKS = {
    "docs/results/day6_cpu_evaluation.json",
    "docs/results/day7_benchmark.json",
    "docs/results/day8_integration_results.json",
    "docs/results/detection_adaptive.json",
    "docs/results/detection_baseline.json",
    "docs/results/detection_hybrid.json",
    "docs/results/day12/cpu/summary.json",
}


def validate(directory=Path("dist")):
    wheel = directory / "trainbisect-0.3.0-py3-none-any.whl"
    sdist = directory / "trainbisect-0.3.0.tar.gz"
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = set(archive.namelist())
        metadata = BytesParser().parsebytes(archive.read("trainbisect-0.3.0.dist-info/METADATA"))
        assert metadata["Name"] == "trainbisect"
        assert metadata["Version"] == "0.3.0"
        assert metadata["License-Expression"] == "MIT"
        assert metadata["Requires-Python"] == ">=3.11"
        assert set(metadata.get_all("License-File")) == {"LICENSE", "THIRD_PARTY_NOTICES.md"}
        assert b"trainbisect = trainbisect.cli:main" in archive.read("trainbisect-0.3.0.dist-info/entry_points.txt")
        assert "trainbisect-0.3.0.dist-info/licenses/LICENSE" in wheel_names
    with tarfile.open(sdist) as archive:
        sdist_names = {name.removeprefix("trainbisect-0.3.0/") for name in archive.getnames()}
    for names in (wheel_names, sdist_names):
        assert BENCHMARKS <= names, BENCHMARKS - names
        assert {"trainbisect/__init__.py", "backend/main.py", "examples/monitoring_presets.py", "experiments/data_faults.py"} <= names
        assert not any(name.startswith(("tests/", "frontend/", "notebooks/", "artifacts/")) for name in names)
        assert not any(name.endswith((".ipynb", ".jsonl", ".jsonl.gz", ".pt", ".pth")) for name in names)
        results = {name for name in names if name.startswith("docs/results/") and name.endswith(".json")}
        assert results == BENCHMARKS, results
        assert not any(name.startswith("experiments/") and name.endswith(".py") and name != "experiments/data_faults.py" for name in names)
    assert "LICENSE" in sdist_names
    checksums = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in (wheel, sdist))
    (directory / "SHA256SUMS").write_text(checksums, encoding="ascii")
    print(f"Validated {len(wheel_names)} wheel entries and {len(sdist_names)} source entries")
    print(checksums, end="")


if __name__ == "__main__":
    validate()
