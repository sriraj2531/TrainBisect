"""Run from outside the checkout with a freshly installed distribution."""

import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import trainbisect
from trainbisect import ReplayBatch, TrainBisect, DetectorConfig, TrainingState
from fastapi.testclient import TestClient
from backend.main import app


def main():
    assert importlib.metadata.version("trainbisect") == "0.3.0"
    package_path = Path(trainbisect.__file__).resolve()
    assert package_path.is_relative_to(Path(sys.prefix).resolve()), package_path
    print("Installed package:", package_path)
    with TestClient(app) as client:
        response = client.get("/api/benchmarks")
        assert response.status_code == 200, response.text
        benchmarks = response.json()
        assert len(benchmarks) == 7, benchmarks
        for benchmark in benchmarks:
            response = client.get("/api/benchmarks/" + benchmark["benchmark_id"])
            assert response.status_code == 200, response.text
            assert response.json()
            print("Benchmark:", benchmark["benchmark_id"], response.status_code)
    with tempfile.TemporaryDirectory(prefix="trainbisect-smoke-") as output:
        root = Path(output)
        cli = Path(sys.executable).with_name("trainbisect.exe" if os.name == "nt" else "trainbisect")
        subprocess.run([str(cli), "--help"], check=True)
        subprocess.run([sys.executable, "-m", "trainbisect", "--help"], check=True)
        subprocess.run([sys.executable, "-m", "trainbisect", "demo", "--output", str(root / "demo")], check=True)
        diagnostic = json.loads((root / "demo" / "diagnostic.json").read_text())
        assert diagnostic["localization_status"] == "verified", diagnostic
        subprocess.run([sys.executable, "-m", "trainbisect", "run", "--fault", "none", "--output", str(root / "healthy")], check=True)
        for mode in ("lite", "balanced", "full"):
            subprocess.run([sys.executable, "-m", "examples.monitoring_presets", "--mode", mode, "--device", "cpu", "--output", str(root / mode)], check=True)
    print("Installed API, CLI, CPU demo, healthy run and three preset replays passed")


if __name__ == "__main__":
    main()
