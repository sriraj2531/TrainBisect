"""Build a checksummed offline source bundle and its matching Kaggle notebook."""

import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import textwrap
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


BASELINE = "3dbde12165be7c17292fae6add45129dd5864d6c"
SOURCE_NAME = "trainbisect_day12_source.zip"
PATHS = ("trainbisect", "backend", "examples", "experiments", "tests", "pytest.ini", "pyproject.toml")
REFERENCE_ARTIFACTS = (
    "archive_integrity_manifest.json", "benchmark_config.json", "environment.json",
    "execution_log.json", "raw_results/replay_raw.jsonl.gz",
)


def digest(content: bytes) -> str:
    return sha256(content).hexdigest()


def committed_source(revision):
    paths = (*PATHS, *(f"docs/results/day9/gpu/{path}" for path in REFERENCE_ARTIFACTS))
    archive = subprocess.check_output(["git", "archive", "--format=zip", revision, "--", *paths])
    with ZipFile(BytesIO(archive)) as source:
        return {info.filename: source.read(info) for info in source.infolist() if not info.is_dir()}


def pack(output, revision):
    revision = subprocess.check_output(["git", "rev-parse", f"{revision}^{{commit}}"], text=True).strip()
    files = {}
    for directory, pin in (("candidate", revision), ("baseline", BASELINE)):
        files.update({f"{directory}/{name}": body for name, body in committed_source(pin).items()})
    manifest = {"candidate_revision": revision, "baseline_revision": BASELINE,
                "files": {key: digest(body) for key, body in sorted(files.items())}}
    files["source_manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    with ZipFile(output, "w") as bundle:
        for key, body in sorted(files.items()):
            bundle.writestr(ZipInfo(key), body, compress_type=ZIP_DEFLATED, compresslevel=6)
    return revision, digest(output.read_bytes())


def code(name, source):
    return {"cell_type": "code", "id": name, "metadata": {}, "execution_count": None, "outputs": [],
            "source": textwrap.dedent(source).lstrip().splitlines(keepends=True)}


def notebook(revision, archive_hash, source_bytes):
    intro = {
        "cell_type": "markdown", "id": "instructions", "metadata": {}, "source": [
            "# TrainBisect Day 12 GPU benchmark\n",
            "Set a Tesla T4 GPU accelerator and run all cells. The verified source ZIP is embedded. "
            "The full profile runs a bounded pilot first. Keep the executed notebook and download the result ZIP.\n",
        ],
    }
    settings = code("settings", f"""
        from pathlib import Path
        import os

        PROFILE = "full"  # "pilot" executes only the small campaign.
        SOURCE_ZIP = None  # Optional path to an external copy of the verified source ZIP.
        WHEELHOUSE = None  # Optional local directory containing missing dependency wheels.
        INSTALL_WITH_INTERNET = False
        ALLOW_CPU_SMOKE = False  # Leave false on Kaggle.
        INPUT = Path("/kaggle/input")
        WORKING = Path("/kaggle/working")
        SOURCE_REVISION = "{revision}"
        BASELINE_REVISION = "{BASELINE}"
        SOURCE_SHA256 = "{archive_hash}"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
    """)
    setup = code("dependencies", """
        import importlib.util
        import json
        import subprocess
        import sys
        from hashlib import sha256
        from tempfile import mkdtemp
        from zipfile import ZIP_DEFLATED, ZipFile

        requirements = {"pytest": "pytest>=8", "psutil": "psutil>=5.9", "matplotlib": "matplotlib>=3.8"}
        missing = [package for module, package in requirements.items() if importlib.util.find_spec(module) is None]
        if missing:
            command = [sys.executable, "-m", "pip", "install"]
            if WHEELHOUSE:
                command += ["--no-index", "--find-links", str(WHEELHOUSE)]
            elif not INSTALL_WITH_INTERNET:
                raise RuntimeError(f"Missing {missing}. Attach a wheelhouse or enable internet installation.")
            subprocess.run([*command, *missing], check=True)
        for module in ("torch", "torchvision", "numpy"):
            if importlib.util.find_spec(module) is None:
                raise RuntimeError(f"The selected environment lacks {module}. Use a Kaggle PyTorch GPU image.")
        if PROFILE not in {"pilot", "full"}:
            raise ValueError("Select pilot or full")
    """)
    encoded = b64encode(source_bytes).decode("ascii")
    chunks = (encoded[start:start + 512] for start in range(0, len(encoded), 512))
    embedded = code("embedded-source", "EMBEDDED_SOURCE = (\n" + "".join(f'    "{chunk}"\n' for chunk in chunks) + ")\n")
    embedded["metadata"] = {"jupyter": {"source_hidden": True}}
    source = code("source-validation", f"""
        from base64 import b64decode
        from io import BytesIO

        if SOURCE_ZIP is not None:
            source_zip = Path(SOURCE_ZIP)
            if not source_zip.is_file():
                raise FileNotFoundError(f"SOURCE_ZIP does not point to a file: {{source_zip}}")
            source_bytes = source_zip.read_bytes()
            source_description = str(source_zip)
        else:
            source_bytes = None
            for source_zip in sorted(INPUT.rglob("{SOURCE_NAME}")):
                if source_zip.is_file():
                    payload = source_zip.read_bytes()
                    if sha256(payload).hexdigest() == SOURCE_SHA256:
                        source_bytes = payload
                        source_description = str(source_zip)
                        break
            if source_bytes is None:
                source_bytes = b64decode(EMBEDDED_SOURCE, validate=True)
                source_description = "embedded source ZIP"
        if sha256(source_bytes).hexdigest() != SOURCE_SHA256:
            raise RuntimeError(f"Source ZIP SHA-256 mismatch for {{source_description}}")
        WORKING.mkdir(parents=True, exist_ok=True)
        workspace = Path(mkdtemp(prefix="trainbisect-day12-", dir=WORKING))
        checkout = workspace / "source"
        output = workspace / "results"
        output.mkdir()
        with ZipFile(BytesIO(source_bytes)) as archive:
            manifest = json.loads(archive.read("source_manifest.json"))
            if (manifest["candidate_revision"], manifest["baseline_revision"]) != (SOURCE_REVISION, BASELINE_REVISION):
                raise RuntimeError("Source revision mismatch")
            if len(archive.namelist()) != len(manifest["files"]) + 1:
                raise RuntimeError("Unexpected archive entries")
            for name, checksum in manifest["files"].items():
                destination = (checkout / name).resolve()
                if not destination.is_relative_to(checkout.resolve()):
                    raise RuntimeError(f"Invalid archive entry {{name}}")
                body = archive.read(name)
                if sha256(body).hexdigest() != checksum:
                    raise RuntimeError(f"Source checksum mismatch for {{name}}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(body)
        candidate = checkout / "candidate"
        baseline = checkout / "baseline"
        (output / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Verified candidate {{SOURCE_REVISION}} and frozen Day 10 {{BASELINE_REVISION}} from {{source_description}}")
    """)
    gpu = code("device-check", """
        import platform
        import torch
        import torchvision

        def check_fp16_autocast(device):
            inputs = torch.ones((4, 4), device=device, dtype=torch.float32, requires_grad=True)
            with torch.autocast(device, dtype=torch.float16):
                product = inputs @ inputs
            if product.dtype != torch.float16:
                raise RuntimeError(f"Expected torch.float16 from autocast matmul on {device}, got {product.dtype}")

            # CUDA autocast promotes reductions such as sum to FP32.
            loss = product.sum(dtype=torch.float32)
            loss.backward()
            gradient = inputs.grad
            if gradient is None:
                raise RuntimeError(f"Autocast smoke check on {device} produced no input gradient")
            torch.testing.assert_close(gradient, torch.full_like(inputs, 8.0), rtol=0, atol=0)
            return {"matmul_dtype": str(product.dtype), "loss_dtype": str(loss.dtype)}

        if not torch.cuda.is_available() and not ALLOW_CPU_SMOKE:
            raise RuntimeError("CUDA is unavailable. Select a GPU accelerator and restart the notebook.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        hardware = {
            "device": device, "verified_cuda": device == "cuda", "python": sys.version,
            "platform": platform.platform(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_devices": [dict(name=torch.cuda.get_device_name(i), capability=torch.cuda.get_device_capability(i),
                                 memory_bytes=torch.cuda.get_device_properties(i).total_memory)
                            for i in range(torch.cuda.device_count())],
        }
        if device == "cuda":
            hardware["fp16_autocast"] = check_fp16_autocast(device)
            torch.cuda.synchronize()
        (output / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
        print(json.dumps(hardware, indent=2))
    """)
    correctness = code("correctness", """
        execution = {}

        def run_stage(label, args):
            log = output / f"{label}.log"
            command = [sys.executable, *map(str, args)]
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(command, cwd=candidate, stdout=stream, stderr=subprocess.STDOUT)
            execution[label] = {"returncode": result.returncode, "log": log.name}
            print(f"{label}: exit {result.returncode}")
            print("\\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-14:]))
            return result.returncode == 0

        verification_dir = output / "device_preflight"
        (verification_dir / "work").mkdir(parents=True)
        preflight_ok = run_stage("device_preflight", [
            "-c", ("import sys; from experiments.day9_performance import configure_device, verify_device; "
                   "configure_device(sys.argv[2]); result=verify_device(sys.argv[1],sys.argv[2]); "
                   "print(result); sys.exit(0 if result['verified'] else 1)"),
            verification_dir, device,
        ])
        correctness_ok = run_stage("correctness", [
            "-m", "pytest", "-q", "-rs", f"--junitxml={output / 'correctness.xml'}",
            "tests/test_phase2_detection.py", "tests/test_checkpoint_reliability.py",
            "tests/test_day10_cuda_replay.py", "tests/test_replay_training_compatibility.py",
        ]) and preflight_ok
    """)
    run = code("campaign", """
        def run_campaign(profile):
            return run_stage(profile, [
                "-m", "experiments.day12_benchmark", "--output", output / profile,
                "--device", device, "--profile", profile, "--baseline-tree", baseline,
                "--source-revision", SOURCE_REVISION,
            ])

        pilot_passed = correctness_ok and run_campaign("pilot")
        if pilot_passed:
            run_stage("operator_profile", [
                "-m", "experiments.day12_profiler", "--device", device, "--output", output / "operator_profile.csv",
            ])
        if PROFILE == "full" and pilot_passed:
            pilot_execution = json.loads((output / "pilot" / "execution.json").read_text(encoding="utf-8"))
            if pilot_execution["errors"]:
                execution["full"] = {"status": "skipped", "reason": "The pilot recorded errors"}
            else:
                run_campaign("full")
        elif PROFILE == "full":
            execution["full"] = {"status": "skipped", "reason": "Correctness checks or the pilot did not pass"}
    """)
    export = code("archive", """
        result_manifests = {}
        for profile in ("pilot", "full"):
            run_dir = output / profile
            if not (run_dir / "manifest.json").is_file():
                continue
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            expected = {job["id"] for job in manifest["jobs"]}
            raw = run_dir / "raw.jsonl"
            rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()] if raw.is_file() else []
            observed = [row["id"] for row in rows]
            result_manifests[profile] = {
                "expected": manifest["expected_count"], "recorded": len(observed),
                "missing": sorted(expected - set(observed)), "unexpected": sorted(set(observed) - expected),
                "duplicates": len(observed) - len(set(observed)),
            }
            if len(observed) == manifest["expected_count"]:
                run_stage(f"{profile}_audit", ["-m", "experiments.day12_analysis", "--campaign", run_dir])
        (output / "execution_manifest.json").write_text(json.dumps({
            "device": device, "source_sha256": SOURCE_SHA256, "candidate_revision": SOURCE_REVISION,
            "baseline_revision": BASELINE_REVISION, "requested_profile": PROFILE, "stages": execution,
            "counts": result_manifests,
        }, indent=2), encoding="utf-8")
        contents = {path.relative_to(output).as_posix(): path for path in output.rglob("*") if path.is_file()}
        checksums = {name: sha256(path.read_bytes()).hexdigest() for name, path in sorted(contents.items())}
        destination = WORKING / "trainbisect_day12_results.zip"
        with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
            for name, path in sorted(contents.items()):
                archive.write(path, name)
            archive.writestr("checksums.json", json.dumps(checksums, indent=2, sort_keys=True))
        print(json.dumps(result_manifests, indent=2))
        print(f"Download {destination}")
    """)
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "cells": [intro, settings, setup, embedded, source, gpu, correctness, run, export],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/day12_kaggle"))
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/day12_gpu_benchmark.ipynb"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / SOURCE_NAME
    revision, archive_hash = pack(archive, args.revision)
    args.notebook.write_text(json.dumps(notebook(revision, archive_hash, archive.read_bytes()), indent=2) + "\n",
                             encoding="utf-8")
    print(f"Candidate {revision}\nBaseline {BASELINE}\nSource {archive}\nSHA-256 {archive_hash}\nNotebook {args.notebook}")


if __name__ == "__main__":
    main()
