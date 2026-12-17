"""Generate the portable Phase 3 benchmark notebook and verified offline source ZIP."""

import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.day12_handoff import code, committed_source


PINS = {"day10": "3dbde12165be7c17292fae6add45129dd5864d6c",
        "day12": "5a05e5778c3e3a594d38e4f77a3cfa560fcf959f"}
SOURCE_ZIP_NAME = "trainbisect_day13_source.zip"


def pack(path, revision, *, pins=PINS):
    revisions = {"candidate": revision, **pins}
    contents = {}
    for directory, pinned in revisions.items():
        if directory == "candidate":
            files = committed_source(pinned)
        else:
            archive = subprocess.check_output(["git", "archive", "--format=zip", pinned, "--",
                                               "trainbisect", "examples", "experiments", "pyproject.toml"])
            with ZipFile(BytesIO(archive)) as baseline:
                files = {name: baseline.read(name) for name in baseline.namelist() if not name.endswith("/")}
        contents.update({f"{directory}/{name}": payload for name, payload in files.items()})
    manifest = {"revisions": revisions, "files": {name: sha256(body).hexdigest() for name, body in sorted(contents.items())}}
    contents["source_manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode()
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, body in sorted(contents.items()):
            archive.writestr(ZipInfo(name), body, compress_type=ZIP_DEFLATED)
    return sha256(path.read_bytes()).hexdigest()


def notebook(revision, archive_hash, source, *, pins=PINS, source_chunk_size=100):
    intro = {"cell_type": "markdown", "id": "instructions", "metadata": {}, "source": [
        "# TrainBisect Day 13 GPU benchmark\n",
        "Select a Tesla T4 GPU in Colab or Kaggle and run all cells. Keep the executed notebook and the results ZIP.\n",
        "The verified sources are embedded. Use `PROFILE = 'pilot'` for the short validation run. "
        "The default `full` setting also runs the complete campaign after the pilot passes.\n",
    ]}
    settings = code("settings", f"""
        from pathlib import Path
        import os

        PROFILE = "full"
        SOURCE_ZIP = None  # Optional path to the matching offline source ZIP.
        WHEELHOUSE = None  # Optional directory of dependency wheels for offline setup.
        INSTALL_WITH_INTERNET = True
        ALLOW_CPU_SMOKE = False  # Local package validation only.
        DOWNLOAD_IN_COLAB = True

        REVISIONS = {{"candidate": "{revision}", **{pins!r}}}
        SOURCE_SHA256 = "{archive_hash}"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
    """)
    setup = code("setup", """
        import importlib.util
        import json
        import subprocess
        import sys
        from hashlib import sha256
        from tempfile import mkdtemp

        if PROFILE not in {"pilot", "full"}:
            raise ValueError("PROFILE must be pilot or full")
        working = next((path for path in (Path("/kaggle/working"), Path("/content")) if path.is_dir()), Path.cwd())
        workspace = Path(mkdtemp(prefix="trainbisect-day13-", dir=working))
        output = workspace / "results"
        output.mkdir()
        required = ("torch", "torchvision", "numpy", "psutil", "matplotlib", "pytest")
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if "torch" in missing:
            raise RuntimeError("Start a GPU runtime with its provided CUDA-enabled PyTorch installation")
        if missing:
            command = [sys.executable, "-m", "pip", "install"]
            if WHEELHOUSE is not None:
                command.extend(["--no-index", "--find-links", str(WHEELHOUSE)])
            elif not INSTALL_WITH_INTERNET:
                raise RuntimeError(f"Provide offline wheels for {', '.join(missing)}")
            subprocess.run([*command, *missing], check=True)
    """)
    encoded = b64encode(source).decode("ascii")
    chunks = "\n".join(
        f"    {encoded[index:index + source_chunk_size]!r}"
        for index in range(0, len(encoded), source_chunk_size)
    )
    embedded = code("embedded-source", "EMBEDDED_SOURCE = (\n" + chunks + "\n)\n")
    bootstrap = code("verified-source", """
        from base64 import b64decode
        from io import BytesIO
        from pathlib import PurePosixPath
        from zipfile import ZipFile

        source = Path(SOURCE_ZIP).read_bytes() if SOURCE_ZIP is not None else b64decode(EMBEDDED_SOURCE, validate=True)
        if sha256(source).hexdigest() != SOURCE_SHA256:
            raise RuntimeError("Source archive SHA-256 mismatch")
        with ZipFile(BytesIO(source)) as archive:
            manifest = json.loads(archive.read("source_manifest.json"))
            if manifest["revisions"] != REVISIONS:
                raise RuntimeError("Source revisions differ from the notebook pins")
            expected = set(manifest["files"]) | {"source_manifest.json"}
            names = archive.namelist()
            if set(names) != expected or len(names) != len(expected):
                raise RuntimeError("Source archive file inventory is inconsistent")
            for name, digest in manifest["files"].items():
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts or chr(92) in name or ":" in name:
                    raise RuntimeError(f"Invalid archive path {name!r}")
                data = archive.read(name)
                if sha256(data).hexdigest() != digest:
                    raise RuntimeError(f"Source checksum mismatch for {name}")
                destination = workspace.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
        candidate = workspace / "candidate"
        (output / "source_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(REVISIONS)
    """)
    preflight = code("device", """
        import platform
        import torch
        import torchvision

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu" and not ALLOW_CPU_SMOKE:
            raise RuntimeError("Select a GPU accelerator, restart the kernel, and rerun all cells")
        hardware = {
            "device": device, "cuda_verified": False, "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda_version": torch.version.cuda,
            "source_sha256": SOURCE_SHA256,
        }
        if device == "cuda":
            info = torch.cuda.get_device_properties(0)
            hardware.update(gpu_name=info.name, capability=list(torch.cuda.get_device_capability(0)),
                            memory_bytes=info.total_memory)
            inputs = torch.ones((4, 4), device=device, requires_grad=True)
            with torch.autocast(device, dtype=torch.float16):
                product = inputs @ inputs
            if product.dtype != torch.float16:
                raise RuntimeError(f"Expected FP16 autocast matmul, got {product.dtype}")
            loss = product.sum(dtype=torch.float32)
            loss.backward()
            torch.cuda.synchronize()
            torch.testing.assert_close(inputs.grad, torch.full_like(inputs, 8.0), rtol=0, atol=0)
            hardware.update(cuda_verified=True, amp_matmul_dtype=str(product.dtype), amp_loss_dtype=str(loss.dtype))
        (output / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")
        print(hardware)
    """)
    checks = code("correctness", """
        execution = {}

        def stage(name, args):
            log = output / f"{name}.log"
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run([sys.executable, *map(str, args)], cwd=candidate,
                                        stdout=stream, stderr=subprocess.STDOUT)
            execution[name] = {"exit_code": result.returncode, "log": log.name}
            print(f"{name} finished with exit code {result.returncode}")
            print("\\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]))
            return result.returncode == 0

        preflight = output / "device_preflight"
        (preflight / "work").mkdir(parents=True, exist_ok=True)
        preflight_ok = stage("device_preflight", [
            "-c", ("import sys; from experiments.day9_performance import configure_device, verify_device; "
                   "configure_device(sys.argv[2]); result=verify_device(sys.argv[1],sys.argv[2]); "
                   "print(result); sys.exit(0 if result['verified'] else 1)"),
            preflight, device,
        ])
        correctness_ok = stage("correctness", [
            "-m", "pytest", "-q", "-rs", f"--junitxml={output / 'correctness.xml'}",
            "tests/test_phase3_detection.py", "tests/test_phase3_runtime.py",
            "tests/test_phase2_detection.py", "tests/test_checkpoint_reliability.py",
            "tests/test_day10_cuda_replay.py", "tests/test_replay_training_compatibility.py",
        ])
        if device == "cuda" and correctness_ok:
            from xml.etree import ElementTree

            suites = ElementTree.parse(output / "correctness.xml").getroot().iter("testsuite")
            skipped = sum(int(suite.attrib.get("skipped", 0)) for suite in suites)
            execution["correctness"]["skipped"] = skipped
            correctness_ok = skipped == 0
    """)
    campaign = code("benchmark", """
        def run_campaign(profile):
            directory = output / profile
            ran = stage(profile, ["-m", "experiments.day13_benchmark", "--output", directory,
                                 "--profile", profile, "--device", device, "--day10", workspace / "day10",
                                 "--day12", workspace / "day12", "--revision", REVISIONS["candidate"]])
            if not ran:
                return False
            summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
            exact = summary["exact_replay"] == summary["replay_runs"] and summary["replay_runs"] > 0
            parity = summary["state_parity"] == summary["timing_runs"]
            execution[profile].update(exact_replay=exact, training_state_parity=parity)
            plotted = stage(f"{profile}_plots", ["-m", "experiments.day13_results", "--plot", directory])
            return exact and parity and plotted

        pilot_ok = preflight_ok and correctness_ok and run_campaign("pilot")
        full_ok = False
        if pilot_ok:
            stage("operator_profile", ["-m", "experiments.day13_profile", "--phase3", "--device", device,
                                       "--output", output / "operator_profile.json"])
            if PROFILE == "full":
                full_ok = run_campaign("full")
        if PROFILE == "full" and not pilot_ok:
            execution["full"] = {"status": "skipped", "reason": "Pilot or correctness checks failed"}
    """)
    export = code("export", """
        from zipfile import ZIP_DEFLATED

        execution_manifest = {"profile": PROFILE, "device": device, "source_sha256": SOURCE_SHA256,
                              "revisions": REVISIONS, "pilot_verified": pilot_ok,
                              "full_verified": full_ok if PROFILE == "full" else None,
                              "stages": execution}
        (output / "execution_manifest.json").write_text(json.dumps(execution_manifest, indent=2), encoding="utf-8")
        contents = {path.relative_to(output).as_posix(): path for path in output.rglob("*") if path.is_file()}
        digests = {name: sha256(path.read_bytes()).hexdigest() for name, path in sorted(contents.items())}
        destination = working / f"{workspace.name}-results.zip"
        with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
            for name, path in sorted(contents.items()):
                archive.write(path, name)
            archive.writestr("checksums.json", json.dumps(digests, indent=2, sort_keys=True))
        print(f"Download {destination}")
        print(f"SHA-256 {sha256(destination.read_bytes()).hexdigest()}")
        if str(working) == "/content" and DOWNLOAD_IN_COLAB:
            try:
                from google.colab import files
            except ImportError:
                pass
            else:
                files.download(str(destination))
    """)
    return {"cells": [intro, settings, setup, embedded, bootstrap, preflight, checks, campaign, export],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, default=Path("notebooks") / SOURCE_ZIP_NAME)
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/day13_phase3_gpu_benchmark.ipynb"))
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", f"{args.revision}^{{commit}}"], text=True).strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.notebook.parent.mkdir(parents=True, exist_ok=True)
    archive_hash = pack(args.output, revision)
    args.notebook.write_text(json.dumps(notebook(revision, archive_hash, args.output.read_bytes()), indent=1) + "\n",
                             encoding="utf-8")
    print(f"{revision} {archive_hash}")


if __name__ == "__main__":
    main()
