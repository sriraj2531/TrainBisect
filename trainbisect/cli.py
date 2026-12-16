"""Run training, render a report, or serve stored runs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .anomaly_detector import DETECTOR_MODES
from .report import render_report
from .session import _create_run_dir


def _runs_directory() -> Path:
    return Path(os.getenv("TRAINBISECT_RUNS_DIR", "runs"))


def _run_script(args: argparse.Namespace) -> int:
    if args.output is not None or args.detector is not None or args.fault is not None:
        raise ValueError(
            "Use --output, --detector and --fault with the built-in example. "
            "Pass script flags after the script path."
        )
    script = args.script.resolve()
    if not script.is_file():
        raise FileNotFoundError(f"Training script does not exist: {args.script}")
    environment = None
    if args.runs_dir is not None:
        environment = {**os.environ, "TRAINBISECT_RUNS_DIR": str(args.runs_dir.resolve())}
    completed = subprocess.run([sys.executable, str(script), *args.script_args], env=environment)
    return completed.returncode if completed.returncode >= 0 else 128 - completed.returncode


def _run(args: argparse.Namespace) -> int:
    if args.script is not None:
        return _run_script(args)

    from examples.external_training import train_external

    output = args.output or _create_run_dir(args.runs_dir, prefix="trainbisect")
    session = train_external(output, detector=args.detector or "v3", fault=args.fault or "nan")
    print(f"Run directory: {session.run_dir.resolve()}")
    if session.report is None:
        print(f"Completed {session.last_completed_step} training steps.")
        return 0

    print(f"Diagnostic report: {(session.run_dir / 'diagnostic.json').resolve()}")
    if args.command == "demo":
        print(render_report(session.report, format="markdown").rstrip())
    else:
        print(f"Localization status: {session.report.localization_status}")
    return 0


def _report(args: argparse.Namespace) -> None:
    source = args.source / "diagnostic.json" if args.source.is_dir() else args.source
    report = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("Diagnostic JSON must contain an object")
    rendered = (
        json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.format == "json" else render_report(report, format=args.format)
    )
    if args.output is None:
        print(rendered.rstrip())
    else:
        if args.output.resolve() == source.resolve():
            raise ValueError("Report output must differ from the input diagnostic.json")
        args.output.write_text(rendered, encoding="utf-8")


def _serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn
        from backend.main import app
    except ModuleNotFoundError as error:
        if error.name not in {"fastapi", "uvicorn"}:
            raise
        raise ValueError('The API dependencies require pip install "trainbisect[serve]"') from error

    os.environ["TRAINBISECT_RUNS_DIR"] = str((args.runs_dir or _runs_directory()).resolve())
    uvicorn.run(app, host=args.host, port=args.port)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trainbisect", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Run a local Python script or the built-in PyTorch example")
    run.add_argument("--detector", choices=sorted(DETECTOR_MODES), help="Detector for the built-in example")
    run.add_argument("--fault", choices=("none", "nan", "inf"), help="Injected fault for the built-in example")
    run.add_argument("script", type=Path, nargs="?", help="Local Python training script")
    run.add_argument("script_args", nargs=argparse.REMAINDER, help="Arguments passed to the training script")
    run.set_defaults(handler=_run)
    demo = commands.add_parser("demo", help="Reproduce a synthetic failure and print its diagnosis")
    demo.set_defaults(handler=_run, detector="v3", fault="nan", script=None)
    for command in (run, demo):
        destination = command.add_mutually_exclusive_group()
        destination.add_argument("--output", type=Path, help="Fresh directory for this run")
        destination.add_argument("--runs-dir", type=Path, help="Parent directory for generated runs")

    report = commands.add_parser("report", help="Render an existing diagnostic report")
    report.add_argument("source", type=Path, help="Diagnostic JSON file or run directory")
    report.add_argument("--format", choices=("markdown", "html", "json"), default="markdown")
    report.add_argument("--output", type=Path, help="Write to this file instead of standard output")
    report.set_defaults(handler=_report)

    serve = commands.add_parser("serve", help="Start the local API for stored runs")
    serve.add_argument("--runs-dir", type=Path, help="Parent directory containing runs")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(handler=_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the requested command and return its exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "serve" and not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        return args.handler(args) or 0
    except (OSError, ValueError) as error:
        print(f"trainbisect {args.command}: {error}", file=sys.stderr)
        return 1
