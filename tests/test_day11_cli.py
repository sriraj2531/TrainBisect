"""Exercise installable TrainBisect commands with local run artifacts."""

import json
import os
from pathlib import Path
from textwrap import dedent

from trainbisect.cli import main


def test_demo_and_report_commands_share_a_verified_run(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRAINBISECT_RUNS_DIR", raising=False)
    assert main(["demo"]) == 0
    run_dir, = (tmp_path / "runs").glob("trainbisect-*")
    assert str(run_dir) in capsys.readouterr().out

    diagnostic = run_dir / "diagnostic.json"
    original = diagnostic.read_bytes()
    assert main(["report", str(run_dir), "--format", "json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["localization_status"] == "verified"
    assert report["localization"]["first_failing_step"] == 4

    output = tmp_path / "report.html"
    assert main(["report", str(diagnostic), "--format", "html", "--output", str(output)]) == 0
    assert "<html" in output.read_text(encoding="utf-8")
    assert main(["report", str(diagnostic), "--output", str(diagnostic)]) == 1
    assert diagnostic.read_bytes() == original


def test_clean_training_run_and_missing_diagnosis(tmp_path, capsys):
    run_dir = tmp_path / "clean"
    assert main(["run", "--fault", "none", "--output", str(run_dir)]) == 0
    assert json.loads((run_dir / "status.json").read_text())["phase"] == "completed"
    assert main(["report", str(run_dir)]) == 1
    assert "diagnostic.json" in capsys.readouterr().err


def test_run_script_passes_arguments_and_configures_default_run_directory(tmp_path, capfd, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    python_path = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(repo), python_path))))
    monkeypatch.setenv("TRAINBISECT_RUNS_DIR", str(tmp_path / "inherited"))
    script = tmp_path / "train with spaces.py"
    script.write_text(dedent("""\
        import json
        import sys

        import torch
        from trainbisect import TrainBisect

        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        with TrainBisect(model, optimizer, torch.nn.MSELoss()) as session:
            session.step(torch.ones(1, 1), torch.zeros(1, 1))
        print(json.dumps(sys.argv[1:]))
        """), encoding="utf-8")

    runs = tmp_path / "selected" / "runs"
    script_args = ["--output", "script value with spaces", "quoted 'value'"]
    assert main(["run", "--runs-dir", str(runs), str(script), *script_args]) == 0
    assert json.loads(capfd.readouterr().out) == script_args
    run, = runs.glob("training-*")
    assert (run / "metrics.jsonl").is_file()
    assert json.loads((run / "status.json").read_text())["phase"] == "completed"
    assert not (tmp_path / "inherited").exists()


def test_run_script_preserves_the_child_exit_status_and_stderr(tmp_path, capfd):
    script = tmp_path / "failing.py"
    script.write_text('import sys\nprint("training failed", file=sys.stderr)\nsys.exit(23)\n', encoding="utf-8")

    assert main(["run", str(script)]) == 23
    assert capfd.readouterr().err.strip() == "training failed"
