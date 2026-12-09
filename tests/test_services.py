"""Tests for the TrainBisect application service layer."""

import json

import pytest

from backend.services import (
    RunService,
    RunNotFoundError,
    ArtifactNotFoundError,
    ArtifactReadError,
)


@pytest.fixture
def runs_directory(tmp_path):
    """Create an isolated directory containing test runs."""

    directory = tmp_path / "runs"
    directory.mkdir()

    return directory


@pytest.fixture
def sample_run(runs_directory):
    """Create a sample training run with synthetic artifacts."""

    run_directory = runs_directory / "sample-run"
    run_directory.mkdir()

    metrics = [
        {
            "run_id": "sample-run",
            "step": 1,
            "loss": 0.95,
        },
        {
            "run_id": "sample-run",
            "step": 2,
            "loss": 0.72,
        },
        {
            "run_id": "sample-run",
            "step": 3,
            "loss": None,
        },
    ]

    metrics_path = run_directory / "metrics.jsonl"

    metrics_path.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in metrics
        ),
        encoding="utf-8",
    )

    report = {
        "run_id": "sample-run",
        "detected_step": 3,
        "localization": {
            "failure_found": True,
            "first_failing_step": 3,
            "last_healthy_step": 2,
        },
        "localization_status": "verified",
    }

    (run_directory / "diagnostic.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    checkpoints = run_directory / "checkpoints"
    checkpoints.mkdir()

    (checkpoints / "checkpoint_000000.pt").touch()
    (checkpoints / "checkpoint_000002.pt").touch()

    return run_directory


@pytest.fixture
def service(runs_directory, sample_run):
    """Create a RunService using isolated test storage."""

    return RunService(runs_directory)

def test_list_runs(service):
    assert service.list_runs() == ["sample-run"]


def test_missing_runs_directory(tmp_path):
    service = RunService(tmp_path / "missing")

    assert service.list_runs() == []


def test_empty_runs_directory(runs_directory):
    service = RunService(runs_directory)

    assert service.list_runs() == []


def test_ignore_unrelated_files(service, runs_directory):
    (runs_directory / "benchmark.json").write_text(
        "{}",
        encoding="utf-8",
    )

    assert service.list_runs() == ["sample-run"]


def test_ignore_empty_directories(service, runs_directory):
    (runs_directory / "empty-directory").mkdir()

    assert service.list_runs() == ["sample-run"]


def test_runs_are_sorted(service, runs_directory):
    another_run = runs_directory / "another-run"
    another_run.mkdir()

    (another_run / "metrics.jsonl").touch()

    assert service.list_runs() == [
        "another-run",
        "sample-run",
    ]
    
def test_get_run_directory(service, sample_run):
    result = service.get_run_directory("sample-run")

    assert result == sample_run.resolve()


def test_run_not_found(service):
    with pytest.raises(RunNotFoundError):
        service.get_run_directory("missing-run")


@pytest.mark.parametrize(
    "run_id",
    ["", ".", "..", "../outside", "nested/run", "nested\\run"],
)
def test_invalid_run_identifier(service, run_id):
    with pytest.raises(RunNotFoundError):
        service.get_run_directory(run_id)
        
        
def test_get_metrics(service):
    metrics = service.get_metrics("sample-run")

    assert len(metrics) == 3
    assert metrics[0]["step"] == 1
    assert metrics[0]["loss"] == 0.95
    assert metrics[-1]["loss"] is None


def test_get_report(service):
    report = service.get_report("sample-run")

    assert report["run_id"] == "sample-run"
    assert report["detected_step"] == 3
    assert report["localization"]["failure_found"] is True
    assert report["localization"]["first_failing_step"] == 3
    assert report["localization_status"] == "verified"


def test_missing_anomaly_artifact(service):
    with pytest.raises(ArtifactNotFoundError):
        service.get_anomalies("sample-run")


def test_get_anomalies(service, sample_run):
    anomaly = {
        "step": 3,
        "anomaly_type": "non_finite_loss",
        "severity": "critical",
        "stopping": True,
    }

    (sample_run / "anomalies.jsonl").write_text(
        json.dumps(anomaly) + "\n",
        encoding="utf-8",
    )

    anomalies = service.get_anomalies("sample-run")

    assert len(anomalies) == 1
    assert anomalies[0] == anomaly


def test_empty_anomaly_log(service, sample_run):
    (sample_run / "anomalies.jsonl").touch()

    assert service.get_anomalies("sample-run") == []


def test_missing_report(service, sample_run):
    (sample_run / "diagnostic.json").unlink()

    with pytest.raises(ArtifactNotFoundError):
        service.get_report("sample-run")
        

def test_invalid_json_report(service, sample_run):
    (sample_run / "diagnostic.json").write_text(
        "{invalid json}",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactReadError):
        service.get_report("sample-run")


def test_report_must_be_object(service, sample_run):
    (sample_run / "diagnostic.json").write_text(
        "[1, 2, 3]",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactReadError):
        service.get_report("sample-run")


def test_invalid_jsonl_record(service, sample_run):
    (sample_run / "metrics.jsonl").write_text(
        '{"step": 1}\n'
        'invalid json\n',
        encoding="utf-8",
    )

    with pytest.raises(
        ArtifactReadError,
        match="line 2",
    ):
        service.get_metrics("sample-run")


def test_jsonl_record_must_be_object(service, sample_run):
    (sample_run / "metrics.jsonl").write_text(
        "[1, 2, 3]\n",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactReadError):
        service.get_metrics("sample-run")


def test_jsonl_skips_blank_lines(service, sample_run):
    (sample_run / "metrics.jsonl").write_text(
        '{"step": 1}\n'
        '\n'
        '{"step": 2}\n',
        encoding="utf-8",
    )

    assert service.get_metrics("sample-run") == [
        {"step": 1},
        {"step": 2},
    ]
    
    

def test_get_run_summary(service):
    summary = service.get_run("sample-run")

    assert summary == {
        "run_id": "sample-run",
        "has_metrics": True,
        "has_anomalies": False,
        "has_report": True,
        "checkpoint_count": 2,
    }


def test_run_without_checkpoints(runs_directory):
    directory = runs_directory / "healthy-run"
    directory.mkdir()

    (directory / "metrics.jsonl").touch()

    service = RunService(runs_directory)

    summary = service.get_run("healthy-run")

    assert summary["checkpoint_count"] == 0
    assert summary["has_metrics"] is True
    assert summary["has_report"] is False


def test_ignore_unrelated_checkpoint_files(
    service,
    sample_run,
):
    checkpoints = sample_run / "checkpoints"

    (checkpoints / "notes.txt").touch()
    (checkpoints / "model.pt").touch()

    summary = service.get_run("sample-run")

    assert summary["checkpoint_count"] == 2
    
