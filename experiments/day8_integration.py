"""Execute the bounded Day 8 CPU matrix against actual training artifacts."""

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path

from fastapi.testclient import TestClient
import torch

from backend.main import app, get_run_service
from backend.services import RunService
from examples.external_training import train_external
from examples.mnist_mlp import MLPConfig, digit_detector, write_json
from experiments.data_faults import DataFault
from experiments.run_fault_evaluation import run_experiment
from experiments.training_dynamics import FAULT_STEP, run_case
from trainbisect import ReplayBatch, TrainBisect


@dataclass(frozen=True)
class Scenario:
    name: str
    detector: str
    family: str
    fault: str
    injected_step: int | None
    detected_step: int | None
    localization: str | None
    expected_cause: str | None = None
    options: dict = field(default_factory=dict)


SCENARIOS = (
    Scenario("01-clean-v3", "v3", "external", "none", None, None, None),
    Scenario("02-nan-v3", "v3", "external", "nan", 4, 4, "verified", "sample_numerical_anomaly"),
    Scenario("03-inf-v5", "v5", "external", "inf", 4, 4, "verified", "sample_numerical_anomaly"),
    Scenario("04-loss-spike-v3", "v3", "dynamics", "loss_spike", 10, 10, "verified", "training_dynamics"),
    Scenario("05-gradient-explosion-v5", "v5", "dynamics", "exploding_gradient", 10, 10, "verified", "layer_gradient_anomaly"),
    Scenario("06-corrupt-input-v3", "v3", "digit", "abnormal", 5, 5, "verified", "input_distribution"),
    Scenario("07-label-change-v5", "v5", "digit", "label", 5, 5, "verified", "target_label_change"),
    Scenario("08-learning-rate-v5", "v5", "dynamics", "learning_rate_spike", 10, 11, "verified", "learning_rate_evidence"),
    Scenario("09-nonreproducible", "v3", "external", "nan", 4, 4, "not_reproduced", options={"replay": "different"}),
    Scenario("10-missing-checkpoint", "v3", "external", "nan", 4, 4, "unavailable", options={"drop_checkpoint": True}),
    Scenario("11-missing-sample-ids", "v5", "external", "nan", 4, 4, "verified", options={"sample_ids": False}),
    Scenario("12-replay-error", "v3", "external", "nan", 4, 4, "investigation_error", options={"replay": "error"}),
    Scenario("13-no-replay-provider", "v3", "external", "inf", 4, 4, "unavailable", options={"replay": "disabled"}),
    Scenario("14-vanishing-warning", "v3", "dynamics", "vanishing_gradient", 10, None, None),
    Scenario("15-clean-v5", "v5", "external", "none", None, None, None),
    Scenario("16-cnn-nan-v5", "v5", "cnn", "nan", 4, 4, "verified", "sample_numerical_anomaly"),
)


def run_scenario(path: Path, scenario: Scenario) -> None:
    if scenario.family == "external":
        train_external(path, detector=scenario.detector, fault=scenario.fault, **scenario.options)
    elif scenario.family == "digit":
        config = MLPConfig(
            samples=32, batch_size=8, epochs=2, checkpoint_interval=3, detector=digit_detector(scenario.detector),
        )
        run_experiment(config, path, scenario.fault, (DataFault(scenario.fault, scenario.injected_step, count=1),),
                       fault_seed=21)
    elif scenario.family == "dynamics":
        run_case(path, digit_detector(scenario.detector), 303, scenario.fault)
    elif scenario.family == "cnn":
        train_cnn(path, scenario.detector)


def train_cnn(path: Path, detector: str) -> None:
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, kernel_size=3), torch.nn.Flatten(), torch.nn.Linear(8, 1))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.02)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    def batch_at(step: int) -> ReplayBatch:
        inputs = torch.arange(64, dtype=torch.float32).reshape(4, 1, 4, 4) / 64
        targets = inputs.mean(dim=(2, 3))
        if step == 4:
            targets[2, 0] = float("nan")
        return ReplayBatch(inputs, targets, [101, 102, 103, 104])

    with TrainBisect(model, optimizer, torch.nn.MSELoss(), detector=detector, run_dir=path,
                     checkpoint_interval=2, replay_batch=batch_at) as debugger:
        for step in range(1, 7):
            batch = batch_at(step)
            result = debugger.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids)
            if result.should_stop:
                break


def collect(client: TestClient, scenario: Scenario) -> dict:
    base = f"/api/runs/{scenario.name}"
    response = {name: client.get(f"{base}/{name}") for name in ("status", "metrics", "anomalies", "report", "loss", "gradients")}
    status = response["status"].json()
    metrics = response["metrics"].json()
    anomalies = response["anomalies"].json()
    report = response["report"].json() if response["report"].status_code == 200 else {}
    localized_status = report.get("localization_status")
    localization = report.get("localization", {})
    first = localization.get("first_failing_step")
    samples = [sample for sample in report.get("root_cause", {}).get("ranked_samples", [])
               if sample["suspicion_score"] > 0]
    cause = report.get("root_cause", {}).get("cause_category")
    if any(a["anomaly_type"] == "learning_rate_shift" for a in report.get("preceding_anomalies", [])):
        cause = "learning_rate_evidence"
    if scenario.family == "dynamics":
        assert scenario.injected_step == FAULT_STEP
    attempted = {row["step"] for row in metrics}
    stopping_step = report.get("detected_step")
    results = [
        (stopping_step == scenario.detected_step, "unexpected stopping step"),
        (localized_status == scenario.localization, "unexpected localization status"),
        (localized_status != "verified" or first == scenario.detected_step
         and localization.get("last_healthy_step") == first - 1, "unexpected verified boundary"),
        (not scenario.expected_cause or cause == scenario.expected_cause, "unexpected cause evidence"),
        (scenario.family != "cnn" or bool(samples) and samples[0]["sample_id"] == 103,
         "CNN fault sample did not rank first"),
        (scenario.injected_step is None or scenario.injected_step in attempted, "scheduled fault was not reached"),
        (scenario.fault != "vanishing_gradient" or any(
            row["anomaly_type"] == "vanishing_gradient" and not row["stopping"] for row in anomalies
        ), "vanishing gradients did not produce a warning"),
    ]
    backend = all(response[key].status_code == 200 for key in ("status", "metrics", "anomalies", "loss", "gradients"))
    backend = backend and response["report"].status_code == (200 if scenario.detected_step is not None else 404)
    results.append((backend, "artifact API response differed"))
    if scenario.family == "digit":
        verified = client.post(f"{base}/bisect", json={"start_step": 0, "end_step": scenario.detected_step})
        results.append((verified.status_code == 200 and verified.json()["first_failing_step"] == first,
                        "backend could not reproduce the digit boundary"))
        results.append((client.get(f"{base}/samples").status_code == 200, "sample API failed"))

    return {
        "scenario": scenario.name, "detector": scenario.detector, "model_family": scenario.family,
        "fault": scenario.fault,
        "fault_executed": scenario.injected_step in attempted if scenario.injected_step is not None else None,
        "injected_step": scenario.injected_step, "expected_detected_step": scenario.detected_step,
        "expected_localization": scenario.localization, "expected_cause": scenario.expected_cause,
        "detected_step": stopping_step, "warning_count": sum(not item["stopping"] for item in anomalies),
        "last_completed_step": status["last_completed_step"],
        "localization_status": localized_status,
        "window": [localization.get("last_healthy_step"), first] if first is not None else None,
        "diagnosis_status": report.get("diagnosis_status"), "cause_evidence": cause,
        "top_sample": samples[0]["sample_id"] if samples else None,
        "report_generated": bool(report), "backend_verified": backend,
        "frontend_verified": None,
        "result": "pass" if all(passed for passed, _ in results) else "fail",
        "issues": [message for passed, message in results if not passed],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use a fresh output directory")
    torch.set_num_threads(1)
    for scenario in SCENARIOS:
        run_scenario(args.output / scenario.name, scenario)

    app.dependency_overrides[get_run_service] = lambda: RunService(args.output)
    try:
        with TestClient(app) as client:
            runs = client.get("/api/runs").json()["runs"]
            isolated = {row["run_id"] for row in runs} == {scenario.name for scenario in SCENARIOS}
            rows = [collect(client, scenario) for scenario in SCENARIOS]
    finally:
        app.dependency_overrides.pop(get_run_service, None)

    payload = {"device": "cpu", "run_isolation_verified": isolated, "scenarios": rows}
    write_json(args.output / "evaluation.json", payload)
    for row in rows:
        print(row["scenario"], row["result"], row["detected_step"], row["localization_status"], row["issues"])
    if not isolated or any(row["result"] == "fail" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
