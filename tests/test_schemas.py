import json

from trainbisect.schemas import ActivationStats, AnomalyReport, ParameterMetrics, TrainingMetrics


def test_finite_training_metrics_serialize_to_json():
    metrics = TrainingMetrics(
        run_id="test-run",
        step=2,
        epoch=1,
        loss=0.25,
        parameters={"linear.weight": ParameterMetrics(weight_norm=2.0, gradient_norm=0.5)},
        activations={"linear": ActivationStats(mean=1.0, std=0.25, minimum=0.5, maximum=1.5)},
    )

    payload = json.loads(json.dumps(metrics.to_dict(), allow_nan=False))

    assert payload["run_id"] == "test-run"
    assert payload["step"] == 2
    assert payload["epoch"] == 1
    assert payload["loss"] == 0.25
    assert payload["loss_is_finite"] is True
    assert payload["parameters"]["linear.weight"]["gradient_norm"] == 0.5
    assert payload["activations"]["linear"]["mean"] == 1.0
    assert payload["non_finite_values"] == {}


def test_training_metrics_preserve_non_finite_values_and_missing_gradient():
    metrics = TrainingMetrics(
        run_id="test-run",
        step=1,
        epoch=1,
        loss=float("nan"),
        parameters={"linear.weight": ParameterMetrics(weight_norm=float("inf"), weight_has_inf=True)},
        activations={"linear": ActivationStats(minimum=float("-inf"), has_inf=True)},
    )

    payload = json.loads(json.dumps(metrics.to_dict(), allow_nan=False))

    assert payload["loss"] is None
    assert payload["loss_is_finite"] is False
    assert payload["parameters"]["linear.weight"]["weight_norm"] is None
    assert payload["parameters"]["linear.weight"]["weight_has_inf"] is True
    assert payload["parameters"]["linear.weight"]["gradient_norm"] is None
    assert payload["activations"]["linear"]["minimum"] is None
    assert payload["non_finite_values"] == {
        "/loss": "nan",
        "/parameters/linear.weight/weight_norm": "inf",
        "/activations/linear/minimum": "-inf",
    }


def test_anomaly_report_serializes_nested_diagnostics():
    report = AnomalyReport(
        run_id="test-run",
        step=3,
        affected_target="linear.weight",
        anomaly_type="non_finite_gradient",
        severity="error",
        observed_value=float("-inf"),
        details={"norm_samples": [0.5, {"before/update~1": float("nan")}]},
    )

    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))

    assert payload == {
        "run_id": "test-run",
        "step": 3,
        "affected_target": "linear.weight",
        "anomaly_type": "non_finite_gradient",
        "severity": "error",
        "observed_value": None,
        "details": {"norm_samples": [0.5, {"before/update~1": None}]},
        "non_finite_values": {
            "/observed_value": "-inf",
            "/details/norm_samples/1/before~1update~01": "nan",
        },
    }
