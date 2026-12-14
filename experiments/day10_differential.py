"""Capture and compare deterministic monitor, training, and replay fixtures."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

if __package__:
    from .day10_source import activated_source
else:
    from day10_source import activated_source


# Tolerances apply only to finite observation values. Decisions, nonfinite
# markers, replay boundaries, and post-update state must match exactly.
TOLERANCE = {
    "float16": (2e-3, 2e-7),
    "bfloat16": (8e-3, 2e-7),
    "float32": (1e-6, 1e-7),
    "float64": (1e-12, 1e-14),
    "complex64": (1e-6, 1e-7),
    "complex128": (1e-12, 1e-14),
}


def differences(reference, candidate):
    if reference["environment"] != candidate["environment"]:
        return ["environment differs. Capture both sources on the same device and PyTorch runtime."]
    issues = []

    def compare(left, right, path, tolerance=(0, 0)):
        if len(issues) == 50:
            return
        if type(left) is not type(right):
            issues.append(f"{path}: value types differ")
        elif isinstance(left, dict):
            if left.keys() != right.keys():
                issues.append(f"{path}: keys differ")
            else:
                for key in left:
                    compare(left[key], right[key], f"{path}/{key}", tolerance)
        elif isinstance(left, list):
            if len(left) != len(right):
                issues.append(f"{path}: list lengths differ")
            else:
                for index, (a, b) in enumerate(zip(left, right, strict=True)):
                    compare(a, b, f"{path}/{index}", tolerance)
        elif isinstance(left, float):
            relative, absolute = tolerance
            if not math.isclose(left, right, rel_tol=relative, abs_tol=absolute):
                issues.append(f"{path}: {left!r} differs from {right!r}")
        elif left != right:
            issues.append(f"{path}: {left!r} differs from {right!r}")

    before = reference["fixtures"]
    after = candidate["fixtures"]
    if before.keys() != after.keys():
        return ["fixture names differ"]
    for name, expected in before.items():
        actual = after[name]
        if expected.keys() != actual.keys():
            issues.append(f"{name}: fixture fields differ")
            continue
        for field, value in expected.items():
            tolerance = TOLERANCE[expected["dtype"]] if field == "observations" else (0, 0)
            if (
                candidate.get("optimized") and name == "huge_finite_fp64" and field == "observations"
                and value["norm"] is None and not value["has_nan"] and not value["has_inf"]
            ):
                from trainbisect.schemas import json_payload

                value = json_payload({"norm": math.hypot(1e300, 1e300), "has_nan": False, "has_inf": False})
            compare(value, actual[field], f"{name}/{field}", tolerance)
    return issues


def norm_fixtures(device, optimized=False):
    import torch
    from trainbisect.monitor import TrainingMonitor, tensor_norm_and_flags
    from trainbisect.schemas import json_payload

    fixtures = {}
    monitor_options = {}
    if optimized:
        from trainbisect import MonitoringConfig
        from trainbisect.metric_collection import tensor_norms

        monitor_options["config"] = MonitoringConfig()

        def tensor_norm_and_flags(tensor):
            return tensor_norms([tensor], fast=True, batch=True)[0]

    class EmulatedBF16Linear(torch.nn.Linear):
        def forward(self, value):
            return torch.nn.functional.linear(value.float(), self.weight.float(), self.bias.float()).bfloat16()

    def measure_case(name, tensor):
        norm, nan, inf = tensor_norm_and_flags(tensor)
        fixtures[name] = {
            "dtype": str(tensor.dtype).removeprefix("torch."),
            "observations": json_payload({"norm": norm, "has_nan": nan, "has_inf": inf}),
        }

    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        name = str(dtype).removeprefix("torch.")
        measure_case(f"norm_{name}", torch.tensor([3, -4, 0], device=device, dtype=dtype))
        linear = (
            EmulatedBF16Linear if device == "cuda" and dtype == torch.bfloat16
            and torch.cuda.get_device_capability()[0] < 8 else torch.nn.Linear
        )
        layer = linear(3, 2, device=device, dtype=dtype)
        layer.bias.requires_grad_(False)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[1, 2, 3], [3, 2, 1]], device=device, dtype=dtype))
            layer.bias.zero_()
        with TrainingMonitor(layer, f"activation_{name}", **monitor_options) as monitor:
            monitor.start_step(1, 1)
            output = layer(torch.tensor([[0.25, -0.5, 0.75]], device=device, dtype=dtype))
            loss = output.float().square().mean()
            loss.backward()
            fixtures[f"collect_{name}"] = {"dtype": name, "observations": monitor.collect(loss).to_dict()}

    measure_case("complex", torch.tensor([3 + 4j, 0 - 2j], dtype=torch.complex128, device=device))
    measure_case("empty", torch.empty(0, device=device))
    measure_case("zero", torch.zeros(4, device=device))
    measure_case("nonfinite", torch.tensor([float("nan"), float("inf"), 1.0], device=device))
    measure_case("huge_finite_fp32", torch.tensor([3e38, 3e38], device=device))
    measure_case("huge_finite_fp64", torch.tensor([1e300, 1e300], dtype=torch.float64, device=device))
    sparse = torch.sparse_coo_tensor([[0, 0, 2]], [1., 2., 4.], (4,), device=device, check_invariants=True)
    measure_case("sparse_coo", sparse)

    model = torch.nn.Embedding(4, 2, sparse=True, device=device)
    with torch.no_grad():
        model.weight.copy_(torch.arange(8, dtype=torch.float32, device=device).reshape(4, 2))
    with TrainingMonitor(model, "sparse_gradient", **monitor_options) as monitor:
        monitor.start_step(1, 1)
        loss = model(torch.tensor([1, 1, 3], device=device)).sum()
        loss.backward()
        fixtures["sparse_gradient"] = {"dtype": "float32", "observations": monitor.collect(loss).to_dict()}
    return fixtures


def training_fixture(device, fault, directory, optimized=False):
    import torch
    from trainbisect import ReplayBatch, TrainBisect
    from trainbisect.replay import ReplayContext, is_failure
    from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
    from trainbisect.schemas import json_payload

    class GradientFault(torch.autograd.Function):
        @staticmethod
        def forward(ctx, prediction, value):
            ctx.value = value
            return prediction.clone()

        @staticmethod
        def backward(ctx, gradient):
            return torch.full_like(gradient, ctx.value), None

    class Loss(torch.nn.Module):
        def forward(self, prediction, target):
            if fault.endswith("_gradient") and bool((target[0, 0] == 3).item()):
                value = float("nan") if fault == "nan_gradient" else float("inf")
                prediction = GradientFault.apply(prediction, value)
            return torch.nn.functional.mse_loss(prediction, target)

    def batch_at(step):
        inputs = torch.tensor([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]], device=device)
        targets = torch.full((2, 1), 0.2, device=device)
        if step == 5:
            if fault.endswith("_loss"):
                targets[0, 0] = float("nan") if fault == "nan_loss" else float("inf")
            elif fault.endswith("_gradient"):
                targets[0, 0] = 3
        return ReplayBatch(inputs, targets, (3, 4))

    config = DetectorConfig(mode="v3")
    options = {}
    if optimized:
        from trainbisect import MonitoringConfig, RunLogConfig

        config = DetectorConfig(mode="v3", monitoring=MonitoringConfig())
        options["logging"] = RunLogConfig()

    class Adapter:
        def batch_at(self, step):
            return batch_at(step)

        def before_step(self, step, optimizer):
            pass

    def make_context():
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 1)).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.8)
        return ReplayContext(model, optimizer, AnomalyDetector(config), Adapter(), Loss(), fault)

    torch.manual_seed(1029)
    context = make_context()
    model, optimizer = context.model, context.optimizer
    observed, decisions = [], []
    with TrainBisect(model, optimizer, context.loss_fn, detector=context.detector, checkpoint_interval=2,
                     run_dir=directory, run_id=fault, replay_factory=make_context, **options) as active:
        for step in range(1, 7):
            batch = batch_at(step)
            attempt = active.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids)
            observed.append({
                "metrics": attempt.metrics.to_dict(),
                "anomalies": [anomaly.to_dict() for anomaly in attempt.anomalies],
            })
            decisions.append({
                "step": step, "stop": attempt.should_stop,
                "events": [(anomaly.anomaly_type, anomaly.severity, is_failure(anomaly)) for anomaly in attempt.anomalies],
            })
            if attempt.should_stop:
                break

    replay = None
    if active.report:
        boundary = asdict(active.report.localization)
        replay = {"status": active.report.localization_status, "boundary": {
            name: boundary[name] for name in ("last_healthy_step", "first_failing_step")
        }}
    if fault == "healthy":
        assert active.last_completed_step == 6 and replay is None
    else:
        assert active.last_completed_step == 4 and decisions[-1]["stop"]
        assert replay and replay["status"] == "verified" and replay["boundary"]["first_failing_step"] == 5

    optimizer_state = optimizer.state_dict()
    optimizer_state["state"] = {str(key): value for key, value in optimizer_state["state"].items()}
    return {
        "dtype": "float32", "observations": observed, "decisions": decisions, "replay": replay,
        "last_completed_step": active.last_completed_step,
        "state": json_payload({"model": model.state_dict(), "optimizer": optimizer_state}),
    }


def capture(device, source, optimized=False):
    import os
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    fixtures = norm_fixtures(device, optimized)
    with TemporaryDirectory(prefix="tb-diff-") as temporary:
        for fault in ("healthy", "nan_loss", "inf_loss", "nan_gradient", "inf_gradient"):
            fixtures[fault] = training_fixture(device, fault, Path(temporary) / fault, optimized)
    return {
        "schema": 1,
        "optimized": optimized,
        "source": source,
        "environment": {"device": device, "torch": str(torch.__version__), "platform": platform.platform(),
                        "gpu": torch.cuda.get_device_name() if device == "cuda" else None},
        "fixtures": fixtures,
    }


def save(output, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    output.write_text(payload, encoding="utf-8", newline="\n")
    print(f"Artifact: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser("capture")
    capture_parser.add_argument("--source", required=True, type=Path)
    capture_parser.add_argument("--revision", required=True)
    capture_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    capture_parser.add_argument("--output", required=True, type=Path)
    capture_parser.add_argument("--optimized", action="store_true")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("reference", type=Path)
    compare_parser.add_argument("candidate", type=Path)
    compare_parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        with activated_source(args.source, args.revision) as source:
            save(args.output, capture(args.device, source, args.optimized))
        return
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    mismatches = differences(reference, candidate)
    save(args.output, {
        "reference": reference["source"], "candidate": candidate["source"],
        "fixtures": len(reference["fixtures"]), "matches": not mismatches, "mismatches": mismatches,
    })
    if mismatches:
        raise SystemExit("\n".join(mismatches))


if __name__ == "__main__":
    main()
