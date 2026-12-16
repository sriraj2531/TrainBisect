"""Paired held-out TrainBisect campaigns used locally and on Kaggle."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
import torch
from torch import nn

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, build_mlp, digit_detector, load_digits
from experiments.data_faults import DataFault, FaultAdapter
from experiments.training_dynamics import GradientScale
from trainbisect import ReplayContext, TrainBisect
from trainbisect.anomaly_detector import AnomalyDetector, DETECTOR_MODES
from trainbisect.checkpoint import CheckpointManager
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import is_failure
from trainbisect.schemas import json_payload


PROTOCOL_PATH = Path(__file__).with_name("day9_protocol.json")
NUMERICAL_LOSS = {"nan_loss", "inf_loss", "nonreproducible"}
GRADIENT = {"nan_gradient", "inf_gradient", "exploding_gradient", "vanishing_gradient"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_records(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed JSONL row {index} in {path}") from error
    return rows


def append_record(path, row):
    payload = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    for attempt in range(5):
        try:
            stream = path.open("ab")
            break
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.05 * 2**attempt)
    with stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def read_journal(path):
    """Resume a single-writer journal after discarding only an unterminated tail."""
    if path.exists():
        with path.open("r+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell():
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.seek(0)
                    stream.truncate(stream.read().rfind(b"\n") + 1)
    return read_records(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Official GPU benchmark requires a CUDA accelerator. Enable GPU in Kaggle Settings.")
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device {device}")
    torch.set_num_threads(1)
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def cpu_name():
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def environment(device, source):
    versions = {}
    for name in ("torch", "torchvision", "numpy", "matplotlib", "psutil"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    gpu = None
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        gpu = {"name": properties.name, "total_memory_bytes": properties.total_memory,
               "capability": [properties.major, properties.minor], "visible_devices": torch.cuda.device_count()}
    return {
        "recorded_at": now(), "platform": platform.system(), "machine": platform.machine(),
        "cpu": cpu_name(), "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(), "versions": versions, "requested_device": device,
        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda, "gpu": gpu,
        "source": source, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def git_source():
    root = PROTOCOL_PATH.parent.parent
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root, text=True))
    return {"revision": revision, "method": "git", "tracked_worktree_dirty": dirty}


def make_config(device="cpu", mode="standard", overrides=None):
    protocol = json_read(PROTOCOL_PATH)
    family = "gpu" if device == "cuda" else "cpu"
    config = {
        **protocol, "device": device, "mode": mode, "seeds": protocol[f"{family}_seeds"],
        "models": protocol[f"{family}_models"], "detectors": protocol[f"{family}_detectors"],
        "fault_categories": list(protocol["faults"]), "max_severities": 2,
    }
    if mode == "smoke":
        config.update(seeds=[521 if device == "cuda" else 503], fault_categories=["nan_loss", "corrupt_input"],
                      max_severities=1, healthy_cases=["clean"], duration_steps=9, fault_slots=[6],
                      subset_size=16, batch_sizes=[4], performance_repetitions=1, performance_steps=4,
                      performance_warmup_steps=1, replay_lengths=[9], replay_fault_positions=[0.75],
                      checkpoint_interval=3, detectors=["v3", "v5"])
    elif mode == "extended":
        config["seeds"] = config["seeds"] + config["extended_seeds"]
    elif mode != "standard":
        raise ValueError(f"Unknown mode {mode}")
    if overrides:
        unknown = set(overrides) - set(config)
        if unknown:
            raise ValueError(f"Unknown configuration keys {sorted(unknown)}")
        config.update(overrides)
    for field in ("models", "seeds", "detectors", "fault_categories", "batch_sizes", "fault_slots",
                  "replay_lengths", "replay_fault_positions"):
        values = config[field]
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{field} must contain unique values")
    if set(config["detectors"]) - set(DETECTOR_MODES):
        raise ValueError("Unknown detector mode")
    if set(config["models"]) - {"mlp", "cnn", "resnet18"} or set(config["fault_categories"]) - set(config["faults"]):
        raise ValueError("Unknown model or fault category")
    if min(config["fault_slots"]) < 1 or max(config["fault_slots"]) > config["duration_steps"]:
        raise ValueError("Fault slots must fall inside the training interval")
    if min(config["batch_sizes"]) < 2 or config["subset_size"] < max(config["batch_sizes"]):
        raise ValueError("Invalid batch and dataset sizes")
    if min(config["checkpoint_interval"], config["replay_budget"], config["performance_repetitions"],
           config["performance_steps"], config["performance_warmup_steps"], config["max_severities"]) < 1:
        raise ValueError("Checkpoint, replay, and performance limits must be positive")
    return config


@dataclass(frozen=True)
class Case:
    architecture: str
    seed: int
    batch_size: int
    fault: str
    severity: str
    amount: float | None
    injection_step: int | None
    duration: int
    expected_policy: str
    acceptable_causes: list[str]
    detector: str

    @property
    def experiment_id(self):
        return f"{self.architecture}-s{self.seed}-b{self.batch_size}-{self.fault}-{self.severity}-{self.detector}"


def plan_cases(config):
    cases = []
    for architecture in config["models"]:
        for index, seed in enumerate(config["seeds"]):
            slots = config["fault_slots"]
            batch_size = config["batch_sizes"][index % len(config["batch_sizes"])]
            for detector in config["detectors"]:
                for fault in config["healthy_cases"]:
                    cases.append(Case(architecture, seed, batch_size, fault, "none", None, None, 0, "healthy", [], detector))
                for fault_index, fault in enumerate(config["fault_categories"]):
                    if architecture == "resnet18" and config["mode"] == "standard" and fault not in config["resnet_standard_faults"]:
                        continue
                    specification = config["faults"][fault]
                    inject = slots[(index + fault_index) % len(slots)]
                    for severity, amount in list(specification["levels"].items())[-config["max_severities"]:]:
                        cases.append(Case(architecture, seed, batch_size, fault, severity, amount, inject,
                                          specification["duration"], specification["policy"],
                                          specification["acceptable_causes"], detector))
    return cases


class ProbeLayer(nn.Module):
    def __init__(self, case, enabled):
        super().__init__()
        self.case, self.enabled = case, enabled
        self.step = 0

    def forward(self, logits):
        kind, start, amount = self.case.fault, self.case.injection_step, self.case.amount
        if not self.enabled or start is None or not start <= self.step < start + self.case.duration:
            return logits
        if kind == "activation_shift":
            return logits + amount * torch.nn.functional.one_hot(
                torch.zeros(len(logits), dtype=torch.long, device=logits.device), logits.shape[-1]
            )
        if kind in GRADIENT:
            factor = {"nan_gradient": math.nan, "inf_gradient": math.inf}.get(kind, amount)
            return GradientScale.apply(logits, factor)
        return logits


class TrialLoss(nn.CrossEntropyLoss):
    def __init__(self, case, enabled):
        super().__init__()
        self.case, self.enabled = case, enabled
        self.step = 0

    def forward(self, predictions, targets):
        loss = super().forward(predictions, targets)
        start, kind = self.case.injection_step, self.case.fault
        if not self.enabled or start is None or not start <= self.step < start + self.case.duration:
            return loss
        if kind in NUMERICAL_LOSS:
            return loss * (math.inf if kind == "inf_loss" else math.nan)
        if kind == "loss_spike" or (kind == "intermittent" and (self.step - start) % 2 == 0):
            return loss * self.case.amount
        return loss


class GlobalAveragePool(nn.Module):
    def forward(self, inputs):
        return inputs.mean(dim=(2, 3), keepdim=True)


def architecture(name):
    if name == "mlp":
        return build_mlp()
    if name == "cnn":
        return nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(16 * 7 * 7, 10),
        )
    if name == "resnet18":
        from torchvision.models import resnet18
        model = resnet18(weights=None, num_classes=10)
        model.conv1 = nn.Conv2d(1, 64, 3, padding=1, bias=False)
        model.maxpool = nn.Identity()
        model.avgpool = GlobalAveragePool()
        return model
    raise ValueError(f"Unknown architecture {name}")


class TrialAdapter:
    def __init__(self, case, config, plan, probe, loss, *, enabled, trace=None):
        self.case, self.config, self.probe, self.loss = case, config, probe, loss
        self.trace = trace
        schedule = ()
        if enabled and case.fault == "corrupt_input":
            schedule = (DataFault("abnormal", case.injection_step, count=1, severity=case.amount),)
        elif enabled and case.fault == "label":
            schedule = (DataFault("label", case.injection_step, count=int(case.amount)),)
        self.faults = FaultAdapter(plan, schedule, seed=case.seed + 913)
        self.plan = plan
        self.enabled = enabled

    def before_step(self, step, optimizer):
        self.probe.step = self.loss.step = step
        base = self.config["optimizer"]["lr"]
        if self.case.fault == "clean_schedule" and step >= 10:
            base *= 0.5
        if self.enabled and self.case.fault == "learning_rate" and step == self.case.injection_step:
            base *= self.case.amount
        for group in optimizer.param_groups:
            group["lr"] = base

    def batch_at(self, step):
        if self.trace is not None:
            self.trace["replayed_attempts"] += 1
        images, labels, ids = self.faults.batch_at(step)
        return images.unsqueeze(1).to(self.config["device"]), labels.to(self.config["device"]), ids


def make_context(case, config, plan, *, enabled=True, trace=None):
    model = nn.Sequential(architecture(case.architecture), ProbeLayer(case, enabled)).to(config["device"])
    opt = config["optimizer"]
    optimizer = torch.optim.SGD(model.parameters(), lr=opt["lr"], momentum=opt["momentum"])
    loss = TrialLoss(case, enabled)
    adapter = TrialAdapter(case, config, plan, model[-1], loss, enabled=enabled, trace=trace)
    run_id = sha256(case.experiment_id.encode()).hexdigest()[:16]
    return ReplayContext(model, optimizer, AnomalyDetector(digit_detector(case.detector)), adapter, loss,
                         run_id, plan.epoch_at)


def make_plan(case, config, data_root, *, download=False, dataset=None):
    length = max(config["duration_steps"], *config["replay_lengths"], config["performance_steps"],
                 config["performance_warmup_steps"])
    settings = MLPConfig(dataset="mnist", samples=config["subset_size"], batch_size=case.batch_size,
                         epochs=math.ceil(length / math.ceil(config["subset_size"] / case.batch_size)), seed=case.seed)
    if dataset is None:
        return MLPBatchPlan(settings, *load_digits(settings, data_root, download=download))
    generator = torch.Generator().manual_seed(case.seed)
    ids = torch.randperm(len(dataset), generator=generator)[:settings.samples]
    if len(ids) != settings.samples:
        raise ValueError("Dataset subset is larger than its source split")
    return MLPBatchPlan(settings, dataset.data[ids].float().div(255), dataset.targets[ids], ids)


def ordinary_observe(context, monitor, step):
    context.adapter.before_step(step, context.optimizer)
    batch = context.batch_at(step)
    context.optimizer.zero_grad(set_to_none=True)
    monitor.start_step(step, batch.epoch, batch_id=step, sample_ids=batch.sample_ids)
    loss = context.loss_fn(context.model(batch.inputs), batch.targets)
    finite = bool(torch.isfinite(loss).item())
    if finite:
        loss.backward()
    measurement = monitor.collect(loss, gradients_computed=finite)
    gradients = [value.gradient_norm for value in measurement.parameters.values() if value.gradient_norm is not None]
    nonfinite_gradients = [name.rpartition(".")[0] for name, value in measurement.parameters.items()
                           if value.gradient_has_nan or value.gradient_has_inf]
    probe = measurement.activations.get("1")
    return {
        "step": step, "loss": measurement.loss, "max_gradient": max(gradients, default=None),
        "nonfinite_gradients": sorted(set(nonfinite_gradients)), "layer_max": probe.maximum if probe else None,
        "input_max": batch.inputs.max().item(),
    }


def reference_trace(case, config, plan, *, enabled):
    seed_all(case.seed)
    context = make_context(case, config, plan, enabled=enabled)
    trace = []
    start = case.injection_step or 1
    limit = min(config["duration_steps"], start + max(case.duration, config["match_delay_steps"]) + 1)
    if case.injection_step is None:
        limit = config["duration_steps"]
    with TrainingMonitor(context.model, context.run_id, retain_history=False) as monitor:
        for step in range(1, limit + 1):
            measured = ordinary_observe(context, monitor, step)
            trace.append(measured)
            if not math.isfinite(measured["loss"]) or measured["nonfinite_gradients"]:
                break
            context.optimizer.step()
    return trace


def observable(case, config, healthy, perturbed):
    if case.injection_step is None:
        return None, None
    threshold = config["symptom_oracle"]
    for baseline, actual in zip(healthy, perturbed):
        step = actual["step"]
        start = case.injection_step
        if step < start or step > start + max(case.duration - 1, threshold["learning_rate_observation_steps"]):
            continue
        kind = case.fault
        symptom = None
        if not math.isfinite(actual["loss"]):
            symptom = "nonfinite_loss"
        elif actual["nonfinite_gradients"]:
            symptom = "nonfinite_gradient"
        elif kind == "corrupt_input" and actual["input_max"] > 1 and step == start:
            symptom = "input_outside_domain"
        elif kind == "label" and step == start:
            symptom = "stable_sample_target_changed"
        elif kind == "vanishing_gradient" and actual["max_gradient"] <= threshold["gradient_floor"]:
            symptom = "vanishing_gradient"
        elif kind == "activation_shift" and actual["layer_max"] - baseline["layer_max"] >= threshold["activation_delta"]:
            symptom = "activation_range_shift"
        elif kind == "exploding_gradient" and actual["max_gradient"] > threshold["gradient_relative"] * baseline["max_gradient"]:
            symptom = "gradient_ratio"
        elif kind in {"loss_spike", "intermittent", "learning_rate"} and (
            actual["loss"] > baseline["loss"] * threshold["loss_relative"]
            and actual["loss"] - baseline["loss"] >= threshold["loss_absolute_delta"]
        ):
            symptom = "loss_departure"
        if symptom:
            return step, symptom
    return None, None


class TrackedCheckpoints(CheckpointManager):
    def __init__(self, directory, interval):
        super().__init__(directory, interval)
        self.restored = []
        self.save_seconds = 0.0

    def save(self, *args, **kwargs):
        start = perf_counter()
        path = super().save(*args, **kwargs)
        self.save_seconds += perf_counter() - start
        return path

    def restore(self, path, *args, **kwargs):
        result = super().restore(path, *args, **kwargs)
        self.restored.append(Path(path).name)
        return result

    @property
    def storage_bytes(self):
        return sum(path.stat().st_size for path in self.checkpoint_dir.glob("*.pt"))


def run_case(case, config, plan, reference, directory):
    seed_all(case.seed)
    training = make_context(case, config, plan)
    checkpoints = TrackedCheckpoints(directory / "checkpoints", config["checkpoint_interval"])
    trace = {"replayed_attempts": 0}

    def replay_factory():
        return make_context(case, config, plan, enabled=case.fault != "nonreproducible", trace=trace)

    observed = []
    events = []
    with TrainBisect(training.model, training.optimizer, training.loss_fn, detector=training.detector,
                     run_dir=directory, run_id=training.run_id, checkpoint_manager=checkpoints,
                     replay_factory=replay_factory, max_replayed_steps=config["replay_budget"]) as session:
        for step in range(1, config["duration_steps"] + 1):
            training.adapter.before_step(step, training.optimizer)
            batch = training.batch_at(step)
            attempt = session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids,
                                   epoch=batch.epoch, batch_id=step)
            observed.append({"step": step, "loss": attempt.metrics.loss})
            events.extend({"step": item.step, "type": item.anomaly_type, "severity": item.severity,
                           "target": item.affected_target, "stopping": is_failure(item)} for item in attempt.anomalies)
            if attempt.should_stop:
                break

    attempted = {item["step"] for item in observed}
    stop = observed[-1]["step"] if session.report else None
    diagnostic = session.report.to_dict() if session.report else {}
    root = diagnostic.get("root_cause", {})
    investigation = diagnostic.get("investigation", {})
    localization = diagnostic.get("localization", {})
    candidate = root.get("cause_category")
    if candidate == "inconclusive":
        candidate = None
    # The report presents an observed LR change as an explicit lead.
    if diagnostic.get("preceding_anomalies") and "investigation_budget" not in diagnostic:
        candidate = "learning_rate_evidence"
    truth = training.adapter.faults.ground_truth(attempted)
    faulty_ids = sorted({sample_id for event in truth for sample_id in event.sample_ids})
    affected_layers = sorted(name for name, module in training.model.named_modules()
                             if any(parameter.requires_grad for parameter in module.parameters(recurse=False)))
    if case.fault not in GRADIENT:
        affected_layers = ["1"] if case.fault == "activation_shift" else []
    symptom, symptom_kind = observable(case, config, *reference)
    end = min(config["duration_steps"], symptom + config["match_delay_steps"]) if symptom is not None else None
    return {
        **asdict(case), "experiment_id": case.experiment_id, "device": config["device"], "status": "completed",
        "parameters": sum(parameter.numel() for parameter in training.model.parameters()),
        "executed": case.injection_step in attempted, "actual_injection_steps": [
            step for step in sorted(attempted) if case.injection_step is not None
            and case.injection_step <= step < case.injection_step + case.duration
            and (case.fault != "intermittent" or (step - case.injection_step) % 2 == 0)
        ],
        "symptom_step": symptom, "symptom_kind": symptom_kind, "match_end": end,
        "reference_healthy": json_payload({"observations": reference[0]}),
        "reference_faulty": json_payload({"observations": reference[1]}),
        "observed_loss": json_payload({"observations": observed}), "stop_step": stop,
        "warning_steps": sorted({event["step"] for event in events if not event["stopping"]}),
        "events": events, "localization_status": diagnostic.get("localization_status"),
        "boundary": localization.get("first_failing_step"), "last_healthy": localization.get("last_healthy_step"),
        "bisection_queries": localization.get("replay_count", 0),
        "replayed_attempts": trace["replayed_attempts"], "restores": len(checkpoints.restored),
        "distinct_checkpoints": len(set(checkpoints.restored)), "checkpoint_storage_bytes": checkpoints.storage_bytes,
        "investigation_seconds": session.diagnosis_seconds, "diagnosis_status": diagnostic.get("diagnosis_status"),
        "candidate_cause": candidate, "causal_step": diagnostic.get("likely_causal_step"),
        "ranked_causes": [item["category"] for item in root.get("ranked_causes", [])],
        "counterfactual_attempts": diagnostic.get("investigation_budget", {}).get("counterfactual_attempts", 0),
        "counterfactual_outcomes": [trial["outcome"] for trial in root.get("counterfactual_results", [])],
        "gradient_attribution": root.get("gradient_statistics", {}).get("gradient_method"),
        "cause_support": investigation.get("cause_evidence"),
        "cause_evidence": investigation.get("evidence_basis", []) + root.get("supporting_evidence", []),
        "faulty_ids": faulty_ids, "affected_layers": affected_layers,
        "reported_layers": [item["layer_name"] for item in root.get("problematic_layers", [])],
        "ranked_ids": [item["sample_id"] for item in root.get("ranked_samples", []) if item["suspicion_score"] > 0],
        "fault_records": [asdict(event) for event in truth],
        "modified_hyperparameters": {"lr": config["optimizer"]["lr"] * case.amount} if case.fault == "learning_rate" else {},
    }


def initialize(output, config, source, data_root, download):
    output.mkdir(parents=True, exist_ok=True)
    cases = plan_cases(config)
    manifest = {"schema": 1, "expected": len(cases), "expected_ids": [case.experiment_id for case in cases]}
    previous = output / "benchmark_config.json"
    if previous.exists():
        if json_read(previous) != config or json_read(output / "experiment_manifest.json") != manifest:
            raise ValueError("Resume requires the exact previous benchmark configuration")
        saved = json_read(output / "environment.json")
        if saved["source"] != source or saved["requested_device"] != config["device"]:
            raise ValueError("Resume requires the original source revision and device class")
        current = environment(config["device"], source)
        for key in ("cpu", "gpu", "python", "versions", "torch_threads"):
            if saved[key] != current[key]:
                raise ValueError(f"Resume hardware or dependency changed: {key}")
    else:
        write_json(previous, config)
        write_json(output / "environment.json", environment(config["device"], source))
        write_json(output / "experiment_manifest.json", manifest)
        write_json(output / "execution_log.json", {"started_at": now(), "dataset": config["dataset"],
                   "dataset_root": str(data_root), "download_enabled": download, "status": "running"})
    return cases


def run_campaign(output, config, source, data_root, *, download=False):
    from torchvision.datasets import MNIST

    output, data_root = Path(output), Path(data_root)
    cases = initialize(output, config, source, data_root, download)
    raw = output / "raw_results.jsonl"
    records = read_journal(raw)
    completed = {row["experiment_id"] for row in records}
    healthy = {}
    perturbed = {}
    batch_plans = {}
    try:
        data = MNIST(root=data_root, train=True, download=download)
    except (RuntimeError, OSError) as error:
        data = None
        data_error = str(error)
    metadata = output / "execution_log.json"
    log = json_read(metadata)
    if data is not None:
        dataset_hasher = sha256()
        for tensor in (data.data, data.targets):
            dataset_hasher.update(tensor.numpy().tobytes())
        checksum = dataset_hasher.hexdigest()
        if log.get("dataset_sha256", checksum) != checksum:
            raise ValueError("Dataset checksums changed since the previous run")
        log.update(dataset_sha256=checksum, dataset_examples=len(data), split="train")
    write_json(metadata, log)
    work = output / "work"
    work.mkdir(exist_ok=True)
    for case in cases:
        if case.experiment_id in completed:
            continue
        stamp = now()
        if data is None:
            result = {"status": "skipped", "reason": f"MNIST unavailable: {data_error}"}
        else:
            try:
                base_key = (case.architecture, case.seed, case.batch_size, case.fault == "clean_schedule")
                fault_key = (base_key, case.fault, case.severity)
                if (case.seed, case.batch_size) not in batch_plans:
                    batch_plans[(case.seed, case.batch_size)] = make_plan(case, config, data_root, dataset=data)
                plan = batch_plans[(case.seed, case.batch_size)]
                if base_key not in healthy:
                    clean_case = Case(case.architecture, case.seed, case.batch_size,
                                      "clean_schedule" if base_key[-1] else "clean", "none", None, None, 0,
                                      "healthy", [], case.detector)
                    healthy[base_key] = reference_trace(clean_case, config, plan, enabled=False)
                if fault_key not in perturbed:
                    perturbed[fault_key] = (healthy[base_key] if case.expected_policy == "healthy"
                                            else reference_trace(case, config, plan, enabled=True))
                with TemporaryDirectory(prefix="trial-", dir=work.resolve()) as temporary:
                    result = run_case(case, config, plan, (healthy[base_key], perturbed[fault_key]), Path(temporary))
            except Exception as error:
                result = {"status": "error", "reason": f"{type(error).__name__}: {error}"}
                print(f"{case.experiment_id}: {result['reason']}", flush=True)
        row = {**asdict(case), "experiment_id": case.experiment_id, "device": config["device"],
               **result, "started_at": stamp, "finished_at": now()}
        append_record(raw, row)
        records.append(row)
        if len(records) % 25 == 0 or len(records) == len(cases):
            print(f"Detection scenarios {len(records)}/{len(cases)}", flush=True)

    counts = dict(Counter(row["status"] for row in records))
    write_json(metadata, {**log, "finished_at": now(), "attempted": len(records), "counts": counts,
                         "missing": len(cases) - len(records),
                         "status": "completed" if counts.get("completed") == len(cases) else "incomplete"})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--mode", choices=("smoke", "standard", "extended"), default="standard")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overrides", type=Path)
    args = parser.parse_args()
    config = make_config("cpu", args.mode, json_read(args.overrides) if args.overrides else None)
    configure_device("cpu")
    run_campaign(args.output, config, git_source(), args.data, download=args.download)


if __name__ == "__main__":
    main()
