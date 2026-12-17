"""Run the TrainBisect digit MLP on CPU with MNIST or a synthetic fixture."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
from tempfile import mkdtemp

import numpy as np
import torch
from torch import Tensor, nn

from trainbisect.adaptive import AdaptiveConfig
from trainbisect.anomaly_detector import DETECTOR_MODES, AnomalyDetector, DetectorConfig
from trainbisect.checkpoint import CheckpointManager
from trainbisect.contracts import ReplayAdapter
from trainbisect.replay import ReplayContext, is_failure, preserve_cpu_rng
from trainbisect.trainer import TrainingResult, train


@dataclass(frozen=True)
class MLPConfig:
    dataset: str = "synthetic"
    samples: int = 192
    batch_size: int = 16
    epochs: int = 3
    learning_rate: float = 0.001
    seed: int = 42
    checkpoint_interval: int = 8
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    model_name: str = "mlp"

    def __post_init__(self) -> None:
        if self.dataset not in {"synthetic", "mnist"}:
            raise ValueError("dataset must be synthetic or mnist")
        if self.model_name not in {"mlp", "cnn"}:
            raise ValueError("model_name must be mlp or cnn")
        for name in ("samples", "batch_size", "epochs", "checkpoint_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")


def build_mlp() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10),
    )


def build_cnn() -> nn.Module:
    return nn.Sequential(
        nn.Flatten(), nn.Unflatten(1, (1, 28, 28)), nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(32, 10),
    )


def digit_detector(mode: str) -> DetectorConfig:
    """Use the explicit [0, 1] contract of the digit preprocessing pipeline."""
    return DetectorConfig(mode=mode, adaptive=AdaptiveConfig(
        input_range=(0, 1), blank_rms=1e-5,
        roughness_score=3.0 if mode == "v5" else None,
        target_history_size=4096 if mode == "v5" else 0,
    ))


def load_digits(
    config: MLPConfig, data_dir: str | Path, *, download: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return CPU images in [0, 1], class labels, and original dataset indices."""
    generator = torch.Generator().manual_seed(config.seed)
    if config.dataset == "mnist":
        from torchvision.datasets import MNIST

        dataset = MNIST(root=data_dir, train=True, download=download)
        if config.samples > len(dataset):
            raise ValueError(f"MNIST training contains {len(dataset)} samples")
        sample_ids = torch.randperm(len(dataset), generator=generator)[:config.samples]
        return dataset.data[sample_ids].float().div(255), dataset.targets[sample_ids], sample_ids

    labels = torch.arange(config.samples) % 10
    templates = torch.zeros(10, 28, 28)
    for label in range(10):
        row, column = divmod(label, 5)
        templates[label, 3 + row * 12:10 + row * 12, 2 + column * 5:6 + column * 5] = 1
    noise = torch.rand(config.samples, 28, 28, generator=generator) * 0.08
    return (templates[labels] + noise).clamp_max(1), labels, torch.arange(config.samples)


class MLPBatchPlan:
    """Map each global step to an epoch and stable sample IDs."""

    def __init__(self, config: MLPConfig, images: Tensor, labels: Tensor, sample_ids: Tensor):
        self.images, self.labels, self.sample_ids = images, labels, sample_ids
        generator = torch.Generator().manual_seed(config.seed + 1)
        self.steps_per_epoch = math.ceil(len(images) / config.batch_size)
        self.batches = [
            rows
            for _ in range(config.epochs)
            for rows in torch.randperm(len(images), generator=generator).split(config.batch_size)
        ]

    def epoch_at(self, step: int) -> int:
        return (step - 1) // self.steps_per_epoch + 1

    def batch_at(self, step: int) -> tuple[Tensor, Tensor, Tensor]:
        if not 1 <= step <= len(self.batches):
            raise ValueError("Step is outside the digit batch plan")
        rows = self.batches[step - 1]
        return self.images[rows], self.labels[rows], self.sample_ids[rows]

    def before_step(self, step: int, optimizer: torch.optim.Optimizer) -> None:
        pass

    def to_dict(self) -> dict:
        return {"batches": [
            {"step": step, "epoch": self.epoch_at(step), "sample_ids": self.sample_ids[rows].tolist()}
            for step, rows in enumerate(self.batches, 1)
        ]}


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def new_run_dir(prefix: str) -> Path:
    root = Path("runs")
    root.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix=prefix, dir=root))


def make_digit_context(
    config: MLPConfig, plan: MLPBatchPlan, run_id: str, adapter: ReplayAdapter | None = None,
) -> ReplayContext:
    """Construct the same model and optimizer before restoring a digit checkpoint."""
    model = (build_mlp() if config.model_name == "mlp" else build_cnn()).cpu()
    return ReplayContext(
        model, torch.optim.Adam(model.parameters(), lr=config.learning_rate),
        AnomalyDetector(config.detector), plan if adapter is None else adapter,
        nn.CrossEntropyLoss(), run_id, plan.epoch_at,
    )


def run_mlp(
    config: MLPConfig,
    output: str | Path,
    *,
    data_dir: str | Path = "data",
    download: bool = False,
    adapt: Callable[[MLPBatchPlan], ReplayAdapter] | None = None,
    stop_on: tuple[str, ...] = (),
    batch_plan: MLPBatchPlan | None = None,
    replay_plan: dict | None = None,
) -> TrainingResult:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh output directory for each run")
    plan = batch_plan if batch_plan is not None else MLPBatchPlan(config, *load_digits(config, data_dir, download=download))
    write_json(output / "config.json", {
        **asdict(config), "architecture": [784, 128, 64, 10],
        "optimizer": "Adam", "loss": "CrossEntropyLoss", "device": "cpu",
        "torch_version": torch.__version__, "additional_stopping_types": list(stop_on),
        "experiment_id": "digit-mlp" if adapt is None or replay_plan is not None else None,
        "replay_adapter": "digit-faults" if replay_plan is not None else "digit-clean",
    })
    write_json(output / "batch_plan.json", plan.to_dict())
    if replay_plan is not None:
        write_json(output / "replay_plan.json", replay_plan)

    def context_factory() -> ReplayContext:
        return make_digit_context(config, plan, output.name, None if adapt is None else adapt(plan))

    with preserve_cpu_rng():
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        manager = CheckpointManager(output / "checkpoints", interval=config.checkpoint_interval)
        result = train(
            context_factory, manager, len(plan.batches), output,
            failure_policy=lambda anomaly: is_failure(anomaly) or anomaly.anomaly_type in stop_on,
        )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("synthetic", "mnist"), default="synthetic")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--download", action="store_true", help="Allow the MNIST download")
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-interval", type=int, default=8)
    parser.add_argument("--stagnation-window", type=int)
    parser.add_argument("--detector-mode", choices=DETECTOR_MODES, default="v1")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = MLPConfig(
        dataset=args.dataset, samples=args.samples, batch_size=args.batch_size, epochs=args.epochs,
        learning_rate=args.learning_rate, seed=args.seed, checkpoint_interval=args.checkpoint_interval,
        detector=DetectorConfig(
            mode=args.detector_mode, adaptive=digit_detector(args.detector_mode).adaptive,
            stagnation_window=args.stagnation_window,
        ),
    )
    output = args.output if args.output is not None else new_run_dir("mlp-")
    result = run_mlp(config, output, data_dir=args.data_dir, download=args.download)
    metrics = read_jsonl(output / "metrics.jsonl")
    anomalies = read_jsonl(output / "anomalies.jsonl")
    print(f"{config.dataset} CPU MLP completed {result.last_completed_step} steps")
    print(f"Loss {metrics[0]['loss']} to {metrics[-1]['loss']}")
    print(f"Anomaly reports {len(anomalies)}; stopping reports {sum(event['stopping'] for event in anomalies)}")
    print(f"Artifacts {output}")


if __name__ == "__main__":
    main()
