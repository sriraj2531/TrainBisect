"""Deterministic data faults for classification experiments."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from trainbisect.contracts import ReplayAdapter


FAULT_KINDS = ("label", "gaussian", "blank", "abnormal", "nan")
DEFAULT_SEVERITY = {"label": 1.0, "gaussian": 0.75, "blank": 1.0, "abnormal": 8.0, "nan": 1.0}


@dataclass(frozen=True)
class DataFault:
    kind: str
    step: int
    count: int | None = None
    fraction: float | None = None
    severity: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"Unknown data fault {self.kind}")
        if type(self.step) is not int or self.step < 1:
            raise ValueError("Injection step must be a positive integer")
        if self.count is not None and (type(self.count) is not int or self.count < 1):
            raise ValueError("Fault count must be a positive integer")
        if self.fraction is not None and not 0 < self.fraction <= 1:
            raise ValueError("Fault fraction must be in (0, 1]")
        if self.count is not None and self.fraction is not None:
            raise ValueError("Specify either fault count or fault fraction")
        if self.severity is not None and self.kind in {"label", "nan"}:
            raise ValueError("Use count or fraction to control the size of label and NaN injections")
        severity = self.effective_severity
        if not math.isfinite(severity) or severity <= 0:
            raise ValueError("Fault severity must be positive and finite")
        if self.kind == "blank" and severity > 1:
            raise ValueError("Blank image severity must be in (0, 1]")

    @property
    def effective_severity(self) -> float:
        return DEFAULT_SEVERITY[self.kind] if self.severity is None else self.severity

    def affected_count(self, size: int) -> int:
        if self.fraction is not None:
            return math.ceil(size * self.fraction)
        return min(size, self.count or 1)


@dataclass
class FaultRecord:
    kind: str
    step: int
    severity: float
    sample_ids: list[int]
    batch_rows: list[int]
    original_labels: list[int] | None = None
    modified_labels: list[int] | None = None


class FaultAdapter:
    """Give replay only tensors and IDs. Record fault metadata separately."""

    def __init__(self, base: ReplayAdapter, faults: tuple[DataFault, ...], *, seed: int, classes: int = 10):
        if len({(fault.step, fault.kind) for fault in faults}) != len(faults):
            raise ValueError("Schedule each fault kind at most once per step")
        if not 0 <= seed < 2**32 or classes < 2:
            raise ValueError("Fault plan requires an unsigned 32-bit seed and at least two classes")
        self.base, self.faults, self.seed, self.classes = base, faults, seed, classes

    def before_step(self, step: int, optimizer: torch.optim.Optimizer) -> None:
        self.base.before_step(step, optimizer)

    def batch_at(self, step: int) -> tuple[Tensor, Tensor, Tensor]:
        batch, _ = self._apply(step)
        return batch

    def ground_truth(self, attempted_steps: set[int]) -> list[FaultRecord]:
        """Reconstruct actual injections on attempted batches after the run."""
        records = []
        for step in sorted({fault.step for fault in self.faults} & attempted_steps):
            _, events = self._apply(step)
            records.extend(events)
        return records

    def _apply(self, step: int) -> tuple[tuple[Tensor, Tensor, Tensor], list[FaultRecord]]:
        images, labels, sample_ids = self.base.batch_at(step)
        scheduled = [(number, fault) for number, fault in enumerate(self.faults) if fault.step == step]
        if not scheduled:
            return (images, labels, sample_ids), []
        images, labels = images.clone(), labels.clone()
        records = []
        for number, fault in scheduled:
            seed = (self.seed + step * 1_000_003 + number * 97_409) % 2**64
            generator = torch.Generator().manual_seed(seed)
            rows = torch.randperm(len(images), generator=generator)[:fault.affected_count(len(images))].sort().values
            if not len(rows):
                continue
            severity = fault.effective_severity
            event = FaultRecord(fault.kind, step, severity, sample_ids[rows].tolist(), rows.tolist())
            if fault.kind == "label":
                original = labels[rows].clone()
                offsets = torch.randint(1, self.classes, original.shape, generator=generator)
                replacements = (original + offsets) % self.classes
                labels[rows] = replacements
                event.original_labels, event.modified_labels = original.tolist(), replacements.tolist()
            elif fault.kind == "gaussian":
                selected = images[rows]
                noise = torch.randn(selected.shape, dtype=selected.dtype, generator=generator)
                images[rows] = (selected + severity * noise).clamp(0, 1)
            elif fault.kind == "blank":
                images[rows] = images[rows] * (1 - severity)
            elif fault.kind == "abnormal":
                images[rows] = images[rows] + 1 + severity
            elif fault.kind == "nan":
                # Adapt NaN injection to cross-entropy, whose targets are integer class indices.
                images.flatten(1)[rows, 0] = float("nan")
            records.append(event)
        return (images, labels, sample_ids), records
