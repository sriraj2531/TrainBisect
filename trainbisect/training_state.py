"""Checkpoint state for caller-owned training loops."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field

import torch

from .contracts import DetectorState
from .schemas import TrainingMetrics


@dataclass
class TrainingState:
    """State registered by an observer or replay callback.

    The sampler and each custom component implement ``state_dict`` and
    ``load_state_dict``. Save after finishing the current attempt, including
    any GradScaler update at an optimizer boundary. A partial accumulation
    window is saved with its pending gradients and current scale.
    """

    scaler: torch.amp.GradScaler | None = None
    generators: Mapping[str, torch.Generator] = field(default_factory=dict)
    sampler: DetectorState | None = None
    custom: Mapping[str, DetectorState] = field(default_factory=dict)
    accumulation_step: int = 0
    optimizer_updates: int = 0

    def __post_init__(self) -> None:
        self.generators = dict(self.generators)
        self.custom = dict(self.custom)
        self._validate_counters(self.accumulation_step, self.optimizer_updates)

    @staticmethod
    def _validate_counters(accumulation_step: int, optimizer_updates: int) -> None:
        if any(type(value) is not int or value < 0 for value in (accumulation_step, optimizer_updates)):
            raise ValueError("Training state counters must be nonnegative integers")

    def state_dict(self, model: torch.nn.Module) -> dict:
        """Collect state for checkpoint snapshotting while training is paused."""
        return {
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "generators": {name: generator.get_state() for name, generator in self.generators.items()},
            "sampler": self.sampler.state_dict() if self.sampler is not None else None,
            "custom": {name: component.state_dict() for name, component in self.custom.items()},
            "accumulation_step": self.accumulation_step,
            "optimizer_updates": self.optimizer_updates,
            "gradients": {
                name: parameter.grad.detach() for name, parameter in model.named_parameters()
                if parameter.grad is not None
            },
        }

    def load_state_dict(self, state: dict, model: torch.nn.Module) -> None:
        """Restore registered objects and pending gradients onto their owning device."""
        if (state["scaler"] is None) != (self.scaler is None):
            raise ValueError("Checkpoint and replay GradScaler configurations differ")
        if self.scaler is not None and self.scaler.is_enabled() != bool(state["scaler"]):
            raise ValueError("Checkpoint and replay GradScaler enablement differs")
        if (state["sampler"] is None) != (self.sampler is None):
            raise ValueError("Checkpoint and replay sampler configurations differ")
        if state["generators"].keys() != self.generators.keys():
            raise ValueError("Checkpoint and replay generator names differ")
        if state["custom"].keys() != self.custom.keys():
            raise ValueError("Checkpoint and replay custom state names differ")

        self._validate_counters(state["accumulation_step"], state["optimizer_updates"])
        parameters = dict(model.named_parameters())
        gradients = state["gradients"]
        if gradients.keys() - parameters.keys():
            raise ValueError("Checkpoint contains unexpected pending gradients")
        for name, gradient in gradients.items():
            parameter = parameters[name]
            if not isinstance(gradient, torch.Tensor) or gradient.shape != parameter.shape or gradient.dtype != parameter.dtype:
                raise ValueError(f"Checkpoint gradient is incompatible with parameter {name!r}")

        if self.scaler is not None:
            self.scaler.load_state_dict(state["scaler"])
        for name, generator in self.generators.items():
            generator.set_state(state["generators"][name].cpu())
        if self.sampler is not None:
            self.sampler.load_state_dict(deepcopy(state["sampler"]))
        for name, component in self.custom.items():
            component.load_state_dict(deepcopy(state["custom"][name]))
        for name, parameter in parameters.items():
            gradient = gradients.get(name)
            parameter.grad = None if gradient is None else gradient.to(device=parameter.device, copy=True)
        self.accumulation_step = state["accumulation_step"]
        self.optimizer_updates = state["optimizer_updates"]

    def advance(self, metrics: TrainingMetrics) -> None:
        """Commit an observed attempt after the caller has applied its update policy."""
        if metrics.optimizer_updated is None or metrics.optimizer_update_boundary is None:
            raise ValueError("Training metrics do not describe an optimizer update boundary")
        self.optimizer_updates += int(bool(metrics.optimizer_updated))
        self.accumulation_step = 0 if metrics.optimizer_update_boundary else self.accumulation_step + 1
