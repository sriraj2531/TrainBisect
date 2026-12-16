"""Data exchanged by the training monitor, detector, and replay integration."""

from dataclasses import asdict, dataclass, field
import math
from typing import Literal

import numpy as np
import torch


JSONValue = bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"] | None
Severity = Literal["warning", "error", "critical"]


@dataclass
class ParameterMetrics:
    """Norms and non-finite indicators for one named parameter."""

    weight_norm: float
    gradient_norm: float | None = None
    weight_has_nan: bool = False
    weight_has_inf: bool = False
    gradient_has_nan: bool = False
    gradient_has_inf: bool = False

    @property
    def gradient_available(self) -> bool:
        """Whether the parameter had a gradient, including non-finite gradients."""
        return self.gradient_norm is not None


@dataclass
class ActivationStats:
    """Summary of a named module's forward output for one step."""

    mean: float | None = None
    std: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    has_nan: bool = False
    has_inf: bool = False


@dataclass
class InputRow:
    mean: float | None
    variance: float | None
    minimum: float
    maximum: float
    rms: float | None

    @property
    def finite(self) -> bool:
        return math.isfinite(self.minimum) and math.isfinite(self.maximum)


@dataclass
class SampleLossStats:
    values: list[float | None]
    maximum: float | None
    median: float | None
    variance: float | None
    upper_quantiles: dict[str, JSONValue]
    high_loss_count: int
    high_loss_fraction: float
    suspicious_sample_ids: list[int]
    disagreements: list[bool] | None = None
    confidence: list[float] | None = None


@dataclass
class TrainingMetrics:
    """A snapshot of the loss, parameters, and activations for one step."""

    run_id: str
    step: int
    epoch: int
    loss: float
    parameters: dict[str, ParameterMetrics] = field(default_factory=dict)
    activations: dict[str, ActivationStats] = field(default_factory=dict)
    batch_id: int | str | None = None
    sample_ids: list[int] | None = None
    input_rows: list[InputRow] | None = None
    sample_losses: SampleLossStats | None = None
    learning_rates: list[float] | None = None
    input_roughness: list[float | None] | None = None
    target_labels: list[int | None] | None = None
    micro_batch_id: int | str | None = None
    optimizer_update_boundary: bool | None = None
    optimizer_updated: bool | None = None
    amp_skipped: bool | None = None
    amp_overflow_pending: bool | None = None
    accumulation_step: int | None = None
    optimizer_updates: int | None = None
    pre_clip_grad_norm: float | None = None
    post_clip_grad_norm: float | None = None
    monitoring_mode: str | None = None
    activation_details_sampled: bool | None = None
    relu_zero_fractions: dict[str, float] | None = None
    parameter_update_ratio: float | None = None
    global_grad_norm: float | None = None
    monitoring_tier: str | None = None

    @property
    def loss_is_finite(self) -> bool:
        return math.isfinite(self.loss)

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a payload that can be serialized with strict JSON encoding."""
        values = asdict(self)
        for name in ("global_grad_norm", "monitoring_tier"):
            if values[name] is None:
                del values[name]
        # Keep the original payload shape when no batch metadata was supplied.
        for name in (
            "batch_id", "sample_ids", "input_rows", "sample_losses", "learning_rates",
            "input_roughness", "target_labels", "micro_batch_id", "optimizer_update_boundary",
            "optimizer_updated", "amp_skipped", "amp_overflow_pending", "accumulation_step", "optimizer_updates",
            "pre_clip_grad_norm", "post_clip_grad_norm", "monitoring_mode", "activation_details_sampled",
            "relu_zero_fractions", "parameter_update_ratio",
        ):
            if values[name] is None:
                del values[name]
        payload = json_payload(values)
        payload["loss_is_finite"] = self.loss_is_finite
        return payload


@dataclass
class AnomalyReport:
    """One anomaly detected during a training step."""

    run_id: str
    step: int
    affected_target: str | None
    anomaly_type: str
    severity: Severity
    observed_value: float | None
    details: dict[str, JSONValue] | None = None

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a payload that can be serialized with strict JSON encoding."""
        return json_payload(asdict(self))


def json_payload(values: dict[str, JSONValue]) -> dict[str, JSONValue]:
    """Encode non-finite floats as null and record their kind by JSON Pointer."""
    non_finite_values: dict[str, JSONValue] = {}
    payload = _json_object(values, "", non_finite_values)
    payload["non_finite_values"] = non_finite_values
    return payload


def _json_object(
    values: dict[str, JSONValue], path: str, non_finite_values: dict[str, JSONValue]
) -> dict[str, JSONValue]:
    return {
        key: _json_value(value, f"{path}/{_pointer_segment(key)}", non_finite_values)
        for key, value in values.items()
    }


def _json_value(value: JSONValue, path: str, non_finite_values: dict[str, JSONValue]) -> JSONValue:
    if isinstance(value, torch.Tensor):
        return _json_value(value.detach().cpu().tolist(), path, non_finite_values)
    if isinstance(value, np.floating):
        return _json_value(float(value), path, non_finite_values)
    if isinstance(value, (np.ndarray, np.generic)):
        return _json_value(value.tolist(), path, non_finite_values)
    if isinstance(value, float) and not math.isfinite(value):
        non_finite_values[path] = str(value)
        return None
    if isinstance(value, dict):
        return _json_object(value, path, non_finite_values)
    if isinstance(value, (list, tuple)):
        return [
            _json_value(item, f"{path}/{index}", non_finite_values)
            for index, item in enumerate(value)
        ]
    return value


def _pointer_segment(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")
