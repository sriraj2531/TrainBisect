"""Data exchanged by the training monitor, detector, and replay integration."""

from dataclasses import asdict, dataclass, field
import math
from typing import Literal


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
class TrainingMetrics:
    """A snapshot of the loss, parameters, and activations for one step."""

    step: int
    epoch: int
    loss: float
    parameters: dict[str, ParameterMetrics] = field(default_factory=dict)
    activations: dict[str, ActivationStats] = field(default_factory=dict)

    @property
    def loss_is_finite(self) -> bool:
        return math.isfinite(self.loss)

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a payload that can be serialized with strict JSON encoding."""
        payload = _json_object(asdict(self))
        payload["loss_is_finite"] = self.loss_is_finite
        return payload


@dataclass
class AnomalyReport:
    """One anomaly detected during a training step."""

    step: int
    affected_target: str | None
    anomaly_type: str
    severity: Severity
    observed_value: float | None
    details: dict[str, JSONValue] | None = None

    def to_dict(self) -> dict[str, JSONValue]:
        """Return a payload that can be serialized with strict JSON encoding."""
        return _json_object(asdict(self))


def _json_object(values: dict[str, JSONValue]) -> dict[str, JSONValue]:
    return {key: _json_value(value) for key, value in values.items()}


def _json_value(value: JSONValue) -> JSONValue:
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return _json_object(value)
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    return value
