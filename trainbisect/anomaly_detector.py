"""Detect anomalies in successive training metric snapshots."""

from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass
import math
from statistics import median

from .schemas import ActivationStats, AnomalyReport, JSONValue, ParameterMetrics, TrainingMetrics


_NON_FINITE_LABELS = {
    "nan": "NaN",
    "inf": "positive infinity",
    "-inf": "negative infinity",
    "infinity": "infinity (sign unavailable)",
}


@dataclass(frozen=True)
class DetectorConfig:
    """Thresholds for one detector. Norm thresholds use the monitor's L2 units."""

    window_size: int = 25
    min_history: int = 5
    loss_spike_sensitivity: float = 6.0
    gradient_explosion_threshold: float = 1000.0
    gradient_explosion_sensitivity: float = 8.0
    vanishing_gradient_threshold: float = 1e-8
    vanishing_gradient_persistence: int = 3
    epsilon: float = 1e-12
    suspicious_layer_sensitivity: float = 8.0

    def __post_init__(self) -> None:
        for name in ("window_size", "min_history", "vanishing_gradient_persistence"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_history > self.window_size:
            raise ValueError("min_history cannot exceed window_size")
        for name in (
            "loss_spike_sensitivity",
            "gradient_explosion_threshold",
            "gradient_explosion_sensitivity",
            "vanishing_gradient_threshold",
            "epsilon",
            "suspicious_layer_sensitivity",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.vanishing_gradient_threshold >= self.gradient_explosion_threshold:
            raise ValueError("vanishing_gradient_threshold must be below gradient_explosion_threshold")


@dataclass(frozen=True)
class _Baseline:
    median: float
    mad: float
    lower: float
    upper: float


class AnomalyDetector:
    """Evaluate one run in step order and return its reports for each step."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self._config = config if config is not None else DetectorConfig()
        self.reset()

    @property
    def config(self) -> DetectorConfig:
        return self._config

    def reset(self) -> None:
        """Clear rolling observations, gradient streaks, and the current run ID."""
        self._run_id: str | None = None
        self._last_step = 0
        self._history: dict[tuple[str | None, str], deque[float]] = {}
        self._low_gradients: dict[str, int] = {}

    def detect(self, metrics: TrainingMetrics) -> list[AnomalyReport]:
        """Evaluate a snapshot against earlier observations and advance detector state.

        Steps start at 1 and must increase within a run. Skipped steps break
        vanishing-gradient streaks. Call reset before supplying another run.
        """
        if self._run_id is not None and metrics.run_id != self._run_id:
            raise ValueError("Reset the detector before analyzing a different run")
        if metrics.step <= self._last_step:
            raise ValueError("Training steps must be positive and strictly increasing")

        previous_streaks = self._low_gradients if metrics.step == self._last_step + 1 else {}
        self._low_gradients = {}
        self._run_id = metrics.run_id
        self._last_step = metrics.step

        reports = list(self._loss_reports(metrics))
        for name, parameter in metrics.parameters.items():
            reports.extend(
                self._parameter_reports(metrics, name, parameter, previous_streaks.get(name, 0))
            )
        for name, activation in metrics.activations.items():
            reports.extend(self._activation_reports(metrics, name, activation))
        return reports

    def state_dict(self) -> dict:
        """Return an independent snapshot using the shared DetectorState protocol."""
        return {
            "version": 1,
            "config": asdict(self.config),
            "run_id": self._run_id,
            "last_step": self._last_step,
            "history": [
                {"target": target, "metric": metric, "values": list(values)}
                for (target, metric), values in self._history.items()
            ],
            "low_gradients": self._low_gradients.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore the configuration and observations from a detector snapshot."""
        if state.get("version") != 1:
            raise ValueError("Unsupported anomaly detector state version")
        config = DetectorConfig(**state["config"])
        history = {
            (entry["target"], entry["metric"]): deque(entry["values"], maxlen=config.window_size)
            for entry in state["history"]
        }
        low_gradients = dict(state["low_gradients"])
        run_id, last_step = state["run_id"], state["last_step"]
        self._config = config
        self._history = history
        self._low_gradients = low_gradients
        self._run_id = run_id
        self._last_step = last_step

    def _observe(
        self, target: str | None, metric: str, value: float, sensitivity: float
    ) -> _Baseline | None:
        key = (target, metric)
        if key not in self._history:
            self._history[key] = deque(maxlen=self.config.window_size)
        window = self._history[key]
        baseline = None
        if len(window) >= self.config.min_history:
            # Scale before taking differences so large finite values stay usable.
            unit = max(1.0, max(map(abs, window)))
            scaled = [sample / unit for sample in window]
            center = median(scaled)
            mad = median(abs(sample - center) for sample in scaled)
            spread = max(1.4826 * mad, 0.05 * abs(center), self.config.epsilon / unit)
            margin = sensitivity * spread
            baseline = _Baseline(
                center * unit, mad * unit, (center - margin) * unit, (center + margin) * unit
            )
        window.append(value)
        return baseline

    def _loss_reports(self, metrics: TrainingMetrics) -> Iterator[AnomalyReport]:
        value = metrics.loss
        if not math.isfinite(value):
            yield _non_finite_report(metrics, "loss", "loss", value)
            return
        baseline = self._observe(None, "loss", value, self.config.loss_spike_sensitivity)
        if baseline is not None and value > baseline.upper:
            yield _report(
                metrics, "loss_spike", "loss", value,
                "Loss rose above the upper limit estimated from recent loss values.",
                baseline=baseline, threshold=baseline.upper,
            )

    def _parameter_reports(
        self, metrics: TrainingMetrics, name: str, parameter: ParameterMetrics, previous_streak: int
    ) -> Iterator[AnomalyReport]:
        layer = name.rpartition(".")[0] or "<root>"
        for kind, norm, has_nan, has_inf in (
            ("weight", parameter.weight_norm, parameter.weight_has_nan, parameter.weight_has_inf),
            ("gradient", parameter.gradient_norm, parameter.gradient_has_nan, parameter.gradient_has_inf),
        ):
            metric = f"{kind}_norm"
            if has_nan or has_inf or (norm is not None and not math.isfinite(norm)):
                yield _non_finite_report(
                    metrics, kind, metric, norm, target=name, layer=layer,
                    has_nan=has_nan, has_inf=has_inf,
                )
            elif norm is not None:
                if kind == "weight":
                    yield from self._layer_reports(metrics, name, layer, metric, norm)
                else:
                    yield from self._gradient_reports(metrics, name, layer, norm, previous_streak)

    def _gradient_reports(
        self, metrics: TrainingMetrics, name: str, layer: str, value: float, previous_streak: int
    ) -> Iterator[AnomalyReport]:
        metric = "gradient_norm"
        config = self.config
        baseline = self._observe(name, metric, value, config.gradient_explosion_sensitivity)
        relative_threshold = None
        if baseline is not None and baseline.median > config.vanishing_gradient_threshold:
            relative_threshold = baseline.upper
        absolute_threshold = config.gradient_explosion_threshold
        explosion_threshold = (
            min(absolute_threshold, relative_threshold) if relative_threshold is not None else absolute_threshold
        )
        if value > explosion_threshold:
            yield _report(
                metrics, "exploding_gradient", metric, value,
                "The gradient norm exceeded an absolute or historical upper limit.",
                target=name, layer=layer, baseline=baseline, threshold=explosion_threshold,
                absolute_threshold=absolute_threshold, relative_threshold=relative_threshold,
            )

        if value <= config.vanishing_gradient_threshold:
            persistence = config.vanishing_gradient_persistence
            streak = min(previous_streak + 1, persistence)
            self._low_gradients[name] = streak
            if previous_streak < persistence and streak == persistence:
                yield _report(
                    metrics, "vanishing_gradient", metric, value,
                    f"The gradient norm stayed at or below the lower limit for {streak} consecutive steps.",
                    target=name, layer=layer, baseline=baseline, threshold=config.vanishing_gradient_threshold,
                    consecutive_steps=streak,
                )

    def _activation_reports(
        self, metrics: TrainingMetrics, name: str, activation: ActivationStats
    ) -> Iterator[AnomalyReport]:
        values = {
            "activation_mean": activation.mean,
            "activation_std": activation.std,
            "activation_minimum": activation.minimum,
            "activation_maximum": activation.maximum,
        }
        invalid = {
            metric: value for metric, value in values.items()
            if value is not None and not math.isfinite(value)
        }
        has_nan = activation.has_nan and not any(map(math.isnan, invalid.values()))
        has_inf = activation.has_inf and not any(map(math.isinf, invalid.values()))
        # The monitor summarizes finite elements separately from the flags.
        if has_nan or has_inf:
            yield _non_finite_report(
                metrics, "activation", "activation", None, target=name, layer=name,
                has_nan=has_nan, has_inf=has_inf, activation_statistics=values,
            )
        for metric, value in invalid.items():
            yield _non_finite_report(metrics, "activation", metric, value, target=name, layer=name)
        if activation.has_nan or activation.has_inf or invalid:
            return
        for metric, value in values.items():
            if value is not None:
                yield from self._layer_reports(metrics, name, name, metric, value)

    def _layer_reports(
        self, metrics: TrainingMetrics, target: str, layer: str, metric: str, value: float
    ) -> Iterator[AnomalyReport]:
        baseline = self._observe(target, metric, value, self.config.suspicious_layer_sensitivity)
        if baseline is not None and (value < baseline.lower or value > baseline.upper):
            threshold = baseline.lower if value < baseline.lower else baseline.upper
            yield _report(
                metrics, "suspicious_layer", metric, value,
                "This layer's statistic moved outside its recent range and may warrant investigation.",
                target=target, layer=layer, baseline=baseline, threshold=threshold,
            )


def _report(
    metrics: TrainingMetrics, anomaly_type: str, metric: str, value: float | None, explanation: str,
    *, target: str | None = None, layer: str | None = None, baseline: _Baseline | None = None,
    threshold: float | None = None, critical: bool = False, **diagnostics: JSONValue,
) -> AnomalyReport:
    details: dict[str, JSONValue] = {
        "metric_name": metric,
        "layer_name": layer,
        "expected_baseline": baseline.median if baseline is not None else None,
        "detection_threshold": threshold,
        "explanation": explanation,
        **diagnostics,
    }
    if baseline is not None:
        details["mad"] = baseline.mad
    return AnomalyReport(
        run_id=metrics.run_id, step=metrics.step, affected_target=target, anomaly_type=anomaly_type,
        severity="critical" if critical else "warning", observed_value=value, details=details,
    )


def _non_finite_report(
    metrics: TrainingMetrics, kind: str, metric: str, value: float | None,
    *, target: str | None = None, layer: str | None = None, has_nan: bool = False,
    has_inf: bool = False, **diagnostics: JSONValue,
) -> AnomalyReport:
    kinds = []
    if has_nan or (value is not None and math.isnan(value)):
        kinds.append("nan")
    if value is not None and math.isinf(value):
        kinds.append(str(value))
    elif has_inf:
        kinds.append("infinity")
    description = ", ".join(_NON_FINITE_LABELS[item] for item in kinds)
    return _report(
        metrics, f"non_finite_{kind}", metric, value, f"Detected {description} in {metric}.",
        target=target, layer=layer, critical=True, non_finite_kinds=kinds, **diagnostics,
    )
