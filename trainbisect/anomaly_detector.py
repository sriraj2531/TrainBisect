"""Detect anomalies in successive training metric snapshots."""

from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
import math
from statistics import median

from .adaptive import AdaptiveConfig, V3RefinementConfig
from .adaptive_detection import AdaptiveSignals
from .calibration import Calibration, CalibrationConfig
from .monitoring import HybridMonitoringConfig, MonitoringConfig, MonitoringSchedule
from .provenance import ProvenanceSignals
from .rule_detection import RuleConfig, RuleDetector, TaskContract
from .schemas import ActivationStats, AnomalyReport, JSONValue, ParameterMetrics, TrainingMetrics


DETECTOR_MODES = ("v1", "v2", "v3", "v5", "v6", "v7")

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
    stagnation_window: int | None = None
    stagnation_relative_range: float = 0.01
    stagnation_loss_floor: float = 0.1
    mode: str = "v1"
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)
    monitoring: MonitoringConfig | None = None
    v3_calibration: CalibrationConfig | None = None
    rules: RuleConfig | None = None
    hybrid_monitoring: HybridMonitoringConfig | None = None
    v3_refinement: V3RefinementConfig | None = None

    def __post_init__(self) -> None:
        if self.mode not in DETECTOR_MODES:
            raise ValueError(f"Detector mode must be one of {', '.join(DETECTOR_MODES)}")
        for name, config_type in (("monitoring", MonitoringConfig), ("v3_calibration", CalibrationConfig),
                                  ("rules", RuleConfig), ("hybrid_monitoring", HybridMonitoringConfig),
                                  ("v3_refinement", V3RefinementConfig)):
            value = getattr(self, name)
            if isinstance(value, dict):
                object.__setattr__(self, name, config_type(**value))
            elif value is not None and not isinstance(value, config_type):
                raise TypeError(f"{name} must be a {config_type.__name__}")
        if self.v3_calibration is not None and self.mode != "v3":
            raise ValueError("v3_calibration requires detector mode v3")
        if self.v3_refinement is not None and self.mode != "v3":
            raise ValueError("v3_refinement requires detector mode v3")
        if self.monitoring and self.monitoring.tiered and self.mode != "v3":
            raise ValueError("Tiered monitoring requires detector mode v3")
        if self.mode in {"v6", "v7"}:
            if self.rules is None:
                object.__setattr__(self, "rules", RuleConfig(monitoring_interval=4 if self.mode == "v7" else 1))
            if self.monitoring is None:
                object.__setattr__(self, "monitoring", MonitoringConfig(mode="lightweight"))
        elif self.rules is not None:
            raise ValueError("rules require detector mode v6 or v7")
        if self.mode == "v7" and self.hybrid_monitoring is None:
            object.__setattr__(self, "hybrid_monitoring", HybridMonitoringConfig())
        elif self.mode != "v7" and self.hybrid_monitoring is not None:
            raise ValueError("hybrid_monitoring requires detector mode v7")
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
            "stagnation_relative_range",
            "stagnation_loss_floor",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.vanishing_gradient_threshold >= self.gradient_explosion_threshold:
            raise ValueError("vanishing_gradient_threshold must be below gradient_explosion_threshold")
        if self.stagnation_window is not None and (
            type(self.stagnation_window) is not int or self.stagnation_window < 3
        ):
            raise ValueError("stagnation_window must be an integer of at least 3")

    def to_dict(self) -> dict:
        values = asdict(self)
        for name in ("monitoring", "v3_calibration", "rules", "hybrid_monitoring", "v3_refinement"):
            if values[name] is None:
                del values[name]
        for name in ("batch_activation_checks", "tiered"):
            if "monitoring" in values and not values["monitoring"][name]:
                del values["monitoring"][name]
        if "v3_refinement" in values:
            refine = values["v3_refinement"]
            defaults = V3RefinementConfig()
            for name in ("collapse_loss_floor", "transient_collapse_ratio", "warning_confirmation_steps", "warning_cooldown"):
                if refine[name] == getattr(defaults, name):
                    del refine[name]
        return values

    @property
    def monitors_stable_targets(self) -> bool:
        return bool(self.adaptive.target_history_size and (self.mode == "v5" or self.v3_refinement is not None))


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
        self._stagnation_losses: deque[float] = deque(maxlen=self.config.stagnation_window or 0)
        self._stagnating = False
        self._adaptive = self._make_adaptive()
        self._provenance = self._make_provenance()
        self._rules = RuleDetector(self.config.rules) if self.config.rules is not None else None
        self._intensive_until = 0
        self._last_stat_step = 0
        self._monitoring_schedule = MonitoringSchedule()
        self.suspicious_signals: tuple[str, ...] = ()
        self._warning_streaks: dict[str, int] = {}
        self._last_warnings: dict[str, int] = {}
        calibration = self.config.v3_calibration
        self._calibration = Calibration(calibration) if calibration is not None else None

    def _make_adaptive(self) -> AdaptiveSignals | None:
        config = self.config
        if config.mode in {"v2", "v3", "v5", "v7"}:
            return AdaptiveSignals(config.adaptive, config.epsilon, config.v3_refinement)
        return None

    def _make_provenance(self) -> ProvenanceSignals | None:
        config = self.config
        if config.mode == "v5" or config.monitors_stable_targets:
            return ProvenanceSignals(config.adaptive, config.epsilon)
        return None

    def monitoring_collection(self, step: int) -> tuple[str | None, bool]:
        if self._rules is not None:
            mode = self._rule_mode(step)
            return mode, mode == "investigation" or self.config.monitoring.mode in {"full", "investigation"}
        config = self.config.monitoring
        if config is None or (config.mode == "full" and not config.tiered):
            return None, True
        return self._monitoring_schedule.collection(config, step)

    def _rule_mode(self, step: int) -> str:
        hybrid = self.config.hybrid_monitoring
        if hybrid and hybrid.adaptive and self._intensive_until:
            if step <= self._intensive_until:
                return "investigation"
            if step <= self._intensive_until + hybrid.recovery_steps:
                return "recovery"
        return "normal"

    def rule_sample_due(self, step: int) -> bool:
        if self._rules is None:
            return False
        interval = self.config.rules.monitoring_interval
        return self._sample_due(step, interval)

    def statistics_due(self, step: int) -> bool:
        hybrid = self.config.hybrid_monitoring
        return hybrid is not None and self._sample_due(step, hybrid.statistics_interval)

    def _sample_due(self, step: int, interval: int) -> bool:
        mode = self._rule_mode(step)
        if mode == "recovery":
            interval = max(1, interval // 2)
        return step == 1 or step % interval == 0 or mode == "investigation"

    def configuration_checks(self) -> dict[str, str]:
        if self._rules is None:
            return {}
        return (self.config.rules.task or TaskContract()).results()

    def detect(self, metrics: TrainingMetrics) -> list[AnomalyReport]:
        """Evaluate a snapshot against earlier observations and advance detector state.

        Steps start at 1 and must increase within a run. Skipped steps break
        vanishing-gradient streaks. Call reset before supplying another run.
        """
        if self._run_id is not None and metrics.run_id != self._run_id:
            raise ValueError("Reset the detector before analyzing a different run")
        if metrics.step <= self._last_step:
            raise ValueError("Training steps must be positive and strictly increasing")

        consecutive = metrics.step == self._last_step + 1
        self.suspicious_signals = ()
        if self._rules is not None:
            return self._detect_rules(metrics, consecutive)
        previous_streaks = self._low_gradients if consecutive else {}
        if not consecutive or not metrics.loss_is_finite:
            self._stagnation_losses.clear()
            self._stagnating = False
        self._low_gradients = {}
        self._run_id = metrics.run_id
        self._last_step = metrics.step

        if self._adaptive is None:
            reports = list(self._loss_reports(metrics))
        else:
            reports = [] if metrics.loss_is_finite else [_non_finite_report(metrics, "loss", "loss", metrics.loss)]
        stagnation = self._stagnation_report(metrics)
        if stagnation is not None:
            reports.append(stagnation)
        for name, parameter in metrics.parameters.items():
            reports.extend(
                self._parameter_reports(metrics, name, parameter, previous_streaks.get(name, 0))
            )
        for name, activation in metrics.activations.items():
            reports.extend(self._activation_reports(metrics, name, activation))
        provenance = self._provenance
        if provenance is not None:
            reports.extend(provenance.detect(metrics))
        if self._adaptive is not None:
            reports.extend(self._adaptive.detect(
                metrics, hybrid=self.config.mode in {"v3", "v5"},
                hard_failure=any(report.severity == "critical" for report in reports), consecutive=consecutive,
                use_pre_clip_norm=self._calibration is not None or self.config.v3_refinement is not None,
            ))
        if provenance is not None and not any(report.severity == "critical" for report in reports):
            provenance.update(metrics)
        config = self.config.monitoring
        if config is not None and config.mode == "adaptive":
            critical = any(report.severity == "critical" for report in reports)
            self._monitoring_schedule.observe(config, metrics.step, bool(reports), critical)
        if self._calibration is not None:
            reports = self._calibration.apply(metrics, reports)
        refinement = self.config.v3_refinement
        if refinement is not None or (config is not None and config.tiered):
            self.suspicious_signals = tuple(sorted({r.anomaly_type for r in reports if r.severity == "warning"}))
        if refinement is not None and (refinement.warning_confirmation_steps > 1 or refinement.warning_cooldown):
            reports = self._confirmed_warnings(reports, metrics.step, consecutive, refinement)
        return reports

    def _confirmed_warnings(self, reports, step, consecutive, config):
        advisory = {"adaptive_loss_spike", "adaptive_gradient_shift", "learning_rate_shift",
                    "suspicious_samples", "sample_loss_outlier"}
        present = advisory.intersection(self.suspicious_signals)
        previous = self._warning_streaks if consecutive else {}
        self._warning_streaks = {name: min(previous.get(name, 0) + 1, config.warning_confirmation_steps)
                                 for name in present}
        allowed = {name for name, count in self._warning_streaks.items()
                   if count >= config.warning_confirmation_steps
                   and step - self._last_warnings.get(name, -config.warning_cooldown) > config.warning_cooldown}
        self._last_warnings.update({name: step for name in allowed})
        return [report for report in reports if report.severity != "warning"
                or report.anomaly_type not in advisory or report.anomaly_type in allowed]

    def _detect_rules(self, metrics: TrainingMetrics, consecutive: bool) -> list[AnomalyReport]:
        step = metrics.step
        if not consecutive:
            self._last_stat_step = self._intensive_until = 0
        self._run_id, self._last_step = metrics.run_id, step
        mode = self._rule_mode(step)
        reports = self._rules.detect(metrics, sampled=self.rule_sample_due(step), version=self.config.mode)
        hybrid = self.config.hybrid_monitoring
        if hybrid is None:
            return reports
        evaluate = self.statistics_due(step) and step > self.config.rules.warmup_steps
        statistical = self._adaptive.detect(
            metrics, hybrid=True, consecutive=bool(self._last_stat_step), evaluate=evaluate,
            hard_failure=any(report.severity == "critical" for report in reports), use_pre_clip_norm=True,
        )
        if evaluate:
            self._last_stat_step = step
        existing = {report.anomaly_type for report in reports}
        for report in statistical:
            if report.anomaly_type in existing:
                continue
            report.details.update(detector_version="v7", monitoring_mode=mode, rule_id=report.anomaly_type)
            reports.append(report)
        if hybrid.adaptive and any(report.severity == "warning" for report in reports):
            self._intensive_until = step + hybrid.cooldown_steps
        return reports

    def state_dict(self) -> dict:
        """Return an independent snapshot using the shared DetectorState protocol."""
        state = {
            "version": 1,
            "config": self.config.to_dict(),
            "run_id": self._run_id,
            "last_step": self._last_step,
            "history": [
                {"target": target, "metric": metric, "values": list(values)}
                for (target, metric), values in self._history.items()
            ],
            "low_gradients": self._low_gradients.copy(),
            "stagnation_losses": list(self._stagnation_losses),
            "stagnating": self._stagnating,
        }
        if self._adaptive is not None:
            state["adaptive"] = self._adaptive.state_dict()
        if self._provenance is not None:
            state["provenance"] = self._provenance.state_dict()
        if self.config.monitoring and self.config.monitoring.mode == "adaptive":
            state["monitoring_schedule"] = asdict(self._monitoring_schedule)
        if self._warning_streaks or self._last_warnings:
            state["warning_confirmation"] = {"streaks": self._warning_streaks.copy(), "last": self._last_warnings.copy()}
        if self._calibration is not None:
            state["v3_calibration"] = self._calibration.state_dict()
        if self._rules is not None:
            state["rules"] = self._rules.state_dict()
            state["hybrid_schedule"] = {"intensive_until": self._intensive_until, "last_stat_step": self._last_stat_step}
        return state

    def load_state_dict(self, state: dict) -> None:
        """Restore the configuration and observations from a detector snapshot."""
        if state.get("version") != 1:
            raise ValueError("Unsupported anomaly detector state version")
        values = dict(state["config"])
        if "adaptive" in values:
            values["adaptive"] = AdaptiveConfig(**values["adaptive"])
        config = DetectorConfig(**values)
        history = {
            (entry["target"], entry["metric"]): deque(entry["values"], maxlen=config.window_size)
            for entry in state["history"]
        }
        low_gradients = dict(state["low_gradients"])
        run_id, last_step = state["run_id"], state["last_step"]
        self._config = config
        self._history = history
        self._low_gradients = low_gradients
        self._stagnation_losses = deque(state.get("stagnation_losses", ()), maxlen=config.stagnation_window or 0)
        self._stagnating = state.get("stagnating", False)
        self._run_id = run_id
        self._last_step = last_step
        self._adaptive = self._make_adaptive()
        if self._adaptive is not None:
            self._adaptive.load_state_dict(state["adaptive"])
        self._provenance = self._make_provenance()
        if self._provenance is not None:
            self._provenance.load_state_dict(state["provenance"])
        self._monitoring_schedule = MonitoringSchedule(**state.get("monitoring_schedule", {}))
        self.suspicious_signals = ()
        warnings = state.get("warning_confirmation", {})
        self._warning_streaks = warnings.get("streaks", {}).copy()
        self._last_warnings = warnings.get("last", {}).copy()
        self._calibration = Calibration(config.v3_calibration) if config.v3_calibration is not None else None
        if self._calibration is not None and "v3_calibration" in state:
            self._calibration.load_state_dict(state["v3_calibration"])
        self._rules = RuleDetector(config.rules) if config.rules is not None else None
        if self._rules is not None:
            self._rules.load_state_dict(state["rules"])
        schedule = state.get("hybrid_schedule", {})
        self._intensive_until = schedule.get("intensive_until", 0)
        self._last_stat_step = schedule.get("last_stat_step", 0)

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

    def _stagnation_report(self, metrics: TrainingMetrics) -> AnomalyReport | None:
        window = self.config.stagnation_window
        if window is None or not metrics.loss_is_finite:
            return None
        self._stagnation_losses.append(metrics.loss)
        if len(self._stagnation_losses) < window:
            return None
        unit = max(1.0, max(map(abs, self._stagnation_losses)))
        values = [loss / unit for loss in self._stagnation_losses]
        middle = median(values)
        scale = max(abs(middle), self.config.epsilon / unit, math.ulp(0.0))
        loss_range = (max(values) - min(values)) / scale
        previously_stagnating = self._stagnating
        self._stagnating = (
            middle * unit >= self.config.stagnation_loss_floor
            and loss_range <= self.config.stagnation_relative_range
        )
        if self._stagnating and not previously_stagnating:
            return _report(
                metrics, "training_stagnation", "loss", metrics.loss,
                f"Loss stayed nearly flat for {window} consecutive steps above the configured loss floor.",
                threshold=self.config.stagnation_relative_range,
                median_loss=middle * unit, relative_range=loss_range, window=window,
            )
        return None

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
                    if self._adaptive is None:
                        yield from self._layer_reports(metrics, name, layer, metric, norm)
                else:
                    yield from self._gradient_reports(metrics, name, layer, norm, previous_streak)

    def _gradient_reports(
        self, metrics: TrainingMetrics, name: str, layer: str, value: float, previous_streak: int
    ) -> Iterator[AnomalyReport]:
        metric = "gradient_norm"
        config = self.config
        baseline = (
            self._observe(name, metric, value, config.gradient_explosion_sensitivity)
            if self._adaptive is None else None
        )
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
                critical=self._adaptive is not None,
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
        if activation.has_nan or activation.has_inf or invalid or self._adaptive is not None:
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
