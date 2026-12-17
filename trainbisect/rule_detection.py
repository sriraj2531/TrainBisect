"""Replayable, sampled rules for V6 and the rule component of V7."""

from collections import deque
from dataclasses import dataclass
import math

from .schemas import AnomalyReport, TrainingMetrics


HEURISTIC_RULES = frozenset({
    "exploding_gradient", "vanishing_gradient", "dying_relu", "training_stagnation",
    "oscillating_loss", "abnormal_input", "incorrect_activation", "incorrect_loss",
    "abnormal_parameter_update",
})


@dataclass(frozen=True)
class TaskContract:
    """Explicit metadata for a caller's task, output and loss conventions."""

    output_activation: str | None = None
    loss_function: str | None = None
    allowed_activations: tuple[str, ...] = ()
    allowed_losses: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("allowed_activations", "allowed_losses"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError(f"{name} must contain nonempty strings")
            object.__setattr__(self, name, tuple(values))
        for name in ("output_activation", "loss_function"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string")

    def results(self) -> dict[str, str]:
        return {
            rule: ("indeterminate" if actual is None or not allowed else
                   "valid" if actual in allowed else "mismatch")
            for rule, actual, allowed in (
                ("incorrect_activation", self.output_activation, self.allowed_activations),
                ("incorrect_loss", self.loss_function, self.allowed_losses),
            )
        }


@dataclass(frozen=True)
class RuleConfig:
    warmup_steps: int = 5
    monitoring_interval: int = 1
    warning_persistence: int = 2
    critical_persistence: int = 3
    critical_rules: tuple[str, ...] = ()
    exploding_gradient: float = 1000.0
    vanishing_gradient: float = 1e-8
    relu_zero_fraction: float = 0.99
    loss_window: int = 12
    stagnation_loss_floor: float = 0.5
    stagnation_relative_range: float = 0.01
    oscillation_relative_range: float = 0.5
    oscillation_turn_fraction: float = 0.75
    input_range: tuple[float, float] | None = None
    max_update_ratio: float | None = None
    task: TaskContract | None = None

    def __post_init__(self) -> None:
        for name, minimum in (("warmup_steps", 0), ("monitoring_interval", 1),
                              ("warning_persistence", 1), ("critical_persistence", 1), ("loss_window", 3)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")
        if self.critical_persistence < self.warning_persistence:
            raise ValueError("critical_persistence cannot be below warning_persistence")
        if not isinstance(self.critical_rules, (list, tuple)) or any(
            not isinstance(name, str) or name not in HEURISTIC_RULES for name in self.critical_rules
        ):
            raise ValueError("critical_rules must contain supported heuristic rule names")
        object.__setattr__(self, "critical_rules", tuple(self.critical_rules))
        for name in ("exploding_gradient", "vanishing_gradient", "relu_zero_fraction", "stagnation_loss_floor",
                     "stagnation_relative_range", "oscillation_relative_range", "oscillation_turn_fraction",
                     "max_update_ratio"):
            value = getattr(self, name)
            if name == "max_update_ratio" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.vanishing_gradient >= self.exploding_gradient:
            raise ValueError("Gradient thresholds must be ordered")
        if max(self.relu_zero_fraction, self.oscillation_turn_fraction) > 1:
            raise ValueError("Fractions must be at most one")
        if self.input_range is not None:
            bounds = self.input_range
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1]):
                raise ValueError("input_range must contain two increasing finite numbers")
            object.__setattr__(self, "input_range", tuple(bounds))
        if isinstance(self.task, dict):
            object.__setattr__(self, "task", TaskContract(**self.task))
        elif self.task is not None and not isinstance(self.task, TaskContract):
            raise TypeError("task must be a TaskContract")


class RuleDetector:
    """Evaluate scalar observations without retaining or changing training tensors."""

    def __init__(self, config: RuleConfig) -> None:
        self.config = config
        self.losses = deque(maxlen=config.loss_window)
        self.streaks = {}
        self.last_step = 0

    def state_dict(self) -> dict:
        return {"losses": list(self.losses), "streaks": [(*key, count) for key, count in self.streaks.items()],
                "last_step": self.last_step}

    def load_state_dict(self, state: dict) -> None:
        self.losses = deque(state["losses"], maxlen=self.config.loss_window)
        self.streaks = {(rule, target): count for rule, target, count in state["streaks"]}
        self.last_step = state["last_step"]

    def detect(self, metrics: TrainingMetrics, *, sampled: bool | None = None, version: str = "v6") -> list[AnomalyReport]:
        config = self.config
        if metrics.step <= self.last_step:
            raise ValueError("Training steps must be positive and strictly increasing")
        if sampled is None:
            sampled = metrics.step == 1 or metrics.step % config.monitoring_interval == 0
        if metrics.step != self.last_step + 1:
            self.streaks.clear()
            self.losses.clear()
        self.last_step = metrics.step
        reports = []
        current = {}
        heuristics = sampled and metrics.step > config.warmup_steps

        def emit(rule, target, value, explanation, *, critical=False, anomaly=None, **evidence):
            parameter_rule = "gradient" in rule or rule == "non_finite_weight"
            layer = target.rpartition(".")[0] or "<root>" if parameter_rule else target if rule in {
                "dying_relu", "non_finite_activation",
            } else None
            reports.append(AnomalyReport(
                metrics.run_id, metrics.step, target, anomaly or rule, "critical" if critical else "warning", value,
                {"rule_id": rule, "detector_version": version, "monitoring_mode": metrics.monitoring_mode or "normal",
                 "explanation": explanation, "layer_name": layer, **evidence},
            ))

        def observe(rule, target, value, threshold, explanation, **evidence):
            key = (rule, target)
            count = min(self.streaks.get(key, 0) + 1, config.critical_persistence)
            current[key] = count
            if count >= config.warning_persistence:
                emit(rule, target, value, explanation,
                     critical=rule in config.critical_rules and count >= config.critical_persistence,
                     threshold=threshold, consecutive_observations=count, **evidence)

        if not metrics.loss_is_finite:
            kind = "nan_loss" if math.isnan(metrics.loss) else "infinite_loss"
            emit(kind, "loss", metrics.loss, "The loss is non-finite.", critical=True, anomaly="non_finite_loss")
            self.losses.clear()
        if heuristics and metrics.loss_is_finite:
            self.losses.append(metrics.loss)
        for name, row in metrics.parameters.items():
            weight = row.weight_norm
            gradient = row.gradient_norm
            if row.weight_has_nan or row.weight_has_inf or not math.isfinite(weight):
                emit("non_finite_weight", name, weight, "The parameter has a non-finite value or norm.", critical=True)
            if metrics.amp_skipped or metrics.amp_overflow_pending:
                continue
            if row.gradient_has_nan or row.gradient_has_inf or (gradient is not None and not math.isfinite(gradient)):
                emit("non_finite_gradient", name, gradient, "The gradient has a non-finite value or norm.", critical=True)
            elif heuristics and gradient is not None:
                if gradient > config.exploding_gradient:
                    observe("exploding_gradient", name, gradient, config.exploding_gradient,
                            "The gradient norm repeatedly exceeded its upper limit.")
                if gradient <= config.vanishing_gradient:
                    observe("vanishing_gradient", name, gradient, config.vanishing_gradient,
                            "The gradient norm repeatedly stayed at or below its lower limit.")
        for name, activation in metrics.activations.items():
            if activation.has_nan or activation.has_inf:
                emit("non_finite_activation", name, None, "The activation contains NaN or infinity.", critical=True)
        invalid_inputs = [index for index, row in enumerate(metrics.input_rows or ()) if not row.finite]
        if invalid_inputs:
            ids = metrics.sample_ids or ()
            emit("non_finite_input", "input", None, "The input batch contains non-finite values.", critical=True,
                 affected_rows=invalid_inputs, sample_ids=[ids[index] for index in invalid_inputs if index < len(ids)])
        if not heuristics:
            return reports

        for name, value in (metrics.relu_zero_fractions or {}).items():
            if value >= config.relu_zero_fraction:
                observe("dying_relu", name, value, config.relu_zero_fraction,
                        "A ReLU repeatedly outputs mostly zeros across observed batches.")
        if len(self.losses) == config.loss_window:
            unit = max(max(map(abs, self.losses)), 1e-12)
            scaled = [loss / unit for loss in self.losses]
            relative_range = max(scaled) - min(scaled)
            if min(self.losses) >= config.stagnation_loss_floor and relative_range <= config.stagnation_relative_range:
                observe("training_stagnation", "loss", relative_range, config.stagnation_relative_range,
                        "Loss stayed within a narrow range above the configured floor.", window=config.loss_window)
            directions = [next_value - value for value, next_value in zip(scaled, scaled[1:])]
            turns = sum(before * after < 0 for before, after in zip(directions, directions[1:]))
            fraction = turns / (len(scaled) - 2)
            if relative_range >= config.oscillation_relative_range and fraction >= config.oscillation_turn_fraction:
                observe("oscillating_loss", "loss", fraction, config.oscillation_turn_fraction,
                        "Large loss changes repeatedly reversed direction.", relative_range=relative_range)
        if config.input_range is not None:
            low, high = config.input_range
            outside = [index for index, row in enumerate(metrics.input_rows or ())
                       if row.finite and (row.minimum < low or row.maximum > high)]
            if outside:
                observe("abnormal_input", "input", len(outside), None,
                        "Observed input values repeatedly violated the declared range.",
                        allowed_range=config.input_range, affected_rows=outside)
        if config.task is not None:
            for rule, result in config.task.results().items():
                if result == "mismatch":
                    activation = rule == "incorrect_activation"
                    observe(rule, "configuration", None, None, "The declared configuration violates the task contract.",
                            actual=config.task.output_activation if activation else config.task.loss_function,
                            allowed=config.task.allowed_activations if activation else config.task.allowed_losses)
        ratio = metrics.parameter_update_ratio
        if config.max_update_ratio is not None and ratio is not None and ratio > config.max_update_ratio:
            observe("abnormal_parameter_update", "optimizer", ratio, config.max_update_ratio,
                    "The observed relative parameter update repeatedly exceeded its limit.")
        self.streaks = current
        return reports
