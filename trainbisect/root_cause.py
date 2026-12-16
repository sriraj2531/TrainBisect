"""Rank samples and surface layer evidence for a recorded training batch."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
import math
from operator import index
from statistics import median

from torch import Tensor, nn

from .anomaly_detector import DetectorConfig
from .diagnosis import rank_causes
from .replay import FailurePolicy, ReplayBatch, is_failure
from .report import LayerEvidence, RootCauseReport, SampleEvidence
from .sample_attribution import AnalysisUnavailable, GradientReading, measure_samples
from .schemas import AnomalyReport, JSONValue, TrainingMetrics


@dataclass(frozen=True)
class RootCauseConfig:
    min_samples: int = 3
    sensitivity: float = 3.5
    epsilon: float = 1e-12
    small_gradient_ratio: float = 0.1
    max_gradient_samples: int | None = 32
    use_vectorized_gradients: bool = True

    def __post_init__(self) -> None:
        if type(self.min_samples) is not int or self.min_samples < 2:
            raise ValueError("min_samples must be an integer of at least 2")
        if not all(math.isfinite(value) and value > 0 for value in (self.sensitivity, self.epsilon)):
            raise ValueError("sensitivity and epsilon must be positive and finite")
        if not 0 < self.small_gradient_ratio < 1:
            raise ValueError("small_gradient_ratio must be between zero and one")
        if self.max_gradient_samples is not None and (
            type(self.max_gradient_samples) is not int or self.max_gradient_samples < 1
        ):
            raise ValueError("max_gradient_samples must be positive, or None")
        if type(self.use_vectorized_gradients) is not bool:
            raise ValueError("use_vectorized_gradients must be a boolean")


def combine_gradient_norms(norms: Iterable[float | None]) -> float | None:
    """Combine per-parameter Euclidean norms and preserve non-finite readings."""
    available = [norm for norm in norms if norm is not None]
    if not available:
        return None
    if any(math.isnan(norm) for norm in available):
        return math.nan
    return math.hypot(*available)


@dataclass(frozen=True)
class _Distribution:
    center: float
    mad: float
    scale: float
    unit: float

    def deviation(self, value: float) -> float:
        return (value / self.unit - self.center) / self.scale

    def to_dict(self) -> dict[str, JSONValue]:
        return {"median": self.center * self.unit, "mad": self.mad * self.unit}


@dataclass
class _LayerFindings:
    batch_norms: list[float | None] = field(default_factory=list)
    has_nan: bool = False
    has_inf: bool = False
    exploding: bool = False
    vanishing: bool = False
    batch_non_finite: bool = False
    sample_evidence: list[dict[str, JSONValue]] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


class RootCauseAnalyzer:
    """Investigate CPU snapshots without changing the training model or its gradients."""

    def __init__(self, config: RootCauseConfig | None = None) -> None:
        self.config = config if config is not None else RootCauseConfig()

    def analyze(
        self,
        model: nn.Module,
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        batch: ReplayBatch,
        *,
        metrics: TrainingMetrics | None = None,
        anomalies: Iterable[AnomalyReport] = (),
        detector_config: DetectorConfig | None = None,
        failure_policy: FailurePolicy = is_failure,
        can_continue: Callable[[], bool] | None = None,
    ) -> RootCauseReport:
        """Use the original batch losses and measure per-row gradient evidence."""
        detector_config = detector_config if detector_config is not None else DetectorConfig()
        anomalies = list(anomalies)
        primary = next((anomaly for anomaly in anomalies if failure_policy(anomaly)), None)
        if primary is None and anomalies:
            primary = anomalies[0]
        loss_focus = primary is not None and "loss" in primary.anomaly_type
        gradient_focus = primary is not None and "gradient" in primary.anomaly_type
        detector_evidence = [
            anomaly.details for anomaly in anomalies if failure_policy(anomaly)
            and anomaly.details is not None and "potential_fault_category" in anomaly.details
        ]
        evidence_ids = {
            sample_id for details in detector_evidence for sample_id in details.get("sample_ids", [])
        }

        if batch.inputs.ndim == 0 or batch.targets.ndim == 0:
            raise AnalysisUnavailable("Inputs and targets must have a leading batch dimension")
        if batch.sample_ids is None:
            raise AnalysisUnavailable("Stable sample identifiers were not supplied.")
        if len(batch.inputs) != len(batch.targets) or len(batch.inputs) != len(batch.sample_ids):
            raise AnalysisUnavailable("Inputs, targets, and sample IDs must have the same length")
        try:
            sample_ids = tuple(index(value) for value in batch.sample_ids)
        except TypeError as error:
            raise AnalysisUnavailable("Sample IDs must be integers") from error
        def select_rows(losses: list[float]) -> list[int]:
            limit = self.config.max_gradient_samples
            if (
                limit is None or len(losses) <= limit or not loss_focus
                or any("gradient" in anomaly.anomaly_type and failure_policy(anomaly) for anomaly in anomalies)
            ):
                return list(range(len(losses)))
            distribution = self._distribution(losses)
            if not any(self._score(value, distribution, "Loss")[0] > 0 for value in losses):
                return list(range(len(losses)))
            return sorted(range(len(losses)), key=lambda row: (
                sample_ids[row] not in evidence_ids, -losses[row], row,
            ))[:limit]

        readings = measure_samples(
            model, loss_fn, batch, select_rows, can_continue or (lambda: True),
            use_vectorized_gradients=self.config.use_vectorized_gradients,
        )
        losses, gradients = readings.losses, readings.gradients
        norms = [combine_gradient_norms(value[0] for value in row.values()) for row in gradients]
        loss_distribution = self._distribution(losses)
        # A high-loss shortlist does not represent the batch gradient distribution.
        gradient_distribution = self._distribution(norms) if len(readings.measured_rows) == len(sample_ids) else None
        ranked = []
        for row, sample_id in enumerate(sample_ids[:len(losses)]):
            loss, norm = losses[row], norms[row]
            loss_score, loss_reason = self._score(loss, loss_distribution, "Loss")
            gradient_score, gradient_reason = self._score(
                norm, gradient_distribution, "Gradient norm", small_limit=detector_config.vanishing_gradient_threshold,
            )
            if (
                primary is not None and primary.anomaly_type == "non_finite_loss"
                and math.isfinite(loss) and norm is not None and not math.isfinite(norm)
            ):
                # A non-finite row can corrupt unrelated gradients through the shared forward graph.
                gradient_score = 0.0
                gradient_reason = "The non-finite gradient may reflect a different row's failure in the shared graph."
            if norm is not None and math.isfinite(norm) and any(
                reading[0] > detector_config.gradient_explosion_threshold
                for reading in gradients[row].values()
            ):
                gradient_score = max(gradient_score, 5.0)
                gradient_reason += " A parameter gradient exceeds the detector's absolute limit."
            score = loss_score * (2 if loss_focus else 1) + gradient_score * (2 if gradient_focus else 1)
            reasons = [reason for reason in (loss_reason, gradient_reason) if reason]
            if row not in readings.measured_rows:
                reasons.append("The gradient norm was not measured for this row.")
            if sample_id in evidence_ids:
                score += 40
                reasons.append("This row also matched the stopping detector evidence.")
            ranked.append(SampleEvidence(
                sample_id, row, loss, norm, score, 0,
                " ".join(reasons).strip() if reasons else "No unusual per-sample loss or gradient norm was observed.",
            ))

        ranked.sort(key=lambda item: (-item.suspicion_score, item.sample_id, item.batch_index))
        for rank, item in enumerate(ranked, start=1):
            item.rank = rank
        suspicious = [item for item in ranked if item.suspicion_score > 0]
        layers = _problematic_layers(metrics, anomalies, ranked, gradients, detector_config)
        evidence = [f"Sample {item.sample_id} (batch row {item.batch_index}). {item.explanation}" for item in suspicious]
        evidence.extend(f"Layer {layer.layer_name}. {' '.join(layer.evidence)}" for layer in layers)
        category = "inconclusive"
        if primary is not None and primary.anomaly_type == "training_stagnation":
            category = "optimization_plateau"
            suspected = "The loss plateau suggests reviewing optimization settings and training progress."
            evidence.append(str((primary.details or {}).get("explanation", "The detector reported a loss plateau.")))
        elif primary is not None and primary.anomaly_type == "exploding_gradient" and any(
            layer.exploding_gradient for layer in layers
        ):
            category = "layer_gradient_anomaly"
            suspected = "Review gradient amplification in the flagged layers and the backward computation."
        elif suspicious:
            category = "sample_outlier"
            suspected = f"Sample {suspicious[0].sample_id} is the highest-ranked candidate for investigation."
            if any(not math.isfinite(item.loss) for item in suspicious):
                category = "sample_numerical_anomaly"
            elif any("Loss is high" in item.explanation for item in suspicious):
                evidence.append(
                    "High loss can reflect a difficult sample, a target mismatch, or an input quality problem."
                )
        elif layers:
            category = "layer_gradient_anomaly"
            suspected = f"Abnormal gradients point to layer {layers[0].layer_name} for investigation."
        else:
            suspected = "The batch evidence did not isolate a suspicious sample or layer."
        if detector_evidence:
            category = str(detector_evidence[0]["potential_fault_category"])
            evidence.extend(str(details["explanation"]) for details in detector_evidence)
            if category == "label_or_difficult_sample":
                suspected = "Confident disagreement and high loss point to reviewing targets and difficult examples."
            elif category == "target_label_change":
                suspected = "Recorded targets changed for sample IDs declared stable by the training configuration."

        actions = []
        if suspicious:
            actions.append("Inspect the ranked samples, their targets, and their preprocessing.")
        if category == "target_label_change":
            actions.append("Compare the label revisions for the affected IDs and verify the intended dataset version.")
        if category == "input_distribution":
            actions.append("Compare the flagged inputs with clean examples after the same preprocessing.")
        if layers:
            actions.append("Inspect the listed layers and compare their gradients with healthy steps.")
        if not actions:
            actions.append("Compare the replayed batch and training settings with nearby healthy steps.")
        batch_norm = combine_gradient_norms(
            parameter.gradient_norm for parameter in metrics.parameters.values()
        ) if metrics is not None else None
        run_id = metrics.run_id if metrics is not None else None
        step = metrics.step if metrics is not None else None
        severity = None
        if primary is not None:
            run_id, step, severity = primary.run_id, primary.step, primary.severity
        elif any(layer.severity == "critical" for layer in layers) or any(
            not math.isfinite(value) for value in losses
        ):
            severity = "critical"
        elif evidence:
            severity = "warning"

        report = RootCauseReport(
            run_id=run_id,
            anomaly_type=primary.anomaly_type if primary is not None else None,
            detected_step=step,
            batch_id=metrics.batch_id if metrics is not None else None,
            suspicious_sample_ids=list(dict.fromkeys(item.sample_id for item in suspicious)),
            ranked_samples=ranked,
            problematic_layers=layers,
            gradient_statistics={
                "batch_gradient_norm": batch_norm,
                "sample_gradient_norms": gradient_distribution.to_dict() if gradient_distribution else None,
                "sample_losses": loss_distribution.to_dict() if loss_distribution else None,
                "gradient_method": readings.method,
                "gradient_rows_measured": len(readings.measured_rows),
                "gradient_rows_selected": readings.selected_rows,
                "loss_rows_measured": len(losses),
                "total_rows": len(sample_ids),
                "gradient_budget_exhausted": readings.budget_exhausted,
            },
            severity=severity,
            suspected_root_cause=suspected,
            supporting_evidence=evidence,
            recommended_actions=actions,
            cause_category=category,
        )
        rank_causes(
            report, metrics, anomalies,
            relu_layers=(name for name, module in model.named_modules() if isinstance(module, nn.ReLU)),
        )
        return report

    def _distribution(self, values: Iterable[float | None]) -> _Distribution | None:
        finite = [value for value in values if value is not None and math.isfinite(value)]
        if len(finite) < self.config.min_samples:
            return None
        unit = max(1.0, max(map(abs, finite)))
        scaled = [value / unit for value in finite]
        center = median(scaled)
        mad = median(abs(value - center) for value in scaled)
        scale = max(1.4826 * mad, 0.1 * abs(center), self.config.epsilon / unit)
        return _Distribution(center, mad, scale, unit)

    def _score(
        self, value: float | None, distribution: _Distribution | None, metric: str,
        *, small_limit: float | None = None,
    ) -> tuple[float, str]:
        if value is None:
            return 0.0, ""
        if not math.isfinite(value):
            return 50.0, f"{metric} is non-finite ({value})."
        if distribution is None:
            return 0.0, ""
        deviation = distribution.deviation(value)
        if deviation > self.config.sensitivity:
            return min(10.0, 1 + deviation - self.config.sensitivity), f"{metric} is high relative to the batch."
        # A near-zero gradient is only evidence when the batch normally has a signal.
        typical = distribution.center * distribution.unit
        if (
            small_limit is not None and typical > small_limit
            and value <= typical * self.config.small_gradient_ratio
            and -deviation > self.config.sensitivity
        ):
            return min(10.0, 1 - deviation - self.config.sensitivity), f"{metric} is small relative to the batch."
        return 0.0, ""


def _layer_name(parameter_name: str) -> str:
    return parameter_name.rpartition(".")[0] or "<root>"


def _problematic_layers(
    metrics: TrainingMetrics | None, anomalies: list[AnomalyReport], ranked: list[SampleEvidence],
    gradients: list[dict[str, GradientReading]], config: DetectorConfig,
) -> list[LayerEvidence]:
    findings: dict[str, _LayerFindings] = {}
    if metrics is not None:
        for name, parameter in metrics.parameters.items():
            layer = findings.setdefault(_layer_name(name), _LayerFindings())
            norm = parameter.gradient_norm
            layer.batch_norms.append(norm)
            layer.has_nan |= parameter.gradient_has_nan or (norm is not None and math.isnan(norm))
            layer.has_inf |= parameter.gradient_has_inf or (norm is not None and math.isinf(norm))
            layer.batch_non_finite = layer.has_nan or layer.has_inf

    for anomaly in anomalies:
        if anomaly.anomaly_type == "adaptive_gradient_shift":
            norms = (anomaly.details or {}).get("layer_gradient_norms") or {}
            for name in norms:
                layer = findings.setdefault(_layer_name(name), _LayerFindings())
                layer.reasons.append(f"{name} contributed to the elevated global gradient norm.")
        if anomaly.affected_target is None or anomaly.anomaly_type not in {
            "non_finite_gradient", "exploding_gradient", "vanishing_gradient",
        }:
            continue
        layer = findings.setdefault(_layer_name(anomaly.affected_target), _LayerFindings())
        layer.batch_non_finite |= anomaly.anomaly_type == "non_finite_gradient"
        layer.exploding |= anomaly.anomaly_type == "exploding_gradient"
        layer.vanishing |= anomaly.anomaly_type == "vanishing_gradient"
        layer.reasons.append(f"Training detector reported {anomaly.anomaly_type} for {anomaly.affected_target}.")

    for item in ranked:
        by_layer: dict[str, list[GradientReading]] = {}
        for name, reading in gradients[item.batch_index].items():
            by_layer.setdefault(_layer_name(name), []).append(reading)
        for name, values in by_layer.items():
            has_nan = any(value[1] or math.isnan(value[0]) for value in values)
            has_inf = any(value[2] or math.isinf(value[0]) for value in values)
            exploding = any(
                math.isfinite(value[0]) and value[0] > config.gradient_explosion_threshold for value in values
            )
            if has_nan or has_inf or exploding:
                layer = findings.setdefault(name, _LayerFindings())
                layer.has_nan |= has_nan
                layer.has_inf |= has_inf
                layer.exploding |= exploding
                layer.sample_evidence.append({
                    "sample_id": item.sample_id,
                    "batch_index": item.batch_index,
                    "gradient_norm": combine_gradient_norms(value[0] for value in values),
                    "has_nan": has_nan,
                    "has_inf": has_inf,
                    "exceeds_absolute_threshold": exploding,
                })

    reports = []
    for name, layer in sorted(findings.items()):
        if layer.batch_non_finite or layer.has_nan or layer.has_inf:
            layer.reasons.append("Batch or per-sample gradients contain non-finite values.")
        if layer.sample_evidence:
            layer.reasons.append("Per-sample evidence identifies the rows with abnormal gradient readings.")
        if layer.reasons:
            reports.append(LayerEvidence(
                name, combine_gradient_norms(layer.batch_norms), layer.has_nan, layer.has_inf,
                layer.exploding, layer.vanishing,
                "critical" if layer.batch_non_finite or layer.has_nan or layer.has_inf else "warning",
                layer.sample_evidence, layer.reasons,
            ))
    return reports
