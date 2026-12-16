"""Rank evidence-based leads and bound optional post-localization work."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from .report import CauseCandidate, CounterfactualResult, RootCauseReport
from .schemas import AnomalyReport, TrainingMetrics


@dataclass(frozen=True)
class DiagnosisBudget:
    """Limits on scheduling additional attribution and intervention work."""

    max_seconds: float = 30.0
    max_counterfactual_attempts: int = 6

    def __post_init__(self) -> None:
        if type(self.max_seconds) not in {int, float} or not isfinite(self.max_seconds) or self.max_seconds < 0:
            raise ValueError("Diagnosis time limit must be finite and nonnegative")
        if type(self.max_counterfactual_attempts) is not int or self.max_counterfactual_attempts < 0:
            raise ValueError("Counterfactual replay limit must be a nonnegative integer")


def rank_causes(
    report: RootCauseReport,
    metrics: TrainingMetrics | None,
    anomalies: Iterable[AnomalyReport],
    *,
    relu_layers: Iterable[str] = (),
) -> None:
    """Add or update up to three leads without assigning unsupported causes."""
    candidates = {candidate.category: candidate for candidate in report.ranked_causes}
    priorities = {category: 60 - candidate.rank for category, candidate in candidates.items()}
    candidate_types = {
        "input_distribution", "input_numerical_anomaly", "sample_outlier", "sample_numerical_anomaly",
        "target_label_change", "label_or_difficult_sample",
    }

    def add(
        category: str, priority: int, summary: str, observation: str,
        limitation: str, action: str,
    ) -> None:
        if category not in candidates:
            candidates[category] = CauseCandidate(category, summary, [], [], [])
        candidate = candidates[category]
        priorities[category] = max(priorities.get(category, 0), priority)
        if observation not in candidate.supporting_evidence:
            candidate.supporting_evidence.append(observation)
        if limitation not in candidate.conflicting_evidence:
            candidate.conflicting_evidence.append(limitation)
        if action not in candidate.recommended_actions:
            candidate.recommended_actions.append(action)

    if report.cause_category != "inconclusive" and report.cause_category not in candidates:
        observations = report.supporting_evidence[:3]
        if observations:
            candidates[report.cause_category] = CauseCandidate(
                report.cause_category, report.suspected_root_cause, observations,
                ["The measurements leave other explanations for the stopping condition open."],
                list(report.recommended_actions),
            )
            priorities[report.cause_category] = 60

    anomalies = list(anomalies)
    for item in anomalies:
        kind = item.anomaly_type
        details = item.details or {}
        target = item.affected_target or "the recorded layer"
        explanation = str(details.get("explanation") or kind.replace("_", " "))
        observation = f"Step {item.step}: {explanation}"
        if kind == "learning_rate_shift":
            add("learning_rate_evidence", 72, "Review the recorded learning-rate increase.",
                observation, "The change may be an intended schedule transition.",
                "Compare optimizer group rates with the intended schedule and repeat with the previous rate.")
        elif details.get("potential_fault_category") == "input_numerical_anomaly":
            add("input_numerical_anomaly", 76, "Inspect the recorded non-finite input rows.",
                observation, "The recorded values do not identify which data processing step introduced them.",
                "Trace the flagged sample IDs through data loading, transformations, and dtype conversions.")
        elif kind in {"non_finite_gradient", "exploding_gradient", "vanishing_gradient", "adaptive_gradient_shift"}:
            add("layer_gradient_anomaly", 62 if kind == "non_finite_gradient" else 55,
                f"Inspect abnormal gradients in {target}.", observation,
                "A gradient anomaly can follow problems earlier in the forward pass.",
                "Compare the flagged tensor's gradient with healthy steps before changing clipping or the optimizer.")
        elif kind == "non_finite_activation" or (
            kind == "suspicious_layer"
            and str(details.get("metric_name", "")).startswith("activation_")
            and item.observed_value is not None
            and isinstance(details.get("detection_threshold"), (float, int))
            and item.observed_value > details["detection_threshold"]
        ):
            add("activation_evidence", 64, f"Inspect unusually large or non-finite activations in {target}.",
                observation, "The input or an earlier layer can produce the same activation symptom.",
                "Check preceding layers, input scale, and the activation dtype against a healthy run.")
        elif kind in {"dead_relu", "dead_layer", "persistent_inactive_layer"}:
            add("dead_layer", 59, f"Review persistent inactivity in {target}.",
                observation, "Inactivity may be expected for a conditional branch.",
                "Check activation and gradient history before changing initialization or the activation function.")
        elif kind == "input_distribution_shift":
            add("data_drift", 56, "Compare the shifted input distribution with the rolling reference.",
                observation, "A single batch may reflect valid sampling variation.",
                "Compare data source, feature distributions and preprocessing across several batches.")
        elif kind == "input_range_violation":
            add("normalization_mismatch", 56, "Check the input normalization and configured range.",
                observation, "A range violation can also come from corrupted input or an incorrect range setting.",
                "Verify preprocessing with a known-good sample and confirm the configured limits.")
        elif kind == "non_finite_weight":
            category = "initial_parameter_anomaly" if item.step == 1 else "parameter_numerical_anomaly"
            add(category, 65, f"Inspect non-finite parameters in {target}.", observation,
                "The value may come from initialization, a loaded checkpoint, or an earlier update.",
                "Check the initialization and loaded state or compare weights before and after the last update.")

    if metrics is not None and metrics.step == 1:
        for name, values in metrics.parameters.items():
            if values.weight_has_nan or values.weight_has_inf or not isfinite(values.weight_norm):
                add("initial_parameter_anomaly", 65, "Check the initial parameter state.",
                    f"{name} was already non-finite in the first recorded observation.",
                    "The starting state may have been loaded from a checkpoint.",
                    "Compare the first-step parameters with a fresh initialization.")

    if metrics is not None and any(item.anomaly_type in {"vanishing_gradient", "training_stagnation"} for item in anomalies):
        for name in relu_layers:
            activation = metrics.activations.get(name)
            if activation and activation.minimum == activation.maximum == 0 and not (activation.has_nan or activation.has_inf):
                add("dead_layer", 59, f"Check whether {name} stays inactive across batches.",
                    f"The recorded output of ReLU layer {name} was entirely zero.",
                    "An all-zero output on one batch can be expected.",
                    "Compare the layer's activation and gradient history across healthy batches.")

    anomaly_sample_ids: dict[str, set[int]] = {}
    for item in anomalies:
        details = item.details or {}
        category = details.get("potential_fault_category")
        ids = details.get("sample_ids")
        if item.step == report.detected_step and isinstance(category, str) and isinstance(ids, list):
            anomaly_sample_ids.setdefault(category, set()).update(value for value in ids if type(value) is int)
    anomaly_sample_ids["sample_outlier"] = set(report.suspicious_sample_ids)
    anomaly_sample_ids["sample_numerical_anomaly"] = {
        sample.sample_id for sample in report.ranked_samples if not isfinite(sample.loss)
    }
    supported = {trial.removed_sample_id for trial in report.counterfactual_results if _matched_recovery(trial)}
    if supported.intersection(report.suspicious_sample_ids) and not (
        "sample_outlier" in candidates or any(
            supported.intersection(anomaly_sample_ids.get(category, ()))
            for category in candidates.keys() & candidate_types
        )
    ):
        add("sample_outlier", 60, "Inspect the sample that changed the stopping evidence under controlled replay.",
            "A ranked sample was implicated by a matched removal experiment.",
            "Sample removal cannot distinguish label, preprocessing and input-content explanations on its own.",
            "Repeat the intervention on another batch or inspect the sample's input and target.")

    for category in candidates.keys() & candidate_types:
        candidate = candidates[category]
        measured_ids = anomaly_sample_ids.get(category, set())
        for trial in report.counterfactual_results:
            if trial.removed_sample_id not in measured_ids:
                continue
            if _matched_recovery(trial):
                candidate.status = "intervention_supported"
                priorities[category] = max(priorities[category], 90 + (category == report.cause_category))
                evidence = f"The stopping symptom cleared when removing sample {trial.removed_sample_id} and persisted under the matched removal."
                if evidence not in candidate.supporting_evidence:
                    candidate.supporting_evidence.append(evidence)
            elif trial.outcome in {"persisted", "ambiguous"}:
                evidence = f"Removing sample {trial.removed_sample_id} gave {trial.outcome} stopping evidence."
                if evidence not in candidate.conflicting_evidence:
                    candidate.conflicting_evidence.append(evidence)

    report.ranked_causes = sorted(candidates.values(), key=lambda item: (-priorities[item.category], item.category))[:3]
    for rank, candidate in enumerate(report.ranked_causes, 1):
        candidate.rank = rank
    if report.ranked_causes:
        top = report.ranked_causes[0]
        report.cause_category = top.category
        report.suspected_root_cause = top.summary
        report.recommended_actions = list(dict.fromkeys(top.recommended_actions + report.recommended_actions))
        report.abstention_reason = None
    else:
        report.abstention_reason = "The observed evidence did not distinguish a cause."


def _matched_recovery(trial: CounterfactualResult) -> bool:
    baseline, control, modified = trial.baseline, trial.control, trial.counterfactual
    return (
        trial.outcome == "disappeared" and trial.control_outcome == "persisted"
        and baseline is not None and bool(baseline.failure_types)
        and control is not None and modified is not None
        and control.batch_size == modified.batch_size == baseline.batch_size - 1
        and trial.control_sample_id is not None and trial.control_sample_id != trial.removed_sample_id
        and not modified.failure_types
        and set(baseline.failure_types).issubset(control.failure_types)
    )
