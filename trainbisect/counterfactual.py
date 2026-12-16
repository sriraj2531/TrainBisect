"""Compare a failing training attempt with leave-one-out CPU replays."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
import math
from typing import Literal

from .replay import FailurePolicy, PreparedStep, StepObservation
from .report import BatchReplayEvidence, CounterfactualResult, SampleEvidence
from .root_cause import combine_gradient_norms
from .sample_attribution import batch_norm_uses_batch_statistics
from .schemas import AnomalyReport


@dataclass(frozen=True)
class CounterfactualConfig:
    max_samples: int = 3
    improvement_fraction: float = 0.05
    loss_reduction: Literal["mean", "sum"] | None = None

    def __post_init__(self) -> None:
        if type(self.max_samples) is not int or self.max_samples < 0:
            raise ValueError("max_samples must be a nonnegative integer")
        if not 0 < self.improvement_fraction < 1:
            raise ValueError("improvement_fraction must be between zero and one")
        if self.loss_reduction not in {None, "mean", "sum"}:
            raise ValueError("loss_reduction must be mean or sum")


class CounterfactualAnalyzer:
    """Test removal of ranked rows under the replay engine's failure policy."""

    def __init__(self, config: CounterfactualConfig | None = None) -> None:
        self.config = config if config is not None else CounterfactualConfig()

    def analyze(
        self,
        prepared: PreparedStep,
        ranked_samples: Iterable[SampleEvidence],
        *,
        baseline: StepObservation | None = None,
        max_attempts: int | None = None,
        can_continue: Callable[[], bool] | None = None,
    ) -> list[CounterfactualResult]:
        """Compare candidate and control removals from the same restored state."""
        if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 0):
            raise ValueError("max_attempts must be a nonnegative integer or None")
        ranked_samples = list(ranked_samples)
        candidates = [item for item in ranked_samples if item.suspicion_score > 0][:self.config.max_samples]
        if not candidates:
            return []

        attempts = 0

        def evaluate_removal(row: int | None = None) -> StepObservation:
            nonlocal attempts
            attempts += 1
            return prepared.evaluate() if row is None else prepared.evaluate(prepared.batch.without(row))

        def within_budget() -> bool:
            return (max_attempts is None or attempts < max_attempts) and (can_continue is None or can_continue())

        size = len(prepared.batch.inputs)
        loss_fn = prepared.context.loss_fn
        reduction = self.config.loss_reduction or getattr(loss_fn, "reduction", None)
        if reduction is None and isinstance(loss_fn, partial):
            reduction = loss_fn.keywords.get("reduction")
        summed = reduction == "sum"
        if size < 2:
            original = (
                _batch_evidence(baseline, size, summed, prepared.failure_policy)
                if size and baseline is not None else None
            )
            return [
                CounterfactualResult(
                    item.sample_id, item.batch_index, "skipped", original, None,
                    "Removing a sample would leave an empty batch.",
                )
                for item in candidates
            ]

        if baseline is None:
            if not within_budget():
                return [
                    CounterfactualResult(
                        item.sample_id, item.batch_index, "skipped", None, None,
                        "The investigation budget ended before the baseline replay.",
                    )
                    for item in candidates
                ]
            baseline = evaluate_removal()
        policy = prepared.failure_policy
        original = _batch_evidence(baseline, size, summed, policy)
        if not original.failure_types:
            return [
                CounterfactualResult(
                    item.sample_id, item.batch_index, "skipped", original, None,
                    "The original batch did not reproduce a stopping anomaly.",
                    replay_attempts=attempts if offset == 0 else 0,
                )
                for offset, item in enumerate(candidates)
            ]
        baseline_keys = {_failure_key(anomaly) for anomaly in baseline.anomalies if policy(anomaly)}

        def matches_batch(item: SampleEvidence) -> bool:
            ids = prepared.batch.sample_ids
            return ids is not None and 0 <= item.batch_index < size and int(ids[item.batch_index]) == item.sample_id

        candidate_ids = {item.sample_id for item in candidates}
        control_item = min((
            item for item in ranked_samples
            if item.suspicion_score == 0 and math.isfinite(item.loss)
            and item.sample_id not in candidate_ids and matches_batch(item)
        ), key=lambda item: item.batch_index, default=None)
        coupled = any(batch_norm_uses_batch_statistics(module) for module in prepared.context.model.modules())
        control = None
        control_outcome = None
        results = []
        recorded_attempts = 0
        for item in candidates:
            if not matches_batch(item):
                raise ValueError("Counterfactual candidate does not match the prepared batch")
            if not within_budget():
                results.append(CounterfactualResult(
                    item.sample_id, item.batch_index, "skipped", original, None,
                    "The investigation budget ended before the sample-removal replay.",
                    replay_attempts=attempts - recorded_attempts,
                ))
                recorded_attempts = attempts
                continue
            try:
                observation = evaluate_removal(item.batch_index)
            except (RuntimeError, ValueError):
                results.append(CounterfactualResult(
                    item.sample_id, item.batch_index, "unavailable", original, None,
                    "The model or loss rejected the smaller batch.",
                    replay_attempts=attempts - recorded_attempts,
                ))
                recorded_attempts = attempts
                continue
            modified = _batch_evidence(observation, size - 1, summed, policy)
            outcome, explanation = self._compare(baseline, observation, original, modified, summed, policy)
            if outcome in {"disappeared", "improved"}:
                if control_item is not None and control_outcome is None and within_budget():
                    try:
                        control_observation = evaluate_removal(control_item.batch_index)
                    except (RuntimeError, ValueError):
                        control_outcome = "unavailable"
                    else:
                        control = _batch_evidence(control_observation, size - 1, summed, policy)
                        control_outcome, _ = self._compare(baseline, control_observation, original, control, summed, policy)
                        control_keys = {_failure_key(anomaly) for anomaly in control_observation.anomalies if policy(anomaly)}
                        if control_outcome == "persisted" and not baseline_keys.issubset(control_keys):
                            control_outcome = "different_failure"
                if control_outcome in {"disappeared", "improved"}:
                    outcome = "ambiguous"
                    explanation += " A matched control removal also reduced the stopping evidence."
                elif control_outcome == "persisted":
                    explanation += " A same-size control removal did not reduce the stopping evidence."
                elif control_outcome == "different_failure":
                    outcome = "ambiguous"
                    explanation += " The matched control changed which stopping conditions were observed."
                elif coupled or control_item is not None:
                    outcome = "ambiguous"
                    explanation += " A usable matched control was unavailable for this comparison."
                if coupled:
                    explanation += " BatchNorm used the statistics of each replayed batch."
            results.append(CounterfactualResult(
                item.sample_id, item.batch_index, outcome, original, modified, explanation,
                control=control, control_sample_id=control_item.sample_id if control_item is not None else None,
                control_outcome=control_outcome, replay_attempts=attempts - recorded_attempts,
            ))
            recorded_attempts = attempts
        return results

    def _compare(
        self, baseline: StepObservation, modified: StepObservation,
        original: BatchReplayEvidence, counterfactual: BatchReplayEvidence, summed: bool,
        policy: FailurePolicy,
    ) -> tuple[str, str]:
        before = {_failure_key(anomaly) for anomaly in baseline.anomalies if policy(anomaly)}
        after = {_failure_key(anomaly) for anomaly in modified.anomalies if policy(anomaly)}
        if not after:
            return "disappeared", "The reduced batch completed its checks without a stopping anomaly."
        if after < before:
            return "improved", "Fewer stopping anomalies were detected on the reduced batch."
        if after == before and any(
            self._reading_improved(anomaly, original, counterfactual, baseline, modified, summed)
            for anomaly in baseline.anomalies if policy(anomaly)
        ):
            return "improved", "A comparable metric improved while the stopping anomalies persisted."
        return "persisted", "The reduced batch still triggered a stopping anomaly."

    def _reading_improved(
        self, anomaly: AnomalyReport, original: BatchReplayEvidence, counterfactual: BatchReplayEvidence,
        baseline: StepObservation, modified: StepObservation, summed: bool,
    ) -> bool:
        if "loss" in anomaly.anomaly_type:
            before, after = original.comparison_loss, counterfactual.comparison_loss
        elif "gradient" in anomaly.anomaly_type:
            target = anomaly.affected_target
            first = baseline.metrics.parameters.get(target)
            second = modified.metrics.parameters.get(target)
            if first is None or second is None:
                return False
            before, after = first.gradient_norm, second.gradient_norm
            if before is not None and after is not None and summed:
                before /= original.batch_size
                after /= counterfactual.batch_size
        else:
            return False
        if before is None or after is None or not (math.isfinite(before) and math.isfinite(after)):
            return False
        change = after - before if anomaly.anomaly_type == "vanishing_gradient" else before - after
        return change > self.config.improvement_fraction * abs(before)


def _failure_key(anomaly: AnomalyReport) -> tuple[str, str | None, str | None]:
    metric = (anomaly.details or {}).get("metric_name")
    return anomaly.anomaly_type, anomaly.affected_target, metric if isinstance(metric, str) else None


def _batch_evidence(
    observation: StepObservation, size: int, summed: bool, policy: FailurePolicy,
) -> BatchReplayEvidence:
    metrics = observation.metrics
    norm = combine_gradient_norms(parameter.gradient_norm for parameter in metrics.parameters.values())
    divisor = size if summed else 1
    return BatchReplayEvidence(
        size, metrics.loss, norm, metrics.loss / divisor, norm / divisor if norm is not None else None,
        list(dict.fromkeys(anomaly.anomaly_type for anomaly in observation.anomalies)),
        list(dict.fromkeys(anomaly.anomaly_type for anomaly in observation.anomalies if policy(anomaly))),
    )
