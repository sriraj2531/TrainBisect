"""Compare a failing training attempt with leave-one-out CPU replays."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
import math
from typing import Literal

from .replay import FailurePolicy, PreparedStep, StepObservation
from .report import BatchReplayEvidence, CounterfactualResult, SampleEvidence
from .root_cause import combine_gradient_norms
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
    ) -> list[CounterfactualResult]:
        candidates = [item for item in ranked_samples if item.suspicion_score > 0][:self.config.max_samples]
        if not candidates:
            return []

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

        baseline = prepared.evaluate() if baseline is None else baseline
        policy = prepared.failure_policy
        original = _batch_evidence(baseline, size, summed, policy)
        if not original.failure_types:
            return [
                CounterfactualResult(
                    item.sample_id, item.batch_index, "skipped", original, None,
                    "The original batch did not reproduce a stopping anomaly.",
                )
                for item in candidates
            ]

        results = []
        for item in candidates:
            if not 0 <= item.batch_index < size or int(prepared.batch.sample_ids[item.batch_index]) != item.sample_id:
                raise ValueError("Counterfactual candidate does not match the prepared batch")
            modified_batch = prepared.batch.without(item.batch_index)
            try:
                observation = prepared.evaluate(modified_batch)
            except (RuntimeError, ValueError) as error:
                results.append(CounterfactualResult(
                    item.sample_id, item.batch_index, "unavailable", original, None,
                    f"The model or loss rejected the smaller batch. {error}",
                ))
                continue
            modified = _batch_evidence(observation, size - 1, summed, policy)
            outcome, explanation = self._compare(baseline, observation, original, modified, summed, policy)
            results.append(CounterfactualResult(
                item.sample_id, item.batch_index, outcome, original, modified, explanation,
            ))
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
