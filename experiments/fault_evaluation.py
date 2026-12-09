"""Score training alerts and diagnostics against separately recorded injections."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from statistics import mean


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class DetectionCounts:
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> dict:
        return {
            **asdict(self),
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "f1": ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn),
        }


def count_steps(attempted: set[int], fault_steps: set[int], alert_steps: set[int]) -> DetectionCounts:
    faults, alerts = fault_steps & attempted, alert_steps & attempted
    return DetectionCounts(
        tp=len(faults & alerts), fp=len(alerts - faults),
        tn=len(attempted - (faults | alerts)), fn=len(faults - alerts),
    )


def match_incidents(
    fault_steps: Iterable[int], alert_steps: Iterable[int], max_delay: int,
) -> list[dict[str, int]]:
    """Match each alert to at most one prior injection in temporal order."""
    available = sorted(set(alert_steps))
    matches = []
    for step in sorted(set(fault_steps)):
        index = next((index for index, alert in enumerate(available) if step <= alert <= step + max_delay), None)
        if index is not None:
            alert = available.pop(index)
            matches.append({"injected_step": step, "detected_step": alert, "latency_steps": alert - step})
    return matches


def score_ranked_samples(ranked: list[dict], affected: set[int], top_k: int) -> dict:
    ids = list(dict.fromkeys(item["sample_id"] for item in ranked if item["suspicion_score"] > 0))
    hits = set(ids) & affected
    return {
        "affected_sample_ids": sorted(affected),
        "ranked_suspicious_ids": ids,
        "identified_sample_ids": sorted(hits),
        "precision": ratio(len(hits), len(ids)),
        "recall": ratio(len(hits), len(affected)),
        "top_k": top_k,
        "top_k_hit": bool(set(ids[:top_k]) & affected) if affected else None,
    }


def evaluate(
    attempted_steps: Iterable[int],
    ground_truth: Mapping[int, set[int]],
    events: Iterable[dict],
    diagnostic: dict | None,
    diagnosis_seconds: float | None,
    *,
    max_delay: int = 2,
    top_k: int = 3,
) -> dict:
    if max_delay < 0 or top_k < 1:
        raise ValueError("max_delay must be nonnegative and top_k must be positive")
    attempted = set(attempted_steps)
    fault_steps = set(ground_truth) & attempted
    events = [event for event in events if event["step"] in attempted]
    alerts = {event["step"] for event in events if event["stopping"]}
    warnings = {event["step"] for event in events if event.get("severity") == "warning"}
    critical = {event["step"] for event in events if event.get("severity") in {"critical", "error"}}
    matches = match_incidents(fault_steps, alerts, max_delay)
    detected_step = diagnostic["detected_step"] if diagnostic is not None else min(alerts, default=None)
    matched_step = next((item["injected_step"] for item in matches if item["detected_step"] == detected_step), None)
    verified = diagnostic is not None and diagnostic.get("localization_status") == "verified"
    localization = diagnostic["localization"] if verified else {}
    low, high = localization.get("last_healthy_step"), localization.get("first_failing_step")
    has_window = low is not None and high is not None
    covered = low < matched_step <= high if has_window and matched_step is not None else None
    root = diagnostic.get("root_cause") if diagnostic is not None else None
    samples = (
        score_ranked_samples(root["ranked_samples"], ground_truth[matched_step], top_k)
        if verified and root is not None and matched_step is not None else None
    )
    return {
        "attempted_steps": len(attempted),
        "injected_steps": sorted(fault_steps),
        "detected_step": detected_step,
        "stopping_types": sorted({event["anomaly_type"] for event in events if event["stopping"]}),
        "detection": count_steps(attempted, fault_steps, alerts).to_dict(),
        "warning_alerts": count_steps(attempted, fault_steps, warnings).to_dict(),
        "critical_alerts": count_steps(attempted, fault_steps, critical).to_dict(),
        "all_alerts": count_steps(attempted, fault_steps, {event["step"] for event in events}).to_dict(),
        "event_counts": dict(sorted(Counter(event["anomaly_type"] for event in events).items())),
        "matches": matches,
        "alert_steps": sorted(alerts),
        "warning_steps": sorted(warnings),
        "critical_steps": sorted(critical),
        "all_alert_steps": sorted({event["step"] for event in events}),
        "replay_status": diagnostic.get("localization_status") if diagnostic is not None else None,
        "failure_window": [low, high] if has_window else None,
        "failure_window_size": high - low if has_window else None,
        "fault_in_window": covered,
        "localization_error_steps": abs(high - matched_step) if has_window and matched_step is not None else None,
        "diagnosis_seconds": diagnosis_seconds,
        "sample_identification": samples,
        "cause_category": root.get("cause_category") if root is not None else None,
        "evidence": root["supporting_evidence"] if root is not None else [],
        "counterfactual_outcomes": (
            {str(item["removed_sample_id"]): item["outcome"] for item in root["counterfactual_results"]}
            if root is not None else {}
        ),
    }


def summarize(results: Iterable[dict]) -> dict:
    outcomes = list(results)
    counts = DetectionCounts(**{
        key: sum(result["detection"][key] for result in outcomes) for key in ("tp", "fp", "tn", "fn")
    })
    all_alerts = DetectionCounts(**{
        key: sum(result["all_alerts"][key] for result in outcomes) for key in ("tp", "fp", "tn", "fn")
    })

    def measured_mean(values: Iterable[float | None]) -> float | None:
        values = [float(value) for value in values if value is not None]
        return mean(values) if values else None

    ranked = [result["sample_identification"] for result in outcomes if result["sample_identification"] is not None]
    return {
        "detection": counts.to_dict(),
        "all_alerts": all_alerts.to_dict(),
        "mean_latency_steps": measured_mean(match["latency_steps"] for result in outcomes for match in result["matches"]),
        "mean_localization_error_steps": measured_mean(result["localization_error_steps"] for result in outcomes),
        "mean_failure_window_size": measured_mean(result["failure_window_size"] for result in outcomes),
        "localizations_measured": sum(result["fault_in_window"] is not None for result in outcomes),
        "fault_in_window_accuracy": measured_mean(result["fault_in_window"] for result in outcomes),
        "mean_diagnosis_seconds": measured_mean(result["diagnosis_seconds"] for result in outcomes),
        "sample_rankings_measured": len(ranked),
        "mean_sample_precision": measured_mean(result["precision"] for result in ranked),
        "mean_sample_recall": measured_mean(result["recall"] for result in ranked),
        "top_k_accuracy": measured_mean(result["top_k_hit"] for result in ranked),
    }
