"""Denominator-aware metrics for the frozen Day 9 protocol."""

from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, median


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def wilson(successes, total, z=1.959963984540054):
    if not total:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return [max(0., center - half), min(1., center + half)]


def average(values):
    return mean(values) if values else None


def warning_episodes(warning_steps):
    episodes = []
    for step in sorted(set(warning_steps)):
        if not episodes or step > episodes[-1][1] + 1:
            episodes.append([step, step])
        else:
            episodes[-1][1] = step
    return episodes


def assessment(row):
    symptom = row["symptom_step"]
    executed = row["executed"]
    stop = row["stop_step"]
    end = row["match_end"]
    positive = executed and symptom is not None and row["expected_policy"] == "stop"
    in_window = stop is not None and symptom is not None and symptom <= stop <= end
    matched = bool(positive and in_window)
    # Eligible positive runs may have both a false stop and a missed fault.
    negative = row["expected_policy"] == "healthy" or (executed and not positive)
    warnings = warning_episodes(row["warning_steps"])
    warning_target = executed and symptom is not None and row["expected_policy"] == "warning"
    warning_match = any(start <= end and last >= symptom for start, last in warnings) if warning_target else False
    return {
        "positive": positive, "negative": negative, "matched": matched, "in_window": in_window,
        "fp_stop": stop is not None and not matched, "warning_target": warning_target,
        "warning_match": warning_match, "warning_episodes": len(warnings),
    }


def detection_metrics(rows):
    pairs = [(row, assessment(row)) for row in rows]
    tp = sum(flags["matched"] for _, flags in pairs)
    fp = sum(flags["fp_stop"] for _, flags in pairs)
    positives = sum(flags["positive"] for _, flags in pairs)
    fn = positives - tp
    negatives = sum(flags["negative"] for _, flags in pairs)
    tn = sum(flags["negative"] and row["stop_step"] is None for row, flags in pairs)
    healthy = [row for row in rows if row["expected_policy"] == "healthy"]
    clean_stops = sum(row["stop_step"] is not None for row in healthy)
    latency = [row["stop_step"] - row["symptom_step"] for row, flags in pairs if flags["matched"]]
    warns = sum(bool(row["warning_steps"]) for row in rows)
    events = sum(flags["warning_episodes"] for _, flags in pairs)
    warning_tp = sum(flags["warning_match"] for _, flags in pairs)
    expected_warnings = sum(flags["warning_target"] for _, flags in pairs)
    return {
        "runs": len(rows), "healthy": len(healthy), "clean_stops": clean_stops,
        "executed_faults": sum(row["executed"] for row in rows),
        "unexecuted_faults": sum(row["expected_policy"] != "healthy" and not row["executed"] for row in rows),
        "observable_faults": sum(row["executed"] and row["symptom_step"] is not None for row in rows),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "negative_runs": negatives, "stop_eligible_faults": positives,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, positives),
        "f1": ratio(2 * tp, 2 * tp + fp + fn), "specificity": ratio(tn, negatives),
        "missed_fault_rate": ratio(fn, positives), "recall_wilson_95": wilson(tp, positives),
        "clean_false_stop_rate": ratio(clean_stops, len(healthy)), "clean_false_stop_wilson_95": wilson(clean_stops, len(healthy)),
        "warned_runs": warns, "warning_run_rate": ratio(warns, len(rows)),
        "warning_episodes": events, "warning_event_tp": warning_tp, "warning_unmatched_episodes": events - warning_tp,
        "warning_eligible_faults": expected_warnings, "warning_event_recall": ratio(warning_tp, expected_warnings),
        "warning_event_precision": ratio(warning_tp, events),
        "mean_latency_steps": average(latency), "median_latency_steps": median(latency) if latency else None,
    }


def localization_metrics(rows):
    investigated = [row for row in rows if row["stop_step"] is not None]
    verified = [row for row in investigated if row["localization_status"] == "verified"]
    reference = [row for row in investigated if assessment(row)["matched"]]
    paired = [row for row in reference if row["localization_status"] == "verified"]
    errors = [abs(row["boundary"] - row["symptom_step"]) for row in paired]
    boundary_matches = sum(row["boundary"] == row["stop_step"] for row in verified)
    return {
        "investigations": len(investigated), "verified": len(verified),
        "completion_rate": ratio(sum(row["localization_status"] not in {
            None, "investigation_error", "replay_budget_exhausted", "unavailable",
        } for row in investigated), len(investigated)),
        "reproducibility_rate": ratio(len(verified), len(investigated)),
        "exact_live_boundaries": boundary_matches, "exact_live_boundary_rate": ratio(boundary_matches, len(investigated)),
        "matched_reference_stops": len(reference), "paired_verified_boundaries": len(paired),
        "exact_symptom_rate": ratio(errors.count(0), len(paired)),
        "mean_absolute_symptom_error_steps": average(errors),
        "median_absolute_symptom_error_steps": median(errors) if errors else None,
        "mean_window_width_steps": average([row["boundary"] - row["last_healthy"] for row in verified]),
        "mean_bisection_queries": average([row["bisection_queries"] for row in investigated]),
        "mean_replayed_attempts": average([row["replayed_attempts"] for row in investigated]),
        "mean_checkpoint_restores": average([row["restores"] for row in investigated]),
        "mean_distinct_checkpoints": average([row["distinct_checkpoints"] for row in investigated]),
        "mean_investigation_seconds": average([row["investigation_seconds"] for row in investigated
                                               if row["investigation_seconds"] is not None]),
        "budget_exhausted": sum(row["localization_status"] == "replay_budget_exhausted" for row in investigated),
        "wall_timeout_rate": None, "outcomes": dict(Counter(row["localization_status"] or "missing" for row in investigated)),
    }


def diagnosis_metrics(rows):
    applicable = [row for row in rows if row["executed"] and row["symptom_step"] is not None
                  and row["expected_policy"] != "healthy"]
    detected = [row for row in applicable if assessment(row)["in_window"]]
    known = [row for row in applicable if row["acceptable_causes"]]
    detected_known = [row for row in detected if row["acceptable_causes"]]
    proposed = [row for row in detected if row["candidate_cause"]]
    proposed_known = [row for row in detected_known if row["candidate_cause"]]
    hits = sum(row["candidate_cause"] in row["acceptable_causes"] for row in detected_known)
    # For numerical fixtures with no supported causal explanation, an explicit
    # abstention is separately counted rather than promoted to correct diagnosis.
    abstained = sum(not row["candidate_cause"] for row in detected)
    strong = [row for row in proposed_known if row["cause_support"] == "supported"]
    layer_rows = [row for row in detected if row["affected_layers"]]
    result = {
        "applicable": len(applicable), "detected": len(detected), "known_category": len(known),
        "detected_known": len(detected_known), "proposed": len(proposed), "top1_correct": hits,
        "top1_accuracy_among_proposals": ratio(hits, len(proposed_known)),
        "top3_accuracy": None, "coverage_on_detected": ratio(len(proposed), len(detected)),
        "abstention_on_detected": ratio(abstained, len(detected)),
        "unknown_target_cases": len(applicable) - len(known),
        "incorrect_strong": sum(row["candidate_cause"] not in row["acceptable_causes"] for row in strong),
        "strong_diagnoses_with_known_target": len(strong),
        "incorrect_confident_rate": ratio(sum(row["candidate_cause"] not in row["acceptable_causes"] for row in strong), len(strong)),
        "conditional_on_detected_known": ratio(hits, len(detected_known)),
        "end_to_end_known": ratio(hits, len(known)),
        "layer_cases_detected": len(layer_rows),
        "layer_hit_rate": ratio(sum(bool(set(row["affected_layers"]) & set(row["reported_layers"])) for row in layer_rows),
                                len(layer_rows)),
    }
    if rows and all("ranked_causes" in row for row in rows):
        top3 = sum(bool(set(row["ranked_causes"][:3]) & set(row["acceptable_causes"])) for row in detected_known)
        result.update(
            top3_correct=top3,
            top3_accuracy=ratio(top3, len(detected_known)),
            top3_end_to_end_known=ratio(top3, len(known)),
            mean_counterfactual_attempts=average([row["counterfactual_attempts"] for row in detected]),
            counterfactual_outcomes=dict(Counter(outcome for row in detected for outcome in row["counterfactual_outcomes"])),
        )
    return result


def sample_metrics(rows):
    applicable = [row for row in rows if row["executed"] and row["faulty_ids"]]
    paired = [row for row in applicable if assessment(row)["in_window"] and row["ranked_ids"]]
    result = {
        "eligible_runs": len(applicable), "ranked_runs": len(paired),
        "ranking_coverage": ratio(len(paired), len(applicable)),
    }
    reciprocals = []
    for row in paired:
        expected = set(row["faulty_ids"])
        ranking = list(dict.fromkeys(row["ranked_ids"]))
        first = next((index for index, item in enumerate(ranking, 1) if item in expected), None)
        reciprocals.append(1 / first if first else 0.0)
    result["mrr"] = average(reciprocals)
    for k in (1, 3, 5):
        counts = [(len(set(row["ranked_ids"][:k]) & set(row["faulty_ids"])), len(set(row["faulty_ids"]))) for row in paired]
        result[f"hit_at_{k}"] = average([int(hits > 0) for hits, _ in counts])
        result[f"precision_at_{k}"] = average([hits / k for hits, _ in counts])
        result[f"recall_at_{k}"] = average([hits / affected for hits, affected in counts])
    return result


GROUPS = (("detector",), ("detector", "architecture"), ("detector", "fault"),
          ("detector", "architecture", "fault", "severity"), ("detector", "seed"))


def summarize(records):
    rows = [dict(row, ranked_ids=list(dict.fromkeys(row["ranked_ids"])))
            for row in records if row["status"] == "completed"]
    tables = {name: [] for name in ("detection", "localization", "diagnosis", "sample_ranking")}
    aggregators = (detection_metrics, localization_metrics, diagnosis_metrics, sample_metrics)
    for fields in GROUPS:
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[field] for field in fields)].append(row)
        for values, subset in sorted(groups.items()):
            scope = {"group": "/".join(fields), **dict(zip(fields, values, strict=True))}
            for name, aggregate in zip(tables, aggregators, strict=True):
                tables[name].append({**scope, **aggregate(subset)})
    return {
        "counts": dict(Counter(row["status"] for row in records)),
        **tables,
    }
