"""Verify a localized failure and coordinate Day 4 diagnostics."""

from dataclasses import replace

from .bisect import BisectionEngine, BisectionResult, ProbeResult
from .counterfactual import CounterfactualAnalyzer, CounterfactualConfig
from .replay import ReplayBoundaryError, ReplayEngine, StepObservation
from .replay_probe import ReplayProbe
from .report import DiagnosticReport
from .root_cause import AnalysisUnavailable, RootCauseAnalyzer, RootCauseConfig


def investigate_failure(
    replay: ReplayEngine,
    observed: StepObservation,
    *,
    root_cause_config: RootCauseConfig | None = None,
    counterfactual_config: CounterfactualConfig | None = None,
) -> DiagnosticReport:
    """Combine a verified bisection boundary with evidence from its replayed batch."""
    step = observed.metrics.step
    probe = ReplayProbe(replay)
    outcomes: dict[int, bool] = {}

    def track_probe(target: int) -> ProbeResult:
        result = probe(target)
        outcomes[target] = result.failure_found
        return result

    try:
        localization = BisectionEngine(track_probe).bisect(0, step)
    except ValueError:
        if not outcomes.get(0):
            raise
        return DiagnosticReport(
            observed.metrics, observed.anomalies, BisectionResult(False, replay_count=1),
            localization_status="inconsistent_replay",
            localization_note="Bisection was stopped because replay marked checkpoint 0 as failing.",
        )

    # A scan from checkpoint zero verifies the latched predicate independently
    # of the later checkpoints selected by the bisection probes.
    anchored = replay.replay_to(step, from_initial=True)
    first = anchored.first_anomaly
    if first is None and not localization.failure_found:
        return _unverified(
            observed, localization, "not_reproduced",
            "Neither bisection nor replay from checkpoint zero reproduced the observed failure.",
        )
    if (
        first != step or localization.first_failing_step != first
        or any(outcome != (first is not None and target >= first) for target, outcome in outcomes.items())
    ):
        return _unverified(
            observed, localization, "inconsistent_replay",
            "Observed training and replay disagreed on the first failing step or a bisection probe.",
        )

    try:
        with replay.prepare_step(step) as prepared:
            baseline = prepared.evaluate()
            if (
                baseline.metrics.to_dict() != observed.metrics.to_dict()
                or [anomaly.to_dict() for anomaly in baseline.anomalies]
                != [anomaly.to_dict() for anomaly in observed.anomalies]
            ):
                return _unverified(
                    observed, localization, "inconsistent_replay",
                    "The restored batch did not reproduce the recorded metrics and anomaly reports.",
                )
            report = DiagnosticReport(
                observed.metrics, observed.anomalies, localization, localization_status="verified",
            )
            try:
                root_cause = RootCauseAnalyzer(root_cause_config).analyze(
                    prepared.context.model, prepared.context.loss_fn, prepared.batch,
                    metrics=baseline.metrics, anomalies=baseline.anomalies,
                    detector_config=prepared.context.detector.config, failure_policy=prepared.failure_policy,
                )
            except AnalysisUnavailable as error:
                report.localization_note = f"Per-sample analysis was unavailable. {error}"
                return report
            root_cause.counterfactual_results = CounterfactualAnalyzer(counterfactual_config).analyze(
                prepared, root_cause.ranked_samples, baseline=baseline,
            )
            if any(result.outcome in {"disappeared", "improved"} for result in root_cause.counterfactual_results):
                root_cause.supporting_evidence.append(
                    "At least one sample removal reduced the stopping evidence in this replay."
                )
                root_cause.recommended_actions.append("Repeat the comparison on other batches or seeds.")
            report.root_cause = root_cause
            return report
    except ReplayBoundaryError as error:
        return _unverified(observed, localization, "inconsistent_replay", str(error))


def _unverified(
    observed: StepObservation, localization: BisectionResult, status: str, note: str,
) -> DiagnosticReport:
    # Preserve measured probe work without publishing an unverified boundary.
    localization = replace(
        localization, failure_found=False, first_failing_step=None, last_healthy_step=None,
    )
    return DiagnosticReport(
        observed.metrics, observed.anomalies, localization,
        localization_status=status, localization_note=note,
    )
