"""Verify a localized failure and coordinate diagnostic evidence."""

from collections.abc import Callable
from dataclasses import replace
import logging
from time import monotonic

from .bisect import BisectionResult
from .checkpoint import CheckpointIntegrityError, CheckpointReplayDistanceError
from .diagnosis import DiagnosisBudget, rank_causes
from .measured_localization import measure_localization
from .counterfactual import (
    CounterfactualAnalyzer,
    CounterfactualConfig,
)

from .replay import (
    ReplayBoundaryError,
    ReplayBudgetExceeded,
    ReplayEngine,
    StepObservation,
)

from .replay_strategy import (
    ReplayCostModel,
    ReplayStrategy,
    localize_verified,
)

from .report import DiagnosticReport

from .root_cause import (
    AnalysisUnavailable,
    RootCauseAnalyzer,
    RootCauseConfig,
)
from .schemas import AnomalyReport


def investigate_failure(
    replay: ReplayEngine,
    observed: StepObservation,
    *,
    root_cause_config: RootCauseConfig | None = None,
    counterfactual_config: CounterfactualConfig | None = None,
    diagnosis_budget: DiagnosisBudget | None = None,
    preceding_anomalies: tuple[AnomalyReport, ...] = (),
    progress: Callable[[str], None] | None = None,
    replay_strategy: ReplayStrategy | str = ReplayStrategy.BINARY,
    replay_cost_model: ReplayCostModel | None = None,
    checkpoint_interval: int = 25,
    use_trusted_prefix: bool = False,
    diagnose: bool = True,
) -> DiagnosticReport:

    """Localize and investigate a reproducible training failure."""

    step = observed.metrics.step
    budget = DiagnosisBudget() if diagnosis_budget is None else diagnosis_budget

    strategy = ReplayStrategy(replay_strategy)

    cost_model = (
        replay_cost_model
        if replay_cost_model is not None
        else ReplayCostModel(
            restore_ms=8.0,
            step_ms=1.0,
        )
    )

    def mark_verification():
        if progress is not None:
            progress("verifying_replay")

    def execute_localization():
        result = localize_verified(
            replay,
            step,
            checkpoint_interval=checkpoint_interval,
            cost_model=cost_model,
            strategy=strategy,
            use_trusted_prefix=use_trusted_prefix,
            on_verification=mark_verification,
        )

        localization = result.localization
        if strategy == ReplayStrategy.BINARY:
            # The existing report counts binary probes here. Instrumentation
            # separately reports the combined search and verification work.
            localization = replace(
                localization,
                replay_count=result.binary_probe_restorations,
                replayed_steps=result.binary_probe_steps,
            )
        return (
            localization,
            result.status,
            result.note,
        )

    measured = measure_localization(
        replay,
        step,
        execute_localization,
        strategy=strategy,
        cost_model=cost_model,
        checkpoint_interval=checkpoint_interval,
    )

    localization = measured.localization

    def attach_performance(report):
        report.preceding_anomalies = list(preceding_anomalies)
        report.investigation_budget = _budget_details(replay, budget)
        if report.localization_status != "verified" and report.localization_note:
            report.missing_evidence.append(report.localization_note)

        if measured.performance is not None:

            verified = (
                report.localization_status == "verified"
                and report.localization.failure_found
            )

            report.replay_performance = replace(
                measured.performance,
                verified=verified,
                status=report.localization_status,
                note=(
                    None
                    if verified
                    else report.localization_note
                ),
            )

        return report

    if measured.status != "verified":

        return attach_performance(
            _unverified(
                observed,
                localization,
                measured.status,
                measured.note
                or "Replay verification was unsuccessful.",
            )
        )

    try:

        with replay.prepare_step(step) as prepared:

            baseline = prepared.evaluate()

            if (
                baseline.metrics.to_dict()
                != observed.metrics.to_dict()

                or [
                    anomaly.to_dict()
                    for anomaly in baseline.anomalies
                ]
                != [
                    anomaly.to_dict()
                    for anomaly in observed.anomalies
                ]
            ):

                mismatch = attach_performance(
                    _unverified(
                        observed,
                        localization,
                        "inconsistent_replay",
                        "The restored batch did not reproduce "
                        "the recorded metrics and anomaly reports.",
                    )
                )
                mismatch.replay_fidelity = {
                    "status": "mismatch", "basis": "Recorded metrics or anomaly reports differed on replay.",
                }
                return mismatch

            report = DiagnosticReport(
                observed.metrics,
                observed.anomalies,
                localization,
                localization_status="verified",
            )

            attach_performance(report)
            report.replay_fidelity = {
                "status": "matched",
                "basis": "The restored stopping attempt matched the recorded metrics and anomaly reports.",
            }

            if not diagnose:
                report.diagnosis_status = "disabled"
                return report

            if prepared.context.replay_step is not None:
                report.diagnosis_status = "unavailable"
                report.localization_note = (
                    "Replay verified the boundary. Per-sample attribution requires the default training step."
                )
                report.missing_evidence.append(report.localization_note)
                return report

            deadline = monotonic() + budget.max_seconds

            def can_continue():
                return monotonic() < deadline

            if not can_continue():
                report.diagnosis_status = "budget_exhausted"
                report.missing_evidence.append("The diagnosis time budget was exhausted before sample attribution.")
                return report

            if progress is not None:

                progress("root_cause")

            try:

                root_cause = RootCauseAnalyzer(
                    root_cause_config
                ).analyze(
                    prepared.context.model,
                    prepared.context.loss_fn,
                    prepared.batch,
                    metrics=baseline.metrics,
                    anomalies=baseline.anomalies,
                    detector_config=(
                        prepared.context.detector.config
                    ),
                    failure_policy=prepared.failure_policy,
                    can_continue=can_continue,
                )

            except AnalysisUnavailable as error:

                report.localization_note = (
                    "Per-sample analysis was unavailable. "
                    f"{error}"
                )

                report.diagnosis_status = "unavailable"
                report.missing_evidence.append(report.localization_note)

                return report

            except Exception:

                logging.getLogger(__name__).exception(
                    "Root-cause scoring failed at step %s",
                    step,
                )

                report.localization_note = (
                    "Replay verified the boundary. "
                    "Root-cause scoring failed."
                )

                report.diagnosis_status = "failed"
                report.missing_evidence.append(report.localization_note)

                return report

            report.root_cause = root_cause

            try:

                root_cause.counterfactual_results = (
                    CounterfactualAnalyzer(
                        counterfactual_config
                    ).analyze(
                        prepared,
                        root_cause.ranked_samples,
                        baseline=baseline,
                        max_attempts=budget.max_counterfactual_attempts,
                        can_continue=can_continue,
                    )
                )

            except Exception:

                logging.getLogger(__name__).exception(
                    "Sample-removal replay failed at step %s",
                    step,
                )

                report.localization_note = (
                    "Replay verified the boundary. "
                    "Sample-removal analysis failed."
                )

                report.diagnosis_status = "partial"
                report.missing_evidence.append(report.localization_note)
                rank_causes(root_cause, baseline.metrics, [*baseline.anomalies, *preceding_anomalies])
                return report

            attempts = sum(result.replay_attempts for result in root_cause.counterfactual_results)
            report.investigation_budget["counterfactual_attempts"] = attempts
            if any(
                result.outcome in {
                    "disappeared",
                    "improved",
                }
                for result in root_cause.counterfactual_results
            ):

                root_cause.supporting_evidence.append(
                    "At least one sample removal reduced "
                    "the stopping evidence in this replay."
                )

                root_cause.recommended_actions.append(
                    "Repeat the comparison on other batches or seeds."
                )

            rank_causes(root_cause, baseline.metrics, [*baseline.anomalies, *preceding_anomalies])
            if not root_cause.ranked_samples:
                report.missing_evidence.append("Per-sample ranking has no available rows.")
            if any(trial.control is None and trial.outcome != "skipped" for trial in root_cause.counterfactual_results):
                report.missing_evidence.append("Some sample removals have no matched control.")
            if any(trial.outcome in {"unavailable", "skipped"} for trial in root_cause.counterfactual_results):
                report.missing_evidence.append("Some candidate interventions could not be evaluated.")
            exhausted = not can_continue() or bool(root_cause.gradient_statistics.get("gradient_budget_exhausted"))
            if exhausted:
                report.missing_evidence.append("The diagnosis time budget limited additional evidence.")
            if root_cause.suspicious_sample_ids and attempts >= budget.max_counterfactual_attempts:
                report.missing_evidence.append("The configured counterfactual replay limit was reached.")
            report.diagnosis_status = "budget_exhausted" if exhausted else "completed"

            return report

    except ReplayBoundaryError as error:

        status = "inconsistent_replay"
        note = str(error)

    except (CheckpointIntegrityError, CheckpointReplayDistanceError) as error:

        status = "inconclusive"
        note = str(error)

    except ReplayBudgetExceeded as error:

        status = "replay_budget_exhausted"
        note = str(error)

    except FileNotFoundError:

        status = "unavailable"

        note = (
            "A checkpoint or replay input "
            "was unavailable."
        )

    except Exception:

        logging.getLogger(__name__).exception(
            "Restored batch investigation failed at step %s",
            step,
        )

        status = "investigation_error"

        note = (
            "Investigation failed. "
            "See the training log for details."
        )

    return attach_performance(
        _unverified(
            observed,
            localization,
            status,
            note,
        )
    )


def diagnose_stop(
    replay: ReplayEngine | None,
    observed: StepObservation,
    *,
    root_cause_config: RootCauseConfig | None = None,
    counterfactual_config: CounterfactualConfig | None = None,
    diagnosis_budget: DiagnosisBudget | None = None,
    preceding_anomalies: tuple[AnomalyReport, ...] = (),
    progress: Callable[[str], None] | None = None,
    replay_strategy: ReplayStrategy | str = ReplayStrategy.BINARY,
    replay_cost_model: ReplayCostModel | None = None,
    checkpoint_interval: int = 25,
    use_trusted_prefix: bool = False,
    diagnose: bool = True,
) -> DiagnosticReport:
    """Retain detection evidence when investigation cannot finish."""

    budget = DiagnosisBudget() if diagnosis_budget is None else diagnosis_budget

    if replay is None:

        report = _unverified(
            observed,
            BisectionResult(False),
            "unavailable",
            "No replay batch source was provided.",
        )
        report.preceding_anomalies = list(preceding_anomalies)
        report.investigation_budget = _budget_details(None, budget)
        report.missing_evidence.append(report.localization_note)
        return report

    try:

        return investigate_failure(
            replay,
            observed,
            root_cause_config=root_cause_config,
            counterfactual_config=counterfactual_config,
            diagnosis_budget=budget,
            preceding_anomalies=preceding_anomalies,
            progress=progress,
            replay_strategy=replay_strategy,
            replay_cost_model=replay_cost_model,
            checkpoint_interval=checkpoint_interval,
            use_trusted_prefix=use_trusted_prefix,
            diagnose=diagnose,
        )

    except FileNotFoundError:

        status = "unavailable"

        note = (
            "A checkpoint or replay input was unavailable."
        )

    except ReplayBudgetExceeded as error:

        status = "replay_budget_exhausted"

        note = str(error)

    except Exception:

        logging.getLogger(__name__).exception(
            "Investigation failed at step %s",
            observed.metrics.step,
        )

        status = "investigation_error"

        note = (
            "Investigation failed. "
            "See the training log for details."
        )

    report = _unverified(
        observed,
        BisectionResult(False),
        status,
        note,
    )
    report.preceding_anomalies = list(preceding_anomalies)
    report.investigation_budget = _budget_details(replay, budget)
    report.missing_evidence.append(note)
    return report


def _budget_details(replay: ReplayEngine | None, budget: DiagnosisBudget):
    return {
        "max_replayed_steps": getattr(replay, "max_replayed_steps", None),
        "max_seconds": budget.max_seconds,
        "max_counterfactual_attempts": budget.max_counterfactual_attempts,
        "counterfactual_attempts": 0,
    }


def _unverified(
    observed: StepObservation,
    localization: BisectionResult,
    status: str,
    note: str,
) -> DiagnosticReport:
    """Preserve evidence without publishing an unverified boundary."""

    localization = replace(
        localization,
        failure_found=False,
        first_failing_step=None,
        last_healthy_step=None,
    )

    return DiagnosticReport(
        observed.metrics,
        observed.anomalies,
        localization,
        localization_status=status,
        localization_note=note,
    )
