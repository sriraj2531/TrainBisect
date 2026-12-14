"""Verify a localized failure and coordinate diagnostic evidence."""

from collections.abc import Callable
from dataclasses import replace
import logging

from .bisect import BisectionEngine, BisectionResult, ProbeResult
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

from .replay_probe import ReplayProbe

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


def _localize_binary(
    replay: ReplayEngine,
    observed: StepObservation,
    progress: Callable[[str], None] | None = None,
) -> tuple[BisectionResult, str, str | None]:
    """Preserve the original verified bisection workflow."""

    step = observed.metrics.step

    probe = ReplayProbe(replay)

    outcomes: dict[int, bool] = {}

    def track_probe(target: int) -> ProbeResult:

        result = probe(target)

        outcomes[target] = result.failure_found

        return result

    try:

        localization = BisectionEngine(
            track_probe
        ).bisect(0, step)

    except ValueError:

        if not outcomes.get(0):
            raise

        return (
            BisectionResult(
                False,
                replay_count=1,
            ),
            "inconsistent_replay",
            "Bisection was stopped because replay "
            "marked checkpoint 0 as failing.",
        )

    # Independently verify the first failure from
    # the original checkpoint.
    if progress is not None:
        progress("verifying_replay")

    anchored = replay.replay_to(
        step,
        from_initial=True,
    )

    first = anchored.first_anomaly

    if first is None and not localization.failure_found:

        return (
            localization,
            "not_reproduced",
            "Neither bisection nor replay from checkpoint "
            "zero reproduced the observed failure.",
        )

    if (
        first != step
        or localization.first_failing_step != first
        or any(
            outcome != (
                first is not None and target >= first
            )
            for target, outcome in outcomes.items()
        )
    ):

        return (
            localization,
            "inconsistent_replay",
            "Observed training and replay disagreed "
            "on the first failing step or a bisection probe.",
        )

    return localization, "verified", None


def investigate_failure(
    replay: ReplayEngine,
    observed: StepObservation,
    *,
    root_cause_config: RootCauseConfig | None = None,
    counterfactual_config: CounterfactualConfig | None = None,
    progress: Callable[[str], None] | None = None,
    replay_strategy: ReplayStrategy | str = ReplayStrategy.BINARY,
    replay_cost_model: ReplayCostModel | None = None,
    checkpoint_interval: int = 25,
) -> DiagnosticReport:

    """Localize and investigate a reproducible training failure."""

    step = observed.metrics.step

    strategy = ReplayStrategy(replay_strategy)

    cost_model = (
        replay_cost_model
        if replay_cost_model is not None
        else ReplayCostModel(
            restore_ms=8.0,
            step_ms=1.0,
        )
    )

    def execute_localization():

        if strategy == ReplayStrategy.BINARY:

            return _localize_binary(
                replay,
                observed,
                progress,
            )

        if progress is not None:

            progress("verifying_replay")

        result = localize_verified(
            replay,
            step,
            checkpoint_interval=checkpoint_interval,
            cost_model=cost_model,
            strategy=strategy,
        )

        return (
            result.localization,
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

                return attach_performance(
                    _unverified(
                        observed,
                        localization,
                        "inconsistent_replay",
                        "The restored batch did not reproduce "
                        "the recorded metrics and anomaly reports.",
                    )
                )

            report = DiagnosticReport(
                observed.metrics,
                observed.anomalies,
                localization,
                localization_status="verified",
            )

            attach_performance(report)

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
                )

            except AnalysisUnavailable as error:

                report.localization_note = (
                    "Per-sample analysis was unavailable. "
                    f"{error}"
                )

                report.diagnosis_status = "unavailable"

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

                return report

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

            report.diagnosis_status = "completed"

            return report

    except ReplayBoundaryError as error:

        status = "inconsistent_replay"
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
    progress: Callable[[str], None] | None = None,
    replay_strategy: ReplayStrategy | str = ReplayStrategy.BINARY,
    replay_cost_model: ReplayCostModel | None = None,
    checkpoint_interval: int = 25,
) -> DiagnosticReport:
    """Retain detection evidence when investigation cannot finish."""

    if replay is None:

        return _unverified(
            observed,
            BisectionResult(False),
            "unavailable",
            "No replay batch source was provided.",
        )

    try:

        return investigate_failure(
            replay,
            observed,
            root_cause_config=root_cause_config,
            counterfactual_config=counterfactual_config,
            progress=progress,
            replay_strategy=replay_strategy,
            replay_cost_model=replay_cost_model,
            checkpoint_interval=checkpoint_interval,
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

    return _unverified(
        observed,
        BisectionResult(False),
        status,
        note,
    )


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