"""Structured reports for training failures and their investigation."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from html import escape
import json
from pathlib import Path
import re

from .bisect import BisectionResult

from .replay_performance import ReplayPerformance

from .schemas import (
    AnomalyReport,
    JSONValue,
    Severity,
    TrainingMetrics,
    json_payload,
)


@dataclass
class SampleEvidence:

    sample_id: int
    batch_index: int
    loss: float
    gradient_norm: float | None
    suspicion_score: float
    rank: int
    explanation: str


@dataclass
class LayerEvidence:

    layer_name: str
    gradient_norm: float | None
    has_nan: bool
    has_inf: bool
    exploding_gradient: bool
    vanishing_gradient: bool
    severity: Severity
    sample_gradient_evidence: list[dict[str, JSONValue]]
    evidence: list[str]


@dataclass
class BatchReplayEvidence:

    batch_size: int
    loss: float
    gradient_norm: float | None
    comparison_loss: float
    comparison_gradient_norm: float | None
    anomaly_types: list[str]
    failure_types: list[str]


@dataclass
class CounterfactualResult:

    removed_sample_id: int
    batch_index: int
    outcome: str
    baseline: BatchReplayEvidence | None
    counterfactual: BatchReplayEvidence | None
    explanation: str
    control: BatchReplayEvidence | None = None
    control_sample_id: int | None = None
    control_outcome: str | None = None
    replay_attempts: int = 0

    def to_dict(self) -> dict[str, JSONValue]:

        return json_payload(asdict(self))


@dataclass
class CauseCandidate:
    """A qualified diagnostic lead and the measurements behind it."""

    category: str
    summary: str
    supporting_evidence: list[str]
    conflicting_evidence: list[str]
    recommended_actions: list[str]
    status: str = "suspected"
    rank: int = 0


@dataclass
class RootCauseReport:

    run_id: str | None
    anomaly_type: str | None
    detected_step: int | None
    batch_id: int | str | None

    suspicious_sample_ids: list[int]

    ranked_samples: list[SampleEvidence]

    problematic_layers: list[LayerEvidence]

    gradient_statistics: dict[str, JSONValue]

    severity: Severity | None

    suspected_root_cause: str

    supporting_evidence: list[str]

    recommended_actions: list[str]

    counterfactual_results: list[
        CounterfactualResult
    ] = field(default_factory=list)

    cause_category: str = "inconclusive"
    ranked_causes: list[CauseCandidate] = field(default_factory=list)
    abstention_reason: str | None = None

    def to_dict(self) -> dict[str, JSONValue]:

        return json_payload(asdict(self))


@dataclass
class DiagnosticReport:
    """Store the diagnostic information of a training failure."""

    metrics: TrainingMetrics

    anomalies: list[AnomalyReport]

    localization: BisectionResult

    root_cause: RootCauseReport | None = None

    localization_status: str | None = None

    localization_note: str | None = None

    diagnosis_status: str | None = None

    preceding_anomalies: list[
        AnomalyReport
    ] = field(default_factory=list)

    # Optional performance metadata preserves
    # compatibility with existing report constructors.
    replay_performance: ReplayPerformance | None = None
    replay_fidelity: dict[str, JSONValue] | None = None
    investigation_budget: dict[str, JSONValue] | None = None
    missing_evidence: list[str] = field(default_factory=list)

    def to_dict(self):
        """Convert the diagnostic report into a dictionary."""

        payload = {
            "run_id": self.metrics.run_id,

            "detected_step": self.metrics.step,

            "metrics": self.metrics.to_dict(),

            "anomalies": [
                anomaly.to_dict()
                for anomaly in self.anomalies
            ],

            "localization": asdict(self.localization),
        }

        if self.root_cause is not None:

            payload["root_cause"] = (
                self.root_cause.to_dict()
            )

        if self.localization_status is not None:

            payload["localization_status"] = (
                self.localization_status
            )

            payload["investigation"] = (
                self._investigation_summary()
            )

        if self.localization_note is not None:

            payload["localization_note"] = (
                self.localization_note
            )

        if self.diagnosis_status is not None:

            payload["diagnosis_status"] = (
                self.diagnosis_status
            )

        if self.preceding_anomalies:

            payload["preceding_anomalies"] = [
                anomaly.to_dict()
                for anomaly in self.preceding_anomalies
            ]

        if self.replay_performance is not None:

            payload["replay_performance"] = (
                self.replay_performance.to_dict()
            )

        if self.replay_fidelity is not None:
            payload["replay_fidelity"] = self.replay_fidelity
        if self.investigation_budget is not None:
            payload["investigation_budget"] = self.investigation_budget
        if self.missing_evidence:
            payload["missing_evidence"] = self.missing_evidence

        return payload

    def _investigation_summary(
        self,
    ) -> dict[str, JSONValue]:

        verified = (
            self.localization_status == "verified"
            and self.localization.failure_found
        )

        root = self.root_cause

        uncertainty = "unverified"

        evidence = []

        if verified:

            uncertainty = "limited"

            evidence.append(
                "Checkpoint replay reproduced the first "
                "observable stopping anomaly."
            )

            if (
                root is not None
                and root.cause_category != "inconclusive"
            ):

                uncertainty = "plausible"

                evidence.append(
                    "The diagnostic report includes a "
                    "candidate cause and observed evidence."
                )

                if root.ranked_causes and root.ranked_causes[0].status == "intervention_supported":

                    uncertainty = "supported"

                    evidence.append(
                        "Removing a candidate cleared the stopping condition "
                        "while a matched control removal preserved it."
                    )

        actions = (
            list(root.recommended_actions)
            if root is not None
            else []
        )

        if self.preceding_anomalies:

            evidence.append(
                "A learning-rate shift was recorded shortly "
                "before the stopping anomaly."
            )

            actions.append(
                "Compare the recorded learning-rate shift "
                "with the intended optimizer schedule."
            )

        return {
            "estimated_failure_origin": (
                self.localization.first_failing_step
                if verified
                else None
            ),

            "last_verified_healthy_step": (
                self.localization.last_healthy_step
                if verified
                else None
            ),

            "origin_definition": (
                "First reproducible stopping anomaly. "
                "Causal origin can precede this step."
            ),

            "cause_evidence": uncertainty,

            "evidence_basis": evidence,

            "corrective_actions": actions,
        }

    def save(self, path):
        """Export the diagnostic report to a JSON file."""

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        return path


def _report_section(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _report_items(value: object) -> list | tuple:
    return value if isinstance(value, (list, tuple)) else ()


def _report_text(value: object) -> str:
    if value is None or value == "":
        return "Unavailable"
    if isinstance(value, (list, tuple)):
        return ", ".join(_report_text(item) for item in value) or "Unavailable"
    return " ".join(str(value).splitlines())


def _markdown_literal(value: str) -> str:
    return re.sub(r"([\\`*_{}\[\]()#+.!|~\-$])", r"\\\1", escape(value, quote=False))


def render_report(report: DiagnosticReport | Mapping, format: str = "markdown") -> str:
    """Render a diagnostic summary from a report or an older stored payload."""
    if format not in {"markdown", "html"}:
        raise ValueError("Report format must be markdown or html")
    payload = report.to_dict() if isinstance(report, DiagnosticReport) else report
    root = _report_section(payload.get("root_cause"))
    localization = _report_section(payload.get("localization"))
    fidelity = _report_section(payload.get("replay_fidelity"))
    performance = _report_section(payload.get("replay_performance"))
    budget = _report_section(payload.get("investigation_budget"))
    verified = payload.get("localization_status") == "verified" and localization.get("failure_found") is True
    anomalies = [
        item["anomaly_type"].replace("_", " ") for item in _report_items(payload.get("anomalies"))
        if isinstance(item, Mapping) and isinstance(item.get("anomaly_type"), str)
    ]
    diagnosis = root.get("suspected_root_cause") or "No diagnosis was available."
    candidates = _report_items(root.get("ranked_causes"))
    headline = _report_text(diagnosis)
    top = _report_section(candidates[0]) if candidates else {}
    if anomalies:
        observation = f"Step {_report_text(payload.get('detected_step'))} recorded {_report_text(anomalies)}"
        category = top.get("category")
        if isinstance(category, str):
            support = "has matched intervention evidence" if top.get("status") == "intervention_supported" else "is the leading suspected cause"
            headline = f"{observation}, and {category.replace('_', ' ')} {support}."
        else:
            headline = f"{observation}. {headline}"
    missing = list(_report_items(payload.get("missing_evidence")))
    if payload.get("localization_note"):
        missing.append(payload["localization_note"])
    sections = [
        ("Failure and replay", [
            ("Run", payload.get("run_id")),
            ("Observed symptoms", anomalies),
            ("Localization", payload.get("localization_status")),
            ("First verified failing step", localization.get("first_failing_step") if verified else None),
            ("Last verified healthy step", localization.get("last_healthy_step") if verified else None),
            ("Replay fidelity", fidelity.get("status")),
            ("Fidelity evidence", fidelity.get("basis")),
            ("Strategy", performance.get("selected_strategy")),
            ("Estimated binary time (ms)", performance.get("estimated_binary_cost_ms")),
            ("Estimated sequential time (ms)", performance.get("estimated_sequential_cost_ms")),
            ("Measured localization time (ms)", performance.get("localization_duration_ms")),
            ("Checkpoint restores", performance.get("checkpoint_restorations")),
            ("Replayed steps", performance.get("replayed_steps")),
        ]),
        ("Investigation limits", [
            ("Localization replay step limit", budget.get("max_replayed_steps")),
            ("Diagnosis time limit (seconds)", budget.get("max_seconds")),
            ("Counterfactual replays used", budget.get("counterfactual_attempts")),
            ("Counterfactual replay limit", budget.get("max_counterfactual_attempts")),
            ("Diagnosis status", payload.get("diagnosis_status")),
            ("Missing evidence", list(dict.fromkeys(str(item) for item in missing))),
        ]),
    ]
    for item in candidates:
        candidate = _report_section(item)
        sections.append((f"Candidate {_report_text(candidate.get('rank'))}", [
            ("Category", candidate.get("category")),
            ("Lead", candidate.get("summary")),
            ("Evidence status", candidate.get("status")),
            ("Supporting observations", candidate.get("supporting_evidence")),
            ("Conflicting observations and limitations", candidate.get("conflicting_evidence")),
            ("Manual checks", candidate.get("recommended_actions")),
        ]))
    if not candidates:
        sections.append(("Diagnosis", [
            ("Category", root.get("cause_category")),
            ("Abstention", root.get("abstention_reason")),
            ("Supporting observations", root.get("supporting_evidence")),
            ("Manual checks", root.get("recommended_actions")),
        ]))
    for item in _report_items(root.get("counterfactual_results")):
        trial = _report_section(item)
        sections.append(("Sample-removal replay", [
            ("Outcome", trial.get("outcome")),
            ("Matched control outcome", trial.get("control_outcome")),
            ("Evidence", trial.get("explanation")),
        ]))
    if format == "markdown":
        lines = ["# TrainBisect diagnostic report", "", _markdown_literal(headline)]
        for title, entries in sections:
            lines.extend(("", "## " + _markdown_literal(title), ""))
            lines.extend(f"- **{label}** {_markdown_literal(_report_text(value))}" for label, value in entries)
        return "\n".join(lines) + "\n"
    content = ["<h1>TrainBisect diagnostic report</h1>", f"<p>{escape(headline)}</p>"]
    for title, entries in sections:
        content.extend((f"<h2>{escape(title)}</h2>", "<dl>"))
        content.extend(f"<dt>{escape(label)}</dt><dd>{escape(_report_text(value))}</dd>" for label, value in entries)
        content.append("</dl>")
    return (
        '<!doctype html>\n<html lang="en"><meta charset="utf-8">'
        "<title>TrainBisect diagnostic report</title><main>\n"
        + "\n".join(content) + "\n</main></html>\n"
    )
