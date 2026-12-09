"""Structured reports for training failures and their investigation."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

from .bisect import BisectionResult
from .schemas import AnomalyReport, JSONValue, Severity, TrainingMetrics, json_payload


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

    def to_dict(self) -> dict[str, JSONValue]:
        return json_payload(asdict(self))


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
    counterfactual_results: list[CounterfactualResult] = field(default_factory=list)
    cause_category: str = "inconclusive"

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

    def to_dict(self):
        """Convert the diagnostic report into a dictionary."""
        payload = {
            "run_id": self.metrics.run_id,
            "detected_step": self.metrics.step,
            "metrics": self.metrics.to_dict(),
            "anomalies": [anomaly.to_dict() for anomaly in self.anomalies],
            "localization": asdict(self.localization),
        }
        if self.root_cause is not None:
            payload["root_cause"] = self.root_cause.to_dict()
        if self.localization_status is not None:
            payload["localization_status"] = self.localization_status
        if self.localization_note is not None:
            payload["localization_note"] = self.localization_note
        return payload

    def save(self, path):
        """Export the diagnostic report to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return path
