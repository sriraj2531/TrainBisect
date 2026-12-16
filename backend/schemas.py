from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class APIModel(BaseModel):
    """Base configuration shared by API schemas."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class HealthResponse(APIModel):
    """Response returned by the health endpoint."""

    status: Literal["healthy"]
    service: str


class MessageResponse(APIModel):
    """Generic response containing a message."""

    message: str


class BisectionRequest(APIModel):
    """Request containing the bounds for failure localization."""

    start_step: int = Field(
        default=0,
        ge=0,
        description="Lower boundary of the search interval.",
    )

    end_step: int = Field(
        gt=0,
        description="Upper boundary of the search interval.",
    )

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.end_step <= self.start_step:
            raise ValueError(
                "end_step must be greater than start_step"
            )

        return self
    

class RunSummary(APIModel):
    """Summary of an available training run."""

    run_id: str
    has_metrics: bool
    has_anomalies: bool
    has_report: bool
    checkpoint_count: int = Field(ge=0)


class RunListResponse(APIModel):
    """Response containing available training runs."""

    total: int = Field(ge=0)
    runs: list[RunSummary]


class ComparedRun(APIModel):
    """Run-level evidence included in a comparison."""

    run_id: str
    phase: str
    detector_mode: str | None
    experiment_id: str | None
    recorded_steps: int | None = Field(ge=0)
    latest_step: int | None = Field(ge=1)
    latest_loss: float | None
    latest_global_gradient_norm: float | None = Field(ge=0)
    latest_learning_rates: list[float | None] | None
    recorded_anomalies: int | None = Field(ge=0)
    checkpoint_count: int = Field(ge=0)
    detected_step: int | None = Field(ge=1)
    localization_status: str | None
    last_healthy_step: int | None = Field(ge=0)
    first_failing_step: int | None = Field(ge=1)
    replay_strategy: str | None
    replayed_steps: int | None = Field(ge=0)
    checkpoint_restorations: int | None = Field(ge=0)
    localization_duration_ms: float | None = Field(ge=0)


class RunComparison(APIModel):
    left: ComparedRun
    right: ComparedRun


class BisectionResponse(APIModel):
    """Result of failure localization."""

    failure_found: bool
    first_failing_step: int | None = Field(default=None, ge=0)
    last_healthy_step: int | None = Field(default=None, ge=0)
    iterations: int = Field(ge=0)
    replay_count: int = Field(ge=0)
    replayed_steps: int = Field(ge=0)


class ErrorResponse(APIModel):
    """Standard API error response."""

    detail: str
    

class DashboardSummary(APIModel):
    """Aggregate statistics for the dashboard."""

    total_runs: int = Field(ge=0)
    runs_with_metrics: int = Field(ge=0)
    runs_with_anomalies: int = Field(ge=0)
    runs_with_reports: int = Field(ge=0)
    total_checkpoints: int = Field(ge=0)


class DashboardResponse(APIModel):
    """Complete dashboard overview response."""

    summary: DashboardSummary
    runs: list[RunSummary]
    supported_experiments: list[str]


class LossPoint(APIModel):
    step: int = Field(ge=1)
    epoch: int | None = Field(default=None, ge=1)
    loss: float | None
    non_finite_kind: Literal["nan", "inf", "-inf"] | None = None


class LossHistory(APIModel):
    run_id: str
    points: list[LossPoint]


class GradientPoint(APIModel):
    step: int = Field(ge=1)
    epoch: int | None = Field(default=None, ge=1)
    global_norm: float | None
    parameter_norms: dict[str, float | None]
    non_finite_parameters: list[str]


class GradientHistory(APIModel):
    run_id: str
    points: list[GradientPoint]


class RankedSample(APIModel):
    sample_id: int
    batch_index: int | None = Field(default=None, ge=0)
    rank: int = Field(ge=1)
    loss: float | None
    gradient_norm: float | None
    suspicion_score: float
    explanation: str | None = None


class SuspiciousSamples(APIModel):
    run_id: str
    detected_step: int | None = Field(default=None, ge=1)
    suspicious_sample_ids: list[int]
    samples: list[RankedSample]
    non_finite_values: dict[str, Literal["nan", "inf", "-inf"]]


class BenchmarkSummary(APIModel):
    benchmark_id: str
    title: str


class InvestigationStage(APIModel):
    stage: str
    step: int = Field(ge=1)


class RunStatus(APIModel):
    run_id: str
    phase: Literal["unknown", "running", "investigating", "completed", "stopped", "failed"]
    detector_mode: str | None
    detector_config: dict | None
    experiment_id: str | None
    last_completed_step: int | None = Field(ge=0)
    current_step: int | None = Field(ge=0)
    current_epoch: int | None = Field(ge=1)
    detected_step: int | None = Field(ge=1)
    checkpoint_count: int = Field(ge=0)
    checkpoints: list[str]
    selected_checkpoint: str | None
    investigation_stages: list[InvestigationStage]
    localization_status: str | None
    diagnosis_status: str | None
    diagnosis_seconds: float | None
    has_report: bool
    monitoring_mode: str | None = None
    monitoring_preset: Literal["lite", "balanced", "full"] | None = None
    monitoring_tier: Literal["lightweight", "enhanced", "diagnosis"] | None = None
    tier_events: list[dict] | None = None
    monitoring_signals: dict[str, int] | None = None
    runtime: dict | None = None
    fault_step: int | None = None
    error: str | None = None


class StartRunRequest(APIModel):
    model: Literal["mlp", "cnn"] = "mlp"
    detector: Literal["v1", "v2", "v3", "v5", "v6", "v7"] = "v3"
    steps: int = Field(default=24, ge=4, le=150)
    seed: int = Field(default=42, ge=0, le=2**32 - 2)
    fault: Literal["nan", "inf", "abnormal"] | None = None
    monitoring: dict | None = None
    monitoring_preset: Literal["lite", "balanced", "full"] | None = None
    rules: dict | None = None
    hybrid_monitoring: dict | None = None
    checkpoint_strategy: Literal["fixed_sync", "fixed_async", "adaptive_sync", "adaptive_async"] = "fixed_sync"
    checkpoint_interval: int = Field(default=8, ge=1, le=150)
    checkpoint_min_interval: int = Field(default=1, ge=1, le=150)
    checkpoint_max_interval: int = Field(default=25, ge=1, le=150)
    checkpoint_max_count: int | None = Field(default=6, ge=2, le=150)
    checkpoint_storage_bytes: int | None = Field(default=128 * 1024**2, gt=0, le=512 * 1024**2)
    checkpoint_snapshot_bytes: int | None = Field(default=None, gt=0, le=512 * 1024**2)
    writer_queue_size: int = Field(default=2, ge=1, le=4)
    replay_strategy: Literal["binary", "sequential", "auto"] = "binary"
    replay_max_distance: int | None = Field(default=None, gt=0, le=150)
    replay_budget: int = Field(default=1000, ge=1, le=10000)
    diagnostic_mode: Literal["on_demand", "localization"] = "on_demand"


class StartedRun(APIModel):
    run_id: str
