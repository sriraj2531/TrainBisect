"""Read-only investigation views over the artifact formats used by training."""

from collections.abc import Callable, Iterable, Iterator
from itertools import islice
import math
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError

from .config import MAX_PAGE_OFFSET, MAX_PAGE_SIZE
from .schemas import (
    BenchmarkSummary, ComparedRun, ErrorResponse, GradientHistory, LossHistory,
    RunComparison, RunStatus, SuspiciousSamples,
)
from .services import ArtifactNotFoundError, ArtifactReadError, PROJECT_ROOT, RunNotFoundError, RunService


_BENCHMARKS = {
    "day6": ("Day 6 fault evaluation", "day6_cpu_evaluation.json"),
    "detection-v1": ("Frozen V1 detector evaluation", "detection_baseline.json"),
    "detection-v2": ("Frozen V2 detector evaluation", "detection_adaptive.json"),
    "detection-v3": ("Frozen V3 detector evaluation", "detection_hybrid.json"),
    "day7": ("Day 7 detector comparison", "day7_benchmark.json"),
    "day8": ("Day 8 integration verification", "day8_integration_results.json"),
    "day12-cpu": ("Day 12 held-out CPU comparison", "day12/cpu/summary.json"),
}
_RESULTS = PROJECT_ROOT / "docs" / "results"
_ERRORS = {404: {"model": ErrorResponse}, 500: {"model": ErrorResponse}}


def filter_rows(
    source: Iterable[dict],
    start_step: int | None,
    end_step: int | None,
    *,
    filename: str,
    fields: dict[str, str | None] | None = None,
) -> Iterator[dict]:
    if start_step is not None and end_step is not None and end_step < start_step:
        raise HTTPException(422, "end_step must be greater than or equal to start_step")

    filters = {key: value for key, value in (fields or {}).items() if value is not None}
    for row in source:
        if start_step is not None or end_step is not None:
            step = row.get("step")
            if type(step) is not int or step < 1:
                raise ArtifactReadError(f"Invalid step in {filename}")
            if (start_step is not None and step < start_step) or (end_step is not None and step > end_step):
                continue
        if any(row.get(key) != value for key, value in filters.items()):
            continue
        yield row


def compare_run(run_id: str, service: RunService) -> ComparedRun:
    status = service.get_status(run_id)
    run = service.get_run(run_id)
    latest = {}
    recorded_steps = None
    if run["has_metrics"]:
        recorded_steps = 0
        for row in filter_rows(service.iter_metrics(run_id), 1, None, filename="metrics.jsonl"):
            recorded_steps += 1
            if row["step"] >= latest.get("step", 0):
                latest = row

    anomalies = sum(1 for _ in service.iter_anomalies(run_id)) if run["has_anomalies"] else None
    report = service.get_report(run_id) if run["has_report"] else {}
    localization = report.get("localization") or {}
    performance = report.get("replay_performance") or {}
    if not isinstance(localization, dict) or not isinstance(performance, dict):
        raise ArtifactReadError("Invalid replay evidence in diagnostic.json")
    localization_status = report.get("localization_status", status["localization_status"])
    verified = localization_status == "verified" and localization.get("failure_found") is True
    latest_gradient_norm = (
        _gradient_point(latest)["global_norm"]
        if latest.get("parameters") is not None or latest.get("global_grad_norm") is not None else None
    )
    try:
        return ComparedRun.model_validate({
            "run_id": run_id,
            "phase": status["phase"],
            "detector_mode": status["detector_mode"],
            "experiment_id": status["experiment_id"] or latest.get("run_id"),
            "recorded_steps": recorded_steps,
            "latest_step": latest.get("step"),
            "latest_loss": latest.get("loss"),
            "latest_global_gradient_norm": latest_gradient_norm,
            "latest_learning_rates": latest.get("learning_rates"),
            "recorded_anomalies": anomalies,
            "checkpoint_count": run["checkpoint_count"],
            "detected_step": report.get("detected_step", status["detected_step"]),
            "localization_status": localization_status,
            "last_healthy_step": localization.get("last_healthy_step") if verified else None,
            "first_failing_step": localization.get("first_failing_step") if verified else None,
            "replay_strategy": performance.get("selected_strategy"),
            "replayed_steps": performance.get("replayed_steps"),
            "checkpoint_restorations": performance.get("checkpoint_restorations"),
            "localization_duration_ms": performance.get("localization_duration_ms"),
        })
    except ValidationError as error:
        raise ArtifactReadError("Invalid comparison data in stored artifacts") from error


def _loss_point(row: dict) -> dict:
    markers = row.get("non_finite_values", {})
    if not isinstance(markers, dict):
        raise ArtifactReadError("Invalid non-finite metadata in metrics.jsonl")
    return {
        "step": row["step"], "epoch": row.get("epoch"), "loss": row.get("loss"),
        "non_finite_kind": markers.get("/loss"),
    }


def _gradient_point(row: dict) -> dict:
    parameters = row.get("parameters", {})
    if not isinstance(parameters, dict) or any(not isinstance(value, dict) for value in parameters.values()):
        raise ArtifactReadError("Invalid parameters in metrics.jsonl")
    markers = row.get("non_finite_values", {})
    if not isinstance(markers, dict):
        raise ArtifactReadError("Invalid non-finite metadata in metrics.jsonl")
    norms = {}
    non_finite = []
    available = []
    for key, value in parameters.items():
        norm = value.get("gradient_norm")
        if norm is not None and (type(norm) not in {int, float} or norm < 0):
            raise ArtifactReadError("Invalid gradient norm in metrics.jsonl")
        norms[key] = norm
        field = key.replace("~", "~0").replace("/", "~1")
        if (
            value.get("gradient_has_nan", False) or value.get("gradient_has_inf", False)
            or f"/parameters/{field}/gradient_norm" in markers
        ):
            non_finite.append(key)
        elif norm is not None:
            available.append(norm)
    reported_norm = row.get("global_grad_norm")
    if reported_norm is not None and (type(reported_norm) not in {int, float} or reported_norm < 0):
        raise ArtifactReadError("Invalid global gradient norm in metrics.jsonl")
    try:
        global_norm = None
        if not non_finite and "/global_grad_norm" not in markers:
            global_norm = reported_norm
            if global_norm is None and available:
                global_norm = math.hypot(*available)
        if global_norm is not None and not math.isfinite(global_norm):
            global_norm = None
    except OverflowError as error:
        raise ArtifactReadError("Gradient norm is outside the numeric range in metrics.jsonl") from error
    return {
        "step": row["step"], "epoch": row.get("epoch"),
        "global_norm": global_norm,
        "parameter_norms": norms, "non_finite_parameters": non_finite,
    }


def investigation_router(get_run_service: Callable[[], RunService]) -> APIRouter:
    """Share the existing run dependency and its artifact access policy."""
    router = APIRouter()
    RunDependency = Annotated[RunService, Depends(get_run_service)]
    Start = Annotated[int, Query(ge=1)]
    End = Annotated[int | None, Query(ge=1)]
    Limit = Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)]
    Offset = Annotated[int, Query(ge=0, le=MAX_PAGE_OFFSET)]

    @router.get("/api/runs/{run_id}/compare", response_model=RunComparison, tags=["Training Runs"], responses=_ERRORS)
    def get_comparison(run_id: str, other_run_id: Annotated[str, Query(min_length=1)],
                       service: RunDependency) -> RunComparison:
        left = service.get_run_directory(run_id)
        right = service.get_run_directory(other_run_id)
        try:
            same_run = left.samefile(right)
        except OSError as error:
            raise RunNotFoundError("A training run was not found") from error
        if same_run:
            raise HTTPException(422, "Choose two different training runs")
        return RunComparison(left=compare_run(run_id, service), right=compare_run(other_run_id, service))

    @router.get("/api/runs/{run_id}/status", response_model=RunStatus, response_model_exclude_unset=True,
                tags=["Training Artifacts"], responses=_ERRORS)
    def get_status(run_id: str, service: RunDependency) -> RunStatus:
        try:
            return RunStatus.model_validate(service.get_status(run_id))
        except ValidationError as error:
            raise ArtifactReadError("Invalid training status in status.json") from error

    @router.get("/api/runs/{run_id}/loss", response_model=LossHistory, tags=["Training Artifacts"], responses=_ERRORS)
    def get_loss(
        run_id: str, service: RunDependency, start_step: Start = 1, end_step: End = None, limit: Limit = 5000,
        offset: Offset = 0,
    ) -> LossHistory:
        rows = filter_rows(service.iter_metrics(run_id), start_step, end_step, filename="metrics.jsonl")
        points = [_loss_point(row) for row in islice(rows, offset, offset + limit)]
        try:
            return LossHistory.model_validate({"run_id": run_id, "points": points})
        except ValidationError as error:
            raise ArtifactReadError("Invalid loss history in metrics.jsonl") from error

    @router.get("/api/runs/{run_id}/gradients", response_model=GradientHistory,
                tags=["Training Artifacts"], responses=_ERRORS)
    def get_gradients(
        run_id: str, service: RunDependency, start_step: Start = 1, end_step: End = None, limit: Limit = 5000,
        offset: Offset = 0,
    ) -> GradientHistory:
        rows = filter_rows(service.iter_metrics(run_id), start_step, end_step, filename="metrics.jsonl")
        points = [_gradient_point(row) for row in islice(rows, offset, offset + limit)]
        try:
            return GradientHistory.model_validate({"run_id": run_id, "points": points})
        except ValidationError as error:
            raise ArtifactReadError("Invalid gradient history in metrics.jsonl") from error

    @router.get("/api/runs/{run_id}/samples", response_model=SuspiciousSamples,
                tags=["Training Artifacts"], responses=_ERRORS)
    def get_samples(run_id: str, service: RunDependency, limit: Limit = 100, offset: Offset = 0) -> SuspiciousSamples:
        report = service.get_report(run_id)
        root_cause = report.get("root_cause")
        if root_cause is None:
            root_cause = {}
        if not isinstance(root_cause, dict):
            raise ArtifactReadError("Invalid root cause in diagnostic.json")
        rows = root_cause.get("ranked_samples", [])
        if not isinstance(rows, list):
            raise ArtifactReadError("Invalid ranked samples in diagnostic.json")
        markers = root_cause.get("non_finite_values", {})
        if not isinstance(markers, dict):
            raise ArtifactReadError("Invalid non-finite metadata in diagnostic.json")
        page = rows[offset:offset + limit]
        sample_markers = {
            f"/samples/{index}/{field}": markers[f"/ranked_samples/{offset + index}/{field}"]
            for index, _ in enumerate(page)
            for field in ("loss", "gradient_norm")
            if f"/ranked_samples/{offset + index}/{field}" in markers
        }
        try:
            return SuspiciousSamples.model_validate({
                "run_id": run_id, "detected_step": report.get("detected_step"),
                "suspicious_sample_ids": root_cause.get("suspicious_sample_ids", []), "samples": page,
                "non_finite_values": sample_markers,
            })
        except ValidationError as error:
            raise ArtifactReadError("Invalid suspicious sample data in diagnostic.json") from error

    @router.get("/api/benchmarks", response_model=list[BenchmarkSummary], tags=["Benchmarks"])
    def list_benchmarks() -> list[BenchmarkSummary]:
        return [
            BenchmarkSummary(benchmark_id=key, title=title)
            for key, (title, name) in _BENCHMARKS.items() if (_RESULTS / name).is_file()
        ]

    @router.get("/api/benchmarks/{benchmark_id}", response_model=dict[str, Any],
                tags=["Benchmarks"], responses=_ERRORS)
    def get_benchmark(benchmark_id: str) -> dict[str, Any]:
        entry = _BENCHMARKS.get(benchmark_id)
        if entry is None or not (_RESULTS / entry[1]).is_file():
            raise ArtifactNotFoundError("Benchmark is unavailable")
        return RunService._read_json(_RESULTS / entry[1])

    return router
