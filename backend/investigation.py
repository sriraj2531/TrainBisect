"""Read-only investigation views over the artifact formats used by training."""

from collections.abc import Callable, Iterator
import math
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import ValidationError

from .schemas import BenchmarkSummary, ErrorResponse, GradientHistory, LossHistory, RunStatus, SuspiciousSamples
from .services import ArtifactNotFoundError, ArtifactReadError, PROJECT_ROOT, RunService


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


def _history_rows(
    source: list[dict], start_step: int, end_step: int | None, limit: int,
) -> Iterator[dict]:
    if end_step is not None and end_step < start_step:
        raise HTTPException(422, "end_step must be greater than or equal to start_step")
    emitted = 0
    for row in source:
        step = row.get("step")
        if type(step) is not int or step < 1:
            raise ArtifactReadError("Invalid step in metrics.jsonl")
        if step < start_step or end_step is not None and step > end_step:
            continue
        yield row
        emitted += 1
        if emitted == limit:
            break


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
    try:
        global_norm = math.hypot(*available) if available and not non_finite else None
    except OverflowError as error:
        raise ArtifactReadError("Gradient norm is outside the numeric range in metrics.jsonl") from error
    return {
        "step": row["step"], "epoch": row.get("epoch"),
        "global_norm": global_norm if global_norm is not None and math.isfinite(global_norm) else None,
        "parameter_norms": norms, "non_finite_parameters": non_finite,
    }


def investigation_router(get_run_service: Callable[[], RunService]) -> APIRouter:
    """Share the existing run dependency and its artifact access policy."""
    router = APIRouter()
    RunDependency = Annotated[RunService, Depends(get_run_service)]
    Start = Annotated[int, Query(ge=1)]
    End = Annotated[int | None, Query(ge=1)]
    Limit = Annotated[int, Query(ge=1, le=5000)]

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
    ) -> LossHistory:
        points = [_loss_point(row) for row in _history_rows(service.get_metrics(run_id), start_step, end_step, limit)]
        try:
            return LossHistory.model_validate({"run_id": run_id, "points": points})
        except ValidationError as error:
            raise ArtifactReadError("Invalid loss history in metrics.jsonl") from error

    @router.get("/api/runs/{run_id}/gradients", response_model=GradientHistory,
                tags=["Training Artifacts"], responses=_ERRORS)
    def get_gradients(
        run_id: str, service: RunDependency, start_step: Start = 1, end_step: End = None, limit: Limit = 5000,
    ) -> GradientHistory:
        points = [_gradient_point(row) for row in _history_rows(service.get_metrics(run_id), start_step, end_step, limit)]
        try:
            return GradientHistory.model_validate({"run_id": run_id, "points": points})
        except ValidationError as error:
            raise ArtifactReadError("Invalid gradient history in metrics.jsonl") from error

    @router.get("/api/runs/{run_id}/samples", response_model=SuspiciousSamples,
                tags=["Training Artifacts"], responses=_ERRORS)
    def get_samples(run_id: str, service: RunDependency, limit: Limit = 100) -> SuspiciousSamples:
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
        sample_markers = {
            f"/samples/{index}/{field}": markers[f"/ranked_samples/{index}/{field}"]
            for index, _ in enumerate(rows[:limit])
            for field in ("loss", "gradient_norm")
            if f"/ranked_samples/{index}/{field}" in markers
        }
        try:
            return SuspiciousSamples.model_validate({
                "run_id": run_id, "detected_step": report.get("detected_step"),
                "suspicious_sample_ids": root_cause.get("suspicious_sample_ids", []), "samples": rows[:limit],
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
