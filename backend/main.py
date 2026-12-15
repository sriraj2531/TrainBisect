"""FastAPI application for TrainBisect."""

from fastapi.middleware.cors import CORSMiddleware

from backend.config import (
    API_VERSION,
    ALLOWED_ORIGINS,
)

from backend.schemas import DashboardResponse

from backend.services import DashboardService
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from dataclasses import asdict

from backend.registry import UnsupportedExperimentError
from backend.investigation import investigation_router
from backend.training import training_router

from backend.schemas import (
    HealthResponse,
    MessageResponse,
    RunSummary,
    RunListResponse,
    ErrorResponse,
    BisectionRequest,
    BisectionResponse,
)

from backend.services import (
    RunService,
    RunNotFoundError,
    ArtifactNotFoundError,
    ArtifactReadError,
    DebugService,
    ReplayUnavailableError,
    InvalidReplayRangeError,
    ReplayExecutionError,
    ReplayConsistencyError,
)




app = FastAPI(
    title="TrainBisect API",
    description=(
        "API for debugging machine learning training failures."
    ),
    version=API_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# --------------------------------------------------
# Dependency injection
# --------------------------------------------------

def get_run_service() -> RunService:
    """Provide a RunService instance to API endpoints."""

    return RunService()


RunServiceDependency = Annotated[
    RunService,
    Depends(get_run_service),
]

def get_debug_service(
    service: RunServiceDependency,
) -> DebugService:
    """Provide the debugging service."""

    return DebugService(
        run_service=service,
    )


DebugServiceDependency = Annotated[
    DebugService,
    Depends(get_debug_service),
]

@app.exception_handler(UnsupportedExperimentError)
async def handle_unsupported_experiment(
    request: Request,
    exc: UnsupportedExperimentError,
) -> JSONResponse:

    return JSONResponse(
        status_code=409,
        content={"detail": str(exc)},
    )


@app.exception_handler(ReplayUnavailableError)
async def handle_replay_unavailable(
    request: Request,
    exc: ReplayUnavailableError,
) -> JSONResponse:

    return JSONResponse(
        status_code=409,
        content={"detail": str(exc)},
    )


@app.exception_handler(InvalidReplayRangeError)
async def handle_invalid_replay_range(
    request: Request,
    exc: InvalidReplayRangeError,
) -> JSONResponse:

    return JSONResponse(
        status_code=422,
        content={"detail": str(exc)},
    )


@app.exception_handler(ReplayExecutionError)
async def handle_replay_execution_error(
    request: Request,
    exc: ReplayExecutionError,
) -> JSONResponse:

    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
    )


@app.exception_handler(ReplayConsistencyError)
async def handle_replay_consistency_error(
    request: Request,
    exc: ReplayConsistencyError,
) -> JSONResponse:

    return JSONResponse(
        status_code=409,
        content={"detail": str(exc)},
    )
    
def get_dashboard_service(
    service: RunServiceDependency,
) -> DashboardService:

    return DashboardService(
        run_service=service,
    )


DashboardServiceDependency = Annotated[
    DashboardService,
    Depends(get_dashboard_service),
]


# --------------------------------------------------
# Exception handlers
# --------------------------------------------------

@app.exception_handler(RunNotFoundError)
async def handle_run_not_found(
    request: Request,
    exc: RunNotFoundError,
) -> JSONResponse:

    return JSONResponse(
        status_code=404,
        content={"detail": str(exc)},
    )


@app.exception_handler(ArtifactNotFoundError)
async def handle_artifact_not_found(
    request: Request,
    exc: ArtifactNotFoundError,
) -> JSONResponse:

    return JSONResponse(
        status_code=404,
        content={"detail": str(exc)},
    )


@app.exception_handler(ArtifactReadError)
async def handle_artifact_read_error(
    request: Request,
    exc: ArtifactReadError,
) -> JSONResponse:

    return JSONResponse(
        status_code=500,
        content={"detail": str(exc)},
    )


# --------------------------------------------------
# General endpoints
# --------------------------------------------------

@app.get(
    "/",
    response_model=MessageResponse,
    tags=["General"],
)
def root() -> MessageResponse:

    return MessageResponse(
        message="Welcome to TrainBisect API"
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["General"],
)
def health_check() -> HealthResponse:

    return HealthResponse(
        status="healthy",
        service="TrainBisect",
    )


# --------------------------------------------------
# Training run endpoints
# --------------------------------------------------

@app.get(
    "/api/runs",
    response_model=RunListResponse,
    tags=["Training Runs"],
)
def list_runs(
    service: RunServiceDependency,
) -> RunListResponse:

    run_ids = service.list_runs()

    runs = [
        RunSummary.model_validate(
            service.get_run(run_id)
        )
        for run_id in run_ids
    ]

    return RunListResponse(
        total=len(runs),
        runs=runs,
    )


@app.get(
    "/api/runs/{run_id}",
    response_model=RunSummary,
    tags=["Training Runs"],
    responses={
        404: {"model": ErrorResponse},
    },
)
def get_run(
    run_id: str,
    service: RunServiceDependency,
) -> RunSummary:

    return RunSummary.model_validate(
        service.get_run(run_id)
    )


# --------------------------------------------------
# Training artifact endpoints
# --------------------------------------------------

@app.get(
    "/api/runs/{run_id}/metrics",
    response_model=list[dict[str, Any]],
    tags=["Training Artifacts"],
    responses={
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def get_metrics(
    run_id: str,
    service: RunServiceDependency,
) -> list[dict[str, Any]]:

    return service.get_metrics(run_id)


@app.get(
    "/api/runs/{run_id}/anomalies",
    response_model=list[dict[str, Any]],
    tags=["Training Artifacts"],
    responses={
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def get_anomalies(
    run_id: str,
    service: RunServiceDependency,
) -> list[dict[str, Any]]:

    return service.get_anomalies(run_id)


@app.get(
    "/api/runs/{run_id}/report",
    response_model=dict[str, Any],
    tags=["Training Artifacts"],
    responses={
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def get_report(
    run_id: str,
    service: RunServiceDependency,
) -> dict[str, Any]:

    return service.get_report(run_id)



# --------------------------------------------------
# Training debugging endpoints
# --------------------------------------------------

@app.post(
    "/api/runs/{run_id}/bisect",
    response_model=BisectionResponse,
    tags=["Debugging"],
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
def bisect_run(
    run_id: str,
    request: BisectionRequest,
    service: DebugServiceDependency,
) -> BisectionResponse:

    result = service.bisect(
        run_id=run_id,
        start_step=request.start_step,
        end_step=request.end_step,
    )

    return BisectionResponse.model_validate(
        asdict(result)
    )
    
@app.get(
    "/api/dashboard",
    response_model=DashboardResponse,
    tags=["Dashboard"],
)
def get_dashboard(
    service: DashboardServiceDependency,
) -> DashboardResponse:

    return DashboardResponse.model_validate(
        service.get_overview()
    )


app.include_router(investigation_router(get_run_service))
app.include_router(training_router(get_run_service))
