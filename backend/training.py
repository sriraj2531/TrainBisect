"""Launch bounded, reproducible synthetic digit runs for the dashboard."""

from dataclasses import asdict, replace
import logging
from pathlib import Path
import random
from tempfile import mkdtemp
from threading import Lock

import numpy as np
import torch
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from examples.mnist_mlp import MLPBatchPlan, MLPConfig, digit_detector, load_digits, make_digit_context
from experiments.data_faults import DataFault, FaultAdapter
from trainbisect import AdaptiveCheckpointConfig, RunLogConfig, TrainBisect, monitoring_detector
from trainbisect.replay import preserve_cpu_rng

from .schemas import StartRunRequest, StartedRun
from .services import REPLAY_LOCK, RunService


_active_run = Lock()
_logger = logging.getLogger(__name__)


def training_router(get_run_service) -> APIRouter:
    router = APIRouter()

    @router.post("/api/runs", response_model=StartedRun, status_code=202, tags=["Training"])
    def start_run(request: StartRunRequest, background: BackgroundTasks,
                  service: RunService = Depends(get_run_service)) -> StartedRun:
        if not _active_run.acquire(blocking=False):
            raise HTTPException(409, "A dashboard training run is already in progress")
        try:
            detector = replace(digit_detector(request.detector), monitoring=request.monitoring,
                               rules=request.rules, hybrid_monitoring=request.hybrid_monitoring)
            if request.monitoring_preset:
                if request.monitoring is not None:
                    raise ValueError("Use a preset or specify individual monitoring settings")
                detector = monitoring_detector(request.monitoring_preset, detector)
            adaptive = None
            if not request.monitoring_preset or "checkpoint_strategy" in request.model_fields_set:
                adaptive = (
                    AdaptiveCheckpointConfig(min_interval=request.checkpoint_min_interval,
                                             max_interval=request.checkpoint_max_interval, prioritize_suspicion=True)
                    if request.checkpoint_strategy.startswith("adaptive") else False
                )
            config = MLPConfig(samples=request.steps * 8, batch_size=8, epochs=1, seed=request.seed,
                               checkpoint_interval=request.checkpoint_interval, detector=detector,
                               model_name=request.model)
            plan = MLPBatchPlan(config, *load_digits(config, service.runs_directory))
            fault_step = request.steps // 2 if request.fault else None
            faults = (DataFault(request.fault, fault_step),) if fault_step is not None else ()
            service.runs_directory.mkdir(parents=True, exist_ok=True)
            output = Path(mkdtemp(prefix="dashboard-", dir=service.runs_directory))
            TrainBisect._write_json(output / "batch_plan.json", plan.to_dict())
            if faults:
                TrainBisect._write_json(output / "replay_plan.json", {"faults": [asdict(f) for f in faults],
                                                                    "seed": config.seed})
            TrainBisect._write_json(output / "config.json", {
                **asdict(config), "detector": detector.to_dict(), "experiment_id": "digit-mlp",
                "replay_adapter": "digit-faults" if faults else "digit-clean",
                "managed_run": True, "fault_step": fault_step,
                **({"monitoring_preset": request.monitoring_preset} if request.monitoring_preset else {}),
            })
            background.add_task(_train, output, config, plan, faults, request, adaptive)
        except (TypeError, ValueError) as error:
            _active_run.release()
            raise HTTPException(422, str(error)) from error
        except BaseException:
            _active_run.release()
            raise
        return StartedRun(run_id=output.name)

    return router


def _train(output, config, plan, faults, request, adaptive) -> None:
    def context_factory():
        adapter = FaultAdapter(plan, faults, seed=config.seed) if faults else plan
        return make_digit_context(config, plan, output.name, adapter)

    try:
        with REPLAY_LOCK, preserve_cpu_rng():
            torch.manual_seed(config.seed)
            random.seed(config.seed)
            np.random.seed(config.seed)
            context = context_factory()
            options = {
                "checkpoint_interval": request.checkpoint_interval,
                "checkpoint_async_queue_size": request.writer_queue_size if request.checkpoint_strategy.endswith("_async") else 0,
                "max_checkpoints": request.checkpoint_max_count,
                "max_replay_distance": request.replay_max_distance,
                "checkpoint_storage_budget_bytes": request.checkpoint_storage_bytes,
                "checkpoint_snapshot_budget_bytes": request.checkpoint_snapshot_bytes,
                "diagnostic_mode": request.diagnostic_mode,
                "logging": RunLogConfig(status_interval=1),
            }
            if request.monitoring_preset:
                fields = {"checkpoint_interval": "checkpoint_interval", "checkpoint_async_queue_size": "checkpoint_strategy",
                          "max_checkpoints": "checkpoint_max_count", "max_replay_distance": "replay_max_distance",
                          "checkpoint_storage_budget_bytes": "checkpoint_storage_bytes",
                          "checkpoint_snapshot_budget_bytes": "checkpoint_snapshot_bytes",
                          "diagnostic_mode": "diagnostic_mode"}
                options = {key: value for key, value in options.items() if fields.get(key) in request.model_fields_set}
                if "checkpoint_strategy" not in request.model_fields_set and "writer_queue_size" in request.model_fields_set:
                    options["checkpoint_async_queue_size"] = request.writer_queue_size
                options["monitoring_mode"] = request.monitoring_preset
            with TrainBisect(
                context.model, context.optimizer, context.loss_fn, detector=context.detector,
                run_dir=output, replay_factory=context_factory,
                adaptive_checkpointing=adaptive,
                replay_strategy=request.replay_strategy, max_replayed_steps=request.replay_budget,
                measure_runtime=True, **options,
            ) as session:
                for step in range(1, request.steps + 1):
                    batch = context.batch_at(step)
                    if session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids, epoch=batch.epoch).should_stop:
                        break
    except Exception as error:
        _logger.exception("Dashboard training failed for %s", output.name)
        status_path = output / "status.json"
        status = RunService._read_json(status_path) if status_path.is_file() else {"run_id": output.name}
        status.update(phase="failed", error=type(error).__name__)
        TrainBisect._write_json(status_path, status)
    finally:
        _active_run.release()
