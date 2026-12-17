# TrainBisect API reference

Start the local backend with:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

FastAPI generates interactive documentation at `/docs` and the OpenAPI schema at `/openapi.json`. The dashboard continues to use the existing health, overview, artifact, and bisection endpoints through its configured API base URL.

## Python package

Use `TrainBisect(model, optimizer, loss_fn, *, ...)` as a context manager. It accepts a PyTorch model with one tensor input and tensor predictions, its optimizer, and a differentiable loss with a scalar value for the whole batch. Call `session.step(inputs, targets, epoch=1, batch_id=None, sample_ids=None)` once per attempted optimizer update. Global steps start at 1. Sample IDs are optional integer identifiers with one entry per row. Keep IDs stable when using label-consistency signals.

| Constructor argument | Behavior |
| --- | --- |
| `detector` | Defaults to `"v3"`. Accepts `"v1"`, `"v2"`, `"v3"`, `"v5"`, a `DetectorConfig`, or an `AnomalyDetector` |
| `run_dir` | Fresh output directory. Omit it to create a unique run under `runs/` |
| `checkpoint_interval` | Save every 25 completed steps by default, with an initial checkpoint and a final checkpoint when needed |
| `replay_batch` | Callable mapping a one-based attempt to `ReplayBatch(inputs, targets, sample_ids=None, epoch=1, batch_id=None, micro_batch_id=None)`. Reproduce the original batch order and identifiers |
| `scheduler` | Optional PyTorch scheduler attached to the same optimizer and stepped without arguments after a completed update |
| `before_step` | Optional deterministic callback receiving `(step, optimizer)` to reproduce a caller-owned schedule in training and replay |
| `replay_factory` | Alternative to `replay_batch` for creating a fresh `ReplayContext` with its own model, optimizer, detector, and relevant scheduler and data adapter |
| `replay_step` | Optional callback `(context, batch, step, observe)` for reproducing the training attempt. When passed to the session, `step()` also uses it for live training |
| `training_state` | Optional `TrainingState` containing the GradScaler, named generators, sampler, custom components, and accumulation/update counters |
| `adaptive_checkpointing` | Optional `AdaptiveCheckpointConfig` for measured checkpoint spacing within configurable bounds. Use `False` to select fixed spacing while retaining a monitoring preset. |
| `checkpoint_storage_budget_bytes`, `max_checkpoints` | Optional committed checkpoint limits. The initial anchor and pinned diagnostic evidence take precedence over admitting new checkpoints |
| `checkpoint_async_queue_size` | Maximum pending checkpoint writes. Zero uses synchronous saves |
| `max_replay_distance` | Maximum attempts a replay can advance from its restored checkpoint, including initial-anchor verification |
| `max_replayed_steps` | Maximum replayed training attempts for an investigation, default 10,000. Batch time and per-sample analysis time depend on the model |
| `failure_policy` | Predicate shared by live training and replay. The default stops on error and critical events |
| `root_cause_config`, `counterfactual_config` | Optional settings for sample and counterfactual analysis |
| `diagnosis_budget` | Optional `DiagnosisBudget(max_seconds=30.0, max_counterfactual_attempts=6)` for work scheduled after boundary and stopping-attempt verification |

`TrainingStep` exposes `metrics`, `anomalies`, `should_stop`, and `report`. `session.last_completed_step` counts completed attempts, including accumulation micro-batches and expected AMP skips when using a custom loop. Read `training_state.optimizer_updates` for the number of applied updates. Export `session.report.to_dict()` or `session.report.save(path)` when a report exists. The same report is saved automatically in `diagnostic.json`. Metrics and events reach the dashboard when writer buffers flush at checkpoints, on a stop, or when the session exits.

### Caller-owned training loops

Enter `with session.observe_step(inputs, targets, micro_batch_id=...) as observe:` before forward. After backward and any unscale or clipping, call `observe(loss, ...)` once. It returns a `StepObservation` with metrics, anomalies and `should_stop`. Apply the permitted updates inside the context, then inspect `session.latest_attempt` for the finalized result. The optional `before_step` schedule runs at entry.

- Set `optimizer_update=False` for a micro-batch that accumulates gradients. At a boundary, use `optimizer_update=True`, and pass `amp_skipped=True` when an enabled scaler detects non-finite gradients and skips the update. Complete the scaler update so the next checkpoint records its new scale. Advance the scheduler only according to your loop's update policy.
- Pass `gradient_scale=scaler.get_scale()` when measuring still-scaled gradients during accumulation. Keep the default scale of 1 for gradients already unscaled. Pass `pre_clip_grad_norm` and `post_clip_grad_norm` for the unscaled measurements around the clipping operation. `gradient_norm(model)` measures the current global L2 norm.
- Register the scaler and other stateful objects in `TrainingState`. Provide a replay callback that uses the isolated objects on `ReplayContext` and reproduces the same forward, backward, update, clipping and accumulation operations. Honor `observe(...).should_stop` in both paths. When a replay factory is supplied, it must construct its own registered objects and scheduler.
- Use the same preprocessing, batch order, RNG behavior, and metadata in live training and replay. Stateful adapters and custom accelerator objects can be constructed with `replay_factory`. Framework and distributed coordination remain caller responsibilities.

`session.replay_self_test(target_step, compare_live=False)` compares the observation trajectory, first failure boundary and terminal state from two initial-anchor replays. Pass `compare_live=True` immediately after the last completed attempt to compare with the paused live state. The separate self-test uses the configured replay budget across both executions. Its result can be verified, mismatched or inconclusive. [Checkpoint behavior](checkpointing.md)

### Verified localization

`localize_verified` offers binary checkpoint probing, sequential anchor replay, and automatic cost-based selection. The estimate uses actual indexed checkpoint spacing when available. An ordinary saved checkpoint can guide the search. The final boundary requires replay from step zero or a previously certified healthy prefix. A probe that starts after the verified failure cannot rule out that failure.

Advanced callers can pass a `CertifiedPrefixReplayEngine` and `use_trusted_prefix=True` to reuse a prefix registered through independent anchored replay. Certificate validation binds the replay configuration and environment to the checkpoint and checks the restored state. If no eligible prefix can be reused, localization attempts verification from step zero within the remaining configured budget.

## Training and investigations

All paths below are relative to `/api/runs/{run_id}` unless stated otherwise.

| Method and path | Response |
| --- | --- |
| GET `/api/runs` | Discovered run summaries, with optional name and report filters |
| GET run root | Existing summary, including available artifacts and checkpoint count |
| GET `/compare?other_run_id=...` | Side-by-side run summaries with available metric, anomaly, localization and replay evidence |
| GET `/status` | Recorded phase, current epoch and step, last completed and detected steps, detector mode and configuration, checkpoint list and count, selected checkpoint, timeline, localization and diagnosis outcomes, and report availability |
| GET `/metrics` | Existing array of full, schema-version-compatible training snapshots |
| GET `/loss` | Object with `run_id` and `points` carrying `step`, optional `epoch`, `loss`, and `non_finite_kind` |
| GET `/gradients` | Object with `run_id` and per-step `global_norm`, `parameter_norms`, and `non_finite_parameters` |
| GET `/anomalies` | Existing array of recorded detector reports |
| GET `/samples` | Detected step, suspicious IDs, ranked evidence, and JSON Pointer markers for non-finite values |
| GET `/report` | Complete saved diagnosis. New reports can include `root_cause.ranked_causes`, `replay_fidelity`, `investigation_budget` and `missing_evidence` |
| GET `/report/export?format=markdown` | Downloadable diagnostic summary. Set `format=html` to download HTML |
| POST `/bisect` | Existing verified bisection result for the requested interval |
| GET `/api/benchmarks` | Available committed benchmark IDs and titles |
| GET `/api/benchmarks/{benchmark_id}` | Stored JSON result, including `day7` and `day8` |
| GET `/api/dashboard` | Existing dashboard overview |

Run listing accepts a case-insensitive `q` substring of the run ID and a boolean `has_report`. `total` counts matching runs before pagination. `/metrics`, `/loss`, `/gradients`, and `/anomalies` accept positive inclusive `start_step` and `end_step` bounds. `/anomalies` also accepts exact `severity` and `anomaly_type` filters. Filters run before `offset` (zero-based, default 0) and `limit` (1–5000). Results preserve run ID order in the run list and stored row order in the artifacts. The run list, `/metrics`, and `/anomalies` return all matching rows when `limit` is omitted. `/loss` and `/gradients` default to 5000 points and `/samples` defaults to 100 ranked rows. Sample non-finite pointers are relative to the returned page.

Missing loss or gradients are null. A global norm combines available per-parameter norms using the Euclidean norm. It is null when no gradients are recorded or the step has a reported non-finite gradient. A diagnosis without sample evidence returns empty lists. Run comparisons show the loss, global gradient norm and learning rates from each run's latest recorded step. Learning rates follow optimizer parameter group order, with null values for unavailable groups. Comparisons include recorded alert counts and show a verified interval only when the saved report records verified localization. Missing artifacts and measurements produce null fields in the comparison.

Missing runs or artifacts return `404`. Invalid query parameters or steps return `422`. Stored invalid artifact data returns `500` with a `detail` message. Unsupported replay plans and inconsistent replay return `409`.

Set `TRAINBISECT_RUNS_DIR` before starting the backend to serve runs from an alternate directory. The dashboard polls active sessions about every two seconds. Recorded phases include `running`, `investigating`, `stopped`, `completed`, and `failed`. Older runs can return `unknown` and null values. Stage entries record a name and the global step when reached. Checkpoint names and counts describe the artifacts available to the service. With a run selected, open **Compare training runs** to compare it with another run. Saved diagnostics offer Markdown, HTML, and JSON downloads.

Set `TRAINBISECT_DATA_DIR` to the local data directory that contains `MNIST/raw/` for digit replay. A wheel includes the published benchmark JSON files. Launch the frontend from the source checkout.

## Replay and root cause

For known legacy experiments, bisection uses the existing registered contexts. Newly generated digit runs persist a declared experiment, CPU model settings, ordered sample IDs, and a replay recipe where needed. The service reconstructs that fixed context with the saved stopping policy and checks the recorded batch order. For MNIST it uses locally cached data. The server restricts reads to known artifacts within the configured runs directory, rejects filesystem aliases, and uses the restricted checkpoint loader for replay. Raw datasets and checkpoint files stay on disk. Replay recipes contain only inputs needed to reproduce the schedule. Evaluation ground truth is not an input to detection or replay.

The backend serves reports already produced by external scripts. The manual `/bisect` route needs a registered or supported digit context, because an external Python callback is local to the training process. Automatic investigation records an explicit localization status and retains the observed anomaly when replay evidence is incomplete. A verified window can coexist with `diagnosis_status` of `unavailable`, `partial`, or `failed` when later sample analysis cannot finish. Optional fields are omitted or returned as null. Tensor and NumPy values are converted to JSON-native values. Non-finite numbers use null with JSON Pointer markers or the specialized loss and gradient flags.

`investigation.estimated_failure_origin` is the first reproducible stopping anomaly when one is verified. It can be later than the original cause. `cause_evidence` expresses qualitative support and `corrective_actions` lists actions a reviewer can take. The endpoint reports results already produced by training.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/runs'
Invoke-RestMethod 'http://127.0.0.1:8000/api/benchmarks/day7'
```
## Phase 2 detection and runtime options

For V3, pass `monitoring_mode="lite"`, `"balanced"`, or `"full"` to `TrainBisect`. Use `monitoring_detector(mode, detector_config)` to build the same configuration for a caller-supplied replay factory. Explicit checkpoint interval, retention, diagnosis, and logging settings can be passed to the session. Set `checkpoint_on_exit=True` to save the final clean step in Lite or Balanced. [Mode definitions](monitoring_modes.md)

The dashboard launch endpoint accepts `monitoring_preset` with the same three values. Its status response can include `monitoring_preset`, `monitoring_tier`, `tier_events`, and `monitoring_signals`. A completed older run can omit these keys. The `runtime` field reports measured checkpoint and investigation costs.

Without `monitoring_preset` the launcher uses V3 and fixed synchronous checkpoints by default. Set `monitoring_preset="balanced"` to use adaptive monitoring. An explicit `checkpoint_strategy` takes precedence over the preset's default checkpoint strategy. Gradient history and run comparison use the recorded global norm when compact monitoring omits routine per-parameter entries.

```python
from trainbisect import AdaptiveCheckpointConfig, DetectorConfig, HybridMonitoringConfig, RuleConfig, TrainBisect

detector = DetectorConfig(
    mode="v7",
    rules=RuleConfig(monitoring_interval=4, warning_persistence=2),
    hybrid_monitoring=HybridMonitoringConfig(statistics_interval=4),
)
with TrainBisect(
    model, optimizer, loss_fn, detector=detector, replay_batch=batch_at,
    checkpoint_interval=25, checkpoint_async_queue_size=2,
    adaptive_checkpointing=AdaptiveCheckpointConfig(min_interval=4, max_interval=50, prioritize_suspicion=True),
    checkpoint_storage_budget_bytes=512 * 1024**2, max_checkpoints=12,
    diagnostic_mode="on_demand", measure_runtime=True,
) as session:
    for batch in batches:
        if session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids).should_stop:
            break
    stats = session.runtime_statistics()
```

`diagnostic_mode="localization"` verifies the replay boundary and skips expensive root-cause diagnosis. Use `checkpoint_snapshot_budget_bytes` to limit owned snapshot tensor payload. Rule configuration, state, event output, and runtime measurement are described in the [detection guide](detection_v6_v7.md) and [runtime guide](runtime_optimization.md).

`POST /api/runs` starts a bounded synthetic CPU run and returns HTTP 202 with a `run_id`. The request accepts a built-in `mlp` or `cnn`, detector, nested monitoring options, checkpoint strategy and budgets, replay strategy and budget, and diagnostic mode. Supported detector IDs are `v1`, `v2`, `v3`, `v5`, `v6` and `v7`. Use `GET /api/runs/{run_id}/status` for phase, monitoring mode and runtime metrics. `GET /api/runs/{run_id}/anomalies` returns the raw events, including their severity and rule evidence when available. The existing bisection endpoint accepts managed runs as well.


### Diagnosis and report formats

`root_cause.ranked_causes` lists up to three candidates with observations, conflicting evidence and limitations, suggested manual checks, and an evidence status. `intervention_supported` means the stopping symptom cleared on candidate removal and persisted under a matched control. It describes the observed intervention for that batch. A report can abstain when the observations fail to distinguish possible causes. The legacy single-category fields summarize the highest-ranked lead.

`replay_fidelity.status` records the match between the restored stopping attempt and recorded metrics and anomalies. Use `replay_self_test()` for independent trajectory and state comparisons. A diagnosis time limit is cooperative. TrainBisect checks before additional attribution work and replays. A single model operation can run beyond the deadline. The counterfactual limit counts candidate and matched-control evaluations. Localization keeps its separate replay-step limit.

Sample ranking can use vectorized gradients for supported row-independent models and losses. When the detector provides a loss-focused signal, the default limit is 32 samples for gradient attribution after measuring row losses. Set `RootCauseConfig(max_gradient_samples=None)` to measure all eligible rows or `use_vectorized_gradients=False` to use the original-batch autograd path. Stateful, stochastic and batch-coupled models preserve the original forward, including training BatchNorm. A changed loss or gradient after sample removal can also reflect the batch composition. The report includes the measured rows, the available control and the observed outcome.

Call `trainbisect.report.render_report(report, format="markdown")` with a `DiagnosticReport` or a saved diagnostic object. Set `format="html"` for standalone HTML. Exports summarize evidence and budgets without copying raw datasets or checkpoint contents. Use `report.to_dict()` for programmatic access to complete structured evidence.

### Hugging Face Trainer

Install the optional adapter with `python -m pip install -e ".[huggingface]"`. It was exercised with Transformers 5.27.0 and Accelerate 1.16.0.

```python
from transformers import Trainer
from trainbisect.integrations.huggingface import TrainBisectCallback

callback = TrainBisectCallback("runs/trainer-demo", input_name="input_ids")
trainer = Trainer(model=model, args=training_args, train_dataset=dataset,
                  callbacks=[callback])
with callback:
    trainer.train()
```

Use a fresh single-process CPU Trainer run with one forward per update, a named input tensor, a labels tensor, and a model-computed scalar loss. The adapter records the current attempt and can stop before an unsafe optimizer update. On a diagnosed stop, inspect `callback.session.report` after the context. The early exit can bypass Trainer's normal end-of-run finalization. Replay and ranking require a separate replayable training path. The adapter supports FP32 without accumulation, gradient checkpointing, compilation or distributed wrappers. The core TrainBisect observer separately supports AMP and accumulation.
