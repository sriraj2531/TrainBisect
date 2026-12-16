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
| `replay_batch` | Callable mapping a one-based step to `ReplayBatch(inputs, targets, sample_ids=None, epoch=1, batch_id=None)`. Pass the same `epoch` and `batch_id` used during training when supplied |
| `scheduler` | Optional PyTorch scheduler attached to the same optimizer and stepped without arguments after a completed update |
| `before_step` | Optional deterministic callback receiving `(step, optimizer)` to reproduce a caller-owned schedule in training and replay |
| `replay_factory` | Alternative to `replay_batch` for creating a fresh `ReplayContext` with its own model, optimizer, detector, and relevant scheduler and data adapter |
| `max_replayed_steps` | Maximum replayed training attempts for an investigation, default 10,000. Batch time and per-sample analysis time depend on the model |
| `failure_policy` | Predicate shared by live training and replay. The default stops on error and critical events |
| `root_cause_config`, `counterfactual_config` | Optional settings for sample and counterfactual analysis |

`TrainingStep` exposes `metrics`, `anomalies`, `should_stop`, and `report`. `session.last_completed_step` is the last successful optimizer update. Export `session.report.to_dict()` or `session.report.save(path)` when a report exists. The same report is saved automatically in `diagnostic.json`. Metrics and events reach the dashboard when writer buffers flush at checkpoints, on a stop, or when the session exits. The backend reads the artifacts through the shared run directory.

Supply equivalent preprocessing, batch order, epoch and batch IDs, RNG behavior, and caller-owned state in replay. A scheduler requiring validation metrics, gradient accumulation, AMP scaler state, and distributed training are outside the supported public step contract. Use a fresh replay factory for objects that cannot be copied or whose state needs to be rebuilt explicitly. Replay problems yield a diagnostic report that retains the observed anomaly and describes the limitation. [Checkpoint behavior](checkpointing.md)

## Training and investigations

All paths below are relative to `/api/runs/{run_id}` unless stated otherwise.

| Method and path | Response |
| --- | --- |
| GET `/api/runs` | Existing discovered run summaries |
| GET run root | Existing summary, including available artifacts and checkpoint count |
| GET `/status` | Recorded phase, current epoch and step, last completed and detected steps, detector mode and configuration, checkpoint list and count, selected checkpoint, timeline, localization and diagnosis outcomes, and report availability |
| GET `/metrics` | Existing array of full, schema-version-compatible training snapshots |
| GET `/loss` | Object with `run_id` and `points` carrying `step`, optional `epoch`, `loss`, and `non_finite_kind` |
| GET `/gradients` | Object with `run_id` and per-step `global_norm`, `parameter_norms`, and `non_finite_parameters` |
| GET `/anomalies` | Existing array of recorded detector reports |
| GET `/samples` | Detected step, suspicious IDs, ranked evidence, and JSON Pointer markers for non-finite values |
| GET `/report` | Existing complete diagnosis. New reports may include the additive `investigation` object |
| POST `/bisect` | Existing verified bisection result for the requested interval |
| GET `/api/benchmarks` | Available committed benchmark IDs and titles |
| GET `/api/benchmarks/{benchmark_id}` | Stored JSON result, including `day7` and `day8` |
| GET `/api/dashboard` | Existing dashboard overview |

History query parameters are `start_step` (positive, default 1), `end_step` (optional, inclusive), and `limit` (1–5000, default 5000). The projections preserve artifact order. Missing loss or gradients are null. A global norm is the Euclidean combination of available per-parameter norms. It is null when no gradients are recorded or the step has a reported non-finite gradient. Ranked samples default to the first 100 rows and accept `limit` from 1 to 5000. A diagnosis without sample evidence returns empty lists.

Missing runs or artifacts return `404`. Invalid query parameters or steps return `422`. Stored invalid artifact data returns `500` with a `detail` message. Unsupported replay plans and inconsistent replay return `409`.

Set `TRAINBISECT_RUNS_DIR` before starting the backend to serve runs from an alternate directory. The dashboard polls active sessions about every two seconds. Recorded phases include `running`, `investigating`, `stopped`, `completed`, and `failed`. Older runs can return `unknown` and null values. Stage entries record a name and the global step when reached. Checkpoint names and counts describe the artifacts available to the service.

## Replay and root cause

For known legacy experiments, bisection uses the existing registered contexts. Newly generated digit runs persist a declared experiment, CPU model settings, ordered sample IDs, and a replay recipe where needed. The service reconstructs that fixed context with the saved stopping policy and checks the recorded batch order. For MNIST it uses locally cached data. The server uses trusted local run artifacts and checkpoints. Replay recipes contain only inputs needed to reproduce the schedule. Evaluation ground truth is not an input to detection or replay.

The backend serves reports already produced by external scripts. The manual `/bisect` route needs a registered or supported digit context, because an external Python callback is local to the training process. The automatic investigation reports `verified`, `not_reproduced`, `inconsistent_replay`, `unavailable`, `replay_budget_exhausted`, or `investigation_error` for localization. A verified window can coexist with `diagnosis_status` of `unavailable`, `partial`, or `failed` when later sample analysis cannot finish. Optional fields are omitted or returned as null. Tensor and NumPy values are converted to JSON-native values. Non-finite numbers use null with JSON Pointer markers or the specialized loss and gradient flags.

`investigation.estimated_failure_origin` is the first reproducible stopping anomaly when one is verified. It can be later than the original cause. `cause_evidence` expresses qualitative support and `corrective_actions` lists actions a reviewer can take. The endpoint reports results already produced by training.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/runs'
Invoke-RestMethod 'http://127.0.0.1:8000/api/benchmarks/day7'
```
