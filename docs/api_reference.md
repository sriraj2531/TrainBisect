# TrainBisect API reference

Start the local backend with:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

FastAPI generates interactive documentation at `/docs` and the OpenAPI schema at `/openapi.json`. The dashboard continues to use the existing health, overview, artifact, and bisection endpoints through its configured API base URL.

## Training and investigations

All paths below are relative to `/api/runs/{run_id}` unless stated otherwise.

| Method and path | Response |
| --- | --- |
| GET `/api/runs` | Existing discovered run summaries |
| GET run root | Existing summary, including available artifacts and checkpoint count |
| GET `/metrics` | Existing array of full, schema-version-compatible training snapshots |
| GET `/loss` | Object with `run_id` and `points` carrying `step`, optional `epoch`, `loss`, and `non_finite_kind` |
| GET `/gradients` | Object with `run_id` and per-step `global_norm`, `parameter_norms`, and `non_finite_parameters` |
| GET `/anomalies` | Existing array of recorded detector reports |
| GET `/samples` | Detected step, suspicious IDs, ranked evidence, and JSON Pointer markers for non-finite values |
| GET `/report` | Existing complete diagnosis. New reports may include the additive `investigation` object |
| POST `/bisect` | Existing verified bisection result for the requested interval |
| GET `/api/benchmarks` | Available committed benchmark IDs and titles |
| GET `/api/benchmarks/{benchmark_id}` | Stored JSON benchmark, including `day7` |
| GET `/api/dashboard` | Existing dashboard overview |

History query parameters are `start_step` (positive, default 1), `end_step` (optional, inclusive), and `limit` (1–5000, default 5000). The projections preserve artifact order. Missing loss or gradients are null. A global norm is the Euclidean combination of available per-parameter norms. It is null when no gradients are recorded or the step has a reported non-finite gradient. Ranked samples default to the first 100 rows and accept `limit` from 1 to 5000. A diagnosis without sample evidence returns empty lists.

Missing runs or artifacts return `404`. Invalid query parameters or steps return `422`. Stored invalid artifact data returns `500` with a `detail` message. Unsupported replay plans and inconsistent replay return `409`.

## Replay and root cause

For known legacy experiments, bisection uses the existing registered contexts. Newly generated digit runs persist a declared experiment, CPU model settings, ordered sample IDs, and a replay recipe where needed. The service reconstructs that fixed context with the saved stopping policy and checks the recorded batch order. For MNIST it uses locally cached data. The server uses trusted local run artifacts and checkpoints. Replay recipes contain only inputs needed to reproduce the schedule. Evaluation ground truth is not an input to detection or replay.

`investigation.estimated_failure_origin` is the first reproducible stopping anomaly when one is verified. It can be later than the original cause. `cause_evidence` expresses qualitative support and `corrective_actions` lists actions a reviewer can take. The endpoint reports results already produced by training.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/runs'
Invoke-RestMethod 'http://127.0.0.1:8000/api/benchmarks/day7'
```
