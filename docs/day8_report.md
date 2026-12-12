# TrainBisect Day 8 integration

TrainBisect now wraps an external PyTorch training loop, automatically investigates supported stopping anomalies, and writes the artifacts consumed by the existing FastAPI service and React dashboard. V3 is the public default. V5 remains optional and carries the false-stop trade-off measured in Day 7. [Day 7 evaluation](day7_report.md)

## Architecture

```mermaid
flowchart LR
    Loop[PyTorch loop] --> Session[TrainBisect session]
    Session --> Monitor[Training monitor]
    Monitor --> Detector[Detector and stop policy]
    Session --> Checkpoints[Periodic checkpoints]
    Detector -->|Stopping event| Replay[Bounded replay]
    Checkpoints --> Replay
    Replay --> Verify[Bisection and independent replay verification]
    Verify --> Diagnosis[Sample, layer, and counterfactual evidence]
    Session --> Artifacts[Run artifacts]
    Diagnosis --> Artifacts
    Artifacts --> API[FastAPI]
    API --> Dashboard[React dashboard]
```

The public session owns one batch update at a time. Successful steps advance the optimizer and its optional scheduler. A stopping event records the observed attempt before replay starts. Replay creates isolated training objects and reads checkpoints. Sample-removal trials affect only replay copies. A caller can inspect the structured result locally or view its metrics, milestones, window, evidence, and suggested actions in the dashboard.

Bisection tests whether any stopping anomaly occurred by a target step. Once true, the prefix predicate stays true. An independent bounded replay from checkpoint zero and an exact comparison of the reproduced batch confirm a boundary. Divergent or absent observations leave the boundary unset. Confirmed reproduction applies to the stopping symptom. Root-cause findings carry qualitative evidence, including a stronger indication when removing a sample makes the stopping condition disappear in a controlled trial.

## Verification

| Check | Baseline | Day 8 |
| --- | ---: | ---: |
| Python regression suite, including FastAPI | 487 passed | 497 passed |
| Frontend regression suite | 235 passed | 237 passed |
| CPU integration matrix | — | 16 passed |
| Chrome against live local FastAPI and Vite | — | 16 verified |
| ESLint and frontend production build | — | Passed |

No tests failed or skipped in the final suites. Pytest reported a dependency deprecation warning from FastAPI's OpenTelemetry import. The replay-error fixture intentionally raises inside its callback and retains the original detection in `diagnostic.json`. The browser used `Chrome/158.0.8127.108`. Installation was verified by importing TrainBisect from outside the checkout. The Day 7 study CLI also started successfully with `--help`.

The measured results include linear and convolutional regressors and the existing MLP. A loss spike can produce a verified report with layer or training-dynamics evidence and no ranked outlier. The learning-rate fixture changed the rate at step 10 and reproduced the first stopping anomaly at step 11. [Integration matrix](results/day8_integration_results.md) · [Measured JSON](results/day8_integration_results.json)

## Reproduce on Windows

From the repository root, use the existing CPU environment. The explicit executable also works when PowerShell activation is unavailable.

```powershell
.\venv\Scripts\Activate.ps1
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest -q --tb=short
python -m examples.external_training --output runs/day8-clean
python -m examples.external_training --output runs/day8-fault --detector v5 --fault nan
python -m experiments.day8_integration --output runs/day8-final
```

Choose fresh output paths when repeating training. For the browser matrix, point FastAPI at the integration directory. To view the clean and faulty demos, serve `runs` instead.

```powershell
$env:TRAINBISECT_RUNS_DIR = (Resolve-Path runs/day8-final).Path
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

From another terminal at the root, start the frontend after checking it.

```powershell
Set-Location frontend
npm.cmd ci --no-audit --no-fund
npm.cmd test
npm.cmd run lint
npm.cmd run build
npm.cmd run dev
```

Open `http://localhost:5173/` and select a run. From a third terminal at the root, run the Chrome assertions. This uses Node 22 and its built-in WebSocket with an isolated headless Chrome profile. Pass the installed Chrome path on your machine.

```powershell
node experiments/day8_dashboard.mjs 'C:/Program Files/Google/Chrome/Application/chrome.exe' runs/day8-final/evaluation.json runs/day8-final-browser.json
```

Inspect the HTTP status and published evaluation through the existing service.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/api/runs/02-nan-v3/status'
Invoke-RestMethod 'http://127.0.0.1:8000/api/runs/02-nan-v3/report'
Invoke-RestMethod 'http://127.0.0.1:8000/api/benchmarks/day8'
```

## Acceptance and limits

- Verified installation, external attachment, clean metrics, stopping and warning detection, and automatic investigation.
- Verified reproducible replay, bounded failure localization, and report evidence with explicit uncertainty.
- Verified isolated run retrieval, real dashboard consumption, and a production frontend build.
- Preserved V1, V2, V3, V5, Day 7 artifacts, and existing API paths.
- Executed regression and integration checks and documented reproducible commands.

The public API expects one tensor batch per optimizer update. Replay requires equivalent ordered data, preprocessing, schedule, and state. Arbitrary external runs can publish automatic diagnoses. The standalone HTTP replay endpoint reconstructs registered and supported digit contexts. GPU RNG support remains unverified on hardware. The CPU scope excludes AMP scaler state and distributed execution. Sample images require a dataset integration that supplies image artifacts. The verified matrix supplies ranked IDs and scalar evidence.

Day 9 can use fresh held-out seeds and additional architectures to measure detection and diagnosis accuracy, repeatability, false-stop costs, and investigation overhead. The Day 8 matrix is a bounded integration check. [Python and HTTP API reference](api_reference.md)
