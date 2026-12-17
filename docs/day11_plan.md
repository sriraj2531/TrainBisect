# Phase 2 implementation plan

The starting commit is `3dbde12165be7c17292fae6add45129dd5864d6c` on `feature/detection`. Fetch confirmed that `origin/feature/detection` was at that commit and `origin/main` was at `beb10e093fda9f25d9a6f4be4405a0fd3bd4d887`, already an ancestor. Preserve the two edited Day 10 notebooks and the two untracked Day 9 artifacts. The repository exposes V1, V2, V3 and V5. The Day 9 protocol explicitly records V4 as unavailable. Read the historical benchmark results with their original source pins and preserve those records.

Use the Day 10 optimized CPU `candidate_configuration.json` and the GPU `optimized/verification.json` as historical controls. The Phase 2 frozen comparison pins the starting commit above and runs it on the same Phase 2 workload as the candidate. Report the two sets of results with their respective configurations.

| Feature | Current implementation | Limitation | Proposed improvement | Owner | Dependencies | Tests |
| --- | --- | --- | --- | --- | --- | --- |
| Detector and evidence | V1 legacy, V2 adaptive, V3 hybrid, V5 provenance | V4 unavailable, no rule-only mode | Add V6 and serialize rules, thresholds and evidence | Member 1 | `TrainingMetrics`, `AnomalyReport` | Rule boundaries, invalid values, missing metrics |
| Suspicion and statistics | Day 10 adaptive detail schedule and rolling V3 signals | Statistical work happens each step | Add periodic V7 checks and escalation with recovery | Member 1 | Detector state and `StepObserver` | Periodic coverage, replay state, cooldown |
| Collection | Batched parameter norms and sampled activation detail | Some per-layer work persists on quiet steps | Sample activation hooks and reuse existing norms | Member 1 | Monitoring and metrics | CPU, CUDA, AMP and state parity |
| Checkpoint capture | Owned CPU snapshots and bounded asynchronous persistence | Cost includes synchronous capture and transfer | Measure capture, transfer, serialization and blocking separately | Member 2 | Checkpoint manager | Queue saturation, corruption, failure and state restore |
| Scheduling and retention | Cost-based interval, disk budgets, initial anchor and protected artifacts | Scheduling lacks a suspicion input | Shorten spacing during suspicion and retain an anchor for the episode | Member 2 | Monitoring mode and checkpoint index | Healthy spacing, storage limits and episode retention |
| Replay and diagnostics | Binary probes, sequential verification, certified prefix and isolated replay | Runtime evidence spread across artifacts | Reuse existing verification and surface cost and uncertainty | Member 2 | Existing replay instrumentation | Transient and retention-limited localization |
| API and dashboard | Public session and read-only artifact browser | No built-in dashboard run launcher | Expose options for bounded built-in runs and display live artifacts | Both | Preserved artifact schemas | FastAPI, UI and browser workflow |
| Benchmarks and GPU handoff | Day 9 fault suite and Day 10 profiling | No Phase 2 comparison or T4 package | Pin source, evaluate matched runs and export raw records and checksums | Both | Existing controls, offline source, CUDA | CPU execution, notebook pilot and GPU handoff |

`DetectorConfig` owns replayable detection settings. `TrainingMetrics` carries optional observations, and `AnomalyReport` carries detector evidence. The session writes wall-clock event and runtime telemetry outside replay state. Checkpoints only publish after the writer commits them. The launcher uses the same public session as Python callers.

Keep V3 as the default while held-out precision, recall, clean false stops, replay fidelity and overhead remain under evaluation.
