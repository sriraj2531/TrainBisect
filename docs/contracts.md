# TrainBisect — Shared Interface Contracts

**Version:** 0.1  
**Status:** Proposed — awaiting team approval

## 1. Training Step Convention

- Step 0 represents the initial training state.
- Training steps begin at 1.
- Checkpoint N represents the state after completing step N.
- Replay from checkpoint N starts at step N + 1.
- Metrics are collected after backpropagation and before the optimizer update.
- Nonfinite loss or gradients stop the update. The failed attempt is recorded separately from the last completed step.

## 2. Run Identification

Every training experiment receives a unique run ID.

All metrics, checkpoints, replay results and diagnosis reports belonging to an experiment use the same run ID.

## 3. Checkpoint Contract

Member 2 is responsible for saving and restoring:

- Model state dictionary
- Optimizer state dictionary
- Python RNG state
- NumPy RNG state
- PyTorch CPU RNG state
- Completed training step
- Detector state
- First observed anomaly step
- Model training mode
- References to the batch plan and training configuration

The default checkpoint interval is 25 completed steps.

Checkpoint 0 must be saved before training begins.

## 4. Detector Contract

Member 1 must provide the following methods:

- `state_dict()` — returns the detector's internal state.
- `load_state_dict(state)` — restores the detector's internal state.

The restored detector must reproduce the original anomaly decisions under equivalent replay conditions.

## 5. Replay Contract

Member 2 implements deterministic replay using isolated training objects.

ReplayResult contains:

- `requested_step`: Target replay endpoint.
- `last_completed_step`: Last successfully completed training step.
- `first_anomaly`: First observed anomaly step, or None.
- `replayed_steps`: Number of training steps recomputed.
- `failed`: Whether an anomaly has occurred.

Replay must not overwrite original training logs or checkpoints.

## 6. Batch Contract

Each training batch contains:

- Input tensors
- Target tensors
- Sample IDs

The exact batch order must be recorded and reproduced during replay.

## 7. Binary Search Contract

The failure predicate answers:

Has an anomaly occurred by the requested training step?

The predicate must be monotonic for the same deterministic training trajectory.

The localized step represents the first observable anomaly, not necessarily the original root cause.

## 8. Storage Contract

Each run has a separate directory under `runs/`.

Expected files:

- config.json
- batch_plan.json
- metrics.jsonl
- status.json
- bisect.json
- diagnosis.json
- checkpoints/

Nonfinite metric values must be serialized as JSON null with an appropriate nonfinite flag.

## 9. Reproducibility

The initial implementation uses CPU-based deterministic execution.

Both members should use compatible Python, PyTorch and dependency versions.

## 10. Module Ownership

Member 1:

- monitor.py
- detector.py
- root_cause.py

Member 2:

- checkpoint.py
- replay.py
- bisect.py
- counterfactual.py

Shared:

- contracts.py
- debugger.py
- __init__.py

## 11. Day 1 Acceptance Criteria

- Shared package imports successfully.
- PyTorch training smoke test passes.
- RNG restoration smoke test passes.
- ReplayResult positive and negative tests pass.
- Checkpoint and replay interfaces import successfully.
- Both members approve the shared contracts.

Full checkpoint and replay functionality will be implemented and tested on subsequent days.

## 12. Day 10 integration

The monitoring changes integrate with the observer and replay interfaces merged by Member 2
in PR #17 at beb10e093fda9f25d9a6f4be4405a0fd3bd4d887.

### Existing boundary

- The benchmark pins Day 9 commit `af078425b31dedad0c3287d091ed4fefaadc5050`. The reference
  monitor collects leaf activation statistics during forward, then observes loss, parameters,
  and available gradients before the optimizer update. V3 is the stable public detector and V5
  is experimental opt-in.
- The session returns `TrainingStep` with `metrics`, `anomalies`, `should_stop`, and `report`.
  The default replay failure policy stops on `error` or `critical` and retains warnings as evidence.
  JSONL records contain attempted step identifiers. `last_completed_step` is the last successful
  step, so a stop can leave it one step behind the failure record. The current final report file is
  `diagnostic.json`.
- `ActivationStats` omits unsupported outputs or leaves individual statistics null as appropriate.
  Missing gradients have a null norm. Numerical NaN and infinity are represented using the
  existing non-finite flags and JSON pointer markers. These meanings must survive collection changes.

### Monitoring and observer interface

| Topic | Contract |
| --- | --- |
| Configuration | DetectorConfig.monitoring carries mode, sampling interval, escalation persistence, cooldown and independent optimization toggles. Legacy configuration selects the reference collector. |
| Full mode | Collect the same signals as the reference. The differential harness checks numeric observations, categorical decisions, and training and replay outcomes. |
| Lightweight mode | Check essential finite signals on every attempt and collect detailed statistics on a configured schedule. Keep this mode opt-in. |
| Adaptive mode | Record transitions from low-cost monitoring to investigation and back after persistence and cooldown. The last completed attempt and prior collected evidence determine the schedule. Keep this mode opt-in. |
| Investigation mode | Increase evidence collection within configured limits. Model, gradient, optimizer, and learning-rate updates remain under the existing training-loop owner. |
| Signal availability | TrainingMetrics.activation_details_sampled describes sampled activation details and monitoring_mode records the effective mode. Unavailable values remain null or absent. The full collector uses the original payload shape. |
| Observer decision | Existing severity and stopping fields describe warnings and stops. Calibration evidence can include a persistence count and a confidence label for soft signals. |
| Report | Preserve existing metrics, anomalies, report and localization keys and their consumers. New mode, availability, and evidence fields are optional for readers of older runs. |

### Checkpoint and optimizer-update interface

- The detector state stores the optional monitoring schedule and calibration state through
  state_dict and load_state_dict. A snapshot without these optional keys restores the
  recorded detector configuration and starts the corresponding optional counters at their
  initial values. The checkpoint manager owns serialization and restore.
- The global attempt step is the coordinate used by the monitor, replay and localization.
  micro_batch_id and accumulation_step describe within-update progress. optimizer_update_boundary
  marks the caller's update boundary. optimizer_updated and optimizer_updates record applied
  updates. Replay restores and reproduces those fields through TrainingState.
- The caller owns gradient unscale, clipping, GradScaler and scheduler execution.
  StepObserver divides measured gradients by gradient_scale when supplied, and the optional
  pre_clip_grad_norm and post_clip_grad_norm carry the caller's measured unscaled values.
  AMP skipped and pending overflow flags preserve the observation in metrics and exclude
  those gradients from detector references. Ordinary-precision nonfinite observations
  retain their immediate stopping behavior.

### Ownership and dependency

| Files | Review ownership |
| --- | --- |
| `monitor.py`, detector and signal code | Member 1 owns monitoring metrics and detector rules. Coordinate changes to call signatures and returned observations with Member 2. |
| `replay.py` and checkpoint implementation | Member 2 owns mechanics and compatibility. Member 1 owns parity fixtures for replaying monitoring and detector evidence. |
| `session.py`, `schemas.py`, `contracts.py` | Joint review for any API, attempt counter, decision schema, or serialized payload change. |

The optimized monitoring regression uses the existing replay fixture for mixed precision,
clipping, partial accumulation, dropout, BatchNorm and a skipped update. [Monitoring configuration](monitoring_modes.md)

## Current diagnostic artifacts

TrainBisect writes diagnostics to `diagnostic.json` after an observed stop. The verified stopping boundary, candidate causes, and sample interventions describe different evidence. A boundary is populated only when the replay verifier establishes one. Candidate entries report supporting and conflicting observations. An intervention-supported entry requires the stopping condition to clear under candidate removal and persist under the same-size control removal from the restored state.

New reports can include `replay_fidelity`, `replay_performance`, `investigation_budget` and `missing_evidence`. The replay-step limit bounds localization work, and the post-localization budget controls extra attribution operations and interventions. Older runs can omit these fields. The HTTP API exposes diagnostic metadata and summaries. Raw checkpoints and dataset files stay on the training host. [Current API reference](api_reference.md)
