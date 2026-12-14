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

## 12. Day 10 joint integration proposal

**Status:** Draft for Member 1 and Member 2 review. The Phase A profiler and parity harness use the
existing interfaces. The fields and modes below are proposals for later implementation.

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

### Proposed monitoring and observer interface

| Topic | Proposed contract |
| --- | --- |
| Configuration | An additive, versioned monitor configuration carries mode, sampling interval, escalation persistence, cooldown, and evidence limits. Legacy configuration selects full collection. |
| Full mode | Collect the same signals as the reference. The differential harness checks numeric observations, categorical decisions, and training and replay outcomes. |
| Lightweight mode | Check essential finite signals on every attempt and collect detailed statistics on a configured schedule. Keep this mode opt-in. |
| Adaptive mode | Record transitions from low-cost monitoring to investigation and back after persistence and cooldown. The last completed attempt and prior collected evidence determine the schedule. Keep this mode opt-in. |
| Investigation mode | Increase evidence collection within configured limits. Model, gradient, optimizer, and learning-rate updates remain under the existing training-loop owner. |
| Signal availability | Expose availability separately from the value. Suggested reason categories are sampled out, unsupported, inactive, and unavailable after a skipped backward pass. A sampled-out or unavailable value remains absent or null. A measured zero remains a numeric zero. |
| Observer decision | Extend existing results additively where needed with effective mode, availability, and evidence. Hard failures stop immediately. Warnings indicate observations that can escalate collection. A warning or heuristic confidence label does not imply a calibrated probability of failure. |
| Report | Preserve existing metrics, anomalies, report and localization keys and their consumers. New mode, availability, and evidence fields are optional for readers of older runs. |

### Proposed checkpoint and optimizer-update interface

- Persist an optional versioned monitoring state with effective mode, sampling position,
  streak and cooldown counters, and any detector state needed to reproduce decisions. Restore it
  before running the next replay attempt. Older checkpoints use the compatible default for the
  recorded configuration. Member 2 owns checkpoint serialization, restore validation, and the
  replay wiring. Member 1 owns the semantics and test fixtures for monitoring state.
- Distinguish the attempted training step, the accumulation micro-batch index, and whether the
  optimizer update actually applied. Accumulation produces multiple micro-batches for one
  update boundary. Replay must reproduce the grouping and update-skipped decisions. Localization
  coordinates need an explicit convention before either branch adds these counters publicly.
- An AMP scaler skip records why the update did not apply. The training-loop integration owns
  scaler updates and counter semantics. Available gradient evidence should identify whether it
  came from before or after unscale and clipping. Hard finite checks must remain active in the
  ordinary precision path. An expected scheduler transition can inform soft-signal handling.

### Ownership and dependency

| Files | Review ownership |
| --- | --- |
| `monitor.py`, detector and signal code | Member 1 owns monitoring metrics and detector rules. Coordinate changes to call signatures and returned observations with Member 2. |
| `replay.py` and checkpoint implementation | Member 2 owns mechanics and compatibility. Member 1 owns parity fixtures for replaying monitoring and detector evidence. |
| `session.py`, `schemas.py`, `contracts.py` | Joint review for any API, attempt counter, decision schema, or serialized payload change. |

At the Phase A sync, the teammate branch contained replay profiling and checkpoint-index work.
The accumulation, AMP-skip, and clipping observer interfaces need agreement before the dependent
monitoring and calibration changes can be tested. This draft records the proposed boundary for that review.
