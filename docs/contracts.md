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

## Current diagnostic artifacts

TrainBisect writes diagnostics to `diagnostic.json` after an observed stop. The verified stopping boundary, candidate causes, and sample interventions describe different evidence. A boundary is populated only when the replay verifier establishes one. Candidate entries report supporting and conflicting observations. An intervention-supported entry requires the stopping condition to clear under candidate removal and persist under the same-size control removal from the restored state.

New reports can include `replay_fidelity`, `replay_performance`, `investigation_budget` and `missing_evidence`. The replay-step limit bounds localization work, and the post-localization budget controls extra attribution operations and interventions. Older runs can omit these fields. The HTTP API exposes diagnostic metadata and summaries. Raw checkpoints and dataset files stay on the training host. [Current API reference](api_reference.md)
