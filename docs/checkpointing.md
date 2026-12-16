# TrainBisect — Checkpoint Management

## Overview

The CheckpointManager captures and restores training states to support deterministic replay and anomaly localization.

## Supported Training State

Each checkpoint contains:

- Model parameters and buffers
- Optimizer state
- Detector state
- Python random number generator state
- NumPy random number generator state
- PyTorch CPU random number generator state
- Last completed training step
- First observed anomaly step
- Model and submodule training modes
- Epoch and scheduler state when supplied by training
- PyTorch CUDA random states when CUDA was initialized
- Registered GradScaler, custom generators, sampler and custom state
- Accumulation cursor, optimizer update count, and pending gradients within a partial cycle
- Configuration and batch plan references
- Replay environment and checkpoint format metadata

## Checkpoint Naming

Checkpoints use the following naming convention:

`checkpoint_000025.pt`

The default checkpoint interval is 25 completed training steps.

Checkpoint 0 represents the initial training state.

## Public Interface

### save()

Persists a full-precision CPU snapshot and returns the checkpoint path. Configure
`async_queue_size` and call `save_async()` for a bounded background writer. The
snapshot is copied before submission returns. Finish all writes with `flush()`
or `close()`, or inspect each returned future for its result.

The caller is responsible for invoking this method at the required checkpoint intervals.

### restore()

Restores the model, optimizer, detector, training mode and random number generator states.

Returns the completed training step and first observed anomaly.

### nearest_checkpoint()

Returns the checkpoint with the largest recorded step that does not exceed the requested target step.

Raises FileNotFoundError when no suitable checkpoint exists.

## Reliability

The writer seals each checkpoint with a SHA-256 integrity manifest and replaces
the destination atomically after serialization and flush. Restore checks the
format, required fields and manifest before loading state. Replay emits a
warning when the recorded device or execution environment differs.

`max_checkpoints` and `storage_budget_bytes` bound committed checkpoint storage.
Retention removes the oldest eligible checkpoints. It preserves step zero,
checkpoints marked as diagnostic evidence, pinned steps, and files whose
protection status cannot be verified. A save that cannot fit raises
`CheckpointBudgetError`. The public session records rejected saves in
`status.json`. A configured replay distance can make localization inconclusive
when an independently verified prefix is too far away.

## Security

Current checkpoints use PyTorch's restricted `weights_only=True` loader.
Custom state must serialize as ordinary tensors and supported Python values.
Files from older runs that need the unrestricted pickle decoder require the
explicit `trusted_legacy=True` setting. Use it only for an authentic checkpoint
whose origin you trust. The integrity hash detects accidental modification.

## Current Limitations

- CUDA replay requires a compatible device runtime. The Day 10 local compatibility tests use CPU.
- Replay adapters must regenerate the original batch and augmentation order. Distributed checkpoint coordination is outside this interface.
- The initial anchor and pinned evidence can fill the committed storage budget. Temporary writes also need space for one pending on-disk file.
- Checkpoints represent completed attempts, including valid partial accumulation. The interrupted portion of a failed attempt is represented by diagnostics.

## Testing

Run checkpoint tests using:

`python -m pytest tests/test_checkpoint.py -v`

Run the complete project test suite using:

`python -m pytest -v`

## Restore a failing attempt for investigation

`ReplayEngine.prepare_step(step)` is a context manager for inspecting the attempt at `step`. It restores the latest checkpoint at or before `step - 1`, replays the healthy prefix, applies the adapter's scheduled changes, and loads the recorded batch. It keeps the pre-forward model, optimizer, detector, and random state isolated from the training context.

`PreparedStep.evaluate()` measures the original batch with the same forward, backward, monitor, and detector logic that runs during training. Pass a smaller `ReplayBatch` to evaluate a sample removal from the same pre-forward state. These observations end before an optimizer update.

Counterfactual diagnosis reuses that restored state for candidate and control removals. Training-mode BatchNorm recomputes its batch statistics for each replay. If a matched comparison cannot separate the candidate effect from the changed batch composition, the report records an ambiguous result. A diagnosis budget can limit counterfactual work after the boundary has been verified.

## Day 2 Validation Results

- Checkpoint tests: 25 passed
- Schema tests: 3 passed
- Smoke tests: 5 passed
- Total tests: 33 passed
- Failed tests: 0
- Execution time: 4.13 seconds
- Platform: Windows
- Python version: 3.13.7

Deterministic training continuation was verified
using a CPU-based PyTorch training example.
