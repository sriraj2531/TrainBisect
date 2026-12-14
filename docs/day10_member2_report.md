# Day 10 replay and training compatibility

## IMPLEMENTED

- Binary checkpoint probes estimate cost from the sorted checkpoint index. Sequential replay verifies directly. Automatic selection compares both costs, including verification. The existing bounded cache retains isolated CPU snapshots and invalidates entries when checkpoint files change.
- A probe can only rule out a failure it replayed. The verifier checks the observed failure against initial-anchor replay or an eligible, independently certified healthy prefix. Missing, corrupt, inconsistent and over-budget evidence produces explicit outcomes. Prefix reuse is opt-in and uses the existing checkpoint, state and provenance validation.
- The public session supports caller-owned attempts through `observe_step()` and an optional replay callback. It records micro-batch IDs, accumulation positions, update boundaries, actual optimizer-update counts, AMP skip decisions and unscaled pre/post-clipping norms. An interrupted attempt retains available metrics and propagates the training exception.
- Checkpoints preserve model, optimizer, detector, scheduler, CPU/CUDA RNG, scaler, named generators, sampler, custom registered state and pending accumulation gradients. Periodic spacing can adapt to measured step and checkpoint cost. Retention bounds committed storage and preserves the initial anchor, pinned diagnostics and unrecognized checkpoint evidence.
- The manager captures full-precision CPU snapshots before submitting writes to a bounded queue. It publishes a sealed checkpoint with a same-directory atomic replace. Restore checks the embedded SHA-256 manifest and uses restricted loading, with explicit trust required for legacy pickle. Environment changes produce warnings.
- The batch-source session keeps registered replay template tensors on CPU and constructs isolated execution contexts on demand. The optional self-test compares two observation trajectories, their boundaries and terminal state fingerprints. It can also compare the paused live state.

## VERIFIED

The starting Python suite passed **1,106 tests** at `b6c7c90`. After adding the CUDA handoff, the full suite passed **1,146 tests with one CUDA skip** in 143.87 seconds. All original Python tests passed. The frontend suite passed **237 tests across 15 files**.

The CPU compatibility regressions exercise real PyTorch autocast and GradScaler overflow, including an overflow saved mid-accumulation, scaler backoff and an unchanged optimizer on the skipped boundary. They also cover gradient clipping, scheduler and optimizer parity, dropout, BatchNorm, custom generators, sampler state, observer errors and exact live-versus-replay fidelity. Reliability regressions cover interrupted writes, missing files, corrupted manifests, storage-budget exhaustion, concurrent queue backpressure, sparse snapshots and explicit legacy trust.

Localization tests exhaust every nonempty transient failure pattern across five simulated attempts and compare both strategies. They also cover distance-limited verification, retention-aware costs, and reusing or losing a real certified checkpoint. The adaptive tests cover cost and replay-distance bounds. A live async retention test finishes four attempts with only three committed checkpoints, including the initial anchor and a snapshot with pending gradients.

### CPU strategy comparison

Seven measured runs per strategy, following two warmups, used the same deterministic demo failure at step 73 and a four-entry cache. Memory is sampled process RSS at 2 ms intervals, including the Python and PyTorch runtime. The fidelity tests ran after the timed samples.

| Strategy | Median time | Restores | Replay invocations | Replayed attempts | Maximum sampled RSS | Maximum RSS growth | Committed checkpoint bytes | Maximum boundary error | Fidelity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Binary | 301.92 ms | 10 | 10 | 100 | 297,287,680 B | 172,032 B | 210,479 B | 0 steps | 7/7 |
| Sequential | 126.04 ms | 1 | 1 | 73 | 297,287,680 B | 28,672 B | 210,479 B | 0 steps | 7/7 |
| Auto, selected sequential | 132.11 ms | 1 | 1 | 73 | 297,275,392 B | 28,672 B | 210,479 B | 0 steps | 7/7 |

Sequential verified every run with 58.3% lower median latency on this workload. In five separate instrumented binary searches, median checkpoint lookup, context construction, checkpoint restoration and replay execution were 0.45 ms, 2.30 ms, 106.11 ms and 30.78 ms per search. Independent initial-anchor verification took a median of 98.05 ms. The cache hit 25 of 45 lookups and retained an estimated 276,237 bytes at its measured peak.

The terminal-state and observation-trajectory fingerprints matched across all 21 measured runs.

The certified-prefix demo matched the anchored boundary at step 73. Issuing the certificate consumed 70 attempts and 106.37 ms. Its subsequent replay restored once and executed three attempts in 28.55 ms. The independent initial-anchor control executed 73 attempts in 83.90 ms.

### Frozen control matrix on CPU

The Day 10 source completed all 36 replay controls using the Day 9 CUDA matrix on CPU. All recorded experiment IDs, architectures, methods, seeds, run lengths, fault positions, injected steps and verified boundaries matched the historical CUDA records. The campaign used real MNIST with the archived training-tensor fingerprint. All ten checks in the CPU device preflight passed through the restricted checkpoint loader.

Run these commands from the repository root with the existing benchmark requirements.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp runs/day10-member2/final-suite
.\.venv\Scripts\python.exe -m experiments.day10_strategy_benchmark --repeats 7 --warmup 2 --cache-entries 4 --output runs/day10-member2/strategy-comparison.json
.\.venv\Scripts\python.exe -m experiments.day10_replay_profile --repeats 5 --warmup 1 --cache-entries 4 --output runs/day10-member2/replay-profile.json
.\.venv\Scripts\python.exe -m examples.certified_prefix_replay_demo
```

### Files

| Area | Files |
| --- | --- |
| Localization | `bisect.py`, `debugger.py`, `measured_localization.py`, `replay_probe.py`, `replay_strategy.py`, `prefix_verifier.py`, `replay_provenance.py` |
| Training and replay | `__init__.py`, `replay.py`, `schemas.py`, `session.py` plus new `training_state.py`, `replay_factory.py` and `replay_fidelity.py` |
| Checkpoints | `checkpoint.py`, `checkpoint_cache.py` and new `checkpoint_schedule.py` |
| Documentation and measurement | `docs/api_reference.md`, `docs/checkpointing.md`, `experiments/day10_strategy_benchmark.py` and this new report |
| CUDA handoff | New `experiments/day10_cuda_replay.py`, `experiments/day10_pack_cuda_source.py`, `notebooks/day10_cuda_replay.ipynb` and `docs/day10_cuda_handoff.md`, with restricted checkpoint reading in the existing `experiments/day9_performance.py` preflight |
| New regression coverage | `tests/test_checkpoint_reliability.py`, `tests/test_day10_boundary_properties.py`, `tests/test_day10_certified_strategy.py`, `tests/test_day10_public_compatibility.py`, `tests/test_replay_training_compatibility.py`, `tests/test_day10_cuda_replay.py` and `tests/test_day10_cuda_source_pack.py` |

### CUDA acceptance

The submitted Kaggle run completed **36/36 replay controls** on a Tesla T4, with 12 each for MLP, CNN and ResNet-18. The offline verifier independently recomputed the results from the checksummed journal. Every scenario and failure boundary matched the frozen Day 9 CUDA reference, with zero boundary error and zero failed or skipped controls. The journal covered 72 seconds from run metadata creation through the last control.

The device preflight passed all ten checks, including CUDA RNG and optimizer restoration and live-state isolation. The JUnit result recorded **one passing CUDA AMP case** in 2.236 seconds with zero skips, failures or errors. The case exercised GradScaler overflow recovery, skipped updates, pre/post-clipping norms, partial accumulation, Dropout, BatchNorm and exact restored-state fidelity on the original device. The local full-suite skip remains the expected result for a CPU-only host.

| Frozen CUDA method | Day 9 median time | Day 10 median time | Day 10 median restores | Day 10 median replayed attempts |
| --- | ---: | ---: | ---: | ---: |
| Sequential | 184.20 ms | 188.31 ms | 1 | 14 |
| Bisection | 83.47 ms | 119.60 ms | 6.5 | 6.5 |
| Bisection with independent verification | 264.97 ms | 288.10 ms | 7.5 | 20.5 |

The 36 controls recorded **180 restores and 522 replayed attempts** on each revision. Across controls, the median measured CUDA peak allocation fell from 329.84 MiB to 68.18 MiB and the largest peak fell from 629.11 MiB to 367.26 MiB. Median checkpoint storage was 3,147,213 bytes, with a maximum of 492,278,679 bytes. Median per-control wall time was 228.39 ms, up from 202.47 ms. Both campaigns used a Tesla T4 and CUDA 13.0. Day 9 used PyTorch 2.11.0+cu130 and Day 10 used 2.14.1+cu130, so the observed timing and memory changes reflect both source and runtime differences.

The result ZIP was checked against the [pinned handoff](day10_cuda_handoff.md). Its SHA-256 is `61b2448d390c1f5cc522ee2ac442899e21f1782b7c78ffe048aef2db33f9256d`. The reported source archive SHA-256 matches the notebook pin `60bd7f790cbcb1072ecba6c575e87c1c01df77ef03b3b9c687d331d51eb0f7bf`. The running-source fingerprint matches the verified checkout. The original result ZIP and extracted evidence are preserved locally under `runs/day10-member2/cuda-verified`.

```powershell
.\.venv\Scripts\python.exe -m experiments.day10_cuda_replay verify --output runs/day10-member2/cuda-verified/controls
```

## Limits

Custom callback replay can verify the failure boundary. Per-sample attribution uses the default training attempt. User checkpoint components must emit supported state values. Retention counts committed files and requires temporary disk headroom for in-progress saves. An interruption during multi-file retention can leave staged files for recovery.

Day 10 development and the verified CUDA candidate were based on branch `feature/replay` at `b6c7c90`, tracking `origin/feature/replay`.
