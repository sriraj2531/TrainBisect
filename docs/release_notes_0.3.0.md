# TrainBisect v0.3.0 - Neural Network Training Debugger

TrainBisect helps PyTorch users investigate failed training with real-time anomaly detection, adaptive statistical monitoring, checkpoint restoration and independently verified replay boundaries.

## Highlights

- Stable V3 defaults, with opt-in Lite, Balanced and Full monitoring presets. Balanced is the recommended general-purpose opt-in; Lite reduces collection cost and Full collects comprehensive detail.
- Loss, numerical, gradient, input and supported activation/sample signals, with tier escalation and separate suspicious-signal and emitted-warning counts.
- Integrity-checked checkpoints, bounded asynchronous persistence, configurable retention and reproducible model, optimizer, RNG and registered training state.
- Deterministic replay, binary-search candidate localization, sequential replay and automatic strategy selection. Verified boundaries require independent replay evidence.
- Evidence-ranked diagnostic leads, layer and sample evidence, and bounded matched sample-removal experiments where supported.
- CPU and CUDA support; caller-owned loops can reproduce supported mixed precision, gradient clipping and accumulation behavior.
- Python API and CLI, FastAPI backend, and a React dashboard for inspecting runs, launching supported synthetic examples, comparing observations and exporting reports. Dashboard source is in the repository.
- MIT licensing and a comprehensive technical project report in Markdown and PDF.

## Installation

PyPI publication is pending account and Trusted Publisher setup. The validated
wheel is available as a GitHub release asset:

```sh
python -m pip install https://github.com/sriraj2531/TrainBisect/releases/download/v0.3.0/trainbisect-0.3.0-py3-none-any.whl
```

After this version is published on PyPI:

```sh
python -m pip install trainbisect==0.3.0
trainbisect demo --output runs/demo
python -m pip install "trainbisect[serve]==0.3.0"
trainbisect serve --runs-dir runs
```

Requires Python 3.11+ and PyTorch 2.1+. Install the PyTorch build appropriate for your device. For the dashboard, clone this release and run `npm ci` and `npm run dev` in `frontend/`.

## Verified historical performance

The final single-Tesla-T4 campaign completed 747 full trials and a separate 57-trial pilot without execution errors. Balanced detected 72/78 planned faults versus 60/78 for frozen Day 13, with 92.3% recall, 100% observed precision and 0.960 F1. Healthy false stops were 0/12; healthy runs with warnings were 4/12. All 80 designated replay/diagnosis cases localized exactly, including 28 FP16 cases, and 109 GPU correctness tests passed.

| Model | Balanced speedup vs frozen Day 13 | Balanced overhead vs native PyTorch |
| --- | ---: | ---: |
| MLP | 1.40x | 136.8% |
| CNN | 1.35x | 178.8% |
| ResNet-18 | 3.07x | 175.8% |
| ResNet-50 | 2.80x | 264.2% |
| Small Transformer | 1.19x | 65.3% |

Values are medians of matched per-seed ratios. The separate CPU campaign completed 726 trials, matched all 504 GPU detection stopping outcomes and verified 80/80 replay/diagnosis cases. These are archived benchmark results, not new GPU tests for this release preparation. See the [benchmark report](https://github.com/sriraj2531/TrainBisect/blob/main/docs/final_optimization_report.md) and [release validation](https://github.com/sriraj2531/TrainBisect/blob/main/docs/release_validation.md).

## Known limitations

Six planned second faults were never executed because earlier faults stopped training; they remain counted as misses. Observed precision and exact replay apply to the tested workloads. GPU overhead exceeded the 50% target, and the 33.3% healthy-warning rate exceeded the 20% target. The GPU audit verified archived results and pinned source because the executed notebook was unavailable.

Replay requires reproducible batches, complete supported state and sufficient checkpoint/replay budgets. Sparse monitoring can miss transient unsampled evidence. Distributed training and arbitrary framework callbacks are outside the validated scope. Diagnostic leads support manual investigation; automatic fault correction is outside this release.

Both Python distributions include the core library, backend, runtime examples, seven API benchmark resources and MIT license. SHA256SUMS identifies the attached wheel and source archive. Third-party components retain their own terms.
