# TrainBisect Day 10 optimization sprint

## Checkpoint 1. Frozen baseline

Phase A is complete for CPU and ready for the Kaggle handoff. The branch was fast-forwarded from
fa2a83005c4133ad8e3dab32e2b307e5a86c81ae to main at d54a6772852d6aada52824e23fb2ea126f110cbf.
The synced unmodified Python suite passed 509 tests. The existing untracked Day 9 notebook and
result ZIP remain in place. The teammate branch at 46a0067 contained a replay profiler and checkpoint
index. The proposed monitoring, checkpoint, and update boundaries are documented for joint review.
[Shared contracts](contracts.md)

The profiling target is af078425b31dedad0c3287d091ed4fefaadc5050, the exact source used in the
verified Day 9 Kaggle run. The historical Day 9 CPU measurements used
8ddd14bfa32f1fb285e67c35874d74774ab92348. The two pins share the monitoring and training
implementation. Historical measurements and notebooks keep their original values.
[Day 9 evaluation](day9_report.md)

- [CPU baseline comparison](results/day10_cpu_benchmark.md) and [structured results](results/day10_cpu_benchmark.json)
- [Profiler findings and measurement scope](results/day10_profiling.md)
- [Kaggle execution instructions and expected output](results/day10/gpu/README.md)
- [Frozen GPU baseline notebook](../notebooks/day10_gpu_baseline.ipynb)

The Phase A changes passed 513 Python tests, with zero failures or skips and the existing FastAPI
dependency deprecation warning. The clean notebook passed structure and syntax checks and all five
code cells ran through the offline CPU smoke path. The smoke exported and verified five timing
rows, five traces, and a checksummed results ZIP. The default CUDA path rejected the CPU host.

To reproduce the standard CPU baseline, use the frozen source ZIP and a fresh output directory.
The MNIST root below uses the same cached dataset as the Day 9 CPU evaluation.

```powershell
.\venv\Scripts\python.exe experiments/day10_baseline.py --source artifacts/day9_kaggle/trainbisect_day9_source.zip --data data --device cpu --output runs/day10-cpu-baseline-repro --runner-revision 823a35dc695685ad0187d06fa02cd9eedfdaa585
```

## Differential harness

The capture tool imports each source in a fresh process. It checks loss, activation and parameter
statistics, gradient norms and flags, warnings, stopping decisions, final model and optimizer state,
and replay boundaries. It covers dense FP16, BF16, FP32 and FP64, complex and sparse norms, empty and
zero tensors, a missing gradient, huge finite values, and four nonfinite loss or gradient paths.
The frozen source and the synced reference agree on all 21 fixtures. The comparison uses exact
flags, decisions, replay boundaries, and state, with dtype-appropriate tolerance for finite metrics.

| Observation dtype | Relative tolerance | Absolute tolerance |
| --- | ---: | ---: |
| FP16 | 2e-3 | 2e-7 |
| BF16 | 8e-3 | 2e-7 |
| FP32 / complex64 | 1e-6 | 1e-7 |
| FP64 / complex128 | 1e-12 | 1e-14 |

```powershell
git archive --format=zip --prefix=TrainBisect/ --output=runs/day10-synced-source.zip d54a6772852d6aada52824e23fb2ea126f110cbf
.\venv\Scripts\python.exe experiments/day10_differential.py capture --source artifacts/day9_kaggle/trainbisect_day9_source.zip --revision af078425b31dedad0c3287d091ed4fefaadc5050 --output runs/day10-frozen-capture.json
.\venv\Scripts\python.exe experiments/day10_differential.py capture --source runs/day10-synced-source.zip --revision d54a6772852d6aada52824e23fb2ea126f110cbf --output runs/day10-synced-capture.json
.\venv\Scripts\python.exe experiments/day10_differential.py compare runs/day10-frozen-capture.json runs/day10-synced-capture.json --output runs/day10-baseline-parity.json
```

## Pending checkpoints

The user runs the baseline notebook before Member 1 inspects GPU traces or chooses GPU-dependent
optimizations. Metric, hook and logging optimizations, monitoring modes, V3 calibration, comparative
acceptance gates, and the optimized Kaggle notebook follow at the next checkpoint. Member 2 owns
the checkpoint and replay implementation and the AMP, accumulation, and clipping integration.
