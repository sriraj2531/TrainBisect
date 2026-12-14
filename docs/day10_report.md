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

## Checkpoint 2. Optimized notebook

The returned Colab baseline ZIP passed all 23 checksum checks. The 45 timing runs and
15 CUDA traces covered all planned arms. Frozen V3's four-step ResNet-18 trace recorded
3,270 device-to-host copies and 3,276 runtime synchronization events. Median
checkpoint time was 3,337 ms in the 16-step ResNet-18 run. [Verified GPU baseline](results/day10/gpu/baseline/README.md)

The branch incorporated Member 2's main merge at beb10e093fda9f25d9a6f4be4405a0fd3bd4d887
before the optimization. The synced suite passed 1,150 tests with one CUDA skip.
Metric collection now batches scalar norms by device and dtype, uses guarded FP32
accumulation and preserves extreme finite values. Hooks keep small summaries and
essential finiteness evidence. Buffered JSONL writes and checkpoint-based status
throttling are optional. Full, lightweight, adaptive and investigation modes share
the existing observer and detector state. V3 calibration adds warning persistence,
deduplication and transition handling while retaining the existing hard stops.
[Monitoring modes](monitoring_modes.md) · [Shared contracts](contracts.md)

| CPU model | Frozen V3 | Current V3 | Optimized full | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| MLP | 116.74 ms | 150.92 ms | 126.43 ms | 114.61 ms |
| CNN | 146.52 ms | 200.05 ms | 183.60 ms | 143.12 ms |
| ResNet-18 | 14,118.50 ms | 14,836.99 ms | 10,338.80 ms | 8,120.17 ms |

Adaptive reached 33.6% overhead for CPU ResNet-18, the sole arm in the table below
the 50% CPU stretch target. Full mode was faster than current V3 on all three
models. Its MLP and CNN totals exceeded frozen Day 9, alongside higher measured
checkpoint cost in the current implementation.
[CPU timings and ablations](results/day10_cpu_benchmark.md) · [CPU and CUDA profiling](results/day10_profiling.md)

All 81 timed candidate cases matched the frozen model and optimizer fingerprints.
All 21 optimized differential fixtures passed after checking the finite FP64
overflow case against its mathematical norm. The optimized notebook ran end to
end in offline CPU smoke mode and verified its ZIP, 13 timed runs, 13 traces,
six replay controls and two CPU mixed-precision tests.
The full regression suite passed 1,163 Python tests with two CUDA skips and zero
failures. All 237 frontend tests passed and the Vite production build succeeded.
[Offline notebook verification](results/day10/cpu/optimized/notebook_validation.json)

On the held-out CPU controls, calibrated V3 raised stop precision from 88.9% to
100% by removing three stops on warning-policy activation-shift trials. Both
configurations detected all 24 planned stop-policy faults and had zero false
stops across 24 healthy trials. Eight detections took one to three additional
attempts under calibration. All 24 calibrated stops reproduced a verified replay
boundary. The configurations remain opt-in while the GPU evaluation is pending.
[Held-out detection and replay](results/day10_cpu_benchmark.md#held-out-detection-and-replay)

The optimized notebook pins b8635298c909c85f8832fced7de2a3c72032b865. The local
offline bundle is artifacts/day10_kaggle/trainbisect_day10_optimized_source.zip.
Run it on a Tesla T4 and return the executed notebook and
trainbisect_day10_gpu_optimized_results.zip. GPU speed, stop recall, healthy
false stops and the 36 replay controls remain acceptance gates for the returned run.
[Optimized notebook](../notebooks/day10_gpu_optimized.ipynb) · [Execution instructions](results/day10/gpu/README.md#run-the-optimized-comparison)
