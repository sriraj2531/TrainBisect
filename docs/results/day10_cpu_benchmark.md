# Day 10 frozen CPU baseline

Measured 45 wall-clock runs on AMD Ryzen 7 170 with Radeon Graphics with 1 PyTorch thread.
The five arms share each seed, batch plan, initial state and optimizer. Three repetitions rotate arm
order. Each repetition uses four untimed warm-up steps on a separate model, followed by 16 measured
steps on a fresh model. The timed step latencies are pooled across repetitions. P95 uses nearest
rank. Paired overhead is the median across repetition-wise percentage changes in total wall time,
which includes session entry, logging and checkpoint work. The profiler is active only in the
separate trace runs.

| Model | Arm | Median run ms | Mean step ms | Median step ms | Step SD ms | P95 step ms | Median samples/s | Paired overhead |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | Bare PyTorch | 11.50 | 0.672 | 0.563 | 0.242 | 1.427 | 11126.5 | 0.0% |
| MLP | Activation hooks | 23.47 | 1.448 | 1.332 | 0.328 | 2.172 | 5453.1 | 105.3% |
| MLP | Monitor | 50.29 | 3.140 | 2.977 | 0.397 | 4.030 | 2545.2 | 341.9% |
| MLP | V3 observer | 57.40 | 3.647 | 3.349 | 0.701 | 5.304 | 2230.0 | 415.7% |
| MLP | Frozen V3 session | 98.54 | 5.258 | 4.112 | 3.389 | 16.361 | 1299.0 | 736.5% |
| CNN | Bare PyTorch | 28.14 | 1.842 | 1.569 | 0.526 | 2.941 | 4548.1 | 0.0% |
| CNN | Activation hooks | 87.80 | 5.548 | 5.381 | 0.714 | 7.154 | 1457.9 | 212.0% |
| CNN | Monitor | 93.69 | 5.963 | 5.761 | 0.777 | 6.924 | 1366.2 | 232.9% |
| CNN | V3 observer | 109.77 | 6.677 | 6.497 | 0.812 | 8.329 | 1166.0 | 282.8% |
| CNN | Frozen V3 session | 150.85 | 8.172 | 6.914 | 3.570 | 19.362 | 848.5 | 447.9% |
| ResNet-18 | Bare PyTorch | 6098.84 | 377.321 | 368.872 | 22.837 | 434.393 | 21.0 | 0.0% |
| ResNet-18 | Activation hooks | 10228.71 | 671.387 | 641.579 | 57.589 | 793.329 | 12.5 | 75.4% |
| ResNet-18 | Monitor | 13321.08 | 832.982 | 829.378 | 23.405 | 865.000 | 9.6 | 118.4% |
| ResNet-18 | V3 observer | 13222.62 | 847.944 | 828.332 | 64.772 | 976.466 | 9.7 | 116.8% |
| ResNet-18 | Frozen V3 session | 14185.10 | 884.766 | 862.974 | 52.542 | 974.255 | 9.0 | 135.7% |

| Frozen V3 model | Process high-water RSS MiB | Median checkpoint ms per run |
| --- | --- | --- |
| MLP | 376.6 | 22.66 |
| CNN | 376.6 | 22.13 |
| ResNet-18 | 580.4 | 272.01 |

Process high-water RSS is cumulative within the Python process and includes PyTorch and dataset
memory. The raw rows also provide before/after process RSS. GPU allocator and CUDA event counts
are unavailable in this CPU campaign.

## Frozen Day 9 historical comparisons

These percentages were recomputed from the original paired Day 9 timing records. CPU and GPU
campaigns use separate seeds and hardware. Compare devices descriptively.

| Day 9 model | CPU V3 overhead | Tesla T4 V3 overhead |
| --- | --- | --- |
| MLP | 951.1% | 404.4% |
| CNN | 430.1% | 572.2% |
| ResNet-18 | Unavailable | 454.9% |

## Correctness and artifacts

All nine model/repetition pairs had identical per-step loss, final model state, and final optimizer
fingerprints across the five timing arms. The separate differential harness matched 21 fixtures
across the frozen source and synced main. These comparisons establish a baseline for a future
candidate.

[Structured summary](day10_cpu_benchmark.json) · [Raw timing records](day10/cpu/timing_raw.json) ·
[Profiler breakdown](day10_profiling.md). The raw Chrome traces and a checksummed full ZIP are
available locally at runs/day10-cpu-baseline/traces/ and runs/day10-cpu-baseline_results.zip.

## Paired optimized candidate

The rerun used the standard Day 9 MNIST workload with eight examples per batch,
four warm-up steps, sixteen timed steps and three repetitions per arm. MLP and CNN
ran all 11 candidate arms and the two frozen arms. ResNet-18 ran the five candidate
arms shown below and both frozen arms. Profiler traces use separate four-step trials.

The modern V3 arm uses the synchronized Member 2 code with the reference collector.
The candidate source for these timings is f6e232651b616751d71d5b1fc0a104318358cb05.
The GPU notebook source adds a standalone differential comparison fix on top of it.

| Arm | MLP total ms | CNN total ms | ResNet-18 total ms |
| --- | ---: | ---: | ---: |
| Bare PyTorch, frozen process | 10.54 | 28.55 | 5,804.62 |
| Frozen Day 9 V3 | 116.74 | 146.52 | 14,118.50 |
| Bare PyTorch, candidate process | 9.09 | 25.98 | 6,020.64 |
| Current V3, reference collection | 150.92 | 200.05 | 14,836.99 |
| Scalar batching only | 133.87 | 187.65 | |
| FP32 norm accumulation only | 134.02 | 209.11 | |
| Fast activation hooks only | 152.61 | 189.33 | |
| Buffered logs and throttled status only | 148.48 | 209.80 | |
| Optimized full | 126.43 | 183.60 | 10,338.80 |
| Lightweight | 115.79 | 145.43 | 9,666.53 |
| Adaptive | 114.61 | 143.12 | 8,120.17 |
| Optimized full with calibrated V3 | 117.75 | 181.90 | |
| V5 opt-in | 166.13 | 205.01 | |

| Model | Frozen paired overhead | Full paired overhead | Adaptive paired overhead | Adaptive speedup over frozen |
| --- | ---: | ---: | ---: | ---: |
| MLP | 1,017.6% | 1,215.1% | 1,158.5% | 1.02× |
| CNN | 404.1% | 536.4% | 468.9% | 1.02× |
| ResNet-18 | 143.2% | 71.7% | 33.6% | 1.74× |

Full mode reduced median ResNet-18 time by 26.8% against frozen Day 9 and adaptive
reduced it by 42.5%. Against current V3, full mode was faster on all three models.
MLP and CNN were slower in full mode against frozen Day 9. The two faster sampled
arms brought those totals close to frozen Day 9.

Median checkpoint time in the current V3 MLP and CNN arms was 77.72 ms and
80.64 ms, compared with 22.20 ms and 19.38 ms in the frozen runs. Checkpoint
measurements include the save call and can fluctuate with file-system activity.
The small standalone timing arms show mixed effects across models and repetitions.
The CSV records sample throughput, high-water RSS and the full latency distributions.
[Comparison](day10/cpu/optimized/comparison.csv)

All 81 candidate timing rows matched the frozen training-state fingerprint, seed,
batch size, step count and sample count. The independent differential comparison
covered 21 numerical, detector and replay fixtures. The FP64 overflow case was
compared with a scaled mathematical norm. [Healthy parity](day10/cpu/optimized/parity.json)

The raw timing rows and profiler event summaries are in the optimized CPU results
folder. Full CPU traces remain under runs/day10-cpu-paired-frozen/traces and
runs/day10-cpu-paired-candidate/traces. [Raw candidate timings](day10/cpu/optimized/candidate_timing_raw.json)

### Held-out detection and replay

Each arm ran 24 healthy MLP and CNN controls and 32 injected scenarios at up
to 26 attempts. Healthy cases covered both clean and scheduled training at seeds
419, 431, 449, 463, 479 and 491. Fault cases used the first two held-out seeds and
the severe level of eight preselected categories. Calibration settings were fixed
before running these workloads. The separate synthetic statistics benchmark used seed 411.

| Detector and monitoring | Healthy false stops | Stop precision | Executed stop recall | Planned stop recall | Stop F1 | Warning precision | Mean delay, steps | Verified localizations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen V3 | 0/24 | 88.9% | 100% | 100% | 94.1% | 7.2% | 0.00 | 27/27 |
| Current V3, full, lightweight and adaptive, each | 0/24 | 88.9% | 100% | 100% | 94.1% | 7.2% | 0.00 | 27/27 |
| Optimized full with calibrated V3 | 0/24 | 100% | 100% | 100% | 100% | 7.1% | 0.42 | 24/24 |
| V5 | 4/24 | 77.4% | 100% | 100% | 87.3% | 6.0% | 0.00 | 31/31 |

All 32 planned faults executed in each arm. All 24 planned stop-policy faults
were observable and detected within the Day 9 match window. This includes every
observable single-attempt stop-policy fault. Warning precision counts matched
warning-policy episodes over all warning episodes, using the Day 9 definition.
The 0/24 healthy rate meets the observed 5% target for V3. Its two-sided 95% Wilson
interval extends to 13.8%.

Calibration removed three out-of-policy stops on activation-shift trials. It
delayed four loss-spike stops by one step and four intermittent-fault stops by
one to three steps. The hard nonfinite cases kept zero delay. Warning precision
was similar across the V3 arms. The CUDA fault and replay comparisons are still required.
[Frozen detection](day10/cpu/optimized/frozen_detection_summary.json) ·
[Candidate detection](day10/cpu/optimized/candidate_detection_summary.json)

The complete local evaluation archive is
runs/day10-cpu-optimized-evidence.zip. It holds the raw detection rows, timing records,
compressed profiler traces and their checksums.

### Reproduce the paired CPU timings

```powershell
$frozen = "af078425b31dedad0c3287d091ed4fefaadc5050"
$timingCandidate = "f6e232651b616751d71d5b1fc0a104318358cb05"
git archive --format=zip --prefix=TrainBisect/ --output=runs/day10-candidate-repro.zip $timingCandidate
.\venv\Scripts\python.exe experiments/day10_optimized.py --source artifacts/day9_kaggle/trainbisect_day9_source.zip --revision $frozen --device cpu --data data --arm frozen --timing-only --output runs/day10-frozen-timing-repro
.\venv\Scripts\python.exe experiments/day10_optimized.py --source runs/day10-candidate-repro.zip --revision $timingCandidate --device cpu --data data --arm candidate --timing-only --output runs/day10-candidate-timing-repro
```
