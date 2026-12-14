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
