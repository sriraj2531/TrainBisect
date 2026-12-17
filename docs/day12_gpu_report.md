# Day 12 GPU evaluation

The Colab run on one NVIDIA Tesla T4 completed both profiles. The full campaign recorded 956 completed trials, 112 planned V4 skips, and zero errors. The pilot recorded 106 completed trials, 14 planned V4 skips, and zero errors. V4 was unavailable in the pinned source.

## Verification

All eight benchmark code cells in the executed notebook matched commit `8d176e4e6e66955a2f98a784bdcfc7c9e67eb8ff` and ran in order without errors. The ninth cell copied the archive into Colab's download folder. All 43 exported files matched their SHA-256 digests. The embedded and standalone source archives had the same digest, and all 312 source files matched the two Git trees. The candidate was `dcd0bf2cd8ce8f8f22c28c92cb85641689c404ab` and the frozen baseline was `3dbde12165be7c17292fae6add45129dd5864d6c`. The received results ZIP SHA-256 was `059a1eee43c697730f534fc6629bcbdab6ca6744065d7e458ec2ac9435c0c7be`.

The runtime recorded Linux, a Tesla T4 with 14.56 GiB of device memory, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, and CUDA 13.0. The notebook verified an FP16 matrix multiply, an FP32 reduction, and the expected gradients. The device preflight passed 10 checks, including device RNG restoration and isolation of training weights and optimizer state. All 53 correctness tests passed with zero skips. The CUDA tests exercised AMP observation and replay with clipping, dropout, batch normalization, and partial gradient accumulation.

Both raw rosters matched the pinned campaign. The recomputed detection, per-fault, timing, replay, and diagnosis tables matched the exported tables. Completed rows had positive training times, elapsed times through the last step that fit within flushed wall time, and reported GPU allocation within device capacity. All completed timing runs used the planned step count.
[Verification record](results/day12/gpu/verification.json), [hardware](results/day12/gpu/hardware.json), [test results](results/day12/gpu/correctness.xml)

## Detection

Each available detector ran on 96 injected-fault cases and 16 healthy controls across the MLP and CNN. The GPU and CPU runs had identical anomaly types, severities, and event steps across all 672 completed detection trials.

| Detector | True stops | Missed faults | Stop precision | Stop recall | Clean false stops |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 34 | 62 | 100% | 35.4% | 0 |
| V2 | 65 | 31 | 100% | 67.7% | 0 |
| V3 | 69 | 27 | 100% | 71.9% | 0 |
| V4 | — | — | — | — | — |
| V5 | 69 | 27 | 100% | 71.9% | 0 |
| V6 | 34 | 62 | 100% | 35.4% | 0 |
| V7 | 48 | 48 | 100% | 50.0% | 0 |

V3 classified all 69 matched stops, and V7 classified 47 of 48. V3 raised warnings on 10 clean runs, V6 on two, and V7 on five. Matched stops had a median latency of zero steps. Median elapsed time for the matched stops was 8.96 ms for V3, 3.58 ms for V6, and 3.19 ms for V7. Each latency median covers the faults that detector caught.
[Detection summary](results/day12/gpu/full/detection.csv), [per-fault results](results/day12/gpu/full/per_fault.csv)

## Runtime and scalability

The timing campaign used FP32 on the five test architectures with 24 steps per run and four matched seeds per model. Batch sizes alternated between 8 and 16. Overhead is the median of `100 × (instrumented time / native time − 1)` across matched pairs. Speedup is the median of paired frozen-to-Phase 2 flushed wall-time ratios. The frozen configuration uses V3 and fixed synchronous checkpoints. The full Phase 2 configuration uses V7 and bounded adaptive asynchronous checkpoints.

| Model | Native median | V7 monitoring overhead | Full Phase 2 median | Full overhead | Speedup vs. frozen Day 10 | Full throughput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 29.0 ms | 74.8% | 107.6 ms | 271.4% | 2.45× | 2,653 samples/s |
| CNN | 34.1 ms | 95.8% | 124.7 ms | 267.0% | 2.52× | 2,244 samples/s |
| ResNet-18 | 427.2 ms | 20.3% | 2.14 s | 425.8% | 2.35× | 136 samples/s |
| ResNet-50 | 642.7 ms | 87.9% | 6.38 s | 817.7% | 1.73× | 51 samples/s |
| Small Transformer | 164.0 ms | 26.6% | 260.0 ms | 59.0% | 3.28× | 1,100 samples/s |

On ResNet-50, fixed asynchronous checkpointing reduced median training-thread blocking from 3.96 s to 1.38 s and flushed runtime from 4.62 s to 4.02 s compared with fixed synchronous checkpointing. In the full Phase 2 ResNet-50 run, the median device transfer was 0.48 s and median checkpoint persistence was 5.53 s. Persistence includes serialization and integrity work. These components can overlap training. The maximum allocation across the full campaign was 2.93 GiB in a ResNet-50 replay trial. Timing trials report PyTorch allocator usage and do not measure GPU utilization.

The largest same-batch timing spread was on full ResNet-50 at batch size 8. Seed 601 took 15.74 s after warnings reduced the checkpoint interval from 12 steps to two and triggered 10 writes. Seed 641 took 3.34 s with three writes. The slow run took longer than its 8.59 s frozen control and remains included in the reported median. The raw timings support checkpoint activity as a contributor to the spread.

In eight-step CUDA traces on the MLP and CNN, V3 recorded 633 and 681 CUDA synchronization events respectively. V7 recorded 29 on each model. Device-to-host copy counts fell from 632 and 680 to 28 on each model. The traces measure operator activity over a short window.
[Timing and ablation results](results/day12/gpu/full/timings.csv), [operator counts](results/day12/gpu/operator_profile.csv)

## Replay and diagnosis

All 60 full-profile trials localized the injected step exactly across five architectures. All 30 non-finite-gradient reports included the affected classifier layer. The corrupted input ranked first in all 30 input-fault trials. The reported anomaly category matched all 60 injections. These short runs measure replay from limited training histories.

| Strategy | Exact boundaries | Median localization | Median replayed steps | Median checkpoint restores |
| --- | ---: | ---: | ---: | ---: |
| Binary with verification | 20 / 20 | 1,557 ms | 43 | 7 |
| Sequential | 20 / 20 | 498 ms | 15 | 1 |
| Automatic | 20 / 20 | 499 ms | 15 | 1 |

CPU and T4 emitted identical stop-level event sequences in all 60 replay trials. Earlier warnings differed in 12 ResNet-50 trials, while the verified boundaries agreed in all 60.
[Replay results](results/day12/gpu/full/replay.csv), [diagnosis audit](results/day12/gpu/full/diagnosis_summary.json)

## Decision

Keep V3 with fixed synchronous checkpoints as the conservative default. V3 and V5 reached 71.9% stop recall on both devices, below the 95% target. V7 reduced monitoring work and caught 50% of injected faults. GPU monitoring-only overhead exceeded 5% on all five models, and full replay-ready overhead exceeded 15% on all five. The verified CUDA and AMP checks establish correctness for the tested paths. The runtime measurements remain specific to short synthetic workloads on this Colab T4.
