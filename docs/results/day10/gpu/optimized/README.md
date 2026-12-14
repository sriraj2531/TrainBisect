# Verified Day 10 optimized GPU results

The Colab run completed on 14 December 2026 on one Tesla T4 with CUDA 13.0 and
PyTorch 2.14.1+cu130. It ran frozen Day 9 at
af078425b31dedad0c3287d091ed4fefaadc5050 and the candidate at
b8635298c909c85f8832fced7de2a3c72032b865. The notebook took about 56 minutes
from the start of the frozen run to the CUDA AMP checks.

All five executed code cells matched the committed notebook source. The result
archive's SHA-256 matched the notebook output and all 68 manifest hashes matched
their files. The environment records agreed on the GPU, software, MNIST fingerprint,
and runner hash. The runner hash matched the source pin. I recomputed the timing and
detection summaries, recounted CUDA events and inclusive CPU component time in
the raw traces, and compared the replay boundaries with the injected steps.
[Verification](verification.json) · [Archive manifest](checksums.json)

| Coverage | Frozen | Candidate |
| --- | ---: | ---: |
| Timing trials | 18/18 | 99/99 |
| Separate four-step CUDA traces | 6/6 | 33/33 |
| Completed detection scenarios | 153/153 | 918/918 |
| Dedicated replay boundaries | 36/36 | 36/36 |

All 99 candidate timing trials matched the corresponding frozen training-state
fingerprint. All 21 differential fixtures and both CUDA mixed-precision tests
passed. The latter exercised FP16 autocast, accumulation, a skipped update, and
checkpoint replay. The five deselected tests in the AMP output are outside
that targeted CUDA invocation. All timed healthy runs finished without a stop.
[Differential comparison](differential_comparison.json)

## Timing

These are median wall times for the 16-step workload. The overhead column uses
bare PyTorch in the candidate process, paired by repetition. Speedup is the
ratio of the frozen and full-mode median wall times from this Colab session.

| Model | Frozen V3 | Optimized full | Full speedup | Lightweight | Adaptive | Full GPU overhead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 221.30 ms | 153.69 ms | 1.44× | 134.82 ms | 139.03 ms | 549.4% |
| CNN | 213.56 ms | 137.35 ms | 1.55× | 118.32 ms | 131.71 ms | 349.9% |
| ResNet-18 | 3,735.78 ms | 3,247.66 ms | 1.15× | 3,303.28 ms | 3,239.65 ms | 1,116.5% |

All instrumented variants exceeded the 50% overhead target. The lowest measured
overheads were 443.3% for MLP, 324.3% for CNN and 1,107.0% for ResNet-18, all in
lightweight mode. Across the three repetitions, full mode improved median
wall time against current V3 as well as frozen V3 on all three models. It reduced
ResNet-18's median step latency from 124.97 to 46.30 ms against frozen V3.
P95 latency increased from 356.10 to 785.52 ms on that model and from 19.18 to
21.36 ms on MLP. CNN P95 decreased from 18.42 to 14.29 ms.
[All timing arms, latency, throughput, and peak memory](comparison.csv)

| V3 overhead reference | MLP | CNN | ResNet-18 |
| --- | ---: | ---: | ---: |
| Historical Day 9 Kaggle | 404.4% | 572.2% | 454.9% |
| Original Day 10 Colab baseline | 651.7% | 606.8% | 1,527.2% |
| Same-session Day 9 rerun | 730.2% | 657.2% | 1,202.4% |
| Same-session Day 10 optimized full | 549.4% | 349.9% | 1,116.5% |

Timing used the same suite on the same GPU type across these runs. PyTorch
versions, host conditions, and checkpoint cost can vary across sessions.
The same-session comparison is the basis for the speedups above.
[Day 9 reference](../../../day9/gpu/README.md) · [Original Day 10 baseline](../baseline/README.md)

## Profiler results and remaining costs

| Model | Frozen item calls | Full item calls | Frozen device-to-host copies | Full device-to-host copies | Frozen CUDA sync calls | Full CUDA sync calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 320 | 8 | 342 | 66 | 348 | 72 |
| CNN | 344 | 8 | 366 | 70 | 372 | 76 |
| ResNet-18 | 2,960 | 28 | 3,270 | 590 | 3,276 | 596 |

ResNet-18 device-to-host copies fell 82.0%. In the candidate process, inclusive
CPU time in the four-step ResNet-18 observer fell from 626.33 ms with current V3 to
250.13 ms with optimized full collection. Parameter and activation metric
collection fell from 255.52 to 36.56 ms. Forward hook time fell from 266.41 to
121.70 ms. The profiler scopes are nested.
[Frozen CUDA counts](frozen_profiler_counts.csv) · [Candidate CUDA counts](candidate_profiler_counts.csv)

ResNet-18 median checkpoint-save time was 1.50 s for the same-session frozen
run and 2.50 s for full mode, which took 3.25 s overall. Checkpoint cost
varied from 0.51 to 3.48 s in the three frozen repeats. Host-side checkpoint
work dominates full-session wall time and coincides with higher P95 latency.
The next performance investigation should measure checkpoint writes separately
on controlled storage, in coordination with Member 2, then profile the remaining
activation scalar reads.
[Candidate component ranges](candidate_profiler_components.csv)

## Detection and replay

Each mode ran the same 153-case Day 9 GPU plan, including 18 healthy controls
and 135 injected faults. All planned faults executed. The executed and planned
stop-recall denominators were both 99. The rows for current V3, full, lightweight,
and adaptive had identical stop steps, warning steps, and localization outcomes
to the frozen same-session run in every case.

| Detector | Matched stops | Precision | Executed and planned recall | Stop F1 | Warning precision | Healthy false stops | Mean delay, steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Day 9 Kaggle V3 | 95/99 | 94.1% | 96.0% | 95.0% | 9.7% | 0/18 | 0.09 |
| Frozen V3, current V3, full, lightweight and adaptive, each | 94/99 | 94.0% | 94.9% | 94.5% | 9.7% | 0/18 | 0.11 |
| Calibrated V3 | 88/99 | 98.9% | 88.9% | 93.6% | 10.3% | 0/18 | 0.40 |
| V5 | 94/99 | 94.0% | 94.9% | 94.5% | 7.7% | 0/18 | 0.11 |

The one difference against historical V3 was a severe ResNet-18 learning-rate
fault at seed 281. Day 9 stopped at step 22. Both frozen and optimized full
missed it in the current Colab session. The paired frozen and optimized full arms
missed the same five transient faults, covering two loss spikes, two learning-rate
faults, and one gradient explosion.

Calibration eliminated five stops outside the target policy and lost six
previously matched stops. Five were single-step loss spikes, including one severe
spike, and one was a mild gradient explosion. All tested NaN and infinity loss
and gradient faults continued to stop immediately under calibration. The zero
healthy-stop observation on 18 controls has a two-sided 95% Wilson upper bound
of 17.6%. [Per-case differences and denominators](verification.json)

All 36 dedicated replay controls verified the correct fault boundary on each
source. Each detection arm also included six deliberately nonreproducible fault
scenarios, which all reported that outcome. Full mode verified 94 of 100 live
stop investigations. Calibrated V3 verified 83 of 89. These investigations are
separate from the controlled replay checks.
[Frozen replay records](frozen_replay_raw.jsonl) · [Candidate replay records](candidate_replay_raw.jsonl)

The local archive at artifacts/day10_kaggle/trainbisect_day10_gpu_optimized_results.zip
holds all detection records, raw Chrome traces, and the executed notebook's plot.
Its SHA-256 is bf96ba9ec3ea394f10786f94c735deff9618127aa1cbbe01fa57cf2bd33e8518.
The verified raw timing records and profiler CSVs are also available in this
directory. [Frozen timing records](frozen_timing_raw.json) · [Candidate timing records](candidate_timing_raw.json)
