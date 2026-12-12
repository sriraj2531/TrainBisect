# Day 9 CPU benchmark

The final Day 9 report compares this CPU campaign with the verified Kaggle results. [CPU and GPU comparison](../day9_report.md#cpu-and-gpu-comparison)

Recorded **800** detection scenarios, **24** timed repetitions, and **24** replay measurements.
There were zero skipped or errored runs in these final CPU programs. Detector misses, false stops, and investigation outcomes are measured outcomes.

Hardware was AMD Ryzen 7 170 with Radeon Graphics with 16 logical CPUs and one PyTorch thread. Python 3.13.14, PyTorch 2.15.0 CPU, and Torchvision 0.29.2 ran on Windows. The source revision was 8ddd14bfa32f1fb285e67c35874d74774ab92348.

## Stopping detection

| Mode | TP / FP / TN / FN | Executed faults | Unexecuted | Precision | Recall (95% Wilson) | F1 | Specificity | Clean false stops | Mean latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 50 / 0 / 70 / 80 | 180 | 0 | 100.0% | 38.5% (30.5%–47.0%) | 55.6% | 100.0% | 0/20 | 0.00 steps |
| V2 | 100 / 10 / 61 / 30 | 180 | 0 | 90.9% | 76.9% (69.0%–83.3%) | 83.3% | 87.1% | 0/20 | 0.07 steps |
| V3 | 96 / 63 / 36 / 8 | 144 | 36 | 60.4% | 92.3% (85.6%–96.1%) | 73.0% | 60.0% | 8/20 | 0.07 steps |
| V5 | 54 / 132 / 12 / 4 | 78 | 102 | 29.0% | 93.1% (83.6%–97.3%) | 44.3% | 30.0% | 16/20 | 0.11 steps |

| Architecture | Mode | Recall | F1 | Clean stops |
| --- | --- | --- | --- | --- |
| CNN | V1 | 38.5% | 55.6% | 0/10 |
| MLP | V1 | 38.5% | 55.6% | 0/10 |
| CNN | V2 | 76.9% | 83.3% | 0/10 |
| MLP | V2 | 76.9% | 83.3% | 0/10 |
| CNN | V3 | 90.4% | 71.8% | 4/10 |
| MLP | V3 | 94.2% | 74.2% | 4/10 |
| CNN | V5 | 93.1% | 44.3% | 8/10 |
| MLP | V5 | 93.1% | 44.3% | 8/10 |

| Mode | Warning-run rate | Warning episode precision | Warning episode recall | Missed stop-target rate |
| --- | --- | --- | --- | --- |
| V1 | 99.5% | 8.8% | 91.7% | 61.5% |
| V2 | 79.0% | 9.8% | 60.4% | 23.1% |
| V3 | 68.5% | 9.1% | 73.7% | 7.7% |
| V5 | 59.0% | 5.1% | 100.0% | 6.9% |

The held-out pairs share initialization, data and fault schedules. Aggregate recalls use observable stop-eligible faults, so detectors that stop early can have different denominators. Counts by fault, severity and seed are in the measured JSON. Clean rate intervals and all denominators are recorded there.

## Localization and diagnosis

| Mode | Investigated | Reproduced | Exact symptom | Symptom MAE | Median error | Mean window width | Mean replay attempts | Mean restores | Mean investigation (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 50 | 40/50 | 100.0% | 0.00 | 0.00 | 1.00 | 30.00 | 7.32 | 335.00 |
| V2 | 110 | 100/110 | 92.2% | 0.08 | 0.00 | 1.00 | 31.98 | 7.96 | 331.44 |
| V3 | 159 | 151/159 | 92.0% | 0.08 | 0.00 | 1.00 | 28.50 | 7.62 | 305.22 |
| V5 | 186 | 182/186 | 88.0% | 0.12 | 0.00 | 1.00 | 22.06 | 7.03 | 261.70 |

| Mode | Correct / detected with known cause | Conditional success | Coverage | Abstention | End-to-end success | Layer hit rate | Incorrect strongly supported |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 0/20 | 0.0% | 80.0% | 20.0% | 0.0% | 100.0% | 0/0 |
| V2 | 20/57 | 35.1% | 90.8% | 9.2% | 16.9% | 80.4% | 1/1 |
| V3 | 32/63 | 50.8% | 92.3% | 7.7% | 34.0% | 79.5% | 0/16 |
| V5 | 18/34 | 52.9% | 93.1% | 6.9% | 36.7% | 80.0% | 0/8 |

| Mode | Ranked / executed with known IDs | Hit@1 | Hit@3 | Hit@5 | Precision@5 | Recall@5 | MRR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 0/40 | — | — | — | — | — | — |
| V2 | 1/40 | 100.0% | 100.0% | 100.0% | 20.0% | 100.0% | 1.00 |
| V3 | 16/32 | 100.0% | 100.0% | 100.0% | 20.0% | 100.0% | 1.00 |
| V5 | 8/16 | 100.0% | 100.0% | 100.0% | 20.0% | 100.0% | 1.00 |

Non-reproducible fault trials executed 32 times and produced 32 stops. Investigation outcomes were not_reproduced 32.
The symptom reference gives the first observable manifestation. Causal step estimates remain absent.

## Healthy performance

| Architecture | Mode | Median total (ms) | Median step (ms) | Median samples/s | Median overhead | Checkpoint I/O (ms) | Checkpoint storage (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CNN | monitor | 100.95 | 6.17 | 1268 | 259.6% | 0.00 | 0.00 |
| CNN | pytorch | 27.61 | 1.49 | 4636 | 0.0% | 0.00 | 0.00 |
| CNN | v3 | 144.34 | 6.68 | 887 | 430.1% | 20.76 | 0.32 |
| CNN | v5 | 154.90 | 6.86 | 826 | 457.9% | 20.80 | 0.32 |
| MLP | monitor | 52.99 | 3.03 | 2416 | 470.6% | 0.00 | 0.00 |
| MLP | pytorch | 10.13 | 0.54 | 12641 | 0.0% | 0.00 | 0.00 |
| MLP | v3 | 105.89 | 3.94 | 1209 | 951.1% | 24.17 | 3.00 |
| MLP | v5 | 107.75 | 4.29 | 1188 | 964.1% | 24.41 | 3.00 |

MLP healthy references had median losses of 2.285 across the first four steps and 1.665 across the last four steps.
CNN healthy references had median losses of 2.304 across the first four steps and 1.258 across the last four steps.

## Replay strategy cost

| Architecture | Strategy | Correct | Median queries | Median replayed attempts | Median restores | Median wall time (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| CNN | bisection | 4/4 | 6.5 | 6.5 | 6.5 | 78.42 |
| CNN | bisection_verified | 4/4 | 7.5 | 20.5 | 7.5 | 147.38 |
| CNN | sequential | 4/4 | 1.0 | 14.0 | 1.0 | 106.76 |
| MLP | bisection | 4/4 | 6.5 | 6.5 | 6.5 | 60.12 |
| MLP | bisection_verified | 4/4 | 7.5 | 20.5 | 7.5 | 99.66 |
| MLP | sequential | 4/4 | 1.0 | 14.0 | 1.0 | 68.02 |

## CPU-based recommendation

Keep **V3 as the stable default** and **V5 as experimental opt-in**. V5's 93.1% recall
applied to only 58 executed, observable stop targets. V3 saw 104. Both detectors had 130 planned
observable targets under the paired detector-free oracle. Across that common planned cohort,
V3 matched 96/130 (73.8%) and V5 matched 54/130 (41.5%). V5 stopped on 16/20 healthy controls,
compared with 8/20 for V3. Texture-shift signals supplied 46 of V5's 72 early stops on planned
observable targets. V2 achieved the highest F1 and zero clean stops on these workloads, with
76.9% executed-fault recall. Keep the current public default pending GPU and broader evidence.

V3 and V5 had similar strict diagnosis success on detected known categories (50.8% and 52.9%),
but V3 produced 32 correct diagnoses against 18 for V5. Among ranked ID-labelled trials V3
hit 16/16 and V5 hit 8/8 at rank 1. Each ranked half of the executed ID-labelled trials.
V5 was slightly slower in the healthy timing trials. Compare the returned GPU results with
these denominators and early-stop behavior before making the final recommendation.

In the separate CPU profiling fixture, parameter norm computation consumed about 18-20% of
profiled MLP V3/V5 time. Activation collection consumed about 18-20% of CNN V3/V5 time.
Detector evaluation accounted for about 3-4%. These profile measurements overlap call
hierarchies. Journal writes were changed to append on completion, which preserves resumability
and avoids rewriting the entire experiment history for each trial. The detector and monitor
algorithms were preserved. [Profiling records](day9/cpu/raw_results/profiling.json)

## Artifacts

- [Benchmark JSON](day9_cpu_benchmark.json), [performance CSV](day9_cpu_performance.csv), and [diagnosis CSV](day9_cpu_diagnosis.csv).
- [Raw detection JSONL](day9/cpu/raw_results/raw_results.jsonl.gz), [raw timing JSONL](day9/cpu/raw_results/performance_raw.jsonl.gz), and [raw replay JSONL](day9/cpu/raw_results/replay_raw.jsonl.gz).
- [Detection metrics figure](day9/cpu/figures/precision_recall_f1.png), [architecture comparison](day9/cpu/figures/architecture_recall.png), [diagnosis](day9/cpu/figures/diagnosis_accuracy.png), and [performance](day9/cpu/figures/runtime_overhead.png).
- [Day 9 methods and limitations](../day9_report.md).
