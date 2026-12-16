# Day 12 CPU benchmark report

The campaign pins Phase 2 source to `9eda8ec57a8da9890ab861e9e605da3a551921af` and Day 10 to `3dbde12165be7c17292fae6add45129dd5864d6c`. It records Windows, AMD Ryzen 7 170 with Radeon Graphics, PyTorch 2.15.0 CPU, Python 3.13.14, deterministic algorithms and one PyTorch thread. The synthetic dataset uses deterministic batch plans. Detector trials use the MLP and CNN, four held-out seeds, two healthy cases per seed and twelve injected fault scenarios per seed. Benchmark injection levels and evaluation windows were fixed before the campaign. The same seeds and batch settings are used for each available detector. The [verified T4 evaluation](day12_gpu_report.md) covers the GPU campaign.

## Detection

The stop-level table uses 96 fault-bearing and 16 healthy runs per available detector. A stop is a true positive if it occurs between the known injection step and four steps later. Premature stops remain misses for the planned injection and count as false alerts. The raw rows record which injections actually executed. Fault classification is scored independently against the configured anomaly categories. The warning table permits a misplaced alert on an injected run to contribute a false positive in addition to the incident outcome.

| Detector | TP | TN | FP | FN | Precision | Recall | F1 | Accuracy | Clean stops |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 | 34 | 16 | 0 | 62 | 100% | 35.4% | 52.3% | 44.6% | 0 |
| V2 | 65 | 16 | 0 | 31 | 100% | 67.7% | 80.7% | 72.3% | 0 |
| V3 | 69 | 16 | 0 | 27 | 100% | 71.9% | 83.6% | 75.9% | 0 |
| V4 | — | — | — | — | — | — | — | — | — |
| V5 | 69 | 16 | 0 | 27 | 100% | 71.9% | 83.6% | 75.9% | 0 |
| V6 | 34 | 16 | 0 | 62 | 100% | 35.4% | 52.3% | 44.6% | 0 |
| V7 | 48 | 16 | 0 | 48 | 100% | 50.0% | 66.7% | 57.1% | 0 |

V4 has no available implementation in the fetched source. V3 classified all 69 matched stops and V7 classified 47 of 48. V6 and V7 had two and five clean runs with warnings, respectively, compared with ten for V3. The median matched stop was at the injection step for all available versions, with elapsed medians of 3.93 ms for V3, 1.89 ms for V6, and 2.02 ms for V7. These latencies cover the faults each detector caught. The [detector summary](results/day12/cpu/detection.csv) and [per-fault table](results/day12/cpu/per_fault.csv) show the complete counts, including warning and classification measures.

## Healthy runtime and ablations

The loop measurement includes session startup and work through the last attempted batch. Flushed wall time additionally includes final checkpoint writes and teardown. Overhead is `100 × (instrumented / native − 1)` on matched model/seed controls. Speedup is frozen Day 10 divided by Day 12 flushed time on the paired trial. The table reports the median of paired ratios and median raw times separately. Healthy Phase 2 full mode uses V7 and asynchronous adaptive checkpointing with bounded retention. The frozen full arm uses V3 and fixed synchronous checkpointing. The comparison includes that detector and checkpoint policy change.

| Architecture | Native median | V7 monitoring overhead | Full Phase 2 median | Full overhead | Frozen to Phase 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 16 ms | 56.5% | 108 ms | 572.8% | 3.38× |
| CNN | 46 ms | 49.5% | 184 ms | 291.3% | 3.28× |
| ResNet-18 | 11.46 s | 4.7% | 13.66 s | 17.9% | 3.95× |
| ResNet-50 | 7.75 s | 7.3% | 10.24 s | 46.1% | 2.25× |
| Small Transformer | 185 ms | 15.8% | 317 ms | 80.8% | 1.73× |

| Component median across runs | MLP full | CNN full | ResNet-50 full |
| --- | ---: | ---: | ---: |
| Wall time through the training loop | 104 ms | 180 ms | 9,904 ms |
| Flushed wall time | 108 ms | 184 ms | 10,238 ms |
| Metric collection outside forward hooks | 8 ms | 8 ms | 309 ms |
| Detector computation | 1 ms | 1 ms | 4 ms |
| Checkpoint capture | 5 ms | 7 ms | 434 ms |
| CUDA-to-CPU transfer | 0 ms | 0 ms | 0 ms |
| Serialization | 7 ms | 9 ms | 1,103 ms |
| Checkpoint persistence including serialization and sealing | 53 ms | 99 ms | 3,688 ms |
| Checkpoint blocking, including owned snapshot capture | 22 ms | 23 ms | 911 ms |
| Metrics/anomaly logging | 4 ms | 4 ms | 48 ms |

Components overlap and some intervals are nested. Measurements include filesystem and host scheduling variation. Parts of the campaign shared the host with correctness checks. The reported speedups characterize these runs and should be rechecked on an otherwise idle device before setting a performance baseline.

- Metric-only collection went from 75 to 34 ms on MLP and 169 to 127 ms on CNN using the existing optimized reductions and batched transfers.
- On MLP, fixed asynchronous checkpointing shortened loop time from 86 to 44 ms and flushed time from 114 to 106 ms. On ResNet-50 it reduced measured blocking from 1,699 to 495 ms, while flushed time moved from 9.66 to 10.10 s.
- Running V7's rules and statistical checks every step increased flushed MLP time from 25 to 36 ms and CNN time from 67 to 98 ms. The healthy-run ablation does not establish the corresponding change in fault recall.
- On CNN, bounded retention used about 293 KB versus 435 KB unbounded; both MLP arms used about 2.25 MB on this brief workload. On-demand diagnosis completed healthy MLP training in 110 ms versus 501 ms when running the sample analyzer every step. CNN measured 183 ms versus 585 ms.

The [timing and ablation table](results/day12/cpu/timings.csv) includes all arms, distributions and replay costs. The [scalability report](scalability_analysis.md) covers throughput and storage for the larger architectures.

## Localization and diagnosis

All 60 replay trials localized the injected step exactly across the five architectures. The trial arms used V3 with Phase 2 runtime and either input-range corruption or injected non-finite output gradients. The latter contaminates the final classifier. All 30 reports for that fault included the affected classifier layer. The injected row ranked first in all 30 input corruption trials, and the reported anomaly category matched the expected category in all 60. These results concern observed snapshots and the selected controlled faults.

| Replay strategy | Exact | Median localization | Median replayed steps | Median checkpoint restores |
| --- | ---: | ---: | ---: | ---: |
| Binary with verification | 20 / 20 | 815 ms | 43 | 7 |
| Sequential | 20 / 20 | 282 ms | 15 | 1 |
| Automatic | 20 / 20 | 269 ms | 15 | 1 |

Counts measure complete localization and verification. The [raw replay results](results/day12/cpu/replay.csv) and [diagnosis scoring](results/day12/cpu/diagnosis.csv) distinguish measured affected layers, ranked samples and anomaly categories. The [campaign audit](results/day12/cpu/diagnosis_summary.json) recomputes the roster and scores from the raw records.

## Reproduce

```powershell
git archive --format=zip --output=runs/day12-frozen.zip 3dbde12165be7c17292fae6add45129dd5864d6c trainbisect experiments examples
Expand-Archive -LiteralPath runs/day12-frozen.zip -DestinationPath runs/day12-frozen
.\venv\Scripts\python.exe -m experiments.day12_benchmark --device cpu --profile full --output runs/day12-reproduction --baseline-tree runs/day12-frozen --source-revision 9eda8ec57a8da9890ab861e9e605da3a551921af
```

Run the campaign from an isolated checkout at the Phase 2 campaign revision. See the [result manifest](results/day12/cpu/manifest.json), [environment](results/day12/cpu/environment.json), and [raw records](results/day12/cpu/raw.jsonl.gz).

## Decision

Keep V3 as the stable detector and use fixed synchronous checkpoints as the conservative runtime configuration. V6 is available for deployments prioritizing inexpensive numerical and explicit domain checks. V7 is experimental for cases that tolerate a more selective stop policy. The 95% recall target and cross-model monitoring and total overhead targets were missed. The verified [T4 campaign](day12_gpu_report.md) supports the same default. Broader real-data workloads remain needed to assess performance beyond the synthetic suite.

The CPU campaign recorded 956 completed trials, 112 V4 skips and zero execution errors. Use automatic replay as an opt-in for short histories similar to the evaluated workloads.
