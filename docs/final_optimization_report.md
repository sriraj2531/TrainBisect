# TrainBisect 0.3.0 benchmark report

Balanced detected 72 of 78 planned faults on both CPU and Tesla T4. It was 1.18×–2.22× faster than the frozen Day 13 configuration on CPU and 1.19×–3.07× faster on T4. Use V3 as the stable default and Balanced as the general-purpose opt-in. [Monitoring modes](monitoring_modes.md)

## Held-out results

| Metric | CPU | Tesla T4 |
| --- | ---: | ---: |
| Full trials completed | 726 | 747 |
| Execution errors | 0 | 0 |
| Planned faults detected, Balanced | 72/78 | 72/78 |
| Planned faults detected, frozen Day 13 | 60/78 | 60/78 |
| Balanced recall / observed precision / F1 | 92.3% / 100% / 0.960 | 92.3% / 100% / 0.960 |
| Balanced healthy stops / healthy runs with warnings | 0/12 / 4/12 | 0/12 / 4/12 |
| Exact replay or diagnosis localization | 80/80 | 80/80 |
| Mixed-precision replay cases | 28 BF16 | 28 FP16 |
| Model-state matches on measured training rows | 142/142 | 163/163 |

Balanced, Lite, and Full reached the same detection counts on these workloads. Six planned second faults were never executed after training stopped on an earlier fault. All 504 GPU detection trials matched the CPU stopping outcome. The T4 pilot completed 57 trials, and all 109 T4 correctness tests passed. The executed notebook was unavailable during the audit. The results ZIP and pinned source provided all raw rosters and confirmed all 40 results file checksums. [CPU evidence](results/final/cpu/README.md) · [GPU evidence and audit](results/final/gpu/README.md)

## Matched wall time

Overhead is measured against native PyTorch. Speedup compares Balanced with frozen Day 13 on the same model, seed, batch order and training schedule. Wall time includes initialization, training and checkpoint drain. Reported values are medians of paired ratios.

| Model | CPU Balanced overhead | CPU speedup | T4 frozen Day 13 overhead | T4 Balanced overhead | T4 speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | +280.6% | 2.22× | +246.2% | +136.8% | 1.40× |
| CNN | +145.1% | 1.53× | +273.3% | +178.8% | 1.35× |
| ResNet-18 | +15.9% | 1.24× | +767.9% | +175.8% | 3.07× |
| ResNet-50 | +14.9% | 1.34× | +930.8% | +264.2% | 2.80× |
| Small Transformer | +49.3% | 1.18× | +96.1% | +65.3% | 1.19× |

The 50% median GPU overhead target was missed on all five models. The longer CNN and Transformer trials measured +154.8% and +55.6% Balanced overhead. The healthy-warning rate was 33.3%, above the 20% target. Precision and exact localization are observations for this test suite and hardware. [CPU matched trials](results/final/cpu/full/matched.csv) · [T4 matched trials](results/final/gpu/full/matched.csv) · [T4 timing and memory](results/final/gpu/full/timings.csv)

## Findings from earlier campaigns

- Checkpoint capture and archive integrity reads were major costs in the Day 13 T4 audit. That finding led to wider checkpoint spacing and streaming the digest during serialization. On T4, Balanced reduced median checkpoint writes from four to one on both ResNets. On CPU ResNet-50, the instrumented 12-step sample measured hooks at 840 ms frozen and 326 ms Balanced, and integrity sealing at 912 ms and 65 ms. The sample also changed checkpoint frequency and moved hashing into serialization, so it measures combined behavior. [Frozen baseline audit](results/final/cpu/day13_baseline.json) · [CPU component profile](results/final/cpu/component_profile.json)
- Day 13 missed 25 planned episodes in its own campaign. Eight second faults never executed, and 17 executed gradient-collapse faults were missed. The final V3 refinement recovered all 17 executed misses in development before the held-out campaign. The separate Day 13 and final campaigns use different rosters. Compare configurations using the matched 78 planned episodes above. [Day 13 missed-episode audit](results/final/cpu/day13_misses.csv) · [Development results](results/final/cpu/development_summary.json)

## Reproduce and audit

The final candidate is pinned at `eb3110f2aa525c98e05d06338f5ed2f03212f9bd` and frozen Day 13 at `4926e31e26a2c27d17dc55be786af6d2865c5a0a`. Use those source trees for exact reproduction. The held-out seeds were 1009, 1033 and 1061. The larger CPU timing workloads used two seeds and sixteen steps. The long runs included a 192-step CNN, a 96-step Transformer, and a mixed-precision CNN fault after step 100.

- Run CPU workloads from the pinned source and follow the recorded environment and command. [CPU reproduction and raw records](results/final/cpu/README.md)
- Run all cells in the notebook on a Tesla T4. It embeds its checksummed source. The offline ZIP provides the same source and a standalone copy for verification and CPU reproduction. [Final GPU notebook](../notebooks/final_gpu_benchmark.ipynb) · [Offline source ZIP](../notebooks/trainbisect_final_source.zip) · [GPU reproduction and checksums](results/final/gpu/README.md)

Superseded campaign reports, notebooks, and development outputs are recoverable at pre-cleanup commit `c10609c75d532150f1999f50005596b158a509c2`. Use `git worktree add --detach ../trainbisect-history c10609c` to inspect them without changing your current checkout.
