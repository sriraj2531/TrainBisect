# Day 13 Phase 3 report

The held-out CPU campaign completed 900 trials with zero execution errors and 144/144 exact replay localizations. The combined configuration improved stop recall from 53.8% to 76.0% with 100% observed precision and zero false stops in 16 healthy runs. It was 1.55×–1.97× faster than frozen Day 12 V3 across five models. Recall, F1 and the 20% CPU overhead target remain unmet. Phase 3 GPU results are pending execution on the T4.

## A. Repository and frozen baselines

The work is on `feature/detection`. The fetched `origin/main` commit `beb10e0` was already in the branch’s ancestry. The workspace’s pre-existing notebook edits and downloaded artifacts were preserved. This phase made local commits without pushing.

The performance baselines are frozen Day 10 `3dbde12165be7c17292fae6add45129dd5864d6c` and verified Day 12 `5a05e5778c3e3a594d38e4f77a3cfa560fcf959f`. The held-out CPU benchmark uses `c1b27bc721b34be8882fa25167f2d085505c22ac`. The notebook uses `4926e31e26a2c27d17dc55be786af6d2865c5a0a`, which also honors declared learning-rate limits below 2×. The benchmark uses an 8× limit, so the correction leaves its stop decisions unchanged. Workers import TrainBisect from their own source tree and share the same benchmark code, data, models, seeds, and timing boundaries.

### Independent Day 12 verification

The archived T4 return contained 956 completed trials, 112 planned V4 skips, zero execution errors, 53 passing correctness tests, and 60/60 exact replay localizations. Recomputing stop outcomes from the trial records gave V3 69/96 (71.9%) and V7 48/96 (50.0%), each with zero false stops across 16 healthy controls. Recomputing paired timing comparisons reproduced the 1.73×–3.28× model medians against Day 10. The evaluated configurations missed the native-overhead goals. Warnings reduced the Day 12 ResNet-50 interval from 12 steps to 2 for seed 601, producing 10 writes and a 15.74 s run. The matched frozen run took 8.59 s. Day 12 seed 641 took 3.34 s with 3 writes at the same batch size. [Day 12 GPU verification](results/day12/gpu/verification.json)

## B. Measured bottlenecks

| CPU component and scope | Measured inclusive time |
| --- | ---: |
| V3 MLP forward hooks, 12 steps | 13.28 ms |
| V3 MLP per-parameter norms | 24.49 ms |
| V3 CNN forward hooks, 12 steps | 46.98 ms |
| V3 CNN per-parameter norms | 11.72 ms |
| V3 loss scalar and adaptive analysis, MLP | 0.24 ms and 1.08 ms |
| ResNet-50 snapshot capture | 123.16 ms |
| ResNet-50 serialization and writing | 242.93 ms |
| ResNet-50 archive integrity processing | 425.16 ms |
| ResNet-50 metrics and event logging | 20.11 ms |
| Sequential MLP replay restoration and execution | 35.46 ms and 47.43 ms |

The instrumented scopes can overlap. Backward computes the training gradient and the monitor registers zero backward hooks. Model and optimizer state extraction, NumPy and torch RNG capture, registered state, and CPU AMP scaler state are identified in the [component profile](results/day13/cpu/baseline_profile.json). Checkpoint ownership, tensor staging, serialization, integrity checks, and replay restoration remain important even when disk persistence overlaps training.

The archived Day 12 GPU operator traces show 632 MLP and 680 CNN device-to-host copies in the V3 trace, alongside 633 and 681 synchronization events. These are trace event counts, including training. The Day 13 device runs measure synchronization and transfers again against the new controls. [Day 12 T4 operator profile](results/day12/gpu/operator_profile.csv)

The 12-step Phase 3 CPU profiles reduced `aten::item` calls from 960 to 12 on MLP and from 1,032 to 12 on CNN with the combined configuration. The instrumented CNN hook time went from 82.19 to 23.88 ms, and logging went from 8.76 to 2.42 ms. These operator counts measure CPU runs. [Phase 3 component profile](results/day13/cpu/candidate_profile.json)

## C. Runtime changes

- Adaptive monitoring samples detailed activations and retains per-attempt numerical validity checks. CUDA lightweight activation flags are transferred in groups. The path combines NaN and Inf observations from repeated calls within a step. Loss is read once along the opt-in batched path, and the existing batched norm implementation remains available.
- Adaptive checkpoint scheduling debounces warning-only pressure and limits how short the warning interval can become. A stop can still protect a replay anchor immediately. The runtime arm uses an immutable asynchronous snapshot, fixed queue and cache budgets, and bounded retention. It reuses the existing serialization, integrity and replay verification paths.
- Detailed metric logging can sample stable steps. Anomalous and final snapshots are retained, and the event stream flushes on a stop or exit.

[Runtime configuration and measurement details](runtime_optimization.md)

## D. V3 changes and missed faults

The missed-fault audit includes 54 rows, with the same 27 misses per device. All 69 true stops per device had an accepted fault category. Eight vanishing-gradient and five LR misses on each device produced warnings only. Eight label misses per device lacked the stable target history and supported classification loss needed for comparison. The remaining six misses per device include one finite gradient explosion, two loss spikes, one activation shift, and two intermittent faults. Their event evidence cannot distinguish every proposed cause because the archived runs have only selective alert records. [Per-trial Day 12 audit](results/day13/cpu/day12_v3_misses.csv)

V3 refinements are opt-in. A short persistence requirement confirms collapse against a warm gradient reference and a non-improving loss. A joint rule checks abrupt changes in both signals. The refinements also support a declared LR multiplier limit and a bounded stable-ID target history. The Day 13 benchmark uses the classification target contract and an 8× LR limit with the synthetic digit pipeline. It includes an early warm-up over 8× and later legitimate schedule changes as healthy controls. [Detector configuration and caveats](v3_detection_improvements.md)

The pilot used seed 901. Development used 719 and 727. Development improved detection from 28/52 to 42/52 with zero false stops in eight controls and established the source pin before the held-out run. The held-out campaign uses seeds 811, 821, 829, and 853, and the memory check uses seed 887. Short training runs use synthetic digits, batch sizes 8 and 16, SGD or AdamW, and deterministic PyTorch. The ResNet-18 stem uses stride 2 at 28×28 in all arms. Fault scenarios include one-step numerical and activation failures, short and gradual gradient shifts, label changes, LR changes, and separate fault episodes. The later episode in a stopped run counts as a miss even when training never reaches it.

## E. Held-out CPU benchmark

The score counts stops in the predeclared fault window. Instantaneous faults use the injection step, persistent collapse gives five steps after onset, and gradual collapse gives seven. A stop outside those windows contributes a false positive. Healthy warning counts are per run. Native PyTorch provides the timing and model-state reference. It has no detector score.

Timing uses the same training loop without an early-stop policy on healthy inputs. Overhead is `100 × (fully flushed TrainBisect wall seconds / native wall seconds − 1)`, paired within the same model, seed, optimizer, and batch size. Timing includes publishing checkpoints and flushing logs. The monitor-only series includes collection and decisions without checkpoint or log persistence. Replay trials report localization and diagnosis separately. GPU event spans include activity and launch gaps on the recorded stream, and synchronized wall time includes host work and writes.

| Configuration | Stops / planned episodes | Precision | Recall | F1 | False stops | Healthy runs with warnings | Median latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen Day 10 V3 | 56/104 | 100% | 53.8% | 0.700 | 0/16 | 14/16 | 0 steps / 7.97 ms |
| Frozen Day 12 V3 | 56/104 | 100% | 53.8% | 0.700 | 0/16 | 14/16 | 0 steps / 7.96 ms |
| Optimized runtime, unchanged V3 | 56/104 | 100% | 53.8% | 0.700 | 0/16 | 14/16 | 0 steps / 4.10 ms |
| Refined V3, Day 12 runtime | 79/104 | 100% | 76.0% | 0.863 | 0/16 | 14/16 | 0 steps / 10.21 ms |
| Refined V3, optimized runtime | 79/104 | 100% | 76.0% | 0.863 | 0/16 | 14/16 | 0 steps / 4.43 ms |

The gains came from label conflicts (0/8 to 8/8), declared LR jumps (0/8 to 8/8), persistent collapse (0/8 to 4/8), and gradual collapse (0/8 to 3/8). The nine remaining persistent or gradual misses all produced vanishing-gradient warnings without a stop. The archive establishes the warning outcome but lacks rejected reference values for separating the loss guard from the relative-norm gate. The remaining misses were eight single-step collapses and eight second episodes blocked by the first stop. The latency median is over true stops and is dominated by one-step numerical, input and schedule faults. Refined persistent-collapse stops were one step after onset. Refined gradual-collapse stops were two or three steps after onset. [Held-out detection and latency](results/day13/cpu/full/detection.csv)

| Model | Native median wall | Day 10 V3 overhead | Day 12 V3 overhead | Runtime only | Refined V3 only | Combined overhead | Combined range | Combined paired speedup vs Day 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 0.036 s | 699.6% | 869.2% | 511.2% | 825.1% | 478.0% | 295.2%–730.9% | 1.70× |
| CNN | 0.099 s | 304.5% | 424.6% | 285.3% | 414.1% | 234.8% | 124.4%–347.8% | 1.55× |
| ResNet-18 | 8.416 s | 100.4% | 159.6% | 32.5% | 163.1% | 35.9% | 23.5%–45.5% | 1.93× |
| ResNet-50 | 12.211 s | 166.6% | 207.7% | 45.8% | 219.3% | 50.8% | 39.3%–63.0% | 1.97× |
| Small Transformer | 0.315 s | 214.7% | 218.2% | 86.3% | 194.2% | 88.3% | 73.0%–103.9% | 1.74× |

Combined overhead varied by 181.5, 110.1, 11.9, 9.8 and 13.5 percentage points of sample standard deviation in model order. The paired ratios use every planned repetition. The monitor-only median overhead fell from 465.0% to 152.2% on MLP and from 271.5% to 96.7% on CNN. The source records include CPU RSS, per-phase checkpoint costs, retained bytes, and each arm’s unfavorably timed runs. [Full overhead summaries](results/day13/cpu/full/timings.csv) · [Individual matched timings](results/day13/cpu/full/matched.csv)

## F. Ablations

The `adaptive_monitor` arm enables adaptive detail and the existing batched scalar and norm reads. The `batched` arm adds the lightweight CUDA validity transfer to that same configuration. The `checkpoint` arm changes checkpoint policy alone, including warning patience, the warning interval floor, and bounded snapshot and cache settings. `logging` samples persisted metrics only. `legacy_warnings` uses the candidate source with the older warning schedule and serves as the checkpoint policy comparison. The historical arms run their actual frozen libraries. The `refined` arm pairs the new V3 checks with the Day 12 runtime configuration.

| Isolated configuration | MLP median overhead | CNN median overhead |
| --- | ---: | ---: |
| Older warning schedule | 852.0% | 429.8% |
| Adaptive detail and batched scalar and norm reads | 548.5% | 274.0% |
| Adaptive detail plus CUDA activation flag batching | 540.6% | 274.3% |
| Checkpoint policy | 763.9% | 385.3% |
| Sampled metric logging | 759.5% | 446.0% |

Adaptive monitoring gave the largest isolated improvement on MLP and CNN. The CUDA-only flag transfer is inactive on CPU, so the small timing differences between its two rows reflect trial variability. Logging alone showed no speedup on CNN in this sample. Checkpoint policy had its clearest effect on larger models in the combined runs.

| Model | Day 12 median writes | Combined median writes | Day 12 median checkpoint blocking | Combined median checkpoint blocking | Combined maximum process RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 4 | 3 | 64.53 ms | 30.75 ms | 2,377 MiB |
| CNN | 4 | 3 | 58.73 ms | 28.62 ms | 2,378 MiB |
| ResNet-18 | 8 | 4 | 1,021.34 ms | 759.44 ms | 2,749 MiB |
| ResNet-50 | 11.5 | 4 | 2,762.27 ms | 1,248.75 ms | 2,801 MiB |
| Small Transformer | 3 | 3 | 39.14 ms | 34.66 ms | 2,378 MiB |

In the separate 320-step CNN stress run, combined RSS rose by about 0.02 MiB between steps 32 and 320. Its four retained checkpoints occupied about 334 KiB, with an initial recovery anchor retained. The combined memory run started near 1,115 MiB of process RSS. The Day 12 worker rose about 0.32 MiB across the same measurement window, beginning near 1,740 MiB. Absolute RSS includes library and allocator state carried between trials in a worker. Compare trends within the stress run and use the archived peaks for capacity context. [Memory samples](results/day13/cpu/full/memory.csv)

## G. Tests and replay

The Python suite passed 1,202 tests with five CUDA skips on the CPU host. The Vitest suite passed 238 tests across 15 files, and ESLint passed. Coverage includes checkpoint ownership, restoration of optimizer, RNG and AMP scaler state, dropout under replay, disabled and enabled refinements, partial accumulation, adaptive warning pacing, logging visibility, backend routes, and dashboard behavior. The CPU AMP tests exercised BF16 autocast with a gradient scaler. The notebook also runs the FP16 CUDA variants. [Regression results](results/day13/cpu/verification.json)

All 196 native-matched training rows finished with identical model state hashes. All 144 replay trials localized exactly, with 24 cases per strategy and configuration. These trials injected Inf gradients, NaN loss or corrupt input. Across the three strategies, median localization time fell from 505.93 to 282.28 ms for binary, from 152.36 to 103.46 ms for sequential, and from 147.85 to 98.62 ms for automatic selection. The slowest combined replay took 549.59 ms, versus 1,056.54 ms in frozen Day 12. [Held-out exact replay results](results/day13/cpu/full/replay.csv)

## H. Remaining limits and production configuration

Keep default V3 with full logging when consumers require every metric and an established detector configuration. The V3 refinement and runtime flags can be selected independently. Activate LR or label-history stops only with the matching workload contract. A one-step finite collapse can pass by design. False-stop rates from brief synthetic controls carry substantial uncertainty. The campaign measures three replay strategies on three sudden detectable faults. Replay localizes the detector’s first stopping attempt, which can be later than the onset of a deliberately confirmed gradual fault.

The 76.0% held-out stop recall and 0.863 F1 fell below the 90% and 0.92 targets. Every combined CPU model median exceeded 20% overhead. Precision and healthy false-stop targets were met in the observed runs. Phase 3 CUDA overhead and GPU AMP correctness are pending T4 execution. The 320-step memory exercise covers one small CNN configuration. Bounded checkpoint queues, storage, and caches can still be expensive in shorter loops, with additional host memory needed for immutable retained snapshots. Incremental serialization remains deferred pending a measured benefit and a design that preserves independently restorable checkpoints.

## I. GPU package

- [Self-contained Day 13 GPU notebook](../notebooks/day13_phase3_gpu_benchmark.ipynb)
- [Verified offline source ZIP](../notebooks/trainbisect_day13_source.zip)
- [GPU handoff and expected results](results/day13/gpu/README.md)

The locally executed notebook passed 58 CPU correctness tests, skipped the five CUDA-specific cases, completed all 103 pilot trials, and reproduced all 18 exact replay boundaries. The embedded and offline source pathways verified all 334 packaged files, and the exported CPU smoke archive verified all 22 result files against its checksums. [CPU smoke verification](results/day13/cpu/notebook_smoke.json)

## J. Run on Colab or Kaggle

Select a Tesla T4 GPU, open the notebook, and run all cells. Leave `PROFILE = "full"` for the full campaign after the pilot. The notebook runs with its embedded source by default. The offline ZIP is available when you need to supply a source file directly. The final cell prints the archive path and checksum and tries browser download in Colab. In VS Code Colab, refresh the file pane to download the ZIP from `/content`. In Kaggle, download from `/kaggle/working` or the saved run’s Output tab. Return the executed notebook and results ZIP.
