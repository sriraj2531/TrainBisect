# TrainBisect final optimization report

The held-out campaigns completed 726 CPU trials and 747 Tesla T4 trials without errors. On both devices, Balanced detected 72/78 planned fault episodes with 100% observed precision, 0.960 F1 and zero false stops. All 80 replay or diagnosis cases localized exactly on each device. Balanced was 1.18×–2.22× faster than frozen Day 13 on CPU and 1.19×–3.07× faster on T4. The T4 wall time and healthy-warning rate remain above their targets.

## A. Repository and source pins

Work is on `feature/detection`. The fetched `origin/main` at `eaf1347` was integrated in `e152be3`. The merge retains the upstream CLI, diagnosis budgets, attribution, report rendering, and dashboard comparison alongside the existing training launcher and runtime controls. Prior notebook edits and downloaded archives were kept in their original paths.

The frozen Day 13 runtime is `4926e31e26a2c27d17dc55be786af6d2865c5a0a`. The matched CPU evaluation and GPU source use `eb3110f2aa525c98e05d06338f5ed2f03212f9bd`. The feature commits are `61942b1` for monitoring, detection and checkpoints, `73204b6` for API and dashboard integration, and `eb3110f` for profiling, packaging and the benchmark harness.

## B. Measured bottlenecks

The Day 13 T4 return was independently checked against its pinned notebook, checksums, planned raw roster and CPU stop outcomes. It completed 103 pilot and 900 full trials with zero execution errors, 63/63 passing correctness tests, 144/144 exact full replays, and 79/104 refined V3 stops. Frozen Day 12 V3 stopped on 56/104 in that same benchmark. All 560 detection records matched CPU stop outcomes. [Frozen baseline audit](results/final/cpu/day13_baseline.json)

| Day 13 combined T4 median | ResNet-18 | ResNet-50 |
| --- | ---: | ---: |
| Checkpoint writes | 3.5 | 4 |
| Capture, including device transfer | 161 ms | 401 ms |
| Device transfer within capture | 131 ms | 351 ms |
| Serialization within persistence | 670 ms | 1,773 ms |
| Integrity reads and hashing within persistence | 2,242 ms | 3,414 ms |
| Persistence | 2,918 ms | 5,487 ms |
| Training-thread checkpoint blocking | 1,001 ms | 2,230 ms |

The timers cover nested scopes and can overlap training. The integrity phase reread the entire serialized archive before publication. The T4 lightweight-profile traces already reduced synchronization from 1,102 to 194 events on MLP and from 1,210 to 198 events on CNN relative to the older warning-policy configuration. Remaining transfers include grouped norm and activation flags, loss, per-sample statistics, and checkpoint staging. The Day 13 CPU profile found hook time, per-parameter analysis, logging and replay restore overhead independently. [Day 13 CPU component profiles](results/day13/cpu/README.md)

In the 12-step instrumented CPU ResNet-50 profile, the Day 13 runtime configuration recorded 840 ms in hooks, 171 ms in batched norms, 185 ms in snapshot capture, and 912 ms in integrity sealing. Balanced recorded 326, 31, 31, and 65 ms in those scopes. This run also reduced checkpoint frequency, and streaming moves the digest computation into serialization. The scope totals cannot be interpreted as an isolated hash throughput measurement. [Final component profile](results/final/cpu/component_profile.json)

## C. Runtime changes

- Stream the checkpoint digest during serialization while preserving the on-disk format and verified restore. Sparse presets save the first anchor and periodic recovery checkpoints and omit a final clean snapshot unless requested.
- Retain the immutable snapshot, bounded asynchronous queue, protected-anchor retention, and size-budgeted cache. Reduced warning pressure and wider intervals limit how often the expensive capture path runs.
- Keep hard numerical checks and global gradients per attempt while omitting routine per-parameter records, per-sample loss, and full input summaries during stable lightweight steps.
- Persist sampled metrics, all anomalous steps and the final observation. Separate initialization, monitored loop, final drain and investigation time in the benchmark.

## D. Tiered architecture

Lite uses lightweight monitoring with scheduled detail. Balanced escalates on consecutive suspicious observations, holds enhanced collection, and returns through a recovery window. Full stays enhanced throughout the training portion. A confirmed stop enters diagnosis, drains outstanding snapshots, and verifies the boundary using replay. The detector stores its rolling and tier state with the rest of the replay state. [Architecture and transition rules](runtime_architecture.md)

## E. Operational modes

The public session, FastAPI launcher, and dashboard accept Lite, Balanced, and Full. Omit the preset for the existing V3 behavior and customization settings. Lite emphasizes numerics and fault-step localization. Balanced adds adaptive detail, warning-sensitive checkpoint timing and budgeted root-cause diagnosis. Full collects complete configured evidence and writes denser checkpoints. [Mode reference and Python examples](monitoring_modes.md)

## F. Why Day 13 missed faults

Of the 25 missed planned episodes, eight were second episodes that were never executed, eight were isolated gradient collapses, five were gradual collapses, and four were persistent collapses. Rejected reference values are absent for the nine warning-only sustained and gradual cases, so the archival evidence does not isolate every gating cause.

The final refinement uses a loss guard relative to the warm reference for persistent collapses, a distinct threshold for a catastrophic one-step global collapse, and a cooldown on selected advisory warnings. All 17 executed misses were recovered on development scenarios. Healthy controls in that run dropped from 12 to two warning-producing runs out of 16. The independent seeds were held back until the parameters were fixed. [Detailed V3 analysis](v3_detection_analysis.md) · [25 original missed episodes](results/final/cpu/day13_misses.csv)

## G. CPU benchmark protocol

The held-out campaign uses seeds 1009, 1033 and 1061 with separate stress seeds. It matches model, data order, optimizer, batch size, warm-up, steps, and training updates within each pair. The large CPU model timing cases use two seeds and sixteen steps to limit turnaround. Smaller workloads use all three seeds. The long run includes a 192-step CNN, a 96-step Transformer and a mixed-precision CNN fault after step 100. Tests cover early numerical faults, late faults, one-step and gradual faults, multiple episodes, SGD, AdamW, and StepLR.

End-to-end time includes session entry, the training loop and checkpoint drain. Model construction and batch transfer are outside the timed session for every arm. A separate monitoring-only run excludes checkpoint and log persistence. Native overhead is `100 × (instrumented wall time / matched native wall time − 1)`. Timing tables retain every repetition and report medians, spread, and maxima.

## H. Held-out detection

| Configuration | True stops / planned | Recall | Precision | F1 | False stops | Healthy runs with warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen Day 13 | 60/78 | 76.9% | 100% | 0.870 | 0/12 | 10/12 |
| Runtime only | 60/78 | 76.9% | 100% | 0.870 | 0/12 | 10/12 |
| Detection only | 72/78 | 92.3% | 100% | 0.960 | 0/12 | 4/12 |
| Lite | 72/78 | 92.3% | 100% | 0.960 | 0/12 | 4/12 |
| Balanced | 72/78 | 92.3% | 100% | 0.960 | 0/12 | 4/12 |
| Full | 72/78 | 92.3% | 100% | 0.960 | 0/12 | 4/12 |

The six missed planned episodes in each new mode were second faults that training never reached. The new detector caught all isolated gradient collapse, gradual degradation, and single-attempt collapse injections in this suite. Native PyTorch provides the matched timing and final state reference. [Per-fault detection, latency and missed injections](results/final/cpu/full/detection.csv)

## I. Held-out runtime and memory

| Model | Native median | Frozen Day 13 overhead | Runtime only | Detection only | Lite | Balanced | Full | Balanced speedup vs Day 13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 20.8 ms | +743.4% | +453.2% | +867.2% | +416.2% | +280.6% | +866.2% | 2.22× |
| CNN | 57.5 ms | +273.2% | +188.0% | +298.3% | +82.4% | +145.1% | +501.1% | 1.53× |
| ResNet-18 | 3.616 s | +44.0% | +21.9% | +36.8% | +21.1% | +15.9% | +54.5% | 1.24× |
| ResNet-50 | 5.618 s | +53.7% | +38.4% | +57.2% | +14.1% | +14.9% | +77.2% | 1.34× |
| Small Transformer | 219.8 ms | +76.0% | +142.4% | +197.3% | +24.6% | +49.3% | +137.6% | 1.18× |

Balanced ranges were 261.4%–394.7% on MLP, 143.1%–264.4% on CNN, 14.6%–17.1% on ResNet-18, 10.8%–19.0% on ResNet-50, and 43.6%–55.0% on Transformer. Frozen Day 13 and Balanced median checkpoint counts on ResNet-50 were three and one, with 724 and 262 ms of checkpoint blocking respectively. Its median init, loop and shutdown times moved from 325 / 8,145 / 274 ms to 280 / 6,212 / 4 ms. Some isolated arms and Full were slower. New modes retain different collection, diagnosis, and persistence budgets. [Matched wall, CUDA-ready phase, checkpoint and memory tables](results/final/cpu/full/matched.csv)

The MLP and CNN sparse-checkpoint ablations were 1.84× and 1.40× faster than the frozen baseline, respectively. Streaming alone measured 1.13× and 0.99×. The tier-only arm measured 1.27× and 0.98×. Those small-model ablations do not isolate the new streaming effect on T4 storage. In the monitoring-only runs, Balanced measured +97.9% on MLP and +106.4% on CNN, versus +144.1% and +108.9% with frozen Day 13. Lite showed the strongest monitoring-only reduction on CNN at +53.6%. [Timing ranges and ablations](results/final/cpu/full/timings.csv)

In the 192-step CNN stress run, post-warm-up RSS for Balanced stayed near 1,911.4 MiB, with three retained checkpoints. The frozen worker stayed near 762.5 MiB and retained four. Across short timing rows, Balanced worker RSS reached 2,168 MiB on ResNet-50. These are process measurements, and baseline and candidate workers have different prior model and allocator histories. The stable within-run samples verify bounds only for the workloads and duration measured. [Memory samples](results/final/cpu/full/memory.csv)

## J. Warning and tier evidence

Raw suspicious signal types and attempt indices are stored separately from emitted warning events. The warning CSV reports per-run counts, and the tier CSV reports actual transitions. The held-out protocol counts later unexecuted episodes in the recall denominator even after an earlier fault stops training.

Balanced registered 33 raw suspicious signal types across its 12 healthy runs and emitted four warnings, compared with 33 signals and 33 warnings for frozen Day 13. Ten healthy runs still showed raw suspicion. Nine enhanced entries occurred during healthy controls and 21 across the full detection subset, including the healthy entries. Four of 12 healthy runs warned (33.3%), above the 20% goal. [Warning counts](results/final/cpu/full/warnings.csv) · [Tier transitions](results/final/cpu/full/tiers.csv)

## K. Correctness and replay

All 142 timing, monitoring and memory rows matched the corresponding native final model-state hash. All 80 localization checks were exact, including 28 BF16 mixed-precision cases. The suite includes NaN loss, Inf gradients and corrupt input, with replays through binary, sequential and automatic strategies. The late AMP case restored a CNN run with a fault at attempt 101. Balanced median localization on the dedicated replay cases was 131.5 ms, versus 124.7 ms for frozen Day 13. Its reduced persistence trades fewer writes for replaying farther from an anchor on some faults. Lite and Full measured 110.2 ms and 150.6 ms, respectively. Root-cause work in the separate diagnosis cases remained budgeted. [Replay and diagnosis evidence](results/final/cpu/full/replay.csv)

The full Python suite passed 1,265 tests with nine skips. Eight required CUDA, and one optional integration was skipped during collection. Vitest passed 240 tests, ESLint passed, and the Vite production build completed. [Local regression results](results/final/cpu/validation.json)

## L. Backend and dashboard

The existing run, status, anomaly, comparison, diagnostic report and manual localization routes remain available. The launcher accepts all three presets. The dashboard shows the current tier, its transition history, runtime phase measurements, checkpoint statistics, and evidence-backed diagnosis. Unavailable values are left unavailable. Five headless Chrome scenarios passed against the running API, including all three presets. The V7 and Balanced fault scenarios both verified the reported fault at attempt 12 through the dashboard. [Browser results](results/final/cpu/browser.json)

## M. Package and release preparation

The package is configured as version 0.3.0 with optional backend, benchmark and test dependency groups. A wheel built from the pinned source installed into a fresh virtual environment using the existing local PyTorch and NumPy dependencies. The installed CLI demo and HTML export ran, and the installed CPU examples verified the same known boundary in all three modes. The README includes commands for CPU and CUDA, caller-owned training, and serving the dashboard. [Wheel installation verification](results/final/cpu/installation.json) · [Release notes](../CHANGELOG.md) · [API reference](api_reference.md)

## N. Limitations and recommendation

Keep the established V3 default for existing deployments and recommend Balanced as the general-purpose opt-in preset. Lite and Balanced caught the same injected faults on both devices. Balanced adds automatic escalation for workloads whose early warning signals call for more detail. Choose Lite for throughput-sensitive runs with a suitable detection contract, or Full when per-attempt diagnostic evidence is essential.

Both evaluations met the recall, precision, F1, false-stop and replay goals. The healthy-warning rate was 33.3%, above the 20% target. Every Balanced model exceeded the 50% median GPU-overhead target, and both longer T4 workloads also exceeded it. The current evidence supports offering the presets as opt-in choices and measuring representative real workloads before changing the default.

The benchmarks use synthetic inputs and short runs for the large model comparisons. Absolute process peaks include allocator and library state from prior trials in a worker. The memory stress profiles characterize the recorded sample windows. Generalization to new production tasks requires validation of task contracts, replay state and fault thresholds.

Checkpoint compression was deferred because the existing archive data identifies integrity I/O and write frequency as major costs. The implementation keeps independently restorable snapshots rather than requiring prior deltas to reconstruct a checkpoint.

## O. GPU source and notebook

- [Consolidated GPU notebook](../notebooks/final_gpu_benchmark.ipynb)
- [Pinned offline source archive](../notebooks/trainbisect_final_source.zip)

Both bootstraps validated the same 277 source files. The notebook ran end-to-end in CPU smoke mode, passing 101 selected tests with eight CUDA skips. All 57 pilot trials completed without errors, including 12 verified replay boundaries. The exported ZIP verified all 24 result-file checksums. [CPU smoke verification](results/final/cpu/notebook_smoke.json)

## P. Colab or Kaggle

Select a Tesla T4 and run all cells with the full profile. The notebook imports its verified embedded source by default. On Colab, the final cell prints the archive location under `/content`. In Kaggle, the file is under `/kaggle/working` or the saved notebook's Output tab. Return the executed notebook and consolidated results ZIP. [GPU handoff details](results/final/gpu/README.md)

## Verified Kaggle T4 results

The archive matched all 40 results-file checksums and the manifest for all 277 pinned source files. Both GPU rosters matched the benchmark plan, and the JSON summaries and CSV tables were reproduced from the raw records. The hardware checks confirmed a Tesla T4 with CUDA 13.0 and PyTorch 2.11.0+cu130. The 57 pilot and 747 full trials completed without errors, and all 109 correctness tests passed with zero skips. All 163 matched full training rows reproduced their native model state. All 80 full replay or diagnosis cases localized exactly, including 28 FP16 cases. An executed notebook was unavailable locally, so the audit verified the results ZIP and source pins. [Verification record](results/final/gpu/verification.json) · [Correctness results](results/final/gpu/correctness.xml)

GPU detection matched CPU stopping outcomes on all 504 detection trials. Frozen Day 13 caught 60/78 planned episodes (76.9% recall). Lite, Balanced and Full each caught 72/78 (92.3%), with 100% observed precision, 0.960 F1 and zero false stops. Six second faults never executed after an earlier stop and still count in the denominator. Healthy runs with warnings fell from 10/12 to 4/12 in all three modes. Balanced retained 33 raw suspicious signals across the healthy controls and emitted four warnings, compared with 33 warnings from the same number of raw signals under frozen Day 13. [GPU detection](results/final/gpu/full/detection.csv) · [Warnings](results/final/gpu/full/warnings.csv)

| Model | Frozen Day 13 overhead | Lite overhead | Balanced overhead | Full overhead | Balanced speedup vs Day 13 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | +246.2% | +134.0% | +136.8% | +291.3% | 1.40× |
| CNN | +273.3% | +161.7% | +178.8% | +319.6% | 1.35× |
| ResNet-18 | +767.9% | +177.1% | +175.8% | +767.5% | 3.07× |
| ResNet-50 | +930.8% | +244.0% | +264.2% | +901.9% | 2.80× |
| Small Transformer | +96.1% | +60.4% | +65.3% | +119.1% | 1.19× |

Overhead and speedup are medians of matched wall-clock ratios across three seeds per model. The comparison used the frozen Day 13 code in the same Kaggle run and retained every repetition. Balanced reduced median checkpoint writes from four to one on both ResNets. ResNet-50 median shutdown fell from 1,479 ms to 1.2 ms, while session entry still took 730 ms with Balanced. The 192-step CNN and 96-step Transformer measured +154.8% and +55.6% Balanced overhead respectively. Within each Balanced stress run, sampled GPU allocation stayed flat from the first to last sample. Absolute GPU allocations carried state from earlier trials in each worker, so the stress evidence supports within-run stability. [Timing distributions](results/final/gpu/full/timings.csv) · [Matched rows](results/final/gpu/full/matched.csv) · [Memory samples](results/final/gpu/full/memory.csv)
