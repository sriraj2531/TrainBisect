# TrainBisect 0.3.0

## Technical project report

**Neural network training monitoring, deterministic replay and verified fault localization**

**Project contributors:** Sreedhara Sriraj and Sai Nandan Reddy Garlapati  
**Report date:** 17 December 2026  
**Repository:** https://github.com/sriraj2531/TrainBisect  
**License:** MIT; third-party components retain their own licenses.  
**Release source base:** `d8bb4c031c96d700416328400a80b6bdacee4ec9`, merged cleanup PR #20.  
**Benchmark candidate:** `eb3110f2aa525c98e05d06338f5ed2f03212f9bd`.  
**Frozen matched baseline:** `4926e31e26a2c27d17dc55be786af6d2865c5a0a`.

This report describes implemented behavior and retained experimental evidence. Historical benchmark results are distinguished from release checks executed after repository cleanup. Publication status and final artifact hashes are recorded separately in the release validation record and GitHub release; this report does not assert that an unpublished package is available.

## Contents

1. Abstract
2. Introduction
3. Problem statement and objectives
4. Related work
5. System architecture
6. Anomaly detection methodology
7. Checkpointing and deterministic replay
8. Binary-search fault localization
9. Root-cause diagnosis
10. Runtime optimization
11. Operational modes
12. Backend and frontend
13. Experimental methodology
14. Results and analysis
15. Individual team contributions
16. Limitations and future work
17. Conclusion
18. References

# 1. Abstract

Neural network training can become unstable because of non-finite values, corrupted batches, gradient collapse, excessive updates or changes in the data distribution. A loss curve identifies a symptom but does not necessarily establish the first reproducible stopping attempt or provide enough state for investigation. TrainBisect combines PyTorch instrumentation, bounded statistical monitoring, checkpoint management, deterministic replay and evidence-ranked diagnosis. It exposes a Python API, CLI, FastAPI backend and React dashboard.

The stable public default is V3. Lite, Balanced and Full are opt-in monitoring presets using the refined V3 decision path with different collection and investigation budgets. In the final held-out CPU and Tesla T4 campaigns, Balanced detected 72 of 78 planned fault episodes, compared with 60 of 78 for the matched frozen Day 13 configuration. Recall was 92.3%, observed precision 100% and F1 0.960. The full GPU campaign completed 747 trials without execution errors; all 80 replay or diagnosis cases localized exactly, including 28 FP16 cases, and 109 GPU correctness tests passed. A separate pilot completed 57 trials [R2-R4].

These results have important limits. Six planned second faults were not executed because an earlier fault stopped training. Four of 12 healthy runs generated warnings. Balanced was 1.19 to 3.07 times faster than the frozen GPU baseline, but its overhead against native PyTorch remained 65.3% to 264.2%, missing the 50% target. The GPU audit verified the archived results and pinned source; the executed notebook was unavailable. Exactness and precision are observations for the tested configurations, not guarantees across arbitrary training systems.

# 2. Introduction

Training is a stateful numerical program. Parameters, optimizer moments, model buffers, random generators, schedules and data order collectively determine each attempt. A corrupted input may first affect a layer activation, then its gradients, and only later appear as an abnormal loss. A scheduler transition or an expected mixed-precision overflow can resemble a fault unless the monitor knows the update policy. Restarting with the same seed alone is insufficient when other state or batch ordering changes.

Conventional scalar monitoring remains useful: engineers can observe convergence, compare experiments and inspect histograms. However, manual inspection becomes difficult when symptoms occur briefly, training stops far from its initial state, or a suspected sample must be compared with a controlled alternative. The project therefore treats monitoring, reproducibility and diagnostic evidence as connected requirements. A recorded stop is followed by restoration and independent verification before the tool reports a verified boundary.

TrainBisect is intended for supported single-process PyTorch workloads and reproducible custom loops. It provides actionable investigation leads and records missing evidence when a conclusion is unavailable. Automatic correction, distributed execution coordination and universal causal identification are outside this release. This boundary keeps the project evaluation focused on detection, reproducible localization and bounded diagnosis.

# 3. Problem statement and objectives

The central problem is to identify the first training attempt at which a configured stopping symptom can be reproduced, while retaining sufficient numerical, layer and sample evidence to investigate the failure. The reported boundary is relative to the detector and failure policy. It can occur after the physical onset of a slowly developing problem.

| Requirement | Implemented mechanism | Evaluation criterion |
| --- | --- | --- |
| Observe numerical and statistical anomalies | Hooks, parameter and gradient summaries, V3 signals | Planned episode detection and healthy controls |
| Preserve a reproducible state | Owned CPU snapshots, optimizer and RNG state, registered components | Continued-training and state-parity checks |
| Identify a supported stopping boundary | Binary or sequential replay with anchored verification | Exact first-failure localization |
| Supply diagnostic evidence | Layer readings, sample ranking, matched interventions | Supported, ambiguous or unavailable evidence |
| Control monitoring cost | Presets, sparse persistence, bounded checkpointing | Matched wall time, checkpoint and memory records |
| Support inspection and use | Python API, CLI, backend and dashboard | Regression, installation and browser checks |

The final performance goals included GPU monitoring overhead below 50% and a healthy-warning rate below 20%. Neither target was achieved. Correctness, explicit budgets, preservation of usable checkpoints and truthful inconclusive outcomes remain necessary even when performance goals are missed.

Release preparation is limited to licensing, metadata, distribution validation, documentation and publication. It does not introduce a new detector or modify the benchmarked GPU numerical paths.

# 4. Related work

TensorBoard supports experiment measurements and visualization, including loss and accuracy tracking and model graph inspection [R10]. TrainBisect's comparison is architectural: it combines recorded observations with project-specific checkpoint replay and a verified first stopping attempt. This report does not claim that visualization tools lack every debugging facility or that TrainBisect outperforms them; no matched TensorBoard performance experiment was conducted.

PyTorch's `torch.autograd.detect_anomaly` helps trace failing backward computations to their forward operations and can raise on NaN-producing backward operations [R11]. TrainBisect works at the training-attempt and persisted-run level, adding configured statistical symptoms, state restoration and sample-oriented investigation. The facilities address overlapping debugging needs at different levels. No head-to-head detection or runtime study against autograd anomaly mode is reported here.

AutoTrainer, by Zhang, Zhai, Ma and Shen, presents runtime DNN training-problem detection and automatic repair [R12]. TrainBisect shares the motivation to inspect training while it runs but implements checkpoint-based replay and evidence for manual debugging. Automatic repair is outside its scope. AutoTrainer's published accuracy and repair results use its own datasets, models and problem taxonomy; they cannot be numerically compared with TrainBisect's injected-fault roster.

PyTorch's reproducibility documentation explains that reproducibility can depend on platform, release, algorithm selection and RNG sources [R13]. TrainBisect records and restores supported state and warns about environment changes. It does not remove those underlying constraints. Binary search is used as a candidate-search technique; the engineering contribution lies in independent replay verification, checkpoint integrity and explicit handling of incomplete evidence rather than an unconditional logarithmic-time correctness claim.

# 5. System architecture

![Figure 1. Implemented training, monitoring, replay and inspection architecture.](report_figures/architecture.png)

The integration layer is `TrainBisect`, exported by `trainbisect/__init__.py`. A session can own the ordinary forward, backward and optimizer update through `step()`, or it can observe a caller-owned attempt through `observe_step()`. The latter interface supports explicitly described mixed precision, clipping, accumulation and scheduler behavior. The session observes the attempt before applying an update when it owns the loop. The live and replay paths share the failure policy.

The monitor and hooks collect scalar loss, gradient norms, parameter validity and selected activation statistics. Detector configuration, adaptive references and tier scheduling determine whether an observation is ordinary, suspicious, advisory or stopping. Logging persists metrics and events in attempt order. Checkpoint capture creates an immutable recovery state; persistence can run through a bounded writer queue after the caller-owned snapshot exists.

On a confirmed stop, the investigation path drains pending writes, constructs isolated replay objects and restores a usable anchor. Candidate search is followed by independent verification. The diagnosis path then examines the reproduced attempt and may perform bounded sample-removal experiments. Reports contain boundary status, replay fidelity, ranked causes, sample and layer evidence, limitations and runtime measurements.

Run artifacts form the integration boundary with the backend: `metrics.jsonl`, `anomalies.jsonl`, `status.json`, `config.json`, checkpoints and `diagnostic.json`. FastAPI exposes read, compare, export, benchmark and supported training-launch routes. The React application polls the API and presents loss, gradients, anomalies, replay state, tier history and reports. The Python package does not embed the compiled dashboard; users run the dashboard from the repository.

| Source area | Responsibility |
| --- | --- |
| `trainbisect/monitor.py`, `monitoring.py` | Collection and detail scheduling |
| `anomaly_detector.py`, `adaptive.py`, `adaptive_detection.py` | Detector configuration, bounded references and signal decisions |
| `checkpoint.py`, `training_state.py` | State capture, integrity, retention and restoration |
| `replay.py`, `bisect.py`, `replay_strategy.py` | Attempt reproduction, candidate search and verified boundaries |
| `debugger.py`, `root_cause.py`, `sample_attribution.py`, `counterfactual.py` | Investigation and diagnostic evidence |
| `backend/`, `frontend/src/` | Service routes and dashboard |

# 6. Anomaly detection methodology

## 6.1 Detector evolution and release policy

The source preserves V1, V2, V3, V5, V6 and V7 modes. Their presence is historical and experimental compatibility, not a claim that increasing mode numbers universally improve reliability. V1 uses conventional thresholds and bounded histories. Adaptive and hybrid work introduced causal rolling references, trends and corroborating signals. V3 is the stable public-session default. V5 adds opt-in provenance-related analysis. V6 provides explicit rule evaluation and task contracts; V7 combines periodic rules with statistical checks. Those latter modes remain opt-in [R5-R8].

Lite, Balanced and Full are operational presets for refined V3, not new detector versions. Omitting `monitoring_mode` preserves established V3 configuration. A raw `DetectorConfig` has its own default mode field; the public session's V3 default should not be confused with that low-level constructor default.

## 6.2 Causal adaptive references

`RollingSignal` keeps a bounded window and scores against prior accepted values. Non-finite values do not enter its reference history. With the default adaptive configuration the window is 16 and warm-up requires six observations. The robust implementation normalizes the window by a unit scale before computing its median and median absolute deviation. This normalization reduces overflow risk for large values.

$$u = \max(1,\max_i |x_i|),\quad y_i=x_i/u,\quad m=\mathrm{median}(y_i)$$

$$s=\max(1.4826\,\mathrm{median}|y_i-m|,\ r|m|,\ \epsilon/u,\ \mathrm{ulp}(0))$$

$$z_t=(x_t/u-m)/s$$

The default relative floor is 0.12 and the default score threshold is 4.0. The result is a deviation statistic, not a calibrated probability of failure. Optional z-score and EMA reference methods exist. Short and long EMA rates default to 0.35 and 0.12; the trend compares their difference against a protected long-reference magnitude. Thresholds and declared input domains must match the workload.

## 6.3 Signals and escalation

Signals include loss, aggregate and per-parameter gradients, non-finite parameters and activations, input bounds and available distribution or per-sample evidence. Global gradient magnitude combines parameter gradients in L2 units. Missing gradients remain missing; a zero gradient is a measured zero. In compact collection, the aggregate norm remains available even when routine per-parameter objects are omitted.

V3 combines adaptive evidence with hard numerical checks and configurable absolute guards. The refined path includes relative gradient-collapse confirmation, loss corroboration, optional declared learning-rate jump limits and warning confirmation or cooldown. In the final benchmark configuration, collapse loss floor was 0.25, the transient collapse ratio was `1e-8`, warning confirmation required three observations and warning cooldown was eight. These are recorded benchmark settings, not universal tuning recommendations. The base refinement defaults differ and can be overridden explicitly.

Balanced collects full detail on the first and every twelfth attempt, with escalation after two consecutive suspicious observations. Enhanced collection begins on the following attempt, holds for four attempts and can extend on renewed evidence. Recovery uses an intermediate cadence for four attempts. A confirmed stop enters diagnosis. Suspicious-signal counts and emitted-warning counts are separate: suspicion does not necessarily produce an advisory.

```text
for each attempted training step:
    collect always-on loss, validity and aggregate-gradient evidence
    if detail schedule or investigation tier requires it:
        collect detailed activation, parameter and sample evidence
    evaluate using prior reference state and configured contracts
    update eligible finite reference values and schedule state
    persist scheduled, anomalous and final observations
    if shared failure policy requests a stop:
        drain checkpoints; restore; verify; investigate within budget
```

AMP overflow handling excludes overflowed gradients from reference updates when the caller reports a skipped or pending update. Correct scaling and clipping metadata remain caller responsibilities. A finite transient affecting only an unsampled detailed signal may be missed. Warning persistence improves stability but can delay detection. The detector is not a complete proof of training health.

# 7. Checkpointing and deterministic replay

## 7.1 Captured state

Checkpoints represent completed attempts, including supported partial accumulation. They contain model parameters and buffers, optimizer and detector state, training and submodule modes, completed-step and anomaly metadata, Python and NumPy RNG state and PyTorch CPU RNG state. CUDA RNG state is captured when CUDA is initialized. Supplied scheduler state and registered scaler, sampler, custom generators, custom components, accumulation cursor, optimizer-update count and pending gradients can also be preserved [R6].

Batch content and ordering are reproduced by a replay adapter or batch factory. Stable sample identifiers support attribution and target-history signals. Saving a seed without the exact batch and augmentation order is insufficient. Custom objects used in the training attempt must have equivalent isolated objects in the replay context.

## 7.2 Ownership, asynchronous persistence and integrity

Capture copies full-precision state into an owned CPU snapshot before training resumes. Asynchronous persistence moves serialization and disk work to a bounded writer; it does not make state capture free or allow the writer to serialize tensors that training continues to mutate. Preset budgets can reject an oversized snapshot before serialization. The session reports save failures rather than fabricating a recovery capability.

The writer streams a digest over the PyTorch ZIP data, seals an integrity manifest and atomically publishes the checkpoint. Restore verifies the archive before using PyTorch's restricted `weights_only=True` loading. The hash detects modification; it is not a signature authenticating a hostile checkpoint producer. Older unrestricted pickle checkpoints require explicit trusted-legacy handling.

Retention preserves initial and referenced recovery anchors, pinned evidence and entries whose protection cannot be safely resolved. Storage bounds apply to committed checkpoints; temporary publication also needs disk space. A failed replacement preserves earlier usable recovery states. Shutdown and stopping paths drain pending writes and expose failures.

## 7.3 Restoration and fidelity

Replay constructs isolated model, optimizer, detector and adapter objects; restores their supported state; restores RNG streams; and repeats the original update policy and batch order. Caller-owned callbacks must reproduce forward, backward, unscale, clipping, accumulation, scheduler and AMP-skip semantics. Preserving caller RNG state around isolated experiments prevents investigation from accidentally advancing unrelated random streams.

Fidelity checks compare the reproduced stopping evidence and available observations. A separate replay self-test can compare two anchored replays and optionally the paused live terminal state. Checkpoint integrity, observation fidelity and first-boundary verification are different checks: none substitutes for the others. Device, software or algorithm changes can invalidate reproduction even when a file's digest is correct.

# 8. Binary-search fault localization

![Figure 2. Candidate search and independent boundary verification.](report_figures/localization.png)

`BisectionEngine` searches an interval `(low, high]` using a failure-by-step predicate. It first checks that the lower bound is healthy and that the upper bound fails, then narrows the interval by midpoint probes. With a consistent monotonic predicate, narrowing requires a logarithmic number of probes. Actual replay work includes checkpoint restoration, steps replayed within each probe and independent verification.

An ordinary checkpoint after a transient fault may contain no evidence that the fault happened. A probe starting there can therefore miss an earlier event. Training faults also need not persist, and different checkpoints can produce inconsistent apparent predicates. TrainBisect does not assume every fault admits an unconditionally monotonic checkpoint-local observation.

`localize_verified` treats binary results as candidates. It independently replays from the initial anchor, or from a separately certified healthy prefix when that experimental path is explicitly enabled. It checks the first reproduced anomaly, the last completed healthy step and agreement with executed probes. The reproduced first anomaly must match the observed stopping step to publish a verified boundary. Different boundaries, non-reproduction, missing anchors, integrity errors or exhausted budgets produce an explicit status instead of a successful localization claim.

```text
choose binary or sequential strategy using requested policy and estimated cost
if binary:
    run endpoint and midpoint probes to obtain a candidate
    tolerate selected probe/anchor failures only if verification remains possible
replay independently from initial anchor or validated healthy prefix
check first anomaly, healthy boundary and probe consistency
if all required evidence agrees: return verified boundary
otherwise: return unavailable, inconclusive, inconsistent or budget-limited status
```

The automatic selector estimates restoration and step costs from checkpoint spacing, including retention gaps. It includes the anchored verification cost. With nonnegative costs and the current full-prefix estimate, sequential replay can avoid redundant binary probes and is commonly selected. This is a cost-model choice, not a correctness shortcut.

$$C \approx N_r c_r + N_s c_s$$

Here `N_r` is restorations, `N_s` replayed attempts, and `c_r` and `c_s` their estimated costs. Binary candidate probes are `O(log T)` under their assumptions, but checkpoint lookup and probe replay add work and initial-anchor verification is `O(T)` in attempted steps. Total runtime is not generally `O(log T)`. A bounded LRU checkpoint cache reduces repeated disk reads while returning isolated state. Trusted-prefix certificates bind provenance and state fingerprints and require validation and invalidation; their existence does not certify arbitrary saved checkpoints.

# 9. Root-cause diagnosis

After boundary verification, diagnosis gathers layer and sample evidence on the reproduced attempt. Layer readings can identify non-finite or unusually large activations, abnormal gradients, initial parameter problems and persistent inactive ReLU evidence. Ranked causes carry supporting observations, conflicting evidence and recommended manual checks. A gradient symptom may originate earlier in the forward pass, and one inactive batch does not establish a dead network component.

Sample attribution requires compatible tensor inputs and stable IDs. The implementation measures per-sample losses, can shortlist candidates before gradient computation, and uses vectorized per-sample gradients where supported. Batch-coupled modules, including training-mode BatchNorm, require evidence derived from the original batch forward rather than pretending each sample was evaluated independently. Unsupported analysis returns unavailable evidence. The default root-cause configuration limits measured gradient samples to 32 unless changed.

Counterfactual investigation restores the same pre-forward state and evaluates the original batch, a candidate-removal batch and a matched control-removal batch. Intervention support requires the stopping symptom to disappear after removing the candidate while persisting after removing another sample at the same reduced batch size. Removing a sample changes batch composition; it does not by itself distinguish a wrong label, corrupted preprocessing or unusual but valid data.

`rank_causes` retains at most three leads. Supported removal evidence can elevate a sample-oriented cause to intervention-supported status. Without discriminating evidence, reports abstain and record missing information. Confidence labels express evidence strength, not a statistically calibrated causal probability. Default diagnosis scheduling allows 30 seconds and six counterfactual attempts after localization; expensive individual operations are workload-dependent and the budget is not a universal hard real-time deadline.

# 10. Runtime optimization

The implemented optimization work addressed measured monitoring and checkpoint costs. Gradient parameters are grouped by device and dtype so compact scalar reductions can be transferred together. FP16, BF16 and FP32 norms use FP32 accumulation, with exceptional values taking a scaled wider path. FP64, complex and sparse cases retain appropriate handling. Activation hooks retain small device-side summaries, batch transfers and preserve non-finite evidence across repeated module invocations. These choices reduce synchronization and Python object work while preserving measured validity information.

Sparse detail collection avoids computing every routine statistic on healthy attempts. Balanced escalates when suspicion persists; Full retains detail every attempt. Metrics can be buffered in order and status writes throttled while anomalous, terminal and investigation states remain promptly recorded. The user must account for the resulting visibility cadence in the dashboard.

Checkpoint changes include sparse recovery anchors, adaptive spacing, bounded asynchronous persistence, streaming integrity hashing and avoiding redundant final clean snapshots in Lite and Balanced. Set `checkpoint_on_exit=True` when final weights are also required. Capture still copies state and can synchronize the device; asynchronous disk writing cannot eliminate that cost.

Historical CPU profiling of a 12-step ResNet-50 sample measured hooks at 840 ms for frozen Day 13 and 326 ms for Balanced, and integrity sealing at 912 ms and 65 ms. These observations combine changed collection, checkpoint frequency and hashing placement; they are not isolated causal speedups for one optimization. On T4 the median checkpoint writes fell from four to one on both ResNets [R2].

Runtime component timers overlap: device transfer is included in capture, serialization and sealing are included in persistence, and background persistence may overlap training. Summing phase timers can overstate total wall time. Native overhead therefore uses matched fully flushed end-to-end runs. The remaining T4 overhead demonstrates that reduced synchronization and checkpoint work did not meet the final cost target.

# 11. Operational modes

| Property | Lite | Balanced | Full |
| --- | --- | --- | --- |
| Intended use | Lower-cost routine monitoring | General-purpose opt-in | Detailed investigation |
| Always-on evidence | Loss, validity, input contract and global gradient | Same | Same, plus full detail |
| Scheduled detail | First and every 32nd attempt | First and every 12th, plus escalation | Every attempt |
| Default recovery anchors | Initial and every 96 steps | Initial; adaptive 24-96 steps | Initial and every 8 steps |
| Final clean checkpoint | Optional | Optional | Enabled by preset |
| Routine metrics | Every 16th and important attempts | Every eighth and important attempts | Every attempt |
| Stop behavior | Verified localization when supported | Localization and budgeted diagnosis | Localization and comprehensive budgeted diagnosis |

All presets retain important anomalous and final observations. Lite's limited detailed evidence restricts subsequent diagnosis. Balanced's escalation cannot recover a transient signal that was never collected. Full increases collection cost and does not guarantee root-cause identification. Explicit checkpoint-policy overrides are respected. The stable V3 default remains the configuration selected by omitting a preset [R5].

# 12. Backend and frontend

The backend uses FastAPI and Pydantic to expose typed HTTP interfaces over persisted runs and supported training services. Artifact readers validate structure, retain null values for unavailable measurements and surface missing or corrupt files through defined errors. Read routes cover run lists, status, metrics, anomalies, checkpoints, diagnosis and report exports. Investigation routes add filtered loss and gradient views, suspicious samples and comparisons. Launching a synthetic run uses `POST /api/runs`; replay and bisection routes operate through the recorded run configuration [R7].

`GET /api/benchmarks` lists seven bundled resources. Individual routes are `/api/benchmarks/day6`, `/detection-v1`, `/detection-v2`, `/detection-v3`, `/day7`, `/day8` and `/day12-cpu`, all beneath the same benchmark prefix. These return retained historical summaries, not live reruns of the final GPU benchmark. The resources are included in both Python distributions so installed operation does not depend on a repository checkout.

The React dashboard uses Axios for API requests, Recharts for plots and Lucide icons. Components include `TrainingLauncher`, `TrainingChart`, `AnomalyTable`, `BisectionPanel`, `DiagnosticReport`, `RuntimePanel`, `RunComparison` and `DetectorComparison`. Users can select runs, launch supported synthetic scenarios, choose a monitoring mode, inspect tier transitions, compare runs and export diagnoses. Loading, empty, failed-request and retry states are covered by frontend tests.

The dashboard polls active runs at roughly two-second intervals. Data can lag until buffered artifacts are flushed. Compact runs expose the recorded aggregate gradient norm even when routine per-parameter entries are absent. Runtime panels show measured phases; they do not infer native overhead without a matched baseline.

The API defaults to local use. Install `trainbisect[serve]`, start `trainbisect serve --runs-dir runs`, and run the frontend separately from the repository. A compiled React application is not part of the Python wheel. Distributed multi-user service deployment and arbitrary external framework callbacks are outside the validated release configuration.

# 13. Experimental methodology

## 13.1 Evidence and environments

The retained `docs/results/final/` directory contains rosters, compressed raw trial journals, summaries, matched tables, timing and memory records, checksums and verification records. The benchmark source pins the candidate and baseline revisions. This report reads those files; it does not treat an older narrative total as evidence when a raw roster is available.

| Property | Final CPU campaign | Final GPU campaign |
| --- | --- | --- |
| Operating system | Windows, AMD64 | Linux, x86_64 |
| Processor | AMD Ryzen 7 170 with Radeon Graphics | Intel Xeon at 2.00 GHz |
| Logical CPUs reported | 16 | 4 |
| PyTorch intra-op threads | 1 | 1 |
| Python recorded | 3.13.14 | 3.13.16 |
| PyTorch recorded | 2.15.0 | 2.11.0+cu130 |
| NumPy recorded | 2.5.5 | 2.1.3 |
| GPU | None used | Tesla T4, capability 7.5 |
| CUDA runtime | Not available | 13.0 |
| Mixed precision in replay cases | BF16 | FP16 |

These are values recorded by the historical campaigns, not the environment newly used for packaging. The GPU environment reported two visible devices; the evaluation scope was a single T4 execution environment and did not establish multi-GPU correctness. The audit verified 40 result files and 277 pinned source files and retained the archive SHA-256. The executed notebook itself was unavailable [R3].

## 13.2 Workloads, controls and independence

Timing workloads include an MLP, CNN, ResNet-18, ResNet-50 and a small Transformer. These are benchmark configurations, not evidence across all instances of those architecture families. Detection workloads use the MLP and CNN with controlled data and fault schedules. The final held-out seeds were 1009, 1033 and 1061, separate from development seeds 811, 821, 829 and 853 and pilot seed 947. Batch sizes alternate between 8 and 16, with SGD or AdamW selected by the roster. The retained source defines initialization, batch order and injection onset explicitly.

Fault categories include infinite gradients, NaN loss, gradient explosion, abrupt and gradual collapse, transient collapse, transient spikes, activation shifts, corrupted input, label changes, learning-rate jumps and multiple planned faults. Clean runs and valid schedule transitions are healthy controls. Each arm's denominator includes 78 planned fault episodes and 12 healthy controls in the matched detection evaluation. Multiple-fault trials can stop before the second episode; those unexecuted planned episodes remain counted as misses.

The arms are native PyTorch, frozen Day 13, runtime-only changes, improved detection, Lite, Balanced and Full, with selected streaming, sparse and tier ablations. Native references apply to matched timing and state checks. The CPU full roster contains 726 trials: 504 detection, 102 timing, 30 monitoring, 76 replay, 10 memory and four diagnosis trials. GPU includes 123 timing trials and otherwise the same group counts, totaling 747. Some larger CPU timing workloads use two seeds and 16 steps; GPU model timing uses three matched seeds. Thus CPU and GPU total campaign sizes differ by design.

The campaign includes a 192-step CNN, 96-step Transformer and mixed-precision CNN fault at attempt 101 of a 112-step run. Full trials follow a separate pilot. The historical GPU pilot contained 57 trials. Independent roster validation checks expected identity, missing, duplicate, substituted and failed trials rather than accepting only aggregate counts.

## 13.3 Measurement and metric definitions

Wall time includes initialization, training and checkpoint drain. Matched comparisons hold model, seed, batch sequence and training schedule fixed. The benchmark rotates arm order and uses warm-up where recorded. Reported model values are medians of paired ratios, which need not equal ratios of separately aggregated medians. GPU synchronization and collection are part of measured instrumented execution; phase timings and device profiles are supplementary evidence.

$$P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN},\quad F_1=\frac{2TP}{2TP+FP+FN}$$

$$W=100\frac{N_{healthy\ warned}}{N_{healthy}},\quad O=100\left(\frac{T_{instrumented}}{T_{native}}-1\right)$$

$$S=\frac{T_{Day13}}{T_{Balanced}},\quad A_{replay}=\frac{N_{exact}}{N_{replay}}$$

`TP`, `FP` and `FN` follow the campaign's episode and stopping policy, not a per-batch probability model. Warning rate is the fraction of healthy runs with at least one warning, distinct from healthy false-stop rate. Replay accuracy requires exact verified fault-step agreement in the designated cases. The evaluation also records terminal model-state matches, execution errors, detection latency, memory and checkpoint counts. No confidence intervals or population-level statistical guarantees are inferred from these small rosters.

# 14. Results and analysis

## 14.1 Detection and healthy controls

| Metric | Frozen Day 13 | Final Balanced |
| --- | --- | --- |
| Matched planned episodes detected | 60/78 | 72/78 |
| Recall | 76.9% | 92.3% |
| Observed precision | 100% | 100% |
| F1 | 0.870 | 0.960 |
| Healthy false stops | 0/12 | 0/12 |
| Healthy runs with warnings | 10/12 | 4/12 |
| Unexecuted planned second faults | 6 | 6 |

![Figure 3. Matched detection recall and healthy-warning rate from the T4 detection summary.](report_figures/detection.png)

Balanced improved matched recall by 15.4 percentage points and detected 12 additional planned episodes. Lite and Full reached the same episode counts on these workloads. That equality does not establish identical behavior on transient unsampled signals. All 504 GPU detection stopping outcomes matched the CPU results.

The earlier Day 13 campaign separately missed 25 episodes, including eight unexecuted second faults and 17 executed gradient-collapse episodes. Development refinement recovered those 17 executed misses. That is development evidence on a different roster; the valid held-out comparison is 60/78 versus 72/78, not a direct subtraction between unmatched campaign totals.

## 14.2 Runtime and remaining overhead

| Model | CPU Balanced overhead | CPU speedup vs Day 13 | T4 Day 13 overhead | T4 Balanced overhead | T4 speedup vs Day 13 |
| --- | --- | --- | --- | --- | --- |
| MLP | 280.6% | 2.22x | 246.2% | 136.8% | 1.40x |
| CNN | 145.1% | 1.53x | 273.3% | 178.8% | 1.35x |
| ResNet-18 | 15.9% | 1.24x | 767.9% | 175.8% | 3.07x |
| ResNet-50 | 14.9% | 1.34x | 930.8% | 264.2% | 2.80x |
| Small Transformer | 49.3% | 1.18x | 96.1% | 65.3% | 1.19x |

![Figure 4. Model-wise matched T4 speedup relative to frozen Day 13.](report_figures/speedup.png)

![Figure 5. T4 overhead relative to native PyTorch; the target is 50%.](report_figures/overhead.png)

All GPU models improved relative to the frozen baseline, especially the ResNets, while remaining substantially slower than native PyTorch. An overhead of 264.2% means approximately 3.642 times native wall time; a 2.80x improvement over Day 13 does not mean faster-than-native training. CPU results show that fixed monitoring costs dominate small workloads while larger CPU models can amortize them better.

The longer T4 CNN and Transformer runs measured Balanced overhead of 154.8% and 55.6%. Both still exceeded 50%. Healthy-warning rate was 33.3%, exceeding 20%. These misses are retained as outcomes, not hidden by the zero healthy false-stop count.

## 14.3 Replay, correctness and evidence quality

| Historical check | CPU | Tesla T4 |
| --- | --- | --- |
| Full campaign completed / errors | 726 / 0 | 747 / 0 |
| Exact replay or diagnosis boundary | 80/80 | 80/80 |
| Mixed-precision replay cases | 28 BF16 | 28 FP16 |
| Model-state parity on measured rows | 142/142 | 163/163 |
| Dedicated GPU correctness tests | Not the GPU campaign | 109/109 |
| GPU pilot | Not applicable | 57 trials, 0 errors |

Historical release review recorded 1,268 Python tests passed, zero failed and nine skipped: 1,220 core/integration tests and 48 backend tests. Eight skips required CUDA and one optional Hugging Face suite lacked Accelerate. It also recorded 242 frontend tests, frontend lint/build and browser workflows [R9]. Newly executed release checks and installation results are recorded in the current release validation addendum, preserving the distinction between historical and current executions.

No new GPU benchmarks were run for licensing and publication. The retained GPU archive supports the numerical results, but absence of the executed notebook limits audit completeness. Precision, recall and exact replay apply to the documented injected workloads and configuration. There is no claim of universal fault coverage or zero false positives in deployment.

# 15. Individual team contributions

Contribution attribution uses authored implementation commits and retained records, not line-count percentages. Both contributors performed ML and software engineering work. Authorship documents committed work; it cannot establish every offline discussion, experiment operation or pair-programming contribution. The following is an evidence-based, non-exclusive account.

| Contributor | Recorded ML and analysis contributions | Recorded software engineering contributions | Representative commits |
| --- | --- | --- | --- |
| Sai Nandan Reddy Garlapati (`nandan075`) | Training signals and adaptive/hybrid detection; root-cause and counterfactual analysis; deterministic data-fault evaluation; refined V3 and preset experiments; CPU/GPU benchmark protocols and audits | Monitor, session integrations, API investigation and training routes, dashboard telemetry and modes, runtime reductions, checkpoint policies, regression and release cleanup | `2e2cda0`, `7cdece6`, `2047521`, `ad7e2a1`, `11de958`, `61942b1`, `73204b6`, `0e79c66`, `2182ac4` |
| Sreedhara Sriraj (`Sriraj2510`, `SREEDHARA SRIRAJ`) | Deterministic replay of training state; fault-boundary search and independent verification; replay cost modeling and performance experiments; provenance and trusted-prefix verification | Checkpoint/replay interfaces and restoration, sorted checkpoint indexing and LRU isolation, public replay strategy integration, FastAPI/dashboard implementation, frontend tests and diagnostic reporting | `e4a513c`, `2852104`, `2090bef`, `23371c5`, `b8ecbef`, `cb7d52b`, `b1e9121`, `e4aa337`, `1cf03e6`, `1c36cb1` |

The repository records full-name and handle variants under the same contributor emails. The release MIT attribution uses both full names and 2026, consistent with the project history. No ownership of upstream libraries, external datasets or referenced research is claimed. Additional unrecorded joint contributions can be added by the contributors; no unsupported task split or contribution percentage is assigned.

# 16. Limitations and future work

The main measured limits are remaining GPU overhead, a healthy-warning rate above target, small injected-fault rosters and one T4 evaluation environment. Substantial speedups over a costly baseline do not establish low absolute overhead. Further research could evaluate longer realistic workloads, more hardware, broader data pipelines and sensitivity to threshold tuning. Such work is prospective and was not conducted during release preparation.

Replay requires equivalent model and optimizer state, complete registered training components, reproducible preprocessing and batch order, compatible numerical kernels and sufficient storage and replay budgets. Distributed training and arbitrary framework callbacks are not generally supported. Custom loops must correctly describe AMP skips, gradient scaling, clipping and accumulation. A digest does not guarantee causal fidelity or authenticity against a malicious producer.

Sparse monitoring limits observable evidence. Lite and Balanced may miss transient distribution or sample effects between detailed observations. Full increases detail and runtime but cannot resolve every cause. Sample-removal results are local interventions affected by batch composition, and evidence strength is not a calibrated causal probability. A verified stopping boundary does not necessarily equal the initial moment that introduced a slowly developing error.

Checkpoint retention can exhaust storage when protected anchors consume the budget. Temporary writes need additional space. Longer replay distances and expensive attribution can exceed configured work budgets. The tool reports those conditions explicitly. Potential future engineering includes broader state adapters, improved cost modeling and additional validation of warning policies. Automatic correction remains outside this project's implemented scope and is not a release deliverable.

# 17. Conclusion

TrainBisect 0.3.0 integrates training observation, adaptive anomaly detection, integrity-checked checkpoints, deterministic replay and verified fault-step localization into a usable Python and dashboard workflow. Its strongest empirical outcomes are the matched increase from 60 to 72 detected planned episodes, complete exact replay in the designated 80-case CPU and GPU sets, preserved measured model-state parity and a retained auditable benchmark record.

The project also demonstrates the cost of trustworthy instrumentation: checkpoint capture, host synchronization, replay verification and detailed diagnosis consume time and storage. Balanced substantially reduced the frozen baseline's runtime while leaving GPU overhead and warning rates above target. Presenting those outcomes alongside supported-state constraints makes the result useful for academic evaluation and engineering interviews: the system provides reproducible debugging evidence with explicit limits and preserves a path for further study.

# 18. References

[R1] TrainBisect source and Git history. https://github.com/sriraj2531/TrainBisect . Release base `d8bb4c0`; benchmark candidate `eb3110f`; baseline `4926e31`. Source paths in this report resolve within that repository.

[R2] TrainBisect, Final optimization report. [Repository report](final_optimization_report.md). Associated matched timing, detection and replay tables: `docs/results/final/{cpu,gpu}/full/`.

[R3] TrainBisect, GPU verification and evidence. [Audit guide](results/final/gpu/README.md), `verification.json`, `checksums.json`, `source_manifest.json`, `full/manifest.json`, `full/summary.json`, `full/raw.jsonl.gz` and `correctness.xml`.

[R4] TrainBisect, CPU benchmark evidence. [Reproduction guide](results/final/cpu/README.md), `full/environment.json`, `full/manifest.json`, `full/summary.json`, `full/raw.jsonl.gz`, `component_profile.json`, `day13_baseline.json` and `day13_misses.csv`.

[R5] TrainBisect, [Monitoring modes](monitoring_modes.md) and [Runtime architecture](runtime_architecture.md). Implementation: `adaptive.py`, `adaptive_detection.py`, `anomaly_detector.py`, `monitor.py`, `monitoring.py` and preset configuration in the core package.

[R6] TrainBisect, [Checkpoint management](checkpointing.md). Implementation: `checkpoint.py`, `training_state.py`, `replay.py`, `replay_strategy.py`, `bisect.py` and `debugger.py`.

[R7] TrainBisect, [Python and HTTP API reference](api_reference.md). Backend sources in `backend/`; dashboard components and tests in `frontend/src/`.

[R8] TrainBisect, [V6/V7 detection](detection_v6_v7.md), [Task contracts](contracts.md) and [Runtime measurement](runtime_optimization.md). Historical configurations are compatibility interfaces rather than a new release recommendation.

[R9] TrainBisect, [Release validation](release_validation.md), historical review and current release addendum. New checks must be read separately from the archived GPU campaign.

[R10] TensorFlow, Get started with TensorBoard. https://www.tensorflow.org/tensorboard/get_started . Accessed 17 December 2026.

[R11] PyTorch, Automatic differentiation package: debugging and anomaly detection. https://docs.pytorch.org/docs/stable/autograd.html . Accessed 17 December 2026.

[R12] Xiaoyu Zhang, Juan Zhai, Shiqing Ma and Chao Shen. AUTOTRAINER: An Automatic DNN Training Problem Detection and Repair System. ICSE 2021. DOI: 10.1109/ICSE43902.2021.00043. [Original paper](https://people.cs.rutgers.edu/~jz798/papers/icse21.pdf).

[R13] PyTorch, Reproducibility. https://docs.pytorch.org/docs/2.15/notes/randomness.html . Accessed 17 December 2026.

[R14] Open Source Initiative, The MIT License. https://opensource.org/license/mit . SPDX identifier MIT. The repository's LICENSE contains the release terms; upstream dependency terms are recorded separately in THIRD_PARTY_NOTICES.md.

[R15] Python Packaging Authority, Trusted Publishers: adding a publisher. https://docs.pypi.org/trusted-publishers/adding-a-publisher/ . Publication workflow uses GitHub Actions OIDC and the maintained PyPA publish action: https://github.com/pypa/gh-action-pypi-publish . Accessed 17 December 2026.
