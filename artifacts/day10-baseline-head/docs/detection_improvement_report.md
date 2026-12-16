# TrainBisect detection improvement report

## Repository and baseline

The work started on `feature/detection` at `6c4a3eb`. Local and remote main already matched after fetching. Before any implementation changes, the full suite passed **354 tests in 25.44 seconds**. The legacy synthetic suite reproduced **2 TP, 0 FP, 234 TN, and 4 FN**. Its clean case completed 36 steps with nine informational warnings and zero stops. Mean diagnosis time was 0.5309 seconds, and the complete command took 9.8814 seconds including startup, artifact writes, and diagnosis. The legacy MNIST probe stopped at step 10 before the planned step-12 NaN. The original results and the larger V1 comparison are stored in [detection_baseline.json](results/detection_baseline.json).

## Implementation

- **V1** preserves the original detector and reports. Existing callers still get V1 by default, and old checkpoints load in V1. The V1 experiment retains the historical promotion of loss-spike and exploding-gradient warnings.
- **V2** uses prior-only rolling mean/standard deviation and Z-score, median/MAD and modified Z-score, or an EMA-centered reference. It measures short and long EMA trends, global gradient norm, prominent layer norms, and optimizer learning-rate changes. Numerical checks and the absolute gradient cap are immediate. Relative shifts require corroboration or persistence to stop. Optional loss-plateau and existing vanishing-gradient checks remain available.
- **V3** adds vectorized input row statistics and supported per-sample losses from the existing forward pass. Input range, blanking, distribution shift, and high-confidence disagreement rules contribute scores and sample IDs. Strong data evidence can stop after one batch. Score magnitudes describe rule evidence.
- Training, replay, and counterfactuals observe the same fields and use the same stopping policy. Checkpoints retain the adaptive configuration, windows, EMAs, rate reference, and persistence. Verified localization continues to use the latched prefix predicate plus replay from checkpoint zero. Confirmed stopping observations are kept outside adaptive reference windows.
- The trainer streams metrics to JSONL and replay keeps only the active observation. Detailed per-sample gradients remain part of diagnosis. V3 supports real dense tensors with a sample axis, standard hard-target cross-entropy, and matching-shape MSE. Unsupported observations fall back to aggregate metrics. Explicit post-preprocessing bounds let generic callers decide whether a near-zero row or outside-range value violates their contract.

## Study design and calibration

The calibration study used seeds **7 and 53** for both datasets and ran **160 cases**. It compared rolling robust, rolling Z-score, and EMA references, three hybrid thresholds, and input-only and sample-only ablations. The adaptive candidates tied at 2 TP, 0 FP and 14 FN, so the declared tie order selected robust. The selected hybrid configuration recorded 12 TP, 0 FP and 4 FN. The input-only and sample-only ablations had 10 and 4 true positives, respectively. Selection preferred precision at or above 95%, then F1, fewer false positives, and recall. [Frozen settings and candidate results](results/detection_calibration.json)

Held-out seeds **11, 23, 37, 59, and 83** were evaluated after freezing the configuration. Each mode ran 80 cases, split evenly between synthetic digits and MNIST. Runs used 192 samples, batch size 16, three epochs, Adam at 0.001, and checkpoint interval eight. Within each seed and dataset, modes shared initialization, data samples, order, severity, and injection step. The fault seed was 10000 plus the training seed. Injection slots included steps 9, 18, 25, 30, and 34, with mild, moderate, and severe faults and separate single-pixel NaN and Inf cases. MNIST subsets are independent seeded draws from the same training split and can share images. Fault metadata is reconstructed for evaluation after the monitored run.

Step metrics count one alert per attempt and use exact-step matching. Event metrics match an executed injection to the first unused alert within two steps. Unexecuted injections are excluded from executed-fault denominators, and early stops remain false positives. Warning, critical, combined, and stopping results are stored separately. Fault-family accuracy requires a verified matched diagnosis and agreement with a broad evidence family. The combined fault accepts evidence for either constituent. Top-K accuracy checks whether an affected ID is among the first K positive-score ranks. End-to-end success requires an injection inside the verified window and a top-three hit. Conditional metrics use verified matched diagnoses. Overall metrics include all executed injections. Diagnosis time covers bisection, verification, sample analysis, and counterfactuals.

## Held-out results

V3 reached **100% stopping precision, 70.0% recall, and 0.824 F1**. On the 47 injections reached by all three modes, V3 recall was **72.3%**, compared with **42.6%** for V1 and **36.2%** for V2. V1 had 23 unreached injections and 31 false stops across the full matrix, including four clean runs. V2 and V3 reached all injections and each completed all ten clean runs. V3 diagnosed all blank, abnormal-pixel, NaN, and Inf cases and improved on label, Gaussian, and combined faults. The V3 recall was 82.9% on synthetic data and 57.1% on MNIST. [Counts, fault and severity tables, and timing](results/detection_comparison.md)

All 49 V3 matched diagnoses verified a one-step window with zero observed latency and localization error. All also matched the broad fault family and put an affected ID first. Across every executed fault, V3's end-to-end success rate was 70.0%. The known MNIST false stop reproduced at step 10 with V1. V2 and V3 each reached the step-12 NaN and verified (11, 12]. This seed-42 probe is separate from the held-out results.

## Runtime and engineering targets

The benchmark used one CPU thread, seven repetitions, 12 warm-up steps, and 72 timed updates. Median loop times were 0.0734 s unmonitored, 0.2830 s in V1, 0.2644 s in V2, and 0.3358 s in V3. All modes followed the same clean training trajectory. V2 was 6.6% faster than V1, while V3 added **18.6%** over V1. V3 mean and median diagnosis times in the held-out matrix were 0.3181 s and 0.3242 s. Peak memory was not measured. Dataset loading, checkpoint and JSON IO, and diagnosis were excluded from the isolated monitoring benchmark.

V3 met the precision target on this sample and eliminated observed premature clean stops. It missed the recall, F1, and incremental-overhead targets. Early models offer weak evidence of label errors. Mild Gaussian corruption and mixed faults can overlap normal within-batch input statistics, particularly on MNIST. The study covers one MLP architecture. The synchronized repository has no CNN example or replayable scheduled learning-rate or gradient-only injection fixture. Learning-rate and hard gradient handling are covered by unit tests, and abnormal pixels exercised gradient-related failures in the matrix.

V3 is the strongest measured mode for opt-in investigation. Keep V1 as the compatibility default while testing harder label and noise cases, collecting additional clean controls, and reducing hybrid summary overhead. The changes are prepared for review on `feature/detection`.

## Reproduction

All validation ran on CPU using the repository's Windows virtual environment. Use fresh output paths. Prepare cached MNIST through the existing Day 5 download command, or run both calibration and evaluation with `--datasets synthetic`.

```powershell
.\venv\Scripts\python.exe -m pytest -q --tb=short
.\venv\Scripts\python.exe -m pytest -v --tb=short
.\venv\Scripts\python.exe -m experiments.run_fault_evaluation --scenario all --output runs/my-legacy
.\venv\Scripts\python.exe -m experiments.detection_study calibrate --output runs/my-calibration
.\venv\Scripts\python.exe -m experiments.detection_study evaluate --frozen docs/results/detection_calibration.json --output runs/my-heldout
.\venv\Scripts\python.exe -m experiments.detection_study historical --frozen docs/results/detection_calibration.json --output runs/my-mnist-probe
.\venv\Scripts\python.exe -m experiments.benchmark_detection --frozen docs/results/detection_calibration.json --output runs/my-overhead.json
```

Final test execution passed **378 tests in 21.77 seconds**, including 24 new cases and all 354 existing cases. No tests failed or were skipped. [V1 measurements](results/detection_baseline.json) · [V2 measurements](results/detection_adaptive.json) · [V3 measurements](results/detection_hybrid.json)
