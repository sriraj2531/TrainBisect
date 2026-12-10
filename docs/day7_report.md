# TrainBisect Day 7 report

## Scope and baseline

Work started at `31cccb5` on `feature/detection` and fast-forwarded to `9028b5f`. That main commit includes the existing FastAPI backend and React dashboard. Before implementation, the synced suite passed **476 tests** after installing Starlette's test-client dependency. V1, V2, and V3 are implemented and available for comparison. The synced tree and its tracked reports contained no V4 implementation or results, and no CNN example.

The prior V3 benchmark recorded 49 detections from 70 executed injections, 100% precision, 70.0% recall, 0.824 F1, and zero stops on ten clean runs. The miss audit used its per-run records and local event logs. It found nine label, six Gaussian, and six combined faults. Fifteen misses occurred on MNIST and six on the synthetic digits, all with the same MLP. There were six mild, eight moderate, and seven severe misses. At injection, two misses had a per-sample loss warning with only one confident disagreement, four had an isolated adaptive gradient warning, and fifteen had no detector report at that step. Bulk input statistics and model confidence left important gaps. [Prior V3 results](results/detection_hybrid.json)

## V5 and diagnostic evidence

V5 preserves the V3 rules and adds two opt-in data contracts.

- **Stable targets.** Compare the observed class target for sample ID $i$ with the previous accepted target for that ID. A difference produces a label-change event after the configured minimum visits. The bounded cache is checkpointed and excludes stopping observations. Use this only when sample IDs and class targets are stable. It can flag the first clean revisit if the first observed label was already corrupted.
- **Spatial roughness.** For an image $x$, compute $r(x) = (\operatorname{mean}|\Delta_x x| + \operatorname{mean}|\Delta_y x|) / (2\max(\operatorname{RMS}(x), \epsilon))$. This catches texture changes that preserve global intensity statistics. Compare $r$ with a robust reference $m + k\max(1.4826\,\operatorname{MAD}, f|m|, \epsilon)$, using batch peers or the rolling median when the whole batch shifts. The absolute ratio and minimum affected-row gates reduce one-sample false positives. The statistic assumes spatial input axes.

Reports retain affected layers, batches, sample IDs, losses, gradients, and counterfactuals. The additive `investigation` object distinguishes the detected step from the verified onset of the first stopping anomaly. Cause labels describe qualitative evidence. A disappearance in a removal replay strengthens the evidence for investigation, and recommended actions do not change the training run.

## Experimental methodology

Use the committed V1–V3 configurations to compare equivalent models and settings. Calibrate V5 on fresh seeds 13 and 47 using 48 runs and three roughness candidates. The conservative candidate won with 12 correct stops and zero false stops. Freeze that setting and run 320 data-fault cases across fresh seeds 3, 17, 29, 67, and 97, including 40 synthetic and 40 real-MNIST runs per available mode. The MLP used 192 samples, batches of 16, three epochs, and checkpoints every eight steps. The scenario plan determines early, middle, and late injection steps and severity. Ground truth remains separate from detector inputs.

The training-dynamics benchmark adds 72 CPU runs on the same MLP family. It uses two separate seeds, a step-ten injection, and a three-step matching window. It covers exploding and vanishing gradients, a learning-rate spike, loss spikes, a held training plateau, gradual degradation, and non-finite weights and activations. These synthetic schedules exercise the mechanism and do not establish performance on naturally failing workloads.

The data-fault event metric matches a stopping alert to an executed injection within two steps. Step confusion counts require the same step. Alerts before a planned injection are false positives, and the unexecuted injections are excluded. Top-K and family accuracy are conditional on a matched, verified diagnosis. End-to-end accuracy includes all executed faults. A strict subtype score requires recorded evidence specific to every constituent. Abnormal texture supports an input-quality hypothesis while leaving the exact noise distribution uncertain.

## Results and limits

V5 detected **62 of 64 executed data faults**, compared with 47 of 64 in V3. On the same 59 injections reached by all modes, V5 detected 57 and V3 detected 44. V5 event precision was **86.1%**, recall **96.9%**, and F1 **0.912**. Recall and F1 met the stated targets, while precision and clean-stop targets did not. V5 repeated two inherited MNIST clean false stops from the V3 bulk input rule. In the full matrix, eight unmatched stops came from that rule and two came from a changed label observed on clean revisit after the matching window. Evaluation thresholds were frozen before these results.

All 62 matched V5 diagnoses verified a one-step window, identified the broad family, and ranked an affected sample first. Strict-subtype evidence was present in 43 diagnosed cases, and mean diagnosis time was 0.4412 s. V2, V3, and V5 stopped both learning-rate spike fixtures one step after injection and raised informational warnings for vanishing gradients and stagnation. The degradation ramp stopped five steps after its scheduled start, outside the three-step benchmark window.

Median monitored training time for 72 updates was 0.3919 s in V5, **7.9% above V1** and **2.4% above V3** in the same CPU benchmark. A checkpoint interval of ten reduced replay from 73 to 22 steps in the separate replay fixture. Excessively sparse checkpoints increased replay work. Memory was not reliably measured. See the [benchmark tables](results/day7_benchmark.md) and [measured JSON](results/day7_benchmark.json).

Keep V5 opt-in. Validate the inherited bulk-input rule against more clean MNIST seeds, and improve how the target cache separates the earliest observed label from a verified label. The benchmark is limited to one MLP family and small subsets. No Kaggle or GPU run is needed to reproduce it.

## Reproduction

Use fresh output directories. Prepare the local MNIST files with the README's download command, or pass `--datasets synthetic` to both Day 7 study phases.

```powershell
.\venv\Scripts\python.exe -m pytest -q --tb=short
.\venv\Scripts\python.exe -m experiments.day7_study calibrate --output runs/my-day7-calibration
.\venv\Scripts\python.exe -m experiments.day7_study evaluate --frozen runs/my-day7-calibration/calibration.json --output runs/my-day7-eval
.\venv\Scripts\python.exe -m experiments.training_dynamics --frozen runs/my-day7-calibration/calibration.json --output runs/my-day7-dynamics
.\venv\Scripts\python.exe -m experiments.benchmark_detection --frozen runs/my-day7-calibration/calibration.json --output runs/my-day7-monitoring.json
.\venv\Scripts\python.exe -m examples.benchmark_replay
```

The API adds loss, gradient, ranked-sample, and benchmark views. Existing frontend routes and payloads remain usable. Digit-run bisection uses the saved batch plan, supported adapter and original stopping policy. See the [API reference](api_reference.md).

The final Python suite passed **487 tests in 28.20 seconds**, including 11 new cases, with zero failures or skips. The React dashboard passed the production build and lint. The build reported an existing large-bundle warning, and FastAPI emitted an OpenTelemetry deprecation warning.
