# TrainBisect Day 5 and Day 6 completion report

Verified on December 9, 2026, using Windows PowerShell, Python 3.13, and PyTorch 2.15.0+cpu.

## 1. Git synchronization

| Item | Outcome |
| --- | --- |
| Initial branch | `feature/detection` at `b2164c7`, clean |
| Main synchronization | Fast-forwarded to Member 2's `c3fbcfd` before implementation and rechecked origin before integration |
| Merge conflicts and resolution | No conflicts |
| Feature push | Verified both implementation commits on `origin/feature/detection` before merging |
| Main merge and push | Verified merge `3d9cacf` on `origin/main` after the main test and demo runs |
| Day 5 implementation | `2939967` |
| Day 6 implementation | `34f10a1` |
| Final branch target | `feature/detection`, synchronized with published `main` |

GitHub reported that `main` was unprotected. The implementation was published as a tested merge using the repository's direct merge workflow. This report is a subsequent documentation commit.

## 2. Day 5 completion

| Task | Status | Files | Verification and outcome |
| --- | --- | --- | --- |
| Root cause analysis | Completed | `trainbisect/root_cause.py`, `anomaly_detector.py`, `report.py` | Existing per-sample losses, norms, and rankings were retained. Tests verified a loss plateau, non-finite loss and gradients, high-loss samples, and evidence categories. Diagnosis describes sample or optimization hypotheses. |
| CPU MNIST MLP | Completed | `examples/mnist_mlp.py` | The 784 → 128 → 64 → 10 ReLU model uses Adam and cross-entropy. A real subset and the offline fixture trained successfully. |
| Workflow integration | Completed | `trainbisect/trainer.py`, `replay.py`, `debugger.py`, `counterfactual.py` | Metrics record epochs, global steps, sample IDs, and gradient norms. Checkpoint references resolve to the run configuration and batch plan. A test verified replay, bisection, and sample removal in epoch two. |
| Clean baseline and reproducibility | Completed | `tests/test_mnist_mlp.py` | Repeated runs matched the loss trace in the integration test. The offline baseline completed 36 steps, loss 2.2670 to 0.3597, with nine informational warnings and zero stopping alerts. The 128-image MNIST baseline completed 16 steps, loss 2.3340 to 1.8684, with ten informational warnings and zero stopping alerts. |
| Tests, docs, and separate commit | Completed | `tests/test_mnist_mlp.py`, `README.md` | Six new Day 5 test cases passed. Full Day 5 suite passed all 339 tests before commit `2939967`. |

## 3. Day 6 completion

| Task | Status | Files | Verification and outcome |
| --- | --- | --- | --- |
| Incorrect labels | Completed | `experiments/data_faults.py`, `tests/test_fault_evaluation.py` | Verified deterministic count and fraction handling, distinct replacement labels, stable IDs, both label values recorded, and preserved source tensors. |
| Image corruption and multiple faults | Completed | `experiments/data_faults.py` | Verified Gaussian, blank, out-of-range pixels, composed faults, and NaN pixel injection. The NaN experiment adapts the existing numerical fault to integer class targets. |
| End-to-end experimental validation | Completed | `experiments/run_fault_evaluation.py`, `docs/results/` | All seven synthetic scenarios were measured. Abnormal pixels and NaN triggered verified localization. Four other faults missed the stopping policy. An additional MNIST false positive and an actual MNIST NaN detection were recorded. |
| Transient faults | Completed | `trainbisect/replay.py`, `trainbisect/debugger.py`, `tests/test_fault_evaluation.py` | Training and replay share the failure policy. The latched prefix predicate handles a one-batch alert. Replay from checkpoint zero checks bisection and suppresses unverified boundaries. |
| CNN, learning-rate-spike, and backend runtime checks | Blocked by missing merged dependencies | Merged source tree reviewed | The latest merged changes provide replay benchmarking. The source tree has no CNN example, learning-rate-spike injector, or running backend. The strict JSON report interface was tested directly. |
| Evaluation, tests, docs, and separate commit | Completed | `experiments/fault_evaluation.py`, `tests/test_fault_evaluation.py`, `pytest.ini`, `README.md`, `docs/results/` | Step counts, incident latency, localization accuracy and error, time, and ranking metrics were measured. Fifteen new Day 6 tests passed. Full feature and merged main suites each passed all 354 tests. |

## 4. Significant files

| File | Purpose |
| --- | --- |
| [examples/mnist_mlp.py](../examples/mnist_mlp.py) | CPU MLP, datasets, deterministic batches, run artifacts and CLI |
| [experiments/data_faults.py](../experiments/data_faults.py) | Seeded batch-only faults and separate ground truth |
| [experiments/fault_evaluation.py](../experiments/fault_evaluation.py) | Detection, localization, timing, and ranking measurements |
| [experiments/run_fault_evaluation.py](../experiments/run_fault_evaluation.py) | Scenario runner and JSON and Markdown output |
| [trainbisect/anomaly_detector.py](../trainbisect/anomaly_detector.py) | Optional plateau detection and checkpointed state |
| [trainbisect/trainer.py](../trainbisect/trainer.py) | Event logging, failure-policy integration, and diagnosis timing |
| [trainbisect/replay.py](../trainbisect/replay.py) | Epoch metadata and shared stopping policy |
| [trainbisect/debugger.py](../trainbisect/debugger.py) and [counterfactual.py](../trainbisect/counterfactual.py) | Apply the same policy during investigation and sample removal |
| [trainbisect/root_cause.py](../trainbisect/root_cause.py) and [report.py](../trainbisect/report.py) | Evidence categories and cautious scoring of contaminated gradients |
| [tests/test_mnist_mlp.py](../tests/test_mnist_mlp.py) and [tests/test_fault_evaluation.py](../tests/test_fault_evaluation.py) | Unit and integration coverage |
| [pytest.ini](../pytest.ini) | Test discovery limited to `tests/`, excluding local datasets and run outputs |
| [README.md](../README.md) and [results](results/day6_cpu_evaluation.md) | Usage, scoring definitions, and measured output |
| [day6_cpu_evaluation.json](results/day6_cpu_evaluation.json) | Machine-readable results and injected sample IDs |

## 5. Test results and commands

| Stage | Passed | Failed | Skipped | Seconds |
| --- | ---: | ---: | ---: | ---: |
| Synchronized baseline | 333 | 0 | 0 | 33.26 |
| Day 5 | 339 | 0 | 0 | 21.17 |
| Full feature branch | 354 | 0 | 0 | 19.85 |
| Merged `main` | 354 | 0 | 0 | 21.18 |

Twenty-one new test cases were added. On Windows, root discovery encountered an inaccessible local run directory after a demonstration. The pytest configuration now scopes discovery to `tests/`. The full suite then passed with no unresolved errors.

```powershell
.\venv\Scripts\python.exe -m pytest -q --tb=short
.\venv\Scripts\python.exe -m pytest -v --tb=short
.\venv\Scripts\python.exe -m examples.mnist_mlp --dataset synthetic
.\venv\Scripts\python.exe -m examples.mnist_mlp --dataset mnist --download --samples 128 --batch-size 16 --epochs 2
.\venv\Scripts\python.exe -m experiments.run_fault_evaluation --scenario all --output runs/day6-cpu-final
.\venv\Scripts\python.exe -m experiments.run_fault_evaluation --scenario nan --dataset mnist --samples 128 --batch-size 16 --epochs 2 --step 12 --count 1 --output runs/day6-mnist12-final
.\venv\Scripts\python.exe -m experiments.run_fault_evaluation --scenario nan --dataset mnist --samples 128 --batch-size 16 --epochs 2 --step 8 --count 1 --output runs/day6-mnist8-final
.\venv\Scripts\python.exe -m examples.mnist_mlp --dataset synthetic --samples 192 --batch-size 16 --epochs 3 --seed 42 --output runs/day56-main-clean
.\venv\Scripts\python.exe -m experiments.run_fault_evaluation --scenario abnormal --output runs/day56-main-abnormal
```

Use fresh output directories for repeated experiment commands.

## 6. Experimental results

Every run used the CPU MLP 784 → 128 → 64 → 10. Pass for an injected case means a verified window covered the injection and the top three included an affected ID. Pass for the clean case means training finished without a stopping alert.

| Experiment | Injected fault | Actual step | Detected step | Verified window | Identified IDs | Diagnosis seconds | Result |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| Synthetic clean | None | None | Not Measured | Not Measured | Not Measured | Not Measured | Pass |
| Synthetic labels | Replacement labels | 30 | Not Measured | Not Measured | Not Measured | Not Measured | Fail |
| Synthetic Gaussian | Gaussian noise | 30 | Not Measured | Not Measured | Not Measured | Not Measured | Fail |
| Synthetic blank | Blank images | 30 | Not Measured | Not Measured | Not Measured | Not Measured | Fail |
| Synthetic abnormal | Out-of-range pixels | 30 | 30 | (29, 30] | 39, 119, 120, 166 | 0.4892 | Pass |
| Synthetic multiple | Replacement labels and Gaussian noise | 30 | Not Measured | Not Measured | Not Measured | Not Measured | Fail |
| Synthetic NaN | NaN pixel | 30 | 30 | (29, 30] | 119 | 0.3516 | Pass |
| MNIST NaN planned at 12 | None, run stopped early | None | 10 | (9, 10] | Not Measured | 0.2529 | Fail |
| MNIST NaN at 8 | NaN pixel | 8 | 8 | (7, 8] | 57670 | 0.5521 | Pass |

The abnormal-pixel diagnosis contained both loss-spike and exploding-gradient evidence. Removing sample 120 or 166 individually improved the diagnosis metrics while a stopping anomaly persisted. Removing the affected NaN sample cleared the stopping reports in each NaN diagnosis. The early MNIST alert was a reproducible exploding-gradient warning before the scheduled injection.

## 7. Evaluation metrics

| Synthetic matrix policy | TP | FP | TN | FN | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stopping alerts | 2 | 0 | 234 | 4 | 1.0000 | 0.3333 | 0.5000 |
| All alerts | 4 | 63 | 171 | 2 | 0.0597 | 0.6667 | 0.1096 |

Both matched stopping alerts had zero-step latency and localization error and a one-step window. Mean diagnosis time was 0.4204 seconds. Conditional mean sample precision, sample recall, and top-three hit rate were each 1.00 across the two verified synthetic diagnoses. The four missed stopping detections yielded no sample ranking. The separate MNIST trials are shown individually above.

## 8. Current capabilities

TrainBisect can train the CPU MLP on MNIST or a deterministic fixture, collect epoch-aware metrics, log anomaly reports, and use checkpoint replay and bisection to verify a failing step. It can score samples and layers, compare leave-one-out replays, and export strict JSON diagnostics with separate evaluation ground truth. Detection sensitivity varies by fault and model.

## 9. GPU requirements

All implemented functionality, the full test suite, the synthetic experiment matrix, and the real-MNIST subsets were run on CPU. Kaggle GPU execution is unnecessary for these workloads.

## 10. Remaining issues and Day 7 preparation

- Calibrate warning thresholds on representative clean runs and additional fault seeds. The evaluated policy missed subtle data faults and stopped early once on real MNIST.
- Run cross-architecture and learning-rate-spike checks when Member 2's corresponding components are available. Verify API consumption against the backend once it is present.
- Continue interpreting sample rankings and removals as evidence. Batch interactions can change gradients, and a high loss alone does not establish label or image corruption.

## 11. Final verdict

Day 5 is complete. Day 6 implementation and the available CPU evaluation are complete, with conditional CNN, learning-rate-spike, and backend runtime checks pending their dependencies. All 354 tests passed. The Day 5 and Day 6 commits were pushed and verified on merged main. The integration is ready for Day 7 work, with detector calibration and the pending compatibility checks carried forward.
