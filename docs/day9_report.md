# TrainBisect Day 9 scientific evaluation

Phase 1 evaluates TrainBisect on CPU and prepares a pinned notebook for the user to run on Kaggle.
Phase 2 requires the executed notebook and its real GPU results. The Day 7 held-out experiment and
Day 8 integration checks remain historical references. [Day 7 report](day7_report.md) · [Day 8 report](day8_report.md)

## Repository and protocol

Work started on feature/detection at ecfa78f and fast-forwarded to main at bf047a9, the Day 8 merge.
The synchronized baseline had 497 passing Python tests and 237 passing frontend tests. The held-out
protocol was committed before final measurement. The CPU measurements use source revision
8ddd14bfa32f1fb285e67c35874d74774ab92348. The GPU notebook pins af078425b31dedad0c3287d091ed4fefaadc5050,
which adjusts plot layout while retaining the same benchmark code and protocol. [Frozen configuration](../experiments/day9_protocol.json)

| Design element | Standard CPU campaign |
| --- | --- |
| Architectures | Existing 784–128–64–10 MLP (109,386 parameters) and two-layer strided CNN (9,098) |
| Data | Deterministic 64-item subsets of cached MNIST training images, original sample IDs, scaling to [0, 1] |
| Independent seeds | 107, 131, 173, 211, 257 |
| Paired input | Same initial weights, optimizer, batch order, batch size, fault step and dose for all detectors |
| Training | 26 scheduled attempts, SGD at 0.08 with momentum 0.8, batch sizes 8 and 16 |
| Fault design | Thirteen categories, 18 category-dose variants, onset at one of steps 12, 14, 16, 19 or 21 |
| Healthy controls | Normal shuffled minibatches and a scheduled halving of the learning rate |
| Checkpoint and policy | Every six completed steps, a 256-attempt replay budget, error and critical signals stop by default |
| Comparison | V1, V2, V3 and V5. V4 has no implementation in the repository |

The dataset root was read locally without a download. Subsets use unaugmented images and the
training split throughout. These small training runs test debug signals and replay, with no held-out
classification accuracy claim. The GPU plan adds a grayscale 28 × 28 ResNet-18 and independent GPU
seeds 281, 307, and 359. Standard mode limits ResNet-18 to six fault families. Extended mode uses two
additional seeds and the full ResNet-18 matrix.

## Ground truth and metrics

Fault scheduling is implemented separately from the detector. The evaluator records planned and
executed steps, duration, dose, affected IDs and layers, learning-rate changes, and independently
measured symptoms. The monitor sees inputs and ordinary observations with an opaque run ID. It
receives no evaluator annotations. A detector-free perturbed reference is paired with an independent
healthy reference from the same initialization. The symptom oracle uses finite checks, domain or ID
violations, and predeclared relative and absolute changes from the healthy reference. The
non-reproducible trial intentionally omits the injected event from replay.

- **Stopping metrics.** One positive target requires an executed fault, an independently observed
  symptom, and a stop-eligible expectation. The first stop matches from the first symptom through
  three later steps, bounded by the run length. An off-window stop contributes one false positive and
  misses an otherwise eligible fault. Early stops can prevent injection. These runs are recorded
  explicitly. Specificity uses healthy controls and fully attempted scenarios without a stop target.
  Clean false-stop rates use healthy runs alone. Precision, recall, F1 and other undefined ratios remain
  empty. Confidence intervals are descriptive Wilson intervals on pooled counts. Paired scenarios
  within a seed are correlated, so the intervals are not a test of cross-detector significance.
- **Warning metrics.** Duplicate warning rows and adjacent warning steps are coalesced. At most one
  warning episode matches each warning-eligible fault near its symptom. A diagnostic may emit useful
  warnings on a stop-target trial without increasing primary stopping recall.
- **Localization.** Measure reproducibility against the live stop and absolute error against the
  independent symptom on matched verified trials. A changed optimizer setting can precede the
  measurable symptom. Causal steps remain unset when the report lacks evidence. The replay step
  budget bounds work. Wall-clock timeout rate remains undefined without a time limit.
- **Diagnosis.** Acceptable causal categories are predeclared. Data corruption, stable-target changes,
  gradient and activation evidence, and a recorded learning-rate change each have separate targets.
  Numerical and deliberately scaled-loss fixtures with no strict causal match contribute to the
  unsupported-target count. A generic symptom does not satisfy a strict causal category. Top-1
  conditional accuracy charges abstentions against detected known-category cases. End-to-end
  success charges missed cases as well. The system emits one category, so Top-3 is undefined.
- **Rankings.** Compute Hit@1/3/5, precision@K, recall@K, and mean reciprocal rank for trials with
  faulty IDs and a matched ranking. Coverage uses all executed ID-labelled cases. Layer hits require
  an overlap with independently recorded affected parameter layers. Suspicion scores express rank.
- **Confidence.** The report labels its evidentiary strength qualitatively. A stronger counterfactual
  is scoped to the reproduced batch, and possible causes still require review.

## Replay and performance comparisons

The replay efficiency control injects a known non-finite loss into healthy runs of 18 and 36 scheduled
steps at two relative positions. All search methods share the same prefix predicate and checkpoint set.
Sequential replay scans once from checkpoint zero. Bisection queries arbitrary prefixes, and the
verified variant also scans from zero to check the boundary. Actual forward/backward attempts and
checkpoint restores explain cost more directly than the number of binary queries alone.

Timed healthy runs compare bare PyTorch, monitoring only, and TrainBisect with V3 or V5 under
equivalent initialization and batches. Each timed run follows a separate four-step warm-up. Three
repetitions rotate mode order. Model creation and device batch transfer happen outside the main
timer. Session setup, checkpoint saves, and log writes are included in elapsed time. Detection
and checkpointing are measured even if a detector would have stopped. The primary campaign retains
each detector's actual stopping behavior. CUDA timing uses synchronization around timed
boundaries. CPU RSS is sampled at boundaries and includes the process and allocator. It is not a
system-wide or per-operation peak. GPU allocated and peak memory come from the PyTorch allocator.

The framework fixes Windows resume behavior by appending and synchronizing each result record.
An incomplete trailing line can be recovered on resume. The notebook smoke also caught a run
identity mismatch in the replay control. The final benchmark used the corrected pinned revision.

## Results and reproduction

[CPU results and provisional recommendation](results/day9_cpu_benchmark.md) · [Structured CPU summary](results/day9_cpu_benchmark.json)

Final regression runs passed 509 Python tests and 237 frontend tests, with zero failures or skips.
Frontend lint and the production build passed. The Day 7 study CLI loaded successfully, and the
Day 8 detector, replay, and API regressions ran in the Python suite. Its 16-case CPU integration
runner also passed independently. Pytest reported one dependency deprecation warning from FastAPI's
OpenTelemetry import.

The notebook passed nbformat validation and executed all 12 code cells in the CPU smoke mode
from the real pinned ZIP. The smoke verified 18 detection runs, 12 timing repetitions, and nine
replay comparisons spanning MLP, CNN, and the ResNet-18 adaptation. It produced a checksummed
CPU ZIP whose metrics were independently recomputed. Default CUDA mode rejected the CPU host.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-day9.txt
.\venv\Scripts\python.exe -m experiments.day9_benchmark --mode standard --data data --output runs/day9-cpu-evaluation
.\venv\Scripts\python.exe -m experiments.day9_performance --data data --output runs/day9-cpu-evaluation
.\venv\Scripts\python.exe -m experiments.day9_results runs/day9-cpu-evaluation runs/day9-cpu-evaluation.zip
.\venv\Scripts\python.exe -m pytest -q --tb=short
```

Run the measurement commands from the pinned benchmark source with a fresh output directory.
Optional plots and notebook validation dependencies are in requirements-day9.txt.
[Kaggle setup, local smoke checks, and return paths](day9_kaggle_instructions.md)

## Scope and Phase 2

The CPU results establish behavior on two small MNIST architectures under this protocol. Evidence
from broader workloads, CUDA nondeterminism, Kaggle memory limits, and ResNet-18 GPU performance
remains pending. The default remains V3. No automatic correction was added. Phase 2 will verify the
returned archive, reconcile its independently recomputed metrics with these CPU results, and finish
the final detector recommendation.
