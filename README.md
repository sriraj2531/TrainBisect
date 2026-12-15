# TrainBisect

TrainBisect is a PyTorch debugging project that aims to detect training anomalies and find the first training step where a failure can be reproduced.

## Problem and objectives

A training run may end with a non-finite loss long after a weight, gradient, or activation first becomes abnormal. Aggregate loss logs rarely show which tensor changed first or which training step introduced the problem. TrainBisect aims to collect per-step metrics, report anomalies with their affected module or parameter, and combine periodic checkpoints with deterministic replay to localize the earliest reproducible failure.

## Architecture and status

### Phase 2 detection and checkpointing

V3 remains the stable default. Select `detector="v6"` for sampled rules or `detector="v7"` for periodic V3 statistics with adaptive monitoring. The public session and the dashboard expose configurable checkpoint timing, retention, replay and diagnostic intensity. See the [Phase 2 report](docs/day12_report.md) and the [CPU benchmark report](docs/final_benchmark_report.md).

```mermaid
flowchart LR
    A[PyTorch training attempt] --> B[Scalar metric collection]
    B --> C{Detector}
    C --> D[V6 numerical and sampled rules]
    C --> E[V7 rules and periodic V3 statistics]
    C --> F[V1, V2, V3, V5]
    D --> G{Warning or confirmed failure}
    E --> G
    F --> G
    G -->|Warning| H[More monitoring and closer checkpoints]
    G -->|Confirmed| I[Verified replay and on-demand diagnosis]
    A --> J[Owned CPU checkpoint snapshot]
    J --> K[Bounded writer and committed checkpoint index]
    K --> I
    B --> L[Run artifacts and dashboard]
    I --> L
```

```mermaid
flowchart LR
    Training[PyTorch training loop] --> Monitor[Training monitor]
    Monitor -->|TrainingMetrics| Detector[Anomaly detector]
    Detector -->|Stopping anomaly| Search[Fault localization]
    Training -->|Completed step| Checkpoints[Checkpoint manager]
    Checkpoints --> Replay[Deterministic replay]
    Replay -->|ReplayResult| Search
    Search -->|Verified batch| Samples[Sample and layer analysis]
    Samples --> Removal[Counterfactual replay]
    Samples --> Reports[Diagnostic report]
    Removal --> Reports
```

Day 1 introduced the shared metrics and report schemas. The Day 2 monitor collects metrics from a PyTorch training step, and the Day 3 detector reads those snapshots and returns structured anomaly reports. Day 4 combines checkpoint restoration, deterministic replay, and bisection with an investigation of the failing batch. The FastAPI backend and React dashboard display stored training runs and verified diagnoses.

The installable core uses Python, PyTorch, and NumPy. The digit experiments also use Torchvision. Pytest runs the Python tests. FastAPI and Uvicorn serve the API, and the Vite dashboard consumes it.

## TrainBisect in your PyTorch loop

From a checkout with PyTorch installed, run `python -m pip install -e .`. In the existing Windows environment, `.\venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .` installs against the packages already present.

```python
import torch
from torch import nn
from trainbisect import ReplayBatch, TrainBisect

model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

def batch_at(step):
    x = torch.tensor([[1.0], [2.0]])
    return ReplayBatch(x, 2 * x, sample_ids=[101, 102], epoch=1, batch_id=f"batch-{step}")

with TrainBisect(model, optimizer, nn.MSELoss(), run_dir="runs/my-training",
                 replay_batch=batch_at, checkpoint_interval=2) as session:
    for step in range(1, 6):
        batch = batch_at(step)
        attempt = session.step(batch.inputs, batch.targets, epoch=batch.epoch,
                               batch_id=batch.batch_id, sample_ids=batch.sample_ids)
        if attempt.should_stop:
            break

if session.report is not None:
    print(session.report.to_dict())
```

`step` records loss, parameter and activation statistics, and optional batch and sample IDs. It owns the forward, backward, and permitted optimizer update. A stopping event triggers bounded replay if a batch source or isolated factory is available. Each fresh run directory contains `config.json`, `status.json`, `metrics.jsonl`, `anomalies.jsonl`, checkpoints, and `diagnostic.json` after a stop. Non-stopping warnings can be inspected in `attempt.anomalies` and in the saved event log.

The public default is **V3**. Pass `detector="v5"` to try the experimental detector. V5 detected 62 of 64 executed held-out faults in Day 7 and stopped prematurely on two of ten clean runs. Use `DetectorConfig(mode="v3", gradient_explosion_threshold=500.0)` to set a threshold explicitly. V5 accepts `AdaptiveConfig` for dataset-specific signals such as stable target IDs. [Day 7 results](docs/day7_report.md)

### Run the local dashboard

Generate both examples from the repository root. Use fresh output directories on subsequent runs.

```powershell
.\venv\Scripts\python.exe -m examples.external_training --output runs/day8-clean
.\venv\Scripts\python.exe -m examples.external_training --output runs/day8-fault --detector v5 --fault nan
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal, start Vite and select either run at `http://localhost:5173/`.

```powershell
Set-Location frontend
npm.cmd ci --no-audit --no-fund
npm.cmd run dev
```

The dashboard displays stored runs under `runs/` by default. Set `TRAINBISECT_RUNS_DIR` before launching Uvicorn to use another parent directory. A verified window identifies the first reproduced stopping condition. The report ranks possible causes and proposes manual debugging actions. Replay requires the same ordered batches and relevant training state. The [API reference](docs/api_reference.md) specifies the Python and HTTP contracts. The [Day 8 report](docs/day8_report.md) includes verification commands, coverage, and limitations.

## Repository layout

```text
TrainBisect/
├── trainbisect/
│   ├── __init__.py
│   ├── contracts.py          # checkpoint and replay interfaces
│   ├── checkpoint.py         # checkpoint persistence
│   ├── replay.py             # deterministic checkpoint replay
│   ├── bisect.py             # failure localization
│   ├── trainer.py            # monitored training
│   ├── debugger.py           # investigation orchestration
│   ├── root_cause.py         # per-sample and layer evidence
│   ├── counterfactual.py     # sample-removal experiments
│   ├── report.py             # diagnostic report schema
│   ├── schemas.py            # training metrics and anomaly reports
│   ├── monitor.py            # training metric collection
│   └── anomaly_detector.py   # incremental anomaly detection
├── experiments/
│   ├── smoke_test.py
│   └── train_monitor_demo.py
├── examples/
│   ├── bisection_demo.py
│   ├── mnist_mlp.py
│   └── root_cause_demo.py
├── tests/
│   ├── test_checkpoint.py
│   ├── test_detector.py
│   ├── test_monitor.py
│   ├── test_schemas.py
│   └── test_smoke.py
├── requirements.txt
├── .gitignore
└── README.md
```

`backend/` contains the FastAPI service, and `frontend/` contains the React dashboard. `data/` and `runs/` are local locations for datasets and generated run output. Both are ignored by Git.

## Local setup

Clone the development branch or run the remaining commands from an existing checkout on `feature/detection`.

```sh
git clone --branch feature/detection https://github.com/sriraj2531/TrainBisect.git
cd TrainBisect
```

Use 64-bit Python 3.13, which was used to verify the Windows setup. The pinned NumPy and NetworkX releases require Python 3.12 or later. [NumPy release metadata](https://pypi.org/project/numpy/2.5.4/) · [NetworkX release metadata](https://pypi.org/project/networkx/3.7/)

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu" "torchvision==0.29.2+cpu"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
```

### Linux x86-64

The pinned PyTorch wheels require glibc 2.28 or newer.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu'
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

On Windows and Linux, the first pip command selects the two CPU wheels from the PyTorch index. The second command installs the remaining pins and resolves dependencies from PyPI. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

### macOS 14 or later on Apple Silicon

The macOS pins select the standard PyPI wheels for the same Torch and Torchvision versions. The smoke tests run on CPU. [Torch wheels](https://pypi.org/project/torch/2.15.0/#files) · [Torchvision wheels](https://pypi.org/project/torchvision/0.29.2/#files)

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

## Anomaly detection

`AnomalyDetector.detect(metrics)` reads one `TrainingMetrics` snapshot at a time. It returns every detected anomaly for that step, or an empty list when no rule triggers. Reuse the detector across a run so it can establish historical baselines. Feed it increasing step numbers and call `reset()` before reusing it for a different run.

| Report type | Severity | What triggers it |
| --- | --- | --- |
| `non_finite_loss`, `non_finite_gradient`, `non_finite_weight`, `non_finite_activation` | Critical | A scalar is NaN or infinite, or a monitor flag indicates that a tensor contained a non-finite value. |
| `loss_spike` | Warning | The loss exceeds the upper limit calculated from earlier finite losses. |
| `exploding_gradient` | Warning | A parameter's gradient L2 norm exceeds its absolute limit or its historical upper limit. The historical rule applies after warmup and when the median norm is above the vanishing cutoff. |
| `vanishing_gradient` | Warning | A gradient L2 norm is at or below its cutoff for consecutive steps. The detector reports once per streak. Missing or invalid gradients and skipped steps break the streak. |
| `suspicious_layer` | Warning | A parameter's weight norm or a layer's activation mean, standard deviation, minimum, or maximum moves outside its own historical range. Gradient and non-finite reports also identify their layer when available. |

### Rolling median and MAD

The median is the middle of the recent observations. The median absolute deviation (MAD) is the median of their distances from that middle. Compared with the mean and standard deviation, these statistics are less affected by a few extremes.

Each metric has its own window of previous valid observations. The detector calculates its limits before adding the current observation. It skips non-finite values and activation summaries whose tensors have non-finite flags. For statistical checks, it multiplies the configured sensitivity by the largest of `1.4826 × MAD`, `5% × abs(median)`, and `epsilon`. It adds that margin to the median for upper limits and subtracts it for lower limits. The two floors make constant histories and zero MAD safe while allowing small variations. During warmup, the detector can still report non-finite values and apply the absolute gradient checks.

### Configuration

Pass a `DetectorConfig` to `AnomalyDetector` to override these defaults. Gradient norms depend on model architecture, loss scaling, and optimization settings. Tune thresholds using representative healthy runs.

| Parameter | Default | Meaning |
| --- | ---: | --- |
| `window_size` | 25 | Maximum number of prior valid observations kept per metric and target. |
| `min_history` | 5 | Observations needed before a statistical check runs. |
| `loss_spike_sensitivity` | 6.0 | Margin multiplier for loss spikes. Larger values tolerate larger increases. |
| `gradient_explosion_threshold` | 1000.0 | Absolute upper bound for gradient L2 norms. |
| `gradient_explosion_sensitivity` | 8.0 | Margin multiplier for the historical gradient limit. |
| `vanishing_gradient_threshold` | `1e-8` | Inclusive lower cutoff for gradient L2 norms. |
| `vanishing_gradient_persistence` | 3 | Consecutive steps with a small gradient before a report is emitted. |
| `epsilon` | `1e-12` | Minimum scale used in the statistical margin. |
| `suspicious_layer_sensitivity` | 8.0 | Margin multiplier for weight norms and activation summaries. |

### Use with the training monitor

Collect the snapshot before the optimizer update. Keep the monitor attached around the training loop, and reuse the same detector throughout the run.

```python
import json

from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.monitor import TrainingMonitor

detector = AnomalyDetector(DetectorConfig(window_size=20))

with TrainingMonitor(model, "my-run") as monitor:
    for step, (inputs, targets) in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        monitor.start_step(step, epoch=1)
        loss = loss_fn(model(inputs), targets)
        gradients_computed = loss.isfinite().item()
        if gradients_computed:
            loss.backward()
        reports = detector.detect(monitor.collect(loss, gradients_computed=gradients_computed))
        for report in reports:
            print(json.dumps(report.to_dict(), allow_nan=False))
        if any(report.severity == "critical" for report in reports):
            break
        optimizer.step()
```

Each report uses the shared `AnomalyReport` schema. The available metric name, layer name, baseline, threshold, and explanation are in `details`. A non-finite scalar becomes JSON `null`, with its kind stored in `non_finite_values`. Tensor flags without an available scalar are described in `details.non_finite_kinds`.

### Tests and CPU demonstration

From the repository root with the project virtual environment activated, run these commands. The demonstration uses synthetic metrics and a small CPU model with built-in data.

```sh
python -m pytest -q
python -m experiments.smoke_test
```

### Current limitations

- Suspicious-layer reports point to where a statistic changed. Confirming a root cause requires further investigation.
- An abrupt schedule or input change can look anomalous. A series of finite observations, including a sustained shift, eventually becomes part of the rolling baseline.
- Gradient rules operate on per-parameter L2 norms. Frozen parameters and missing gradients are treated as unavailable. A deliberately zero gradient on a trainable parameter can trigger a warning if it persists.
- Activation checks cover the summaries exposed by the monitor. It records the last supported tensor output of a leaf module per step. Raw infinity signs may be unavailable when the monitor only exposes an infinity flag, and the sign of a norm does not reveal the sign of the individual tensor element.

## Shared interfaces

| Type | Contents |
| --- | --- |
| `TrainingMetrics` | `run_id`, global `step`, `epoch`, scalar `loss`, derived `loss_is_finite`, and mappings of parameter names and module names to their metrics. |
| `ParameterMetrics` | Weight norm, optional gradient norm, and separate NaN and infinity flags for the weight and gradient. |
| `ActivationStats` | Optional mean, standard deviation, minimum, and maximum with NaN and infinity flags. |
| `AnomalyReport` | `run_id`, `step`, an `affected_target` layer or parameter name, `anomaly_type`, `severity`, `observed_value`, and optional nested JSON diagnostics in `details`. A run-wide anomaly may use `None` for `affected_target`. |
| `DetectorState` | Existing detector `state_dict()` and `load_state_dict()` protocol used by checkpoints. |
| `ReplayAdapter` | Existing `batch_at(step)` and `before_step(step, optimizer)` hooks for supplying batches and reproducing scheduled changes. |
| `ReplayResult` | Existing replay result with `requested_step`, `last_completed_step`, `first_anomaly`, and `replayed_steps`. Its `failed` property checks whether `first_anomaly` is set. |

Use the same run ID in the metrics and reports for one training run. Monitor and detector inputs use Python floats in memory. To write reports, call `to_dict()` and serialize the result with `json.dumps(payload, allow_nan=False)`. Missing and non-finite values become JSON `null`. The `non_finite_values` map identifies the non-finite fields by JSON Pointer, for example `{"/loss": "nan"}`. Its values are `nan`, `inf`, and `-inf`, and it also covers nested diagnostics. Severity values are proposed as `warning`, `error`, and `critical`. [Proposed replay and storage contracts](https://github.com/sriraj2531/TrainBisect/blob/e4a513cf286fd4f6487a3abac4eef52f70e1df46/docs/contracts.md)

### Proposed training lifecycle

1. Attach monitoring once before training and remove its hooks when the run ends. Reserve step `0` for the initial checkpoint. Start training steps and epochs at `1`, and keep the step counter global across epochs.
2. Use one step index per optimizer update attempt. Collect activation summaries during the forward passes for that attempt. With gradient accumulation, group the microbatches under the same step index.
3. Read the loss, pre-update weights, and available gradients after backward and before `optimizer.step()` or gradient clearing. The proposed guard stops the update on a non-finite loss or gradient. If an invalid loss stops the attempt before backward, report it under that step and leave uncomputed gradients missing.
4. Record a step as completed after its optimizer update finishes. A report may therefore refer to step `n` while the last completed step is `n - 1`. A checkpoint at completed step `k` should resume with attempt `k + 1`.

## Branches and integration

| Branch | Purpose |
| --- | --- |
| `main` | Shared baseline and reviewed integrated code. Day 1 starts at `cc1cc0b`. |
| `feature/detection` | Member 1 develops training monitoring, anomaly detection, and detection tests. |
| `feature/replay` | Member 2 develops checkpoints, deterministic replay, and binary-search fault localization. |

Both members will contribute to the full-stack work. Create pull requests with `main` as the base and run the same smoke and schema tests before review. Agree on the step lifecycle before wiring the implementation together. Have replay run the same detector against the same metric timing, restore its state with the existing protocol, and use the earliest qualifying report's step as `ReplayResult.first_anomaly`.

### Decisions for Member 2 to review

- Confirm the optimizer attempt and checkpoint boundary conventions, including failed attempts, gradient accumulation, and checkpoints at step `0`.
- Confirm which report types and severity levels qualify as replay failures, and whether a failure remains recorded as replay advances.
- Confirm that `ReplayAdapter.batch_at()` supplies inputs, targets, and sample IDs in that order, and agree on which detector state is required for reproducible results.
- Agree on the `non_finite_values` map, how stored replay results carry the run ID, and the detector module name. The detection branch uses `anomaly_detector.py`.


## End-to-End Failure Localization

TrainBisect integrates deterministic CPU training replay, checkpoint restoration, numerical anomaly detection and binary search-based failure localization.

### Supported capabilities

- Model and optimizer checkpoint restoration.
- Anomaly detector state restoration.
- Python, NumPy and PyTorch CPU RNG restoration.
- Deterministic batch reconstruction.
- Early termination when a critical training anomaly occurs.
- Historical anomaly tracking.
- Replay result validation.
- Binary search-based failure localization.
- Replay workload statistics.

### Run the demonstration

```bash
python -m examples.bisection_demo
```

The demonstration trains a small PyTorch neural network and introduces a controlled non-finite loss at training step 73.

### Expected demonstration results

| Metric | Expected value |
|---|---|
| Requested training steps | 100 |
| Checkpoint interval | 10 |
| First failing step | 73 |
| Last healthy step | 72 |
| Binary search iterations | 7 |
| Replay invocations | 9 |
| Replayed training steps | 22 |

### Testing

```bash
python -m pytest -v
```

### Complexity

Failure localization requires logarithmic midpoint probes and two boundary checks. Total execution time depends on checkpoint frequency, restoration overhead and actual replay workload.

### Current scope

The demonstration supports CPU-based PyTorch training with deterministic batch reconstruction and a shared error/critical anomaly policy. GPU determinism, distributed training, arbitrary learning-rate schedulers and general-purpose training integrations require additional support.

## Day 4 root cause investigation

Call `trainbisect.trainer.train()` with a factory that creates fresh CPU training contexts and a deterministic batch adapter. Training pauses before a failed optimizer update. The debugger uses the existing replay probe and bisection engine to find where the **has a stopping anomaly occurred by this step?** predicate first becomes true. It checks the boundary by replaying once from checkpoint zero, then restores the closest checkpoint before the failing step and verifies that the original batch produces the recorded metrics and anomalies. Conflicting or non-reproducible replay is identified in `localization_status`, and the report omits an unverified boundary or sample attribution.

### Sample and layer evidence

- The analyzer runs one forward pass on a copy of the pre-failure model with the full original batch. It evaluates the loss for each prediction and target row and uses `torch.autograd.grad` to measure each row's gradient without accumulating into the training model. The original sample ID and batch row are retained.
- With at least three finite observations, the ranking compares each loss and gradient norm with its batch median. It uses the largest of scaled median absolute deviation, 10% of the absolute median, and a small epsilon. A deviation above 3.5 scales contributes to the score. Non-finite readings receive priority, the triggering anomaly increases the weight of its metric, and ties sort by sample ID and batch row. Small gradients contribute only when the batch has a meaningful reference signal.
- Layer evidence combines Day 3 gradient reports with per-sample non-finite readings and the detector's absolute gradient limit. A one-off zero does not trigger the layer vanishing rule. For a failed loss where training skipped backward, the report can include per-sample layer gradients while the batch gradient remains unavailable.

### Counterfactual replay

The analyzer tests up to three ranked suspicious rows by default. For each row it removes that occurrence from the batch, restores the same model, detector, and CPU random state, and observes the modified attempt before an optimizer update. It reports raw loss and gradient norms together with comparison values. When the loss uses sum reduction, comparison values divide by batch size. A trial can report `disappeared`, `improved`, `persisted`, `skipped`, or `unavailable`. Removing the only row is skipped.

Pass `root_cause_config=RootCauseConfig(...)` to tune the sample count, sensitivity, epsilon, or small-gradient ratio. Pass `counterfactual_config=CounterfactualConfig(...)` to tune the removal limit, set the improvement fraction (5% by default), or declare the reduction of a custom loss callable. A removal limit of zero disables counterfactual trials.

### Run the CPU demo and tests

```powershell
python -m examples.root_cause_demo
python -m pytest -v
```

The demo injects a NaN target for sample 604 at step 7. It writes `diagnostic.json`, `metrics.jsonl`, and checkpoints under a new ignored directory in `runs/`. This excerpt shows selected fields from the diagnostic report.

```json
{
  "run_id": "root-cause-demo",
  "detected_step": 7,
  "localization_status": "verified",
  "root_cause": {
    "anomaly_type": "non_finite_loss",
    "batch_id": 7,
    "suspicious_sample_ids": [604],
    "ranked_samples": [
      {"sample_id": 604, "rank": 1, "loss": null, "gradient_norm": null, "suspicion_score": 150.0}
    ],
    "counterfactual_results": [
      {"removed_sample_id": 604, "outcome": "disappeared"}
    ],
    "non_finite_values": {
      "/ranked_samples/0/loss": "nan",
      "/ranked_samples/0/gradient_norm": "nan"
    }
  }
}
```

### Investigation limits

- Scores and sample removals are evidence for follow-up. A counterfactual also changes batch size and can change batch normalization, dropout draws, loss denominators, and the influence of other samples.
- The analyzer expects tensor inputs, targets, and predictions with a leading sample dimension and a loss that can evaluate a prediction and target row. Cross-example losses do not generally decompose into standalone row losses. A corrupted row can contaminate other rows' gradients through the shared forward graph.
- Verification includes one replay from checkpoint zero. Per-sample gradients require one differentiation per row, so runtime grows with the failing batch size. Exact replay depends on recorded batches and captured CPU RNG state. Custom state or independent random generators need explicit handling.


## Replay Performance Benchmark

TrainBisect supports checkpoint-based failure localization to reduce the number of training attempts required to reproduce and locate numerical anomalies.

Run the benchmark from the project root:

```bash
python -m examples.benchmark_replay
```

The benchmark compares checkpoint intervals using a deterministic CPU training experiment with an injected numerical anomaly at step 73.

| Checkpoint interval | Checkpoints | Bisection replay steps | Sequential replay steps | Reduction |
|---:|---:|---:|---:|---:|
| 5 | 15 | 17 | 73 | 76.71% |
| 10 | 8 | 22 | 73 | 69.86% |
| 25 | 3 | 142 | 73 | -94.52% |
| 50 | 2 | 142 | 73 | -94.52% |
| 100 | 1 | 542 | 73 | -642.47% |

### Performance trade-offs

- Frequent checkpoints reduce replay computation but increase storage requirements.
- Infrequent checkpoints reduce storage requirements but may increase replay computation.
- Binary search reduces the number of probes, but does not necessarily reduce the total number of replayed training steps.
- Benchmark results include checkpoint storage, replay counts, training attempts and execution time.

The benchmark exports structured results to `runs/benchmark.json`.

These measurements cover the bisection localization component, excluding initial training, independent failure verification and root cause analysis. Execution times depend on the hardware and software environment.

## Day 5 CPU digit MLP

The digit example flattens each 28 × 28 image and feeds it through a 784 → 128 → 64 → 10 MLP with ReLU hidden layers. It uses cross-entropy loss and Adam on CPU. The default synthetic dataset is a deterministic digit-shaped fixture for checking the training pipeline. Select MNIST for real handwritten digits.

```powershell
python -m examples.mnist_mlp --dataset synthetic --samples 192 --batch-size 16 --epochs 3 --seed 42
python -m examples.mnist_mlp --dataset mnist --download --samples 128 --batch-size 16 --epochs 2
python -m pytest -q
```

Omit `--download` when the MNIST files already exist under `data/`. Use `--learning-rate`, `--checkpoint-interval`, or `--threads` to adjust the run. Each run writes its config, recorded batch plan, metrics, anomaly events, status, and checkpoints under `runs/`. A reproduced stopping anomaly also produces `diagnostic.json`. Global steps increase across epochs, and MNIST sample IDs are original dataset indices.

The default stop policy is error or critical. Callers can opt in to stopping on selected warning types. Training, replay, and sample-removal trials share that policy. An optional `--stagnation-window` reports a warning when consecutive finite losses stay nearly flat above the configured loss floor. A loss plateau can justify reviewing learning rate, gradients, and training progress.

On the offline CPU baseline, seed 42 completed all 36 steps and loss went from 2.2670 to 0.3597. There were nine layer warnings and no stopping reports. The Day 5 test suite passed 339 tests.

## Day 6 CPU fault evaluation

The fault runner uses the same MLP, ordered batches, and stopping policy across scenarios. It can replace labels with different classes, add clipped Gaussian noise, blank images, add out-of-range pixel values, or inject a NaN pixel. The combined scenario applies label replacement and Gaussian noise. The fault seed and the recorded batch order determine the selected rows, and `ground_truth.json` separately records which injections actually ran, their sample IDs, and original and replacement labels.

```powershell
python -m experiments.run_fault_evaluation --scenario all
python -m experiments.run_fault_evaluation --scenario label --step 30 --fraction 0.25 --fault-seed 73
python -m experiments.run_fault_evaluation --scenario gaussian --step 30 --count 4 --severity 0.75
python -m experiments.run_fault_evaluation --scenario nan --dataset mnist --samples 128 --batch-size 16 --epochs 2 --step 8 --count 1
python -m pytest -q
```

For image faults, severity is the Gaussian standard deviation, the fraction of pixel intensity removed for blanking, or the positive offset above the normal pixel range. Severity one makes blank images all zero. Label and NaN fault size is controlled by count or fraction. The Python adapter also accepts multiple injections scheduled at different global steps.

In the fault runner, loss spikes and exploding gradients can stop the run alongside error and critical reports. Other warnings are recorded. The prefix predicate means “a stopping alert has occurred by this step,” so a transient one-batch alert remains true at later replay targets. The debugger independently replays from checkpoint zero and withholds localization and sample attribution if the replay paths disagree.

### How results are scored

- Step counts compare actual injected steps and alert steps exactly, counting one alert per step. Reports show counts for stopping alerts and for all alerts. Precision is TP / (TP + FP), recall is TP / (TP + FN), and F1 is 2 × TP / (2 × TP + FP + FN).
- A separate incident matcher pairs each injection with the first unused stopping alert at or after it within `--max-delay`. Latency is detected step minus injection step. Localization error is the absolute difference between the verified first failing step and the matched injection, and the window width is first failing step minus last healthy step.
- Sample precision is the fraction of positive-score ranked IDs that were injected. Sample recall is the fraction of injected IDs ranked with a positive score. Top-K accuracy is the fraction of measured diagnoses with an affected ID in their first K positive-score candidates. These are conditional on a verified, matched diagnosis. Zero denominators and unavailable measurements are stored as JSON `null`.
- Diagnosis time covers localization, replay verification, sample scoring, and counterfactuals. A run that stops before an injection records the planned step separately and treats the early stop as a false positive.

The seven-run synthetic matrix produced two correct stopping alerts and four missed stopping detections. Both matched faults localized to a one-step window and ranked affected samples in the top three. The real MNIST follow-up also recorded an early stopping false positive and a successful NaN localization. See the [measured results](docs/results/day6_cpu_evaluation.md) and [JSON output](docs/results/day6_cpu_evaluation.json).

A high loss can reflect a difficult image, a label mismatch, or corrupted input. Non-finite gradients on rows with finite losses can also reflect contamination through the shared batch graph. Batch effects and threshold sensitivity limit attribution, and a successful removal is supporting evidence. The implemented workflows run on CPU.

## Adaptive and hybrid anomaly detection

| Mode | Normal-training signals | Default stopping behavior |
| --- | --- | --- |
| V1 `v1` | Existing rolling median/MAD checks for loss, gradients, weights, and activations | Existing error/critical policy. The historical fault runner also promotes its original loss-spike and exploding-gradient warnings. |
| V2 `v2` | Rolling loss and global-gradient references, short and long EMA trends, layer gradient norms, and optimizer learning-rate changes | Hard numerical checks, the absolute gradient cap, or corroborated training shifts. An isolated relative gradient warning is informational. |
| V3 `v3` | V2 plus input statistics and detached per-sample losses from the same forward pass | V2 conditions or fault-specific input and high-confidence disagreement rules. A strong single-batch data signal can stop immediately. |

`DetectorConfig` defaults to V1 for existing callers. Pass `mode="v2"` or `mode="v3"` and an `AdaptiveConfig` to opt in. Configure the rolling window, warm-up, reference method (`robust`, `zscore`, or `ema`), scale floor, score threshold, EMA rates, and persistence. Adaptive references use earlier observations only and exclude stopping snapshots. Checkpoints preserve the selected configuration, windows, EMAs, learning-rate reference, and persistence state.

For V3, configure the **post-preprocessing** `input_range` and optional `blank_rms` for the model's input contract. The digit CLI specifies [0, 1] and enables near-zero checks. Generic callers choose domain bounds explicitly, especially for normalized or naturally sparse data. Input monitoring covers real, dense tensors with a leading sample dimension. Per-sample losses support standard hard-target cross-entropy and matching-shape MSE. Custom criteria and unsupported structures fall back to aggregate observations. The trainer streams metrics to JSONL with bounded detector histories. Per-sample gradient computation happens during diagnosis.

```powershell
python -m examples.mnist_mlp --dataset synthetic --detector-mode v3
python -m experiments.run_fault_evaluation --scenario extended --detector-mode v3
python -m experiments.detection_study calibrate --output runs/my-calibration
python -m experiments.detection_study evaluate --frozen docs/results/detection_calibration.json --output runs/my-heldout
python -m experiments.benchmark_detection --frozen docs/results/detection_calibration.json --output runs/my-benchmark.json
python -m pytest -q --tb=short
```

The full study uses locally available MNIST files. Use `--datasets synthetic` in both study phases for an offline-only run, or prepare MNIST with the Day 5 download command. The individual CLI defaults are conservative. The committed calibration artifact contains the separate frozen settings used for the held-out comparison.

Scores describe rule evidence. High loss and prediction disagreement can reflect a difficult sample, and input summaries can miss subtle corruption. The verified failure window identifies the first observable stopping alert. Use sample ranking and removal trials to investigate the cause.

See the [detector comparison](docs/results/detection_comparison.md) for paired CPU results, detection denominators, and measured overhead. The [improvement report](docs/detection_improvement_report.md) explains calibration, the retained false-negative cases, and reproducibility.

## Day 7 detector and investigation API

V5 adds two optional data signals to V3. Stable sample IDs allow comparison with previously observed class targets, and neighboring-pixel differences reveal texture shifts that bulk intensity summaries can miss. Enable these features only for datasets with stable targets and known spatial axes. Checkpoint replay restores both histories. V1 remains the compatibility default, and V3 is available as the hybrid fallback.

```powershell
python -m examples.mnist_mlp --dataset synthetic --detector-mode v5
python -m experiments.run_fault_evaluation --scenario label --step 18 --detector-mode v5
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

The [API reference](docs/api_reference.md) describes the loss, gradient, ranked-sample, and benchmark views and the saved digit-run bisection workflow. The [Day 7 report](docs/day7_report.md) describes calibration, CPU benchmark coverage, precision and recall, and known limits. In the fresh held-out matrix V5 improved recall to 96.9%, with 86.1% stopping precision and two premature clean stops.

## Day 9 evaluation

The held-out CPU benchmark compares V1, V2, V3, and V5 on MLP and CNN models. The verified Kaggle Tesla T4 campaign compares V3 and V5 and adds a ResNet-18 evaluation. V3 remains the stable default, and V5 remains experimental opt-in. [Final evaluation](docs/day9_report.md) · [CPU results](docs/results/day9_cpu_benchmark.md) · [Verified GPU results](docs/results/day9/gpu/README.md) · [Kaggle instructions](docs/day9_kaggle_instructions.md)
