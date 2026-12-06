# TrainBisect

TrainBisect is a PyTorch debugging project that aims to detect training anomalies and find the first training step where a failure can be reproduced.

## Problem and objectives

A training run may end with a non-finite loss long after a weight, gradient, or activation first becomes abnormal. Aggregate loss logs rarely show which tensor changed first or which training step introduced the problem. TrainBisect aims to collect per-step metrics, report anomalies with their affected module or parameter, and combine periodic checkpoints with deterministic replay to localize the earliest reproducible failure.

## Architecture and status

```mermaid
flowchart LR
    Training[PyTorch training loop] --> Monitor[Training monitor]
    Monitor -->|TrainingMetrics| Detector[Anomaly detector]
    Detector -->|AnomalyReport| Reports[Run reports]
    Training -->|Completed step| Checkpoints[Checkpoint manager]
    Checkpoints --> Replay[Deterministic replay]
    Replay -->|ReplayResult| Search[Fault localization]
    Reports --> API[FastAPI backend and web UI]
    Search --> API
```

Day 1 introduced the shared metrics and report schemas. The Day 2 monitor collects metrics from a PyTorch training step, and the Day 3 detector reads those snapshots and returns structured anomaly reports. Checkpoint persistence is available through `CheckpointManager`, and the detector implements the shared `DetectorState` protocol. Deterministic replay, binary search, and the web interface are planned.

The core uses Python, PyTorch, Torchvision, and NumPy. Pytest runs the tests. FastAPI and Uvicorn are installed for the planned API. The frontend stack is open for discussion.

## Repository layout

```text
TrainBisect/
├── trainbisect/
│   ├── __init__.py
│   ├── contracts.py          # checkpoint and replay interfaces
│   ├── checkpoint.py         # checkpoint persistence
│   ├── replay.py             # replay engine scaffold
│   ├── schemas.py            # training metrics and anomaly reports
│   ├── monitor.py            # training metric collection
│   └── anomaly_detector.py   # incremental anomaly detection
├── experiments/
│   ├── smoke_test.py
│   └── train_monitor_demo.py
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

The planned layout adds `trainbisect/bisect.py`, `models/` for model definitions, and `backend/` and `frontend/` for the web application. `data/` and `runs/` are local locations for datasets and generated run output. Both are ignored by Git.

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