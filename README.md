# TrainBisect

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![PyPI version](https://img.shields.io/pypi/v/trainbisect.svg)](https://pypi.org/project/trainbisect/)

TrainBisect helps PyTorch users investigate failed or unstable training runs. It observes each training attempt and uses checkpoints and deterministic replay to find the first reproducible stopping step. Ordinary loss monitoring shows when a curve changed. TrainBisect adds gradient, numerical and sample evidence, then replays the affected interval to help explain the change.

Use it to investigate non-finite losses, unstable gradients, suspect batches, or the point where a reproducible training run first failed. Diagnostic reports include possible causes, the evidence behind them, and manual checks to try.

## Key features

- Real-time anomaly detection with loss and gradient monitoring, adaptive statistics, and per-attempt numerical checks.
- Lite, Balanced, and Full monitoring presets with different collection and diagnosis costs.
- Configurable checkpoint intervals and retention, bounded asynchronous writes, and digest verification.
- Deterministic replay with verified binary-search, sequential, or automatic fault-step localization.
- Ranked diagnostic leads, sample attribution where the evidence allows it, and replay with candidate samples removed.
- FastAPI endpoints and a React dashboard for launching synthetic runs and inspecting metrics, tier transitions, checkpoint history, and verified fault boundaries.
- CPU and CUDA execution, with mixed precision and gradient accumulation supported through caller-owned training attempts.

## Install and run the demo

Requires Python 3.11+ and PyTorch 2.1+. Install the published release from PyPI and run the offline demo with a fresh output directory.

Version `0.3.0` is published on [PyPI](https://pypi.org/project/trainbisect/0.3.0/). Fresh-environment verification covered Python imports, the CLI, CPU training, all three preset replays and all seven backend benchmark resources. Install `"trainbisect[serve]==0.3.0"` for the backend. The dashboard source is available from this repository. See the [release validation record](docs/release_validation.md).

[GitHub v0.3.0 release](https://github.com/sriraj2531/TrainBisect/releases/tag/v0.3.0) · [PyPI project](https://pypi.org/project/trainbisect/) · [Technical report (PDF)](docs/TrainBisect_Technical_Report.pdf) · [Report source](docs/TrainBisect_Technical_Report.md)

```sh
python -m pip install trainbisect==0.3.0
trainbisect demo --output runs/demo
trainbisect report runs/demo --format html --output runs/demo/report.html
```

The demo injects a non-finite value. It prints the verified failure boundary and writes `diagnostic.json`, metrics, events and checkpoints under the run directory. Use `trainbisect run --fault none --output runs/clean` to produce a healthy comparison. You can also call the CLI as `python -m trainbisect`.

Use an editable install with `python -m pip install -e .` when developing from the checkout. Install a CUDA-enabled PyTorch build that matches your GPU environment before running on CUDA.

## Architecture

```mermaid
flowchart LR
    Loop["PyTorch training loop<br/>step() or observe_step()"] --> Monitor["Training monitor<br/>loss, gradients, numerical checks"]
    Monitor --> Detector["V3 detector and monitoring tier"]
    Loop --> Checkpoints["Checkpoint manager<br/>model, optimizer, RNG, training state"]
    Detector --> |Confirmed stop| Replay["Restore and deterministically replay"]
    Checkpoints --> Replay
    Replay --> Boundary["Verify first failing step"]
    Boundary --> Diagnosis["Analyze sample and layer evidence<br/>within diagnosis budget"]
    Monitor --> Artifacts["Run metrics, events, status and reports"]
    Diagnosis --> Artifacts
    Artifacts --> API["FastAPI"]
    API --> Dashboard["React dashboard"]
```

The session observes an attempt before updating the model. Balanced increases collection detail when suspicious signals persist. On a confirmed stop, the session waits for pending checkpoint writes, restores a usable anchor, and verifies the failure boundary by replaying the recorded batches. The API reads the resulting run artifacts for the dashboard. [Runtime architecture](docs/runtime_architecture.md)

## Use your own PyTorch model

```python
import torch
from torch import nn

from trainbisect import ReplayBatch, TrainBisect

model = nn.Linear(1, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

def batch_at(step):
    x = torch.tensor([[1.0], [2.0]])
    return ReplayBatch(x, 2 * x, sample_ids=[101, 102], batch_id=step)

with TrainBisect(model, optimizer, nn.MSELoss(), run_dir="runs/my-training",
                 replay_batch=batch_at, checkpoint_interval=2) as session:
    for step in range(1, 6):
        batch = batch_at(step)
        attempt = session.step(batch.inputs, batch.targets, batch_id=batch.batch_id,
                               sample_ids=batch.sample_ids)
        if attempt.should_stop:
            break
```

Provide the original batch order and stable IDs for replay and sample attribution. Use `observe_step()` when your loop owns mixed precision, gradient clipping, accumulation or optimizer updates. The default detector is V3. V5 is opt-in. The optional Hugging Face adapter captures supported Trainer runs and records their stops.

### Select a monitoring mode

| Setting | Use |
| --- | --- |
| Omit `monitoring_mode` | Established V3 configuration, the stable default |
| `monitoring_mode="balanced"` | Recommended general-purpose opt-in with adaptive detail and budgeted diagnosis |
| `monitoring_mode="lite"` | Lower-cost collection with sparse detail and fault-step localization |
| `monitoring_mode="full"` | Detailed collection on every attempt and comprehensive diagnosis within its budget |

Set the mode on `TrainBisect` or use the dashboard's **Monitoring mode** selector. The dashboard starts with **Custom** and **V3** selected. [Monitoring modes and configuration contracts](docs/monitoring_modes.md)

The packaged [caller-owned loop example](examples/monitoring_presets.py) verifies a known fault with restored optimizer, scheduler and RNG state. Run it in a fresh output directory. For CUDA, install a CUDA-enabled PyTorch build and choose `--device cuda`.

```sh
python -m examples.monitoring_presets --mode balanced --device cpu --output runs/balanced-cpu
python -m examples.monitoring_presets --mode balanced --device cuda --output runs/balanced-cuda
```

## Run the dashboard

```sh
python -m pip install "trainbisect[serve]==0.3.0"
trainbisect serve --runs-dir runs
```

In a separate terminal, run `npm ci` and `npm run dev` from `frontend/`, then open `http://localhost:5173`. Start a synthetic run with a preset or select an existing run to inspect metrics, tier transitions, and checkpoints. Compare runs or download diagnosis as JSON, Markdown or HTML. Keep the API bound to loopback for local use.

## Read a diagnosis

The **verified boundary** is the first stopping step reproduced by replay. **Replay fidelity** records whether the restored attempt matches the original measured metrics and anomalies. **Ranked causes** are evidence-based leads with up to three candidates. A matched sample-removal control can support an intervention on that batch. Reports record missing evidence when replay or attribution cannot draw a conclusion.

Sample attribution requires tensor inputs and stable IDs. Training BatchNorm and other batch-coupled operations use gradients from the original batch forward. Custom training callbacks can verify replay where the complete state and data are reproducible. Distributed training and arbitrary framework callbacks are outside the supported configuration.

## Performance evaluation

The final GPU campaign ran on a single NVIDIA Tesla T4. The tables compare Balanced with frozen Day 13 Refined V3 and native PyTorch under the same Kaggle workload and seeds.

| Metric | Final T4 result |
| --- | ---: |
| Planned fault episodes detected by Balanced | 72/78 |
| Planned fault episodes detected by frozen Day 13 | 60/78 |
| Balanced recall | 92.3% |
| Balanced observed precision | 100% |
| Balanced F1 score | 0.960 |
| Healthy false stops with Balanced | 0/12 |
| Healthy runs producing warnings with Balanced | 4/12 |
| Exact replay localization across benchmark arms | 80/80, including 28 FP16 cases |
| Correctness tests passed | 109/109 |
| Full GPU benchmark trials | 747 |
| Execution errors | 0 |
| Balanced speedup over frozen Day 13 | 1.19×–3.07× |
| Balanced GPU overhead versus native PyTorch | 65.3%–264.2% |

| Model | Frozen Day 13 overhead vs native | Balanced overhead vs native | Balanced speedup vs frozen Day 13 |
| --- | ---: | ---: | ---: |
| MLP | +246.2% | +136.8% | 1.40× |
| CNN | +273.3% | +178.8% | 1.35× |
| ResNet-18 | +767.9% | +175.8% | 3.07× |
| ResNet-50 | +930.8% | +264.2% | 2.80× |
| Small Transformer | +96.1% | +65.3% | 1.19× |

Wall-clock ratios use the median of three matched seeds per model. The separate CPU campaign completed 726 held-out trials, matched all 504 GPU detection stopping outcomes, and verified all 80 CPU replay or diagnosis cases. The GPU audit used the archived results ZIP, checksums and pinned source because the executed notebook was unavailable. [Final optimization report](docs/final_optimization_report.md) · [GPU verification](docs/results/final/gpu/README.md)

### Reproduce the benchmarks

From the pinned repository checkout, install the benchmark, backend and test dependencies with `python -m pip install -e ".[serve,benchmark,test]"`. Run the benchmark tools from that checkout. The Python distributions include the API's seven benchmark summaries. The full raw records, reproduction scripts, notebooks and dashboard source are available in the repository. The GPU notebook embeds its checksummed source and runs a pilot before the full T4 campaign. [GPU notebook](notebooks/final_gpu_benchmark.ipynb) · [CPU reproduction guide](docs/results/final/cpu/README.md)

## Known limitations and troubleshooting

- The Balanced GPU overhead exceeded the 50% target on all five tested models. Four of 12 healthy runs warned, above the 20% target.
- Six planned second faults were never reached after training stopped at earlier faults. They are counted as misses. Observed precision applies to the tested workloads.
- Replay depends on a supported model, reproducible data order and complete training state. Exact localization was verified for these test configurations. The GPU evidence covers one Tesla T4 environment.
- Lite collects less detail on healthy attempts. Balanced escalates when signals persist and Full collects detail every attempt. Diagnosis provides evidence for manual correction.

If recent metrics are missing, check the preset's sampling interval and whether the session has flushed its artifacts. If replay cannot verify a fault, check the replay factory, preserved batch order, registered training state and checkpoint budget in the run status. Lite and Balanced retain sparse anchors, so use `checkpoint_on_exit=True` when you also need final model weights.

## Additional documentation

- [Python API, HTTP routes and integrations](docs/api_reference.md)
- [Architecture](docs/runtime_architecture.md) and [monitoring mode reference](docs/monitoring_modes.md)
- [Checkpointing, determinism and supported state](docs/checkpointing.md)
- [Final CPU and T4 benchmark report](docs/final_optimization_report.md) and [GPU verification and reproduction](docs/results/final/gpu/README.md)
- [Release validation](docs/release_validation.md) and [changelog](CHANGELOG.md)
- [Comprehensive technical report (Markdown)](docs/TrainBisect_Technical_Report.md) and [formatted PDF](docs/TrainBisect_Technical_Report.pdf)

## Contributors

Sreedhara Sriraj ([sriraj2531](https://github.com/sriraj2531)) and Sai Nandan Reddy Garlapati ([nandan075](https://github.com/nandan075)) contributed ML and software engineering work. The [technical report](docs/TrainBisect_Technical_Report.md#15-individual-team-contributions) records implementation contributions with representative commits.

## License

TrainBisect is released under the [MIT License](LICENSE), copyright 2026 Sreedhara Sriraj and Sai Nandan Reddy Garlapati. Dependencies and external datasets retain their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
