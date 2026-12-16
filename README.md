# TrainBisect

TrainBisect records PyTorch training anomalies and uses checkpoints and deterministic replay to find the first reproducible stopping step. Diagnostic reports include possible causes, the evidence behind them, and manual checks to try.

## Quick start

Requires Python 3.11+ and PyTorch 2.1+. Install from a checkout and run the offline demo with a fresh output directory.

```sh
python -m pip install -e .
trainbisect demo --output runs/demo
trainbisect report runs/demo --format html --output runs/demo/report.html
```

## Architecture and status

The demo injects a non-finite value. It prints the verified failure boundary and writes `diagnostic.json`, metrics, events and checkpoints under the run directory. Use `trainbisect run --fault none --output runs/clean` to produce a healthy comparison. You can also call the CLI as `python -m trainbisect`.

Select `monitoring_mode="lite"`, `"balanced"`, or `"full"` on a V3 session. Balanced increases detail on sustained suspicious signals, while all three modes preserve per-attempt numerical checks. Checkpoints retain the state needed to reproduce a supported run, and a confirmed stop triggers replay. [Monitoring modes](docs/monitoring_modes.md) · [Runtime architecture](docs/runtime_architecture.md)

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

The packaged [caller-owned loop example](examples/monitoring_presets.py) verifies a known fault with restored optimizer, scheduler and RNG state. Run it in a fresh output directory. For CUDA, install a CUDA-enabled PyTorch build and choose `--device cuda`.

```sh
python -m examples.monitoring_presets --mode balanced --device cpu --output runs/balanced-cpu
python -m examples.monitoring_presets --mode balanced --device cuda --output runs/balanced-cuda
```

## Run the dashboard

```sh
python -m pip install -e ".[serve]"
trainbisect serve --runs-dir runs
```

In a separate terminal, run `npm ci` and `npm run dev` from `frontend/`, then open `http://localhost:5173`. Start a synthetic run with a preset or select an existing run to inspect metrics, tier transitions, and checkpoints. Compare runs or download diagnosis as JSON, Markdown or HTML. Keep the API bound to loopback for local use.

## Read a diagnosis

```mermaid
flowchart LR
    Training[PyTorch training] --> Observation[Metrics and anomaly detection]
    Training --> Checkpoint[Checkpoint state]
    Observation -->|Stopping symptom| Replay[Replay and boundary verification]
    Checkpoint --> Replay
    Replay --> Diagnosis[Candidate causes and sample evidence]
    Diagnosis --> Report[Diagnostic report]
```

The **verified boundary** is the first stopping step reproduced by replay. **Replay fidelity** records whether the restored attempt matches the original measured metrics and anomalies. **Ranked causes** are evidence-based leads with up to three candidates. A matched sample-removal control can support an intervention on that batch. Reports record missing evidence when replay or attribution cannot draw a conclusion.

Sample attribution requires tensor inputs and stable IDs. Training BatchNorm and other batch-coupled operations use gradients from the original batch forward. Custom training callbacks can verify replay where the complete state and data are reproducible. Distributed training and arbitrary framework callbacks are outside the supported configuration.

## Reproduce the benchmarks

Use `python -m pip install ".[benchmark,test]"` for the benchmark and test dependencies. In 726 held-out CPU trials, Balanced reached 92.3% stop recall with 100% observed precision and no false stops across 12 healthy controls. All 80 replay or diagnosis trials localized exactly. Balanced was 1.18×–2.22× faster than frozen Day 13 V3 across five models.

The verified Kaggle T4 campaign completed 747 held-out trials and matched the CPU detection results. Balanced was 1.19×–3.07× faster than frozen Day 13 across five GPU models. Its median overhead above native ranged from 65.3% to 264.2%, and 33.3% of healthy runs warned. Balanced is the recommended opt-in preset for adaptive diagnostic detail. The current default remains the established V3 configuration. [Final report and benchmark methodology](docs/final_optimization_report.md) · [Verified GPU results](docs/results/final/gpu/README.md)

If recent metrics are missing, check the preset's sampling interval and whether the session has flushed its artifacts. If replay cannot verify a fault, check the replay factory, preserved batch order, registered training state and checkpoint budget in the run status. Lite and Balanced retain sparse anchors, so use `checkpoint_on_exit=True` when you also need final model weights.

- [Python API, HTTP routes and integrations](docs/api_reference.md)
- [Checkpointing, determinism and supported state](docs/checkpointing.md)
- [Final GPU notebook](notebooks/final_gpu_benchmark.ipynb) and [GPU instructions](docs/results/final/gpu/README.md)
- [Day 11 benchmark and verification](docs/day11_member2_report.md)
- [Day 11 CUDA validation handoff](docs/day11_cuda_handoff.md)
- [Day 9 frozen evaluation](docs/day9_report.md)
- [Changelog](CHANGELOG.md) and [development history through Day 10](docs/history/readme-through-day10.md)
