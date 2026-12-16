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

The demo injects a non-finite value. It prints the verified failure boundary and writes `diagnostic.json`, metrics, events and checkpoints under the run directory. Use `trainbisect run --fault none --output runs/clean` to produce a healthy comparison. You can also call the CLI as `python -m trainbisect`.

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

## Run the dashboard

```sh
python -m pip install -e ".[serve]"
trainbisect serve --runs-dir runs
```

In a separate terminal, run `npm ci` and `npm run dev` from `frontend/`, then open `http://localhost:5173`. Select a run to inspect metrics, compare it with another run, or download its diagnosis as JSON, Markdown or HTML. Keep the API bound to loopback for local use.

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

- [Python API, HTTP routes and integrations](docs/api_reference.md)
- [Checkpointing, determinism and supported state](docs/checkpointing.md)
- [Day 11 benchmark and verification](docs/day11_member2_report.md)
- [Day 11 CUDA validation handoff](docs/day11_cuda_handoff.md)
- [Day 9 frozen evaluation](docs/day9_report.md)
- [Changelog](CHANGELOG.md) and [development history through Day 10](docs/history/readme-through-day10.md)
