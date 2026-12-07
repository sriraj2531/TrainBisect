"""Run with python -m examples.root_cause_demo to see a CPU failure investigation."""

import json
from pathlib import Path
import random
from tempfile import mkdtemp

import numpy as np
import torch
from torch import nn

from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayContext
from trainbisect.trainer import train


class DemoBatchPlan:
    fault_step = 7
    fault_sample_id = 604

    def before_step(self, step, optimizer):
        pass

    def batch_at(self, step):
        inputs = torch.tensor([
            [0.5, 1.0], [1.0, 0.0], [1.0, 0.5], [0.0, 1.0], [0.5, 0.5], [0.0, 0.5],
        ])
        targets = inputs.sum(dim=1, keepdim=True)
        sample_ids = torch.arange((step - 1) * 100, (step - 1) * 100 + len(inputs))
        if step == self.fault_step:
            targets[sample_ids == self.fault_sample_id] = float("nan")
        return inputs, targets, sample_ids


def create_context():
    model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))
    return ReplayContext(
        model, torch.optim.Adam(model.parameters(), lr=0.02), AnomalyDetector(),
        DemoBatchPlan(), nn.MSELoss(), "root-cause-demo",
    )


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="root-cause-demo-", dir=runs))
    result = train(create_context, CheckpointManager(output / "checkpoints", interval=2), 12, output)
    report = result.report
    assert report is not None and report.localization_status == "verified"
    root_cause = report.root_cause
    assert root_cause is not None and root_cause.ranked_samples[0].sample_id == DemoBatchPlan.fault_sample_id
    counterfactual = root_cause.counterfactual_results[0]
    assert counterfactual.outcome == "disappeared"

    print(f"Last completed step: {result.last_completed_step}")
    print(f"Verified first failing step: {report.localization.first_failing_step}")
    print(f"Diagnostic report: {output / 'diagnostic.json'}")
    payload = root_cause.to_dict()
    summary = {
        "anomaly_type": payload["anomaly_type"],
        "batch_id": payload["batch_id"],
        "top_sample": payload["ranked_samples"][0],
        "problematic_layers": [layer.layer_name for layer in root_cause.problematic_layers],
        "counterfactual": payload["counterfactual_results"][0],
        "non_finite_values": {
            key: value for key, value in payload["non_finite_values"].items()
            if key.startswith(("/ranked_samples/0/", "/counterfactual_results/0/"))
        },
    }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
