import json
import math

import pytest
import torch

from examples.mnist_mlp import MLPConfig, build_mlp, read_jsonl, run_mlp
from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.root_cause import RootCauseAnalyzer
from trainbisect.replay import ReplayBatch
from trainbisect.schemas import TrainingMetrics


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_mlp_has_expected_cpu_inputs_and_outputs():
    model = build_mlp()
    logits = model(torch.zeros(3, 28, 28))
    assert logits.shape == (3, 10)
    assert logits.device.type == "cpu"
    assert [layer.out_features for layer in model if isinstance(layer, torch.nn.Linear)] == [128, 64, 10]


def test_clean_training_records_reproducible_losses_epochs_samples_events_and_checkpoints(tmp_path):
    config = MLPConfig(samples=24, batch_size=5, epochs=2, checkpoint_interval=3)
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        result = run_mlp(config, output)
        assert result.last_completed_step == 10
        assert result.report is None
        assert not any(event["stopping"] for event in read_jsonl(output / "anomalies.jsonl"))

    records = read_jsonl(first / "metrics.jsonl")
    assert [row["loss"] for row in records] == [row["loss"] for row in read_jsonl(second / "metrics.jsonl")]
    assert all(math.isfinite(row["loss"]) for row in records)
    assert records[0]["parameters"]["1.weight"]["gradient_norm"] > 0
    assert [row["epoch"] for row in records] == [1] * 5 + [2] * 5
    assert sorted(sample for row in records[:5] for sample in row["sample_ids"]) == list(range(24))
    config_path = first / "config.json"
    status = json.loads((first / "status.json").read_text(encoding="utf-8"))
    for checkpoint in status["checkpoints"]:
        payload = torch.load(first / checkpoint, weights_only=False)
        assert (first / checkpoint).parent.joinpath(payload["config_ref"]).resolve() == config_path
        assert (first / checkpoint).parent.joinpath(payload["batch_plan_ref"]).is_file()
    assert len(status["checkpoints"]) == 5


def test_mlp_nan_in_second_epoch_replays_with_ids_and_diagnosis(tmp_path):
    class Adapter:
        def __init__(self, base):
            self.base = base

        def before_step(self, step, optimizer):
            pass

        def batch_at(self, step):
            inputs, targets, ids = self.base.batch_at(step)
            if step == 5:
                inputs[2, 0, 0] = math.nan
            return inputs, targets, ids

    output = tmp_path / "fault"
    config = MLPConfig(samples=16, batch_size=4, epochs=2, checkpoint_interval=3)
    result = run_mlp(config, output, adapt=Adapter)
    assert result.last_completed_step == 4
    report = result.report
    assert report.localization_status == "verified"
    assert report.localization.first_failing_step == 5
    assert report.metrics.epoch == 2
    assert report.root_cause.ranked_samples[0].sample_id == report.metrics.sample_ids[2]
    assert report.root_cause.counterfactual_results[0].outcome == "disappeared"
    assert json.loads((output / "diagnostic.json").read_text(encoding="utf-8")) == report.to_dict()


def test_stagnation_requires_a_contiguous_above_floor_plateau_and_restores_state():
    detector = AnomalyDetector(DetectorConfig(stagnation_window=3, stagnation_loss_floor=0.5))
    assert detector.detect(TrainingMetrics("plateau", 1, 1, 0.7)) == []
    assert detector.detect(TrainingMetrics("plateau", 2, 1, 0.7)) == []
    resumed = AnomalyDetector()
    resumed.load_state_dict(detector.state_dict())
    metric = TrainingMetrics("plateau", 3, 1, 0.7)
    report, = resumed.detect(metric)
    assert report.anomaly_type == "training_stagnation"
    assert report.severity == "warning"
    assert resumed.detect(TrainingMetrics("plateau", 4, 1, 0.7)) == []
    assert resumed.detect(TrainingMetrics("plateau", 6, 1, 0.7)) == []
    model = build_mlp()
    batch = ReplayBatch(torch.zeros(3, 28, 28), torch.tensor([0, 1, 2]), [4, 5, 6])
    diagnosis = RootCauseAnalyzer().analyze(model, torch.nn.CrossEntropyLoss(), batch, metrics=metric, anomalies=[report])
    assert diagnosis.cause_category == "optimization_plateau"


@pytest.mark.parametrize("losses", [[0.01] * 5, [0.8, 0.7, 0.6, 0.5, 0.4]])
def test_healthy_loss_traces_do_not_trigger_stagnation(losses):
    detector = AnomalyDetector(DetectorConfig(stagnation_window=3))
    assert all(
        not any(report.anomaly_type == "training_stagnation" for report in detector.detect(
            TrainingMetrics("healthy", step, 1, loss)
        ))
        for step, loss in enumerate(losses, 1)
    )
