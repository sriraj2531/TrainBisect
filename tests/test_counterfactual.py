import json
import math
import random
from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from examples.fault_injection import make_factory
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointManager
from trainbisect.contracts import ReplayResult
from trainbisect.counterfactual import CounterfactualAnalyzer, CounterfactualConfig
from trainbisect.debugger import investigate_failure
from trainbisect.replay import PreparedStep, ReplayBatch, ReplayContext, ReplayEngine, StepObservation
from trainbisect.report import SampleEvidence
from trainbisect.schemas import AnomalyReport, TrainingMetrics
from trainbisect.trainer import train


class FixedBatch:
    def __init__(self, inputs, targets, ids):
        self.batch = ReplayBatch(inputs, targets, ids)

    def batch_at(self, step):
        return self.batch.inputs, self.batch.targets, self.batch.sample_ids

    def before_step(self, step, optimizer):
        optimizer.param_groups[0]["lr"] = step / 100


def factory_for(inputs, targets, *, model_factory=None, loss_fn=None, ids=None):
    ids = torch.arange(len(inputs)) if ids is None else ids

    def create():
        if model_factory is None:
            model = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(1.0)
        else:
            model = model_factory()
        return ReplayContext(
            model, torch.optim.Adam(model.parameters()), AnomalyDetector(),
            FixedBatch(inputs, targets, ids), loss_fn or nn.MSELoss(), "counterfactual-run",
        )

    return create


def candidate(sample_id, batch_index):
    return SampleEvidence(sample_id, batch_index, math.nan, None, 50.0, batch_index + 1, "Non-finite loss.")


def test_checkpoint_restoration_replays_identical_baseline_and_removes_one_duplicate_row(tmp_path):
    torch.manual_seed(20)
    inputs = torch.ones(4, 1)
    targets = torch.tensor([[0.0], [math.nan], [0.0], [0.0]])
    ids = torch.tensor([30, 30, 31, 32])
    factory = factory_for(inputs, targets, loss_fn=nn.MSELoss(reduction="sum"), ids=ids)
    original = factory()
    original.model(inputs).sum().backward()
    original.optimizer.step()
    original.model.weight.grad.fill_(0.123)
    model_state = deepcopy(original.model.state_dict())
    optimizer_state = deepcopy(original.optimizer.state_dict())
    existing_gradient = original.model.weight.grad.clone()
    manager = CheckpointManager(tmp_path / "checkpoints")
    manager.save(original.model, original.optimizer, original.detector, 0, None)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()

    replay = ReplayEngine(manager, factory)
    with replay.prepare_step(1) as prepared:
        assert prepared.context.optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
        torch.testing.assert_close(optimizer_state["state"], prepared.context.optimizer.state_dict()["state"])
        baseline = prepared.evaluate()
        assert math.isnan(baseline.metrics.loss)
        result, = CounterfactualAnalyzer(CounterfactualConfig(max_samples=1)).analyze(
            prepared, [candidate(30, 1), candidate(30, 0)], baseline=baseline,
        )
        assert result.outcome == "disappeared"
        assert result.batch_index == 1
        assert result.baseline.batch_size == 4
        assert result.baseline.gradient_norm is None
        assert result.counterfactual.batch_size == 3
        assert result.counterfactual.loss == pytest.approx(3 * original.model.weight.item() ** 2)
        assert result.counterfactual.comparison_loss == pytest.approx(result.counterfactual.loss / 3)
        assert result.counterfactual.comparison_gradient_norm == pytest.approx(result.counterfactual.gradient_norm / 3)
        assert result.counterfactual.failure_types == []
        assert prepared.evaluate().metrics.to_dict() == baseline.metrics.to_dict()

    assert math.isnan(targets[1].item())
    torch.testing.assert_close(model_state, original.model.state_dict())
    torch.testing.assert_close(optimizer_state, original.optimizer.state_dict())
    torch.testing.assert_close(existing_gradient, original.model.weight.grad)
    assert random.getstate() == rng[0]
    np.testing.assert_equal(np.random.get_state(), rng[1])
    assert torch.equal(torch.get_rng_state(), rng[2])


def test_prepared_replay_reuses_pre_batch_randomness_despite_other_rng_calls():
    factory = factory_for(
        torch.ones(4, 1), torch.zeros(4, 1),
        model_factory=lambda: nn.Sequential(nn.Dropout(0.5), nn.Linear(1, 1, bias=False)),
    )
    context = factory()
    prepared = PreparedStep(context, 1, context.adapter.batch)
    expected = prepared.evaluate()
    torch.rand(10)
    caller_state = torch.get_rng_state()
    actual = prepared.evaluate()
    assert torch.equal(torch.get_rng_state(), caller_state)
    assert actual == expected


def test_counterfactual_can_improve_or_persist_when_another_fault_remains():
    factory = factory_for(
        torch.tensor([[math.nan], [1.0], [1.0]]), torch.tensor([[0.0], [math.nan], [0.0]]),
    )
    context = factory()
    prepared = PreparedStep(context, 1, context.adapter.batch)
    improved, persisted = CounterfactualAnalyzer().analyze(prepared, [candidate(0, 0), candidate(1, 1)])
    assert improved.outcome == "improved"
    assert improved.baseline.failure_types == ["non_finite_loss", "non_finite_activation"]
    assert improved.counterfactual.failure_types == ["non_finite_loss"]
    assert persisted.outcome == "persisted"


@pytest.mark.parametrize("size", [0, 1])
def test_counterfactual_handles_empty_and_single_sample_batches(size):
    context = factory_for(torch.ones(size, 1), torch.full((size, 1), math.nan))()
    prepared = PreparedStep(context, 1, context.adapter.batch)
    candidates = [] if size == 0 else [candidate(0, 0)]
    results = CounterfactualAnalyzer().analyze(prepared, candidates)
    if size == 0:
        assert results == []
    else:
        assert len(results) == 1
        assert results[0].outcome == "skipped"
        assert results[0].counterfactual is None


def test_counterfactual_records_smaller_batch_rejected_by_batch_norm():
    context = factory_for(
        torch.tensor([[1.0], [2.0]]), torch.tensor([[math.nan], [0.0]]),
        model_factory=lambda: nn.Sequential(nn.BatchNorm1d(1), nn.Linear(1, 1)),
    )()
    prepared = PreparedStep(context, 1, context.adapter.batch)
    result, = CounterfactualAnalyzer().analyze(prepared, [candidate(0, 0)])
    assert result.outcome == "unavailable"
    assert context.model[0].num_batches_tracked.item() == 0


@pytest.mark.parametrize("max_samples", [0, 1])
def test_integrated_report_uses_bisection_and_adds_verified_sample_evidence(tmp_path, max_samples):
    torch.manual_seed(42)
    result = train(
        make_factory(5), CheckpointManager(tmp_path / "checkpoints", interval=2), 9, tmp_path,
        counterfactual_config=CounterfactualConfig(max_samples=max_samples),
    )
    assert result.last_completed_step == 4
    report = result.report
    assert report.localization_status == "verified"
    assert report.localization.first_failing_step == 5
    assert report.root_cause.suspicious_sample_ids == [0]
    assert report.root_cause.problematic_layers
    assert [trial.outcome for trial in report.root_cause.counterfactual_results] == ["disappeared"] * max_samples
    payload = json.loads((tmp_path / "diagnostic.json").read_text(encoding="utf-8"))
    assert payload == json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["root_cause"]["batch_id"] == 5
    assert payload["root_cause"]["non_finite_values"]["/ranked_samples/0/loss"] == "nan"


def test_trainer_exports_a_non_reproducible_failure_without_attributing_samples(tmp_path):
    original = make_factory(3)
    healthy = make_factory(None)
    factories = iter([original])

    def context_factory():
        return next(factories, healthy)()

    result = train(context_factory, CheckpointManager(tmp_path / "checkpoints", interval=2), 5, tmp_path)
    assert result.last_completed_step == 2
    assert result.report.localization_status == "not_reproduced"
    assert result.report.localization.first_failing_step is None
    assert result.report.root_cause is None
    assert (tmp_path / "diagnostic.json").exists()


def test_disagreement_between_probes_and_initial_replay_withholds_the_boundary():
    class InconsistentReplay:
        def replay_to(self, target, *, from_initial=False):
            if from_initial:
                first = 8
            elif target in {4, 8}:
                first = 4
            else:
                first = None
            return ReplayResult(target, first - 1 if first else target, first, target)

    observed = StepObservation(
        TrainingMetrics("run", 8, 1, math.nan),
        [AnomalyReport("run", 8, None, "non_finite_loss", "critical", math.nan)],
    )
    report = investigate_failure(InconsistentReplay(), observed)
    assert report.localization_status == "inconsistent_replay"
    assert not report.localization.failure_found
    assert report.localization.first_failing_step is None
    assert report.root_cause is None
