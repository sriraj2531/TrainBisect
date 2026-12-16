from copy import deepcopy
import json
import math

import pytest
import torch
from torch import nn

from trainbisect.contracts import ReplayAdapter
from trainbisect.monitor import TrainingMonitor
from trainbisect.schemas import ActivationStats, TrainingMetrics


def test_collects_loss_step_epoch_and_batch_ids():
    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[3.0, 4.0]]))
    monitor = TrainingMonitor(model, "known-run")
    assert not monitor.attached
    assert monitor.history == ()
    sample_ids = torch.tensor([19])

    with monitor:
        monitor.start_step(5, epoch=2, batch_id="batch-5", sample_ids=sample_ids)
        sample_ids[0] = 0
        loss = model(torch.tensor([[1.0, 2.0]])).sum()
        loss.backward()
        metrics = monitor.collect(loss)

    assert isinstance(metrics, TrainingMetrics)
    assert (metrics.run_id, metrics.step, metrics.epoch) == ("known-run", 5, 2)
    assert metrics.batch_id == "batch-5"
    assert metrics.sample_ids == [19]
    assert metrics.loss == 11.0
    assert metrics.loss_is_finite
    assert monitor.history == (metrics,)
    assert metrics.parameters["weight"].weight_norm == 5.0
    assert metrics.parameters["weight"].gradient_available
    assert metrics.parameters["weight"].gradient_norm == pytest.approx(math.sqrt(5))
    assert metrics.activations["<root>"] == ActivationStats(11.0, 0.0, 11.0, 11.0)


class _PartiallyUsedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.used = nn.Parameter(torch.tensor([1.0]))
        self.unused = nn.Parameter(torch.tensor([2.0]))
        self.frozen = nn.Parameter(torch.tensor([3.0]), requires_grad=False)

    def forward(self):
        return (self.used * 0 + self.frozen).sum()


def test_distinguishes_zero_missing_and_frozen_gradients():
    model = _PartiallyUsedModel()
    with TrainingMonitor(model, "zero-run") as monitor:
        monitor.start_step(1, epoch=1)
        loss = model()
        loss.backward()
        metrics = monitor.collect(loss)

    assert metrics.parameters["used"].gradient_available
    assert metrics.parameters["used"].gradient_norm == 0.0
    for name, weight_norm in (("unused", 2.0), ("frozen", 3.0)):
        parameter = metrics.parameters[name]
        assert not parameter.gradient_available
        assert parameter.gradient_norm is None
        assert parameter.weight_norm == weight_norm
        assert not parameter.gradient_has_nan
        assert not parameter.gradient_has_inf


def test_collects_non_finite_weights_and_gradients():
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[float("nan"), float("inf")]]))
    model.weight.grad = torch.tensor([[float("nan"), 0.0]])
    model.bias.grad = torch.tensor([float("-inf")])

    with TrainingMonitor(model, "nonfinite-run") as monitor:
        monitor.start_step(1, epoch=1)
        metrics = monitor.collect(1.0)

    weight = metrics.parameters["weight"]
    assert weight.weight_has_nan and weight.weight_has_inf
    assert weight.gradient_available and weight.gradient_has_nan
    assert not weight.gradient_has_inf
    assert math.isnan(weight.weight_norm) and math.isnan(weight.gradient_norm)
    bias = metrics.parameters["bias"]
    assert bias.gradient_available and bias.gradient_has_inf
    assert not bias.gradient_has_nan
    assert bias.gradient_norm == math.inf

    payload = metrics.to_dict()
    assert payload["parameters"]["weight"]["weight_norm"] is None
    assert payload["parameters"]["weight"]["gradient_norm"] is None
    assert payload["non_finite_values"] == {
        "/parameters/weight/weight_norm": "nan",
        "/parameters/weight/gradient_norm": "nan",
        "/parameters/bias/gradient_norm": "inf",
    }


@pytest.mark.parametrize("non_finite", ["nan", "inf", "-inf"])
def test_records_non_finite_loss_without_attributing_stale_gradients(non_finite):
    model = nn.Linear(1, 1, bias=False)
    model.weight.grad = torch.ones_like(model.weight)
    with TrainingMonitor(model, "aborted-run") as monitor:
        monitor.start_step(1, epoch=1)
        metrics = monitor.collect(torch.tensor(float(non_finite)), gradients_computed=False)

    assert not metrics.loss_is_finite
    assert not metrics.parameters["weight"].gradient_available
    assert torch.equal(model.weight.grad, torch.ones_like(model.weight))
    assert metrics.to_dict()["loss"] is None
    assert metrics.to_dict()["non_finite_values"] == {"/loss": non_finite}


def test_sparse_gradient_norm_sums_repeated_indices():
    model = nn.Embedding(3, 2, sparse=True)
    with TrainingMonitor(model, "sparse-run") as monitor:
        monitor.start_step(1, epoch=1)
        loss = model(torch.tensor([1, 1, 2])).sum()
        loss.backward()
        metrics = monitor.collect(loss)

    assert model.weight.grad.is_sparse
    assert metrics.parameters["weight"].gradient_norm == pytest.approx(math.sqrt(10))


def test_activation_statistics_cover_leaf_modules_and_finite_elements():
    model = nn.Sequential(nn.Sequential(nn.Identity()), nn.Identity())
    inputs = torch.tensor([1.0, 3.0, float("nan"), float("inf"), float("-inf")])
    with TrainingMonitor(model, "activation-run") as monitor:
        monitor.start_step(1, epoch=1)
        model(inputs)
        metrics = monitor.collect(0.5)

    expected = ActivationStats(2.0, 1.0, 1.0, 3.0, has_nan=True, has_inf=True)
    assert metrics.activations == {"0.0": expected, "1": expected}


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], ActivationStats()),
        ([float("nan"), float("inf")], ActivationStats(has_nan=True, has_inf=True)),
    ],
)
def test_activations_without_finite_elements_have_missing_statistics(values, expected):
    model = nn.Identity()
    with TrainingMonitor(model, "empty-run") as monitor:
        monitor.start_step(1, epoch=1)
        model(torch.tensor(values))
        metrics = monitor.collect(0.5)

    assert metrics.activations["<root>"] == expected
    assert metrics.to_dict()["activations"]["<root>"]["std"] is None


class _StructuredOutput(nn.Module):
    def forward(self, inputs):
        return {"output": inputs, "label": "example"}


def test_unsupported_leaf_output_is_skipped_without_changing_it():
    model = _StructuredOutput()
    inputs = torch.tensor([1.0, 2.0])
    with TrainingMonitor(model, "structured-run") as monitor:
        monitor.start_step(1, epoch=1)
        output = model(inputs)
        metrics = monitor.collect(1.0)

    assert output["output"] is inputs
    assert metrics.activations == {}


class _ReusedLeaf(nn.Module):
    def __init__(self):
        super().__init__()
        self.reused = nn.Identity()
        self.optional = nn.Identity()

    def forward(self, values, *, use_optional):
        self.reused(values)
        if use_optional:
            self.optional(values)
        return self.reused(values + 2)


def test_reused_layers_and_cancelled_steps_keep_activations_separate():
    model = _ReusedLeaf()
    inputs = torch.tensor([1.0])
    with TrainingMonitor(model, "reuse-run") as monitor:
        monitor.start_step(1, epoch=1)
        model(inputs, use_optional=True)
        first = monitor.collect(1.0)
        assert first.activations["reused"].mean == 3.0
        assert first.activations["optional"].mean == 1.0

        monitor.start_step(2, epoch=1)
        model(inputs, use_optional=True)
        monitor.cancel_step()
        model(inputs, use_optional=True)

        monitor.start_step(3, epoch=1)
        model(inputs * 10, use_optional=False)
        last = monitor.collect(2.0)

    assert set(last.activations) == {"reused"}
    assert last.activations["reused"].mean == 12.0
    assert monitor.history == (first, last)


def test_duplicate_attach_and_cleanup_preserve_existing_hooks():
    model = nn.Sequential(nn.Identity())
    external = model[0].register_forward_hook(lambda *_: None)
    monitor = TrainingMonitor(model, "hooks-run")
    try:
        assert monitor.attach() is monitor
        monitor.attach()
        assert monitor.attached
        assert not model._forward_hooks
        assert len(model[0]._forward_hooks) == 2
        monitor.start_step(1, epoch=1)
        monitor.detach()
        monitor.detach()
        assert not monitor.attached
        assert set(model[0]._forward_hooks) == {external.id}

        with monitor:
            monitor.start_step(2, epoch=1)
            assert len(model[0]._forward_hooks) == 2
        assert set(model[0]._forward_hooks) == {external.id}
    finally:
        external.remove()


class _FailingModule(nn.Module):
    def forward(self, inputs):
        raise ValueError("forward failed")


def test_context_manager_cleans_up_after_model_error():
    model = nn.Sequential(nn.Identity(), _FailingModule())
    monitor = TrainingMonitor(model, "failure-run")

    with pytest.raises(ValueError, match="forward failed"):
        with monitor:
            monitor.start_step(1, epoch=1)
            model(torch.tensor([1.0]))

    assert not monitor.attached
    assert not model[0]._forward_hooks and not model[1]._forward_hooks
    assert monitor.history == ()
    with monitor:
        monitor.start_step(2, epoch=1)
        assert monitor.collect(0.5).activations == {}


def test_validates_step_order_and_loss_shape():
    monitor = TrainingMonitor(nn.Identity(), "validation-run")
    with pytest.raises(RuntimeError, match="Attach"):
        monitor.start_step(1, epoch=1)
    with monitor:
        with pytest.raises(RuntimeError, match="Start a step"):
            monitor.collect(0.0)
        with pytest.raises(ValueError, match="positive"):
            monitor.start_step(0, epoch=1)
        with pytest.raises(TypeError, match="integers"):
            monitor.start_step(1, epoch=1, sample_ids=torch.tensor([1.5]))
        monitor.start_step(1, epoch=1)
        with pytest.raises(RuntimeError, match="active step"):
            monitor.start_step(2, epoch=1)
        with pytest.raises(ValueError, match="single real value"):
            monitor.collect(torch.tensor([1.0, 2.0]))
        assert monitor.collect(torch.tensor([1.0])).loss == 1.0


def test_export_json_and_jsonl_follow_shared_schema(tmp_path):
    model = nn.Linear(1, 1, bias=False)
    with TrainingMonitor(model, "storage-run") as monitor:
        monitor.start_step(1, epoch=1, batch_id=0, sample_ids=[17, 11])
        monitor.collect(float("nan"))
        monitor.start_step(2, epoch=1)
        monitor.collect(2.0)

    json_path = monitor.export_json(tmp_path / "runs" / "demo" / "metrics.json")
    jsonl_path = monitor.export_json(tmp_path / "runs" / "demo" / "metrics.jsonl")
    array = json.loads(json_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert array == records == [metrics.to_dict() for metrics in monitor.history]
    assert array[0]["batch_id"] == 0
    assert array[0]["sample_ids"] == [17, 11]
    assert array[0]["loss"] is None
    assert array[0]["non_finite_values"] == {"/loss": "nan"}
    assert array[0]["parameters"]["weight"]["gradient_norm"] is None
    assert "batch_id" not in array[1] and "sample_ids" not in array[1]


def test_monitor_leaves_normal_outputs_gradients_and_updates_unchanged():
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(inplace=True), nn.Linear(3, 1))
    comparison = deepcopy(model)
    inputs = torch.tensor([[1.0, 0.5], [-3.0, 2.0]])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    comparison_optimizer = torch.optim.SGD(comparison.parameters(), lr=0.1)

    expected = comparison(inputs)
    expected.square().mean().backward()
    with TrainingMonitor(model, "observe-run") as monitor:
        monitor.start_step(1, epoch=1)
        actual = model(inputs)
        loss = actual.square().mean()
        loss.backward()
        monitor.collect(loss)
        assert torch.equal(actual, expected)
        for parameter, other in zip(model.parameters(), comparison.parameters(), strict=True):
            assert torch.equal(parameter.grad, other.grad)
        optimizer.step()

    comparison_optimizer.step()
    for parameter, other in zip(model.parameters(), comparison.parameters(), strict=True):
        assert torch.equal(parameter, other)


class _RecordedBatch:
    def batch_at(self, step: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert step == 26
        return torch.tensor([[2.0], [1.0]]), torch.zeros(2, 1), torch.tensor([18, 4])

    def before_step(self, step: int, optimizer: torch.optim.Optimizer) -> None:
        assert step == 26
        optimizer.param_groups[0]["lr"] = 0.1


def test_monitor_accepts_replay_batch_and_records_weights_before_update():
    adapter: ReplayAdapter = _RecordedBatch()
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

    with TrainingMonitor(model, "replay-compatible") as monitor:
        inputs, targets, sample_ids = adapter.batch_at(26)
        adapter.before_step(26, optimizer)
        monitor.start_step(26, epoch=2, sample_ids=sample_ids)
        loss = nn.functional.mse_loss(model(inputs), targets)
        loss.backward()
        metrics = monitor.collect(loss)
        optimizer.step()

    assert metrics.step == 26
    assert metrics.sample_ids == [18, 4]
    assert metrics.parameters["weight"].weight_norm == 1.0
    assert model.weight.item() == pytest.approx(0.5)
