"""Check replay against real PyTorch accumulation, clipping and AMP updates."""

import math
from copy import deepcopy

import pytest
import torch

from trainbisect.anomaly_detector import AnomalyDetector, DetectorConfig
from trainbisect.checkpoint import CheckpointManager, CheckpointReplayDistanceError
from trainbisect.monitor import TrainingMonitor
from trainbisect.replay import (
    ReplayBatch, ReplayContext, ReplayEngine, gradient_norm, preserve_cpu_rng, run_training_attempt,
)
from trainbisect.replay_provenance import fingerprint_replay_context
from trainbisect.state_fingerprint import fingerprint_state
from trainbisect.training_state import TrainingState


pytestmark = pytest.mark.skipif(not hasattr(torch.amp, "GradScaler"), reason="Unified torch.amp.GradScaler unavailable")


@pytest.fixture(autouse=True)
def deterministic_torch_rng():
    with preserve_cpu_rng():
        torch.manual_seed(47)
        yield


class Counter:
    def __init__(self):
        self.value = 0

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]


class Stream(Counter):
    def __init__(self, device):
        super().__init__()
        self.inputs = torch.tensor([[0.2, 0.1], [-0.2, 0.2], [0.4, -0.3], [-0.5, -0.1]], device=device)
        self.targets = torch.zeros(4, 1, device=device)

    def before_step(self, step, optimizer):
        self.value += 1
        assert self.value == step

    def batch_at(self, step):
        return ReplayBatch(self.inputs * step, self.targets, micro_batch_id=f"micro-{step}")


def _amp_accumulation_step(context, batch, step, observe):
    state = context.training_state
    scaler = state.scaler
    optimizer = context.optimizer
    model = context.model
    device = batch.inputs.device
    dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
    if state.accumulation_step == 0:
        optimizer.zero_grad(set_to_none=True)
    jitter = 1 + torch.rand((), device=device, generator=state.generators["jitter"]) / 10
    with torch.autocast(device_type=device.type, dtype=dtype):
        predictions = model(batch.inputs * jitter)
        loss = context.loss_fn(predictions, batch.targets)
    scaler.scale(loss / 2).backward()

    boundary = state.accumulation_step == 1
    before_clip = after_clip = None
    if step == 3:
        # Overflow can occur before the boundary where GradScaler skips.
        next(model.parameters()).grad.fill_(float("inf"))
    if boundary:
        scaler.unscale_(optimizer)
        if step != 4:
            before_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.15)
            after_clip = gradient_norm(model)
    scale = 1.0 if boundary else scaler.get_scale()
    observation = observe(
        loss, optimizer_update=boundary, amp_skipped=step == 4,
        pre_clip_grad_norm=before_clip, post_clip_grad_norm=after_clip,
        gradient_scale=scale, predictions=predictions,
    )
    measured = math.hypot(*(row.gradient_norm for row in observation.metrics.parameters.values()))
    assert measured == pytest.approx(gradient_norm(model) / scale)
    if not observation.should_stop:
        if boundary:
            scaler.step(optimizer)
            scale_before_update = scaler.get_scale()
            scaler.update()
            if scaler.get_scale() >= scale_before_update:
                context.scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        state.custom["examples"].value += len(batch.inputs)


def _context(device, *, replay_step=_amp_accumulation_step, optimized=False):
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 3), torch.nn.BatchNorm1d(3), torch.nn.ReLU(),
        torch.nn.Dropout(0.25), torch.nn.Linear(3, 1),
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    adapter = Stream(device)
    config = DetectorConfig(mode="v1")
    if optimized:
        from trainbisect import CalibrationConfig, MonitoringConfig, V3RefinementConfig

        phase3 = optimized == "phase3"
        config = DetectorConfig(
            mode="v3", monitoring=MonitoringConfig(mode="adaptive", batch_activation_checks=phase3),
            v3_calibration=None if phase3 else CalibrationConfig(),
            v3_refinement=V3RefinementConfig() if phase3 else None,
        )
    return ReplayContext(
        model, optimizer, AnomalyDetector(config), adapter,
        torch.nn.MSELoss(), "amp-accumulation", scheduler=torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.95),
        training_state=TrainingState(
            scaler=torch.amp.GradScaler(device.type, init_scale=32, growth_interval=1),
            generators={"jitter": torch.Generator(device=device).manual_seed(71)},
            sampler=adapter, custom={"examples": Counter()},
        ),
        replay_step=replay_step,
    )


def _save(manager, context, step):
    return manager.save(
        context.model, context.optimizer, context.detector, step, None,
        scheduler=context.scheduler, training_state=context.training_state,
    )


class RecordingReplay(ReplayEngine):
    def __init__(self, manager, context_factory):
        super().__init__(manager, context_factory)
        self.observations = []

    def _on_observation(self, observation):
        self.observations.append(observation)


@pytest.mark.parametrize("device_name", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
@pytest.mark.parametrize("optimized", [False, True, "phase3"], ids=["reference", "optimized", "phase3"])
def test_amp_clipping_dropout_batchnorm_and_partial_accumulation_replay(tmp_path, device_name, optimized):
    device = torch.device(device_name)
    live = _context(device, optimized=optimized)
    manager = CheckpointManager(tmp_path, cache_max_entries=2)
    _save(manager, live, 0)
    observations = []
    with TrainingMonitor(live.model, live.run_id, retain_history=False) as monitor:
        for step in range(1, 7):
            parameters_before = [parameter.detach().clone() for parameter in live.model.parameters()]
            scheduler_before = live.scheduler.last_epoch
            live.adapter.before_step(step, live.optimizer)
            observations.append(run_training_attempt(live, live.batch_at(step), step, monitor))
            if step == 3:
                path = _save(manager, live, step)
                assert live.training_state.accumulation_step == 1
                assert any(parameter.grad is not None for parameter in live.model.parameters())
                expected = fingerprint_replay_context(live)
                with preserve_cpu_rng():
                    restored = _context(device, optimized=optimized)
                    assert manager.restore(
                        path, restored.model, restored.optimizer, restored.detector,
                        scheduler=restored.scheduler, training_state=restored.training_state,
                    ) == (3, None)
                    assert fingerprint_replay_context(restored) == expected
            if step == 4:
                assert all(torch.equal(before, after) for before, after in zip(parameters_before, live.model.parameters()))
                assert live.scheduler.last_epoch == scheduler_before

    assert not any(item.should_stop for item in observations)
    assert [item.metrics.micro_batch_id for item in observations] == [f"micro-{step}" for step in range(1, 7)]
    assert [item.metrics.accumulation_step for item in observations] == [1, 2, 1, 2, 1, 2]
    assert [item.metrics.optimizer_updated for item in observations] == [False, True, False, False, False, True]
    assert [item.metrics.optimizer_updates for item in observations] == [0, 1, 1, 1, 1, 2]
    assert [item.metrics.amp_skipped for item in observations] == [False, False, False, True, False, False]
    assert [item.metrics.amp_overflow_pending for item in observations] == [None, None, True, None, None, None]
    assert observations[1].metrics.pre_clip_grad_norm > 0.15
    assert observations[1].metrics.post_clip_grad_norm == pytest.approx(0.15, abs=1e-6)
    assert live.training_state.optimizer_updates == 2
    assert live.training_state.scaler.get_scale() == 64

    contexts = []

    def factory():
        context = _context(device, optimized=optimized)
        contexts.append(context)
        return context

    replay = RecordingReplay(manager, factory)
    for from_initial, offset in [(True, 0), (False, 3)]:
        replay.observations.clear()
        result = replay.replay_to(6, from_initial=from_initial)
        assert not result.failed and result.last_completed_step == 6
        assert result.replayed_steps == 6 - offset
        assert [item.metrics.to_dict() for item in replay.observations] == [
            item.metrics.to_dict() for item in observations[offset:]
        ]
        assert fingerprint_replay_context(contexts[-1]) == fingerprint_replay_context(live)

    snapshot = deepcopy(live.training_state.state_dict(live.model))
    with replay.prepare_step(4) as prepared:
        first, second = prepared.evaluate(), prepared.evaluate()
        assert first.metrics.to_dict() == second.metrics.to_dict() == observations[3].metrics.to_dict()
        assert not first.should_stop
    assert fingerprint_state(snapshot) == fingerprint_state(live.training_state.state_dict(live.model))


def test_callback_does_not_suppress_independent_hard_failure():
    def callback(context, batch, step, observe):
        predictions = context.model(batch.inputs)
        loss = context.loss_fn(predictions, batch.targets)
        context.training_state.scaler.scale(loss).backward()
        next(context.model.parameters()).grad.fill_(float("inf"))
        context.training_state.scaler.unscale_(context.optimizer)
        observe(float("nan"), amp_skipped=True)

    live = _context(torch.device("cpu"), replay_step=callback)
    with TrainingMonitor(live.model, live.run_id, retain_history=False) as monitor:
        observation = run_training_attempt(live, live.batch_at(1), 1, monitor)
    assert observation.should_stop
    assert "non_finite_loss" in {item.anomaly_type for item in observation.anomalies}
    assert "non_finite_gradient" not in {item.anomaly_type for item in observation.anomalies}
    assert live.training_state.optimizer_updates == 0


def test_callback_requires_exactly_one_observation():
    context = _context(torch.device("cpu"), replay_step=lambda *args: None)
    with TrainingMonitor(context.model, context.run_id, retain_history=False) as monitor:
        with pytest.raises(RuntimeError, match="did not record an observation"):
            run_training_attempt(context, context.batch_at(1), 1, monitor)


def test_replay_distance_bounds_anchor_and_prepared_step(tmp_path):
    def factory():
        return _context(torch.device("cpu"))

    manager = CheckpointManager(tmp_path, max_replay_distance=1)
    live = factory()
    _save(manager, live, 0)
    replay = RecordingReplay(manager, factory)
    assert replay.replay_to(1, from_initial=True).replayed_steps == 1
    replay.observations.clear()

    with pytest.raises(CheckpointReplayDistanceError, match="target 2"):
        replay.replay_to(2, from_initial=True)
    with pytest.raises(CheckpointReplayDistanceError, match="target 2"):
        with replay.prepare_step(2):
            pytest.fail("Prepared replay exceeded its distance limit")
    assert not replay.observations
