import json
from pathlib import Path

import pytest
import torch

from trainbisect import DetectorConfig, MonitoringConfig, ReplayBatch, TrainBisect, V3RefinementConfig, monitoring_detector
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import CheckpointIntegrityError, CheckpointManager
from trainbisect.monitoring import MonitoringSchedule
from trainbisect.replay import ReplayContext
from trainbisect.schemas import ParameterMetrics, TrainingMetrics


def test_enhanced_hold_recovery_and_reentry():
    config = MonitoringConfig(mode="adaptive", tiered=True, escalation_steps=2, cooldown_steps=2, recovery_steps=2)
    schedule = MonitoringSchedule()
    assert schedule.collection(config, 1)[0] == "adaptive"
    schedule.observe(config, 1, True, False)
    schedule.observe(config, 2, True, False)
    assert schedule.collection(config, 3) == ("investigation", True)
    schedule.observe(config, 3, False, False)
    schedule.observe(config, 4, False, False)
    assert schedule.collection(config, 5)[0] == "recovery"
    schedule.observe(config, 5, True, False)
    schedule.observe(config, 6, True, False)
    assert schedule.collection(config, 7)[0] == "adaptive"
    schedule.observe(config, 7, True, False)
    assert schedule.collection(config, 8) == ("investigation", True)


def test_v3_records_raw_warning_and_advisory_cooldown_across_restore():
    config = DetectorConfig(mode="v3", v3_refinement=V3RefinementConfig(
        max_learning_rate_jump=8, warning_confirmation_steps=2, warning_cooldown=4))
    detector = AnomalyDetector(config)

    def observe(step, rate):
        data = TrainingMetrics("replay", step, 1, 2.0, {"w": ParameterMetrics(1.0, 0.5)}, learning_rates=[rate])
        return detector.detect(data)

    for step in range(1, 7):
        assert not observe(step, 0.001)
    assert not observe(7, 0.003)
    assert detector.suspicious_signals == ("learning_rate_shift",)
    state = json.loads(json.dumps(detector.state_dict()))
    detector = AnomalyDetector(config)
    detector.load_state_dict(state)
    warning, = observe(8, 0.009)
    assert warning.severity == "warning"
    assert not observe(9, 0.027)
    critical, = observe(10, 0.27)
    assert critical.severity == "critical"


def test_transient_global_collapse_requires_eligible_warm_gradient():
    config = monitoring_detector("balanced")
    for skipped in (False, True):
        detector = AnomalyDetector(config)
        for step in range(1, 7):
            assert not detector.detect(TrainingMetrics("x", step, 1, 2.0, global_grad_norm=0.5))
        reports = detector.detect(TrainingMetrics("x", 7, 1, 1.0, global_grad_norm=1e-11, amp_skipped=skipped))
        assert any(r.severity == "critical" and r.anomaly_type == "vanishing_gradient" for r in reports) == (not skipped)


class Batches:
    def __init__(self, device, fault_step):
        self.device, self.fault_step = device, fault_step

    def batch_at(self, step):
        targets = torch.full((2, 1), float("nan") if step == self.fault_step else 1.0, device=self.device)
        return ReplayBatch(torch.ones_like(targets), targets)

    def before_step(self, step, optimizer):
        pass


@pytest.mark.parametrize("mode", ["lite", "balanced", "full"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_presets_verify_failure_and_tier_status(tmp_path, mode, device):
    torch.manual_seed(53)
    config = monitoring_detector(mode)

    def factory():
        model = torch.nn.Linear(1, 1).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        return ReplayContext(model, optimizer, AnomalyDetector(config), Batches(device, 10),
                             torch.nn.MSELoss(), "preset", scheduler=torch.optim.lr_scheduler.StepLR(optimizer, 3))

    ctx = factory()
    with TrainBisect(ctx.model, ctx.optimizer, ctx.loss_fn, detector=ctx.detector, scheduler=ctx.scheduler,
                     replay_factory=factory, run_dir=tmp_path, run_id="preset", monitoring_mode=mode,
                     checkpoint_interval=4, measure_runtime=True) as run:
        for step in range(1, 11):
            batch = ctx.batch_at(step)
            result = run.step(batch.inputs, batch.targets)
            assert result.should_stop == (step == 10)
        assert run.report.localization_status == "verified"
        assert run.report.localization.first_failing_step == 10
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["monitoring_tier"] == "diagnosis"
    assert status["tier_events"][0]["to"] == ("enhanced" if mode == "full" else "lightweight")
    assert status["monitoring_signals"]["confirmed_faults"] == 1
    assert status["runtime"]["pending_writes"] == 0


def test_streamed_archive_uses_compatible_hash_and_worker_error(tmp_path, monkeypatch):
    model = torch.nn.Linear(5, 3)
    optimizer = torch.optim.AdamW(model.parameters())
    detector = AnomalyDetector()
    manager = CheckpointManager(tmp_path, async_queue_size=1, stream_integrity=True)
    try:
        path = manager.save_async(model, optimizer, detector, 0, None).result()
        manager.flush()
        assert manager.read(path)["step"] == 0
        saved = path.read_bytes()

        def fail(*args, **kwargs):
            raise OSError("simulated writer failure")

        monkeypatch.setattr(torch, "save", fail)
        bad = manager.save_async(model, optimizer, detector, 1, None)
        with pytest.raises(OSError, match="writer failure"):
            bad.result()
        manager.acknowledge(bad)
        assert manager.checkpoint_steps == (0,)
        assert path.read_bytes() == saved
        assert not list(Path(tmp_path).glob("*.tmp"))
        tampered = bytearray(saved)
        tampered[64] ^= 1
        path.write_bytes(tampered)
        with pytest.raises(CheckpointIntegrityError, match="checksum"):
            manager.read(path)
    finally:
        manager.close(raise_errors=False)
