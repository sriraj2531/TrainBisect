"""Regression tests for checkpoint integrity, storage, and asynchronous writes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from zipfile import ZipFile

import numpy as np
import pytest
import torch

import trainbisect.checkpoint as checkpoint_module
from trainbisect.anomaly_detector import AnomalyDetector
from trainbisect.checkpoint import (
    CheckpointBudgetError,
    CheckpointIntegrityError,
    CheckpointManager,
    CheckpointReplayDistanceError,
    LegacyCheckpointError,
    MissingCheckpointManifestError,
)


@pytest.fixture
def training_context():
    model = torch.nn.Linear(2, 1, dtype=torch.float64)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    return model, optimizer, AnomalyDetector()


def test_embedded_manifest_detects_corruption_before_deserialization(tmp_path, training_context, monkeypatch):
    manager = CheckpointManager(tmp_path, cache_max_entries=2)
    path = manager.save(*training_context, 0, None)
    manager.read(path)

    with ZipFile(path) as archive:
        assert b"sha256" in archive.comment
        offset = archive.getinfo(next(name for name in archive.namelist() if name.endswith("/data.pkl"))).header_offset
    damaged = bytearray(path.read_bytes())
    damaged[offset + 25] ^= 1
    path.write_bytes(damaged)

    def unexpected_load(*args, **kwargs):
        pytest.fail("Corruption must be rejected before decoding")

    monkeypatch.setattr(torch, "load", unexpected_load)
    with pytest.raises(CheckpointIntegrityError, match="checksum mismatch"):
        manager.restore(path, *training_context)
    assert manager.cache_statistics()["entries"] == 0


def test_restoration_rejects_new_payload_without_manifest(tmp_path, training_context):
    manager = CheckpointManager(tmp_path)
    path = manager.save(*training_context, 0, None)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    torch.save(payload, path)

    with pytest.raises(MissingCheckpointManifestError):
        manager.restore(path, *training_context, trusted_legacy=True)


def test_legacy_numpy_rng_requires_explicit_trust(tmp_path, training_context):
    manager = CheckpointManager(tmp_path, cache_max_entries=2)
    path = manager.save(*training_context, 0, None)
    legacy = manager.read(path)
    assert isinstance(legacy["numpy_rng_state"][1], np.ndarray)
    del legacy["integrity_manifest_version"]
    torch.save(legacy, path)

    with pytest.raises(LegacyCheckpointError):
        manager.restore(path, *training_context)
    assert manager.restore(path, *training_context, trusted_legacy=True) == (0, None)
    with pytest.raises(LegacyCheckpointError):
        manager.restore(path, *training_context)


def test_legacy_non_zip_is_only_decoded_after_explicit_trust(tmp_path, training_context, monkeypatch):
    manager = CheckpointManager(tmp_path)
    path = manager.save(*training_context, 0, None)
    legacy = manager.read(path)
    del legacy["integrity_manifest_version"]
    torch.save(legacy, path, _use_new_zipfile_serialization=False)
    load = torch.load
    calls = []

    def record_load(*args, **kwargs):
        calls.append(kwargs["weights_only"])
        return load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", record_load)
    with pytest.raises(LegacyCheckpointError):
        manager.read(path)
    assert calls == []
    assert manager.read(path, trusted_legacy=True)["step"] == 0
    assert calls == [False]


def test_failed_manifest_write_keeps_previous_verified_snapshot(tmp_path, training_context, monkeypatch):
    manager = CheckpointManager(tmp_path)
    path = manager.save(*training_context, 0, None)
    original = path.read_bytes()

    def interrupt(path, step, protected):
        path.write_bytes(b"interrupted")
        raise OSError("Interrupted integrity write")

    monkeypatch.setattr(checkpoint_module, "_seal_archive", interrupt)
    with pytest.raises(OSError, match="Interrupted integrity write"):
        manager.save(*training_context, 0, None)

    assert path.read_bytes() == original
    assert manager.read(path)["step"] == 0
    assert not list(tmp_path.glob("*.tmp"))


def test_retention_preserves_anchor_pinned_and_anomalous_evidence(tmp_path, training_context):
    manager = CheckpointManager(tmp_path, max_checkpoints=4)
    anchor = manager.save(*training_context, 0, None)
    predecessor = manager.save(*training_context, 2, None)
    manager.save(*training_context, 4, None)
    anomaly = manager.save(*training_context, 6, 5)
    original_predecessor = predecessor.read_bytes()
    assert manager.protect(2) == predecessor
    assert predecessor.read_bytes() == original_predecessor

    reopened = CheckpointManager(tmp_path, max_checkpoints=4)
    newest = reopened.save(*training_context, 8, None)
    assert reopened.checkpoint_steps == (0, 2, 6, 8)
    assert reopened.last_checkpoint_stats["evicted_steps"] == (4,)
    stats = reopened.storage_statistics()
    assert stats["evicted_count"] == 1
    assert stats["protected_steps"] == (0, 2, 6)
    assert stats["bytes"] == sum(path.stat().st_size for path in (anchor, predecessor, anomaly, newest))


def test_exhausted_budget_keeps_previous_checkpoints(tmp_path, training_context):
    manager = CheckpointManager(tmp_path)
    anchor = manager.save(*training_context, 0, None)
    routine = manager.save(*training_context, 2, None)
    previous = {path: path.read_bytes() for path in (anchor, routine)}
    limited = CheckpointManager(tmp_path, storage_budget_bytes=anchor.stat().st_size)

    with pytest.raises(CheckpointBudgetError, match="protected evidence"):
        limited.save(*training_context, 4, None)
    assert limited.checkpoint_steps == (0, 2)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == previous


@pytest.mark.parametrize("failure", ["eviction", "publication"])
def test_failed_retention_commit_restores_staged_checkpoints(tmp_path, training_context, monkeypatch, failure):
    original = CheckpointManager(tmp_path)
    previous = {original.save(*training_context, step, None) for step in (0, 2, 4, 6)}
    limited = CheckpointManager(tmp_path, max_checkpoints=3)
    replace = Path.replace

    def interrupt(source, target):
        if (
            failure == "eviction" and source.name == "checkpoint_000004.pt"
            or failure == "publication" and target.name == "checkpoint_000008.pt"
        ):
            raise PermissionError("Interrupted retention commit")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(PermissionError, match="Interrupted retention commit"):
            limited.save(*training_context, 8, None)
    assert set(tmp_path.iterdir()) == previous
    assert limited.checkpoint_steps == (0, 2, 4, 6)
    assert limited.storage_statistics()["evicted_count"] == 0
    assert limited.save(*training_context, 8, None).is_file()
    assert limited.checkpoint_steps == (0, 6, 8)


def test_maximum_replay_distance_and_deleted_checkpoint_fallback(tmp_path, training_context):
    manager = CheckpointManager(tmp_path, max_replay_distance=3)
    anchor = manager.save(*training_context, 0, None)
    recent = manager.save(*training_context, 4, None)
    assert manager.nearest_checkpoint(7) == recent
    with pytest.raises(CheckpointReplayDistanceError, match="limit 3"):
        manager.nearest_checkpoint(8)

    recent.unlink()
    assert manager.nearest_checkpoint(3) == anchor
    with pytest.raises(CheckpointReplayDistanceError):
        manager.nearest_checkpoint(7)
    assert manager.checkpoint_steps == (0,)


def test_async_capture_is_immutable_and_full_precision(tmp_path, training_context, monkeypatch):
    original_save = torch.save
    started = Event()
    release = Event()

    def delayed_save(checkpoint, destination):
        started.set()
        assert release.wait(10)
        original_save(checkpoint, destination)

    monkeypatch.setattr(torch, "save", delayed_save)
    manager = CheckpointManager(tmp_path, async_queue_size=1)
    model = training_context[0]
    expected = model.weight.detach().clone()
    extra_tensor = torch.tensor([1.0000000001], dtype=torch.float64)
    try:
        future = manager.save_async(*training_context, 0, None, extra_state={"nested": [extra_tensor]})
        assert started.wait(10)
        with torch.no_grad():
            model.weight.fill_(0)
            extra_tensor.fill_(0)
        release.set()
        saved = manager.read(future.result(timeout=10))
        assert torch.equal(saved["model_state_dict"]["weight"], expected)
        snapshot = saved["extra_state"]["nested"][0]
        assert snapshot.device.type == "cpu"
        assert snapshot.dtype == torch.float64
        assert snapshot.item() == 1.0000000001
    finally:
        release.set()
        manager.close()


def test_async_failure_can_be_acknowledged_and_retry_stays_usable(tmp_path, training_context, monkeypatch):
    save = torch.save

    def fail(checkpoint, destination):
        raise OSError("Persistence error")

    manager = CheckpointManager(tmp_path, async_queue_size=1)
    try:
        monkeypatch.setattr(torch, "save", fail)
        first = manager.save_async(*training_context, 0, None)
        with pytest.raises(OSError, match="Persistence error"):
            first.result(timeout=10)
        manager.acknowledge(first)

        monkeypatch.setattr(torch, "save", save)
        second = manager.save_async(*training_context, 0, None)
        manager.flush()
        assert manager.read(second.result())["step"] == 0
    finally:
        manager.close()


def test_async_queue_waits_for_capacity_before_capturing(tmp_path, training_context, monkeypatch):
    manager = CheckpointManager(tmp_path, async_queue_size=1)
    original_persist = manager._persist
    original_capture = manager._capture
    started = Event()
    release = Event()
    submitted = Event()
    captured_second = Event()

    def wait_for_release(checkpoint, *args):
        if checkpoint["step"] == 0:
            started.set()
            assert release.wait(10)
        return original_persist(checkpoint, *args)

    def mark_capture(*args, **kwargs):
        if args[3] == 1:
            captured_second.set()
        return original_capture(*args, **kwargs)

    def submit_second():
        submitted.set()
        return manager.save_async(*training_context, 1, None)

    monkeypatch.setattr(manager, "_persist", wait_for_release)
    monkeypatch.setattr(manager, "_capture", mark_capture)
    try:
        first = manager.save_async(*training_context, 0, None)
        assert started.wait(10)
        with ThreadPoolExecutor(max_workers=1) as caller:
            pending = caller.submit(submit_second)
            try:
                assert submitted.wait(10)
                assert not captured_second.wait(0.1)
            finally:
                release.set()
            second = pending.result(timeout=10)
        assert first.result(timeout=10).is_file()
        assert second.result(timeout=10).is_file()
        assert captured_second.is_set()
    finally:
        release.set()
        manager.close()


def test_restore_warns_when_environment_changes(tmp_path, training_context, monkeypatch):
    manager = CheckpointManager(tmp_path)
    path = manager.save(*training_context, 0, None)
    changed = checkpoint_module.collect_replay_environment()
    changed["torch_version"] = "changed release"
    monkeypatch.setattr(checkpoint_module, "collect_replay_environment", lambda: changed)

    with pytest.warns(RuntimeWarning, match="torch_version"):
        assert manager.restore(path, *training_context) == (0, None)


def test_sparse_snapshot_can_be_restored_with_cache_enabled(tmp_path, training_context):
    manager = CheckpointManager(tmp_path, cache_max_entries=2)
    tensor = torch.sparse_coo_tensor(torch.tensor([[0, 2]]), torch.tensor([1.0, 3.0]), (4,))
    path = manager.save(*training_context, 0, None, extra_state={"sparse": tensor})

    restored = {}
    manager.restore(path, *training_context, extra_state_loader=restored.update)
    torch.testing.assert_close(restored["sparse"], tensor)
