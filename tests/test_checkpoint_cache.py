import pytest
import torch

from trainbisect.checkpoint_cache import (
    CheckpointCache,
    estimate_size,
)


def create_checkpoint(directory, step):
    path = directory / f"checkpoint_{step:06d}.pt"

    torch.save(
        {
            "step": step,
            "weights": torch.tensor(
                [float(step)]
            ),
        },
        path,
    )

    return path


def loader(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


def test_cache_initial_state():
    cache = CheckpointCache()

    assert len(cache) == 0
    assert cache.current_bytes == 0
    assert cache.hit_rate == 0.0


def test_cache_miss(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    result = cache.get(path, loader)

    assert result["step"] == 10
    assert cache.misses == 1
    assert cache.hits == 0
    assert len(cache) == 1


def test_cache_hit(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    cache.get(path, loader)
    cache.get(path, loader)

    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.hit_rate == 0.5


def test_cache_avoids_repeated_loading(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    calls = []

    def counted_loader(path):
        calls.append(path)
        return loader(path)

    for _ in range(5):
        cache.get(path, counted_loader)

    assert len(calls) == 1
    assert cache.hits == 4


def test_lru_eviction(tmp_path):
    cache = CheckpointCache(max_entries=2)

    first = create_checkpoint(tmp_path, 10)
    second = create_checkpoint(tmp_path, 20)
    third = create_checkpoint(tmp_path, 30)

    cache.get(first, loader)
    cache.get(second, loader)
    cache.get(third, loader)

    assert len(cache) == 2
    assert cache.evictions == 1

    cache.get(first, loader)

    assert cache.misses == 4


def test_recent_access_updates_order(tmp_path):
    cache = CheckpointCache(max_entries=2)

    first = create_checkpoint(tmp_path, 10)
    second = create_checkpoint(tmp_path, 20)
    third = create_checkpoint(tmp_path, 30)

    cache.get(first, loader)
    cache.get(second, loader)

    cache.get(first, loader)
    cache.get(third, loader)

    hits = cache.hits

    cache.get(first, loader)

    assert cache.hits == hits + 1


def test_snapshot_isolation_on_miss(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    first = cache.get(path, loader)

    first["weights"].add_(100)

    second = cache.get(path, loader)

    assert second["weights"].item() == 10


def test_snapshot_isolation_on_hit(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    cache.get(path, loader)

    second = cache.get(path, loader)
    second["weights"].zero_()

    third = cache.get(path, loader)

    assert third["weights"].item() == 10


def test_deleted_checkpoint_invalidates_cache(
    tmp_path,
):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    cache.get(path, loader)

    path.unlink()

    with pytest.raises(FileNotFoundError):
        cache.get(path, loader)

    assert len(cache) == 0


def test_replaced_checkpoint_invalidates_cache(
    tmp_path,
):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    cache.get(path, loader)

    replacement = tmp_path / "replacement.pt"

    torch.save(
        {
            "step": 10,
            "weights": torch.tensor(
                [99.0, 100.0]
            ),
        },
        replacement,
    )

    replacement.replace(path)

    result = cache.get(path, loader)

    assert result["weights"][0].item() == 99
    assert cache.misses == 2


def test_explicit_invalidation(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    cache.get(path, loader)
    cache.invalidate(path)

    assert len(cache) == 0
    assert cache.current_bytes == 0


def test_clear_cache(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    cache.get(path, loader)
    cache.clear()

    assert len(cache) == 0
    assert cache.current_bytes == 0


def test_disabled_cache(tmp_path):
    path = create_checkpoint(tmp_path, 10)

    cache = CheckpointCache(max_entries=0)

    cache.get(path, loader)
    cache.get(path, loader)

    assert len(cache) == 0
    assert cache.hits == 0
    assert cache.misses == 2


def test_oversized_checkpoint(tmp_path):
    path = create_checkpoint(tmp_path, 10)

    cache = CheckpointCache(max_bytes=1)

    result = cache.get(path, loader)

    assert result["step"] == 10
    assert len(cache) == 0


def test_memory_budget(tmp_path):
    first = create_checkpoint(tmp_path, 10)
    second = create_checkpoint(tmp_path, 20)

    budget = estimate_size(loader(first))

    cache = CheckpointCache(
        max_entries=10,
        max_bytes=budget,
    )

    cache.get(first, loader)
    cache.get(second, loader)

    assert cache.current_bytes <= budget
    assert len(cache) == 1


def test_invalid_entry_limit():
    with pytest.raises(ValueError):
        CheckpointCache(max_entries=-1)


def test_invalid_byte_limit():
    with pytest.raises(ValueError):
        CheckpointCache(max_bytes=-1)


def test_reset_statistics(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    cache.get(path, loader)
    cache.get(path, loader)

    cache.reset_statistics()

    assert cache.hits == 0
    assert cache.misses == 0
    assert cache.evictions == 0
    assert len(cache) == 1


def test_failed_load_not_cached(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    def failing_loader(path):
        raise RuntimeError("Loading failed")

    with pytest.raises(RuntimeError):
        cache.get(path, failing_loader)

    assert len(cache) == 0
    assert cache.current_bytes == 0


def test_checkpoint_changes_during_load(tmp_path):
    path = create_checkpoint(tmp_path, 10)
    cache = CheckpointCache()

    def changing_loader(path):
        snapshot = loader(path)

        path.write_bytes(b"changed")

        return snapshot

    with pytest.raises(
        RuntimeError,
        match="changed during loading",
    ):
        cache.get(path, changing_loader)

    assert len(cache) == 0