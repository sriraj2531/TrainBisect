import random

import pytest

from trainbisect.checkpoint_index import CheckpointIndex


def create_checkpoint(directory, step):
    path = directory / f"checkpoint_{step:06d}.pt"
    path.touch()
    return path


def test_empty_index(tmp_path):
    index = CheckpointIndex(tmp_path)

    assert len(index) == 0

    with pytest.raises(FileNotFoundError):
        index.nearest(10)


def test_existing_checkpoints(tmp_path):
    for step in (30, 0, 20, 10):
        create_checkpoint(tmp_path, step)

    index = CheckpointIndex(tmp_path)

    assert index.steps == (0, 10, 20, 30)


def test_exact_checkpoint(tmp_path):
    path = create_checkpoint(tmp_path, 20)

    index = CheckpointIndex(tmp_path)

    assert index.nearest(20) == path


def test_nearest_checkpoint(tmp_path):
    for step in (0, 10, 20, 30, 40):
        create_checkpoint(tmp_path, step)

    index = CheckpointIndex(tmp_path)

    assert index.nearest(37).name == (
        "checkpoint_000030.pt"
    )


def test_target_after_last_checkpoint(tmp_path):
    path = create_checkpoint(tmp_path, 50)

    index = CheckpointIndex(tmp_path)

    assert index.nearest(100) == path


def test_target_before_first_checkpoint(tmp_path):
    create_checkpoint(tmp_path, 10)

    index = CheckpointIndex(tmp_path)

    with pytest.raises(FileNotFoundError):
        index.nearest(5)


def test_negative_target(tmp_path):
    index = CheckpointIndex(tmp_path)

    with pytest.raises(ValueError):
        index.nearest(-1)


def test_register_checkpoint(tmp_path):
    index = CheckpointIndex(tmp_path)

    path = create_checkpoint(tmp_path, 25)

    index.register(25, path)

    assert index.steps == (25,)
    assert index.nearest(30) == path


def test_duplicate_registration(tmp_path):
    path = create_checkpoint(tmp_path, 10)

    index = CheckpointIndex(tmp_path)

    index.register(10, path)
    index.register(10, path)

    assert len(index) == 1


def test_out_of_order_registration(tmp_path):
    index = CheckpointIndex(tmp_path)

    for step in (50, 10, 30, 0, 20):
        path = create_checkpoint(tmp_path, step)
        index.register(step, path)

    assert index.steps == (0, 10, 20, 30, 50)


def test_deleted_checkpoint(tmp_path):
    first = create_checkpoint(tmp_path, 0)
    second = create_checkpoint(tmp_path, 10)

    index = CheckpointIndex(tmp_path)

    second.unlink()

    assert index.nearest(15) == first
    assert index.steps == (0,)


def test_remove_checkpoint(tmp_path):
    create_checkpoint(tmp_path, 0)
    create_checkpoint(tmp_path, 10)

    index = CheckpointIndex(tmp_path)

    index.remove(10)

    assert index.steps == (0,)


def test_ignore_invalid_files(tmp_path):
    (tmp_path / "checkpoint_invalid.pt").touch()
    (tmp_path / "checkpoint_000001.tmp").touch()
    (tmp_path / "random.pt").touch()
    (tmp_path / "checkpoint_000002.pt").mkdir()

    create_checkpoint(tmp_path, 0)

    index = CheckpointIndex(tmp_path)

    assert index.steps == (0,)


def test_refresh_discovers_external_checkpoint(tmp_path):
    index = CheckpointIndex(tmp_path)

    path = create_checkpoint(tmp_path, 20)

    index.refresh()

    assert index.nearest(25) == path


def test_register_missing_file(tmp_path):
    index = CheckpointIndex(tmp_path)

    with pytest.raises(FileNotFoundError):
        index.register(
            10,
            tmp_path / "checkpoint_000010.pt",
        )


def test_register_mismatched_step(tmp_path):
    index = CheckpointIndex(tmp_path)

    path = create_checkpoint(tmp_path, 20)

    with pytest.raises(ValueError):
        index.register(10, path)


def test_randomized_lookup_matches_reference(tmp_path):
    rng = random.Random(42)

    steps = sorted(
        rng.sample(range(1, 5000), 100)
    )

    steps.insert(0, 0)

    for step in steps:
        create_checkpoint(tmp_path, step)

    index = CheckpointIndex(tmp_path)

    for _ in range(500):
        target = rng.randint(0, 6000)

        expected = max(
            step for step in steps
            if step <= target
        )

        assert index.nearest(target).name == (
            f"checkpoint_{expected:06d}.pt"
        )