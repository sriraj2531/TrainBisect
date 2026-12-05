
import random

import numpy as np
import pytest
import torch
from torch import nn

from trainbisect.checkpoint import CheckpointManager


class DummyDetector:
    """Test double implementing DetectorState."""

    def __init__(self):
        self.count = 0

    def state_dict(self):
        return {"count": self.count}

    def load_state_dict(self, state):
        self.count = state["count"]


@pytest.fixture
def training_context():

    model = nn.Linear(2, 1)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01
    )

    detector = DummyDetector()

    return model, optimizer, detector


def train_one_step(model, optimizer):

    x = torch.tensor([[1.0, 2.0]])
    y = torch.tensor([[3.0]])

    optimizer.zero_grad()

    loss = nn.MSELoss()(model(x), y)

    loss.backward()

    optimizer.step()

    return loss.item()


def test_checkpoint_save(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    model, optimizer, detector = training_context

    detector.count = 5

    path = manager.save(
        model,
        optimizer,
        detector,
        step=25,
        first_anomaly=None
    )

    assert path.exists()

    assert path.name == "checkpoint_000025.pt"

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    assert checkpoint["step"] == 25

    assert checkpoint["first_anomaly"] is None

    assert checkpoint["detector_state_dict"] == {
        "count": 5
    }

    assert checkpoint["format_version"] == 1

    assert checkpoint["model_training"] is True

    assert "python_rng_state" in checkpoint

    assert "numpy_rng_state" in checkpoint

    assert "torch_rng_state" in checkpoint

    assert not list(tmp_path.glob("*.tmp"))


def test_initial_checkpoint(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    path = manager.save(
        *training_context,
        step=0,
        first_anomaly=None
    )

    assert path.exists()

    assert path.name == "checkpoint_000000.pt"


def test_model_restoration(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    model, optimizer, detector = training_context

    original_state = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    path = manager.save(
        model,
        optimizer,
        detector,
        step=0,
        first_anomaly=None
    )

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(100)

    manager.restore(
        path,
        model,
        optimizer,
        detector
    )

    for name, value in model.state_dict().items():

        assert torch.equal(
            value,
            original_state[name]
        )


def test_optimizer_restoration(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    model, optimizer, detector = training_context

    train_one_step(model, optimizer)

    original_state = {
        parameter: {
            key: value.clone()
            if torch.is_tensor(value)
            else value
            for key, value in state.items()
        }
        for parameter, state in optimizer.state.items()
    }

    path = manager.save(
        model,
        optimizer,
        detector,
        step=1,
        first_anomaly=None
    )

    train_one_step(model, optimizer)

    optimizer.param_groups[0]["lr"] = 0.5

    manager.restore(
        path,
        model,
        optimizer,
        detector
    )

    assert optimizer.param_groups[0]["lr"] == 0.01

    for parameter, state in original_state.items():

        restored = optimizer.state[parameter]

        for key, value in state.items():

            if torch.is_tensor(value):
                assert torch.equal(
                    restored[key],
                    value
                )
            else:
                assert restored[key] == value


def test_detector_restoration(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    model, optimizer, detector = training_context

    detector.count = 10

    path = manager.save(
        model,
        optimizer,
        detector,
        step=25,
        first_anomaly=20
    )

    detector.count = 100

    step, anomaly = manager.restore(
        path,
        model,
        optimizer,
        detector
    )

    assert detector.count == 10

    assert step == 25

    assert anomaly == 20


def test_rng_restoration(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    path = manager.save(
        *training_context,
        step=0,
        first_anomaly=None
    )

    python_expected = random.random()

    numpy_expected = np.random.rand(5)

    torch_expected = torch.rand(5)

    # Advance all random number generators.
    random.random()
    np.random.rand(10)
    torch.rand(10)

    manager.restore(
        path,
        *training_context
    )

    assert random.random() == python_expected

    assert np.array_equal(
        np.random.rand(5),
        numpy_expected
    )

    assert torch.equal(
        torch.rand(5),
        torch_expected
    )


def test_model_mode_restoration(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    model, optimizer, detector = training_context

    model.eval()

    path = manager.save(
        model,
        optimizer,
        detector,
        step=0,
        first_anomaly=None
    )

    model.train()

    assert model.training is True

    manager.restore(
        path,
        model,
        optimizer,
        detector
    )

    assert model.training is False


@pytest.mark.parametrize(
    "target, expected",
    [
        (0, 0),
        (17, 0),
        (25, 25),
        (49, 25),
        (73, 50),
        (100, 100),
        (150, 100)
    ]
)
def test_nearest_checkpoint(
    tmp_path,
    training_context,
    target,
    expected
):

    manager = CheckpointManager(tmp_path)

    for step in [0, 25, 50, 75, 100]:

        manager.save(
            *training_context,
            step=step,
            first_anomaly=None
        )

    path = manager.nearest_checkpoint(target)

    assert path.name == (
        f"checkpoint_{expected:06d}.pt"
    )


def test_missing_checkpoint(tmp_path):

    manager = CheckpointManager(tmp_path)

    with pytest.raises(FileNotFoundError):

        manager.nearest_checkpoint(50)


def test_restore_missing_file(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    with pytest.raises(FileNotFoundError):

        manager.restore(
            tmp_path / "missing.pt",
            *training_context
        )


def test_invalid_interval(tmp_path):

    with pytest.raises(ValueError):

        CheckpointManager(
            tmp_path,
            interval=0
        )


def test_negative_checkpoint_step(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    with pytest.raises(ValueError):

        manager.save(
            *training_context,
            step=-1,
            first_anomaly=None
        )


def test_negative_target_step(tmp_path):

    manager = CheckpointManager(tmp_path)

    with pytest.raises(ValueError):

        manager.nearest_checkpoint(-1)


def test_invalid_anomaly_step(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    with pytest.raises(ValueError):

        manager.save(
            *training_context,
            step=25,
            first_anomaly=30
        )


def test_unsupported_checkpoint_version(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    path = manager.save(
        *training_context,
        step=0,
        first_anomaly=None
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    checkpoint["format_version"] = 999

    torch.save(checkpoint, path)

    with pytest.raises(
        ValueError,
        match="Unsupported checkpoint format"
    ):

        manager.restore(
            path,
            *training_context
        )


def test_incomplete_checkpoint(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    path = manager.save(
        *training_context,
        step=0,
        first_anomaly=None
    )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    del checkpoint["torch_rng_state"]

    torch.save(checkpoint, path)

    with pytest.raises(
        ValueError,
        match="Incomplete checkpoint"
    ):

        manager.restore(
            path,
            *training_context
        )


def test_nearest_ignores_invalid_filenames(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    manager.save(
        *training_context,
        step=25,
        first_anomaly=None
    )

    (tmp_path / "checkpoint_invalid.pt").touch()

    (tmp_path / "checkpoint_000050.tmp").touch()

    path = manager.nearest_checkpoint(100)

    assert path.name == "checkpoint_000025.pt"


def test_failed_save_preserves_checkpoint(
    tmp_path,
    training_context,
    monkeypatch
):

    manager = CheckpointManager(tmp_path)

    path = manager.save(
        *training_context,
        step=0,
        first_anomaly=None
    )

    original_bytes = path.read_bytes()

    def failing_save(obj, destination):

        Path(destination).write_bytes(b"partial")

        raise OSError("Simulated save failure")

    from pathlib import Path

    monkeypatch.setattr(
        torch,
        "save",
        failing_save
    )

    with pytest.raises(OSError):

        manager.save(
            *training_context,
            step=0,
            first_anomaly=None
        )

    assert path.read_bytes() == original_bytes

    assert not list(tmp_path.glob("*.tmp"))


def test_deterministic_training_after_restore(
    tmp_path,
    training_context
):

    manager = CheckpointManager(tmp_path)

    model, optimizer, detector = training_context

    train_one_step(model, optimizer)

    path = manager.save(
        model,
        optimizer,
        detector,
        step=1,
        first_anomaly=None
    )

    def stochastic_step():

        x = torch.rand(4, 2)

        y = torch.rand(4, 1)

        optimizer.zero_grad()

        loss = nn.MSELoss()(model(x), y)

        loss.backward()

        optimizer.step()

        return loss.item()

    original_loss = stochastic_step()

    original_parameters = {
        name: value.clone()
        for name, value in model.state_dict().items()
    }

    manager.restore(
        path,
        model,
        optimizer,
        detector
    )

    replayed_loss = stochastic_step()

    assert replayed_loss == original_loss

    for name, value in model.state_dict().items():

        assert torch.equal(
            value,
            original_parameters[name]
        )
