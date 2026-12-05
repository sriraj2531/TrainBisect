import torch
from torch import nn

from trainbisect.checkpoint import CheckpointManager
from trainbisect.replay import ReplayEngine
from trainbisect.contracts import ReplayResult


def test_pytorch_training():

    model = nn.Linear(1, 1)

    with torch.no_grad():
        model.weight.fill_(0.5)
        model.bias.fill_(0.1)

    x = torch.tensor([[2.0]])
    y = torch.tensor([[4.0]])

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.01
    )

    criterion = nn.MSELoss()

    optimizer.zero_grad()

    loss_before = criterion(model(x), y)

    loss_before.backward()

    optimizer.step()

    with torch.no_grad():
        loss_after = criterion(model(x), y)

    assert loss_after.item() < loss_before.item()


def test_rng_restoration():

    torch.manual_seed(42)

    state = torch.get_rng_state()

    original = torch.rand(5)

    torch.set_rng_state(state)

    replayed = torch.rand(5)

    assert torch.equal(original, replayed)


def test_replay_result():

    result = ReplayResult(
        requested_step=100,
        last_completed_step=100,
        first_anomaly=73,
        replayed_steps=25
    )

    assert result.failed is True


def test_checkpoint_interface(tmp_path):

    manager = CheckpointManager(tmp_path)

    assert manager.interval == 25

    engine = ReplayEngine(
        manager,
        context_factory=lambda: None
    )

    assert engine.checkpoint_manager is manager
    
def test_replay_result_without_anomaly():

    result = ReplayResult(
        requested_step=100,
        last_completed_step=100,
        first_anomaly=None,
        replayed_steps=100
    )

    assert result.failed is False