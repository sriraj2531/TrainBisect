"""Build isolated replay objects without a persistent accelerator model copy."""

from collections import defaultdict
from collections.abc import Callable
from copy import deepcopy

import torch
from torch import nn

from .anomaly_detector import AnomalyDetector
from .replay import ReplayContext


def _tensor_copy(tensor: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    copy = tensor.detach().to(device, copy=True)
    if isinstance(tensor, nn.Parameter):
        return nn.Parameter(copy, requires_grad=tensor.requires_grad)
    return copy.requires_grad_(tensor.requires_grad)


def cpu_replay_factory(context: ReplayContext) -> Callable[[], ReplayContext]:
    """Keep registered tensors on CPU until an isolated replay is requested.

    For custom accelerator objects or adapters with mutable state, supply a
    factory that constructs those objects directly on the replay device.
    """
    tensors = {}
    for module in (context.model, context.loss_fn):
        if isinstance(module, nn.Module):
            for tensor in (*module.parameters(), *module.buffers()):
                if tensor.device.type != "cpu":
                    tensors[id(tensor)] = tensor
    if any(type(tensor) not in (torch.Tensor, nn.Parameter) for tensor in tensors.values()):
        raise ValueError("Provide a replay_factory for accelerator tensor subclasses")

    memo = {identity: _tensor_copy(tensor, "cpu") for identity, tensor in tensors.items()}
    devices = [(memo[identity], tensor.device) for identity, tensor in tensors.items()]
    # The manager restores optimizer state before replay executes a training step.
    memo[id(context.optimizer.state)] = defaultdict(dict)
    template = deepcopy((
        context.model, context.optimizer, context.loss_fn,
        context.scheduler, context.training_state,
    ), memo)
    detector_config = context.detector.config
    adapter, run_id, callback = context.adapter, context.run_id, context.replay_step

    def factory() -> ReplayContext:
        replay_memo = {id(tensor): _tensor_copy(tensor, device) for tensor, device in devices}
        model, optimizer, loss_fn, scheduler, training_state = deepcopy(template, replay_memo)
        if scheduler is not None:
            torch.optim.lr_scheduler.LRScheduler.__init__(scheduler, optimizer)
        return ReplayContext(
            model, optimizer, AnomalyDetector(detector_config), adapter, loss_fn, run_id,
            scheduler=scheduler, training_state=training_state, replay_step=callback,
        )

    return factory
