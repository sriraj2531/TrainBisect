"""Measure per-row losses and gradients without changing the training state."""

from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.func import functional_call, grad, vmap
from torch.nn.modules import module as nn_module

from .monitor import tensor_norm_and_flags
from .replay import ReplayBatch, preserve_cpu_rng


class AnalysisUnavailable(ValueError):
    """The batch cannot be investigated with the supported loss interface."""


GradientReading = tuple[float, bool, bool]


@dataclass
class SampleReadings:
    losses: list[float]
    gradients: list[dict[str, GradientReading]]
    measured_rows: set[int]
    selected_rows: int
    method: str
    budget_exhausted: bool = False


# An unknown module may couple rows, update buffers, or consume randomness.
_ROW_LOCAL_MODULES = {
    nn.Sequential, nn.Identity, nn.Linear, nn.Flatten,
    nn.Conv1d, nn.Conv2d, nn.Conv3d,
    nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d,
    nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d,
    nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d,
    nn.ReLU, nn.ReLU6, nn.Sigmoid, nn.Tanh, nn.GELU, nn.SiLU,
}
_BATCH_NORM_MODULES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)
_DROPOUT_MODULES = {nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout}
_ROW_LOCAL_LOSSES = {
    nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss,
    nn.CrossEntropyLoss, nn.NLLLoss, nn.BCEWithLogitsLoss,
}


def batch_norm_uses_batch_statistics(module: nn.Module) -> bool:
    """Return whether a BatchNorm module couples rows in its current mode."""
    return isinstance(module, _BATCH_NORM_MODULES) and (
        module.training or module.running_mean is None or module.running_var is None
    )


def _plain_module(module: nn.Module) -> bool:
    return not (
        "forward" in vars(module) or module._forward_hooks or module._forward_pre_hooks
        or module._backward_hooks or module._backward_pre_hooks
    )


def _has_global_hooks() -> bool:
    return bool(
        nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks
        or nn_module._global_backward_hooks or nn_module._global_backward_pre_hooks
    )


def _is_row_local(module: nn.Module) -> bool:
    kind = type(module)
    if not _plain_module(module) or getattr(module, "inplace", False):
        return False
    if kind in _BATCH_NORM_MODULES:
        return not batch_norm_uses_batch_statistics(module)
    if kind in _DROPOUT_MODULES:
        return not module.training
    if kind is nn.Flatten and module.start_dim == 0:
        return False
    return kind in _ROW_LOCAL_MODULES


def _scalar_loss(loss_fn: Callable, predictions: Tensor, targets: Tensor) -> Tensor:
    loss = loss_fn(predictions, targets)
    if not isinstance(loss, Tensor) or loss.is_complex():
        raise AnalysisUnavailable("Sample analysis requires a real tensor loss")
    return loss.mean() if loss.numel() != 1 else loss.reshape(())


def _row_gradient_readings(values: Tensor, size: int) -> list[GradientReading]:
    flattened = values.reshape(size, math.prod(values.shape[1:]))
    dtype = torch.complex128 if values.is_complex() else torch.float64
    return list(zip(
        torch.linalg.vector_norm(flattened.to(dtype=dtype), dim=1).tolist(),
        flattened.isnan().any(dim=1).tolist(),
        flattened.isinf().any(dim=1).tolist(),
        strict=True,
    ))


def _vectorized_readings(
    model: nn.Module, loss_fn: Callable, inputs: Tensor, targets: Tensor,
    parameters: dict[str, Tensor], rows: list[int], can_continue: Callable[[], bool],
) -> dict[int, dict[str, GradientReading]]:
    def row_loss(weights: dict[str, Tensor], inputs: Tensor, targets: Tensor) -> Tensor:
        predictions = functional_call(model, weights, (inputs.unsqueeze(0),))
        return _scalar_loss(loss_fn, predictions, targets.unsqueeze(0))

    mapped_gradient = vmap(grad(row_loss), in_dims=(None, 0, 0), randomness="error")
    # A vmap over a very large model or batch can otherwise retain all row gradients at once.
    bytes_per_row = sum(param.numel() * max(param.element_size(), 8) for param in parameters.values())
    chunk_size = max(1, min(32, (32 * 1024 * 1024) // max(1, bytes_per_row)))
    results: dict[int, dict[str, GradientReading]] = {}
    with torch.no_grad():
        for start in range(0, len(rows), chunk_size):
            if not can_continue():
                break
            chunk = rows[start:start + chunk_size]
            gradients = mapped_gradient(parameters, inputs[chunk], targets[chunk])
            readings = {name: _row_gradient_readings(values, len(chunk)) for name, values in gradients.items()}
            for offset, row in enumerate(chunk):
                results[row] = {name: values[offset] for name, values in readings.items()}
    return results


def measure_samples(
    model: nn.Module, loss_fn: Callable, batch: ReplayBatch,
    select_rows: Callable[[list[float]], list[int]], can_continue: Callable[[], bool],
    *, use_vectorized_gradients: bool,
) -> SampleReadings:
    """Use isolated row gradients only for known independent models and losses."""
    size = len(batch.inputs)
    if not size:
        return SampleReadings([], [], set(), 0, "unavailable")
    with preserve_cpu_rng(), torch.enable_grad():
        model, loss_fn = deepcopy(model), deepcopy(loss_fn)
        inputs, targets = batch.inputs.detach().clone(), batch.targets.detach().clone()
        parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
        pure_loss = type(loss_fn) in _ROW_LOCAL_LOSSES and _plain_module(loss_fn) and not _has_global_hooks()
        vectorizable = (
            use_vectorized_gradients and pure_loss and bool(parameters)
            and inputs.layout == targets.layout == torch.strided
            and not inputs.is_nested and not targets.is_nested
            and not inputs.is_quantized and not targets.is_quantized
            and all(_is_row_local(module) for module in model.modules())
        )
        activations: list[Tensor] = [inputs] if vectorizable else []
        with ExitStack() as stack:
            if vectorizable:
                def remember_output(module, arguments, output):
                    if isinstance(output, Tensor):
                        activations.append(output.detach())

                for module in model.modules():
                    if not isinstance(module, nn.Sequential):
                        handle = module.register_forward_hook(remember_output)
                        stack.callback(handle.remove)
            predictions = model(inputs)
        if not isinstance(predictions, Tensor) or not predictions.ndim or len(predictions) != size:
            raise AnalysisUnavailable("Sample analysis requires tensor predictions with a leading batch dimension")
        finite_activations = not activations or bool(torch.stack([
            tensor.isfinite().all() for tensor in activations
        ]).all().item())

        def loss_at(row: int) -> Tensor:
            # Keep the sample axis for classification and multidimensional targets.
            return _scalar_loss(loss_fn, predictions[row:row + 1], targets[row:row + 1])

        losses: list[float] = []
        rows = list(range(size))
        if pure_loss:
            # The detached loss pass is cheap and avoids building one loss graph per row.
            with torch.no_grad():
                try:
                    values = vmap(lambda p, t: _scalar_loss(loss_fn, p.unsqueeze(0), t.unsqueeze(0)))(
                        predictions.detach(), targets,
                    )
                    losses = values.tolist()
                except RuntimeError:
                    losses = [loss_at(row).item() for row in rows]
            if finite_activations and all(math.isfinite(loss) for loss in losses):
                rows = select_rows(losses)
            else:
                vectorizable = False

        gradients: list[dict[str, GradientReading]] = [{} for _ in range(size)]
        measured: set[int] = set()
        if vectorizable:
            try:
                readings = _vectorized_readings(model, loss_fn, inputs, targets, parameters, rows, can_continue)
            except RuntimeError:
                # Some operators and devices reject torch.func transforms. Fall through to
                # differentiation on the original batch instead of changing execution mode.
                pass
            else:
                for row, values in readings.items():
                    gradients[row] = values
                return SampleReadings(losses, gradients, set(readings), len(rows), "vmap", len(readings) < len(rows))

        # Interleave custom losses with backward, preserving a loss or autograd
        # function's original RNG order as long as the gradient budget allows.
        budget_exhausted = False
        for offset, row in enumerate(rows):
            if not can_continue():
                budget_exhausted = True
                break
            loss = loss_at(row)
            if not pure_loss:
                losses.append(loss.detach().item())
            if parameters and loss.requires_grad:
                values = torch.autograd.grad(
                    loss, tuple(parameters.values()), allow_unused=True, retain_graph=offset + 1 < len(rows),
                )
                gradients[row] = {
                    name: tensor_norm_and_flags(value)
                    for name, value in zip(parameters, values, strict=True) if value is not None
                }
            measured.add(row)
        return SampleReadings(losses, gradients, measured, len(rows), "original_batch", budget_exhausted)
