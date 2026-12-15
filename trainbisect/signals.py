"""Detached, optional observations from the existing model forward pass."""

import math
from statistics import median

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .adaptive import robust_reference
from .schemas import InputRow, SampleLossStats


@torch.no_grad()
def input_bounds(inputs: Tensor) -> list[InputRow] | None:
    """Compute per-row bounds for rules without collecting distribution statistics."""
    if (inputs.ndim == 0 or not inputs.numel() or inputs.layout != torch.strided or
        inputs.is_complex() or inputs.is_quantized or inputs.is_meta or inputs.is_nested):
        return None
    rows = inputs.detach().reshape(len(inputs), -1)
    if rows.dtype == torch.bool:
        rows = rows.to(torch.uint8)
    low, high = torch.aminmax(rows, dim=1)
    return [InputRow(None, None, lo, hi, None) for lo, hi in torch.stack((low, high), dim=1).tolist()]


@torch.no_grad()
def summarize_inputs(inputs: object, size: int) -> list[InputRow] | None:
    """Summarize real dense tensors whose first dimension is the sample axis."""
    if (
        not isinstance(inputs, Tensor) or inputs.ndim < 2 or len(inputs) != size or size == 0
        or inputs.layout != torch.strided or inputs.is_complex() or inputs.is_quantized
        or inputs.is_nested or inputs.is_meta or inputs.numel() == 0
    ):
        return None
    rows = inputs.detach().reshape(size, -1)
    if rows.dtype not in {torch.float32, torch.float64}:
        rows = rows.float()
    low, high = torch.aminmax(rows, dim=1)
    variance, mean = torch.var_mean(rows, dim=1, correction=0)
    rms = torch.hypot(mean, variance.sqrt())
    return [InputRow(*row) for row in torch.stack((mean, variance, low, high, rms), dim=1).tolist()]


@torch.no_grad()
def summarize_spatial_roughness(inputs: Tensor, rows: list[InputRow]) -> list[float | None] | None:
    """Measure adjacent-pixel differences relative to input RMS on declared spatial axes."""
    if inputs.ndim not in {3, 4} or min(inputs.shape[-2:]) < 2:
        return None
    values = inputs.detach()
    if values.dtype not in {torch.float32, torch.float64}:
        values = values.float()
    vertical = values.diff(dim=-2).abs().flatten(1).mean(dim=1)
    horizontal = values.diff(dim=-1).abs().flatten(1).mean(dim=1)
    roughness = ((vertical + horizontal) * 0.5).tolist()
    return [
        value / max(row.rms, 1e-12) if row.finite and math.isfinite(value) and math.isfinite(row.rms) else None
        for value, row in zip(roughness, rows, strict=True)
    ]


@torch.no_grad()
def observed_class_targets(targets: object, loss_fn: object, size: int) -> list[int | None] | None:
    if (
        not isinstance(targets, Tensor) or targets.ndim != 1 or len(targets) != size
        or targets.dtype != torch.long or (type(loss_fn) is not nn.CrossEntropyLoss and loss_fn is not F.cross_entropy)
    ):
        return None
    ignore = loss_fn.ignore_index if type(loss_fn) is nn.CrossEntropyLoss else -100
    return [None if label == ignore else label for label in targets.tolist()]


@torch.no_grad()
def summarize_sample_losses(
    prediction: object, targets: object, loss_fn: object, sample_ids: list[int] | None,
) -> SampleLossStats | None:
    """Read per-row losses for supported criteria without a second model call or backward."""
    if (
        not isinstance(prediction, Tensor) or not isinstance(targets, Tensor)
        or not prediction.ndim or not len(prediction)
        or (sample_ids is not None and len(prediction) != len(sample_ids))
    ):
        return None
    confidence = disagreements = None
    if type(loss_fn) is nn.CrossEntropyLoss or loss_fn is F.cross_entropy:
        if prediction.ndim != 2 or targets.ndim != 1 or targets.dtype != torch.long:
            return None
        criterion = loss_fn if isinstance(loss_fn, nn.CrossEntropyLoss) else nn.CrossEntropyLoss()
        values = F.cross_entropy(
            prediction, targets, weight=criterion.weight, ignore_index=criterion.ignore_index,
            label_smoothing=criterion.label_smoothing, reduction="none",
        )
        ignored = (targets == criterion.ignore_index).tolist()
        confidence_tensor, labels = prediction.softmax(dim=1).max(dim=1)
        confidence = confidence_tensor.tolist()
        disagreements = (labels != targets).tolist()
    elif type(loss_fn) is nn.MSELoss or loss_fn is F.mse_loss:
        if targets.shape != prediction.shape:
            return None
        rows = F.mse_loss(prediction, targets, reduction="none").reshape(len(prediction), -1)
        values = rows.sum(dim=1) if getattr(loss_fn, "reduction", None) == "sum" else rows.mean(dim=1)
        ignored = [False] * len(prediction)
    else:
        return None

    losses = [None if skip else value for value, skip in zip(values.tolist(), ignored, strict=True)]
    finite = sorted(value for value in losses if value is not None and math.isfinite(value))
    high_loss_ids = []
    high_loss_count = 0
    if len(finite) >= 3:
        reference = robust_reference(finite, 0.15, 0.10)
        indices = [
            index for index, value in enumerate(losses)
            if value is not None and math.isfinite(value) and reference.score(value) > 3.5
        ]
        high_loss_count = len(indices)
        if sample_ids is not None:
            high_loss_ids = [sample_ids[index] for index in indices]
    if finite:
        # Scaled variance keeps the calculation stable for large finite losses.
        unit = max(1.0, max(map(abs, finite)))
        center = sum(value / unit for value in finite) / len(finite)
        variance = sum((value / unit - center) ** 2 for value in finite) / len(finite) * unit * unit
        quantiles = {"p90": _quantile(finite, 0.90), "p95": _quantile(finite, 0.95)}
    else:
        variance, quantiles = None, {}
    return SampleLossStats(
        losses, finite[-1] if finite else None, median(finite) if finite else None, variance, quantiles,
        high_loss_count, high_loss_count / max(1, len(finite)), high_loss_ids, disagreements, confidence,
    )


def _quantile(values: list[float], fraction: float) -> float:
    position = (len(values) - 1) * fraction
    index = int(position)
    remainder = position - index
    return (1 - remainder) * values[index] + remainder * values[min(index + 1, len(values) - 1)]
