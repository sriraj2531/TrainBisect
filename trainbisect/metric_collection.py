"""Numerically guarded reductions and device-local scalar batching."""

from collections import defaultdict
import math
from sys import float_info

import torch
from torch import Tensor

from .schemas import ActivationStats


def norm_input(tensor: Tensor) -> Tensor:
    value = tensor.detach()
    if value.layout == torch.sparse_coo:
        return value.coalesce().values()
    if value.layout != torch.strided:
        return value.values()
    return value


def reference_dtype(tensor: Tensor) -> torch.dtype:
    return torch.complex128 if tensor.is_complex() else torch.float64


def accumulation_dtype(tensor: Tensor, fast: bool) -> torch.dtype:
    if fast and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return torch.float32
    return reference_dtype(tensor)


def stable_norm(tensor: Tensor) -> tuple[float, bool, bool]:
    """Resolve exceptional reductions in FP64 and distinguish input Inf from overflow."""
    value = norm_input(tensor).to(reference_dtype(tensor))
    if not value.numel():
        return 0.0, False, False
    nan, inf = (bool(flag) for flag in torch.stack((value.isnan().any(), value.isinf().any())).tolist())
    if nan or inf:
        return float("nan") if nan else float("inf"), nan, inf
    # Scaling real and imaginary components separately avoids overflowing abs()
    # for complex elements whose component values are individually representable.
    components = torch.view_as_real(value.resolve_conj()) if value.is_complex() else value
    scale = components.abs().amax()
    if not scale.item():
        return 0.0, False, False
    reduced = torch.linalg.vector_norm(components / scale)
    return min((reduced * scale).item(), float_info.max), False, False


def tensor_norms(tensors: list[Tensor], *, fast: bool, batch: bool) -> list[tuple[float, bool, bool]]:
    groups = defaultdict(list)
    values = [norm_input(tensor) for tensor in tensors]
    for i, tensor in enumerate(values):
        groups[tensor.device, tensor.dtype, accumulation_dtype(tensor, fast)].append(i)
    results = [(0.0, False, False)] * len(tensors)
    for (_, _, dtype), indices in groups.items():
        inputs = [values[i] for i in indices]
        if batch:
            if len(inputs) > 1 and all(tensor.is_floating_point() and tensor.is_contiguous() for tensor in inputs):
                norms = torch._foreach_norm(inputs, 2, dtype=dtype)
            else:
                norms = [torch.linalg.vector_norm(tensor.to(dtype)) for tensor in inputs]
            scalars = torch.stack(norms).tolist()
        else:
            scalars = [torch.linalg.vector_norm(tensor.to(dtype)).item() for tensor in inputs]
        for i, scalar in zip(indices, scalars, strict=True):
            if not math.isfinite(scalar):
                results[i] = stable_norm(values[i])
            elif scalar == 0.0 and fast and dtype == torch.float32 and values[i].numel():
                # An FP32 squared sum can underflow even when the tensor is nonzero.
                norm = torch.linalg.vector_norm(values[i].to(torch.float64)).item()
                results[i] = norm, False, False
            elif scalar == 0.0 and dtype in (torch.float64, torch.complex128) and values[i].numel():
                results[i] = stable_norm(values[i])
            else:
                results[i] = scalar, False, False
    return results


def finite_activation_stats(values: Tensor, has_nan: bool, has_inf: bool) -> ActivationStats:
    stats = ActivationStats(has_nan=has_nan, has_inf=has_inf)
    if not values.numel():
        return stats
    lo, hi = torch.aminmax(values)
    sd, mean = torch.std_mean(values, correction=0)
    lo, hi, mean, sd = torch.stack((lo, hi, mean, sd)).tolist()
    if not (math.isfinite(mean) and math.isfinite(sd)):
        unit = max(abs(lo), abs(hi))
        if unit > 0.0:
            sd_scaled, mean_scaled = torch.std_mean(values / unit, correction=0)
            mean, sd = (torch.stack((mean_scaled, sd_scaled)) * unit).tolist()
    stats.minimum, stats.maximum, stats.mean, stats.std = lo, hi, mean, sd
    return stats


def activation_reading(output: Tensor, detailed: bool) -> ActivationStats | Tensor:
    """Return a tiny device-side record for finite activations, plus precise exceptional results."""
    value = output.detach()
    if not value.numel():
        return ActivationStats()
    dtype = accumulation_dtype(value, fast=True)
    value = value.to(dtype)
    lo, hi = torch.aminmax(value)
    endpoints = torch.stack((lo, hi))
    minimum, maximum = endpoints.tolist()
    if not (math.isfinite(minimum) and math.isfinite(maximum)):
        has_nan, has_inf = (bool(flag) for flag in torch.stack((value.isnan().any(), value.isinf().any())).tolist())
        if not detailed:
            return ActivationStats(has_nan=has_nan, has_inf=has_inf)
        return finite_activation_stats(value[value.isfinite()].to(torch.float64), has_nan, has_inf)
    if not detailed:
        return ActivationStats()
    scale = max(abs(minimum), abs(maximum))
    if dtype == torch.float64 or scale >= 1e18 or 0.0 < scale < 1e-18:
        return finite_activation_stats(value.to(torch.float64), False, False)
    std, mean = torch.std_mean(value, correction=0)
    return torch.stack((lo, hi, mean, std))


def resolve_activations(records: dict[str, ActivationStats | Tensor], batch: bool) -> dict[str, ActivationStats]:
    groups = defaultdict(list)
    for name, value in records.items():
        if isinstance(value, Tensor):
            groups[value.device, value.dtype].append(name)
    result = dict(records)
    for names in groups.values():
        rows = torch.stack([records[name] for name in names]).tolist() if batch else [
            records[name].tolist() for name in names
        ]
        for name, (minimum, maximum, mean, std) in zip(names, rows, strict=True):
            result[name] = ActivationStats(mean=mean, std=std, minimum=minimum, maximum=maximum)
    return result
