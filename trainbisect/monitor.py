"""Collect training metrics without changing a PyTorch model or its optimizer."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
import json
import math
from numbers import Integral, Real
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .metric_collection import activation_reading, resolve_activations, tensor_norms
from .monitoring import MonitoringConfig
from .schemas import ActivationStats, ParameterMetrics, TrainingMetrics


@dataclass
class _ActiveStep:
    step: int
    epoch: int
    batch_id: int | str | None
    sample_ids: list[int] | None
    detailed: bool = True
    mode: str | None = None
    rule_sample: bool | None = None
    activations: dict[str, ActivationStats | Tensor] = field(default_factory=dict)
    relu_records: dict[str, Tensor] = field(default_factory=dict)
    validity_records: dict[str, Tensor] = field(default_factory=dict)


class TrainingMonitor:
    """Observe one model and keep a history of scalar snapshots for one run.

    Attach the monitor with a context manager or with :meth:`attach`. Call
    :meth:`start_step` before running the model and :meth:`collect` after
    backward and before the optimizer update or gradient clearing. The caller
    owns step numbering and decides whether to apply the optimizer update.

    Leaf modules retain statistics from their last supported forward output in
    the step. A root module with no children uses the name ``<root>``. Statistics
    summarize the finite elements of real, dense tensor outputs using population
    standard deviation. Empty outputs have missing statistics. Structured,
    complex, sparse, and quantized activation outputs are skipped.
    """

    def __init__(self, model: nn.Module, run_id: str, *, retain_history: bool = True,
                 config: MonitoringConfig | None = None, measure_runtime: bool = False) -> None:
        if not run_id:
            raise ValueError("run_id must be non-empty")
        self._model = model
        self._run_id = run_id
        self._retain_history = retain_history
        self.config = config
        self.measure_runtime = measure_runtime
        self._handles: list[RemovableHandle] = []
        self._active_step: _ActiveStep | None = None
        self._history: list[TrainingMetrics] = []

    @property
    def attached(self) -> bool:
        """Whether the monitor has registered its forward hooks."""
        return bool(self._handles)

    @property
    def history(self) -> tuple[TrainingMetrics, ...]:
        """Snapshots in the order in which they were collected."""
        return tuple(self._history)

    def attach(self) -> Self:
        """Register one forward hook per leaf module and return this monitor."""
        if self.attached:
            return self
        try:
            for name, module in self._model.named_modules():
                if next(module.children(), None) is None:
                    hook = partial(self._capture_activation, name or "<root>")
                    self._handles.append(module.register_forward_hook(hook))
        except BaseException:
            self.detach()
            raise
        return self

    def detach(self) -> None:
        """Remove the monitor's hooks and discard any uncollected step."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.cancel_step()

    def __enter__(self) -> Self:
        return self.attach()

    def __exit__(self, *_exception: object) -> None:
        self.detach()

    def start_step(
        self,
        step: int,
        epoch: int,
        *,
        batch_id: int | str | None = None,
        sample_ids: Sequence[int] | Tensor | None = None,
        detailed: bool = True,
        mode: str | None = None,
        rule_sample: bool | None = None,
    ) -> None:
        """Start an optimizer attempt with positive step and epoch numbers.

        Copy the optional sample IDs in the order supplied by the training or
        replay adapter. A new step requires collection or cancellation of any
        pending step.
        """
        if not self.attached:
            raise RuntimeError("Attach the monitor before starting a step")
        if self._active_step is not None:
            raise RuntimeError("Collect or cancel the active step before starting another")
        if step < 1 or epoch < 1:
            raise ValueError("step and epoch must be positive")
        self._active_step = _ActiveStep(step, epoch, batch_id, _copy_sample_ids(sample_ids), detailed, mode, rule_sample)

    def cancel_step(self) -> None:
        """Discard uncollected activation statistics for the current step."""
        self._active_step = None

    @torch.no_grad()
    def collect(self, loss: float | Tensor, *, gradients_computed: bool = True,
                gradient_limit: float | None = None) -> TrainingMetrics:
        """Record and return a snapshot before the optimizer update.

        Pass ``gradients_computed=False`` when an attempt stops before backward
        so that values left in ``.grad`` cannot be attributed to this attempt.
        Missing gradients and gradients left on frozen parameters are unavailable.
        """
        active_step = self._active_step
        if active_step is None:
            raise RuntimeError("Start a step before collecting metrics")
        loss_value = _scalar_loss(loss)
        pairs = (
            (name, parameter, parameter.grad if gradients_computed and parameter.requires_grad else None)
            for name, parameter in self._model.named_parameters()
        )
        config = self.config
        tiered = config is not None and config.tiered
        compact = tiered and not active_step.detailed and gradient_limit is not None
        global_norm = None
        if compact:
            parameters, global_norm = _screen_parameters(list(pairs), config, gradient_limit)
        elif config and (config.batch_scalar_transfers or config.fast_norms):
            parameters = _collect_parameter_metrics(list(pairs), config)
        else:
            parameters = {name: _parameter_metrics(parameter, gradient) for name, parameter, gradient in pairs}
        activations = (
            resolve_activations(active_step.activations, config.batch_scalar_transfers)
            if config is not None else active_step.activations
        )
        if active_step.validity_records:
            by_device = {}
            for name, flags in active_step.validity_records.items():
                by_device.setdefault(flags.device, []).append(name)
            for names in by_device.values():
                readings = torch.stack([active_step.validity_records[name] for name in names]).tolist()
                for name, (has_nan, has_inf) in zip(names, readings, strict=True):
                    if not compact or has_nan or has_inf:
                        activations[name] = ActivationStats(has_nan=has_nan, has_inf=has_inf)
        relu_fractions = None
        if active_step.relu_records:
            groups = {}
            for name, record in active_step.relu_records.items():
                groups.setdefault(record.device, []).append(name)
            relu_fractions = {}
            for names in groups.values():
                readings = torch.stack([active_step.relu_records[name] for name in names]).tolist()
                for name, (zeros, has_nan, has_inf) in zip(names, readings, strict=True):
                    if has_nan or has_inf:
                        activations.setdefault(name, ActivationStats(has_nan=bool(has_nan), has_inf=bool(has_inf)))
                    else:
                        relu_fractions[name] = zeros
        metrics = TrainingMetrics(
            run_id=self._run_id,
            step=active_step.step,
            epoch=active_step.epoch,
            loss=loss_value,
            parameters=parameters,
            activations=activations,
            batch_id=active_step.batch_id,
            sample_ids=active_step.sample_ids,
            monitoring_mode=active_step.mode,
            activation_details_sampled=active_step.detailed if active_step.mode else None,
            relu_zero_fractions=relu_fractions,
            global_grad_norm=global_norm,
            monitoring_tier=("enhanced" if active_step.mode in {"full", "investigation", "recovery"}
                             else "lightweight") if tiered else None,
        )
        if self._retain_history:
            self._history.append(metrics)
        self.cancel_step()
        return metrics

    def export_json(self, path: str | Path) -> Path:
        """Write history as a JSON array, or as records for a ``.jsonl`` path."""
        destination = Path(path)
        records = [metrics.to_dict() for metrics in self._history]
        if destination.suffix.lower() == ".jsonl":
            contents = "".join(json.dumps(record, allow_nan=False) + "\n" for record in records)
        else:
            contents = json.dumps(records, allow_nan=False, indent=2) + "\n"

        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with NamedTemporaryFile(
                dir=destination.parent, mode="w", encoding="utf-8", newline="\n", delete=False
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(contents)
            temporary_path.replace(destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        return destination

    @torch.no_grad()
    def _capture_activation(
        self, name: str, _module: nn.Module, _inputs: tuple[object, ...], output: object
    ) -> None:
        active_step = self._active_step
        if active_step is None or not isinstance(output, Tensor):
            return
        relu_sample = active_step.rule_sample and isinstance(_module, (nn.ReLU, nn.ReLU6))
        if active_step.rule_sample is not None and not (active_step.detailed or relu_sample):
            return
        if (
            output.layout != torch.strided
            or output.is_complex()
            or output.is_quantized
            or output.is_nested
            or output.is_meta
        ):
            return
        if relu_sample and output.numel():
            value = output.detach()
            zeros = (value == 0).sum(dtype=torch.float32) / value.numel()
            lo, hi = torch.aminmax(value)
            flags = torch.stack((zeros, lo.isnan().float(), (lo.isinf() | hi.isinf()).float()))
            previous = active_step.relu_records.get(name)
            if previous is not None:
                flags = torch.cat((flags[:1], torch.maximum(previous[1:], flags[1:])))
            active_step.relu_records[name] = flags
        if active_step.rule_sample is not None and not active_step.detailed:
            return
        config = self.config
        if config and config.batch_activation_checks and not active_step.detailed and output.is_cuda:
            if output.numel():
                flags = torch.stack((output.isnan().any(), output.isinf().any()))
                previous = active_step.validity_records.get(name)
                active_step.validity_records[name] = flags if previous is None else previous.logical_or(flags)
            else:
                active_step.activations[name] = ActivationStats()
            return
        current = (
            activation_reading(output, active_step.detailed)
            if (config and config.fast_activation_hooks) or not active_step.detailed else _activation_stats(output)
        )
        if config is not None:
            previous = active_step.activations.get(name)
            if isinstance(previous, ActivationStats) and (previous.has_nan or previous.has_inf):
                if isinstance(current, ActivationStats) and (current.has_nan or current.has_inf):
                    current.has_nan |= previous.has_nan
                    current.has_inf |= previous.has_inf
                else:
                    current = previous
        active_step.activations[name] = current


def _copy_sample_ids(sample_ids: Sequence[int] | Tensor | None) -> list[int] | None:
    if sample_ids is None:
        return None
    if isinstance(sample_ids, Tensor):
        if sample_ids.ndim != 1 or sample_ids.layout != torch.strided:
            raise ValueError("sample_ids must be a one-dimensional integer tensor")
        sample_ids = sample_ids.detach().tolist()
    if not all(isinstance(value, Integral) and not isinstance(value, bool) for value in sample_ids):
        raise TypeError("sample_ids must contain integers")
    return [int(value) for value in sample_ids]


def _scalar_loss(loss: float | Tensor) -> float:
    if isinstance(loss, Tensor):
        if loss.numel() != 1 or loss.is_complex():
            raise ValueError("loss must be a single real value")
        loss = loss.detach().item()
    if not isinstance(loss, Real):
        raise TypeError("loss must be a real number or a scalar tensor")
    return float(loss)


def _parameter_metrics(parameter: Tensor, gradient: Tensor | None) -> ParameterMetrics:
    weight_norm, weight_has_nan, weight_has_inf = tensor_norm_and_flags(parameter)
    metrics = ParameterMetrics(
        weight_norm=weight_norm, weight_has_nan=weight_has_nan, weight_has_inf=weight_has_inf
    )
    if gradient is not None:
        metrics.gradient_norm, metrics.gradient_has_nan, metrics.gradient_has_inf = (
            tensor_norm_and_flags(gradient)
        )
    return metrics


def _collect_parameter_metrics(pairs, config: MonitoringConfig) -> dict[str, ParameterMetrics]:
    return {name: ParameterMetrics(*reading) for name, reading in _parameter_readings(pairs, config)}


def _parameter_readings(pairs, config: MonitoringConfig):
    values = [tensor for _, weight, gradient in pairs for tensor in (weight, gradient) if tensor is not None]
    norms = iter(tensor_norms(values, fast=config.fast_norms, batch=config.batch_scalar_transfers))
    for name, _, gradient in pairs:
        weight_norm, weight_nan, weight_inf = next(norms)
        grad_norm, grad_nan, grad_inf = next(norms) if gradient is not None else (None, False, False)
        yield name, (weight_norm, grad_norm, weight_nan, weight_inf, grad_nan, grad_inf)


def _screen_parameters(pairs, config, gradient_limit):
    """Retain individual evidence for hard failures and aggregate healthy gradients."""
    exceptional = {}
    gradients = []
    for name, reading in _parameter_readings(pairs, config):
        _, norm, weight_nan, weight_inf, grad_nan, grad_inf = reading
        if norm is not None and not (grad_nan or grad_inf):
            gradients.append(norm)
        if weight_nan or weight_inf or grad_nan or grad_inf or (norm is not None and norm > gradient_limit):
            exceptional[name] = ParameterMetrics(*reading)
    return exceptional, math.hypot(*gradients) if gradients else None


def tensor_norm_and_flags(tensor: Tensor) -> tuple[float, bool, bool]:
    """Return a tensor's L2 norm and the presence of NaN or infinity."""
    values = tensor.detach()
    if values.layout == torch.sparse_coo:
        # Repeated indices contribute their sum to the effective gradient.
        values = values.coalesce().values()
    dtype = torch.complex128 if values.is_complex() else torch.float64
    values = values.to(dtype=dtype)
    return (
        torch.linalg.vector_norm(values).item(),
        values.isnan().any().item(),
        values.isinf().any().item(),
    )


def _activation_stats(output: Tensor) -> ActivationStats:
    values = output.detach().to(dtype=torch.float64)
    stats = ActivationStats(has_nan=values.isnan().any().item(), has_inf=values.isinf().any().item())
    if stats.has_nan or stats.has_inf:
        values = values[values.isfinite()]
    if values.numel():
        std, mean = torch.std_mean(values, correction=0)
        minimum, maximum = torch.aminmax(values)
        stats.mean = mean.item()
        stats.std = std.item()
        stats.minimum = minimum.item()
        stats.maximum = maximum.item()
    return stats
