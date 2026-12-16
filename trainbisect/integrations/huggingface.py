"""Observe single-process CPU Hugging Face Trainer runs with TrainBisect."""

from collections.abc import Mapping
from contextlib import AbstractContextManager, ExitStack
from pathlib import Path
from typing import Self

from torch import Tensor

try:
    from transformers import TrainerCallback
except ModuleNotFoundError as error:
    if error.name != "transformers":
        raise
    raise ImportError('Install the optional adapter with pip install "trainbisect[huggingface]"') from error

from ..anomaly_detector import DetectorConfig
from ..replay import StepObserver
from ..session import TrainBisect


class _StopTrainer(Exception):
    """Exit Trainer before the optimizer update for a recorded stopping anomaly."""


def _trainer_owns_loss(_predictions: Tensor, _targets: Tensor) -> Tensor:
    raise RuntimeError("Hugging Face Trainer owns loss computation")


class TrainBisectCallback(TrainerCallback):
    """Record Trainer's loss, gradients, activations and periodic checkpoints.

    Add one instance to Trainer's callbacks and wrap ``trainer.train()`` in
    ``with callback:``. On detection, the context ends the training call before
    the failing update and exposes the diagnosis as ``callback.session.report``.
    This adapter does not reconstruct Trainer batches for replay or ranking.
    """

    def __init__(
        self,
        run_dir: str | Path,
        *,
        input_name: str = "input_ids",
        label_name: str = "labels",
        detector: str | DetectorConfig = "v3",
        checkpoint_interval: int = 25,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.input_name = input_name
        self.label_name = label_name
        self.detector = detector
        self.checkpoint_interval = checkpoint_interval
        self.session: TrainBisect | None = None
        self._stack = ExitStack()
        self._active = False
        self._stop = _StopTrainer()
        self._attempt: AbstractContextManager[StepObserver] | None = None
        self._observe: StepObserver | None = None
        self._loss: Tensor | None = None
        self._step: int | None = None
        self._epoch = 1

    def __enter__(self) -> Self:
        if self._active or self.session is not None:
            raise RuntimeError("Use a new TrainBisectCallback for each Trainer run")
        self._active = True
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        stopped = exc is self._stop
        exception = (None, None, None) if stopped else (exc_type, exc, traceback)
        try:
            try:
                self._end_open_attempt(*exception)
            finally:
                self._stack.__exit__(*exception)
        except BaseException as cleanup_error:
            if exc is None or stopped:
                raise
            exc.add_note(f"TrainBisect callback cleanup failed: {cleanup_error}")
        finally:
            self._active = False
            self._stop.__traceback__ = None
        return stopped

    def on_train_begin(self, args, state, control, *, model, optimizer, **kwargs) -> None:
        if not self._active:
            raise RuntimeError("Wrap trainer.train() in 'with callback:' to manage TrainBisect cleanup")
        if self.session is not None:
            raise RuntimeError("Use a new TrainBisectCallback for each Trainer run")
        if (
            args.world_size != 1
            or args.device.type != "cpu"
            or args.gradient_accumulation_steps != 1
            or args.fp16
            or args.bf16
            or args.gradient_checkpointing
            or args.torch_compile
            or args.deepspeed
            or args.fsdp
            or state.global_step != 0
        ):
            raise ValueError(
                "TrainBisectCallback requires a fresh, single-process CPU run without mixed precision, "
                "gradient accumulation, gradient checkpointing, compilation, DeepSpeed, or FSDP"
            )
        self.session = self._stack.enter_context(TrainBisect(
            model,
            optimizer,
            _trainer_owns_loss,
            detector=self.detector,
            run_dir=self.run_dir,
            checkpoint_interval=self.checkpoint_interval,
        ))
        self._stack.callback(model.register_forward_pre_hook(self._before_forward, with_kwargs=True).remove)
        self._stack.callback(model.register_forward_hook(self._after_forward).remove)

    def on_step_begin(self, args, state, control, **kwargs) -> None:
        self._step = state.global_step + 1
        self._epoch = int(state.epoch or 0) + 1

    def _before_forward(self, model, _args, inputs) -> None:
        if self._step is None or not model.training:
            return
        if self._attempt is not None:
            raise RuntimeError("TrainBisectCallback supports one training forward per optimizer step")
        data, labels = inputs.get(self.input_name), inputs.get(self.label_name)
        if not isinstance(data, Tensor) or not isinstance(labels, Tensor):
            raise ValueError(
                f"TrainBisectCallback needs tensor inputs '{self.input_name}' and '{self.label_name}' in model.forward"
            )
        attempt = self.session.observe_step(data, labels, epoch=self._epoch, batch_id=self._step)
        self._observe = attempt.__enter__()
        self._attempt = attempt

    def _after_forward(self, model, _args, output) -> None:
        if self._attempt is None or not model.training:
            return
        loss = output.get("loss") if isinstance(output, Mapping) else None
        if isinstance(output, tuple) and output:
            loss = output[0]
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise ValueError("TrainBisectCallback requires the model to return its scalar training loss")
        self._loss = loss.detach()

    def on_pre_optimizer_step(self, args, state, control, **kwargs) -> None:
        if self._observe is None or self._loss is None:
            raise RuntimeError("TrainBisectCallback did not capture a model loss for this Trainer step")
        observation = self._observe(self._loss)
        if observation.should_stop:
            self._end_open_attempt()
            raise self._stop

    def on_step_end(self, args, state, control, **kwargs) -> None:
        self._end_open_attempt()

    def _end_open_attempt(self, exc_type=None, exc=None, traceback=None) -> None:
        attempt = self._attempt
        self._attempt = None
        self._observe = None
        self._loss = None
        self._step = None
        if attempt is not None:
            attempt.__exit__(exc_type, exc, traceback)
