# Monitoring modes

Select an operational preset with `TrainBisect(..., monitoring_mode="lite")`, `"balanced"`, or `"full"`. Omitting the preset uses the existing detector and checkpoint configuration. Existing `MonitoringConfig` values remain available for custom collection.

| Capability | Lite | Balanced | Full |
| --- | --- | --- | --- |
| Loss, non-finite checks, input bounds, global gradient | Every attempt | Every attempt | Every attempt |
| Detailed activations, parameter summaries and supported per-sample loss | First and every 32nd attempt | First and every 12th attempt, plus enhanced monitoring | Every attempt |
| Escalation during training | Scheduled detail | Automatic after sustained signals | Enhanced collection throughout |
| Default checkpoints | Initial and every 96 steps | Initial and adaptive spacing from 24 to 96 steps | Initial, every 8 steps, and final clean step |
| Confirmed stop | Verified localization when replayable | Localization and budgeted root-cause investigation | Localization and comprehensive investigation within the diagnosis budget |
| Metric persistence | Every 16th attempt and important steps | Every eighth attempt and important steps | Every attempt |

All three modes use the same Refined V3 decision path. Each collects sufficient state to replay a supported run. Exact localization requires reproducible batch order, model, optimizer, update logic, RNG, and any scheduler or AMP state used by that run. A detected boundary may follow the onset of a slowly developing fault. Lite can miss a finite distribution or sample-loss anomaly between detailed attempts when the lightweight signals remain ordinary. Balanced can also miss a transient fault that affects only unsampled signals. Use Full when collecting those details on every attempt is more important than overhead.

```python
from trainbisect import AdaptiveConfig, DetectorConfig, TrainBisect, V3RefinementConfig, monitoring_detector

policy = DetectorConfig(
    mode="v3",
    adaptive=AdaptiveConfig(input_range=(0, 1), target_history_size=4096),
    v3_refinement=V3RefinementConfig(
        max_learning_rate_jump=8,
        collapse_loss_floor=0.25,
        transient_collapse_ratio=1e-8,
        warning_confirmation_steps=3,
        warning_cooldown=8,
    ),
)
config = monitoring_detector("balanced", policy)
with TrainBisect(model, optimizer, loss_fn, detector=config, monitoring_mode="balanced",
                 replay_batch=batch_at, run_dir="runs/my-balanced-run") as session:
    for step in range(1, 101):
        batch = batch_at(step)
        if session.step(batch.inputs, batch.targets, sample_ids=batch.sample_ids).should_stop:
            break
```

The example assumes normalized inputs in `[0, 1]`, stable classification targets, and a scheduler that declares an 8× rise invalid after warm-up. Leave the corresponding checks unset if your pipeline has a different contract. Build a replay factory with the same configured detector. With a caller-owned loop, use the same replay callback for live attempts and replays.

## Custom and historical settings

Pass a DetectorConfig to TrainBisect to enable optimized collection. V3 remains the
stable detector. A V3 string selects the legacy collection and thresholds. V5 can
be selected explicitly through the existing detector argument.

```python
from trainbisect import CalibrationConfig, DetectorConfig, MonitoringConfig, RunLogConfig, TrainBisect

detector = DetectorConfig(
    mode="v3",
    monitoring=MonitoringConfig(mode="adaptive", detail_interval=4),
    v3_calibration=CalibrationConfig(persistence=2),
)

with TrainBisect(model, optimizer, loss_fn, detector=detector, logging=RunLogConfig()) as run:
    for inputs, targets in batches:
        if run.step(inputs, targets).should_stop:
            break
```

| Mode | Collection |
| --- | --- |
| full | Collects the reference signals on every attempt using the selected fast paths. |
| lightweight | Keeps loss, parameter and activation finite checks on every attempt. Collects detailed activation summaries on attempt 1 and at the sampling interval. V3 input and per-sample signals follow the detector configuration. |
| adaptive | Starts with the lightweight schedule. A critical observation or a consecutive warning streak triggers investigation on subsequent attempts. The recovery interval increases detail sampling before the stable cadence resumes. |
| investigation | Collects full-resolution activation summaries every attempt. The hook stores small scalar records and leaves updates under control of the training loop. |

Mode and sampling metadata are optional. On an unsampled attempt, activation mean,
standard deviation, minimum, and maximum are null. Nonfinite flags are still measured.
Missing gradients have null norms. Zero is a measured value. A repeated invocation
of the same module retains any nonfinite evidence within the attempt.

MonitoringConfig exposes independent toggles for grouped scalar transfers, FP32
norm accumulation and the fast activation hook. Parameters are grouped by device
and dtype. Each normal group copies its reduced values to the host together.
FP16, BF16 and FP32 use FP32 accumulation and exceptional reductions fall back to
scaled FP64. FP64 and complex values use a wide path. Sparse COO gradients are
coalesced so repeated indices contribute their sum. If a mathematically finite
norm exceeds the largest representable FP64 value, the collector stores that
finite limit and preserves the input finiteness flags. Hooks use one packed extrema
read per monitored output and retain small device-side summaries for batched transfer.

Buffered metrics retain complete JSONL records in attempt order and flush on buffer
pressure, checkpoint, stop and close. Status writes on healthy steps use the
configured minimum interval at checkpoint boundaries. Investigation and terminal
status writes are immediate. Existing anomaly records remain in their own stream.
If cleanup fails while a training exception is active, the exception carries a
cleanup note.

## Opt-in V3 calibration

V3 already supports bounded rolling median and median absolute deviation references,
an EMA trend, a relative scale floor, warm-up and experimental z-score or EMA
references through AdaptiveConfig. CalibrationConfig adds confirmation persistence
for finite corroborated training shifts and in-domain distribution shifts. Warnings
are deduplicated over a configurable interval. Stable gaps reset persistence, and
warm-up and material learning-rate transitions add one confirmation attempt.
Confidence labels describe evidence strength.

Nonfinite loss, parameters, gradients and activations, an explicit input range
violation and an absolute gradient explosion retain their stopping severity.
With AMP, the observer excludes overflowed gradients on a skipped or pending
update from detector references. Calibration uses a finite unscaled pre-clip norm
when the observer supplies it and usable gradients are present.

The adaptive scheduler and calibration state travel through the existing detector
state interface. Replay restores their prior observations and counters together.
See the experiment results for the detection trade-offs of the persistence rule.
