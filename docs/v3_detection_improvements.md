# V3 detection improvements

Day 12 V3 stopped on 69 of 96 planned T4 faults with zero false stops across 16 healthy controls. The [per-trial miss audit](results/day13/cpu/day12_v3_misses.csv) records all 27 CPU and all 27 T4 misses, with the warnings, timing, and confidence available from the original records.

| Missed fault | CPU | T4 | Evidence |
| --- | ---: | ---: | --- |
| Vanishing gradient | 8 | 8 | All eight warned without a stop. |
| Label change | 8 | 8 | V3 target history was disabled. The benchmark’s custom loss also prevented built-in classification target telemetry. |
| Learning-rate jump | 5 | 5 | All five warned without a stop. The run declared no allowable LR multiplier. |
| Loss spike | 2 | 2 | No critical corroboration was recorded. |
| Intermittent | 2 | 2 | The archived events establish timing and severity only. |
| Exploding gradient | 1 | 1 | Finite changes did not trigger a stop in this run. |
| Activation shift | 1 | 1 | The archived events do not identify the missing signal. |

The raw records preserve emitted events, with limited visibility into the detector’s history between events. For the ambiguous cases they cannot isolate insufficient warm-up, contaminated reference values, short signal duration, natural variance, or the statistical thresholds. V3 in this comparison observed each attempt.

## Refined configuration

V3 already uses a bounded rolling reference and supports median and MAD, with short and long EWMAs for trend evidence. The refinement leaves those mechanisms in place and adds opt-in checks for the measured failure modes.

- Confirm global gradient collapse when the norm stays at or below (10^{-4}) of its warm reference on two consecutive eligible attempts and loss remains at least 80% of its reference. Retain the healthy gradient reference while confirming the collapse. Partial accumulation, pending AMP overflow, and skipped updates break confirmation.
- Corroborate an abrupt shock when loss and global gradient simultaneously reach at least 4× and 3× their respective warm references. A finite one-step gradient collapse on its own can still pass without a stop.
- Apply an optional, declared upper multiplier to a learning-rate jump after warm-up. Enable it only when the scheduler contract supports it. The normal warning remains available without a declared stop bound.
- Use bounded stable-ID target history only when the inputs have persistent IDs and classification targets are supported by the loss. Repeatedly observed label changes can be valid for relabeling or augmentation pipelines. Those pipelines should leave target history disabled. A label changed before its first observation has no reference.

```python
from trainbisect import AdaptiveConfig, DetectorConfig, V3RefinementConfig

detector = DetectorConfig(
    mode="v3",
    adaptive=AdaptiveConfig(input_range=(0, 1), target_history_size=128),
    v3_refinement=V3RefinementConfig(max_learning_rate_jump=8),
)
```

The example uses the synthetic digit benchmark’s documented input and scheduler contracts. The default V3 remains the production choice for new workloads until they have representative validation. The [Phase 3 report](day13_phase3_report.md) gives results for the original V3, isolated refinements, and the combined configuration.
