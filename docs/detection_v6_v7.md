# V6 and V7 detection

V3 remains the default public-session detector. V6 and V7 are opt-in through `TrainBisect(..., detector="v6")` or `detector=DetectorConfig(mode="v7", ...)`. The `AnomalyDetector` interface remains `detect(TrainingMetrics)`, `reset()`, `state_dict()` and `load_state_dict()`. V6 rule evaluation is also available directly through `RuleDetector(RuleConfig(...))`.

| Rule | Evidence and default severity |
| --- | --- |
| NaN or infinite loss | Distinct rule IDs under `non_finite_loss`, critical on any step |
| Non-finite gradients, parameters and observed activations | Tensor norm or validity flags, critical. AMP skip and pending-overflow gradients are excluded from detector input. |
| Non-finite input | Input bounds and affected row indices from sampled batches, critical when observed |
| Exploding and vanishing gradients | Per-parameter L2 norm, warning after persistence. Threshold comparison is strictly greater for exploding and inclusive for vanishing. |
| Dying ReLU | Sampled near-zero output fraction for `nn.ReLU` and `nn.ReLU6`. The measured sparsity is evidence for a warning. |
| Stagnating or oscillating loss | Bounded window of sampled losses, floor and relative range for stagnation, direction changes and amplitude for oscillation |
| Abnormal input | Endpoints outside an explicitly declared numeric domain |
| Activation and loss configuration mismatch | Caller-declared `TaskContract`. `configuration_checks()` returns `valid`, `mismatch`, or `indeterminate` for each check. |
| Abnormal parameter updates | Caller-supplied `StepObserver(...)(..., parameter_update_ratio=...)` measured relative to the parameter baseline. Supply the same observation in the replay callback. |

Rules run after a configurable warm-up except for numerical validity. `warning_persistence` and `critical_persistence` count consecutive **sampled observations**, with gaps in actual steps clearing history and sampled missing evidence resetting that rule's streak. `critical_rules` opts selected heuristics into stopping at the critical threshold. The default stop policy stops on error or critical events.

V7 updates bounded scalar references between periodic statistical checks. It invokes the V3 statistical component at its own interval even during healthy training. A warning increases rule and statistical checking and enables detailed activation reads. The cooldown holds the investigation mode while warnings continue. Recovery checks at an intermediate frequency, then returns to normal. Confirmed failures use the session's existing verified replay and on-demand diagnosis. The mode schedule, rules, and statistical state are checkpointed.

On quiet sampled steps, the monitor records per-row input bounds and batches compact ReLU scalar readings by device. Investigation reads broader leaf activation statistics. Functional activations lack module hooks, complex and structured inputs lack rule input statistics, and rare faults between sampled observations may be missed. Validity of observed loss, parameter norms and available gradient norms is checked every step. Input and activation checks are sampled. A stochastic-layer or conditional execution path can naturally produce persistent sparsity or small gradients.

Structured events use evidence and observed values. An adaptive score is a deviation statistic. The UTC event timestamp lives in the JSONL artifact and is kept outside checkpoint/replay comparisons.
