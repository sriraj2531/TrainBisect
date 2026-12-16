# Refined V3 detection analysis

The verified Day 13 Tesla T4 baseline used candidate commit `4926e31e26a2c27d17dc55be786af6d2865c5a0a`. It detected 79 of 104 planned episodes, with 100% observed precision and no false stops. The [baseline verification](results/final/cpu/day13_baseline.json) reproduces those counts and all 560 CPU/T4 stop outcomes from the raw records.

| Miss category | Count | Evidence |
| --- | ---: | --- |
| Second fault after an earlier stop | 8 | The episode was never reached. |
| Transient gradient collapse | 8 | One anomalous attempt could not meet the original persistence gate. |
| Sustained gradient collapse | 4 | The original detector produced vanishing-gradient advisories. |
| Gradual gradient collapse | 5 | The original detector produced vanishing-gradient advisories. |

The archive contains emitted signals, with limited records of the reference values for rejected candidates. It cannot reliably assign each sustained or gradual miss to natural variation, baseline drift, or the prior loss and gradient gates. Those rows are identified individually in the [miss audit](results/final/cpu/day13_misses.csv).

The new preset configuration retains robust rolling references and short and long EWMAs. A persistent global collapse is evaluated while the loss remains above one quarter of its warm reference, replacing the 80% gate that excluded faults during otherwise improving training. A previously healthy global norm above `1e-6` can corroborate a one-attempt collapse at or below `1e-8` of its warm reference. This path still requires an eligible optimizer boundary, finite loss and a usable gradient. Skipped AMP updates and pending overflow cannot contribute evidence.

Soft statistical and LR advisories need three consecutive observations of the same type and have an eight-step re-emission cooldown. Suspicious observations still contribute to tier escalation and are recorded separately. Numerical faults, absolute gradient explosion and declared hard contracts retain immediate stopping behavior. Stable target history and a learning-rate limit are explicit task contracts. Keep those contracts disabled when the input pipeline or scheduler legitimately changes their values.

On the development scenarios, the new settings produced **96 of 104** stops with no false stops, versus 79 for the frozen detector. The eight missed episodes were unreached second faults. The development run varied the schedule and campaign length, so compare its contemporaneously measured warning rates rather than the archived Day 13 rate. Healthy warnings fell from **12/16 to 2/16** on this development run. The rules were fixed before opening the independent held-out campaign. [Development summary](results/final/cpu/development_summary.json)

Deliberate step gating, sparse experts, frozen subgraphs, and custom gradient transformations can produce very small gradients during legitimate training. For those workflows, configure the one-attempt collapse check explicitly and validate healthy runs with representative data. Use [the final report](final_optimization_report.md) for the independent validation.
