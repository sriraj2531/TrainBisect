# Prepare TrainBisect 0.3.0 with tiered monitoring and verified CUDA benchmarks

Base branch `main`. Head branch `feature/detection`. Local draft for review.

## Summary

- Add Lite, Balanced and Full monitoring presets. Expose their tiers, warnings and transition history in the Python API and dashboard.
- Reduce checkpoint writes and stream integrity verification during serialization while retaining full-precision state and verified replay.
- Improve V3 gradient-collapse confirmation and debounce weak warnings. Preserve the existing configuration for callers that omit a preset.
- Include the package examples, reproducible benchmark notebooks and pinned CPU and CUDA evidence.

## Validation

- The held-out campaigns completed 726 CPU and 747 T4 trials without errors. All 80 replay or diagnosis cases localized exactly on each device.
- Balanced caught 72/78 episodes with 100% observed precision, 92.3% recall, 0.960 F1 and zero false stops on both devices. Four of 12 healthy runs warned.
- Balanced was 1.18×–2.22× faster on CPU and 1.19×–3.07× faster on T4 than frozen Day 13. Median Balanced T4 overhead remained 65.3%–264.2% above native.
- The local suite passed 1,265 Python tests, 240 frontend tests and five browser scenarios. The built wheel installed and ran all three CPU examples. All 109 Kaggle correctness tests passed.

## Default recommendation

Keep the existing V3 default. Recommend Balanced as the general-purpose opt-in for adaptive detail and Lite for throughput-sensitive workloads. The healthy-warning and GPU-overhead goals remain open.

[Full optimization report](final_optimization_report.md) · [CPU evidence](results/final/cpu/README.md) · [GPU evidence and limitations](results/final/gpu/README.md)
