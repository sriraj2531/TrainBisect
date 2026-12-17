# Runtime measurement

Enable `TrainBisect(..., measure_runtime=True)` to write runtime status and inspect `session.runtime_statistics()`. It reports collection, detector and logging times, checkpoint blocking, queue depth, checkpoint interval changes, retained bytes and the earliest recoverable step. The checkpoint manager measures capture, device transfer, serialization, integrity sealing and persistence. CPU runs have zero GPU transfer time.

Device transfer is included in capture. Serialization and sealing are included in persistence. Background writes can overlap training, and component times can overlap one another. Compare matched native, training-loop and fully flushed wall times. Replay timing covers localization and verification. The investigation timer also includes additional diagnostics.

API-launched runs publish current status and checkpoint names. The dashboard displays pending writes, checkpoint interval, retained storage, localization and investigation time. Use separate device profiling to measure GPU utilization and kernel overlap.

`RunLogConfig(metrics_interval=4)` retains the first, every fourth, anomalous, and final metric record. Anomaly events are buffered in this mode and flushed at a stop and on exit. Use the default interval when consumers need every snapshot. [Monitoring mode settings](monitoring_modes.md)

The final benchmark records matched runtime, checkpoint frequency and blocking, and replay over the same workloads. [Benchmark report](final_optimization_report.md) · [CPU profiling data](results/final/cpu/component_profile.json) · [T4 operator profile](results/final/gpu/operator_profile.json)
