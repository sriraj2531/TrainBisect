# Verified Day 9 Kaggle results

The standard CUDA campaign completed on an NVIDIA Tesla T4. Archive checksums passed, all 378
planned experiment IDs were accounted for, and the tables were reproduced from the recorded
measurements. The executed notebook matched the pinned source cells and finished all 12 code
cells. [Verification record](verification.json) · [Hardware and source revision](environment.json)

- [Coverage report](gpu_evaluation_report.md) and [full metrics](summary.json)
- [Detection](detection_metrics.csv), [localization](localization_metrics.csv), [diagnosis](diagnosis_metrics.csv), and [sample ranking](sample_ranking_metrics.csv)
- [Performance](performance_metrics.csv) and [replay efficiency](replay_efficiency.csv)
- [CUDA checks](cuda_verification.json), [frozen configuration](benchmark_config.json), and [experiment manifest](experiment_manifest.json)

The three raw JSONL streams are gzip-compressed in [raw_results](raw_results/). Decompressing
them yields the original archive bytes. The [archive manifest](archive_integrity_manifest.json)
records SHA-256 checksums under the original ZIP member names. The other published result files
retain their original bytes.

[CPU and GPU comparison](../../../day9_report.md#cpu-and-gpu-comparison) · [Replay figure](figures/replay_efficiency.png) · [GPU memory figure](figures/gpu_peak_memory.png)
