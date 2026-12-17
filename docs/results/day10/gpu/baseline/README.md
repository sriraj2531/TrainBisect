# Verified Day 10 GPU baseline

The returned Colab archive was generated on a Tesla T4 with CUDA 13.0 and PyTorch
2.14.1+cu130 using the exact Day 9 implementation at
af078425b31dedad0c3287d091ed4fefaadc5050. The profiler runner was pinned to
823a35dc695685ad0187d06fa02cd9eedfdaa585. The executed notebook retained the output of
an earlier successful run of the same protocol. The downloaded archive came from the
later rerun on 14 December 2026. The measurements here come from that archive.

- ZIP SHA-256 is
  39b17f656322453470ea871bece7167f6eb273d65a60648f2de372d17a14daff.
- All 23 manifest entries matched. All 45 timing records covered the expected model,
  mode and repetition combinations. The same final training-state fingerprint was
  observed across the five arms in all nine model and seed groups.
- The aggregate table was recomputed from the raw timings. CUDA kernel, device-to-host
  transfer and CUDA runtime synchronization events were recounted in all 15 raw
  four-step traces and matched the reported counts.
- The archive is under artifacts/day10_kaggle in the local workspace. The raw
  timings, tables, environment, configuration and manifest are versioned here. The
  full compressed traces are in the ZIP. [Manifest](checksums.json)

| Model | Bare PyTorch, median total | Frozen V3, median total | Paired overhead | Frozen V3, P95 step | Frozen V3, median checkpoint time |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 18.67 ms | 137.84 ms | 651.7% | 11.87 ms | 12.73 ms |
| CNN | 21.89 ms | 161.73 ms | 606.8% | 12.16 ms | 9.48 ms |
| ResNet-18 | 292.69 ms | 4,762.50 ms | 1,527.2% | 230.94 ms | 3,337.37 ms |

| Model | Frozen V3 item calls | Frozen V3 device-to-host copies | Frozen V3 runtime syncs |
| --- | ---: | ---: | ---: |
| MLP | 320 | 342 | 348 |
| CNN | 344 | 366 | 372 |
| ResNet-18 | 2,960 | 3,270 | 3,276 |

The observer-only ResNet-18 arm took a median 1,499.91 ms, including activation and
parameter collection. Activation hooks alone took 898.79 ms. Scalar reductions and
transfers are candidates for optimization. Checkpoint time is reported separately
because it accounts for much of the end-to-end ResNet-18 time in this Colab run.
Counts include the runtime events produced by the training and measurement boundaries.
[Timing summary](timing_summary.csv) · [Profiler counts](profiler_counts.csv)

This is a new baseline on Colab. The Day 9 historical T4 overheads from Kaggle
were 404.4% for MLP, 572.2% for CNN and 454.9% for ResNet-18. Use paired runs from
one host and runtime to estimate the effect of an optimization.
