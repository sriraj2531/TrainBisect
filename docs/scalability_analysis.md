# Phase 2 scalability

The synthetic CPU campaign exercises an MLP, CNN, ResNet-18, ResNet-50 and a two-layer small Transformer. Each model has matched native, V7 monitoring, fixed synchronous and fixed asynchronous checkpoint, frozen Day 10, and optimized full-tool timings. MLP and CNN additionally run the full detector and ablation matrices. The benchmark uses identical seed, initialization, batch order, FP32 precision, SGD with momentum, and 24 steps across timing arms within each pair. Replicates alternate batch size 8 and 16. The 28-by-28 synthetic digit workloads are controlled short-run experiments.

The [timing table](results/day12/cpu/timings.csv) records end-to-end wall time, throughput, sampled process RSS, and retained disk consumption. Sampled RSS is the process high-water estimate over 5 ms observations, including PyTorch and other runtime allocations. CUDA memory and utilization are unavailable on this CPU host. The [replay table](results/day12/cpu/replay.csv) records localization work and status for all five architectures.

The five architectures also completed the Colab T4 campaign. Peak allocation across all full-profile trials was 2.93 GiB in a ResNet-50 replay. The GPU timing campaign used FP32, and separate CUDA checks verified AMP replay. Short runs and synthetic inputs limit how far throughput, memory and fault rates can be generalized. [T4 results](day12_gpu_report.md)

| Architecture | Parameters | Native samples/s | Full Phase 2 samples/s | Full sampled RSS | Full committed checkpoints |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP | 109,386 | 19,028 | 2,658 | 341 MiB | 2.15 MiB |
| CNN | 9,098 | 6,130 | 1,543 | 339 MiB | 0.28 MiB |
| ResNet-18 | 11,172,810 | 24.2 | 20.8 | 671 MiB | 299 MiB |
| ResNet-50 | 23,522,250 | 37.6 | 24.4 | 790 MiB | 630 MiB |
| Small Transformer | 71,818 | 1,595 | 844 | 715 MiB | 1.47 MiB |

The ResNet-18 workload uses the existing Day 9 low-stride architecture on 28-by-28 images. ResNet-50 uses the torchvision default downsampling strides. The runs therefore compare matched treatment on each architecture. Parameter count alone does not determine throughput across these architectures.
