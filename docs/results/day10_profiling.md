# Day 10 Phase A PyTorch profiling

Fifteen independent CPU traces captured four training steps each. The scope times below are
inclusive profiler CPU time. Forward includes nested activation hooks. The observer includes
forward, backward, monitor statistics, signal updates and detector execution. Read nested times
separately. Wall-clock overhead uses the independent timing repetitions. [PyTorch profiler documentation](https://docs.pytorch.org/docs/stable/profiler.html)

| CPU scope, inclusive ms/step | MLP | CNN | ResNet-18 |
| --- | --- | --- | --- |
| Forward | 1.776 | 4.993 | 469.946 |
| Loss | 0.077 | 0.059 | 0.088 |
| Backward | 0.435 | 1.184 | 318.147 |
| Optimizer | 0.260 | 0.219 | 20.116 |
| Activation stats | 1.155 | 3.790 | 317.499 |
| Weight norm + flags | 1.208 | 0.574 | 136.913 |
| Gradient norm + flags | 1.070 | 0.610 | 119.389 |
| Input stats | 0.319 | 0.297 | 0.463 |
| Sample loss signal | 0.025 | 0.032 | 0.048 |
| Detector | 0.116 | 0.144 | 0.396 |
| Observer | 5.492 | 8.384 | 1049.882 |

| CPU scope, inclusive ms per trace | MLP | CNN | ResNet-18 |
| --- | --- | --- | --- |
| Checkpoint writes | 6.735 | 6.372 | 132.497 |
| Status files | 3.758 | 3.726 | 5.850 |
| Metric dictionary conversion | 0.765 | 0.832 | 5.657 |
| JSON serialization | 0.568 | 0.577 | 2.471 |
| JSONL writes | 0.274 | 0.219 | 0.778 |
| JSONL flushes | 0.089 | 0.170 | 0.062 |

| Model | Forward hook invocations | aten::item calls | Reduction events |
| --- | --- | --- | --- |
| MLP | 28 | 320 | 272 |
| CNN | 32 | 344 | 280 |
| ResNet-18 | 244 | 2960 | 2480 |

The forward hook is responsible for leaf activation statistics. TrainBisect registers no backward
hooks in this frozen implementation. The backward scope measures PyTorch autograd work.
The operator counts include all profiled activity. An aten::item event is a scalar extraction
on CPU and should be correlated with transfer and runtime synchronization events in a CUDA trace.
The frozen norm and activation paths convert tensors to FP64 and materialize scalar values
repeatedly. Parameter and activation collection are the initial optimization targets.
The verified CUDA traces show scalar-transfer and runtime synchronization counts for each model.
[Verified GPU baseline](day10/gpu/baseline/README.md)

The differential fixture also exposed finite-input overflow in the frozen FP64 reference. The norm
of [1e300, 1e300] was serialized with an infinity marker even though both inputs and the
mathematical norm are finite. Its input NaN and Inf flags remained false. This is a numerical
correctness case for the optimization phase.

[Component ranges and operator totals](day10/cpu/profiler_components.csv) ·
[Operator counts](day10/cpu/profiler_counts.csv) · [Trace hashes](day10/cpu/run_checksums.json).
Full Chrome traces and their ZIP are in the local runs/day10-cpu-baseline directory and its
adjacent results ZIP. Profiler result files use different units from the timing tables. The
archive scope contains complete CPU captures. [Day 10 CUDA operator counts](day10/gpu/baseline/profiler_counts.csv)

## Optimized CPU profiling

| Model | Current V3 item calls | Optimized full item calls | Adaptive item calls |
| --- | ---: | ---: | ---: |
| MLP | 320 | 8 | 8 |
| CNN | 344 | 8 | 8 |
| ResNet-18 | 2,960 | 28 | 28 |

The counts cover all operators from four profiled steps. On CPU, ResNet-18
monitor collection fell from 834.45 ms per trace in current V3 to 30.61 ms in full
mode. Inclusive hook time was 1,109.29 ms in current V3, 818.35 ms in full mode,
and 414.89 ms in adaptive mode. Hook time includes its nested reductions. Checkpoint,
serialization and status ranges remain independently available.
[Candidate operator counts](day10/cpu/optimized/candidate_profiler_counts.csv) ·
[Candidate component times](day10/cpu/optimized/candidate_profiler_components.csv)

On a synthetic development stream of 4,096 observations using seed 411 and a
16-observation window, rolling reference plus score plus update took a median
7.63 microseconds per observation for median/MAD, 64.85 for z-score and 68.67 for
EMA. All three flagged the 15 injected positive outliers at the default score
threshold. These are Python process CPU times over seven repetitions after
warm-up. The held-out MNIST results use the robust V3 reference.
[Reference method timings](day10/cpu/optimized/calibration_method_cost.json)

## Optimized CUDA profiling

The returned optimized T4 run showed fewer item calls, device-to-host copies,
and CUDA runtime synchronizations in every optimized full-mode trace. On
ResNet-18 the observer range fell from 626.33 to 250.13 ms of inclusive CPU time
across four profiled steps when compared with current V3 in the same candidate
process. Checkpoint saves dominated the wall-clock ResNet-18 run.
[CUDA counts, wall times, and checkpoint analysis](day10/gpu/optimized/README.md#profiler-results-and-remaining-costs)
