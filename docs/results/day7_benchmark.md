# Day 7 CPU benchmark

Calibration used seeds 13 and 47. The frozen data-fault matrix used seeds 3, 17, 29, 67, and 97, on synthetic digits and real MNIST. Each available detector ran 80 paired cases. V4 had no implementation or results in the synchronized repository.

## Held-out data-fault matrix

| Mode | Event TP / FP / FN | Step TN | Precision | Recall | F1 | Clean stops / runs | Mean detection latency |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| V1 | 33 / 6 / 32 | 2244 | 84.6% | 50.8% | 0.635 | 1/10 | 0.000 steps |
| V2 | 28 / 0 / 42 | 2480 | 100.0% | 40.0% | 0.571 | 0/10 | 0.000 steps |
| V3 | 47 / 10 / 17 | 2042 | 82.5% | 73.4% | 0.777 | 2/10 | 0.043 steps |
| V5 | 62 / 10 / 2 | 1809 | 86.1% | 96.9% | 0.912 | 2/10 | 0.000 steps |

Event matching uses the earliest unused stopping alert at the injection step or within two later steps. Exact-step false positives and false negatives are stored separately. Step true negatives count attempted healthy steps without a stop. Event recall uses executed injections, and early stops count as false alarms. Informational warnings are scored separately in the JSON.

| Fault | V1 detected/executed | V2 detected/executed | V3 detected/executed | V5 detected/executed |
| --- | ---: | ---: | ---: | ---: |
| Incorrect labels | 0/9 | 0/10 | 2/9 | 7/9 |
| Gaussian noise | 4/10 | 0/10 | 4/9 | 9/9 |
| Blank inputs | 0/9 | 0/10 | 9/9 | 9/9 |
| Out-of-range pixels | 8/9 | 8/10 | 9/9 | 9/9 |
| Labels + Gaussian noise | 2/9 | 0/10 | 5/10 | 10/10 |
| NaN pixels | 9/9 | 10/10 | 9/9 | 9/9 |
| Inf pixels | 10/10 | 10/10 | 9/9 | 9/9 |

| Mode | Family accuracy | Strict subtype | Top-1 / 3 / 5 | Localization error | Mean diagnosis | Overall end-to-end |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| V1 | 57.6% | 0.0% | 97.0% / 97.0% / 97.0% | 0.000 steps | 0.3182 s | 49.2% |
| V2 | 71.4% | 0.0% | 100.0% / 100.0% / 100.0% | 0.000 steps | 0.3456 s | 40.0% |
| V3 | 100.0% | 76.6% | 97.9% / 97.9% / 97.9% | 0.043 steps | 0.3409 s | 71.9% |
| V5 | 100.0% | 69.4% | 100.0% / 100.0% / 100.0% | 0.000 steps | 0.4412 s | 96.9% |

Family, strict subtype, and Top-K accuracy are conditional on verified matched diagnoses. Strict subtype requires a specific recorded signature for each constituent, such as a changed target, blank or out-of-range pixels, or signed non-finite input evidence. Unusual texture alone cannot establish Gaussian noise. Overall success uses every executed fault and requires the true injection in the verified window plus a top-three sample hit.

## Training dynamics

These separate runs use seeds 202 and 303, the same MLP, and a step-10 scheduled activation, loss, optimizer, or parameter change. The match window is three steps. Each cell counts matched stopping events over executed faults. Informational and late signals are reported separately.

| Fault | V1 | V2 | V3 | V5 |
| --- | ---: | ---: | ---: | ---: |
| Exploding Gradient | 1/1 | 2/2 | 2/2 | 2/2 |
| Vanishing Gradient | 0/1 | 0/2 | 0/2 | 0/2 |
| Learning Rate Spike | 1/1 | 2/2 | 2/2 | 2/2 |
| Loss Spike | 1/1 | 2/2 | 2/2 | 2/2 |
| Training Stagnation | 0/1 | 0/2 | 0/2 | 0/2 |
| Gradual Degradation | 1/1 | 0/2 | 0/2 | 0/2 |
| Non Finite Weight | 1/1 | 2/2 | 2/2 | 2/2 |
| Non Finite Activation | 1/1 | 2/2 | 2/2 | 2/2 |

V2, V3, and V5 recorded vanishing gradients and plateaus as warnings in both trials. Each stopped the gradual ramp at step 15, five steps after injection, outside the three-step matching window. V1 had a premature stop at step six on one seed, including the matching clean control.

## Efficiency

| Mode | Median for 72 updates | Overhead vs unmonitored | Overhead vs V1 |
| --- | ---: | ---: | ---: |
| UNMONITORED | 0.0961 s | +0.0% | -73.5% |
| V1 | 0.3632 s | +277.8% | +0.0% |
| V2 | 0.3141 s | +226.7% | -13.5% |
| V3 | 0.3826 s | +298.0% | +5.3% |
| V5 | 0.3919 s | +307.7% | +7.9% |

Seven repeats measured one-thread CPU training after 12 warm-up updates. Includes monitoring but excludes dataset loading, artifact writes, and diagnosis. All timed loops produced the same final loss. Memory overhead was not measured.

| Checkpoint interval | Bisect replayed steps | Linear steps | Bisect time | Linear time |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 17 | 73 | 0.0974 s | 0.1402 s |
| 10 | 22 | 73 | 0.0867 s | 0.1298 s |
| 25 | 142 | 73 | 0.3214 s | 0.1254 s |
| 50 | 142 | 73 | 0.2897 s | 0.1394 s |
| 100 | 542 | 73 | 0.8951 s | 0.1329 s |

[Machine-readable measurements and configurations](day7_benchmark.json)
