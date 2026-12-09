# CPU detector comparison

Calibration used seeds 7 and 53. The frozen comparison used five disjoint seeds (11, 23, 37, 59, 83) on synthetic digits and cached MNIST. Each mode ran 80 cases with the same model, batches, and injection plan. The separate seed-42 MNIST probe was excluded from the held-out metrics.

| Metric | V1 Legacy | V2 Adaptive | V3 Hybrid | Comparison |
| --- | ---: | ---: | ---: | --- |
| Stopping precision | 39.2% | 100.0% | 100.0% | V3 reached the 95% target. |
| Stopping recall | 42.6% | 40.0% | 70.0% | V3 missed the 90% target. |
| Stopping F1 | 0.408 | 0.571 | 0.824 | V3 missed the 0.92 target. |
| Stopping false-positive rate | 1.7% | 0.0% | 0.0% | V2 and V3 had zero stopping false positives. |
| Mean detection latency, steps | 0 | 0 | 0 |  |
| Mean absolute localization error, steps | 0 | 0 | 0 |  |
| Mean verified window width, steps | 1 | 1 | 1 |  |
| Fault family accuracy, conditional | 65.0% | 71.4% | 100.0% | Only verified diagnoses matched to injections. |
| Fault family accuracy, overall | 27.7% | 28.6% | 70.0% | All executed injections. |
| Top-1 sample hit rate, conditional | 100.0% | 100.0% | 100.0% |  |
| Top-3 sample hit rate, conditional | 100.0% | 100.0% | 100.0% |  |
| End-to-end success, all executed injections | 42.6% | 40.0% | 70.0% |  |
| Mean diagnosis time | 0.2620 s | 0.2941 s | 0.3181 s | Includes false-stop investigations. |
| Median diagnosis time | 0.2609 s | 0.2925 s | 0.3242 s |  |
| Median clean run time with artifacts | 0.2608 s | 0.2053 s | 0.2323 s | Four legacy runs ended early. |
| Between-seed recall SD | 19.8% | 5.7% | 2.9% |  |

## Alerts and clean-run behavior

| Mode | Stopping step TP / FP / TN / FN | Stopping event TP / FP / FN | Warning step TP / FP / TN / FN | Critical step TP / FP / TN / FN | Clean stops / clean runs | Informational warnings on clean runs |
| --- | --- | --- | --- | --- | --- | ---: |
| V1 | 20 / 31 / 1839 / 27 | 20 / 31 / 27 | 16 / 121 / 1749 / 31 | 13 / 0 / 1870 / 34 | 4 / 10 | 14 |
| V2 | 28 / 0 / 2480 / 42 | 28 / 0 / 42 | 22 / 120 / 2360 / 48 | 28 / 0 / 2480 / 42 | 0 / 10 | 17 |
| V3 | 49 / 0 / 2222 / 21 | 49 / 0 / 21 | 27 / 216 / 2006 / 43 | 49 / 0 / 2222 / 21 | 0 / 10 | 37 |

Step counts de-duplicate alerts by attempt and require an exact injection-step match. Event counts pair the first unused alert within two steps after an actual injection. Unmatched alerts and injections are false positives and false negatives. Event counts have no true-negative denominator. V1 promotions count as stopping alerts and still retain warning severity. An unreached injection contributes no executed fault. A stop before it remains a false positive.

V1 stopped before 23 of 70 planned injections. Among the 47 injections reached by every mode, paired recall was V1 20/47 (42.6%), V2 17/47 (36.2%), V3 34/47 (72.3%).

The separate seed-42 MNIST recheck reproduced V1's false stop at step 10. V2 and V3 reached the step-12 NaN and both verified the window (11, 12].

## Fault-wise detection

| Fault | Planned per mode | V1 detected/executed | V2 detected/executed | V3 detected/executed |
| --- | ---: | ---: | ---: | ---: |
| Incorrect labels | 10 | 0/6 (0.0%) | 0/10 (0.0%) | 1/10 (10.0%) |
| Gaussian noise | 10 | 1/7 (14.3%) | 0/10 (0.0%) | 4/10 (40.0%) |
| Blank inputs | 10 | 0/7 (0.0%) | 0/10 (0.0%) | 10/10 (100.0%) |
| Out-of-range pixels | 10 | 5/6 (83.3%) | 8/10 (80.0%) | 10/10 (100.0%) |
| Combined label and noise | 10 | 1/8 (12.5%) | 0/10 (0.0%) | 4/10 (40.0%) |
| NaN pixels | 10 | 6/6 (100.0%) | 10/10 (100.0%) | 10/10 (100.0%) |
| Inf pixels | 10 | 7/7 (100.0%) | 10/10 (100.0%) | 10/10 (100.0%) |

| Severity | V1 detected/executed | V2 detected/executed | V3 detected/executed |
| --- | ---: | ---: | ---: |
| mild | 1/9 (11.1%) | 0/10 (0.0%) | 4/10 (40.0%) |
| moderate | 3/13 (23.1%) | 4/20 (20.0%) | 12/20 (60.0%) |
| one_pixel | 13/13 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| severe | 3/12 (25.0%) | 4/20 (20.0%) | 13/20 (65.0%) |

## CPU monitoring overhead

| Mode | Median time for 72 updates | Overhead vs unmonitored | Overhead vs V1 |
| --- | ---: | ---: | ---: |
| UNMONITORED | 0.0734 s | +0.0% | -74.1% |
| V1 | 0.2830 s | +285.4% | +0.0% |
| V2 | 0.2644 s | +260.0% | -6.6% |
| V3 | 0.3358 s | +357.3% | +18.6% |

Seven repetitions used a 12-step warm-up and rotated timing order. The measured section includes forward, backward, Adam, and optional monitoring. It excludes dataset loading, checkpoints, JSON export and diagnosis. All modes produced the same final loss. Memory overhead was not measured.

[V1 baseline](detection_baseline.json) ? [V2 adaptive](detection_adaptive.json) ? [V3 hybrid](detection_hybrid.json) ? [Frozen calibration](detection_calibration.json)
