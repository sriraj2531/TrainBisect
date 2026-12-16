# Day 6 CPU fault evaluation

Measured on December 9, 2026, with PyTorch 2.15.0+cpu and one CPU thread per run. The synthetic matrix used 192 rows, batch size 16, seed 42, fault seed 73, three epochs, and checkpoint interval eight. The MNIST runs used a 128-image subset and two epochs.

A clean case passes if it finishes without a stopping alert. A faulty case passes if the verified window contains the injection and an affected sample ranks in the top three.

| Experiment | Architecture | Injected fault | Actual step | Detected step | Verified window | Identified IDs | Diagnosis (s) | Result |
| --- | --- | --- | ---: | ---: | --- | --- | ---: | --- |
| clean | MLP 784-128-64-10 | None | None | Not Measured | Not Measured | Not Measured | Not Measured | pass |
| label | MLP 784-128-64-10 | label | 30 | Not Measured | Not Measured | Not Measured | Not Measured | fail |
| gaussian | MLP 784-128-64-10 | gaussian | 30 | Not Measured | Not Measured | Not Measured | Not Measured | fail |
| blank | MLP 784-128-64-10 | blank | 30 | Not Measured | Not Measured | Not Measured | Not Measured | fail |
| abnormal | MLP 784-128-64-10 | abnormal | 30 | 30 | (29, 30] | 39, 119, 120, 166 | 0.4892 | pass |
| multiple | MLP 784-128-64-10 | label, gaussian | 30 | Not Measured | Not Measured | Not Measured | Not Measured | fail |
| nan | MLP 784-128-64-10 | nan | 30 | 30 | (29, 30] | 119 | 0.3516 | pass |
| MNIST NaN planned at 12 | MLP 784-128-64-10 | NaN not reached | None | 10 | (9, 10] | Not Measured | 0.2529 | fail |
| MNIST NaN planned at 8 | MLP 784-128-64-10 | nan | 8 | 8 | (7, 8] | 57670 | 0.5521 | pass |

## Synthetic matrix metrics

- Stopping alerts had 2 TP, 0 FP, 234 TN, and 4 FN. Precision was 1.0000, recall 0.3333, and F1 0.5000.
- Counting every report as an alert gave 4 TP, 63 FP, 171 TN, and 2 FN.
- For the two matched stopping alerts, mean latency and localization error were zero steps. Both windows were one step wide. Mean diagnosis time was 0.4204 seconds.
- Both verified rankings found affected samples in the top three. Conditional mean sample precision and recall were 1.00 and 1.00. The four missed stopping detections had no ranking.

Gaussian and combined faults produced layer warnings at injection. Those warnings stayed informational under the evaluated policy. The MNIST run scheduled for step 12 stopped on a gradient warning at step 10, before its NaN injection. The step-8 MNIST run exercised successful real-data localization separately.

[Machine-readable measurements](day6_cpu_evaluation.json)
