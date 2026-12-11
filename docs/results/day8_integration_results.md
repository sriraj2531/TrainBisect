# Day 8 integration results

The fixed CPU matrix executed 16 training runs on December 11, 2026. All 16 passed the expected
training and API outcomes, and headless Chrome rendered all 16 through the running FastAPI service
and Vite dashboard. The fixtures use a linear regressor, the existing small MLP, and a tiny Conv2d
regressor. This matrix verifies integration paths and recovery behavior.

Browser version was Chrome/158.0.8127.108. The dashboard check selected each run independently
and inspected its status, loss and global gradient charts, available markers and windows, report
timeline, and ranked sample evidence. The API runs list matched the set of 16 run IDs. The two digit
data fixtures also exercised the manual bisection and sample endpoints.

The window notation (a, b] indicates the last verified healthy and first reproducible stopping
attempts. In the learning-rate case, the schedule changed on step 10 and the stopping symptom
first reproduced on step 11. The evidence supports reviewing the schedule. The sample ranking
describes the replayed batch.

| Scenario | Mode | Injected step | Stopping step | Localization | Diagnosis or evidence | Report | API | Chrome | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01-clean-v3 | V3 | ??? | ??? | ??? | ??? | ??? | Yes | Yes | Pass |
| 02-nan-v3 | V3 | 4 | 4 | (3, 4] | sample_numerical_anomaly, sample 33 | Yes | Yes | Yes | Pass |
| 03-inf-v5 | V5 | 4 | 4 | (3, 4] | sample_numerical_anomaly, sample 33 | Yes | Yes | Yes | Pass |
| 04-loss-spike-v3 | V3 | 10 | 10 | (9, 10] | training_dynamics | Yes | Yes | Yes | Pass |
| 05-gradient-explosion-v5 | V5 | 10 | 10 | (9, 10] | layer_gradient_anomaly, sample 8 | Yes | Yes | Yes | Pass |
| 06-corrupt-input-v3 | V3 | 5 | 5 | (4, 5] | input_distribution, sample 21 | Yes | Yes | Yes | Pass |
| 07-label-change-v5 | V5 | 5 | 5 | (4, 5] | target_label_change, sample 21 | Yes | Yes | Yes | Pass |
| 08-learning-rate-v5 | V5 | 10 | 11 | (10, 11] | learning_rate_evidence, sample 59 | Yes | Yes | Yes | Pass |
| 09-nonreproducible | V3 | 4 | 4 | not_reproduced | ??? | Yes | Yes | Yes | Pass |
| 10-missing-checkpoint | V3 | 4 | 4 | unavailable | ??? | Yes | Yes | Yes | Pass |
| 11-missing-sample-ids | V5 | 4 | 4 | (3, 4] | unavailable | Yes | Yes | Yes | Pass |
| 12-replay-error | V3 | 4 | 4 | investigation_error | ??? | Yes | Yes | Yes | Pass |
| 13-no-replay-provider | V3 | 4 | 4 | unavailable | ??? | Yes | Yes | Yes | Pass |
| 14-vanishing-warning | V3 | 10 | Warning only | ??? | ??? | ??? | Yes | Yes | Pass |
| 15-clean-v5 | V5 | ??? | ??? | ??? | ??? | ??? | Yes | Yes | Pass |
| 16-cnn-nan-v5 | V5 | 4 | 4 | (3, 4] | sample_numerical_anomaly, sample 103 | Yes | Yes | Yes | Pass |

The NaN and Inf signal was preserved when replay could not locate a boundary. Missing sample IDs
allowed the boundary to be verified while ranking was unavailable. The vanishing-gradient fixture
recorded nine warnings and completed all 24 planned attempts. Clean V3 and V5 each completed
six attempts without a stopping event.

The machine-readable file includes expected and observed values, the presence of warning or stopping
evidence, and whether the cause evidence matched where the fixture supplied an expectation.
[JSON results](day8_integration_results.json)

The [Day 8 report](../day8_report.md) describes how to reproduce the run, the browser check, and the
regression suite. GPU execution, performance characterization, and cross-architecture detector
calibration remain outside this matrix.
