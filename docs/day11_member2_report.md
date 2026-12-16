# Day 11 diagnosis, API and packaging

Day 11 continues the Member 2 work on the replay branch. The Python package version is **0.2.0**. The existing HTTP API version remains **0.1.0**, with additive routes and optional query parameters.

## Delivered

- Sample attribution uses `torch.func` for supported row-independent operations. The original-batch fallback preserves shared computation for models such as training-mode BatchNorm. Loss-led shortlisting records which gradient measurements were omitted and uses full attribution when loss evidence is diffuse or a stopping gradient anomaly is present.
- Reports distinguish observations, the verified stopping step, suspected causes and matched intervention evidence. The post-localization budget limits scheduled analysis time and repeat attempts. It preserves the stopping evidence when diagnosis cannot finish.
- The API supports filtered, paginated run artifacts, run comparison, and Markdown and HTML downloads. The dashboard shows the replay strategy, fidelity evidence, budgets and ranked causes. The server reads only recognized run artifacts, rejects path aliases, and uses restricted checkpoint loading.
- The package installs the `trainbisect` CLI with an offline demo, report rendering and a local API server. The optional Hugging Face adapter was tested with Transformers 5.27.0 and Accelerate 1.16.0. It stops on the recorded anomaly before the failing optimizer update, and it preserves the original training exception.
- Campaign acceptance checks every planned trial ID. Empty, missing, duplicate, substituted, failed or skipped trials cannot satisfy the CPU or CUDA diagnosis campaign. Replay controls also require the correct verified boundary. Both CUDA notebooks and the embedded Day 11 diagnosis program have syntax checks.

## Reproduce the checks

Use fresh output directories. The CPU campaign uses the frozen Day 9 V3/V5 seeds, MNIST tensors, fault matrix, and stopping-policy denominators.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp runs/day11-member2/pytest-recheck
.\.venv\Scripts\python.exe -m experiments.day11_diagnosis --held-out --output runs/day11-member2/held-out-recheck
.\.venv\Scripts\python.exe -m experiments.day11_diagnosis --output runs/day11-member2/cases-recheck --wine-csv data/winequality-red.csv --repeats 11
```

The tabular example uses the red subset of the UCI Wine Quality dataset. The experiments inject the fault deliberately into one input row. The ResNet-18, tabular regression and retention soak verify behavior on known injections. They do not estimate fault incidence or model quality in production. [UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality)

```powershell
cd frontend
npm.cmd test -- --pool=threads --maxWorkers=4
npm.cmd run lint
npm.cmd run build
```

The continuation check passed 1,178 Python tests with two skips: optional Trainer
dependencies were absent from the base environment, and CUDA was unavailable.
Using the cached Trainer dependencies, the follow-up run passed all 28 targeted
checks: five Trainer tests, 20 campaign acceptance cases and three source-package
and notebook checks. The frontend passed 239 tests, lint and the production build.
The full Python JUnit report is `runs/day11-continuation/python-tests.xml`.

## Held-out CPU diagnosis

The continuation campaign completed the frozen 400-case V3/V5 roster. All 400
stopping steps matched the Day 9 CPU records. These measurements retain the
frozen detector settings; the default remains V3.

The exact-roster checks accepted all 400 diagnosis trials, 24 timing trials and
24 replay controls. Every replay control found the correct boundary. Report
generation took a median of 0.672 s and p95 of 1.244 s. Some functional tests and
wheel checks ran concurrently, so these timings are not an isolated performance
comparison. The [summary](results/day11/cpu/diagnosis-summary.json),
[environment](results/day11/cpu/environment.json),
[trial roster](results/day11/cpu/experiment_manifest.json) and
[integrity manifest](results/day11/cpu/archive_integrity_manifest.json) are
preserved with compressed journals in `docs/results/day11/cpu/raw_results/`.
The underlying run directory is `runs/day11-continuation/held-out`.

| Measure | V3 | V5 |
| --- | ---: | ---: |
| Fault-stop precision | 60.4% | 29.0% |
| Recall on executed stop-eligible faults | 96/104 (92.3%) | 54/58 (93.1%) |
| False stops on clean runs | 8/20 (40.0%) | 16/20 (80.0%) |
| Verified live stopping boundaries | 151/159 (95.0%) | 182/186 (97.8%) |
| Top-1 cause, detected cases with a known target | 48/63 (76.2%) | 26/34 (76.5%) |
| Top-3 cause, detected cases with a known target | 55/63 (87.3%) | 30/34 (88.2%) |
| Top-3 cause, all applicable cases with a known target | 55/94 (58.5%) | 30/49 (61.2%) |
| Diagnosis coverage on detected observable faults | 96/104 (92.3%) | 54/58 (93.1%) |
| Sample-ranking coverage | 16/32 (50.0%) | 8/16 (50.0%) |
| Injected sample ranked first, among ranked runs | 16/16 | 8/8 |

The high clean false-stop rates limit these detectors at the frozen settings.
Eight V3 stops and four V5 stops did not reproduce during localization. Conditional
cause accuracy excludes missed stops and unknown target categories; the
end-to-end row retains missed stops in its denominator. The sample-ranking
results cover half the eligible runs, so the perfect conditional rank does not
imply complete attribution coverage. No incorrect strongly supported diagnosis
was observed among 16 V3 and eight V5 cases with known targets; these are small
sample counts.

## CPU attribution and case studies

The large-batch profile used 384 rows, one PyTorch thread, one warmup per variant and 11 timed repetitions on an Intel Core Ultra 7 155U. Process RSS includes PyTorch and the Python runtime. Functional verification ran concurrently with some timed work.

| Gradient method | Measured rows | Median | p95 | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Original batch autograd | 384 | 970.5 ms | 1,048.0 ms | 286.8 MiB |
| Vectorized | 384 | 173.9 ms | 363.9 ms | 293.0 MiB |
| Vectorized with loss shortlist | 32 | 25.1 ms | 112.0 ms | 292.7 MiB |

Both vectorized methods matched original-batch gradient norms for the measured rows and ranked the injected row first. This profile uses a fault with a clear loss signal. A separate preliminary profile made the row primarily a gradient outlier and showed that loss shortlisting can alter ranking. Configure full attribution when that trade-off matters.

| Case | Verified step | Rank of injected row | Diagnosis time | Intervention replays | Checkpoint bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST ResNet-18, 11.2M parameters | 6 | 1 | 35.26 s | 3 | 89,574,515 |
| UCI tabular regression | 9 | 1 | 0.17 s | 4 | 65,388 |
| Retention soak, 600 attempts | 600 | 1 | 2.03 s | 2 | 73,153 |

The restored attempt matched the recorded metrics and anomalies in all three cases. The ResNet-18 control was inconclusive because the candidate removal also changes the BatchNorm statistics and no suitable control row was available. The tabular and retention runs reproduced the stopping symptoms under their matched controls and cleared them under candidate removal. The retention run held four checkpoints and evicted four while preserving step zero and the checkpoint before the failure. Raw trials and timings are in `runs/day11-member2/scenarios-release/results.json`.

## Installation and demo

The refreshed wheel at `runs/day11-continuation/release/trainbisect-0.2.0-py3-none-any.whl` has SHA-256 `0a983971df92188aa3defe7185fe41bdd6131db9def346c99448dfb3504224bb`. It was installed and exercised from an empty working directory. All 84 packaged Python modules and six benchmark assets matched the checkout at build time. The installed demo reproduced the stopping step at 4, matched the live observation, and ranked sample 33 first with matched intervention evidence. The installed API passed the report, comparison, benchmark and pagination checks and localized a cached MNIST test failure at step 5. `pip check` found no broken requirements. The wheel verification details and the rendered demo are in `runs/day11-continuation/release`. The previous wheel under `runs/day11-member2/release` predates the latest CLI, session and API changes.

## CUDA handoff

The local Python environment uses CPU-only PyTorch. The [pinned Day 11 CUDA notebook](../notebooks/day11_cuda_replay.ipynb) verifies the source ZIP, runs the frozen 36-control roster and CUDA AMP test, then collects the held-out diagnosis and timing journals. The refreshed source ZIP is `runs/day11-continuation/cuda/trainbisect_day11_cuda_source.zip`. Its SHA-256 is `e1da56b1782ea3f928e048148d26b1dead6b3da1e7199e07f8dfbf5d3c887b76`. Every archived file matched the checkout when packaged, and the runtime source fingerprint matched independently. The previous bundle under `runs/day11-member2/verified-cuda` is superseded. Follow the [Day 11 handoff](day11_cuda_handoff.md) for the complete run and returned-evidence checks. To run just the replay and AMP checks on CUDA, verify the ZIP checksum before extracting it and run:

```sh
python -m experiments.day10_cuda_replay run --output /kaggle/working/day11-cuda-controls --download
python -m experiments.day10_cuda_replay verify --output /kaggle/working/day11-cuda-controls
python -m pytest -q tests/test_replay_training_compatibility.py -k cuda
```

### First returned CUDA attempt

The submitted [result ZIP](results/day11/cuda-attempt1/trainbisect_day11_cuda_results.zip)
has SHA-256 `2c39599925b46dca09ed1c351b13163de8ba44b5fc5e8c7059c39a8394a0d59d`.
It used a Tesla T4, PyTorch 2.14.1+cu130 and Torchvision 0.29.1+cu130.
The [verification record](results/day11/cuda-attempt1/verification.json) preserves
the source identities and outcome.

All 36 replay controls matched the frozen boundaries with zero error. Their
file integrity, device preflight and comparison were independently verified
from the exact submitted source bundle. The CUDA AMP test passed once with
zero failures, errors or skips. These results validate that earlier snapshot.

The diagnosis subprocess exited with code 1. The archive contains no diagnosis
or timing journals and reports `complete: false`. Its source archive digest is
`af99ba55feb0478d13a4528c6dfe237f830a415a38a0db4ea3e1bcff40f6c9b1`, which matches
the older local bundle `runs/day11-member2/trainbisect_day11_cuda_source.zip`,
rather than the current notebook pin. That older bundle lacks the
`campaign_acceptance` helper imported by the current diagnosis program. The
resulting import error was reproduced locally; the submitted ZIP does not
include the remote traceback, so the exact remote exception remains unconfirmed.

**Day 11 remains pending GPU diagnosis validation.** Rerun the notebook with the
matching pinned source ZIP under `runs/day11-continuation/cuda/` and preserve the
default `SOURCE_SHA256`. GPU diagnosis accuracy, sample coverage and monitor
overhead cannot be assessed from this incomplete submission. The published
[Day 10 CUDA evidence](day10_member2_report.md#cuda-acceptance) covers its own
earlier snapshot.
