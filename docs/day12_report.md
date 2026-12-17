# Day 12 integration and Kaggle handoff

The CPU campaign uses the pinned Day 10 baseline `3dbde12165be7c17292fae6add45129dd5864d6c` and candidate `9eda8ec57a8da9890ab861e9e605da3a551921af`. The Kaggle source package pins `dcd0bf2cd8ce8f8f22c28c92cb85641689c404ab`, which includes the Windows status retry, browser fixes, operator profile and raw replay scoring. Benchmark workloads and detector policies are the same across the two Phase 2 pins. V3 remains the stable default.

See the [task-by-task implementation report](day11_report.md), [CPU benchmark report](final_benchmark_report.md), [verified Colab T4 evaluation](day12_gpu_report.md), and [scalability results](scalability_analysis.md).

## Repository status

The fetched `origin/main` was `beb10e093fda9f25d9a6f4be4405a0fd3bd4d887` and already belonged to the history of the development branch. `origin/feature/detection` started at the frozen Day 10 pin and `origin/feature/replay` was `1c36cb1`. The local review refs are `phase2/member1-detection` at `d7dd96e` and `phase2/member2-runtime` at `785b406`. The runtime review ref is stacked on the detection changes. All Phase 2 changes are local to `feature/detection`. The two pre-existing notebook edits and two untracked Day 9 artifacts were preserved.

## Local verification

- Python, backend and integration suite recorded 1,194 passes, zero failures and three CUDA skips. The optimized Day 10 differential run matched all 21 fixtures.
- Frontend recorded 238 passes across 15 files, plus successful lint and production build.
- Headless Chrome launched a healthy V6 MLP and a V7 CNN with an injected NaN input. The runs published their timelines and the faulted run localized step 12 through both the automatic investigation and manual bisection.
- The final notebook and ZIP ran through the complete offline CPU smoke path. That path recorded 106 completed pilot trials, 14 V4 skips and zero errors. Every exported member matched the results checksum manifest.

## Execute on Kaggle

1. Import [day12_gpu_benchmark.ipynb](../notebooks/day12_gpu_benchmark.ipynb). The notebook includes the verified source ZIP. Leave `SOURCE_ZIP=None` to use the embedded copy or a matching ZIP already attached to the notebook.
2. In notebook settings, select a Tesla T4 GPU accelerator. A two-T4 allocation can be used with a single GPU. The campaign uses one device. Keep `ALLOW_CPU_SMOKE=False`.
3. Use `PROFILE="pilot"` for the device preflight, compatibility tests and 120 planned trials. Use `PROFILE="full"` to run that pilot followed by 1,068 full trials. The runner explicitly records V4 as unavailable, which accounts for 14 pilot trials and 112 full trials. No credentials or dataset download are required.
4. Run all cells. The default uses Kaggle's PyTorch environment and installed dependencies. If the notebook reports missing auxiliary modules, attach a compatible wheelhouse and set `WHEELHOUSE`, or enable internet and set `INSTALL_WITH_INTERNET=True`.
5. Download the executed notebook and `/kaggle/working/trainbisect_day12_results.zip`. The archive contains hardware metadata, device preflight and pytest logs, JUnit results, manifests, JSONL records, CSV tables, operator counts, replay scores, figures and file checksums.

| Profile | Detector trials | Timing and ablation trials | Replay trials | Total |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 98 | 19 | 3 | 120 |
| Full | 784 | 224 | 60 | 1,068 |

The executed notebook and results archive were received from Colab with a Tesla T4. CUDA and mixed-precision preflight checks passed. The raw trial records, detection, overhead, and replay scores were verified in the [GPU evaluation](day12_gpu_report.md).

## Reproduce the source bundle

```powershell
.\venv\Scripts\python.exe -m experiments.day12_handoff --revision dcd0bf2cd8ce8f8f22c28c92cb85641689c404ab
```

The generator archives committed sources only. It records the frozen and candidate revisions, computes file-level SHA-256 validation data and embeds both the ZIP and its expected digest in the notebook. The source ZIP SHA-256 is `95d2fe6909210f491b1ee467aa629354d8869983fbd5d894ce93da2ff9721d52`.
