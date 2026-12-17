# TrainBisect 0.3.0 release validation

The release review started on `feature/detection` at `0e79c66e5656d946a938d787dbc51daf7ad0bb64` against fetched `origin/main` at `eaf1347e7adfbfe5a6c4ff53d1d0ffc45f8fb634`. Main was already in the feature branch's ancestry. The review kept the existing notebook edits and historical benchmark evidence.

## Findings and corrections

- Compact monitoring records a global gradient norm even when it omits routine per-parameter data. The API projections, run comparison, and dashboard chart now use the recorded aggregate and preserve non-finite flags. Legacy rows still derive a norm from the individual parameter entries.
- A Balanced run now honors an explicit fixed checkpoint strategy. Leaving the strategy unspecified retains its adaptive checkpoint policy. The stable V3 defaults and the Lite and Full presets remain available.
- The wheel now includes the Day 12 summary used by the dashboard comparison panel. A wheel built from the source distribution served that summary from a fresh virtual environment.
- The ignore rules omit generated build output. The branch comparison contains no new blobs above 10 MiB. The targeted credential scan found two validator strings that recognize private-key headers and found no confirmed credentials in the tracked text or feature commits.

## Executed checks

| Check | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Core Python and other integration tests | 1,220 | 0 | 9 |
| Backend subset of the Python suite | 48 | 0 | 0 |
| Dashboard unit and component tests | 242 | 0 | 0 |
| Frontend lint and production build | 2 | 0 | 0 |
| Headless browser training and replay workflows | 5 | 0 | 0 |
| Headless browser states and launcher default | 5 | 0 | 0 |
| Source distribution and wheel builds | 2 | 0 | 0 |
| Previously verified Kaggle correctness tests | 109 | 0 | 0 |

The Python suite totaled 1,268 passed. Eight skips required local CUDA, and one optional Hugging Face suite skipped because Accelerate was unavailable. The browser exercised the default Custom and V3 selection, loading, an interrupted dashboard request and retry, an empty run list, all three presets, and verified replay through a running FastAPI backend. The V7 and Balanced fault examples both verified step 12 through the dashboard.

The Python wheel installed into a fresh virtual environment with existing local dependency distributions. Import checks confirmed the package resolved from that environment. The installed API started, the Day 12 benchmark endpoint responded, the CLI healthy and faulty demos ran, and the HTML report exported. The README's Python loop and all three CPU preset examples ran. The CUDA usage example requires a CUDA host.

## GPU evidence and configuration

The Kaggle archive verified all 40 results checksums and matched the pinned source. The executed notebook was unavailable during the audit. All 747 full trials completed without errors, all 109 correctness tests passed, and all 80 replay cases verified exactly, including 28 FP16 cases. Balanced reached 92.3% recall, 100% observed precision and 0.960 F1. Its 4/12 healthy-warning rate and 65.3%–264.2% T4 overhead exceeded their targets. The release corrections affect reporting, packaging, and explicit fixed checkpoint overrides. The verified detector and CUDA/AMP paths retain their benchmarked settings.

Use V3 as the stable default and Balanced as the recommended general-purpose opt-in. Lite offers lower-cost monitoring with sparse diagnosis evidence. Full collects the most detail. The repository currently has no top-level license file. The choice of license remains a project decision before public distribution.

[Final benchmark assessment](final_optimization_report.md) · [GPU verification](results/final/gpu/README.md) · [Monitoring modes](monitoring_modes.md) · [Pull request summary](final_pull_request.md)
