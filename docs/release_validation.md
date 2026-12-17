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

Use V3 as the stable default and Balanced as the recommended general-purpose opt-in. Lite offers lower-cost monitoring with sparse diagnosis evidence. Full collects the most detail. The historical review preceded licensing; the release now includes MIT terms and both contributor attributions.

[Final benchmark assessment](final_optimization_report.md) · [GPU verification](results/final/gpu/README.md) · [Monitoring modes](monitoring_modes.md)

## Final distribution preparation - 17 December 2026

The final preparation started from merged cleanup PR #20 at
`d8bb4c031c96d700416328400a80b6bdacee4ec9`. That tree contained exactly 325 tracked
files. The restricted shell initially reported 332 apparent deletions from
inaccessible paths; elevated inspection found the original tracked files intact. Release work
used a separate worktree and `chore/release-0.3.0` branch. There were no changes
to core, backend, examples or GPU-sensitive implementation paths in this phase.

### Newly executed local checks

| Check | Result |
| --- | --- |
| Complete Python suite, including backend | 1,268 passed, 0 failed, 9 skipped; 304.70 seconds |
| React unit/component tests | 242 passed across 15 files |
| Frontend lint | Passed |
| Frontend production build | Passed |
| Chromium smoke workflows | Stable default checked; Custom V3, Lite, Balanced and Full each verified fault step 12 |
| Isolated source and wheel build | Passed; wheel built through the source distribution |
| Twine metadata and description checks | Both distributions passed strict validation |
| Archive contents | Core, backend, runtime adapter/examples, exactly seven benchmark JSON resources, metadata and license notices present |
| Fresh wheel installation | Passed using separately resolved dependencies and execution outside source checkout |
| Installed public imports and CLI | Passed, including the generated CLI entry point and module CLI |
| CPU faulty/healthy demos and preset examples | Passed; all three preset examples verified step 12 |
| Installed backend benchmark resources | Index and all seven resource routes returned HTTP 200 |
| Optional dependency resolution | Serve, test, MNIST, benchmark and Hugging Face groups resolved |
| Optional dependency installation | All documented groups installed in the isolated wheel environment |
| Offline Hugging Face regression module | 5 passed after optional dependencies were installed |
| Technical report | Markdown and 26-page PDF; 18 bookmarked chapters, five figures, equations, tables and page numbering |
| PDF validation | All pages rendered for contact-sheet review; detailed figure/page inspection; zero text words outside page bounds |

The local check environment used Windows, Python 3.13.7, PyTorch 2.15.0+cpu,
NumPy 2.5.4 and FastAPI 0.165.1. Numerical-library thread counts were set to one
for the successful full-suite run. Eight skips required CUDA and the ninth was
the optional Hugging Face test module, whose dependencies were absent from the
original test environment. The fresh wheel environment independently resolved
PyTorch 2.15.0, NumPy 2.5.5 and FastAPI 0.168.1. These environments differ from
the archived GPU campaign and are not new GPU performance evidence.

An initial sandboxed Vitest invocation could not launch workers, and an initial
sandboxed Python run was stopped after making no visible progress. Both were
rerun with normal execution access; the successful totals above are from the
completed runs. Browser and installed-package validation scripts were corrected
for existing UI panel state and API field names during preparation. No product
behavior was changed to satisfy those scripts.

### Licensing and packaging

The standard MIT LICENSE credits Sreedhara Sriraj and Sai Nandan Reddy Garlapati
in 2026, using full-name/handle aliases and project dates from Git history.
`pyproject.toml` declares the SPDX expression `MIT`, both authors, project URLs,
Python >=3.11, the existing dependency groups and CLI entry point, and both
license files. The archive validator checks metadata and required resources and
rejects bundled tests, frontend, notebooks, checkpoints and raw experiments.
The only packaged experiment module is the backend's runtime fault adapter.

Third-party review covered installed Python metadata, the npm lockfile and the
tracked asset inventory. Dependencies are separately installed, not vendored
into the Python distributions. NumPy/PyTorch composite notices and the
dashboard's permissive dependencies, Lightning CSS MPL-2.0 and caniuse-lite
CC-BY-4.0 are acknowledged in THIRD_PARTY_NOTICES.md. No dataset or pretrained
weights are bundled. This release does not claim ownership of upstream assets.

### Publication coordination

PyPI and TestPyPI returned HTTP 404 for `trainbisect` during the initial check;
that is an availability observation, not a reservation of the name. No earlier
GitHub releases or publishing workflows existed. Repository protection and
ruleset inspection found no configured required review/check rules; any checks
introduced by the release branch must pass before merge.

The release workflow `publish.yml` is manually dispatched with the exact
validated merged commit. It verifies tag ancestry, downloads the validated GitHub
release assets, verifies SHA-256 checksums and archive contents, performs an
external installed-wheel smoke check, and publishes those same files through
PyPI OIDC. It then verifies a public PyPI installation outside the checkout and
ensures the matching GitHub release is public. GitHub distribution can be made
public independently while PyPI account setup is pending. Build artifacts are never replaced under
an already published PyPI version. No credentials are committed or logged.

**Current status:** TrainBisect 0.3.0 is published on PyPI through GitHub
Actions Trusted Publishing. The wheel and source archive on PyPI match the
validated GitHub release byte-for-byte. TestPyPI was deferred because a separate
account/publisher setup would have been required; it is not claimed as tested.

[Successful publishing and Linux public-install workflow](https://github.com/sriraj2531/TrainBisect/actions/runs/50005965228).

### Public PyPI installation verification

A brand-new virtual environment outside the repository installed
`trainbisect==0.3.0` using only the public PyPI index. The pip installation report
records the wheel URL on files.pythonhosted.org and the expected SHA-256. The
installed package resolved from that environment's site-packages rather than the
checkout. The backend/test extras then installed from PyPI.

Public imports, the generated CLI and module CLI, healthy/faulty CPU demos and
Lite/Balanced/Full examples passed. Every preset verified the injected fault at
step 12. The installed FastAPI application started as a live local server;
health, the benchmark index and all seven benchmark resource routes returned
HTTP 200. README now includes the PyPI badge and verified installation commands.
The published Markdown description rendered successfully using the PyPA
renderer and contains installation, repository and MIT licensing information.
PyPI's HTML page presented an automated-client challenge, so description checks
used its public JSON metadata and the local renderer.

The publishing preflight initially stopped at a raw checksum-file comparison:
Windows CRLF and Linux LF differed despite identical artifact digests. The
publishing-only fix normalizes text newlines while retaining exact hash and
filename comparison and the independent sha256sum check. All release assets and
v0.3.0 remain unchanged. No credentials were committed or logged.

Published release source: `8117d01b7c07861a0c9a96790ce6f06fd722d57e`.

| Distribution | SHA-256 |
| --- | --- |
| `trainbisect-0.3.0-py3-none-any.whl` | `80cc9fa96ae606cfcc137b4f745410631473c2477f73204cfce4519538a45736` |
| `trainbisect-0.3.0.tar.gz` | `25cc82a4ce68577e3c1b2dd7de179956f547e8c7738bd9c12ff75d11e9f0d9b1` |

[PyPI 0.3.0](https://pypi.org/project/trainbisect/0.3.0/) · [GitHub v0.3.0](https://github.com/sriraj2531/TrainBisect/releases/tag/v0.3.0)
