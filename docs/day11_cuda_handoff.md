# Day 11 CUDA validation handoff

The [Day 11 notebook](../notebooks/day11_cuda_replay.ipynb) is pinned to
`runs/day11-continuation/cuda/trainbisect_day11_cuda_source.zip`.
Its SHA-256 is `e1da56b1782ea3f928e048148d26b1dead6b3da1e7199e07f8dfbf5d3c887b76`.
This replaces the earlier Day 11 bundle, which predates the latest CLI, session
and campaign acceptance changes. Local PyTorch is CPU-only; no complete Day 11
CUDA result has been accepted from this bundle yet. The first returned result
used the older `af99ba55...` source archive: replay and AMP passed, but diagnosis
failed with no journals. See the [attempt verification](results/day11/cuda-attempt1/verification.json).

## Run on CUDA

1. Import the notebook into a CUDA session. Install the runner dependencies listed
   in its environment cell if needed: PyTorch with CUDA, matching Torchvision,
   NumPy, psutil and pytest.
2. Attach the source ZIP and a cache containing `MNIST/raw/`. Set `SOURCE_ZIP`
   and `MNIST_ROOT` when more than one matching input is mounted. Alternatively,
   enable `DOWNLOAD_MNIST` in a session with Internet access.
   Use the ZIP from `runs/day11-continuation/cuda/` and leave `SOURCE_SHA256` at
   its pinned value. The older ZIP directly under `runs/day11-member2/` lacks
   the `campaign_acceptance` helper needed by this notebook.
3. Leave `RUN_DIAGNOSIS_CAMPAIGN = True` and run every cell. Source and dataset
   checks happen before execution. Diagnosis runs only after replay verification
   and the AMP test succeed.
4. Download `trainbisect_day11_cuda_results.zip` from the path printed in the
   export cell. Keep the source ZIP alongside the result ZIP.

A complete Day 11 run requires all 36 frozen replay controls, the CUDA AMP test
with no skip, and every planned diagnosis and timing trial exactly once. A run
with `RUN_DIAGNOSIS_CAMPAIGN = False` covers replay and AMP only, even if its
`handoff.json` says `complete: true`.

## Check the returned evidence

Extract the result ZIP to a fresh directory. Confirm that `handoff.json` records
the pinned source digest, `complete: true`, `amp_cuda_confirmed: true`,
`diagnosis_requested: true`, and zero exit codes for every subprocess. From the
same source checkout or extracted candidate bundle, recompute replay parity:

```sh
python -m experiments.day10_cuda_replay verify --output /path/to/results/controls
```

Check `diagnosis/integrity.json` against the diagnosis files, then recompute the
diagnosis summary and trial coverage from the journals:

```python
import hashlib
import json
from pathlib import Path

from experiments.day9_benchmark import read_records
from experiments.day9_metrics import summarize
from experiments.day10_cuda_replay import load_baseline
from experiments.day11_diagnosis import campaign_acceptance

diagnosis = Path("/path/to/results/diagnosis")
hashes = json.loads((diagnosis / "integrity.json").read_text())
assert hashes == {
    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
    for path in diagnosis.iterdir()
    if path.is_file() and path.name != "integrity.json"
}
raw = read_records(diagnosis / "raw_results.jsonl")
timed = read_records(diagnosis / "performance_raw.jsonl")
acceptance = campaign_acceptance(load_baseline().config, raw, timed)
assert acceptance["complete"]
assert json.loads((diagnosis / "diagnosis-summary.json").read_text()) == {
    **summarize(raw), **acceptance,
}
```

Checksums establish file consistency. The actual CUDA preflight, runtime
environment, replay comparison and unskipped AMP result establish what was run.
Report diagnosis accuracy together with detection, abstention, sample-ranking
coverage and timing denominators, following the [CPU report](day11_member2_report.md).

## Rebuild after source changes

Use a fresh output path:

```sh
python -m experiments.day10_pack_cuda_source --output runs/day11-next/trainbisect_day11_cuda_source.zip
```

Update the notebook's `SOURCE_SHA256` to the printed digest and preserve the
companion `.sha256` file. Results from a previous bundle describe that previous
source snapshot.
