# Run the Day 9 GPU benchmark on Kaggle

The clean notebook is [notebooks/day9_gpu_benchmark.ipynb](../notebooks/day9_gpu_benchmark.ipynb).
The benchmark source is pinned to commit af078425b31dedad0c3287d091ed4fefaadc5050, including the benchmark,
frozen protocol, metrics, performance comparisons, export, and verifier. The normal Kaggle run uses
a GPU. The local CPU smoke mode has distinct output names.

## Choose your inputs

- **Online.** Enable Internet in Kaggle. Keep SOURCE_ZIP and MNIST_ROOT set to None. The notebook fetches
  the exact source commit from sriraj2531/TrainBisect and downloads MNIST with Torchvision if needed.
- **Offline.** Upload artifacts/day9_kaggle/trainbisect_day9_source.zip as a Kaggle Dataset and use Add Input.
  Set SOURCE_ZIP to the mounted file's path under /kaggle/input/. The pinned SHA-256 is
  6a696af44290fdf92b2e218cda7a5cf2a54e645b1dd1a93418b520f02c2641bf. Attach an MNIST cache as a second Dataset.
  Set MNIST_ROOT to the directory containing MNIST/raw with the uncompressed training and test
  image and label IDX files. Set INTERNET to False.
- Use Kaggle's CUDA-enabled PyTorch with matching Torchvision, plus NumPy, Matplotlib and psutil. In an
  online session the notebook installs Matplotlib or psutil if they are absent. Source and dataset
  secrets are unnecessary. If the offline dataset is missing, the affected scenarios are recorded
  as skipped and the campaign stays incomplete.

The source ZIP is ignored by Git. To reproduce it, obtain the pinned commit in a TrainBisect checkout
and use the following command from the repository root.

```powershell
New-Item -ItemType Directory -Force artifacts/day9_kaggle | Out-Null
git archive --format=zip --prefix=TrainBisect/ --output=artifacts/day9_kaggle/trainbisect_day9_source.zip af078425b31dedad0c3287d091ed4fefaadc5050
Get-FileHash -Algorithm SHA256 artifacts/day9_kaggle/trainbisect_day9_source.zip
```

Use the already generated ZIP if a different Git implementation encodes the archive differently.

## Run and download

1. Sign in to Kaggle and create a notebook. Use the notebook editor's **Import Notebook** or **Upload**
   control to import day9_gpu_benchmark.ipynb. [Kaggle notebooks](https://www.kaggle.com/docs/notebooks)
2. Open **Settings → Accelerator** and choose a GPU. Allow the session to restart. Set Internet or
   attach the offline inputs as described above. [Kaggle notebook environment](https://www.kaggle.com/docs/notebooks#the-notebook-environment)
3. Keep MODE set to standard and DEVICE set to cuda. Smoke is a short environment check and extended
   expands the seed and ResNet-18 campaign. Keep standard overrides empty for the final comparison.
4. Use **Run All** in the editor or **Save Version → Save & Run All**. Confirm the environment cell
   prints CUDA available True, the GPU name, capability, and available memory. Only one device is used.
5. Inspect the last cell for CUDA verification, completed and failed or skipped counts, and integrity
   status. Standard is planned for 306 detection scenarios, 36 timed repetitions, and 36 replay comparisons.
6. Download /kaggle/working/trainbisect_day9_gpu_results.zip from the run's **Output** pane or the final
   cell's link. Download the executed .ipynb from the completed Notebook version.
7. Place both files under artifacts/day9_kaggle/ in the local checkout and return them for Phase 2.

```text
artifacts/day9_kaggle/
    day9_gpu_benchmark_executed.ipynb
    trainbisect_day9_gpu_results.zip
```

Each finished result is written to a single-writer JSONL journal. Resume in the same output directory
with identical source, settings, dataset and hardware. For a new session, preserve the prior
trainbisect_day9_gpu directory or extract its result ZIP into that directory before rerunning.
Resume runs only the missing scenarios and preserves recorded failures and skips. Use a fresh output
directory after changing the plan or fixing a previously recorded environment error.

## Local checks

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-day9.txt
.\venv\Scripts\python.exe experiments/day9_validate_notebook.py --source-zip artifacts/day9_kaggle/trainbisect_day9_source.zip --data data --output runs/day9-smoke --models mlp,cnn,resnet18
.\venv\Scripts\python.exe -m experiments.day9_verify_gpu_results artifacts/day9_kaggle/trainbisect_day9_gpu_results.zip --source-revision af078425b31dedad0c3287d091ed4fefaadc5050 --require-standard
```

The CPU smoke executes the notebook cells from the pinned source ZIP, checks structure and syntax,
validates its real CPU ZIP, and confirms the official mode rejects a CPU-only machine. The GPU
artifact checker verifies integrity, metadata, coverage, and metrics calculated from raw records.
Independent GPU reproduction requires a separate benchmark execution.
