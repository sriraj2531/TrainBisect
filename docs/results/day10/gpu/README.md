# Day 10 Kaggle baseline handoff

The baseline notebook is ready for a Tesla T4 run. GPU profiling and verification are pending.
The notebook compares frozen Day 9 with bare PyTorch and three component arms. Its default plan
covers 45 unprofiled timing runs and 15 independent CPU/CUDA traces on MLP, CNN, and ResNet-18.

## Run the notebook

1. Import [day10_gpu_baseline.ipynb](../../../../notebooks/day10_gpu_baseline.ipynb) into Kaggle.
2. Select a Tesla T4 under **Settings → Accelerator** and start the session. The benchmark uses the
   first visible GPU. [Kaggle notebook settings](https://www.kaggle.com/docs/notebooks)
3. For online execution, enable Internet and leave SOURCE_BUNDLE and MNIST_ROOT unset. The notebook
   fetches the exact Git revisions and Torchvision downloads MNIST. For offline execution, attach
   artifacts/day10_kaggle/trainbisect_day10_baseline_source.zip with **Add Input** and set SOURCE_BUNDLE
   to its mounted path. Attach a second input containing the unpacked MNIST IDX cache and set
   MNIST_ROOT to the directory above MNIST/raw. [Kaggle notebook inputs](https://www.kaggle.com/docs/notebooks)
4. Run all cells. Use a fresh session or an empty output directory for another run. The final cell
   checks the checksums, fixture parity, source revision, dataset checksum, and expected coverage.
5. Download the executed notebook and /kaggle/working/trainbisect_day10_gpu_baseline_results.zip.
   Return both files under artifacts/day10_kaggle/ in the workspace.

```text
artifacts/day10_kaggle/
    day10_gpu_baseline_executed.ipynb
    trainbisect_day10_gpu_baseline_results.zip
```

| Output | Purpose |
| --- | --- |
| environment.json and configuration.json | CUDA and device information, original Day 9 source, runner revision and hashes, dataset checksum, and workload settings |
| timing_raw.json and timing_summary.csv | Per-step wall time, repetition totals, throughput, and memory |
| profiler_components.csv and profiler_counts.csv | Scoped component times, CPU operators, CUDA kernels, synchronization and transfer counts where measurable |
| traces/*.json.gz | Raw PyTorch Chrome traces |
| healthy_parity.json and summary.json | Parity fingerprints and coverage |
| checksums.json | SHA-256 for each archived result file |

The offline bundle includes the exact prior Day 9 Git archive and the two profiling runner files
from commit 823a35dc695685ad0187d06fa02cd9eedfdaa585. Its SHA-256 is
35e794c644c4811c002a8d68803341cd90a5be2f98e2bba1caf505e4c042216f. The notebook verifies it before
using either source. Python with CUDA PyTorch, compatible Torchvision, and psutil are required.

After the handoff, Member 1 will check the executed notebook, CUDA kernel and runtime-event coverage,
run metadata and output hashes, and recompute the timings before choosing GPU-specific changes.
