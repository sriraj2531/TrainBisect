# Day 10 GPU benchmarks

The frozen baseline was executed on a Colab Tesla T4 and verified from the returned archive.
The run includes 45 timing trials and 15 independent CPU/CUDA traces on MLP, CNN and ResNet-18.
[Verified run and raw results](baseline/README.md)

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

## Run the optimized comparison

The optimized Colab run has been verified. It covers all 117 timing trials,
39 CUDA traces, and 1,071 detection scenarios. [Optimized GPU results](optimized/README.md)

1. Open the [optimized notebook](../../../../notebooks/day10_gpu_optimized.ipynb) in a
   fresh Kaggle or Colab session and select a Tesla T4.
2. Enable Internet for the default setup. For an offline run, attach
   artifacts/day10_kaggle/trainbisect_day10_optimized_source.zip and set SOURCE_BUNDLE
   to its mounted path. Attach an unpacked MNIST IDX cache and set MNIST_ROOT to the
   folder above MNIST/raw.
3. Run all cells. The full comparison includes 117 timing trials and 39 traces across
   both sources, with 36 replay controls per source, the historical fault campaign, 21 differential
   fixtures and two mixed-precision tests. The notebook prints the replay and AMP
   outcomes and writes the raw evidence and checksums to the ZIP.
4. Download trainbisect_day10_gpu_optimized_results.zip from Kaggle Output or Colab
   Files. In Colab the archive is directly under /content. Save the ZIP and executed
   notebook under artifacts/day10_kaggle before closing the runtime.

The optimized source is pinned to b8635298c909c85f8832fced7de2a3c72032b865. The
offline source bundle SHA-256 is
ef337a03a703e7771ef19593cd152c71a47c8dc35c58c8f23efbb1116c154daf.
The notebook reruns the frozen and optimized arms on the same runtime so overhead
can be compared within that session. The completed baseline verification above comes
from the separate Colab run.
