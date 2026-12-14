# Run the Day 10 CUDA replay validation

The [Day 10 notebook](../notebooks/day10_cuda_replay.ipynb) reruns the frozen Day 9 replay matrix against the Day 10 source. It also runs the CUDA training compatibility test. The [Day 9 archive](results/day9/gpu/README.md) provides the reference boundaries.

## Prepare the source and data

Build a source archive from the current checkout. It contains the implementation, frozen control inputs, and the CUDA compatibility test.

```powershell
.\.venv\Scripts\python.exe -m experiments.day10_pack_cuda_source --output runs/day10-member2/trainbisect_day10_cuda_source.zip
```

Attach the source ZIP as a notebook input. The notebook is pinned to the delivered ZIP. If you rebuild after changing the checkout, paste the new digest into `SOURCE_SHA256`, or set it to `None` and attach the companion `.sha256` file. The bundle contains the Day 10 working-tree source and the tracked control reference.

Use a CUDA build of PyTorch with matching Torchvision, plus NumPy, psutil, and pytest. The frozen baseline used a Tesla T4 with PyTorch 2.11.0+cu130. A different GPU can verify failure-boundary parity. The report records both device models for interpreting the measurements.

For an offline run, supply a directory containing `MNIST/raw` and set `MNIST_ROOT` if the notebook finds multiple caches. Use `DOWNLOAD_MNIST=True` when the notebook has Internet access and should obtain MNIST through Torchvision. The runner verifies the training tensors against the archived dataset hash.

## Execute and verify

1. Import the notebook into a CUDA session and run all cells. Use the printed PyTorch and device information to confirm the accelerator.
2. Download **trainbisect_day10_cuda_results.zip** from the final cell's printed path. It contains the raw replay journal, device preflight results, checksums, the paired comparison, and the CUDA AMP test result. The notebook exports recorded evidence when a subprocess returns a nonzero status.
3. Open `handoff.json` and confirm `complete` is true. The preflight must pass, all 36 candidate controls must match the archived boundary, and the one CUDA compatibility test must pass without a skip.
4. Extract the results locally, then recompute and validate the replay comparison from the same source checkout or the extracted candidate source.

```powershell
.\.venv\Scripts\python.exe -m experiments.day10_cuda_replay verify --output <extracted-result-directory>/controls
```

For a shell-based CUDA runner, run the same two checks from the extracted candidate source. Create a fresh controls output directory through the campaign command.

```sh
python -m experiments.day10_cuda_replay run --output day10-controls --data /path/to/data
python -m experiments.day10_cuda_replay verify --output day10-controls
python -m pytest -q -k cuda tests/test_replay_training_compatibility.py
```
