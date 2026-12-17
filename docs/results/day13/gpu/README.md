# Day 13 GPU evaluation

Phase 3 GPU results are pending external execution. The CPU smoke package is separate from the GPU results.

1. Open [day13_phase3_gpu_benchmark.ipynb](../../../../notebooks/day13_phase3_gpu_benchmark.ipynb) in Colab or Kaggle and select a Tesla T4 GPU.
2. Use `PROFILE = "full"` for the complete campaign. It runs the correctness tests and pilot first. Use `PROFILE = "pilot"` for a shorter environment and package check. Leave `ALLOW_CPU_SMOKE = False`.
3. Leave `SOURCE_ZIP = None` to use the embedded verified source. For an offline copy, upload [trainbisect_day13_source.zip](../../../../notebooks/trainbisect_day13_source.zip) and set `SOURCE_ZIP` to its path. To install missing dependencies offline, point `WHEELHOUSE` at their local wheels and disable internet installation.
4. Run all cells. The final cell prints the results ZIP path and SHA-256. Colab starts the download in browser sessions. In VS Code Colab, refresh the Colab file pane and download the ZIP from `/content`. In Kaggle, download it from `/kaggle/working` or the saved notebook’s Output tab.
5. Return the executed notebook and the results ZIP. The archive includes raw records, CSV tables, charts, correctness reports, profiles, host details, and checksums.

The candidate is pinned to `4926e31e26a2c27d17dc55be786af6d2865c5a0a`. The offline source ZIP SHA-256 is `32118f65b9724ed1183e2a07dc27703185c670262a6b6c29414673444e661cce`.
