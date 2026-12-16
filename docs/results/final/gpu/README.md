# Final Tesla T4 handoff

Final GPU results are pending external execution. The frozen comparison is Day 13 Refined V3 at `4926e31e26a2c27d17dc55be786af6d2865c5a0a`.

The candidate source pin is `eb3110f2aa525c98e05d06338f5ed2f03212f9bd`. The offline source ZIP SHA-256 is `a1d2e3edc2a9b774f0e9215a7150b829ee01aa3c07d0a2659bfabe7a9886be5c`.

1. Open the [final notebook](../../../../notebooks/final_gpu_benchmark.ipynb) and select a Tesla T4 in Colab or Kaggle.
2. Leave `PROFILE = "full"` to run the pilot followed by the held-out campaign. Leave `ALLOW_CPU_SMOKE = False` on the GPU.
3. Leave `SOURCE_ZIP = None` for the embedded source or provide the path to the [offline ZIP](../../../../notebooks/trainbisect_final_source.zip). Use a local `WHEELHOUSE` if offline dependency installation is needed.
4. Run all cells. Download the final ZIP from the path printed at the end. In VS Code Colab, refresh the Colab file pane under `/content`. In Kaggle, use `/kaggle/working` or the saved run's Output tab.
5. Return both the executed notebook and the results ZIP for verification.

The archive records correctness, exact and mixed-precision replay, configuration pins, workload rosters, timing components, GPU memory, tier transitions, warning evidence, plots, and per-file SHA-256 checksums.
