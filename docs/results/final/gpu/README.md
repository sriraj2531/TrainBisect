# Final Tesla T4 results

The Kaggle run completed all 57 pilot and 747 held-out trials without errors. All 109 correctness tests passed. All 80 held-out replay and diagnosis cases localized exactly, including 28 FP16 replay cases. The 504 detection trials matched their CPU stopping outcomes.

Balanced caught 72 of 78 planned fault episodes, compared with 60 for frozen Day 13. Its 92.3% recall, 100% observed precision, 0.960 F1 and zero false stops matched Lite and Full. Four of 12 healthy runs emitted warnings in each new mode. Balanced was 1.19×–3.07× faster than frozen Day 13 across the five models, with 65.3%–264.2% median overhead above native PyTorch. [Final comparison and recommendation](../../../final_optimization_report.md)

The candidate source pin is `eb3110f2aa525c98e05d06338f5ed2f03212f9bd`. The offline source ZIP SHA-256 is `a1d2e3edc2a9b774f0e9215a7150b829ee01aa3c07d0a2659bfabe7a9886be5c`.

The frozen comparison is Day 13 Refined V3 at `4926e31e26a2c27d17dc55be786af6d2865c5a0a`. The results ZIP SHA-256 is `329f9d16f4be9651506a3238fd4c6712dcb92c7f2f47ab589b5e995a208a0622`. All 40 results file checksums matched. Both raw rosters, summaries and CSV tables were reproduced. An executed notebook was unavailable locally, so verification used the archive, the checked-in notebook source, and the pinned source ZIP. [Verification record](verification.json)

- [Held-out summary](full/summary.json), [raw trial records](full/raw.jsonl.gz), [planned roster](full/manifest.json), and [pilot summary](pilot/summary.json)
- [Detection and latency](full/detection.csv), [per-injection outcomes](full/per_injection.csv), [timings](full/timings.csv), and [matched timing rows](full/matched.csv)
- [Replay results](full/replay.csv), [warning counts](full/warnings.csv), [tier transitions](full/tiers.csv), and [memory samples](full/memory.csv)
- [Correctness tests](correctness.xml), [hardware](hardware.json), [operator profile](operator_profile.json), and [archive checksums](checksums.json)

## Reproduce the run

1. Open the [final notebook](../../../../notebooks/final_gpu_benchmark.ipynb) and select a Tesla T4 in Colab or Kaggle.
2. Leave `PROFILE = "full"` to run the pilot followed by the held-out campaign. Leave `ALLOW_CPU_SMOKE = False` on the GPU.
3. Leave `SOURCE_ZIP = None` for the embedded source or provide the path to the [offline ZIP](../../../../notebooks/trainbisect_final_source.zip). Use a local `WHEELHOUSE` if offline dependency installation is needed.
4. Run all cells. Download the final ZIP from the path printed at the end. In VS Code Colab, refresh the Colab file pane under `/content`. In Kaggle, use `/kaggle/working` or the saved run's Output tab.
5. Return both the executed notebook and the results ZIP for verification.

The archive records correctness, exact and mixed-precision replay, configuration pins, workload rosters, timing components, GPU memory, tier transitions, warning evidence, plots, and per-file SHA-256 checksums.
