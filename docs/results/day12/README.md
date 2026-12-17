# Phase 2 results

The CPU campaign completed 956 of 1,068 planned trials with 112 V4 skips and zero errors. The [benchmark report](../../final_benchmark_report.md) explains the experiment conditions, measured outcomes, limits and reproduction commands.

- [Configuration and complete trial roster](cpu/manifest.json)
- [Execution environment](cpu/environment.json) and [completion record](cpu/execution.json)
- [Compressed raw records](cpu/raw.jsonl.gz) and [SHA-256 checksums](cpu/checksums.json)
- [Detection results](cpu/detection.csv), [per-fault outcomes](cpu/per_fault.csv) and [detection plot](cpu/detection.png)
- [Runtime and ablation results](cpu/timings.csv), [operator profile](cpu/operator_profile.csv) and [overhead plot](cpu/overhead.png)
- [Replay results](cpu/replay.csv), [diagnosis evidence](cpu/diagnosis.csv) and [campaign audit](cpu/diagnosis_summary.json)
- [Verification record](cpu/verification.json), [Day 10 parity](cpu/day10_parity.json) and [Chrome verification](cpu/browser.json)

The Colab T4 campaign completed 956 of 1,068 full-profile trials with 112 V4 skips and zero errors. The GPU results include [raw full trials](gpu/full/raw.jsonl.gz), [raw pilot trials](gpu/pilot/raw.jsonl.gz), [runtime and delivery verification](gpu/verification.json), and [archived file checksums](gpu/checksums.json). The [GPU evaluation report](../../day12_gpu_report.md) covers both profiles and compares the outcomes with CPU. The archived Day 9 and Day 10 GPU evidence retains its original scope and source pins.
