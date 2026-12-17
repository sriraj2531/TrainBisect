# Final CPU benchmark records

- [Held-out summary](full/summary.json), [planned roster](full/manifest.json), [environment](full/environment.json), and [raw records](full/raw.jsonl.gz)
- [Detection and latency](full/detection.csv), [per-injection outcomes](full/per_injection.csv), [warning counts](full/warnings.csv), and [tier transitions](full/tiers.csv)
- [Matched trials](full/matched.csv), [timing distributions](full/timings.csv), [memory samples](full/memory.csv), and [replay and diagnosis](full/replay.csv)
- [Detection chart](full/detection.png) and [overhead chart](full/overhead.png)
- [Frozen Day 13 audit](day13_baseline.json), [Day 13 missed episodes](day13_misses.csv), [development summary](development_summary.json), and [component profile](component_profile.json)
- [Regression results](validation.json), [browser integration](browser.json), [local installation](installation.json), and [notebook smoke verification](notebook_smoke.json)
- [SHA-256 checksums](checksums.json)

Run the final campaign from the pinned candidate source with an extracted Day 13 tree and the same dependency versions. For example, run `python -m experiments.final_benchmark --device cpu --profile full --baseline DAY13_TREE --revision CANDIDATE_COMMIT --output OUTPUT`. The notebook ZIP supplies both source trees and their hashes. The [report](../../../final_optimization_report.md) records the pins, schedule and timing boundaries.
