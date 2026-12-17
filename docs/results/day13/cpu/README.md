# Day 13 CPU results

- [Held-out summary](full/summary.json) and [planned roster](full/manifest.json)
- [Raw trial records](full/raw.jsonl.gz), [per-injection detection decisions](full/per_injection.csv), and [fault metrics](full/detection.csv)
- [Matched timing and checkpoint data](full/matched.csv), [overhead and variability](full/timings.csv), and [memory samples](full/memory.csv)
- [Exact replay checks](full/replay.csv), [Day 12 component profile](baseline_profile.json), [Phase 3 component profile](candidate_profile.json), and [original V3 missed-stop audit](day12_v3_misses.csv)
- [Timing chart](full/overhead.png) and [detection chart](full/detection.png)
- [File checksums](checksums.json)

The held-out timing campaign is sequential and uses one PyTorch CPU thread per worker. Each row retains its model, optimizer, batch size, seed, and arm. The utility `python -m experiments.day13_benchmark --profile full --device cpu --output OUTPUT --day10 DAY10_TREE --day12 DAY12_TREE --revision CANDIDATE_COMMIT` expects the pinned candidate as its working directory and separate extracted baseline source trees. The offline notebook source ZIP supplies the source trees for its own pins.

See the [Phase 3 report](../../../day13_phase3_report.md) for metric definitions, trade-offs, and the distinction between the measured CPU pin and the notebook pin.
