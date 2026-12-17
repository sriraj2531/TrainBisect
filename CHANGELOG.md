# Changelog

## 0.3.0

- Licensed the release under MIT with both contributors credited, SPDX package metadata and bundled license notices.
- Added distribution validation, Trusted Publishing preparation, and a comprehensive technical report in Markdown and PDF.
- Added opt-in Lite, Balanced, and Full monitoring presets for V3.
- Added lightweight gradient summaries, tier escalation and recovery, and a separate count for suspicious signals and emitted warnings.
- Added streaming checkpoint integrity hashing and bounded policies that can avoid extra clean-run writes.
- Improved confirmation of relative gradient collapse and debounced selected V3 advisories.
- Added dashboard mode selection and tier transition history, an installable training-loop example, and the consolidated CPU and GPU benchmark protocol.
- Fixed aggregate gradient rendering in compact monitoring, explicit fixed checkpoint overrides, and the installed dashboard benchmark endpoint.

## 0.2.0

- Added evidence-ranked diagnosis with abstention, matched sample-removal controls, and configurable post-localization budgets.
- Added vectorized per-sample gradients, loss-based shortlisting, and original-batch fallback for coupled models.
- Added diagnostic fidelity and cost evidence, HTML and Markdown reports, API filtering and pagination, and dashboard run comparison.
- Added the `trainbisect` CLI, offline demo, optional API dependencies, and a Hugging Face Trainer adapter for fresh single-process CPU runs.
- Preserved the existing JSON endpoints and the checkpoint loader's restricted deserialization.
- Added exact trial-roster acceptance for the Day 11 CPU and CUDA diagnosis campaigns; missing, duplicate, substituted and failed trials cannot pass validation.

## 0.1.0

- Added training observation, deterministic checkpoint replay, and verified localization with binary, sequential, and automatic strategies.
- Added caller-owned attempts, AMP and accumulation state, checkpoint retention, and bounded asynchronous checkpoint writing.
