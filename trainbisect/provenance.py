"""Optional data-contract signals for stable-label image datasets."""

import math
from statistics import median

from .adaptive import AdaptiveConfig, RollingSignal, robust_reference
from .adaptive_detection import _report
from .schemas import AnomalyReport, TrainingMetrics


class ProvenanceSignals:
    """Compare observations with a bounded history of accepted training data."""

    def __init__(self, config: AdaptiveConfig, epsilon: float):
        self.config = config
        self.epsilon = epsilon
        self.roughness = RollingSignal(config)
        self.targets: dict[int, tuple[int, int]] = {}

    def state_dict(self) -> dict:
        return {
            "roughness": self.roughness.state_dict(),
            "targets": [[sample_id, label, count] for sample_id, (label, count) in self.targets.items()],
        }

    def load_state_dict(self, state: dict) -> None:
        self.roughness.load_state_dict(state["roughness"])
        self.targets = {sample_id: (label, count) for sample_id, label, count in state["targets"]}

    def detect(self, metrics: TrainingMetrics) -> list[AnomalyReport]:
        reports = []
        target_report = self._changed_targets(metrics)
        if target_report is not None:
            reports.append(target_report)
        texture_report = self._texture_shift(metrics)
        if texture_report is not None:
            reports.append(texture_report)
        return reports

    def _changed_targets(self, metrics: TrainingMetrics) -> AnomalyReport | None:
        ids, labels = metrics.sample_ids, metrics.target_labels
        if not self.config.target_history_size or ids is None or labels is None or len(ids) != len(labels):
            return None
        changes = {}
        for sample_id, label in zip(ids, labels, strict=True):
            previous = self.targets.get(sample_id)
            if label is not None and previous is not None and previous[0] != label:
                if previous[1] >= self.config.target_min_observations:
                    changes[sample_id] = {
                        "previous_target": previous[0], "observed_target": label, "prior_visits": previous[1],
                    }
        if not changes:
            return None
        return _report(
            metrics, "target_label_change", "target_label", float(len(changes)), 0.0, 1.0, float(len(changes)),
            "target_label_change", "A previously observed sample ID now has a different class target.",
            critical=True, sample_ids=list(changes), target_changes={str(key): value for key, value in changes.items()},
        )

    def _texture_shift(self, metrics: TrainingMetrics) -> AnomalyReport | None:
        threshold = self.config.roughness_score
        rows = metrics.input_roughness
        if threshold is None or rows is None:
            return None
        values = [value for value in rows if value is not None and math.isfinite(value)]
        if len(values) < 3:
            return None
        reference = robust_reference(values, self.config.relative_floor, self.epsilon)
        past = self.roughness.reference(self.epsilon)
        whole_batch = (
            past is not None and past.score(reference.baseline) >= threshold
            and reference.baseline >= past.baseline * self.config.roughness_ratio
        )
        if whole_batch:
            reference = past
        minimum = max(reference.limit(threshold), reference.baseline * self.config.roughness_ratio)
        candidates = [
            (index, value) for index, value in enumerate(rows)
            if value is not None and math.isfinite(value) and value > minimum
        ]
        if not candidates:
            return None
        observed = max(value for _, value in candidates)
        ids = metrics.sample_ids or []
        required = max(2, math.ceil(self.config.minimum_fraction * len(rows)))
        return _report(
            metrics, "input_texture_shift", "normalized_spatial_roughness", observed, reference.baseline,
            minimum, reference.score(observed), "input_distribution",
            "Adjacent pixel differences were unusually large relative to input energy.",
            critical=len(candidates) >= required,
            sample_ids=[ids[index] for index, _ in candidates if index < len(ids)],
            candidate_count=len(candidates), required_count=required,
            reference="history" if whole_batch else "batch_peers",
        )

    def update(self, metrics: TrainingMetrics) -> None:
        if metrics.input_roughness is not None:
            finite = [value for value in metrics.input_roughness if value is not None and math.isfinite(value)]
            if finite:
                self.roughness.update(median(finite))
        ids, labels = metrics.sample_ids, metrics.target_labels
        capacity = self.config.target_history_size
        if not capacity or ids is None or labels is None or len(ids) != len(labels):
            return
        seen = set()
        for sample_id, label in zip(ids, labels, strict=True):
            if label is None or sample_id in seen:
                continue
            seen.add(sample_id)
            previous = self.targets.get(sample_id)
            if previous is not None and previous[0] != label:
                continue
            count = 1 if previous is None else min(previous[1] + 1, self.config.target_min_observations)
            self.targets.pop(sample_id, None)
            self.targets[sample_id] = label, count
            if len(self.targets) > capacity:
                del self.targets[next(iter(self.targets))]
