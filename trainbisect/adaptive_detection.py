"""Adaptive training dynamics and optional hybrid data detectors."""

import math
from statistics import median

from .adaptive import AdaptiveConfig, Reference, RollingSignal, V3RefinementConfig, robust_reference
from .schemas import AnomalyReport, TrainingMetrics


class AdaptiveSignals:
    def __init__(self, config: AdaptiveConfig, epsilon: float, refinement: V3RefinementConfig | None = None):
        self.config, self.epsilon = config, epsilon
        self.refinement = refinement
        self.series = {
            key: RollingSignal(config)
            for key in ("loss", "gradient", "input_mean", "input_rms", "input_variance")
        }
        self.last_rates: list[float] | None = None
        self.joint_streak = 0
        self.collapse_streak = 0

    def state_dict(self) -> dict:
        state = {
            "series": {key: signal.state_dict() for key, signal in self.series.items()},
            "last_rates": self.last_rates.copy() if self.last_rates is not None else None,
            "joint_streak": self.joint_streak,
        }
        if self.refinement is not None:
            state["collapse_streak"] = self.collapse_streak
        return state

    def load_state_dict(self, state: dict) -> None:
        for key, value in state["series"].items():
            self.series[key].load_state_dict(value)
        rates = state["last_rates"]
        self.last_rates = rates.copy() if rates is not None else None
        self.joint_streak = state["joint_streak"]
        self.collapse_streak = state.get("collapse_streak", 0)

    def detect(
        self, metrics: TrainingMetrics, *, hybrid: bool, hard_failure: bool, consecutive: bool,
        use_pre_clip_norm: bool = False, evaluate: bool = True,
    ) -> list[AnomalyReport]:
        available = {
            name: row.gradient_norm for name, row in metrics.parameters.items()
            if row.gradient_norm is not None and math.isfinite(row.gradient_norm)
        }
        values = {"loss": metrics.loss}
        if available:
            values["gradient"] = math.hypot(*available.values())
        if metrics.global_grad_norm is not None:
            values["gradient"] = metrics.global_grad_norm
        pre_clip = metrics.pre_clip_grad_norm
        if (use_pre_clip_norm and "gradient" in values and not (metrics.amp_skipped or metrics.amp_overflow_pending)
                and pre_clip is not None and math.isfinite(pre_clip) and pre_clip >= 0):
            values["gradient"] = pre_clip

        if not evaluate:
            if not hard_failure:
                for key, value in values.items():
                    self.series[key].update(value)
            return []

        reports = []
        data_reports, input_values = self._input_reports(metrics) if hybrid else ([], {})
        values.update(input_values)
        reports.extend(data_reports)
        if hybrid:
            reports.extend(self._sample_reports(metrics))

        refs = {key: self.series[key].reference(self.epsilon) for key in ("loss", "gradient")}
        scores = {
            key: ref.score(values[key]) if ref is not None and key in values and math.isfinite(values[key]) else 0.0
            for key, ref in refs.items()
        }
        limit = self.config.score_threshold
        sustained = scores["loss"] >= limit * 0.75 and scores["gradient"] >= limit * 0.75
        self.joint_streak = (self.joint_streak if consecutive else 0) + 1 if sustained else 0
        joint = (
            scores["loss"] >= 1.25 * limit and scores["gradient"] >= limit
            or self.joint_streak >= self.config.persistence
        )
        if self.refinement is not None:
            joint = self._refined_dynamics(metrics, values, refs, consecutive, reports) or joint
        for key, name, metric in (
            ("loss", "adaptive_loss_spike", "loss"), ("gradient", "adaptive_gradient_shift", "global_gradient_norm"),
        ):
            score, ref = scores[key], refs[key]
            trend = self.series[key].trend(self.epsilon)
            if score >= limit or (key == "loss" and score >= limit * 0.75 and (trend or 0) > 0.20):
                reports.append(_report(
                    metrics, name, metric, values[key], ref.baseline, ref.limit(limit), score,
                    "training_dynamics",
                    "Current value exceeded its rolling reference or reinforced an upward trend.",
                    short_ema=self.series[key].short, long_ema=self.series[key].long,
                    relative_ema_trend=trend, method=self.config.method,
                    layer_gradient_norms=dict(sorted(available.items(), key=lambda item: -item[1])[:5])
                    if key == "gradient" else None,
                ))
        rates = metrics.learning_rates
        rate_shift = False
        if consecutive and rates is not None and self.last_rates is not None:
            bound = self.refinement.max_learning_rate_jump if self.refinement is not None else None
            for index, (before, now) in enumerate(zip(self.last_rates, rates)):
                if before <= 0 or not math.isfinite(now):
                    continue
                doubled = now > 2 * before
                if not doubled and (bound is None or bound >= 2):
                    continue
                ratio = now / before
                excessive = bound is not None and refs["loss"] is not None and ratio > bound
                if not (doubled or excessive):
                    continue
                rate_shift |= doubled
                explanation = ("An optimizer group more than doubled its learning rate." if doubled else
                               "An optimizer group exceeded its declared learning-rate multiplier.")
                reports.append(_report(
                    metrics, "learning_rate_shift", "learning_rate", now, before, (bound if excessive else 2) * before,
                    ratio, "training_dynamics", explanation, critical=excessive,
                    **({"declared_max_jump": bound} if bound is not None else {}),
                    optimizer_group=index,
                ))
        self.last_rates = rates.copy() if rates is not None and all(map(math.isfinite, rates)) else None
        if joint or (rate_shift and scores["loss"] >= limit and scores["gradient"] >= limit * 0.75):
            reports.append(_report(
                metrics, "corroborated_training_shift", "loss", metrics.loss, refs["loss"].baseline,
                refs["loss"].limit(limit), (scores["loss"] + scores["gradient"]) / 2, "training_dynamics",
                "Batch loss and global gradient norm both departed from their earlier references.",
                critical=True, signal_scores=scores, consecutive_steps=self.joint_streak,
            ))

        if not hard_failure and not any(report.severity == "critical" for report in reports):
            for key, value in values.items():
                if key != "gradient" or not self.collapse_streak:
                    self.series[key].update(value)
        return reports

    def _refined_dynamics(self, metrics, values, refs, consecutive, reports) -> bool:
        config = self.refinement
        gradient = values.get("gradient")
        gradient_ref = refs["gradient"]
        loss_ref = refs["loss"]
        gradient_base = gradient_ref.baseline if gradient_ref is not None else 0.0
        loss_base = loss_ref.baseline if loss_ref is not None else 0.0
        eligible = (
            gradient is not None and math.isfinite(gradient) and gradient_base > self.epsilon
            and not (metrics.amp_skipped or metrics.amp_overflow_pending)
            and metrics.optimizer_update_boundary is not False and metrics.loss_is_finite
        )
        collapsed = (eligible and loss_base > self.epsilon and metrics.loss >= config.collapse_loss_floor * loss_base
                     and gradient <= gradient_base * config.gradient_collapse_ratio)
        transient = (collapsed and config.transient_collapse_ratio is not None
                     and gradient_base > 1e-6 and gradient <= gradient_base * config.transient_collapse_ratio)
        prior = self.collapse_streak if consecutive else 0
        self.collapse_streak = min(config.collapse_persistence, prior + 1) if collapsed else 0
        if transient or self.collapse_streak == config.collapse_persistence:
            limit = config.transient_collapse_ratio if transient else config.gradient_collapse_ratio
            reports.append(_report(
                metrics, "vanishing_gradient", "global_gradient_norm", gradient, gradient_base,
                gradient_base * limit, 1 - gradient / gradient_base, "training_dynamics",
                ("The global gradient collapsed abruptly under a substantial loss." if transient else
                 "The global gradient remained near zero relative to its prior reference."),
                critical=True, consecutive_steps=self.collapse_streak,
            ))
        return bool(
            eligible and loss_base > self.epsilon and metrics.loss >= config.shock_loss_ratio * loss_base
            and gradient >= config.shock_gradient_ratio * gradient_base
        )

    def _input_reports(self, metrics: TrainingMetrics) -> tuple[list[AnomalyReport], dict[str, float]]:
        rows = metrics.input_rows
        if not rows:
            return [], {}
        ids = metrics.sample_ids or []
        by_kind = {}
        invalid = [index for index, row in enumerate(rows) if not row.finite]
        if invalid:
            by_kind["non_finite_input"] = _report(
                metrics, "non_finite_input", "input_finiteness", float(len(invalid)), 0, 0, 1,
                "input_numerical_anomaly", "Input rows contained NaN or infinity.", critical=True,
                sample_ids=[ids[index] for index in invalid if index < len(ids)],
            )

        if self.config.input_range is not None:
            low, high = self.config.input_range
            tolerance = self.config.input_range_tolerance
            outliers = [
                index for index, row in enumerate(rows)
                if row.finite and (row.minimum < low - tolerance or row.maximum > high + tolerance)
            ]
            if outliers:
                extreme = max(max(low - rows[index].minimum, rows[index].maximum - high) for index in outliers)
                by_kind["input_range_violation"] = _report(
                    metrics, "input_range_violation", "input_range_excess", extreme, 0, tolerance,
                    extreme / max(tolerance, self.epsilon), "input_distribution",
                    "Input samples exceeded the configured preprocessed range.", critical=True,
                    sample_ids=[ids[index] for index in outliers if index < len(ids)],
                    allowed_range=[low, high],
                )

        valid = [
            (index, row) for index, row in enumerate(rows)
            if row.finite and all(value is not None and math.isfinite(value) for value in (row.mean, row.rms, row.variance))
        ]
        observations = {
            "input_mean": [row.mean for _, row in valid],
            "input_rms": [row.rms for _, row in valid],
            "input_variance": [row.variance for _, row in valid],
        }
        typical = {key: median(values) for key, values in observations.items() if values}
        if len(valid) < 3:
            return list(by_kind.values()), typical

        blank_limit = self.config.blank_rms
        if blank_limit is not None:
            typical_rms = typical["input_rms"]
            previous = self.series["input_rms"].reference(self.epsilon)
            reference_rms = max(typical_rms, previous.baseline if previous is not None else 0)
            if reference_rms > max(4 * blank_limit, self.epsilon):
                blank = [index for index, row in valid if row.rms <= blank_limit and row.variance <= blank_limit * blank_limit]
                if blank:
                    by_kind["blank_input"] = _report(
                        metrics, "blank_input", "input_rms", min(rows[index].rms for index in blank),
                        reference_rms, blank_limit, len(blank) / len(rows), "input_distribution",
                        "Near-zero energy and variance distinguish these rows from typical inputs.",
                        critical=len(blank) >= math.ceil(self.config.minimum_fraction * len(rows)),
                        sample_ids=[ids[index] for index in blank if index < len(ids)],
                        row_fraction=len(blank) / len(rows),
                    )

        # Explicit domain violations already supply more specific evidence.
        if not invalid and "input_range_violation" not in by_kind:
            shift = self._input_shift(metrics, observations, valid)
            if shift is not None:
                by_kind[shift.anomaly_type] = shift
        return list(by_kind.values()), typical

    def _input_shift(self, metrics: TrainingMetrics, values: dict, valid: list) -> AnomalyReport | None:
        cfg = self.config
        refs = {name: robust_reference(data, cfg.relative_floor, self.epsilon) for name, data in values.items()}
        past = {name: self.series[name].reference(self.epsilon) for name in values}
        # Allow a shifted whole batch to be measured against previous batches.
        whole_batch = all(
            past[name] is not None and past[name].score(median(values[name])) >= cfg.input_shift_score
            and median(values[name]) > cfg.input_ratio * past[name].baseline
            for name in ("input_rms", "input_variance")
        )
        if whole_batch:
            refs.update({name: ref for name, ref in past.items() if ref is not None})
        candidates = []
        for index, row in valid:
            norm = refs["input_rms"]
            spread = refs["input_variance"]
            mean = refs["input_mean"]
            norm_score, variance_score = norm.score(row.rms), spread.score(row.variance)
            location_score = abs(mean.score(row.mean))
            if (
                norm_score >= cfg.input_shift_score and row.rms > cfg.input_ratio * norm.baseline
                and max(variance_score, location_score) >= cfg.input_shift_score
            ):
                candidates.append((index, min(norm_score, max(variance_score, location_score)), row.rms))
        if not candidates:
            return None
        ids = metrics.sample_ids or []
        size = len(metrics.input_rows)
        ref = refs["input_rms"]
        return _report(
            metrics, "input_distribution_shift", "input_rms", max(value for _, _, value in candidates),
            ref.baseline, max(ref.limit(cfg.input_shift_score), cfg.input_ratio * ref.baseline),
            max(score for _, score, _ in candidates), "input_distribution",
            "Elevated input energy agreed with a shift in input mean or variance.",
            critical=len(candidates) >= math.ceil(cfg.minimum_fraction * size),
            sample_ids=[ids[index] for index, _, _ in candidates if index < len(ids)],
            row_fraction=len(candidates) / size, reference="history" if whole_batch else "batch_peers",
        )

    def _sample_reports(self, metrics: TrainingMetrics) -> list[AnomalyReport]:
        observed = metrics.sample_losses
        if observed is None or not observed.suspicious_sample_ids:
            return []
        cfg = self.config
        warm = len(self.series["loss"].values) >= cfg.warmup
        recent = self.series["loss"].short
        ids = metrics.sample_ids or []
        threshold = max(cfg.sample_loss_floor, 2.5 * (observed.median or 0))
        high_confidence = []
        for index, sample_id in enumerate(ids):
            value = observed.values[index]
            if (
                sample_id in observed.suspicious_sample_ids and value is not None and value >= threshold
                and observed.disagreements is not None and observed.disagreements[index]
                and observed.confidence is not None and observed.confidence[index] >= cfg.sample_confidence
            ):
                score = 0.6 * min(value / threshold, 3.0) + 0.4 * observed.confidence[index] / cfg.sample_confidence
                high_confidence.append((sample_id, score))
        enough = len(high_confidence) >= max(2, math.ceil(cfg.minimum_fraction * len(observed.values)))
        critical = warm and recent is not None and recent <= cfg.mature_loss and enough
        selected = [sample_id for sample_id, _ in high_confidence] if critical else observed.suspicious_sample_ids
        return [_report(
            metrics, "sample_loss_disagreement" if critical else "sample_loss_outlier", "sample_loss",
            observed.maximum, observed.median, threshold,
            max((score for _, score in high_confidence), default=observed.high_loss_fraction),
            "label_or_difficult_sample" if critical else "sample_outlier",
            "High sample losses accompanied confident prediction and target disagreement."
            if critical else "A small set of samples had unusually high losses within the batch.",
            critical=critical, sample_ids=selected,
            prior_loss_ema=recent, confident_disagreements=len(high_confidence), high_loss_fraction=observed.high_loss_fraction,
        )]


def _report(
    metrics: TrainingMetrics, anomaly_type: str, metric: str, value: float | None,
    expected: float | None, threshold: float, score: float, category: str, explanation: str,
    *, critical: bool = False, **evidence,
) -> AnomalyReport:
    return AnomalyReport(
        metrics.run_id, metrics.step, None, anomaly_type, "critical" if critical else "warning", value,
        {
            "metric_name": metric, "expected_baseline": expected, "detection_threshold": threshold,
            "anomaly_score": score, "potential_fault_category": category, "explanation": explanation,
            **evidence,
        },
    )
