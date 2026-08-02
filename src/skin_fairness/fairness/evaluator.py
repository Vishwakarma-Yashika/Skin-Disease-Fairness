"""Fairness evaluation: per-group metrics, disparities and confidence intervals.

The evaluator takes predictions - from a finished run's ``predictions_*.csv`` or
straight from arrays - and produces, for every grouping scheme:

* per-group standard metrics (accuracy, precision, recall, macro F1, ROC-AUC,
  balanced accuracy, MCC, plus calibration and the rate quantities);
* every configured fairness metric, computed through the registry;
* bootstrap confidence intervals for each disparity.

Why the intervals are not optional
----------------------------------
An accuracy gap of 0.04 between light and dark skin means one thing when the
dark group holds 900 images and something entirely different when it holds 30.
Reported bare, the two are indistinguishable, and the smaller one invites a
conclusion the data cannot support. The percentile bootstrap resamples within
each group, so the interval widens exactly where the group is thin - and a gap
whose interval spans zero is reported as *not distinguishable from parity*
rather than as a finding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from skin_fairness.config.schema import ExperimentConfig, FairnessConfig, SensitiveAttributeConfig
from skin_fairness.evaluation.metrics import EvaluationResult, compute_metrics
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.fairness.groups import GroupingScheme, build_grouping_schemes
from skin_fairness.fairness.metrics import GroupContext, GroupStats, build_group_stats
from skin_fairness.fairness.registry import FairnessValue, compute_metric
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.seed import derive_seed

__all__ = [
    "FairnessEvaluationError",
    "ConfidenceInterval",
    "SchemeReport",
    "FairnessReport",
    "FairnessEvaluator",
    "load_predictions",
]

_LOGGER = get_logger(__name__)


class FairnessEvaluationError(SkinFairnessError):
    """Raised when fairness metrics cannot be computed from the inputs."""


@dataclass(frozen=True)
class ConfidenceInterval:
    """A percentile bootstrap interval for one metric.

    Attributes:
        lower: Lower percentile bound.
        upper: Upper percentile bound.
        level: Confidence level, for example ``0.95``.
        samples: Bootstrap resamples that produced it.
    """

    lower: float
    upper: float
    level: float
    samples: int

    @property
    def spans_zero(self) -> bool:
        """Report whether the interval includes zero.

        Returns:
            ``True`` when the disparity is not distinguishable from parity at
            this confidence level.
        """
        return bool(self.lower <= 0.0 <= self.upper)

    @property
    def width(self) -> float:
        """Return the interval width.

        Returns:
            ``upper - lower``.
        """
        return float(self.upper - self.lower)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the interval.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "lower": _clean(self.lower),
            "upper": _clean(self.upper),
            "level": self.level,
            "samples": self.samples,
            "spans_zero": self.spans_zero,
        }


def _clean(value: float) -> Optional[float]:
    """Render a float for JSON, mapping non-finite values to ``None``.

    Args:
        value: The value to render.

    Returns:
        The float, or ``None`` when it is not finite.
    """
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


@dataclass(frozen=True)
class SchemeReport:
    """Fairness results for one grouping scheme.

    Attributes:
        scheme: The grouping used.
        split: Split evaluated.
        stats: Per-group statistics.
        metrics: Fairness metrics, keyed by metric name.
        intervals: Bootstrap intervals, keyed by metric name.
        overall: Metrics over the whole split, for context.
        excluded: Groups excluded, with the reason.
    """

    scheme: GroupingScheme
    split: str
    stats: List[GroupStats]
    metrics: Dict[str, FairnessValue]
    intervals: Dict[str, ConfidenceInterval] = field(default_factory=dict)
    overall: Optional[EvaluationResult] = None
    excluded: Dict[str, str] = field(default_factory=dict)

    @property
    def significant(self) -> List[str]:
        """List disparities whose interval excludes zero.

        Returns:
            Metric names for which the data supports a non-zero disparity.
        """
        return [
            name
            for name, interval in self.intervals.items()
            if not interval.spans_zero and self.metrics[name].higher_is_better is False
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the scheme report.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "scheme": self.scheme.key,
            "scheme_label": self.scheme.label,
            "split": self.split,
            "groups": [item.to_dict() for item in self.stats],
            "metrics": {name: value.to_dict() for name, value in self.metrics.items()},
            "confidence_intervals": {
                name: interval.to_dict() for name, interval in self.intervals.items()
            },
            "excluded_groups": dict(self.excluded),
            "significant_disparities": self.significant,
            "overall": self.overall.to_dict() if self.overall is not None else None,
        }


@dataclass(frozen=True)
class FairnessReport:
    """The complete fairness evaluation of one split.

    Attributes:
        split: Split evaluated.
        num_samples: Samples with a usable skin-tone annotation.
        num_dropped: Samples excluded for lacking one.
        schemes: One report per grouping scheme.
        class_names: Class vocabulary.
        positive_classes: Classes treated as positive.
        context: Free-form provenance recorded with the report.
    """

    split: str
    num_samples: int
    num_dropped: int
    schemes: List[SchemeReport]
    class_names: Tuple[str, ...]
    positive_classes: Tuple[str, ...]
    context: Dict[str, Any] = field(default_factory=dict)

    def scheme(self, key: str) -> SchemeReport:
        """Return the report for one grouping scheme.

        Args:
            key: Scheme key, for example ``"fitzpatrick_binned"``.

        Returns:
            The matching scheme report.

        Raises:
            KeyError: If no scheme with that key was evaluated.
        """
        for item in self.schemes:
            if item.scheme.key == key:
                return item
        raise KeyError(
            f"{key!r} was not evaluated; available: {[s.scheme.key for s in self.schemes]}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the whole report.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "split": self.split,
            "num_samples": self.num_samples,
            "num_dropped_unknown_skin_tone": self.num_dropped,
            "class_names": list(self.class_names),
            "positive_classes": list(self.positive_classes),
            "schemes": [item.to_dict() for item in self.schemes],
            "context": dict(self.context),
        }

    def wandb_metrics(self, prefix: str = "fairness") -> Dict[str, float]:
        """Flatten the report into scalars for experiment tracking.

        Args:
            prefix: Namespace prepended to every key.

        Returns:
            A mapping such as
            ``{"fairness/fitzpatrick_binned/accuracy_gap": 0.04, ...}``, plus
            every per-group metric. Undefined values are omitted rather than
            logged as zero.
        """
        payload: Dict[str, float] = {}
        for scheme in self.schemes:
            base = f"{prefix}/{scheme.scheme.key}"
            for name, value in scheme.metrics.items():
                if math.isfinite(value.value):
                    payload[f"{base}/{name}"] = float(value.value)
                for group, number in value.per_group.items():
                    if math.isfinite(number):
                        payload[f"{base}/{name}/{group}"] = float(number)
            for item in scheme.stats:
                for field_name in ("accuracy", "macro_f1", "roc_auc", "tpr", "fpr", "mcc"):
                    number = float(getattr(item, field_name))
                    if math.isfinite(number):
                        payload[f"{base}/group/{item.name}/{field_name}"] = number
                payload[f"{base}/group/{item.name}/size"] = float(item.size)
            for name, interval in scheme.intervals.items():
                if math.isfinite(interval.lower):
                    payload[f"{base}/{name}/ci_lower"] = float(interval.lower)
                    payload[f"{base}/{name}/ci_upper"] = float(interval.upper)
        return payload


class FairnessEvaluator:
    """Computes the fairness report for a set of predictions.

    Example:
        >>> evaluator = FairnessEvaluator(config)              # doctest: +SKIP
        >>> report = evaluator.evaluate_frame(frame, split="test")
        >>> report.scheme("fitzpatrick_binned").metrics["accuracy_gap"].value
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        schemes: Optional[Sequence[GroupingScheme]] = None,
    ) -> None:
        """Bind the evaluator to an experiment configuration.

        Args:
            config: The validated experiment configuration, supplying the class
                vocabulary, positive class set, metric list and bootstrap
                settings.
            schemes: Grouping schemes to evaluate. Both the six-way and binned
                Fitzpatrick views are used when omitted.
        """
        self.config = config
        self.fairness: FairnessConfig = config.fairness
        self.sensitive: SensitiveAttributeConfig = config.data.sensitive_attribute
        self.schemes = (
            list(schemes) if schemes is not None else build_grouping_schemes(self.sensitive)
        )
        self.class_names = config.class_names
        self.positive_indices = config.positive_class_indices

    # -- Core -----------------------------------------------------------

    def evaluate(
        self,
        targets: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        skin_tones: np.ndarray,
        *,
        split: str = "test",
        context: Optional[Dict[str, Any]] = None,
    ) -> FairnessReport:
        """Compute the fairness report from raw arrays.

        Args:
            targets: Integer ground truth.
            predictions: Integer predictions.
            probabilities: ``(N, C)`` class probabilities.
            skin_tones: Raw Fitzpatrick type per sample.
            split: Split name.
            context: Provenance recorded with the report.

        Returns:
            The report, covering every configured grouping scheme.

        Raises:
            FairnessEvaluationError: If the arrays disagree in length, or no
                sample carries a usable skin-tone annotation.
        """
        target_array: np.ndarray = np.asarray(targets, dtype=np.int64).ravel()
        prediction_array: np.ndarray = np.asarray(predictions, dtype=np.int64).ravel()
        probability_array: np.ndarray = np.asarray(probabilities, dtype=np.float64)
        tone_array: np.ndarray = np.asarray(skin_tones, dtype=np.int64).ravel()

        sizes = {
            target_array.size,
            prediction_array.size,
            tone_array.size,
            probability_array.shape[0],
        }
        if len(sizes) != 1:
            raise FairnessEvaluationError(
                f"targets, predictions, probabilities and skin tones must align; got sizes {sizes}"
            )
        if target_array.size == 0:
            raise FairnessEvaluationError(f"the {split!r} split contains no samples")

        # Only samples with a real Fitzpatrick type can enter a group-conditional
        # analysis. They are dropped here and counted, so the report states the
        # effective sample size rather than implying the full split was used.
        usable = np.isin(tone_array, [1, 2, 3, 4, 5, 6])
        dropped = int((~usable).sum())
        if not usable.any():
            raise FairnessEvaluationError(
                f"no sample in the {split!r} split carries a Fitzpatrick type in 1-6, so no "
                "group-conditional metric can be computed"
            )
        if dropped:
            _LOGGER.warning(
                "%d of %d sample(s) in %s have no usable skin-tone annotation and are excluded "
                "from the fairness analysis",
                dropped,
                target_array.size,
                split,
            )

        targets = target_array[usable]
        predictions = prediction_array[usable]
        probabilities = probability_array[usable]
        tones = tone_array[usable]

        overall = compute_metrics(
            targets, predictions, probabilities, self.class_names, split=split
        )

        reports: List[SchemeReport] = []
        for scheme in self.schemes:
            reports.append(
                self._evaluate_scheme(
                    scheme, targets, predictions, probabilities, tones, split, overall
                )
            )

        report = FairnessReport(
            split=split,
            num_samples=int(targets.size),
            num_dropped=dropped,
            schemes=reports,
            class_names=self.class_names,
            positive_classes=tuple(self.fairness.positive_classes),
            context=dict(context or {}),
        )
        self._log(report)
        return report

    def _evaluate_scheme(
        self,
        scheme: GroupingScheme,
        targets: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        tones: np.ndarray,
        split: str,
        overall: EvaluationResult,
    ) -> SchemeReport:
        """Compute per-group statistics and fairness metrics for one scheme.

        Args:
            scheme: The grouping to use.
            targets: Integer ground truth.
            predictions: Integer predictions.
            probabilities: Class probabilities.
            tones: Raw Fitzpatrick types.
            split: Split name.
            overall: Whole-split metrics, kept for context.

        Returns:
            The scheme report.
        """
        codes = scheme.assign(tones)
        stats, excluded = build_group_stats(
            targets,
            predictions,
            probabilities,
            codes,
            scheme,
            self.class_names,
            self.positive_indices,
            min_group_size=self.sensitive.min_group_size,
            calibration_bins=self.config.evaluation.calibration.num_ece_bins,
        )

        context = GroupContext(
            scheme=scheme,
            stats=stats,
            targets=targets,
            predictions=predictions,
            probabilities=probabilities,
            codes=codes,
            positive_indices=self.positive_indices,
            class_names=self.class_names,
            reference_group=self.fairness.reference_group,
            min_group_size=self.sensitive.min_group_size,
            excluded=excluded,
        )

        metrics: Dict[str, FairnessValue] = {}
        for metric in self.fairness.metrics:
            value = compute_metric(metric, context)
            metrics[value.name] = value

        intervals = self._bootstrap(scheme, targets, predictions, probabilities, codes, metrics)

        return SchemeReport(
            scheme=scheme,
            split=split,
            stats=stats,
            metrics=metrics,
            intervals=intervals,
            overall=overall,
            excluded=excluded,
        )

    # -- Bootstrap ------------------------------------------------------

    def _bootstrap(
        self,
        scheme: GroupingScheme,
        targets: np.ndarray,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        codes: np.ndarray,
        metrics: Dict[str, FairnessValue],
    ) -> Dict[str, ConfidenceInterval]:
        """Estimate percentile bootstrap intervals for each fairness metric.

        Args:
            scheme: The grouping in use.
            targets: Integer ground truth.
            predictions: Integer predictions.
            probabilities: Class probabilities.
            codes: Group index per sample.
            metrics: The point estimates, used to know which metrics to resample.

        Returns:
            An interval per metric, keyed by metric name. Empty when
            ``fairness.bootstrap_samples`` is zero.

        Note:
            Resampling happens *within* each group, holding the group sizes
            fixed. Resampling the split as a whole would let a small group's
            size fluctuate between replicates, so the interval would mix
            uncertainty about the metric with uncertainty about the composition
            of the corpus - and the former is what a disparity claim rests on.
        """
        draws = self.fairness.bootstrap_samples
        if draws <= 0:
            return {}

        rng = np.random.default_rng(derive_seed(self.config.seed, "bootstrap", scheme.key))
        group_indices = [np.flatnonzero(codes == index) for index in range(scheme.num_groups)]
        collected: Dict[str, List[float]] = {name: [] for name in metrics}

        for _ in range(draws):
            picks: List[np.ndarray] = []
            for members in group_indices:
                if members.size == 0:
                    continue
                picks.append(rng.choice(members, size=members.size, replace=True))
            if not picks:
                break
            sample = np.concatenate(picks)

            stats, excluded = build_group_stats(
                targets[sample],
                predictions[sample],
                probabilities[sample],
                codes[sample],
                scheme,
                self.class_names,
                self.positive_indices,
                min_group_size=self.sensitive.min_group_size,
                calibration_bins=self.config.evaluation.calibration.num_ece_bins,
            )
            context = GroupContext(
                scheme=scheme,
                stats=stats,
                targets=targets[sample],
                predictions=predictions[sample],
                probabilities=probabilities[sample],
                codes=codes[sample],
                positive_indices=self.positive_indices,
                class_names=self.class_names,
                reference_group=self.fairness.reference_group,
                min_group_size=self.sensitive.min_group_size,
                excluded=excluded,
                resampling=True,
            )
            for metric in self.fairness.metrics:
                value = compute_metric(metric, context)
                if math.isfinite(value.value):
                    collected[value.name].append(float(value.value))

        level = self.fairness.bootstrap_confidence
        tail = (1.0 - level) / 2.0
        intervals: Dict[str, ConfidenceInterval] = {}
        for name, values in collected.items():
            if len(values) < 2:
                continue
            array = np.asarray(values, dtype=np.float64)
            intervals[name] = ConfidenceInterval(
                lower=float(np.quantile(array, tail)),
                upper=float(np.quantile(array, 1.0 - tail)),
                level=level,
                samples=len(values),
            )
        return intervals

    # -- Convenience ----------------------------------------------------

    def evaluate_frame(
        self,
        frame: pd.DataFrame,
        *,
        split: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> FairnessReport:
        """Compute the fairness report from a saved predictions table.

        Args:
            frame: A table written by the training run's prediction export.
            split: Split name. Read from the table when omitted.
            context: Provenance recorded with the report.

        Returns:
            The fairness report.

        Raises:
            FairnessEvaluationError: If a required column is missing.
        """
        required = {"target", "prediction", "skin_tone"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise FairnessEvaluationError(
                f"the predictions table is missing column(s) {missing}. It must come from a "
                "training run's predictions_*.csv, which records the skin tone of every sample."
            )

        probability_columns = [f"prob_{name}" for name in self.class_names]
        absent = [name for name in probability_columns if name not in frame.columns]
        if absent:
            raise FairnessEvaluationError(
                f"the predictions table is missing probability column(s) {absent}; it was written "
                f"for a different class vocabulary than {list(self.class_names)}"
            )

        name = split
        if name is None:
            values = frame["split"].unique() if "split" in frame.columns else []
            name = str(values[0]) if len(values) else "test"

        return self.evaluate(
            targets=frame["target"].to_numpy(),
            predictions=frame["prediction"].to_numpy(),
            probabilities=frame[probability_columns].to_numpy(),
            skin_tones=frame["skin_tone"].to_numpy(),
            split=name,
            context=context,
        )

    @staticmethod
    def _log(report: FairnessReport) -> None:
        """Write the headline disparities to the run log.

        Args:
            report: The completed report.
        """
        _LOGGER.info(
            "Fairness on %s: %d sample(s) with a usable skin tone (%d dropped)",
            report.split,
            report.num_samples,
            report.num_dropped,
        )
        for scheme in report.schemes:
            sizes = {item.name: item.size for item in scheme.stats}
            _LOGGER.info("  %s group sizes: %s", scheme.scheme.key, sizes)
            for name, value in scheme.metrics.items():
                if not math.isfinite(value.value):
                    continue
                interval = scheme.intervals.get(name)
                suffix = ""
                if interval is not None:
                    marker = " (spans zero)" if interval.spans_zero else ""
                    suffix = (
                        f"  {interval.level:.0%} CI "
                        f"[{interval.lower:.4f}, {interval.upper:.4f}]{marker}"
                    )
                _LOGGER.info("    %-32s %.4f%s", name, value.value, suffix)


def load_predictions(path: Path) -> pd.DataFrame:
    """Read a predictions table written by a training run.

    Args:
        path: Path to a ``predictions_*.csv``.

    Returns:
        The parsed table.

    Raises:
        FairnessEvaluationError: If the file is missing or unreadable.
    """
    target = Path(path)
    if not target.is_file():
        raise FairnessEvaluationError(
            f"predictions file not found: {target}. Train a model first; the run writes one per "
            "evaluated split into its predictions/ directory."
        )
    try:
        return pd.read_csv(target)
    except (OSError, pd.errors.ParserError) as error:
        raise FairnessEvaluationError(f"could not read {target}: {error}") from error
