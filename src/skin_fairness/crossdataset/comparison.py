"""Comparing corpora honestly: matched label spaces and intervals on every drop.

A naive cross-dataset table subtracts one accuracy from another and calls the
difference a generalisation gap. Two things make that wrong here, and this
module exists to correct both.

Different corpora pose different problems
-----------------------------------------
DDI holds no ``non-neoplastic`` samples; PASSION is almost entirely that one
class. A three-class model scored on a two-class corpus is solving an easier
problem, so subtracting its accuracy from the three-class reference measures the
*corpora*, not the model. Every comparison here is therefore computed twice:

* **raw** - each corpus on its own label space, which is what a deployment on
  that corpus would see; and
* **matched** - the reference recomputed on exactly the classes the external
  corpus covers, which is the only version in which a drop is attributable to
  the shift rather than to the taxonomy.

The matched figure leads every report. The raw figure is kept because it is the
one a clinician cares about, and hiding it would be its own distortion.

Small corpora make small differences meaningless
------------------------------------------------
DDI is 656 images. A four-point accuracy difference on it may be noise. Each
side of every comparison is bootstrapped independently, and the difference is
reported with a percentile interval; when that interval spans zero the drop is
labelled as not distinguishable from none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from skin_fairness.crossdataset.evaluator import CrossDatasetResult, DatasetEvaluation
from skin_fairness.evaluation.metrics import compute_metrics
from skin_fairness.utils.seed import derive_seed

__all__ = [
    "OVERALL_METRICS",
    "FAIRNESS_METRICS",
    "MetricDelta",
    "DatasetComparison",
    "ComparisonReport",
    "compare",
    "comparison_table",
    "master_table",
]

#: Overall metrics compared across corpora, mapped to whether higher is better.
OVERALL_METRICS: Dict[str, bool] = {
    "accuracy": True,
    "balanced_accuracy": True,
    "macro_precision": True,
    "macro_recall": True,
    "macro_f1": True,
    "roc_auc": True,
    "mcc": True,
}

#: Fairness metrics compared across corpora, mapped to whether higher is better.
FAIRNESS_METRICS: Dict[str, bool] = {
    "worst_group_accuracy": True,
    "accuracy_gap": False,
    "equalized_odds_difference": False,
    "equal_opportunity_difference": False,
    "demographic_parity_difference": False,
    "abroca": False,
}


def _finite(value: float) -> bool:
    """Report whether a value is a usable number.

    Args:
        value: The value to test.

    Returns:
        ``True`` when finite.
    """
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _clean(value: Optional[float]) -> Optional[float]:
    """Render a float for JSON.

    Args:
        value: The value.

    Returns:
        The float, or ``None`` when undefined.
    """
    if value is None or not _finite(float(value)):
        return None
    return float(value)


@dataclass(frozen=True)
class MetricDelta:
    """One metric compared between the reference corpus and an external one.

    Attributes:
        metric: Metric name.
        higher_is_better: Direction of improvement.
        reference: Value on the reference corpus, on its own label space.
        external: Value on the external corpus, on its own label space - what a
            deployment on that corpus would see.
        matched_reference: Value on the reference corpus restricted to the
            classes both corpora share. Equals :attr:`reference` when the label
            spaces already agree.
        matched_external: Value on the external corpus restricted to the same
            shared classes. Equals :attr:`external` when they already agree.
        delta: ``matched_external - matched_reference``: both sides on the same
            label space. Negative means the external corpus scored lower.
        percent_change: :attr:`delta` as a percentage of the matched reference.
        drop_percent: The degradation as a positive percentage for a
            higher-is-better metric, so "accuracy dropped 12.4%" reads directly.
            ``None`` for a metric where lower is better, which has no "drop".
        ci_lower: Lower percentile bound on :attr:`delta`.
        ci_upper: Upper percentile bound on :attr:`delta`.
        ci_level: Confidence level of the interval.
        label_space_matched: Whether the reference had to be restricted.
    """

    metric: str
    higher_is_better: bool
    reference: float
    external: float
    matched_reference: float
    matched_external: float
    delta: float
    percent_change: float
    drop_percent: Optional[float] = None
    ci_lower: Optional[float] = None
    ci_upper: Optional[float] = None
    ci_level: Optional[float] = None
    label_space_matched: bool = False

    @property
    def significant(self) -> bool:
        """Report whether the difference is distinguishable from zero.

        Returns:
            ``True`` when an interval exists and excludes zero.
        """
        if self.ci_lower is None or self.ci_upper is None:
            return False
        return not (self.ci_lower <= 0.0 <= self.ci_upper)

    @property
    def degraded(self) -> bool:
        """Report whether the external corpus is worse on this metric.

        Returns:
            ``True`` when the change is in the unfavourable direction.
        """
        if not _finite(self.delta):
            return False
        return self.delta < 0 if self.higher_is_better else self.delta > 0

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the delta.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "metric": self.metric,
            "higher_is_better": self.higher_is_better,
            "reference": _clean(self.reference),
            "reference_matched": _clean(self.matched_reference),
            "external": _clean(self.external),
            "external_matched": _clean(self.matched_external),
            "delta": _clean(self.delta),
            "percent_change": _clean(self.percent_change),
            "drop_percent": _clean(self.drop_percent),
            "ci_lower": _clean(self.ci_lower),
            "ci_upper": _clean(self.ci_upper),
            "ci_level": self.ci_level,
            "significant": self.significant,
            "degraded": self.degraded,
            "label_space_matched": self.label_space_matched,
        }


@dataclass
class DatasetComparison:
    """Every metric compared between one external corpus and the reference.

    Attributes:
        dataset: External corpus name.
        reference: Reference corpus name.
        overall: Standard-metric deltas, keyed by metric.
        fairness: Fairness-metric deltas, keyed by ``"<scheme>/<metric>"``.
        covered_classes: Classes the external corpus populates.
        reference_classes: Classes the reference corpus populates.
        shared_classes: Classes both populate, on which every delta is taken.
        label_space_matched: Whether either side was restricted to compare.
        dropped_reference_rows: Reference rows excluded by that restriction.
        dropped_external_rows: External rows excluded by that restriction.
        schemes: Grouping schemes compared for this corpus.
    """

    dataset: str
    reference: str
    overall: Dict[str, MetricDelta] = field(default_factory=dict)
    fairness: Dict[str, MetricDelta] = field(default_factory=dict)
    covered_classes: Tuple[str, ...] = ()
    reference_classes: Tuple[str, ...] = ()
    shared_classes: Tuple[str, ...] = ()
    label_space_matched: bool = False
    dropped_reference_rows: int = 0
    dropped_external_rows: int = 0
    schemes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the comparison.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "dataset": self.dataset,
            "reference": self.reference,
            "covered_classes": list(self.covered_classes),
            "reference_classes": list(self.reference_classes),
            "shared_classes": list(self.shared_classes),
            "label_space_matched": self.label_space_matched,
            "dropped_reference_rows": self.dropped_reference_rows,
            "dropped_external_rows": self.dropped_external_rows,
            "schemes": list(self.schemes),
            "overall": {name: delta.to_dict() for name, delta in self.overall.items()},
            "fairness": {name: delta.to_dict() for name, delta in self.fairness.items()},
        }


@dataclass
class ComparisonReport:
    """The full set of reference-versus-external comparisons.

    Attributes:
        reference: Reference corpus name.
        comparisons: One per external corpus, in protocol order.
        bootstrap_samples: Resamples used for the intervals.
        confidence: Confidence level of the intervals.
    """

    reference: str
    comparisons: List[DatasetComparison] = field(default_factory=list)
    bootstrap_samples: int = 0
    confidence: float = 0.95

    def get(self, dataset: str) -> Optional[DatasetComparison]:
        """Look up one corpus's comparison.

        Args:
            dataset: External corpus name.

        Returns:
            The comparison, or ``None``.
        """
        for item in self.comparisons:
            if item.dataset == dataset:
                return item
        return None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the report.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "reference": self.reference,
            "bootstrap_samples": self.bootstrap_samples,
            "confidence": self.confidence,
            "comparisons": [item.to_dict() for item in self.comparisons],
        }


def _restrict(
    evaluation: DatasetEvaluation, classes: Sequence[str], class_names: Sequence[str]
) -> Tuple[Optional[pd.DataFrame], int]:
    """Restrict a corpus's predictions to rows whose truth lies in a class set.

    Args:
        evaluation: The evaluation to restrict.
        classes: Class names to keep.
        class_names: The full class vocabulary.

    Returns:
        A ``(frame, dropped)`` pair.

    Note:
        Only the *ground truth* is restricted. The model's predictions are left
        untouched, so a prediction of a class the corpus cannot contain still
        counts as the error it is - exactly as it does on the external corpus.
        Restricting the argmax as well would score the reference under a more
        forgiving rule than the corpus it is being compared with.
    """
    frame = evaluation.predictions
    if frame is None or frame.empty:
        return None, 0
    keep = {index for index, name in enumerate(class_names) if name in set(classes)}
    mask = frame["target"].isin(keep)
    dropped = int((~mask).sum())
    restricted = frame[mask].reset_index(drop=True)
    return (restricted if not restricted.empty else None), dropped


def _overall_from_frame(frame: pd.DataFrame, class_names: Sequence[str]) -> Dict[str, float]:
    """Recompute the standard metrics from a predictions table.

    Args:
        frame: Predictions in the exported schema.
        class_names: The full class vocabulary.

    Returns:
        The metric mapping.
    """
    probabilities = frame[[f"prob_{name}" for name in class_names]].to_numpy()
    result = compute_metrics(
        frame["target"].to_numpy(),
        frame["prediction"].to_numpy(),
        probabilities,
        tuple(class_names),
        split="matched",
    )
    return dict(result.metrics)


def _bootstrap_metric(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    metric: str,
    *,
    draws: int,
    seed: int,
) -> np.ndarray:
    """Resample a predictions table and recompute one metric on each replicate.

    Args:
        frame: Predictions in the exported schema.
        class_names: The full class vocabulary.
        metric: Metric to recompute.
        draws: Number of resamples.
        seed: Seed for the generator.

    Returns:
        The replicate values, with undefined replicates dropped.
    """
    if draws <= 0 or frame.empty:
        return np.empty(0)

    rng = np.random.default_rng(seed)
    size = len(frame)
    targets = frame["target"].to_numpy()
    predictions = frame["prediction"].to_numpy()
    probabilities = frame[[f"prob_{name}" for name in class_names]].to_numpy()

    values: List[float] = []
    for _ in range(draws):
        pick = rng.integers(0, size, size=size)
        try:
            result = compute_metrics(
                targets[pick],
                predictions[pick],
                probabilities[pick],
                tuple(class_names),
                split="bootstrap",
            )
        except Exception:  # noqa: BLE001 - a degenerate replicate is expected, not fatal
            continue
        value = result.metrics.get(metric, float("nan"))
        if _finite(value):
            values.append(float(value))
    return np.asarray(values, dtype=np.float64)


def _difference_interval(
    reference_draws: np.ndarray, external_draws: np.ndarray, confidence: float
) -> Tuple[Optional[float], Optional[float]]:
    """Build a percentile interval for the difference between two estimates.

    Args:
        reference_draws: Bootstrap replicates of the reference metric.
        external_draws: Bootstrap replicates of the external metric.
        confidence: Confidence level.

    Returns:
        A ``(lower, upper)`` pair, or ``(None, None)`` when either side has too
        few usable replicates.

    Note:
        The two corpora are independent samples, so pairing the b-th replicate
        of each is a valid draw from the distribution of the difference. The
        pairing is arbitrary - which is exactly why it is sound here and would
        not be for two metrics measured on the *same* corpus, where the paired
        bootstrap must reuse one resampling index.
    """
    usable = min(reference_draws.size, external_draws.size)
    if usable < 2:
        return None, None
    differences = external_draws[:usable] - reference_draws[:usable]
    tail = (1.0 - confidence) / 2.0
    lower = float(np.quantile(differences, tail))
    upper = float(np.quantile(differences, 1.0 - tail))
    return lower, upper


def _build_delta(
    metric: str,
    higher_is_better: bool,
    reference_value: float,
    matched_value: float,
    external_value: float,
    *,
    raw_external: Optional[float] = None,
    matched: bool,
    interval: Tuple[Optional[float], Optional[float]] = (None, None),
    confidence: Optional[float] = None,
) -> MetricDelta:
    """Assemble one metric delta.

    Args:
        metric: Metric name.
        higher_is_better: Direction of improvement.
        reference_value: Reference value on its own label space.
        matched_value: Reference value on the shared label space.
        external_value: External value on the shared label space; the delta is
            taken between this and ``matched_value``.
        raw_external: External value on the corpus's own label space, reported
            as-is. Defaults to ``external_value`` when the two coincide.
        matched: Whether a restriction was applied.
        interval: Percentile bounds on the difference.
        confidence: Confidence level of the interval.

    Returns:
        The delta.
    """
    delta = float("nan")
    percent = float("nan")
    drop: Optional[float] = None

    if _finite(matched_value) and _finite(external_value):
        delta = float(external_value) - float(matched_value)
        if abs(float(matched_value)) > 1e-12:
            percent = delta / abs(float(matched_value)) * 100.0
            if higher_is_better:
                drop = -percent

    return MetricDelta(
        metric=metric,
        higher_is_better=higher_is_better,
        reference=float(reference_value),
        external=float(raw_external if raw_external is not None else external_value),
        matched_external=float(external_value),
        matched_reference=float(matched_value),
        delta=delta,
        percent_change=percent,
        drop_percent=drop,
        ci_lower=interval[0],
        ci_upper=interval[1],
        ci_level=confidence if interval[0] is not None else None,
        label_space_matched=matched,
    )


def _compare_one(
    reference: DatasetEvaluation,
    external: DatasetEvaluation,
    class_names: Sequence[str],
    *,
    draws: int,
    confidence: float,
    seed: int,
) -> DatasetComparison:
    """Compare one external corpus with the reference.

    Args:
        reference: The reference evaluation.
        external: The external evaluation.
        class_names: The full class vocabulary.
        draws: Bootstrap resamples per side.
        confidence: Confidence level.
        seed: Base seed.

    Returns:
        The comparison.
    """
    covered = external.covered_classes
    reference_classes = reference.covered_classes

    # Reduce BOTH sides to the classes they share. Restricting only the
    # reference would leave an asymmetry: if the external corpus contains a
    # class the reference's test split happens to lack, the external score
    # would include a class the baseline was never measured on, and the
    # resulting "drop" would count the reference's absence as the model's
    # failure.
    shared = tuple(name for name in class_names if name in set(covered) & set(reference_classes))
    reference_needs_match = bool(shared) and set(shared) != set(reference_classes)
    external_needs_match = bool(shared) and set(shared) != set(covered)

    matched_frame: Optional[pd.DataFrame] = reference.predictions
    external_frame: Optional[pd.DataFrame] = external.predictions
    dropped = 0
    dropped_external = 0
    matched_metrics: Dict[str, float] = (
        dict(reference.overall.metrics) if reference.overall is not None else {}
    )
    external_metrics: Dict[str, float] = (
        dict(external.overall.metrics) if external.overall is not None else {}
    )

    if reference_needs_match:
        matched_frame, dropped = _restrict(reference, shared, class_names)
        if matched_frame is not None:
            matched_metrics = _overall_from_frame(matched_frame, class_names)
    if external_needs_match:
        external_frame, dropped_external = _restrict(external, shared, class_names)
        if external_frame is not None:
            external_metrics = _overall_from_frame(external_frame, class_names)

    matched = (reference_needs_match and matched_frame is not None) or (
        external_needs_match and external_frame is not None
    )

    comparison = DatasetComparison(
        dataset=external.name,
        reference=reference.name,
        covered_classes=covered,
        reference_classes=reference_classes,
        shared_classes=shared,
        label_space_matched=matched,
        dropped_reference_rows=dropped,
        dropped_external_rows=dropped_external,
        schemes=tuple(key for key in external.plan.schemes if key in set(reference.plan.schemes)),
    )

    for metric, higher in OVERALL_METRICS.items():
        reference_value = reference.metric(metric)
        matched_value = float(matched_metrics.get(metric, float("nan")))
        # `external` reports the corpus on its own label space - what a
        # deployment there would see - while the delta is taken on the shared
        # space, so the two are never silently conflated.
        raw_external = external.metric(metric)
        matched_external = float(external_metrics.get(metric, float("nan")))

        interval: Tuple[Optional[float], Optional[float]] = (None, None)
        if draws > 0 and matched_frame is not None and external_frame is not None:
            reference_draws = _bootstrap_metric(
                matched_frame,
                class_names,
                metric,
                draws=draws,
                seed=derive_seed(seed, "xd-reference", external.name, metric),
            )
            external_draws = _bootstrap_metric(
                external_frame,
                class_names,
                metric,
                draws=draws,
                seed=derive_seed(seed, "xd-external", external.name, metric),
            )
            interval = _difference_interval(reference_draws, external_draws, confidence)

        comparison.overall[metric] = _build_delta(
            metric,
            higher,
            reference_value,
            matched_value,
            matched_external,
            raw_external=raw_external,
            matched=comparison.label_space_matched,
            interval=interval,
            confidence=confidence,
        )

    for scheme in comparison.schemes:
        for metric, higher in FAIRNESS_METRICS.items():
            reference_value = reference.fairness_metric(scheme, metric)
            external_value = external.fairness_metric(scheme, metric)
            if not _finite(reference_value) and not _finite(external_value):
                continue
            comparison.fairness[f"{scheme}/{metric}"] = _build_delta(
                metric,
                higher,
                reference_value,
                reference_value,
                external_value,
                matched=False,
            )

    return comparison


def compare(
    result: CrossDatasetResult,
    *,
    bootstrap_samples: int = 200,
    confidence: float = 0.95,
) -> ComparisonReport:
    """Compare every external corpus with the reference corpus.

    Args:
        result: The completed cross-dataset evaluation.
        bootstrap_samples: Resamples per side for the difference intervals.
            ``0`` skips interval estimation.
        confidence: Confidence level of the intervals.

    Returns:
        The comparison report. Empty when the reference corpus could not be
        evaluated - there is nothing to compare against, and inventing a
        baseline from one of the external corpora would silently change what
        every reported drop means.
    """
    reference = result.reference
    if reference is None or not reference.usable:
        return ComparisonReport(
            reference="", bootstrap_samples=bootstrap_samples, confidence=confidence
        )

    report = ComparisonReport(
        reference=reference.name,
        bootstrap_samples=bootstrap_samples,
        confidence=confidence,
    )
    for external in result.externals:
        if not external.usable:
            continue
        report.comparisons.append(
            _compare_one(
                reference,
                external,
                result.class_names,
                draws=bootstrap_samples,
                confidence=confidence,
                seed=result.seed,
            )
        )
    return report


def master_table(result: CrossDatasetResult, *, scheme: str = "fitzpatrick_binned") -> pd.DataFrame:
    """Build the headline comparison table.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme the fairness columns are read from. The binned
            view is the default because it is the only one every corpus can
            support.

    Returns:
        One row per corpus, reference first. Fairness columns are ``NaN`` for a
        corpus that could not report the requested scheme, which is a different
        statement from a value of zero.
    """
    records: List[Dict[str, Any]] = []
    for evaluation in result.evaluations:
        if not evaluation.usable:
            records.append(
                {
                    "dataset": evaluation.name,
                    "role": "reference" if evaluation.is_reference else "external",
                    "images": 0,
                    "status": evaluation.failure_reason or "not evaluated",
                }
            )
            continue

        reported = scheme in evaluation.plan.schemes
        records.append(
            {
                "dataset": evaluation.name,
                "role": "reference" if evaluation.is_reference else "external",
                "images": evaluation.num_images,
                "classes_present": len(evaluation.covered_classes),
                "accuracy": evaluation.metric("accuracy"),
                "balanced_accuracy": evaluation.metric("balanced_accuracy"),
                "macro_f1": evaluation.metric("macro_f1"),
                "roc_auc": evaluation.metric("roc_auc"),
                "mcc": evaluation.metric("mcc"),
                "worst_group_accuracy": (
                    evaluation.worst_group_accuracy(scheme) if reported else float("nan")
                ),
                "accuracy_gap": (
                    evaluation.fairness_metric(scheme, "accuracy_gap") if reported else float("nan")
                ),
                "equalized_odds_difference": (
                    evaluation.fairness_metric(scheme, "equalized_odds_difference")
                    if reported
                    else float("nan")
                ),
                "abroca": (
                    evaluation.fairness_metric(scheme, "abroca") if reported else float("nan")
                ),
                "status": "ok",
            }
        )
    return pd.DataFrame.from_records(records)


def comparison_table(report: ComparisonReport) -> pd.DataFrame:
    """Render every delta as a flat table.

    Args:
        report: The comparison report.

    Returns:
        One row per (dataset, family, metric).
    """
    columns = [
        "dataset",
        "reference_dataset",
        "family",
        "key",
        "metric",
        "higher_is_better",
        "reference",
        "reference_matched",
        "external",
        "external_matched",
        "delta",
        "percent_change",
        "drop_percent",
        "ci_lower",
        "ci_upper",
        "ci_level",
        "significant",
        "degraded",
        "label_space_matched",
    ]

    records: List[Dict[str, Any]] = []
    for comparison in report.comparisons:
        for family, deltas in (("overall", comparison.overall), ("fairness", comparison.fairness)):
            for name, delta in deltas.items():
                # `reference` inside the payload is the reference *metric*; the
                # reference *corpus* is a separate column, so neither shadows
                # the other.
                payload = delta.to_dict()
                payload["dataset"] = comparison.dataset
                payload["reference_dataset"] = comparison.reference
                payload["family"] = family
                payload["key"] = name
                records.append(payload)

    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame.from_records(records)[columns]
