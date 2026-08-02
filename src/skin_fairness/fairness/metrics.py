"""Per-group statistics and the fairness metrics computed from them.

Structure
---------
:class:`GroupStats` holds every per-group quantity, computed once.
:class:`GroupContext` bundles those with the raw arrays for the metrics that
need them (ABROCA). Each fairness metric is then a small registered function -
most are a single ``max - min`` over one attribute of :class:`GroupStats`.

That is deliberate: it means a new gap metric is three lines, and it means every
gap in the report is computed the same way, over the same set of populated
groups, with the same treatment of undefined values.

Binary reduction
----------------
TPR, FPR, selection rate, predictive parity and ABROCA are binary notions. A
multi-class task is reduced through ``fairness.positive_classes``: the label is
membership of that set and the score is its total predicted probability. For the
three-class task that set is ``malignant``, so "equal opportunity" means *equal
sensitivity to malignancy across skin tones* - which is the clinically
meaningful reading, and the one a false negative makes costly.

Undefined values
----------------
A rate over an empty denominator is ``NaN``, never zero. A group with no
positive cases has no TPR; recording it as ``0.0`` would make the TPR gap look
maximal and invent a disparity out of missing data. Every gap is computed over
groups where the quantity is defined, and the excluded groups are named in the
result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import matthews_corrcoef, precision_recall_fscore_support, roc_auc_score

from skin_fairness.enums import FairnessMetric
from skin_fairness.fairness.abroca import (
    AbrocaError,
    AbrocaResult,
    abroca_by_group,
    positive_labels,
    positive_scores,
)
from skin_fairness.fairness.groups import GroupingScheme
from skin_fairness.fairness.registry import FairnessValue, register_metric
from skin_fairness.utils.logging import get_logger

__all__ = ["GroupStats", "GroupContext", "build_group_stats", "expected_calibration_error"]

_LOGGER = get_logger(__name__)

_NAN = float("nan")


def _safe_divide(numerator: float, denominator: float) -> float:
    """Divide, returning ``NaN`` rather than zero for an empty denominator.

    Args:
        numerator: The numerator.
        denominator: The denominator.

    Returns:
        The quotient, or ``NaN`` when the denominator is zero - because an
        undefined rate is not a rate of zero.
    """
    return float(numerator) / float(denominator) if denominator else _NAN


def expected_calibration_error(
    correct: np.ndarray, confidence: np.ndarray, bins: int = 15
) -> float:
    """Compute the expected calibration error.

    Args:
        correct: Boolean array, ``True`` where the prediction was right.
        confidence: Predicted probability of the chosen class.
        bins: Number of equal-width confidence bins.

    Returns:
        The weighted mean absolute gap between confidence and accuracy, or
        ``NaN`` for an empty input.

    Note:
        Calibration is reported per group because a model can be well calibrated
        overall while being systematically over-confident on darker skin - a
        failure that no accuracy-based metric detects, and one that matters
        directly when a clinician reads the model's confidence.
    """
    correct = np.asarray(correct, dtype=bool).ravel()
    confidence = np.asarray(confidence, dtype=np.float64).ravel()
    if correct.size == 0:
        return _NAN

    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence > lower) & (confidence <= upper)
        if lower == 0.0:
            mask |= confidence == 0.0
        count = int(mask.sum())
        if count == 0:
            continue
        total += (count / correct.size) * abs(
            float(correct[mask].mean()) - float(confidence[mask].mean())
        )
    return float(total)


@dataclass(frozen=True)
class GroupStats:
    """Every reported quantity for one skin-tone group.

    Attributes:
        name: Group name.
        display: Human-readable label for figures.
        index: Group index within its scheme.
        size: Samples in the group.
        low_support: Whether the group falls below the reliability threshold.
        accuracy: Overall accuracy.
        balanced_accuracy: Macro recall over the diagnostic classes.
        macro_precision: Macro-averaged precision.
        macro_recall: Macro-averaged recall.
        macro_f1: Macro-averaged F1.
        roc_auc: Macro one-vs-rest ROC-AUC.
        mcc: Matthews correlation coefficient.
        tpr: True-positive rate for the positive class set.
        fpr: False-positive rate for the positive class set.
        selection_rate: Fraction predicted into the positive set.
        positive_predictive_value: Precision on the positive set.
        positive_rate: Fraction whose ground truth is in the positive set.
        calibration_error: Expected calibration error.
        mean_confidence: Mean predicted probability of the chosen class.
    """

    name: str
    display: str
    index: int
    size: int
    low_support: bool
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    roc_auc: float
    mcc: float
    tpr: float
    fpr: float
    selection_rate: float
    positive_predictive_value: float
    positive_rate: float
    calibration_error: float
    mean_confidence: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the statistics for a report.

        Returns:
            A JSON-serialisable dictionary with ``NaN`` rendered as ``None``.
        """

        def _clean(value: float) -> Optional[float]:
            return float(value) if math.isfinite(value) else None

        return {
            "group": self.name,
            "display": self.display,
            "size": self.size,
            "low_support": self.low_support,
            "accuracy": _clean(self.accuracy),
            "balanced_accuracy": _clean(self.balanced_accuracy),
            "macro_precision": _clean(self.macro_precision),
            "macro_recall": _clean(self.macro_recall),
            "macro_f1": _clean(self.macro_f1),
            "roc_auc": _clean(self.roc_auc),
            "mcc": _clean(self.mcc),
            "tpr": _clean(self.tpr),
            "fpr": _clean(self.fpr),
            "selection_rate": _clean(self.selection_rate),
            "positive_predictive_value": _clean(self.positive_predictive_value),
            "positive_rate": _clean(self.positive_rate),
            "calibration_error": _clean(self.calibration_error),
            "mean_confidence": _clean(self.mean_confidence),
        }


@dataclass(frozen=True)
class GroupContext:
    """Everything a fairness metric needs for one grouping scheme.

    Attributes:
        scheme: The grouping in use.
        stats: Per-group statistics, populated groups only.
        targets: Integer ground truth.
        predictions: Integer predictions.
        probabilities: ``(N, C)`` class probabilities.
        codes: Group index per sample.
        positive_indices: Class indices forming the positive set.
        class_names: Class vocabulary.
        reference_group: Configured reference group, if any.
        min_group_size: Reliability threshold.
        excluded: Groups excluded from the analysis, with the reason.
        resampling: ``True`` while the evaluator is inside its bootstrap loop.
            A metric should stay silent when this is set: the same diagnostic
            that is worth one line for the point estimate becomes a thousand
            lines across the resamples, and a degenerate replicate is an
            expected event during resampling rather than something to warn
            about.  It also lets an expensive metric take a cheaper path per
            replicate if it ever needs to.
    """

    scheme: GroupingScheme
    stats: List[GroupStats]
    targets: np.ndarray
    predictions: np.ndarray
    probabilities: np.ndarray
    codes: np.ndarray
    positive_indices: Tuple[int, ...]
    class_names: Tuple[str, ...]
    reference_group: Optional[str] = None
    min_group_size: int = 1
    excluded: Dict[str, str] = field(default_factory=dict)
    resampling: bool = False

    def values(self, attribute: str) -> Dict[str, float]:
        """Collect one per-group attribute across populated groups.

        Args:
            attribute: Name of a :class:`GroupStats` field.

        Returns:
            A mapping from group name to value, including ``NaN`` where the
            quantity is undefined for that group.
        """
        return {item.name: float(getattr(item, attribute)) for item in self.stats}

    def finite(self, attribute: str) -> Dict[str, float]:
        """Collect one per-group attribute, dropping undefined values.

        Args:
            attribute: Name of a :class:`GroupStats` field.

        Returns:
            A mapping restricted to groups where the quantity is defined.
        """
        return {
            name: value for name, value in self.values(attribute).items() if math.isfinite(value)
        }


def build_group_stats(
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    codes: np.ndarray,
    scheme: GroupingScheme,
    class_names: Sequence[str],
    positive_indices: Sequence[int],
    *,
    min_group_size: int = 1,
    calibration_bins: int = 15,
) -> Tuple[List[GroupStats], Dict[str, str]]:
    """Compute statistics for every populated group.

    Args:
        targets: Integer ground truth.
        predictions: Integer predictions.
        probabilities: ``(N, C)`` class probabilities.
        codes: Group index per sample.
        scheme: The grouping in use.
        class_names: Class vocabulary.
        positive_indices: Class indices forming the positive set.
        min_group_size: Reliability threshold; groups below it are still
            computed but flagged.
        calibration_bins: Bins used for the calibration error.

    Returns:
        A ``(stats, excluded)`` pair. ``excluded`` names the groups with no
        samples and why they were left out.
    """
    targets = np.asarray(targets, dtype=np.int64).ravel()
    predictions = np.asarray(predictions, dtype=np.int64).ravel()
    probabilities = np.asarray(probabilities, dtype=np.float64)
    codes = np.asarray(codes, dtype=np.int64).ravel()

    labels = list(range(len(class_names)))
    positive = np.isin(targets, list(positive_indices))
    predicted_positive = np.isin(predictions, list(positive_indices))
    confidence = probabilities.max(axis=1)
    correct = targets == predictions

    stats: List[GroupStats] = []
    excluded: Dict[str, str] = {}

    for index, name in enumerate(scheme.group_names):
        mask = codes == index
        size = int(mask.sum())
        if size == 0:
            excluded[name] = "no samples in this split"
            continue

        group_targets = targets[mask]
        group_predictions = predictions[mask]
        macro = precision_recall_fscore_support(
            group_targets, group_predictions, labels=labels, average="macro", zero_division=0
        )

        auc = _NAN
        if np.unique(group_targets).size >= 2:
            try:
                auc = float(
                    roc_auc_score(
                        group_targets,
                        probabilities[mask],
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                )
            except ValueError:
                auc = _NAN

        true_positive = int((positive[mask] & predicted_positive[mask]).sum())
        false_positive = int((~positive[mask] & predicted_positive[mask]).sum())
        positives = int(positive[mask].sum())
        negatives = size - positives

        stats.append(
            GroupStats(
                name=name,
                display=scheme.display(index),
                index=index,
                size=size,
                low_support=size < min_group_size,
                accuracy=float(correct[mask].mean()),
                balanced_accuracy=float(macro[1]),
                macro_precision=float(macro[0]),
                macro_recall=float(macro[1]),
                macro_f1=float(macro[2]),
                roc_auc=auc,
                mcc=float(matthews_corrcoef(group_targets, group_predictions)),
                tpr=_safe_divide(true_positive, positives),
                fpr=_safe_divide(false_positive, negatives),
                selection_rate=float(predicted_positive[mask].mean()),
                positive_predictive_value=_safe_divide(
                    true_positive, true_positive + false_positive
                ),
                positive_rate=_safe_divide(positives, size),
                calibration_error=expected_calibration_error(
                    correct[mask], confidence[mask], calibration_bins
                ),
                mean_confidence=float(confidence[mask].mean()),
            )
        )

    thin = [item.name for item in stats if item.low_support]
    if thin:
        _LOGGER.warning(
            "%s: group(s) %s fall below the reliability threshold of %d sample(s); their metrics "
            "are reported with a low-support flag and wide confidence intervals",
            scheme.key,
            thin,
            min_group_size,
        )
    if excluded:
        _LOGGER.warning("%s: excluded group(s) %s", scheme.key, excluded)
    return stats, excluded


# ---------------------------------------------------------------------------
# Generic gap helpers
# ---------------------------------------------------------------------------


def _gap(
    context: GroupContext,
    metric: FairnessMetric,
    attribute: str,
    *,
    description: str,
    worst_is_min: bool = True,
) -> FairnessValue:
    """Build a max-minus-min gap over one per-group attribute.

    Args:
        context: The group context.
        metric: The metric being computed.
        attribute: :class:`GroupStats` field to summarise.
        description: One-line explanation.
        worst_is_min: Whether the smallest value identifies the disadvantaged
            group. ``False`` for rates like FPR where larger is worse.

    Returns:
        The gap, together with the per-group values it came from and the groups
        for which the quantity was undefined.
    """
    values = context.finite(attribute)
    undefined = {
        name: f"{attribute} is undefined for this group"
        for name, value in context.values(attribute).items()
        if not math.isfinite(value)
    }
    undefined.update(context.excluded)

    if len(values) < 2:
        return FairnessValue(
            metric=metric,
            value=_NAN,
            per_group=context.values(attribute),
            description=description,
            details={"reason": "a gap needs at least two groups with a defined value"},
            undefined_groups=undefined,
        )

    highest = max(values, key=lambda name: values[name])
    lowest = min(values, key=lambda name: values[name])
    worst, best = (lowest, highest) if worst_is_min else (highest, lowest)

    return FairnessValue(
        metric=metric,
        value=float(values[highest] - values[lowest]),
        per_group=context.values(attribute),
        best_group=best,
        worst_group=worst,
        description=description,
        details={"max_group": highest, "min_group": lowest, "attribute": attribute},
        undefined_groups=undefined,
    )


# ---------------------------------------------------------------------------
# Registered metrics
# ---------------------------------------------------------------------------


@register_metric(
    FairnessMetric.ACCURACY_GAP,
    description="Largest minus smallest per-group accuracy. Zero is parity.",
)
def _accuracy_gap(context: GroupContext) -> FairnessValue:
    """Compute the accuracy gap.

    Args:
        context: The group context.

    Returns:
        The max-min accuracy difference.
    """
    return _gap(
        context,
        FairnessMetric.ACCURACY_GAP,
        "accuracy",
        description="Largest minus smallest per-group accuracy. Zero is parity.",
    )


@register_metric(
    FairnessMetric.WORST_GROUP_ACCURACY,
    higher_is_better=True,
    description="Accuracy of the worst-served skin-tone group.",
)
def _worst_group_accuracy(context: GroupContext) -> FairnessValue:
    """Compute the worst-group accuracy.

    Args:
        context: The group context.

    Returns:
        The minimum per-group accuracy - the number a Rawlsian reading of
        fairness asks a model to maximise.
    """
    values = context.finite("accuracy")
    if not values:
        return FairnessValue(
            metric=FairnessMetric.WORST_GROUP_ACCURACY,
            value=_NAN,
            higher_is_better=True,
            undefined_groups=dict(context.excluded),
        )
    worst = min(values, key=lambda name: values[name])
    best = max(values, key=lambda name: values[name])
    return FairnessValue(
        metric=FairnessMetric.WORST_GROUP_ACCURACY,
        value=float(values[worst]),
        higher_is_better=True,
        per_group=context.values("accuracy"),
        best_group=best,
        worst_group=worst,
        undefined_groups=dict(context.excluded),
    )


@register_metric(
    FairnessMetric.DEMOGRAPHIC_PARITY_DIFFERENCE,
    description="Max-min rate of predicting the positive class, ignoring ground truth.",
)
def _demographic_parity(context: GroupContext) -> FairnessValue:
    """Compute the demographic parity difference.

    Args:
        context: The group context.

    Returns:
        The max-min selection-rate gap.

    Note:
        Demographic parity ignores the ground truth entirely. On a corpus where
        disease prevalence genuinely differs across groups, a non-zero value is
        expected and is not by itself evidence of bias - which is why it is
        reported beside equal opportunity rather than instead of it.
    """
    return _gap(
        context,
        FairnessMetric.DEMOGRAPHIC_PARITY_DIFFERENCE,
        "selection_rate",
        description="Max-min rate of predicting the positive class, ignoring ground truth.",
    )


@register_metric(
    FairnessMetric.EQUAL_OPPORTUNITY_DIFFERENCE,
    description="Max-min true-positive rate: unequal sensitivity to the positive class.",
)
def _equal_opportunity(context: GroupContext) -> FairnessValue:
    """Compute the equal opportunity difference.

    Args:
        context: The group context.

    Returns:
        The max-min true-positive-rate gap. For the three-class task the
        positive set is ``malignant``, so this is the gap in sensitivity to
        malignancy - the disparity with the clearest clinical cost.
    """
    return _gap(
        context,
        FairnessMetric.EQUAL_OPPORTUNITY_DIFFERENCE,
        "tpr",
        description="Max-min true-positive rate: unequal sensitivity to the positive class.",
    )


@register_metric(FairnessMetric.TPR_GAP, description="Max-min true-positive rate across groups.")
def _tpr_gap(context: GroupContext) -> FairnessValue:
    """Compute the true-positive-rate gap.

    Args:
        context: The group context.

    Returns:
        The max-min TPR difference.
    """
    return _gap(
        context,
        FairnessMetric.TPR_GAP,
        "tpr",
        description="Max-min true-positive rate across groups.",
    )


@register_metric(FairnessMetric.FPR_GAP, description="Max-min false-positive rate across groups.")
def _fpr_gap(context: GroupContext) -> FairnessValue:
    """Compute the false-positive-rate gap.

    Args:
        context: The group context.

    Returns:
        The max-min FPR difference, where the *largest* rate marks the
        disadvantaged group.
    """
    return _gap(
        context,
        FairnessMetric.FPR_GAP,
        "fpr",
        description="Max-min false-positive rate across groups.",
        worst_is_min=False,
    )


@register_metric(
    FairnessMetric.EQUALIZED_ODDS_DIFFERENCE,
    description="The larger of the true- and false-positive-rate gaps.",
)
def _equalized_odds(context: GroupContext) -> FairnessValue:
    """Compute the equalized odds difference.

    Args:
        context: The group context.

    Returns:
        The maximum of the TPR and FPR gaps. Taking the maximum rather than the
        mean is deliberate: equalized odds requires *both* rates to match, so
        the constraint is only as satisfied as its worse half.
    """
    true_gap = _gap(context, FairnessMetric.TPR_GAP, "tpr", description="")
    false_gap = _gap(context, FairnessMetric.FPR_GAP, "fpr", description="", worst_is_min=False)

    candidates = [item for item in (true_gap, false_gap) if math.isfinite(item.value)]
    if not candidates:
        return FairnessValue(
            metric=FairnessMetric.EQUALIZED_ODDS_DIFFERENCE,
            value=_NAN,
            undefined_groups={**true_gap.undefined_groups, **false_gap.undefined_groups},
        )

    dominant = max(candidates, key=lambda item: item.value)
    return FairnessValue(
        metric=FairnessMetric.EQUALIZED_ODDS_DIFFERENCE,
        value=float(dominant.value),
        per_group=dominant.per_group,
        best_group=dominant.best_group,
        worst_group=dominant.worst_group,
        description="The larger of the true- and false-positive-rate gaps.",
        details={
            "tpr_gap": true_gap.value if math.isfinite(true_gap.value) else None,
            "fpr_gap": false_gap.value if math.isfinite(false_gap.value) else None,
            "binding_constraint": "tpr" if dominant is true_gap else "fpr",
        },
        undefined_groups={**true_gap.undefined_groups, **false_gap.undefined_groups},
    )


@register_metric(FairnessMetric.AUC_GAP, description="Max-min ROC-AUC across groups.")
def _auc_gap(context: GroupContext) -> FairnessValue:
    """Compute the ROC-AUC gap.

    Args:
        context: The group context.

    Returns:
        The max-min AUC difference.
    """
    return _gap(
        context,
        FairnessMetric.AUC_GAP,
        "roc_auc",
        description="Max-min ROC-AUC across groups.",
    )


@register_metric(FairnessMetric.F1_GAP, description="Max-min macro F1 across groups.")
def _f1_gap(context: GroupContext) -> FairnessValue:
    """Compute the macro-F1 gap.

    Args:
        context: The group context.

    Returns:
        The max-min macro-F1 difference.
    """
    return _gap(
        context,
        FairnessMetric.F1_GAP,
        "macro_f1",
        description="Max-min macro F1 across groups.",
    )


@register_metric(FairnessMetric.MCC_GAP, description="Max-min Matthews correlation across groups.")
def _mcc_gap(context: GroupContext) -> FairnessValue:
    """Compute the Matthews-correlation gap.

    Args:
        context: The group context.

    Returns:
        The max-min MCC difference, which unlike an accuracy gap is not
        flattered by a group whose class distribution is skewed.
    """
    return _gap(
        context,
        FairnessMetric.MCC_GAP,
        "mcc",
        description="Max-min Matthews correlation across groups.",
    )


@register_metric(
    FairnessMetric.CALIBRATION_GAP,
    description="Max-min expected calibration error: unequal confidence reliability.",
)
def _calibration_gap(context: GroupContext) -> FairnessValue:
    """Compute the calibration-error gap.

    Args:
        context: The group context.

    Returns:
        The max-min ECE difference, where the *largest* error marks the
        disadvantaged group.
    """
    return _gap(
        context,
        FairnessMetric.CALIBRATION_GAP,
        "calibration_error",
        description="Max-min expected calibration error: unequal confidence reliability.",
        worst_is_min=False,
    )


@register_metric(
    FairnessMetric.PREDICTIVE_PARITY_DIFFERENCE,
    description="Max-min precision on the positive class: unequal trust in a positive call.",
)
def _predictive_parity(context: GroupContext) -> FairnessValue:
    """Compute the predictive parity difference.

    Args:
        context: The group context.

    Returns:
        The max-min positive predictive value difference.
    """
    return _gap(
        context,
        FairnessMetric.PREDICTIVE_PARITY_DIFFERENCE,
        "positive_predictive_value",
        description=("Max-min precision on the positive class: unequal trust in a positive call."),
    )


@register_metric(
    FairnessMetric.ABROCA,
    description="Area between a reference group's ROC curve and each other group's.",
)
def _abroca(context: GroupContext) -> FairnessValue:
    """Compute ABROCA against a reference group.

    Args:
        context: The group context.

    Returns:
        The largest area between the reference ROC curve and any other group's,
        with the per-group areas and the reference in the details.
    """
    try:
        result: AbrocaResult = abroca_by_group(
            labels=positive_labels(context.targets, context.positive_indices),
            scores=positive_scores(context.probabilities, context.positive_indices),
            group_codes=context.codes,
            group_names=context.scheme.group_names,
            reference=context.reference_group,
            min_group_size=1,
            verbose=not context.resampling,
        )
    except AbrocaError as error:
        return FairnessValue(
            metric=FairnessMetric.ABROCA,
            value=_NAN,
            description="Area between a reference group's ROC curve and each other group's.",
            details={"reason": str(error)},
            undefined_groups=dict(context.excluded),
        )

    return FairnessValue(
        metric=FairnessMetric.ABROCA,
        value=result.maximum,
        per_group=dict(result.per_group),
        worst_group=result.worst_group,
        description="Area between a reference group's ROC curve and each other group's.",
        details={
            "reference_group": result.reference,
            "mean_abroca": result.mean if math.isfinite(result.mean) else None,
        },
        undefined_groups={**context.excluded, **result.undefined},
    )
