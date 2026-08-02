r"""ABROCA - Absolute Between-ROC Area.

Gardner, Brooks and Baker (2019) define ABROCA as the area between the ROC curve
of a baseline group and that of a comparison group:

.. math::

    \\mathrm{ABROCA} = \\int_0^1 \\left| \\mathrm{ROC}_b(x) - \\mathrm{ROC}_c(x) \\right| \\, dx

Why it earns its place next to an AUC gap
-----------------------------------------
An AUC gap compares two scalars. Two groups can have *identical* AUC while their
ROC curves cross - the model ranks light-skinned cases well at high sensitivity
and dark-skinned cases well at high specificity, say. The AUC gap is then
exactly zero and reports no disparity, while ABROCA is large and reports the
real one. Since a deployed classifier operates at one threshold, that
threshold-dependent disagreement is precisely what matters clinically.

ABROCA is defined for a binary problem. Multi-class tasks are reduced through
the configured ``fairness.positive_classes`` set: the score is the total
predicted probability of that set, and the label is membership in it. That is
the same reduction used for TPR, FPR and selection rate, so every rate-based
metric in the report describes the same binary question.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_curve

from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = ["AbrocaError", "AbrocaResult", "roc_on_grid", "abroca_between", "abroca_by_group"]

_LOGGER = get_logger(__name__)

#: Points on the shared false-positive-rate grid used for integration.
DEFAULT_GRID = 1001

#: ``np.trapz`` was renamed ``np.trapezoid`` in NumPy 2.0. Colab and a local
#: environment routinely disagree on which is installed, so bind whichever
#: exists rather than pinning the whole project to one NumPy major version.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


@dataclass(frozen=True)
class AbrocaResult:
    """ABROCA of every group against a reference.

    Attributes:
        reference: Name of the baseline group.
        per_group: ABROCA of each comparison group against the baseline.
        curves: The interpolated ROC curve of each group, keyed by group name,
            as ``(fpr_grid, tpr)``. Retained so the report can draw the curves
            that produced the number.
        grid: The shared false-positive-rate grid.
        undefined: Groups whose ROC curve could not be computed, with the
            reason - typically a group containing only one class.
    """

    reference: str
    per_group: Dict[str, float] = field(default_factory=dict)
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    grid: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.0, DEFAULT_GRID))
    undefined: Dict[str, str] = field(default_factory=dict)

    @property
    def maximum(self) -> float:
        """Return the largest ABROCA across comparison groups.

        Returns:
            The headline value, or ``NaN`` when no group could be compared.
        """
        values = [value for value in self.per_group.values() if np.isfinite(value)]
        return float(max(values)) if values else float("nan")

    @property
    def mean(self) -> float:
        """Return the mean ABROCA across comparison groups.

        Returns:
            The mean, or ``NaN`` when no group could be compared.
        """
        values = [value for value in self.per_group.values() if np.isfinite(value)]
        return float(np.mean(values)) if values else float("nan")

    @property
    def worst_group(self) -> Optional[str]:
        """Return the group furthest from the reference.

        Returns:
            The group name with the largest ABROCA, or ``None`` when none could
            be computed.
        """
        finite = {name: value for name, value in self.per_group.items() if np.isfinite(value)}
        return max(finite, key=lambda name: finite[name]) if finite else None


class AbrocaError(SkinFairnessError):
    """Raised when ABROCA cannot be computed from the supplied arrays."""


def roc_on_grid(
    labels: np.ndarray,
    scores: np.ndarray,
    grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute a ROC curve interpolated onto a shared false-positive-rate grid.

    Args:
        labels: Binary ground truth, ``1`` for the positive class.
        scores: Predicted score for the positive class.
        grid: False-positive-rate grid. A uniform grid of :data:`DEFAULT_GRID`
            points is used when omitted.

    Returns:
        True-positive rates evaluated on the grid.

    Raises:
        AbrocaError: If the arrays disagree in length, or the labels contain
            only one class - in which case a ROC curve does not exist.

    Note:
        Interpolation onto a common grid is what makes two curves comparable at
        all: ``roc_curve`` returns a different number of points per group, at
        different thresholds, so the curves cannot be subtracted directly.
    """
    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if labels.shape != scores.shape:
        raise AbrocaError(f"labels and scores disagree in length: {labels.shape} vs {scores.shape}")
    unique = np.unique(labels)
    if unique.size < 2:
        raise AbrocaError(
            f"a ROC curve needs both classes present; this group contains only {unique.tolist()}"
        )

    points = np.linspace(0.0, 1.0, DEFAULT_GRID) if grid is None else np.asarray(grid)
    false_positive, true_positive, _ = roc_curve(labels.astype(np.int8), scores)
    # np.interp needs an increasing x; roc_curve already returns one, and both
    # curves are anchored at (0, 0) and (1, 1) so the integral is well defined.
    return np.interp(points, false_positive, true_positive)


def abroca_between(
    labels_reference: np.ndarray,
    scores_reference: np.ndarray,
    labels_comparison: np.ndarray,
    scores_comparison: np.ndarray,
    grid: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute ABROCA between two groups.

    Args:
        labels_reference: Binary labels of the baseline group.
        scores_reference: Positive-class scores of the baseline group.
        labels_comparison: Binary labels of the comparison group.
        scores_comparison: Positive-class scores of the comparison group.
        grid: Shared false-positive-rate grid.

    Returns:
        A ``(abroca, reference_tpr, comparison_tpr)`` triple, where the curves
        are evaluated on the grid.

    Raises:
        AbrocaError: If either group lacks both classes.
    """
    points = np.linspace(0.0, 1.0, DEFAULT_GRID) if grid is None else np.asarray(grid)
    reference = roc_on_grid(labels_reference, scores_reference, points)
    comparison = roc_on_grid(labels_comparison, scores_comparison, points)
    area = float(_trapezoid(np.abs(reference - comparison), points))
    return area, reference, comparison


def _qualify_groups(
    labels: np.ndarray,
    codes: np.ndarray,
    group_names: Sequence[str],
    min_group_size: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Split the groups into those that can carry a ROC curve and those that cannot.

    Args:
        labels: Binary ground truth.
        codes: Group index per sample.
        group_names: Ordered group vocabulary.
        min_group_size: Smallest group that gets a curve.

    Returns:
        A ``(usable, undefined)`` pair, where ``usable`` maps a group name to its
        boolean mask and ``undefined`` maps a group name to the reason it was
        left out.  The reason is retained rather than discarded so the report can
        say *why* a group has no number instead of showing a blank cell.
    """
    usable: Dict[str, np.ndarray] = {}
    undefined: Dict[str, str] = {}
    for index, name in enumerate(group_names):
        mask = codes == index
        size = int(mask.sum())
        if size < max(min_group_size, 1):
            undefined[name] = f"only {size} sample(s)"
        elif np.unique(labels[mask]).size < 2:
            undefined[name] = "contains only one class, so it has no ROC curve"
        else:
            usable[name] = mask
    return usable, undefined


def _choose_baseline(
    usable: Dict[str, np.ndarray],
    undefined: Dict[str, str],
    reference: Optional[str],
    *,
    verbose: bool,
) -> str:
    """Pick the group whose ROC curve every other curve is measured against.

    Args:
        usable: Groups that can carry a curve, mapped to their masks.
        undefined: Groups that cannot, mapped to the reason.
        reference: The configured reference group, if any.
        verbose: Whether to warn when the configured reference is unusable.

    Returns:
        The baseline group name: the configured reference when it qualifies,
        otherwise the largest usable group.
    """
    if reference is not None and reference in usable:
        return reference
    if reference is not None and verbose:
        _LOGGER.warning(
            "fairness.reference_group=%r cannot serve as the ABROCA baseline (%s); using the "
            "largest usable group instead",
            reference,
            undefined.get(reference, "not present"),
        )
    return max(usable, key=lambda name: int(usable[name].sum()))


def abroca_by_group(
    labels: np.ndarray,
    scores: np.ndarray,
    group_codes: np.ndarray,
    group_names: Sequence[str],
    *,
    reference: Optional[str] = None,
    min_group_size: int = 1,
    grid_points: int = DEFAULT_GRID,
    verbose: bool = True,
) -> AbrocaResult:
    """Compute ABROCA of every group against a reference group.

    Args:
        labels: Binary ground truth, ``1`` for the positive class.
        scores: Predicted score for the positive class.
        group_codes: Group index per sample; negative values are excluded.
        group_names: Ordered group vocabulary.
        reference: Baseline group name. When omitted the largest group with both
            classes present is used, which is both the most stable curve and the
            group a model is most likely to have been optimised for.
        min_group_size: Smallest group that gets a curve.
        grid_points: Resolution of the shared grid.
        verbose: Emit the per-call diagnostics.  Set this ``False`` when calling
            in a loop - notably from the evaluator's bootstrap - where the same
            lines would otherwise repeat once per resample.

    Returns:
        The per-group areas, the curves that produced them, and the groups that
        could not be compared.

    Raises:
        AbrocaError: If no group can serve as a reference.
    """
    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    codes = np.asarray(group_codes, dtype=np.int64).ravel()
    grid = np.linspace(0.0, 1.0, grid_points)

    usable, undefined = _qualify_groups(labels, codes, group_names, min_group_size)
    if not usable:
        raise AbrocaError(
            "ABROCA needs at least one group containing both classes; none qualified. "
            f"Reasons: {undefined}"
        )

    baseline = _choose_baseline(usable, undefined, reference, verbose=verbose)

    curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, mask in usable.items():
        curves[name] = (grid, roc_on_grid(labels[mask], scores[mask], grid))

    reference_curve = curves[baseline][1]
    per_group: Dict[str, float] = {}
    for name, (_, curve) in curves.items():
        if name == baseline:
            continue
        per_group[name] = float(_trapezoid(np.abs(reference_curve - curve), grid))

    for name in undefined:
        per_group.setdefault(name, float("nan"))

    if verbose:
        _LOGGER.info(
            "ABROCA against %r: %s",
            baseline,
            {name: round(value, 4) for name, value in per_group.items() if np.isfinite(value)},
        )
        if undefined:
            _LOGGER.warning("ABROCA is undefined for group(s): %s", undefined)

    return AbrocaResult(
        reference=baseline,
        per_group=per_group,
        curves=curves,
        grid=grid,
        undefined=undefined,
    )


def positive_scores(probabilities: np.ndarray, positive_indices: Sequence[int]) -> np.ndarray:
    """Reduce class probabilities to a single positive-class score.

    Args:
        probabilities: ``(N, C)`` predicted class probabilities.
        positive_indices: Column indices forming the positive set.

    Returns:
        ``(N,)`` total probability assigned to the positive set.

    Raises:
        AbrocaError: If the positive set is empty or names a missing column.
    """
    matrix = np.asarray(probabilities, dtype=np.float64)
    indices = list(positive_indices)
    if not indices:
        raise AbrocaError("the positive class set is empty; set fairness.positive_classes")
    if max(indices) >= matrix.shape[1]:
        raise AbrocaError(
            f"positive class index {max(indices)} exceeds the {matrix.shape[1]} probability "
            "column(s) available"
        )
    return matrix[:, indices].sum(axis=1)


def positive_labels(targets: np.ndarray, positive_indices: Sequence[int]) -> np.ndarray:
    """Reduce integer targets to binary membership of the positive set.

    Args:
        targets: ``(N,)`` integer ground truth.
        positive_indices: Class indices forming the positive set.

    Returns:
        ``(N,)`` int8 array, ``1`` for membership.
    """
    return np.isin(np.asarray(targets, dtype=np.int64), list(positive_indices)).astype(np.int8)
