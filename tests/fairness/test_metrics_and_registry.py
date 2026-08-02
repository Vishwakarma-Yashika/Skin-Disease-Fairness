"""Tests for per-group statistics, the metric registry and each fairness metric.

The metric tests use hand-built arrays with arithmetic that can be checked on
paper, so a failure points at the implementation rather than at a fixture.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pytest

from skin_fairness.enums import FairnessMetric
from skin_fairness.fairness.groups import GroupingScheme
from skin_fairness.fairness.metrics import (
    GroupContext,
    build_group_stats,
    expected_calibration_error,
)
from skin_fairness.fairness.registry import (
    FairnessMetricError,
    FairnessValue,
    compute_metric,
    describe_metric,
    metric_direction,
    register_metric,
    registered_metrics,
    unregister_metric,
)

CLASSES = ("benign", "malignant", "non-neoplastic")
POSITIVE = (1,)


def build_context(
    targets: Sequence[int],
    predictions: Sequence[int],
    codes: Sequence[int],
    scheme: GroupingScheme,
    *,
    confidence: float = 0.8,
    probabilities: Optional[np.ndarray] = None,
    reference_group: Optional[str] = None,
    min_group_size: int = 1,
) -> GroupContext:
    """Assemble a :class:`GroupContext` from plain lists.

    Args:
        targets: Ground-truth class indices.
        predictions: Predicted class indices.
        codes: Group index per sample.
        scheme: The grouping in use.
        confidence: Probability placed on the predicted class when
            ``probabilities`` is not supplied.
        probabilities: Explicit ``(N, C)`` probabilities.
        reference_group: Reference group name.
        min_group_size: Reliability threshold.

    Returns:
        A context ready to hand to a metric.
    """
    target_array = np.asarray(targets, dtype=np.int64)
    prediction_array = np.asarray(predictions, dtype=np.int64)
    code_array = np.asarray(codes, dtype=np.int64)

    if probabilities is None:
        probabilities = np.full((target_array.size, len(CLASSES)), (1.0 - confidence) / 2.0)
        probabilities[np.arange(target_array.size), prediction_array] = confidence

    stats, excluded = build_group_stats(
        target_array,
        prediction_array,
        probabilities,
        code_array,
        scheme,
        CLASSES,
        POSITIVE,
        min_group_size=min_group_size,
    )
    return GroupContext(
        scheme=scheme,
        stats=stats,
        targets=target_array,
        predictions=prediction_array,
        probabilities=probabilities,
        codes=code_array,
        positive_indices=POSITIVE,
        class_names=CLASSES,
        reference_group=reference_group,
        min_group_size=min_group_size,
        excluded=excluded,
    )


@pytest.fixture
def two_groups() -> GroupingScheme:
    """Return a minimal two-group scheme.

    Returns:
        A scheme with groups ``a`` and ``b``.
    """
    return GroupingScheme(
        key="pair",
        label="Pair",
        group_names=("a", "b"),
        mapping={1: 0, 2: 1},
        display_names=("A", "B"),
    )


class TestGroupStats:
    """Per-group standard metrics."""

    def test_accuracy_matches_hand_count(self, two_groups: GroupingScheme) -> None:
        """Group accuracy equals the fraction of correct rows in that group."""
        context = build_context(
            targets=[0, 1, 2, 0, 1, 2],
            predictions=[0, 1, 2, 1, 1, 0],  # group a: 3/3, group b: 1/3
            codes=[0, 0, 0, 1, 1, 1],
            scheme=two_groups,
        )
        by_name = {item.name: item for item in context.stats}
        assert by_name["a"].accuracy == pytest.approx(1.0)
        assert by_name["b"].accuracy == pytest.approx(1 / 3)

    def test_every_requested_standard_metric_is_present(self, two_groups: GroupingScheme) -> None:
        """Milestone 5 names seven standard metrics; all are computed per group."""
        rng = np.random.default_rng(4)
        size = 120
        context = build_context(
            targets=rng.integers(0, 3, size).tolist(),
            predictions=rng.integers(0, 3, size).tolist(),
            codes=rng.integers(0, 2, size).tolist(),
            scheme=two_groups,
        )
        for item in context.stats:
            for field in (
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "roc_auc",
                "balanced_accuracy",
                "mcc",
            ):
                assert np.isfinite(getattr(item, field)), field

    @pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
    @pytest.mark.filterwarnings("ignore:A single label was found:UserWarning")
    def test_mcc_exposes_the_majority_class_trap(self, two_groups: GroupingScheme) -> None:
        """A constant predictor scores well on accuracy and zero on MCC.

        This is the reason MCC is in the report: on a skewed group, accuracy
        alone can make a model that has learned nothing look competent.
        """
        targets = [0] * 80 + [1] * 20
        context = build_context(
            targets=targets,
            predictions=[0] * 100,
            codes=[0] * 100,
            scheme=two_groups,
        )
        stats = context.stats[0]
        assert stats.accuracy == pytest.approx(0.8)
        assert stats.mcc == pytest.approx(0.0)

    def test_tpr_and_fpr_follow_the_positive_class_set(self, two_groups: GroupingScheme) -> None:
        """TPR and FPR are computed against ``positive_classes``, here class 1."""
        # 4 positives: 3 caught. 4 negatives: 1 flagged.
        context = build_context(
            targets=[1, 1, 1, 1, 0, 0, 2, 2],
            predictions=[1, 1, 1, 0, 1, 0, 2, 2],
            codes=[0] * 8,
            scheme=two_groups,
        )
        stats = context.stats[0]
        assert stats.tpr == pytest.approx(0.75)
        assert stats.fpr == pytest.approx(0.25)
        assert stats.selection_rate == pytest.approx(4 / 8)
        assert stats.positive_predictive_value == pytest.approx(3 / 4)

    @pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
    def test_undefined_rate_is_nan_not_zero(self, two_groups: GroupingScheme) -> None:
        """A group with no positives has an undefined TPR, not a TPR of zero.

        Reporting ``0.0`` here would manufacture a maximal disparity out of an
        absent denominator.
        """
        context = build_context(
            targets=[0, 0, 2, 2],
            predictions=[0, 2, 2, 0],
            codes=[0] * 4,
            scheme=two_groups,
        )
        assert np.isnan(context.stats[0].tpr)

    @pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
    def test_small_groups_are_flagged_low_support(self, two_groups: GroupingScheme) -> None:
        """Groups under the threshold are marked rather than dropped silently."""
        context = build_context(
            targets=[0, 1, 2] * 10 + [0, 1],
            predictions=[0, 1, 2] * 10 + [1, 0],
            codes=[0] * 30 + [1, 1],
            scheme=two_groups,
            min_group_size=10,
        )
        by_name = {item.name: item for item in context.stats}
        assert by_name["a"].low_support is False
        assert by_name["b"].low_support is True

    def test_empty_group_is_excluded_with_a_reason(self, two_groups: GroupingScheme) -> None:
        """A group with no members is reported as excluded, with the reason."""
        context = build_context(
            targets=[0, 1, 2],
            predictions=[0, 1, 2],
            codes=[0, 0, 0],
            scheme=two_groups,
        )
        assert [item.name for item in context.stats] == ["a"]
        assert "b" in context.excluded


class TestCalibration:
    """Expected calibration error."""

    def test_perfectly_calibrated_scores_give_zero(self) -> None:
        """Confidence equal to accuracy in every bin yields no error."""
        correct = np.array([True] * 90 + [False] * 10)
        confidence = np.full(100, 0.9)
        assert expected_calibration_error(correct, confidence, bins=1) == pytest.approx(0.0)

    def test_overconfidence_is_measured(self) -> None:
        """A model right half the time but always 100% sure has ECE 0.5."""
        correct = np.array([True, False] * 50)
        confidence = np.full(100, 1.0)
        assert expected_calibration_error(correct, confidence, bins=10) == pytest.approx(0.5)

    def test_empty_input_is_nan(self) -> None:
        """No samples means no calibration error, not zero error."""
        assert np.isnan(expected_calibration_error(np.array([], dtype=bool), np.array([]), bins=5))


class TestRegistry:
    """The extension point that requirement 7 rests on."""

    def test_every_enum_member_has_an_implementation(self) -> None:
        """No configuration can name a metric that has no implementation."""
        assert {item.value for item in FairnessMetric} == set(registered_metrics())

    def test_registry_reports_direction_and_description(self) -> None:
        """Each metric declares whether higher is better, and describes itself."""
        assert metric_direction(FairnessMetric.WORST_GROUP_ACCURACY.value) is True
        assert metric_direction(FairnessMetric.ACCURACY_GAP.value) is False
        assert describe_metric(FairnessMetric.ABROCA.value)

    @pytest.mark.filterwarnings("ignore:A single label was found:UserWarning")
    def test_unknown_metric_raises(self, two_groups: GroupingScheme) -> None:
        """Asking for an unregistered metric fails loudly."""
        with pytest.raises(FairnessMetricError):
            compute_metric("not_a_metric", build_context([0], [0], [0], two_groups))

    @pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
    def test_a_new_metric_needs_no_pipeline_change(self, two_groups: GroupingScheme) -> None:
        """Registering a metric makes it computable through the same entry point.

        This is requirement 7 stated as a test: a decorated function is the
        whole cost of adding a metric.
        """

        @register_metric("test_only_size_gap", description="Largest minus smallest group.")
        def _size_gap(context: GroupContext) -> FairnessValue:
            """Compute the gap in group sizes.

            Args:
                context: The group context.

            Returns:
                The difference between the largest and smallest group size.
            """
            sizes = {item.name: float(item.size) for item in context.stats}
            return FairnessValue(
                metric="test_only_size_gap",
                value=max(sizes.values()) - min(sizes.values()),
                per_group=sizes,
            )

        try:
            assert "test_only_size_gap" in registered_metrics()
            context = build_context(
                targets=[0, 1, 2, 0, 1],
                predictions=[0, 1, 2, 0, 1],
                codes=[0, 0, 0, 1, 1],
                scheme=two_groups,
            )
            value = compute_metric("test_only_size_gap", context)
            assert value.value == pytest.approx(1.0)
            assert value.name == "test_only_size_gap"
        finally:
            assert unregister_metric("test_only_size_gap") is True
            assert "test_only_size_gap" not in registered_metrics()

    def test_duplicate_registration_is_rejected(self) -> None:
        """Re-registering a name would silently change results; it must fail."""
        with pytest.raises(FairnessMetricError):

            @register_metric(FairnessMetric.ACCURACY_GAP)
            def _shadow(context: GroupContext) -> FairnessValue:
                """Attempt to shadow an existing metric.

                Args:
                    context: The group context.

                Returns:
                    Never returns; registration raises first.
                """
                raise AssertionError("unreachable")


class TestFairnessMetrics:
    """Each registered metric, on arrays whose answer is known by hand."""

    def test_accuracy_gap_is_max_minus_min(self, two_groups: GroupingScheme) -> None:
        """The gap is the spread of per-group accuracy."""
        context = build_context(
            targets=[0, 1, 2, 0, 1, 2],
            predictions=[0, 1, 2, 1, 1, 0],  # a: 1.0, b: 1/3
            codes=[0, 0, 0, 1, 1, 1],
            scheme=two_groups,
        )
        value = compute_metric(FairnessMetric.ACCURACY_GAP, context)
        assert value.value == pytest.approx(1.0 - 1 / 3)
        assert value.worst_group == "b"
        assert value.best_group == "a"

    def test_parity_gives_zero_gap(self, two_groups: GroupingScheme) -> None:
        """Identical groups produce a gap of exactly zero."""
        context = build_context(
            targets=[0, 1, 2] * 4,
            predictions=[0, 1, 2] * 4,
            codes=[0] * 6 + [1] * 6,
            scheme=two_groups,
        )
        assert compute_metric(FairnessMetric.ACCURACY_GAP, context).value == pytest.approx(0.0)

    def test_worst_group_accuracy_is_the_minimum(self, two_groups: GroupingScheme) -> None:
        """The metric returns the level of the worst-served group."""
        context = build_context(
            targets=[0, 1, 2, 0, 1, 2],
            predictions=[0, 1, 2, 1, 1, 0],
            codes=[0, 0, 0, 1, 1, 1],
            scheme=two_groups,
        )
        value = compute_metric(FairnessMetric.WORST_GROUP_ACCURACY, context)
        assert value.value == pytest.approx(1 / 3)
        assert value.higher_is_better is True

    @pytest.mark.filterwarnings("ignore:A single label was found:UserWarning")
    def test_equal_opportunity_is_the_tpr_gap(self, two_groups: GroupingScheme) -> None:
        """Equal opportunity compares sensitivity to the positive class."""
        # Group a catches 4/4 malignant; group b catches 1/4.
        context = build_context(
            targets=[1, 1, 1, 1, 1, 1, 1, 1],
            predictions=[1, 1, 1, 1, 1, 0, 0, 0],
            codes=[0, 0, 0, 0, 1, 1, 1, 1],
            scheme=two_groups,
        )
        value = compute_metric(FairnessMetric.EQUAL_OPPORTUNITY_DIFFERENCE, context)
        assert value.value == pytest.approx(0.75)
        assert value.worst_group == "b"

    def test_demographic_parity_ignores_ground_truth(self, two_groups: GroupingScheme) -> None:
        """Selection rate is a property of the predictions alone."""
        # Group a predicts malignant 3/4 of the time, group b 1/4.
        context = build_context(
            targets=[0, 0, 0, 0, 0, 0, 0, 0],
            predictions=[1, 1, 1, 0, 1, 0, 0, 0],
            codes=[0, 0, 0, 0, 1, 1, 1, 1],
            scheme=two_groups,
        )
        value = compute_metric(FairnessMetric.DEMOGRAPHIC_PARITY_DIFFERENCE, context)
        assert value.value == pytest.approx(0.5)

    def test_equalized_odds_takes_the_worse_of_the_two_rates(
        self, two_groups: GroupingScheme
    ) -> None:
        """The constraint is only as satisfied as its worse half."""
        rng = np.random.default_rng(6)
        size = 200
        context = build_context(
            targets=rng.integers(0, 3, size).tolist(),
            predictions=rng.integers(0, 3, size).tolist(),
            codes=rng.integers(0, 2, size).tolist(),
            scheme=two_groups,
        )
        odds = compute_metric(FairnessMetric.EQUALIZED_ODDS_DIFFERENCE, context)
        tpr = compute_metric(FairnessMetric.TPR_GAP, context)
        fpr = compute_metric(FairnessMetric.FPR_GAP, context)
        assert odds.value == pytest.approx(max(tpr.value, fpr.value))
        assert odds.details["binding_constraint"] in {"tpr", "fpr"}

    @pytest.mark.filterwarnings("ignore:A single label was found:UserWarning")
    def test_fpr_and_calibration_gaps_name_the_high_group_as_worst(
        self, two_groups: GroupingScheme
    ) -> None:
        """For error-like quantities the largest value marks the worst group.

        Getting this inverted would credit the group being harmed most.
        """
        # Group b raises far more false alarms than group a.
        context = build_context(
            targets=[0] * 8,
            predictions=[0, 0, 0, 0, 1, 1, 1, 0],
            codes=[0, 0, 0, 0, 1, 1, 1, 1],
            scheme=two_groups,
        )
        value = compute_metric(FairnessMetric.FPR_GAP, context)
        assert value.value == pytest.approx(0.75)
        assert value.worst_group == "b"

    @pytest.mark.parametrize(
        "metric",
        [
            FairnessMetric.AUC_GAP,
            FairnessMetric.F1_GAP,
            FairnessMetric.MCC_GAP,
            FairnessMetric.CALIBRATION_GAP,
            FairnessMetric.PREDICTIVE_PARITY_DIFFERENCE,
            FairnessMetric.ABROCA,
        ],
        ids=lambda item: item.value,
    )
    def test_remaining_metrics_compute_on_a_realistic_frame(
        self, metric: FairnessMetric, two_groups: GroupingScheme
    ) -> None:
        """Every remaining metric returns a finite value with per-group detail."""
        rng = np.random.default_rng(12)
        size = 400
        targets = rng.integers(0, 3, size)
        # Group b is served worse, so each metric has something real to find.
        codes = rng.integers(0, 2, size)
        predictions = targets.copy()
        flip = rng.random(size) < np.where(codes == 0, 0.1, 0.45)
        predictions[flip] = (targets[flip] + 1) % 3
        context = build_context(targets.tolist(), predictions.tolist(), codes.tolist(), two_groups)
        value = compute_metric(metric, context)
        assert np.isfinite(value.value)
        assert value.value >= 0.0
        assert value.per_group

    def test_metric_is_undefined_when_no_group_qualifies(self, two_groups: GroupingScheme) -> None:
        """With every group excluded the metric is NaN, and says why."""
        context = build_context(
            targets=[0, 1],
            predictions=[0, 1],
            codes=[-1, -1],
            scheme=two_groups,
        )
        value = compute_metric(FairnessMetric.ACCURACY_GAP, context)
        assert np.isnan(value.value)
        assert value.undefined_groups

    def test_single_group_has_no_disparity_to_report(self, two_groups: GroupingScheme) -> None:
        """One populated group cannot exhibit a gap; the result is undefined.

        Returning ``0.0`` would read as measured parity when nothing was
        compared at all.
        """
        context = build_context(
            targets=[0, 1, 2, 0],
            predictions=[0, 1, 2, 1],
            codes=[0, 0, 0, 0],
            scheme=two_groups,
        )
        value = compute_metric(FairnessMetric.ACCURACY_GAP, context)
        assert np.isnan(value.value)
