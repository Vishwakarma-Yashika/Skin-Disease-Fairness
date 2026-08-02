"""Tests for grouping schemes and the ABROCA implementation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pytest

from skin_fairness.config import ExperimentConfig
from skin_fairness.fairness.abroca import (
    DEFAULT_GRID,
    AbrocaError,
    abroca_between,
    abroca_by_group,
    positive_labels,
    positive_scores,
    roc_on_grid,
)
from skin_fairness.fairness.groups import (
    binned_scheme,
    build_grouping_schemes,
    six_type_scheme,
)


class TestGroupingSchemes:
    """The two views of skin tone that the project reports side by side."""

    def test_six_type_scheme_covers_every_fitzpatrick_type(self) -> None:
        """Every type I-VI maps to its own group, in order."""
        scheme = six_type_scheme()
        codes = scheme.assign(np.array([1, 2, 3, 4, 5, 6]))
        assert scheme.num_groups == 6
        assert list(codes) == [0, 1, 2, 3, 4, 5]

    def test_binned_scheme_collapses_pairs(self) -> None:
        """Types pair into light, medium and dark."""
        scheme = binned_scheme()
        codes = scheme.assign(np.array([1, 2, 3, 4, 5, 6]))
        assert scheme.group_names == ("light", "medium", "dark")
        assert list(codes) == [0, 0, 1, 1, 2, 2]

    @pytest.mark.parametrize("tone", [-1, 0, 7, 99])
    def test_unknown_tones_are_excluded_not_silently_grouped(self, tone: int) -> None:
        """A tone outside I-VI maps to ``-1`` rather than joining a real group.

        This is the failure that would quietly corrupt every downstream number:
        a sentinel folded into a real group inflates that group's size and
        contaminates its metrics.
        """
        for scheme in (six_type_scheme(), binned_scheme()):
            assert scheme.assign(np.array([tone]))[0] == -1

    def test_both_schemes_are_always_built(self, fairness_config: ExperimentConfig) -> None:
        """The report always carries the six-type and the binned view."""
        schemes = build_grouping_schemes(fairness_config.data.sensitive_attribute)
        assert [scheme.key for scheme in schemes] == ["fitzpatrick_six", "fitzpatrick_binned"]

    def test_counts_and_populated_agree(self) -> None:
        """``populated`` lists exactly the groups ``counts`` found members for."""
        scheme = six_type_scheme()
        codes = scheme.assign(np.array([1, 1, 1, 3, 3, 6]))
        counts = scheme.counts(codes)
        assert counts["fitzpatrick_i"] == 3
        assert counts["fitzpatrick_iii"] == 2
        assert counts["fitzpatrick_vi"] == 1
        assert counts["fitzpatrick_ii"] == 0
        assert scheme.populated(codes) == [0, 2, 5]
        assert scheme.populated(codes, minimum=2) == [0, 2]

    def test_binned_scheme_honours_configured_bins(
        self, fairness_config_factory: Callable[..., ExperimentConfig]
    ) -> None:
        """A custom bin definition in YAML changes the grouping, not the code."""
        config = fairness_config_factory(
            sensitive={"bins": {"pale": [1], "mid": [2, 3, 4], "deep": [5, 6]}}
        )
        scheme = binned_scheme(config.data.sensitive_attribute)
        assert scheme.group_names == ("pale", "mid", "deep")
        assert list(scheme.assign(np.array([1, 2, 4, 6]))) == [0, 1, 1, 2]


class TestRocOnGrid:
    """The interpolation that lets two ROC curves be compared pointwise."""

    def test_perfect_ranking_saturates(self) -> None:
        """A perfect ranker reaches TPR 1 immediately."""
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        curve = roc_on_grid(labels, scores)
        assert curve.shape == (DEFAULT_GRID,)
        assert curve[0] == pytest.approx(1.0)
        assert np.all(curve <= 1.0 + 1e-9)

    def test_curve_is_monotone_non_decreasing(self) -> None:
        """A ROC curve never descends as the false-positive rate grows."""
        rng = np.random.default_rng(3)
        labels = rng.integers(0, 2, 400)
        scores = rng.random(400)
        curve = roc_on_grid(labels, scores)
        assert np.all(np.diff(curve) >= -1e-9)

    def test_single_class_raises(self) -> None:
        """A group with one class has no ROC curve and must say so."""
        with pytest.raises(AbrocaError):
            roc_on_grid(np.zeros(10), np.random.default_rng(0).random(10))


class TestAbroca:
    """ABROCA behaviour, including the case an AUC gap cannot see."""

    def test_identical_groups_give_exactly_zero(self) -> None:
        """Two groups with identical curves have no area between them."""
        rng = np.random.default_rng(7)
        labels = rng.integers(0, 2, 200)
        scores = rng.random(200)
        area, _, _ = abroca_between(labels, scores, labels, scores)
        assert area == pytest.approx(0.0, abs=1e-12)

    def test_area_is_symmetric(self) -> None:
        """Swapping baseline and comparison leaves the area unchanged."""
        rng = np.random.default_rng(8)
        labels_a, scores_a = rng.integers(0, 2, 300), rng.random(300)
        labels_b = rng.integers(0, 2, 300)
        scores_b = rng.random(300) * 0.5 + labels_b * 0.5
        forward, _, _ = abroca_between(labels_a, scores_a, labels_b, scores_b)
        backward, _, _ = abroca_between(labels_b, scores_b, labels_a, scores_a)
        assert forward == pytest.approx(backward, abs=1e-9)

    def test_separates_groups_a_shared_auc_cannot(self) -> None:
        """Crossing ROC curves with equal AUC still produce a non-zero ABROCA.

        This is ABROCA's reason for existing next to an AUC gap: the scalar
        comparison reports parity while the curves plainly disagree, and a
        deployed model runs at one threshold where that disagreement bites.
        """
        from sklearn.metrics import roc_auc_score

        # With negatives spread uniformly over [0, 1], AUC = P(positive >
        # negative) is exactly the mean positive score.  Two positive score
        # distributions with the same mean therefore share an AUC while their
        # curves take completely different routes to it.
        negatives = np.linspace(0.0, 1.0, 400)
        half = 200
        positives_a = np.concatenate([np.full(half, 0.31), np.full(half, 0.91)])
        positives_b = np.full(400, 0.61)

        labels = np.concatenate([np.zeros(400), np.ones(400)])
        scores_a = np.concatenate([negatives, positives_a])
        scores_b = np.concatenate([negatives, positives_b])

        auc_a = roc_auc_score(labels, scores_a)
        auc_b = roc_auc_score(labels, scores_b)
        area, _, _ = abroca_between(labels, scores_a, labels, scores_b)

        assert auc_a == pytest.approx(auc_b, abs=0.005)
        assert area > 0.1

    def test_by_group_picks_largest_group_as_baseline(self) -> None:
        """With no configured reference, the largest usable group is baseline."""
        rng = np.random.default_rng(9)
        codes = np.array([0] * 200 + [1] * 60)
        labels = rng.integers(0, 2, codes.size)
        scores = rng.random(codes.size)
        result = abroca_by_group(labels, scores, codes, ["big", "small"])
        assert result.reference == "big"
        assert set(result.per_group) == {"small"}

    def test_configured_reference_is_honoured(self) -> None:
        """A named reference group overrides the size heuristic."""
        rng = np.random.default_rng(10)
        codes = np.array([0] * 200 + [1] * 60)
        labels = rng.integers(0, 2, codes.size)
        scores = rng.random(codes.size)
        result = abroca_by_group(labels, scores, codes, ["big", "small"], reference="small")
        assert result.reference == "small"

    def test_single_class_group_is_undefined_not_zero(self) -> None:
        """A group with one class is reported undefined rather than as 0.0."""
        labels = np.concatenate([np.tile([0, 1], 100), np.zeros(40)])
        scores = np.concatenate([np.random.default_rng(1).random(200), np.full(40, 0.5)])
        codes = np.array([0] * 200 + [1] * 40)
        result = abroca_by_group(labels, scores, codes, ["mixed", "one_class"])
        assert "one_class" in result.undefined
        assert np.isnan(result.per_group["one_class"])

    def test_raises_when_no_group_qualifies(self) -> None:
        """No usable baseline is an error, not a silent NaN."""
        labels = np.zeros(50)
        scores = np.random.default_rng(2).random(50)
        codes = np.array([0] * 25 + [1] * 25)
        with pytest.raises(AbrocaError):
            abroca_by_group(labels, scores, codes, ["a", "b"])

    def test_negative_codes_are_ignored(self) -> None:
        """Samples with no group assignment take part in no curve."""
        rng = np.random.default_rng(11)
        codes = np.array([0] * 100 + [1] * 100 + [-1] * 50)
        labels = rng.integers(0, 2, codes.size)
        scores = rng.random(codes.size)
        result = abroca_by_group(labels, scores, codes, ["a", "b"])
        assert set(result.curves) == {"a", "b"}


class TestPositiveReduction:
    """The multi-class to binary reduction shared by every rate metric."""

    def test_labels_mark_membership_of_the_positive_set(self) -> None:
        """Membership of the positive class set becomes the binary label."""
        targets = np.array([0, 1, 2, 1, 0])
        assert list(positive_labels(targets, (1,))) == [0, 1, 0, 1, 0]
        assert list(positive_labels(targets, (1, 2))) == [0, 1, 1, 1, 0]

    def test_scores_sum_the_positive_columns(self) -> None:
        """The score is the total probability mass on the positive set."""
        probabilities = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
        assert positive_scores(probabilities, (1,)) == pytest.approx([0.3, 0.6])
        assert positive_scores(probabilities, (1, 2)) == pytest.approx([0.5, 0.9])
