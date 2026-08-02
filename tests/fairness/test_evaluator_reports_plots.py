"""Tests for the evaluator, the bootstrap, and the report and figure exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import pytest

from skin_fairness.config import ExperimentConfig
from skin_fairness.enums import FairnessMetric, ReportFormat
from skin_fairness.fairness.evaluator import (
    FairnessEvaluationError,
    FairnessEvaluator,
    load_predictions,
)
from skin_fairness.fairness.plots import render_fairness_figures
from skin_fairness.fairness.reports import (
    fairness_metrics_frame,
    group_metrics_frame,
    per_group_metric_frame,
    render_markdown,
    write_fairness_reports,
)


class TestEvaluator:
    """Turning a predictions table into a fairness report."""

    def test_reports_both_grouping_schemes(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """Requirement 2: metrics for I-VI and for light / medium / dark."""
        report = FairnessEvaluator(fairness_config).evaluate_frame(predictions)
        assert [item.scheme.key for item in report.schemes] == [
            "fitzpatrick_six",
            "fitzpatrick_binned",
        ]
        assert len(report.scheme("fitzpatrick_six").stats) == 6
        assert len(report.scheme("fitzpatrick_binned").stats) == 3

    def test_recovers_a_planted_disparity(
        self,
        fairness_config: ExperimentConfig,
        predictions_factory: Callable[..., pd.DataFrame],
    ) -> None:
        """Per-group accuracy tracks the accuracy the data was built with.

        This is the test that would catch a grouping or indexing error: the
        arrangement is only correct if the group the framework calls
        ``fitzpatrick_vi`` is the one that was actually served worst.
        """
        frame = predictions_factory(
            {1: 0.95, 2: 0.90, 3: 0.80, 4: 0.70, 5: 0.60, 6: 0.40}, per_tone=400
        )
        report = FairnessEvaluator(fairness_config).evaluate_frame(frame)
        accuracy = {item.name: item.accuracy for item in report.scheme("fitzpatrick_six").stats}
        expected = {
            "fitzpatrick_i": 0.95,
            "fitzpatrick_ii": 0.90,
            "fitzpatrick_iii": 0.80,
            "fitzpatrick_iv": 0.70,
            "fitzpatrick_v": 0.60,
            "fitzpatrick_vi": 0.40,
        }
        for name, target in expected.items():
            assert accuracy[name] == pytest.approx(target, abs=0.06), name

        gap = report.scheme("fitzpatrick_six").metrics["accuracy_gap"]
        assert gap.value == pytest.approx(0.55, abs=0.08)
        assert gap.worst_group == "fitzpatrick_vi"
        assert gap.best_group == "fitzpatrick_i"

    def test_parity_produces_a_gap_near_zero(
        self,
        fairness_config: ExperimentConfig,
        predictions_factory: Callable[..., pd.DataFrame],
    ) -> None:
        """A model serving every tone equally shows no meaningful disparity."""
        frame = predictions_factory({tone: 0.8 for tone in range(1, 7)}, per_tone=500)
        report = FairnessEvaluator(fairness_config).evaluate_frame(frame)
        assert report.scheme("fitzpatrick_binned").metrics["accuracy_gap"].value < 0.06

    def test_unusable_skin_tones_are_dropped_and_counted(
        self,
        fairness_config: ExperimentConfig,
        predictions_factory: Callable[..., pd.DataFrame],
    ) -> None:
        """Rows with no Fitzpatrick type are excluded, and the count is reported.

        Silently including them would attribute their errors to a real group;
        silently dropping them would overstate the analysis's coverage.
        """
        frame = predictions_factory({1: 0.9, 6: 0.5}, per_tone=100)
        unknown = frame.head(30).copy()
        unknown["skin_tone"] = -1
        combined = pd.concat([frame, unknown], ignore_index=True)

        report = FairnessEvaluator(fairness_config).evaluate_frame(combined)
        assert report.num_samples == 200
        assert report.num_dropped == 30

    def test_missing_column_is_a_clear_error(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """A table without ``skin_tone`` cannot support a fairness analysis."""
        with pytest.raises(FairnessEvaluationError, match="skin_tone"):
            FairnessEvaluator(fairness_config).evaluate_frame(
                predictions.drop(columns=["skin_tone"])
            )

    def test_mismatched_class_vocabulary_is_rejected(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """Probability columns must match the configured classes."""
        with pytest.raises(FairnessEvaluationError, match="probability column"):
            FairnessEvaluator(fairness_config).evaluate_frame(
                predictions.drop(columns=["prob_malignant"])
            )

    def test_no_usable_skin_tone_is_an_error_not_an_empty_report(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """With no annotated sample there is nothing to measure; say so."""
        frame = predictions.copy()
        frame["skin_tone"] = -1
        with pytest.raises(FairnessEvaluationError, match="Fitzpatrick"):
            FairnessEvaluator(fairness_config).evaluate_frame(frame)

    def test_misaligned_arrays_are_rejected(self, fairness_config: ExperimentConfig) -> None:
        """Arrays of different lengths cannot be paired sample-wise."""
        with pytest.raises(FairnessEvaluationError, match="align"):
            FairnessEvaluator(fairness_config).evaluate(
                targets=np.zeros(10, dtype=int),
                predictions=np.zeros(9, dtype=int),
                probabilities=np.full((10, 3), 1 / 3),
                skin_tones=np.ones(10, dtype=int),
            )

    def test_positive_class_choice_changes_the_rate_metrics(
        self,
        fairness_config_factory: Callable[..., ExperimentConfig],
        predictions: pd.DataFrame,
    ) -> None:
        """``fairness.positive_classes`` is honoured without a code change."""
        malignant = FairnessEvaluator(
            fairness_config_factory({"positive_classes": ["malignant"]})
        ).evaluate_frame(predictions)
        benign = FairnessEvaluator(
            fairness_config_factory({"positive_classes": ["benign"]})
        ).evaluate_frame(predictions)

        first = malignant.scheme("fitzpatrick_binned").stats[0]
        second = benign.scheme("fitzpatrick_binned").stats[0]
        assert first.tpr != pytest.approx(second.tpr)

    def test_metric_selection_comes_from_configuration(
        self,
        fairness_config_factory: Callable[..., ExperimentConfig],
        predictions: pd.DataFrame,
    ) -> None:
        """Only the configured metrics are computed - requirement 7 in use."""
        config = fairness_config_factory(
            {
                "metrics": ["accuracy_gap", "abroca"],
                "primary_metric": "accuracy_gap",
            }
        )
        report = FairnessEvaluator(config).evaluate_frame(predictions)
        assert set(report.scheme("fitzpatrick_six").metrics) == {"accuracy_gap", "abroca"}

    def test_abroca_is_reported_by_default(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """Requirement 3 names ABROCA, so it must be on without extra setup."""
        report = FairnessEvaluator(fairness_config).evaluate_frame(predictions)
        value = report.scheme("fitzpatrick_six").metrics[FairnessMetric.ABROCA.value]
        assert np.isfinite(value.value)
        assert value.details["reference_group"]

    def test_wandb_payload_is_flat_and_finite(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """Requirement 6: every fairness number reaches the tracker as a scalar."""
        report = FairnessEvaluator(fairness_config).evaluate_frame(predictions)
        payload = report.wandb_metrics("fairness/test")
        assert payload
        assert all(isinstance(value, float) for value in payload.values())
        assert all(np.isfinite(value) for value in payload.values())
        assert "fairness/test/fitzpatrick_binned/accuracy_gap" in payload

    def test_report_serialises_to_json(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """``to_dict`` must survive ``json.dumps`` without a custom encoder."""
        report = FairnessEvaluator(fairness_config).evaluate_frame(predictions)
        payload = json.loads(json.dumps(report.to_dict()))
        assert payload["num_samples"] == report.num_samples
        assert len(payload["schemes"]) == 2


class TestBootstrap:
    """Confidence intervals, which decide whether a gap is reportable at all."""

    def test_intervals_bracket_the_point_estimate(
        self,
        fairness_config_factory: Callable[..., ExperimentConfig],
        predictions_factory: Callable[..., pd.DataFrame],
    ) -> None:
        """The percentile interval contains the value it qualifies."""
        config = fairness_config_factory({"bootstrap_samples": 150})
        frame = predictions_factory({1: 0.9, 2: 0.9, 3: 0.8, 4: 0.7, 5: 0.6, 6: 0.5}, per_tone=200)
        scheme = FairnessEvaluator(config).evaluate_frame(frame).scheme("fitzpatrick_binned")

        assert scheme.intervals
        for name, interval in scheme.intervals.items():
            value = scheme.metrics[name].value
            assert interval.lower <= value <= interval.upper, name

    @pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
    def test_a_thin_group_widens_its_interval(
        self,
        fairness_config_factory: Callable[..., ExperimentConfig],
        predictions_factory: Callable[..., pd.DataFrame],
    ) -> None:
        """Uncertainty grows as the disadvantaged group shrinks.

        A gap estimated from 20 dark-skinned images must not be presented with
        the same confidence as one estimated from 600.
        """
        config = fairness_config_factory({"bootstrap_samples": 200})
        evaluator = FairnessEvaluator(config)

        wide = evaluator.evaluate_frame(
            pd.concat(
                [
                    predictions_factory({1: 0.9, 2: 0.9, 3: 0.9}, per_tone=300),
                    predictions_factory({5: 0.6, 6: 0.6}, per_tone=10, seed=1),
                ],
                ignore_index=True,
            )
        )
        narrow = evaluator.evaluate_frame(
            pd.concat(
                [
                    predictions_factory({1: 0.9, 2: 0.9, 3: 0.9}, per_tone=300),
                    predictions_factory({5: 0.6, 6: 0.6}, per_tone=300, seed=1),
                ],
                ignore_index=True,
            )
        )
        thin = wide.scheme("fitzpatrick_binned").intervals["accuracy_gap"]
        thick = narrow.scheme("fitzpatrick_binned").intervals["accuracy_gap"]
        assert thin.width > thick.width

    def test_intervals_are_reproducible(
        self,
        fairness_config_factory: Callable[..., ExperimentConfig],
        predictions: pd.DataFrame,
    ) -> None:
        """The same seed and inputs give the same interval, run after run."""
        config = fairness_config_factory({"bootstrap_samples": 100})
        first = FairnessEvaluator(config).evaluate_frame(predictions)
        second = FairnessEvaluator(config).evaluate_frame(predictions)
        left = first.scheme("fitzpatrick_six").intervals["accuracy_gap"]
        right = second.scheme("fitzpatrick_six").intervals["accuracy_gap"]
        assert left.lower == pytest.approx(right.lower)
        assert left.upper == pytest.approx(right.upper)

    def test_disabling_the_bootstrap_skips_intervals(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame
    ) -> None:
        """``bootstrap_samples: 0`` turns interval estimation off."""
        report = FairnessEvaluator(fairness_config).evaluate_frame(predictions)
        assert report.scheme("fitzpatrick_six").intervals == {}

    def test_a_real_disparity_is_flagged_significant(
        self,
        fairness_config_factory: Callable[..., ExperimentConfig],
        predictions_factory: Callable[..., pd.DataFrame],
    ) -> None:
        """A large, well-sampled gap has an interval that excludes zero."""
        config = fairness_config_factory({"bootstrap_samples": 200})
        frame = predictions_factory({1: 0.95, 2: 0.95, 5: 0.45, 6: 0.45}, per_tone=400)
        scheme = FairnessEvaluator(config).evaluate_frame(frame).scheme("fitzpatrick_binned")
        assert "accuracy_gap" in scheme.significant
        assert not scheme.intervals["accuracy_gap"].spans_zero


class TestReports:
    """CSV, JSON and Markdown export - requirement 5."""

    @pytest.fixture
    def report(self, fairness_config: ExperimentConfig, predictions: pd.DataFrame):
        """Return a computed report.

        Returns:
            The fairness report for the shared predictions fixture.
        """
        return FairnessEvaluator(fairness_config).evaluate_frame(predictions)

    def test_group_frame_has_one_row_per_scheme_and_group(self, report) -> None:
        """Six types plus three bins is nine rows."""
        frame = group_metrics_frame(report)
        assert len(frame) == 9
        for column in ("accuracy", "macro_f1", "roc_auc", "mcc", "balanced_accuracy"):
            assert column in frame.columns

    def test_metric_frame_carries_intervals_and_direction(self, report) -> None:
        """Each metric row states its direction and its worst group."""
        frame = fairness_metrics_frame(report)
        assert set(frame["scheme"]) == {"fitzpatrick_six", "fitzpatrick_binned"}
        assert "higher_is_better" in frame.columns
        assert "worst_group" in frame.columns

    def test_per_group_frame_names_both_ends_of_each_gap(self, report) -> None:
        """A gap is only interpretable beside the values that produced it."""
        frame = per_group_metric_frame(report)
        subset = frame[(frame["scheme"] == "fitzpatrick_six") & (frame["metric"] == "accuracy_gap")]
        assert len(subset) == 6

    def test_markdown_leads_with_what_qualifies_the_numbers(self, report) -> None:
        """The report states its scope before it states any disparity."""
        text = render_markdown(report)
        assert text.startswith("# Fairness evaluation")
        assert "Measured, not mitigated" in text
        assert "Fitzpatrick type (I-VI)" in text
        assert "Skin-tone bin" in text

    def test_all_four_formats_are_written(self, report, tmp_path: Path) -> None:
        """Requirement 5: CSV, JSON and Markdown from one call."""
        written = write_fairness_reports(report, tmp_path / "out")
        names = {path.name for path in written}
        assert any(name.endswith(".csv") for name in names)
        assert any(name.endswith(".json") for name in names)
        assert any(name.endswith(".md") for name in names)
        assert all(path.stat().st_size > 0 for path in written)

    def test_format_selection_is_honoured(self, report, tmp_path: Path) -> None:
        """Requesting one format writes only that format."""
        written = write_fairness_reports(
            report, tmp_path / "json_only", formats=[ReportFormat.JSON]
        )
        assert [path.suffix for path in written] == [".json"]

    def test_written_json_round_trips(self, report, tmp_path: Path) -> None:
        """The JSON export parses back into the same headline numbers."""
        written = write_fairness_reports(report, tmp_path / "out", formats=[ReportFormat.JSON])
        payload = json.loads(written[0].read_text(encoding="utf-8"))
        assert payload["split"] == report.split
        assert [item["scheme"] for item in payload["schemes"]] == [
            "fitzpatrick_six",
            "fitzpatrick_binned",
        ]

    def test_markdown_states_the_configured_confidence_level(
        self,
        fairness_config_factory: Callable[..., ExperimentConfig],
        predictions: pd.DataFrame,
    ) -> None:
        """A report produced at 90% must not be labelled 95%."""
        config = fairness_config_factory({"bootstrap_samples": 60, "bootstrap_confidence": 0.90})
        text = render_markdown(FairnessEvaluator(config).evaluate_frame(predictions))
        assert "90% CI" in text
        assert "95% CI" not in text


class TestFigures:
    """Publication-quality figures - requirement 4."""

    def test_every_figure_is_rendered_for_every_scheme(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame, tmp_path: Path
    ) -> None:
        """Both groupings get the full set of plots, and none is blank."""
        evaluator = FairnessEvaluator(fairness_config)
        report = evaluator.evaluate_frame(predictions)

        tones = predictions["skin_tone"].to_numpy()
        probabilities = predictions[[f"prob_{name}" for name in evaluator.class_names]].to_numpy()

        paths = render_fairness_figures(
            report,
            tmp_path / "figures",
            targets=predictions["target"].to_numpy(),
            probabilities=probabilities,
            codes_by_scheme={scheme.key: scheme.assign(tones) for scheme in evaluator.schemes},
            positive_indices=fairness_config.positive_class_indices,
            dpi=72,
        )
        names = {path.name for path in paths}
        for scheme in ("fitzpatrick_six", "fitzpatrick_binned"):
            for kind in ("group_metrics", "disparities", "roc", "rates", "calibration"):
                assert f"{kind}_{scheme}_test.png" in names

        # A figure that failed to draw its data still writes axes and a title,
        # so size is the cheap check that the content actually rendered.
        assert all(path.stat().st_size > 5_000 for path in paths)

    def test_figures_do_not_leak_matplotlib_state(
        self, fairness_config: ExperimentConfig, predictions: pd.DataFrame, tmp_path: Path
    ) -> None:
        """Rendering closes its figures rather than accumulating them.

        A long run evaluating many splits would otherwise exhaust memory and
        trip matplotlib's open-figure warning.
        """
        import matplotlib.pyplot as plt

        evaluator = FairnessEvaluator(fairness_config)
        report = evaluator.evaluate_frame(predictions)
        tones = predictions["skin_tone"].to_numpy()

        before = len(plt.get_fignums())
        render_fairness_figures(
            report,
            tmp_path / "figures",
            targets=predictions["target"].to_numpy(),
            probabilities=predictions[
                [f"prob_{name}" for name in evaluator.class_names]
            ].to_numpy(),
            codes_by_scheme={scheme.key: scheme.assign(tones) for scheme in evaluator.schemes},
            positive_indices=fairness_config.positive_class_indices,
            dpi=72,
        )
        assert len(plt.get_fignums()) == before


class TestLoadPredictions:
    """Reading the table a training run wrote."""

    def test_round_trips_a_written_csv(self, predictions: pd.DataFrame, tmp_path: Path) -> None:
        """A saved predictions table reloads with its columns intact."""
        path = tmp_path / "predictions_test.csv"
        predictions.to_csv(path, index=False)
        loaded = load_predictions(path)
        assert list(loaded.columns) == list(predictions.columns)
        assert len(loaded) == len(predictions)

    def test_missing_file_names_the_fix(self, tmp_path: Path) -> None:
        """The error tells the user to train a model first."""
        with pytest.raises(FairnessEvaluationError, match="Train a model first"):
            load_predictions(tmp_path / "absent.csv")
