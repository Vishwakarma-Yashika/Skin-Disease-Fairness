"""End-to-end tests: real corpora, a real checkpoint, the whole pipeline.

These are the tests that would catch a break in the join between the data layer,
the model and the two report families - the seam no unit test covers because
each side of it is individually correct.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest

from skin_fairness.config import ExperimentConfig
from skin_fairness.crossdataset.comparison import compare, comparison_table, master_table
from skin_fairness.crossdataset.evaluator import CrossDatasetEvaluator, CrossDatasetResult
from skin_fairness.crossdataset.plots import render_cross_dataset_figures
from skin_fairness.crossdataset.reports import (
    class_support_table,
    dataset_table,
    group_table,
    render_markdown,
    wandb_payload,
    write_cross_dataset_reports,
)
from skin_fairness.crossdataset.summary import summarise


@pytest.fixture(scope="module")
def _module_marker() -> None:
    """Anchor for module-scoped documentation.

    Returns:
        ``None``.
    """
    return None


def _run(setup: Dict[str, Any], **kwargs: Any) -> CrossDatasetResult:
    """Run the evaluator for a prepared setup.

    Args:
        setup: The ``cross_dataset_setup`` fixture value.
        **kwargs: Overrides for the evaluator constructor.

    Returns:
        The completed result.
    """
    evaluator = CrossDatasetEvaluator(
        setup["config"],
        setup["checkpoint"],
        configs_root=setup["configs_root"],
        check_contamination=kwargs.pop("check_contamination", False),
        **kwargs,
    )
    return evaluator.run()


@pytest.fixture
def result(cross_dataset_setup: Dict[str, Any]) -> CrossDatasetResult:
    """Run the whole pipeline once for the tests that only read its output.

    Args:
        cross_dataset_setup: The prepared setup.

    Returns:
        The completed result.
    """
    return _run(cross_dataset_setup)


class TestEvaluation:
    """Requirement 1: one checkpoint, every dataset, sequentially."""

    def test_every_configured_dataset_is_evaluated(self, result: CrossDatasetResult) -> None:
        """The reference and both external corpora produce metrics."""
        assert [item.name for item in result.evaluations] == [
            "fitzpatrick17k",
            "passion",
            "dermacon_in",
        ]
        assert all(item.usable for item in result.evaluations)

    def test_one_checkpoint_scores_all_of_them(self, result: CrossDatasetResult) -> None:
        """A single set of weights is recorded for the whole evaluation."""
        assert result.checkpoint is not None
        assert len(result.checkpoint.sha256) == 64

    def test_reference_uses_the_held_out_split(
        self, cross_dataset_setup: Dict[str, Any], result: CrossDatasetResult
    ) -> None:
        """The training corpus contributes its test split, not every row.

        Scoring rows the model fitted would inflate the baseline and make every
        external corpus look worse by exactly that amount.
        """
        reference = result.reference
        assert reference is not None
        total = cross_dataset_setup["corpora"]["fitzpatrick17k"].num_rows
        assert 0 < reference.num_images < total

    def test_external_corpora_are_scored_whole(
        self, cross_dataset_setup: Dict[str, Any], result: CrossDatasetResult
    ) -> None:
        """An external corpus has no split; every usable row is evaluated."""
        passion = result.get("passion")
        assert passion is not None
        assert passion.num_images > 0
        assert passion.num_images <= cross_dataset_setup["corpora"]["passion"].num_rows

    def test_all_standard_metrics_are_computed(self, result: CrossDatasetResult) -> None:
        """Requirement 3: seven metrics, on every corpus."""
        for evaluation in result.usable:
            for metric in (
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "roc_auc",
                "balanced_accuracy",
                "mcc",
            ):
                assert metric in evaluation.overall.metrics, (evaluation.name, metric)

    def test_all_fairness_metrics_are_computed(self, result: CrossDatasetResult) -> None:
        """Requirement 4: the six named disparity metrics, on every corpus."""
        for evaluation in result.usable:
            assert evaluation.fairness is not None, evaluation.name
            scheme = evaluation.fairness.scheme("fitzpatrick_binned")
            for metric in (
                "equalized_odds_difference",
                "equal_opportunity_difference",
                "demographic_parity_difference",
                "abroca",
                "worst_group_accuracy",
                "accuracy_gap",
            ):
                assert metric in scheme.metrics, (evaluation.name, metric)

    def test_both_granularities_are_reported(self, result: CrossDatasetResult) -> None:
        """Requirement 5: Fitzpatrick I-VI and light / medium / dark."""
        for evaluation in result.usable:
            keys = [scheme.scheme.key for scheme in evaluation.fairness.schemes]
            assert keys == ["fitzpatrick_six", "fitzpatrick_binned"]

    def test_predictions_carry_the_milestone_five_schema(self, result: CrossDatasetResult) -> None:
        """Exported predictions feed the fairness evaluator without translation."""
        for evaluation in result.usable:
            frame = evaluation.predictions
            assert frame is not None
            for column in ("image_id", "target", "prediction", "skin_tone", "group"):
                assert column in frame.columns
            for name in result.class_names:
                assert f"prob_{name}" in frame.columns
            assert len(frame) == evaluation.num_images

    def test_class_coverage_is_recorded_per_corpus(self, result: CrossDatasetResult) -> None:
        """Which classes a corpus populates is measured, not assumed."""
        for evaluation in result.usable:
            assert evaluation.covered_classes
            assert set(evaluation.covered_classes) <= set(result.class_names)
            assert sum(evaluation.class_counts.values()) == evaluation.num_images

    def test_a_missing_corpus_is_skipped_not_fatal(
        self,
        cross_dataset_setup: Dict[str, Any],
        write_dataset_config: Callable[..., Path],
        make_corpus: Callable[..., Any],
        experiment_config_factory: Callable[..., ExperimentConfig],
        configs_root: Path,
        tmp_path: Path,
    ) -> None:
        """One undownloaded dataset does not discard the corpora that exist.

        External corpora sit behind data-use agreements, so a partially
        available protocol is the normal case, not an error.
        """
        import yaml

        primary = cross_dataset_setup["corpora"]["fitzpatrick17k"]
        absent = configs_root / "data" / "ghost.yaml"
        absent.write_text(
            yaml.safe_dump(
                {
                    "dataset": {
                        "name": "fitzpatrick17k",
                        "root": "does_not_exist",
                        "metadata_file": "missing.csv",
                        "image_dir": "images",
                        "image_column": "md5hash",
                        "role": "external",
                    },
                    "split": {"strategy": "stratified", "split_file": "splits/ghost.json"},
                    "reports": {"enabled": False, "figures": False},
                    "provenance": {"enabled": False},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        config = experiment_config_factory(primary, external=["ghost", "passion"])
        evaluator = CrossDatasetEvaluator(
            config,
            cross_dataset_setup["checkpoint"],
            configs_root=configs_root,
            check_contamination=False,
        )
        outcome = evaluator.run()

        ghost = outcome.get("ghost")
        assert ghost is not None and not ghost.usable
        assert ghost.failure_reason
        assert outcome.get("passion") is not None and outcome.get("passion").usable


class TestComparison:
    """Requirement 6: training versus external, with honest denominators."""

    def test_every_external_corpus_is_compared(self, result: CrossDatasetResult) -> None:
        """One comparison per usable external corpus."""
        report = compare(result, bootstrap_samples=0)
        assert report.reference == "fitzpatrick17k"
        assert {item.dataset for item in report.comparisons} == {"passion", "dermacon_in"}

    def test_drops_are_reported_for_the_required_metrics(self, result: CrossDatasetResult) -> None:
        """Accuracy, macro F1, worst-group accuracy and ABROCA all compared."""
        report = compare(result, bootstrap_samples=0)
        comparison = report.get("passion")
        assert comparison is not None
        assert "accuracy" in comparison.overall
        assert "macro_f1" in comparison.overall
        assert "fitzpatrick_binned/worst_group_accuracy" in comparison.fairness
        assert "fitzpatrick_binned/abroca" in comparison.fairness

    def test_percentage_drop_has_the_expected_sign(self, result: CrossDatasetResult) -> None:
        """A lower external score yields a positive drop percentage."""
        report = compare(result, bootstrap_samples=0)
        for comparison in report.comparisons:
            delta = comparison.overall["accuracy"]
            if np.isfinite(delta.delta) and delta.delta < 0:
                assert delta.drop_percent is not None and delta.drop_percent > 0
            elif np.isfinite(delta.delta) and delta.delta > 0:
                assert delta.drop_percent is not None and delta.drop_percent < 0

    def test_label_space_mismatch_restricts_the_reference(self, result: CrossDatasetResult) -> None:
        """When an external corpus covers fewer classes, the reference is cut.

        Without this the "drop" would largely measure the difference in
        taxonomy rather than any property of the model.
        """
        reference = result.reference
        external = result.get("passion")
        assert reference is not None and external is not None

        # Force a mismatch by pretending the external corpus covers one class.
        external.covered_classes = (result.class_names[0],)
        report = compare(result, bootstrap_samples=0)
        comparison = report.get("passion")
        assert comparison is not None
        assert comparison.label_space_matched
        assert comparison.dropped_reference_rows > 0
        assert comparison.overall["accuracy"].label_space_matched

    def test_both_sides_are_reduced_to_the_shared_label_space(
        self, result: CrossDatasetResult
    ) -> None:
        """An external-only class is excluded from the delta, not charged to it.

        Restricting only the reference would let the external score include a
        class the baseline was never measured on, so the reference's absence
        would be counted as the model's failure.
        """
        reference = result.reference
        external = result.get("passion")
        assert reference is not None and external is not None

        names = list(result.class_names)
        # The reference lacks the last class; the external lacks the first.
        reference.covered_classes = tuple(names[:-1])
        external.covered_classes = tuple(names[1:])

        report = compare(result, bootstrap_samples=0)
        comparison = report.get("passion")
        assert comparison is not None
        assert comparison.shared_classes == tuple(names[1:-1])
        assert comparison.label_space_matched
        assert comparison.dropped_reference_rows > 0
        assert comparison.dropped_external_rows > 0

        delta = comparison.overall["accuracy"]
        # The delta is taken on the shared space; the raw external value is
        # still reported separately.
        assert delta.delta == pytest.approx(delta.matched_external - delta.matched_reference)

    def test_matching_leaves_aligned_label_spaces_alone(self, result: CrossDatasetResult) -> None:
        """No restriction is applied when the corpora already agree."""
        reference = result.reference
        external = result.get("dermacon_in")
        assert reference is not None and external is not None
        if set(external.covered_classes) == set(reference.covered_classes):
            report = compare(result, bootstrap_samples=0)
            comparison = report.get("dermacon_in")
            assert comparison is not None
            assert not comparison.label_space_matched
            assert comparison.dropped_reference_rows == 0

    def test_bootstrap_produces_intervals_on_the_difference(
        self, result: CrossDatasetResult
    ) -> None:
        """A drop is qualified by an interval, not quoted bare."""
        report = compare(result, bootstrap_samples=40)
        comparison = report.get("passion")
        assert comparison is not None
        delta = comparison.overall["accuracy"]
        assert delta.ci_lower is not None and delta.ci_upper is not None
        assert delta.ci_lower <= delta.ci_upper

    def test_disabling_the_bootstrap_omits_intervals(self, result: CrossDatasetResult) -> None:
        """``bootstrap_samples=0`` skips interval estimation."""
        report = compare(result, bootstrap_samples=0)
        comparison = report.get("passion")
        assert comparison is not None
        assert comparison.overall["accuracy"].ci_lower is None

    def test_comparison_is_reproducible(self, result: CrossDatasetResult) -> None:
        """The same result and seed give the same intervals."""
        first = compare(result, bootstrap_samples=30)
        second = compare(result, bootstrap_samples=30)
        left = first.get("passion").overall["accuracy"]
        right = second.get("passion").overall["accuracy"]
        assert left.ci_lower == pytest.approx(right.ci_lower)
        assert left.ci_upper == pytest.approx(right.ci_upper)

    def test_no_reference_yields_no_comparison(self, result: CrossDatasetResult) -> None:
        """Without a baseline nothing is compared, rather than a fake baseline.

        Promoting an external corpus to reference would silently change what
        every reported drop means.
        """
        result.evaluations = [item for item in result.evaluations if not item.is_reference]
        report = compare(result, bootstrap_samples=0)
        assert report.comparisons == []


class TestMasterTable:
    """Requirement 7: one master comparison table."""

    def test_has_a_row_per_dataset_and_the_required_columns(
        self, result: CrossDatasetResult
    ) -> None:
        """The table carries every column the milestone names."""
        table = master_table(result)
        assert len(table) == 3
        for column in (
            "dataset",
            "images",
            "accuracy",
            "macro_f1",
            "worst_group_accuracy",
            "equalized_odds_difference",
            "abroca",
        ):
            assert column in table.columns

    def test_reference_is_identified(self, result: CrossDatasetResult) -> None:
        """The training corpus is marked, since every drop is relative to it."""
        table = master_table(result)
        assert table.iloc[0]["role"] == "reference"
        assert set(table["role"]) == {"reference", "external"}

    def test_unreportable_scheme_gives_nan_not_zero(self, result: CrossDatasetResult) -> None:
        """A corpus that cannot report a scheme shows NaN, never 0.0.

        A zero would read as measured parity.
        """
        external = result.get("passion")
        assert external is not None
        external.plan.schemes = ()
        table = master_table(result)
        row = table[table["dataset"] == "passion"].iloc[0]
        assert np.isnan(row["worst_group_accuracy"])
        assert np.isnan(row["abroca"])


class TestExports:
    """Requirement 9 and 12: every artefact, in the specified directory."""

    def test_all_formats_are_written(self, result: CrossDatasetResult, tmp_path: Path) -> None:
        """CSV, JSON and Markdown from one call, all non-empty."""
        report = compare(result, bootstrap_samples=0)
        summary = summarise(result, report)
        written = write_cross_dataset_reports(
            result, report, summary, tmp_path / "baseline_cross_dataset"
        )
        names = {path.name for path in written}
        assert "master_comparison.csv" in names
        assert "metric_deltas.csv" in names
        assert "per_group_metrics.csv" in names
        assert "class_support.csv" in names
        assert "dataset_coverage.csv" in names
        assert "cross_dataset_results.json" in names
        assert "cross_dataset_report.md" in names
        assert "experiment_summary.md" in names
        assert all(path.stat().st_size > 0 for path in written)

    def test_predictions_are_exported_per_dataset(
        self, result: CrossDatasetResult, tmp_path: Path
    ) -> None:
        """Every number is re-derivable without re-running the model."""
        report = compare(result, bootstrap_samples=0)
        summary = summarise(result, report)
        output = tmp_path / "out"
        write_cross_dataset_reports(result, report, summary, output)
        for evaluation in result.usable:
            path = output / "predictions" / f"predictions_{evaluation.name}.csv"
            assert path.is_file()
            assert len(pd.read_csv(path)) == evaluation.num_images

    def test_json_round_trips(self, result: CrossDatasetResult, tmp_path: Path) -> None:
        """The JSON export parses back into the same headline numbers."""
        report = compare(result, bootstrap_samples=0)
        summary = summarise(result, report)
        output = tmp_path / "out"
        write_cross_dataset_reports(result, report, summary, output)

        payload = json.loads((output / "cross_dataset_results.json").read_text(encoding="utf-8"))
        assert [item["dataset"] for item in payload["result"]["datasets"]] == [
            "fitzpatrick17k",
            "passion",
            "dermacon_in",
        ]
        assert payload["result"]["checkpoint"]["sha256"]
        assert payload["summary"]["headline"]

    def test_figures_are_rendered_including_pdf(
        self, result: CrossDatasetResult, tmp_path: Path
    ) -> None:
        """Requirement 8 and the PDF export of requirement 9."""
        report = compare(result, bootstrap_samples=0)
        paths = render_cross_dataset_figures(result, report, tmp_path / "figures", dpi=72)
        names = {path.name for path in paths}

        assert "overall_comparison.png" in names
        assert "per_group_accuracy_fitzpatrick_binned.png" in names
        assert "worst_group_comparison_fitzpatrick_binned.png" in names
        assert "metric_heatmap_fitzpatrick_binned.png" in names
        assert "radar_profile.png" in names
        assert "fairness_comparison_fitzpatrick_binned.png" in names
        assert "accuracy_drop.png" in names
        assert "cross_dataset_figures.pdf" in names
        assert all(path.stat().st_size > 3_000 for path in paths)

    def test_figures_do_not_leak_matplotlib_state(
        self, result: CrossDatasetResult, tmp_path: Path
    ) -> None:
        """Rendering closes its figures rather than accumulating them."""
        import matplotlib.pyplot as plt

        report = compare(result, bootstrap_samples=0)
        before = len(plt.get_fignums())
        render_cross_dataset_figures(result, report, tmp_path / "figures", dpi=72)
        assert len(plt.get_fignums()) == before

    def test_markdown_leads_with_what_qualifies_the_numbers(
        self, result: CrossDatasetResult
    ) -> None:
        """The report states its scope before it states any comparison."""
        report = compare(result, bootstrap_samples=0)
        text = render_markdown(result, report, summarise(result, report))
        assert text.startswith("# Cross-dataset baseline")
        assert "What qualifies these numbers" in text
        assert text.index("What qualifies these numbers") < text.index("Master comparison")
        assert "Checkpoint" in text
        assert "Class support" in text

    def test_tables_cover_every_dataset(self, result: CrossDatasetResult) -> None:
        """The supporting tables describe each corpus that entered the protocol."""
        assert len(dataset_table(result)) == 3
        assert set(class_support_table(result)["dataset"]) == {
            "fitzpatrick17k",
            "passion",
            "dermacon_in",
        }
        assert not group_table(result).empty
        assert not comparison_table(compare(result, bootstrap_samples=0)).empty

    def test_wandb_payload_is_flat_and_finite(self, result: CrossDatasetResult) -> None:
        """Requirement 11: everything reaches the tracker as scalars."""
        payload = wandb_payload(result, compare(result, bootstrap_samples=0))
        assert payload
        assert all(isinstance(value, float) for value in payload.values())
        assert all(np.isfinite(value) for value in payload.values())
        assert "cross_dataset/passion/accuracy" in payload


class TestSummary:
    """Requirement 10: an automatic experiment summary."""

    def test_summary_names_the_best_dataset_and_the_worst_drop(
        self, result: CrossDatasetResult
    ) -> None:
        """The narrative is derived from the numbers it reports."""
        report = compare(result, bootstrap_samples=0)
        summary = summarise(result, report)
        assert summary.headline
        assert summary.findings
        assert summary.facts["best_dataset"] in {
            "fitzpatrick17k",
            "passion",
            "dermacon_in",
        }
        assert "baseline against which fairness-aware methods" in summary.text

    def test_summary_reports_the_direction_the_data_shows(self, result: CrossDatasetResult) -> None:
        """It does not claim a decrease that did not happen.

        A summary that always tells the expected story reads as evidence while
        being independent of the data, which is worse than no summary.
        """
        report = compare(result, bootstrap_samples=0)
        summary = summarise(result, report)
        deltas = summary.facts.get("delta_by_dataset", {})
        fell = [name for name, value in deltas.items() if value < 0]

        if len(fell) == len(deltas) and deltas:
            assert "decreased on every external dataset" in summary.text
        elif not fell:
            assert "did not decrease on any external dataset" in summary.text
        else:
            assert "did not decrease on" in summary.text

    def test_summary_never_asserts_a_fall_that_did_not_happen(
        self, result: CrossDatasetResult
    ) -> None:
        """A degradation is only claimed when the value actually fell.

        The worst comparison is the *minimum* delta, which stays defined even
        when every corpus improved. Narrating it as a fall regardless of sign
        would report a decline on a corpus that scored higher than the
        reference.
        """
        report = compare(result, bootstrap_samples=0)
        summary = summarise(result, report)
        largest = summary.facts.get("largest_degradation")
        if largest is None:
            pytest.skip("no comparable external corpus")

        if largest["is_degradation"]:
            assert "largest degradation occurred" in summary.text
            assert largest["delta"] < 0
        else:
            assert "largest degradation occurred" not in summary.text
            assert "No external corpus scored below the reference" in summary.text

    def test_summary_flags_a_thin_or_absent_corpus(self, result: CrossDatasetResult) -> None:
        """A corpus that failed is named in the caveats, not omitted silently."""
        external = result.get("passion")
        assert external is not None
        external.failed = True
        external.failure_reason = "images unavailable"

        report = compare(result, bootstrap_samples=0)
        summary = summarise(result, report)
        assert any("passion" in caveat for caveat in summary.caveats)

    def test_summary_warns_when_intervals_are_absent(self, result: CrossDatasetResult) -> None:
        """Without a bootstrap, no difference can be called established."""
        summary = summarise(result, compare(result, bootstrap_samples=0))
        assert any("bootstrap disabled" in caveat for caveat in summary.caveats)


class TestReproducibility:
    """Reproducibility: the validation requirement that reports be re-derivable."""

    def test_two_runs_of_the_same_checkpoint_agree(
        self, cross_dataset_setup: Dict[str, Any]
    ) -> None:
        """Scoring twice produces identical metrics.

        Evaluation is deterministic: no augmentation, no sampler, no dropout.
        A difference here would mean something stateful leaked into inference.
        """
        first = _run(cross_dataset_setup)
        second = _run(cross_dataset_setup)

        for left, right in zip(first.evaluations, second.evaluations):
            assert left.name == right.name
            assert left.num_images == right.num_images
            for metric in ("accuracy", "macro_f1", "mcc"):
                assert left.metric(metric) == pytest.approx(right.metric(metric))

    def test_predictions_are_identical_between_runs(
        self, cross_dataset_setup: Dict[str, Any]
    ) -> None:
        """The per-sample output is reproducible, not merely the aggregate."""
        first = _run(cross_dataset_setup)
        second = _run(cross_dataset_setup)

        left = first.get("passion").predictions.sort_values("image_id").reset_index(drop=True)
        right = second.get("passion").predictions.sort_values("image_id").reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)

    def test_checkpoint_digest_ties_results_to_weights(self, result: CrossDatasetResult) -> None:
        """The report records which weights produced it."""
        assert result.checkpoint is not None
        assert result.checkpoint.sha256
        assert result.checkpoint.path.is_file()
