"""Tests for statistics, report export, figures and the orchestrating data module."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from skin_fairness.config.schema import DataReportConfig
from skin_fairness.data import SkinDataModule
from skin_fairness.data.columns import GROUP, LABEL, SPLIT
from skin_fairness.data.datamodule import DataModuleError
from skin_fairness.data.reports import DatasetReport, ReportError, write_reports
from skin_fairness.data.statistics import compute_statistics
from skin_fairness.data.validation import DatasetValidationError
from skin_fairness.data.visualization import (
    plot_cell_heatmap,
    plot_class_distribution,
    plot_group_distribution,
    plot_sample_grid,
    render_figures,
)
from skin_fairness.enums import ReportFormat, SplitName

from .conftest import make_config

CLASSES = ("benign", "malignant", "non-neoplastic")
GROUPS = ("light", "medium", "dark")

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _frame(counts) -> pd.DataFrame:
    rows = []
    for (label, group), count in counts.items():
        rows.extend([{LABEL: label, GROUP: group}] * count)
    frame = pd.DataFrame(rows)
    frame[SPLIT] = ["train"] * (len(frame) // 2) + ["val"] * (len(frame) - len(frame) // 2)
    return frame


def test_counts_include_every_category_even_when_empty() -> None:
    stats = compute_statistics(_frame({(0, 0): 5}), CLASSES, GROUPS, dataset="t")
    assert set(stats.class_distribution.counts) == set(CLASSES)
    assert stats.class_distribution.counts["malignant"] == 0
    assert set(stats.group_distribution.counts) == set(GROUPS)


def test_a_uniform_distribution_has_maximal_entropy_and_unit_imbalance() -> None:
    stats = compute_statistics(
        _frame({(0, 0): 10, (1, 0): 10, (2, 0): 10}), CLASSES, GROUPS, dataset="t"
    )
    assert stats.class_distribution.imbalance_ratio == pytest.approx(1.0)
    assert stats.class_distribution.normalised_entropy == pytest.approx(1.0)
    assert stats.class_distribution.effective_categories == pytest.approx(3.0)


def test_a_skewed_distribution_reports_the_ratio_and_extremes() -> None:
    stats = compute_statistics(
        _frame({(0, 0): 100, (1, 0): 10, (2, 0): 1}), CLASSES, GROUPS, dataset="t"
    )
    assert stats.class_distribution.imbalance_ratio == pytest.approx(100.0)
    assert stats.class_distribution.largest == "benign"
    assert stats.class_distribution.smallest == "non-neoplastic"
    assert stats.class_distribution.normalised_entropy < 0.6
    assert stats.class_distribution.gini > 0.4


def test_empty_cells_are_enumerated() -> None:
    stats = compute_statistics(_frame({(0, 0): 5, (1, 1): 5}), CLASSES, GROUPS, dataset="t")
    assert "malignant | light" in stats.empty_cells
    assert len(stats.empty_cells) == 3 * 3 - 2


def test_retention_rate_reflects_the_dropped_rows() -> None:
    stats = compute_statistics(
        _frame({(0, 0): 80}),
        CLASSES,
        GROUPS,
        dataset="t",
        num_rows_raw=100,
        num_dropped_unmapped_label=15,
        num_dropped_duplicate=5,
    )
    assert stats.retention_rate == pytest.approx(0.8)
    assert stats.num_dropped_unmapped_label == 15


def test_degenerate_input_produces_zeroed_measures() -> None:
    stats = compute_statistics(pd.DataFrame({LABEL: [], GROUP: []}), CLASSES, GROUPS, dataset="t")
    assert stats.class_distribution.total == 0
    assert stats.class_distribution.imbalance_ratio == 0.0
    assert stats.class_distribution.largest is None


def test_split_breakdowns_and_drift_are_computed(prepared_frame) -> None:
    stats = prepared_frame.statistics
    assert set(stats.split_counts) == {"train", "val", "test"}
    assert sum(stats.split_counts.values()) == stats.num_rows_usable
    assert stats.stratification_drift
    # The shared fixture is only 60 rows across 9 strata, so val and test hold
    # about one row per cell and integer rounding dominates. Tight stratification
    # bounds are asserted at n=300 in test_hashing_and_splitting.py; this checks
    # the drift is computed for every class and group and stays bounded.
    assert set(stats.stratification_drift) == {
        f"{kind}:{name}"
        for kind, names in (("class", CLASSES), ("group", GROUPS))
        for name in names
    }
    assert max(stats.stratification_drift.values()) < 0.25


def test_every_tabular_view_is_well_formed(prepared_frame) -> None:
    stats = prepared_frame.statistics
    assert len(stats.class_frame()) == len(CLASSES)
    assert len(stats.group_frame()) == len(GROUPS)
    assert len(stats.cell_frame()) == len(CLASSES) * len(GROUPS)
    assert list(stats.split_frame()["split"]) == ["train", "val", "test"]
    assert set(stats.summary_frame().columns) == {"statistic", "value"}


def test_statistics_serialise_to_json(prepared_frame) -> None:
    payload = prepared_frame.statistics.to_dict()
    json.dumps(payload)
    assert payload["counts"]["rows_usable"] == prepared_frame.statistics.num_rows_usable


def test_skin_tone_counts_survive_binned_grouping(prepared_frame) -> None:
    assert prepared_frame.statistics.skin_tone_counts
    assert all(k.startswith("fitzpatrick_") for k in prepared_frame.statistics.skin_tone_counts)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def _report(prepared) -> DatasetReport:
    return DatasetReport(
        dataset=prepared.name,
        statistics=prepared.statistics,
        validation=prepared.validation,
        duplicates=prepared.duplicates,
        harmonisation=prepared.harmonisation,
        split=prepared.split,
        split_frame=pd.DataFrame({"image_id": prepared.frame["image_id"]}),
        duplicate_frame=prepared.duplicates.to_frame(prepared.frame),
        extra={"experiment": "test"},
    )


def test_all_three_formats_are_written(prepared_frame, tmp_path: Path) -> None:
    written = write_reports(_report(prepared_frame), DataReportConfig(), tmp_path / "reports")
    names = {path.name for path in written}
    assert "report.json" in names and "report.md" in names
    assert "class_distribution.csv" in names and "class_by_skin_tone.csv" in names
    assert all(path.stat().st_size > 0 for path in written)


def test_only_the_requested_formats_are_written(prepared_frame, tmp_path: Path) -> None:
    config = DataReportConfig(formats=[ReportFormat.JSON], figures=False)
    written = write_reports(_report(prepared_frame), config, tmp_path / "r")
    assert [path.name for path in written] == ["report.json"]


def test_disabling_reports_writes_nothing(prepared_frame, tmp_path: Path) -> None:
    config = DataReportConfig(enabled=False)
    assert write_reports(_report(prepared_frame), config, tmp_path / "r") == []


def test_the_json_report_round_trips(prepared_frame, tmp_path: Path) -> None:
    write_reports(_report(prepared_frame), DataReportConfig(), tmp_path / "r")
    payload = json.loads((tmp_path / "r" / "report.json").read_text(encoding="utf-8"))
    assert payload["dataset"] == prepared_frame.name
    assert "statistics" in payload and "validation" in payload and "duplicates" in payload


def test_the_markdown_report_states_the_qualifying_numbers(prepared_frame, tmp_path: Path) -> None:
    write_reports(_report(prepared_frame), DataReportConfig(), tmp_path / "r")
    text = (tmp_path / "r" / "report.md").read_text(encoding="utf-8")
    assert "# Dataset report" in text
    assert "source row(s) are usable" in text
    assert "Diagnosis distribution" in text
    assert "Skin-tone distribution" in text
    assert "Joint class x skin-tone grid" in text
    assert "Imbalance ratio" in text


def test_an_unwritable_destination_is_reported(prepared_frame, tmp_path: Path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ReportError, match="could not create report directory"):
        write_reports(_report(prepared_frame), DataReportConfig(), blocker / "sub")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def test_each_chart_renders(prepared_frame) -> None:
    config = DataReportConfig(figure_dpi=72)
    stats = prepared_frame.statistics
    for figure in (
        plot_class_distribution(stats, config),
        plot_group_distribution(stats, config),
        plot_cell_heatmap(stats, config),
    ):
        assert figure.get_axes()


def test_the_sample_grids_render_from_real_files(prepared_frame) -> None:
    config = DataReportConfig(samples_per_class=2, figure_dpi=72)
    per_class = plot_sample_grid(prepared_frame.frame, CLASSES, GROUPS, config, seed=1)
    joint = plot_sample_grid(prepared_frame.frame, CLASSES, GROUPS, config, by_group=True, seed=1)
    assert per_class is not None and joint is not None


def test_the_sample_grid_degrades_gracefully_without_pixels(prepared_frame, tmp_path: Path) -> None:
    frame = prepared_frame.frame.copy()
    frame["image_path"] = str(tmp_path / "absent.jpg")
    assert plot_sample_grid(frame, CLASSES, GROUPS, DataReportConfig(samples_per_class=1)) is None


def test_render_figures_writes_every_file(prepared_frame, tmp_path: Path) -> None:
    config = DataReportConfig(figure_dpi=72, samples_per_class=2)
    written = render_figures(prepared_frame.statistics, prepared_frame.frame, config, tmp_path)
    names = {path.name for path in written}
    assert "class_distribution.png" in names
    assert "skin_tone_distribution.png" in names
    assert "class_by_skin_tone_heatmap.png" in names
    assert "samples_per_class_and_skin_tone.png" in names
    assert all(path.stat().st_size > 1000 for path in written)


def test_disabling_figures_writes_nothing(prepared_frame, tmp_path: Path) -> None:
    config = DataReportConfig(figures=False)
    assert render_figures(prepared_frame.statistics, prepared_frame.frame, config, tmp_path) == []


def test_a_long_class_vocabulary_is_truncated_on_the_chart() -> None:
    classes = tuple(f"class_{index}" for index in range(40))
    frame = pd.DataFrame({LABEL: list(range(40)), GROUP: [0] * 40})
    stats = compute_statistics(frame, classes, GROUPS, dataset="t")
    figure = plot_class_distribution(stats, DataReportConfig(max_categories_in_figures=10))
    assert len(figure.get_axes()[0].patches) == 10


# ---------------------------------------------------------------------------
# SkinDataModule
# ---------------------------------------------------------------------------


def test_preparation_produces_a_usable_split_table(config) -> None:
    module = SkinDataModule(config)
    prepared = module.prepare(write_reports_to_disk=False)

    assert SPLIT in prepared.frame.columns
    assert set(prepared.frame[SPLIT]) == {"train", "val", "test"}
    assert (prepared.frame[LABEL] >= 0).all()
    assert (prepared.frame[GROUP] >= 0).all()


def test_preparation_is_reproducible(config) -> None:
    first = SkinDataModule(config).prepare(write_reports_to_disk=False)
    second = SkinDataModule(config).prepare(write_reports_to_disk=False)
    assert first.frame[["image_id", SPLIT]].equals(second.frame[["image_id", SPLIT]])


def test_reports_and_figures_land_in_the_configured_directory(tmp_path: Path, corpus) -> None:
    config = make_config(
        tmp_path / "project", corpus, reports={"enabled": True, "figures": True, "figure_dpi": 72}
    )
    module = SkinDataModule(config)
    module.prepare()

    directory = module.report_dir("fitzpatrick17k")
    assert directory.is_dir()
    assert directory.parent.name == "dataset_reports"
    names = {path.name for path in directory.iterdir()}
    assert {"report.json", "report.md", "summary.csv"} <= names
    assert any(name.endswith(".png") for name in names)


def test_split_file_is_written_and_replayable(tmp_path: Path, corpus) -> None:
    config = make_config(tmp_path / "project", corpus)
    module = SkinDataModule(config)
    first = module.prepare(write_reports_to_disk=False)

    split_path = module.resolver.cache_root / "splits" / "test.json"
    assert split_path.is_file()

    replay_config = make_config(
        tmp_path / "project",
        corpus,
        split={"strategy": "predefined", "split_file": "splits/test.json"},
    )
    second = SkinDataModule(replay_config).prepare(write_reports_to_disk=False)
    assert first.frame[["image_id", SPLIT]].equals(second.frame[["image_id", SPLIT]])


def test_unusable_rows_are_counted_then_removed(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=30, unmapped_labels=4, unknown_tones=3)
    config = make_config(tmp_path / "project", corpus)
    prepared = SkinDataModule(config).prepare(write_reports_to_disk=False)

    assert prepared.dropped_unmapped_label == 4
    assert prepared.dropped_unknown_group == 3
    assert len(prepared.frame) == 30
    assert prepared.statistics.num_rows_raw == 37


def test_duplicates_are_removed_when_enabled(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=20, exact_duplicates=3)
    config = make_config(
        tmp_path / "project",
        corpus,
        duplicates={"enabled": True, "method": "md5", "max_distance": 0, "workers": 0},
    )
    prepared = SkinDataModule(config).prepare(write_reports_to_disk=False)
    assert prepared.duplicates.num_dropped == 3
    assert len(prepared.frame) == 20


def test_a_fatal_validation_finding_aborts_before_any_split(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, duplicate_ids=2)
    config = make_config(tmp_path / "project", corpus)
    with pytest.raises(DatasetValidationError, match="duplicate_image_ids"):
        SkinDataModule(config).prepare(write_reports_to_disk=False)


def test_validation_can_be_downgraded_for_inspection(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, duplicate_ids=2)
    config = make_config(tmp_path / "project", corpus)
    prepared = SkinDataModule(config).prepare(
        write_reports_to_disk=False, raise_on_validation_error=False
    )
    assert not prepared.validation.is_ok


def test_a_corpus_with_no_usable_rows_is_rejected(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=0, unmapped_labels=6)
    config = make_config(
        tmp_path / "project",
        corpus,
        validation={"min_samples_per_class": 0, "min_samples_per_group": 0},
    )
    with pytest.raises((DataModuleError, DatasetValidationError)):
        SkinDataModule(config).prepare(write_reports_to_disk=False)


def test_datasets_and_loaders_are_built_for_every_split(config) -> None:
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)

    loaders = module.dataloaders()
    assert set(loaders) == set(SplitName)
    for split, loader in loaders.items():
        batch = next(iter(loader))
        assert batch.images.shape[1:] == (3, 32, 32)
        assert batch.batch_size > 0
        assert split.value in ("train", "val", "test")


def test_datasets_are_cached_between_calls(config) -> None:
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)
    assert module.dataset(SplitName.TRAIN) is module.dataset(SplitName.TRAIN)


def test_accessing_data_before_preparation_is_rejected(config) -> None:
    module = SkinDataModule(config)
    with pytest.raises(DataModuleError, match="call prepare"):
        _ = module.prepared
    with pytest.raises(DataModuleError, match="call prepare"):
        module.dataset(SplitName.TRAIN)


def test_the_summary_reports_the_numbers_that_qualify_a_result(config) -> None:
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)
    summary = module.summary()

    assert summary["dataset"] == "fitzpatrick17k"
    assert summary["rows_usable"] > 0
    assert set(summary["split_counts"]) == {"train", "val", "test"}
    assert "group_imbalance_ratio" in summary
    assert "chromatic_augmentation" in summary
    json.dumps(summary, default=str)


def test_an_unregistered_dataset_name_is_rejected(tmp_path: Path, corpus) -> None:
    config = make_config(tmp_path / "project", corpus, dataset={"name": "not_a_corpus"})
    with pytest.raises(Exception, match="no dataset source is registered"):
        SkinDataModule(config).build_source()


def test_an_external_corpus_is_neither_split_nor_deduplicated(
    tmp_path: Path, corpus_factory
) -> None:
    from skin_fairness.config import build_dataclass
    from skin_fairness.config.schema import DataConfig

    from .conftest import data_tree

    corpus = corpus_factory(num_rows=20, exact_duplicates=2)
    base = make_config(tmp_path / "project", corpus)
    external = build_dataclass(
        DataConfig,
        data_tree(
            corpus,
            dataset={
                "name": "fitzpatrick17k",
                "root": corpus.root.name,
                "metadata_file": corpus.metadata_path.name,
                "image_dir": "images",
                "image_column": "md5hash",
                "role": "external",
            },
            duplicates={"enabled": True, "method": "md5", "max_distance": 0, "workers": 0},
        ),
    )
    prepared = SkinDataModule(base).prepare(dataset_config=external, write_reports_to_disk=False)
    assert prepared.split is None
    assert prepared.duplicates.enabled is False
    assert prepared.duplicates.num_dropped == 0
    assert SPLIT not in prepared.frame.columns
    assert len(prepared.subset(SplitName.TEST)) == len(prepared.frame)
