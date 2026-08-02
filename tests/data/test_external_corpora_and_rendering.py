"""Tests for the external corpora and the Markdown/CSV report renderers.

These exercise the paths that only appear for PASSION and DermaCon-IN - whose
value to the project is precisely that their distributions are skewed the other
way - and the report branches that fire when a preparation run has something
worth warning about.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skin_fairness.config import build_dataclass
from skin_fairness.config.schema import DataConfig, DataReportConfig
from skin_fairness.data.duplicates import DuplicateCluster, DuplicateReport
from skin_fairness.data.reports import DatasetReport, write_reports
from skin_fairness.data.sources import DermaConINSource, PassionSource
from skin_fairness.data.sources.base import HarmonisationReport
from skin_fairness.data.splitting import SplitResult
from skin_fairness.data.statistics import compute_statistics
from skin_fairness.data.validation import ValidationIssue, ValidationReport
from skin_fairness.enums import IssueSeverity, ReportFormat, SplitStrategy

CLASSES = ("benign", "malignant", "non-neoplastic")
GROUPS = ("light", "medium", "dark")


def _build_external(
    root: Path,
    name: str,
    *,
    image_column: str,
    label_column: str,
    tone_column: str,
    subject_column: str,
    rows: Sequence[Dict[str, Any]],
) -> Path:
    """Write a small external corpus to disk.

    Args:
        root: Parent directory.
        name: Corpus directory name.
        image_column: Column holding the image identifier.
        label_column: Column holding the raw diagnosis.
        tone_column: Column holding the Fitzpatrick type.
        subject_column: Column holding the patient identifier.
        rows: Row dictionaries, each supplying the four column values.

    Returns:
        The corpus directory.
    """
    directory = root / name
    (directory / "images").mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        image_id = f"{name}{index:04d}"
        Image.fromarray(
            np.random.default_rng(index).integers(0, 255, (32, 32, 3), dtype=np.uint8)
        ).save(directory / "images" / f"{image_id}.jpg")
        records.append(
            {
                image_column: image_id,
                label_column: row["label"],
                tone_column: row["tone"],
                subject_column: row["subject"],
            }
        )
    pd.DataFrame(records).to_csv(directory / "metadata.csv", index=False)
    return directory


def _external_config(directory: Path, name: str, **overrides: Any) -> DataConfig:
    """Build a data configuration for an external corpus.

    Args:
        directory: The corpus directory.
        name: Registry name.
        **overrides: Sections merged over the defaults.

    Returns:
        The validated configuration.
    """
    tree: Dict[str, Any] = {
        "dataset": {
            "name": name,
            "root": directory.name,
            "metadata_file": "metadata.csv",
            "image_dir": "images",
            "image_column": "image_id",
            "role": "external",
        },
        "label": {"label_column": "diagnosis"},
        "sensitive_attribute": {"column": "fitzpatrick_scale"},
        "split": {"strategy": "stratified"},
        "duplicates": {"enabled": False},
    }
    for key, value in overrides.items():
        tree[key] = {**tree.get(key, {}), **value} if isinstance(value, dict) else value
    return build_dataclass(DataConfig, tree)  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# PASSION
# ---------------------------------------------------------------------------


def test_passion_reports_its_class_concentration_and_absent_groups(tmp_path: Path) -> None:
    rows = [
        {"label": "eczema", "tone": 5 if index % 2 else 6, "subject": f"s{index // 3:03d}"}
        for index in range(24)
    ]
    rows.append({"label": "melanoma", "tone": 5, "subject": "s099"})

    directory = _build_external(
        tmp_path,
        "passion",
        image_column="image_id",
        label_column="conditions",
        tone_column="fitzpatrick",
        subject_column="subject_id",
        rows=rows,
    )
    config = _external_config(
        directory,
        "passion",
        dataset={
            "name": "passion",
            "root": directory.name,
            "metadata_file": "metadata.csv",
            "image_dir": "images",
            "image_column": "image_id",
            "role": "external",
            "subject_column": "subject_id",
            "label_mapping": {"eczema": "non-neoplastic", "melanoma": "malignant"},
        },
        label={"label_column": "conditions"},
        sensitive_attribute={"column": "fitzpatrick"},
    )

    frame, report = PassionSource(config, directory).load()
    joined = " ".join(report.notes)

    assert "targeted probe" in joined, "the class concentration must be stated"
    assert "no usable images for skin-tone group" in joined.lower()
    assert "Subject identifiers are available" in joined
    assert report.has_subject_ids is True
    assert len(frame) == 25


def test_passion_reports_when_nothing_maps(tmp_path: Path) -> None:
    rows = [{"label": "unmappable", "tone": 5, "subject": "s0"} for _ in range(4)]
    directory = _build_external(
        tmp_path,
        "passion",
        image_column="image_id",
        label_column="conditions",
        tone_column="fitzpatrick",
        subject_column="subject_id",
        rows=rows,
    )
    config = _external_config(
        directory,
        "passion",
        dataset={
            "name": "passion",
            "root": directory.name,
            "metadata_file": "metadata.csv",
            "image_dir": "images",
            "image_column": "image_id",
            "role": "external",
        },
        label={"label_column": "conditions"},
        sensitive_attribute={"column": "fitzpatrick"},
    )

    _, report = PassionSource(config, directory).load()
    joined = " ".join(report.notes)
    assert "No row maps to both" in joined
    assert "configs/data/passion.yaml" in joined


# ---------------------------------------------------------------------------
# DermaCon-IN
# ---------------------------------------------------------------------------


def test_dermacon_reports_mapping_coverage_and_tone_range(tmp_path: Path) -> None:
    rows = [
        {
            "label": "seborrheic keratosis" if index % 3 else "unlisted condition",
            "tone": [3, 4, 5][index % 3],
            "subject": f"p{index // 2:03d}",
        }
        for index in range(30)
    ]
    directory = _build_external(
        tmp_path,
        "dermacon_in",
        image_column="image_id",
        label_column="diagnosis",
        tone_column="fitzpatrick_scale",
        subject_column="patient_id",
        rows=rows,
    )
    config = _external_config(
        directory,
        "dermacon_in",
        dataset={
            "name": "dermacon_in",
            "root": directory.name,
            "metadata_file": "metadata.csv",
            "image_dir": "images",
            "image_column": "image_id",
            "role": "external",
            "subject_column": "patient_id",
            "label_mapping": {"seborrheic keratosis": "benign"},
        },
    )

    _, report = DermaConINSource(config, directory).load()
    joined = " ".join(report.notes)

    assert "does not cover" in joined, "unmapped diagnoses must be quantified"
    assert "never guessed" in joined
    assert "Usable images per skin-tone group" in joined
    assert "leakage-safe grouped splitting is possible" in joined
    assert report.unmapped_labels == {"unlisted condition": 10}


def test_dermacon_notes_are_empty_for_an_empty_table(tmp_path: Path) -> None:
    directory = _build_external(
        tmp_path,
        "dermacon_in",
        image_column="image_id",
        label_column="diagnosis",
        tone_column="fitzpatrick_scale",
        subject_column="patient_id",
        rows=[{"label": "x", "tone": 3, "subject": "p0"}],
    )
    config = _external_config(directory, "dermacon_in")
    source = DermaConINSource(config, directory)
    assert source.notes(pd.DataFrame()) == []


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------


def _rich_report() -> DatasetReport:
    """Build a report exercising every conditional branch of the renderer.

    Returns:
        A report with a split, singleton strata, duplicates, conflicting
        clusters, unmapped labels, missing values and corpus notes.
    """
    frame = pd.DataFrame(
        {
            "label": [0] * 40 + [1] * 20 + [2] * 4,
            "group": ([0] * 30 + [1] * 10 + [2] * 20 + [0] * 4),
            "split": ["train"] * 45 + ["val"] * 10 + ["test"] * 9,
            "skin_tone": [1] * 30 + [3] * 10 + [5] * 20 + [2] * 4,
            "subject_id": [f"p{index // 2}" for index in range(64)],
        }
    )
    statistics = compute_statistics(
        frame,
        CLASSES,
        GROUPS,
        dataset="synthetic",
        num_rows_raw=100,
        num_dropped_unmapped_label=20,
        num_dropped_unknown_group=10,
        num_dropped_duplicate=6,
        missing_values={"diagnosis": 3, "fitzpatrick_scale": 0},
    )

    validation = ValidationReport(
        dataset="synthetic",
        total_rows=100,
        usable_rows=64,
        issues=[
            ValidationIssue(
                code="unknown_labels",
                severity=IssueSeverity.WARNING,
                message="20 row(s) unmapped",
                count=20,
                examples=["psoriasis"],
            ),
            ValidationIssue(
                code="low_support_cells",
                severity=IssueSeverity.WARNING,
                message="sparse cells",
                count=2,
            ),
        ],
    )

    duplicates = DuplicateReport(
        dataset="synthetic",
        enabled=True,
        method="phash",
        max_distance=5,
        action="keep_first",
        total_images=70,
        hashed_images=68,
        clusters=[
            DuplicateCluster(
                cluster_id=0,
                members=[0, 1],
                representative=0,
                distances={0: 0, 1: 2},
                labels=["benign", "malignant"],
                groups=["light"],
            )
        ],
        dropped_indices=[1],
        unhashable={5: "OSError: truncated"},
    )

    harmonisation = HarmonisationReport(
        dataset="synthetic",
        metadata_path="/data/synthetic/metadata.csv",
        source_columns=["image_id", "diagnosis", "fitzpatrick_scale"],
        total_rows=100,
        missing_values={"diagnosis": 3},
        unmapped_labels={"psoriasis": 20},
        missing_labels=3,
        unmapped_skin_tones={"unknown": 10},
        missing_skin_tones=10,
        has_subject_ids=True,
        notes=["A corpus caveat worth stating."],
    )

    split = SplitResult(
        assignments=frame["split"],
        strategy=SplitStrategy.STRATIFIED_GROUP,
        seed=42,
        num_strata=9,
        singleton_strata={"2 | 0": 1},
        group_column="subject_id",
        counts={"train": 45, "val": 10, "test": 9},
    )

    return DatasetReport(
        dataset="synthetic",
        statistics=statistics,
        validation=validation,
        duplicates=duplicates,
        harmonisation=harmonisation,
        split=split,
        split_frame=pd.DataFrame({"image_id": [f"i{n}" for n in range(64)]}),
        duplicate_frame=duplicates.to_frame(
            pd.DataFrame(
                {
                    "image_id": ["a", "b"],
                    "image_path": ["/a.jpg", "/b.jpg"],
                    "label_name": ["benign", "malignant"],
                    "group_name": ["light", "light"],
                }
            )
        ),
        extra={"experiment": "demo", "albumentations_version": "2.0.8"},
    )


def test_the_markdown_report_covers_every_section(tmp_path: Path) -> None:
    write_reports(_rich_report(), DataReportConfig(figures=False), tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")

    for heading in (
        "## 1. Headline",
        "## 2. Validation",
        "## 3. Diagnosis distribution",
        "## 4. Skin-tone distribution",
        "## 5. Joint class x skin-tone grid",
        "## 6. Splits",
        "## 7. Duplicates",
        "## 8. Source metadata",
        "## 9. Corpus notes",
        "## 10. Run context",
    ):
        assert heading in text, f"missing section {heading}"


def test_the_markdown_report_surfaces_the_things_that_qualify_a_result(
    tmp_path: Path,
) -> None:
    write_reports(_rich_report(), DataReportConfig(figures=False), tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")

    assert "64 of 100 source row(s) are usable (64.0%)" in text
    assert "cell(s) are empty" in text
    assert "too small to appear in every split" in text
    assert "Conflicting clusters" in text
    assert "Unmapped diagnoses" in text
    assert "Missing values per source column" in text
    assert "Per Fitzpatrick type (ungrouped)" in text
    assert "Largest stratification drift" in text
    assert "A corpus caveat worth stating." in text


def test_the_markdown_report_states_when_deduplication_was_off(tmp_path: Path) -> None:
    report = _rich_report()
    disabled = DatasetReport(
        dataset=report.dataset,
        statistics=report.statistics,
        validation=report.validation,
        duplicates=DuplicateReport(
            dataset="synthetic",
            enabled=False,
            method="phash",
            max_distance=5,
            action="keep_first",
            total_images=70,
            hashed_images=0,
        ),
        harmonisation=report.harmonisation,
    )
    write_reports(disabled, DataReportConfig(figures=False), tmp_path)
    assert "Duplicate detection was disabled." in (tmp_path / "report.md").read_text(
        encoding="utf-8"
    )


def test_long_tables_are_truncated_with_a_notice(tmp_path: Path) -> None:
    classes = tuple(f"class_{index:03d}" for index in range(80))
    frame = pd.DataFrame({"label": list(range(80)), "group": [0] * 80})
    statistics = compute_statistics(frame, classes, GROUPS, dataset="wide")
    report = DatasetReport(
        dataset="wide",
        statistics=statistics,
        validation=ValidationReport(dataset="wide", total_rows=80, usable_rows=80),
        duplicates=DuplicateReport(
            dataset="wide",
            enabled=False,
            method="phash",
            max_distance=0,
            action="keep_first",
            total_images=80,
            hashed_images=0,
        ),
        harmonisation=HarmonisationReport(
            dataset="wide", metadata_path="x", source_columns=["a"], total_rows=80
        ),
    )
    write_reports(report, DataReportConfig(figures=False), tmp_path)
    assert "further row(s) omitted" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_an_empty_validation_table_renders_as_no_rows(tmp_path: Path) -> None:
    report = _rich_report()
    clean = DatasetReport(
        dataset=report.dataset,
        statistics=report.statistics,
        validation=ValidationReport(dataset="synthetic", total_rows=64, usable_rows=64),
        duplicates=report.duplicates,
        harmonisation=report.harmonisation,
    )
    write_reports(clean, DataReportConfig(figures=False), tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "_(no rows)_" in text
    assert "**PASSED**" in text


def test_the_csv_export_includes_every_table(tmp_path: Path) -> None:
    written = write_reports(
        _rich_report(), DataReportConfig(formats=[ReportFormat.CSV], figures=False), tmp_path
    )
    names = {path.name for path in written}
    assert {
        "summary.csv",
        "class_distribution.csv",
        "skin_tone_distribution.csv",
        "class_by_skin_tone.csv",
        "split_sizes.csv",
        "validation_issues.csv",
        "split_assignments.csv",
        "duplicates.csv",
        "missing_values.csv",
    } == names

    cells = pd.read_csv(tmp_path / "class_by_skin_tone.csv")
    assert len(cells) == len(CLASSES) * len(GROUPS)
    assert {"class", "group", "count", "share", "train_count"} <= set(cells.columns)


def test_report_serialisation_is_json_safe(tmp_path: Path) -> None:
    import json

    write_reports(
        _rich_report(), DataReportConfig(formats=[ReportFormat.JSON], figures=False), tmp_path
    )
    payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert payload["split"]["strategy"] == "stratified_group"
    assert payload["duplicates"]["num_conflicting_clusters"] == 1
    assert payload["context"]["experiment"] == "demo"


@pytest.mark.parametrize("cluster_size", [2, 5])
def test_duplicate_clusters_expose_their_conflicts(cluster_size: int) -> None:
    cluster = DuplicateCluster(
        cluster_id=0,
        members=list(range(cluster_size)),
        representative=0,
        labels=["benign"],
        groups=["light", "dark"],
    )
    assert cluster.size == cluster_size
    assert cluster.spans_multiple_groups is True
    assert cluster.spans_multiple_labels is False
