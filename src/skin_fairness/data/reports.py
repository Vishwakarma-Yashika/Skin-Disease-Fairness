"""Dataset report export in CSV, JSON and Markdown.

All three formats describe the same content and serve different readers:

* **CSV** - one table per artefact, for spreadsheet inspection and re-plotting.
* **JSON** - the complete nested structure, for programmatic consumption and for
  diffing two preparation runs.
* **Markdown** - a narrative summary suitable for a thesis appendix or a pull
  request, leading with the numbers that qualify every later fairness claim:
  how many images survived, how skewed the skin-tone distribution is, and which
  (class, skin-tone) cells are too sparse to support a reliable metric.

Reports are written to ``<output_root>/<data.reports.dirname>/<dataset>/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from skin_fairness.config.schema import DataReportConfig
from skin_fairness.data.duplicates import DuplicateReport
from skin_fairness.data.provenance import DatasetProvenance
from skin_fairness.data.sources.base import HarmonisationReport
from skin_fairness.data.splitting import SplitResult
from skin_fairness.data.statistics import DatasetStatistics
from skin_fairness.data.validation import ValidationReport
from skin_fairness.enums import ReportFormat
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = ["ReportError", "DatasetReport", "write_reports"]

_LOGGER = get_logger(__name__)


class ReportError(SkinFairnessError):
    """Raised when a dataset report cannot be written."""


@dataclass(frozen=True)
class DatasetReport:
    """Every artefact produced by one dataset preparation run.

    Attributes:
        dataset: Registry name of the corpus.
        statistics: Computed dataset statistics.
        validation: Data-quality findings.
        duplicates: Duplicate-detection outcome.
        harmonisation: Record of how the source metadata was reduced.
        split: Split outcome, absent for an external evaluation corpus that is
            scored whole.
        provenance: Dataset identity and content checksums.
        provenance_drift: Identity fields that changed since the manifest was
            written, if any.
        split_frame: Per-image split assignment table.
        duplicate_frame: Per-image duplicate cluster table.
        extra: Additional key/value context, such as the resolved paths and the
            Albumentations version the pipelines were built against.
    """

    dataset: str
    statistics: DatasetStatistics
    validation: ValidationReport
    duplicates: DuplicateReport
    harmonisation: HarmonisationReport
    split: Optional[SplitResult] = None
    provenance: Optional[DatasetProvenance] = None
    provenance_drift: List[str] = field(default_factory=list)
    split_frame: Optional[pd.DataFrame] = None
    duplicate_frame: Optional[pd.DataFrame] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the whole report.

        Returns:
            A JSON-serialisable dictionary combining every artefact. Provenance
            comes first: it identifies which copy of the data every other number
            in the file describes.
        """
        return {
            "dataset": self.dataset,
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
            "provenance_drift": list(self.provenance_drift),
            "statistics": self.statistics.to_dict(),
            "validation": self.validation.to_dict(),
            "duplicates": self.duplicates.to_dict(),
            "harmonisation": self.harmonisation.to_dict(),
            "split": self.split.to_dict() if self.split is not None else None,
            "context": dict(self.extra),
        }


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _table(frame: pd.DataFrame, max_rows: int = 60) -> List[str]:
    """Render a DataFrame as a Markdown table.

    Args:
        frame: The table to render.
        max_rows: Largest number of rows to include before truncating.

    Returns:
        Markdown lines. A truncation notice is appended when rows are omitted,
        so a reader is never left to assume the table is complete.
    """
    if frame.empty:
        return ["_(no rows)_", ""]

    shown = frame.head(max_rows)
    header = "| " + " | ".join(str(column) for column in shown.columns) + " |"
    divider = "| " + " | ".join("---" for _ in shown.columns) + " |"
    lines = [header, divider]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(str(value) for value in row.tolist()) + " |")
    if len(frame) > max_rows:
        lines.append("")
        lines.append(f"_{len(frame) - max_rows} further row(s) omitted; see the CSV export._")
    lines.append("")
    return lines


def _render_markdown(report: DatasetReport) -> str:
    """Render the full report as Markdown.

    Args:
        report: The report to render.

    Returns:
        The Markdown document.
    """
    stats = report.statistics
    lines: List[str] = [
        f"# Dataset report: {report.dataset}",
        "",
        "Generated by the Milestone 2 data layer of the skin-tone fairness project.",
        "",
        "## 0. Provenance",
        "",
    ]
    if report.provenance is None:
        lines.extend(
            [
                "_Provenance recording is disabled (`data.provenance.enabled: false`), so this "
                "report does not identify which copy of the dataset it describes and the results "
                "below are not reproducible from it alone._",
                "",
            ]
        )
    else:
        lines.extend(report.provenance.summary_lines())
        lines.append("")
        if report.provenance_drift:
            lines.extend(
                [
                    "> **The dataset has changed since it was last recorded.**",
                    ">",
                    *[f"> - {item}" for item in report.provenance_drift],
                    ">",
                    "> Results computed on this copy are not comparable with the earlier run.",
                    "",
                ]
            )

    lines.extend(["## 1. Headline", ""])
    lines.extend(_table(stats.summary_frame()))

    retention = stats.retention_rate
    lines.extend(
        [
            f"**{stats.num_rows_usable:,} of {stats.num_rows_raw:,} source row(s) are usable "
            f"({retention:.1%}).** Every fairness metric is computed on this number, not on the "
            "headline dataset size.",
            "",
            "## 2. Validation",
            "",
            f"Status: **{'PASSED' if report.validation.is_ok else 'FAILED'}** - "
            f"{len(report.validation.errors)} error(s), "
            f"{len(report.validation.warnings)} warning(s).",
            "",
        ]
    )
    lines.extend(_table(report.validation.to_frame()))

    lines.extend(["## 3. Diagnosis distribution", ""])
    lines.extend(_table(stats.class_frame()))
    summary = stats.class_distribution
    lines.extend(
        [
            f"Imbalance ratio **{summary.imbalance_ratio:.2f}x** "
            f"(largest `{summary.largest}`, smallest `{summary.smallest}`); "
            f"normalised entropy {summary.normalised_entropy:.3f}; "
            f"effective classes {summary.effective_categories:.2f} of "
            f"{summary.num_categories}.",
            "",
            "## 4. Skin-tone distribution",
            "",
        ]
    )
    lines.extend(_table(stats.group_frame()))
    group_summary = stats.group_distribution
    lines.extend(
        [
            f"Imbalance ratio **{group_summary.imbalance_ratio:.2f}x** "
            f"(largest `{group_summary.largest}`, smallest `{group_summary.smallest}`); "
            f"normalised entropy {group_summary.normalised_entropy:.3f}.",
            "",
        ]
    )
    if stats.skin_tone_counts:
        lines.extend(
            [
                "Per Fitzpatrick type (ungrouped): "
                + ", ".join(f"`{k}`={v:,}" for k, v in stats.skin_tone_counts.items()),
                "",
            ]
        )

    lines.extend(
        [
            "## 5. Joint class x skin-tone grid",
            "",
            "This grid, not either margin, determines where a group-conditional metric is "
            "reliable.",
            "",
        ]
    )
    lines.extend(_table(stats.cell_frame()))
    if stats.empty_cells:
        lines.extend(
            [
                f"**{len(stats.empty_cells)} cell(s) are empty**, so every fairness metric "
                "conditioned on them is undefined: "
                + ", ".join(f"`{cell}`" for cell in stats.empty_cells[:20]),
                "",
            ]
        )

    if stats.split_counts:
        lines.extend(["## 6. Splits", ""])
        lines.extend(_table(stats.split_frame()))
        if report.split is not None:
            lines.extend(
                [
                    f"Strategy `{report.split.strategy.value}`, seed `{report.split.seed}`, "
                    f"{report.split.num_strata} stratification cell(s)"
                    + (
                        f", grouped by `{report.split.group_column}`"
                        if report.split.group_column
                        else ""
                    )
                    + ".",
                    "",
                ]
            )
            if report.split.singleton_strata:
                lines.extend(
                    [
                        f"{len(report.split.singleton_strata)} cell(s) were too small to appear "
                        "in every split, so their split proportions cannot match the requested "
                        "fractions: "
                        + ", ".join(
                            f"`{name}` ({size})"
                            for name, size in list(report.split.singleton_strata.items())[:15]
                        ),
                        "",
                    ]
                )
        if stats.stratification_drift:
            worst = max(stats.stratification_drift.items(), key=lambda item: item[1])
            lines.extend(
                [
                    f"Largest stratification drift: `{worst[0]}` at {worst[1]:.4f} "
                    "(absolute difference between a split's share and the whole dataset's; "
                    "values near zero mean stratification held).",
                    "",
                ]
            )

    lines.extend(["## 7. Duplicates", ""])
    duplicates = report.duplicates
    if not duplicates.enabled:
        lines.extend(["Duplicate detection was disabled.", ""])
    else:
        lines.extend(
            [
                f"Method `{duplicates.method}` at Hamming distance <= {duplicates.max_distance}, "
                f"action `{duplicates.action}`.",
                "",
                f"- {duplicates.num_clusters:,} duplicate cluster(s) covering "
                f"{duplicates.num_duplicate_images:,} image(s)",
                f"- {duplicates.num_dropped:,} row(s) removed",
                f"- {len(duplicates.unhashable):,} image(s) could not be read",
                f"- {len(duplicates.conflicting_clusters):,} cluster(s) disagree on label or "
                "skin tone",
                "",
            ]
        )
        if duplicates.conflicting_clusters:
            lines.extend(
                [
                    "**Conflicting clusters contain visually identical images carrying different "
                    "annotations.** De-duplication hides that contradiction rather than fixing "
                    "it; review them before publishing any result.",
                    "",
                ]
            )
        if report.duplicate_frame is not None:
            lines.extend(_table(report.duplicate_frame, max_rows=40))

    lines.extend(["## 8. Source metadata", ""])
    harmonisation = report.harmonisation
    lines.extend(
        [
            f"- File: `{harmonisation.metadata_path}`",
            f"- Columns: {', '.join(f'`{c}`' for c in harmonisation.source_columns)}",
            f"- Subject identifiers: "
            f"{'available' if harmonisation.has_subject_ids else 'absent'}",
            f"- Rows with a blank diagnosis: {harmonisation.missing_labels:,}",
            f"- Rows with a blank skin tone: {harmonisation.missing_skin_tones:,}",
            "",
        ]
    )
    missing = {k: v for k, v in harmonisation.missing_values.items() if v}
    if missing:
        lines.extend(
            [
                "Missing values per source column: "
                + ", ".join(f"`{k}`={v:,}" for k, v in sorted(missing.items())),
                "",
            ]
        )
    if harmonisation.unmapped_labels:
        top = list(harmonisation.unmapped_labels.items())[:15]
        lines.extend(
            [
                "Unmapped diagnoses (extend `data.dataset.label_mapping` to recover these rows): "
                + ", ".join(f"`{k}` ({v})" for k, v in top),
                "",
            ]
        )

    if harmonisation.notes:
        lines.extend(["## 9. Corpus notes", ""])
        lines.extend(f"- {note}" for note in harmonisation.notes)
        lines.append("")

    if report.extra:
        lines.extend(["## 10. Run context", ""])
        lines.extend(f"- **{key}**: {value}" for key, value in sorted(report.extra.items()))
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _write_csv_tables(report: DatasetReport, output_dir: Path) -> List[Path]:
    """Write every tabular artefact as CSV.

    Args:
        report: The report to export.
        output_dir: Destination directory.

    Returns:
        The paths written.
    """
    stats = report.statistics
    tables: Dict[str, pd.DataFrame] = {
        "summary.csv": stats.summary_frame(),
        "class_distribution.csv": stats.class_frame(),
        "skin_tone_distribution.csv": stats.group_frame(),
        "class_by_skin_tone.csv": stats.cell_frame(),
        "split_sizes.csv": stats.split_frame(),
        "validation_issues.csv": report.validation.to_frame(),
    }
    if report.split_frame is not None:
        tables["split_assignments.csv"] = report.split_frame
    if report.duplicate_frame is not None:
        tables["duplicates.csv"] = report.duplicate_frame
    if stats.missing_values:
        tables["missing_values.csv"] = pd.DataFrame.from_records(
            sorted(stats.missing_values.items()), columns=["column", "missing"]
        )
    if report.provenance is not None:
        tables["provenance.csv"] = pd.DataFrame.from_records(
            list(report.provenance.to_dict().items()), columns=["field", "value"]
        )

    written: List[Path] = []
    for name, table in tables.items():
        path = output_dir / name
        table.to_csv(path, index=False, encoding="utf-8")
        written.append(path)
    return written


def write_reports(
    report: DatasetReport,
    config: DataReportConfig,
    output_dir: Path,
) -> List[Path]:
    """Write the dataset report in every configured format.

    Args:
        report: The report to export.
        config: Report settings selecting the formats.
        output_dir: Destination directory. Created if absent.

    Returns:
        Paths of every file written.

    Raises:
        ReportError: If the destination cannot be created or a file cannot be
            written.
    """
    if not config.enabled:
        _LOGGER.info("Dataset reports are disabled (data.reports.enabled=false)")
        return []

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ReportError(f"could not create report directory {output_dir}: {error}") from error

    written: List[Path] = []
    try:
        if ReportFormat.CSV in config.formats:
            written.extend(_write_csv_tables(report, output_dir))

        if ReportFormat.JSON in config.formats:
            path = output_dir / "report.json"
            path.write_text(
                json.dumps(report.to_dict(), indent=2, sort_keys=False, default=str),
                encoding="utf-8",
            )
            written.append(path)

        if ReportFormat.MARKDOWN in config.formats:
            path = output_dir / "report.md"
            path.write_text(_render_markdown(report), encoding="utf-8")
            written.append(path)
    except OSError as error:
        raise ReportError(f"could not write dataset report to {output_dir}: {error}") from error

    _LOGGER.info("Wrote %d report file(s) to %s", len(written), output_dir)
    return written
