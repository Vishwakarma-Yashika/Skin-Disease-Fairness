"""Fairness report export in CSV, JSON and Markdown.

The Markdown report is written to be read by a person deciding whether to trust
a model, so it leads with what qualifies the numbers: how many samples carried a
usable skin-tone annotation, which groups are too small to support a claim, and
which disparities survive their confidence interval. A table of gaps without
those three facts is easy to over-read, and this project exists to measure the
gaps honestly rather than to produce a small number.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from skin_fairness.config.schema import DataReportConfig
from skin_fairness.enums import ReportFormat
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.fairness.evaluator import FairnessReport, SchemeReport
from skin_fairness.utils.logging import get_logger

__all__ = [
    "FairnessReportError",
    "group_metrics_frame",
    "fairness_metrics_frame",
    "per_group_metric_frame",
    "render_markdown",
    "write_fairness_reports",
]

_LOGGER = get_logger(__name__)


class FairnessReportError(SkinFairnessError):
    """Raised when a fairness report cannot be written."""


def _round(value: Optional[float], digits: int = 4) -> Optional[float]:
    """Round a value for tabular output.

    Args:
        value: The value to round.
        digits: Decimal places.

    Returns:
        The rounded value, or ``None`` when it is undefined.
    """
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return round(float(value), digits)


def group_metrics_frame(report: FairnessReport) -> pd.DataFrame:
    """Render per-group standard metrics as a table.

    Args:
        report: The fairness report.

    Returns:
        One row per (scheme, group), covering every requested standard metric.
    """
    records: List[Dict[str, Any]] = []
    for scheme in report.schemes:
        for item in scheme.stats:
            payload = item.to_dict()
            records.append(
                {
                    "split": scheme.split,
                    "scheme": scheme.scheme.key,
                    "group": payload["group"],
                    "display": payload["display"],
                    "n": payload["size"],
                    "low_support": payload["low_support"],
                    **{
                        key: _round(payload[key])
                        for key in (
                            "accuracy",
                            "balanced_accuracy",
                            "macro_precision",
                            "macro_recall",
                            "macro_f1",
                            "roc_auc",
                            "mcc",
                            "tpr",
                            "fpr",
                            "selection_rate",
                            "positive_predictive_value",
                            "positive_rate",
                            "calibration_error",
                            "mean_confidence",
                        )
                    },
                }
            )
    return pd.DataFrame.from_records(records)


def fairness_metrics_frame(report: FairnessReport) -> pd.DataFrame:
    """Render the fairness metrics as a table.

    Args:
        report: The fairness report.

    Returns:
        One row per (scheme, metric), with the point estimate, its confidence
        interval and whether that interval excludes zero.
    """
    records: List[Dict[str, Any]] = []
    for scheme in report.schemes:
        for name, value in scheme.metrics.items():
            interval = scheme.intervals.get(name)
            records.append(
                {
                    "split": scheme.split,
                    "scheme": scheme.scheme.key,
                    "metric": name,
                    "value": _round(value.value),
                    "higher_is_better": value.higher_is_better,
                    "worst_group": value.worst_group,
                    "best_group": value.best_group,
                    "ci_lower": _round(interval.lower) if interval else None,
                    "ci_upper": _round(interval.upper) if interval else None,
                    "ci_level": interval.level if interval else None,
                    "spans_zero": interval.spans_zero if interval else None,
                    "description": value.description,
                }
            )
    return pd.DataFrame.from_records(records)


def per_group_metric_frame(report: FairnessReport) -> pd.DataFrame:
    """Render the per-group value behind every fairness metric.

    Args:
        report: The fairness report.

    Returns:
        One row per (scheme, metric, group). This is the table that makes a gap
        interpretable: it names which group sits at each end of it.
    """
    records: List[Dict[str, Any]] = []
    for scheme in report.schemes:
        for name, value in scheme.metrics.items():
            for group, number in value.per_group.items():
                records.append(
                    {
                        "split": scheme.split,
                        "scheme": scheme.scheme.key,
                        "metric": name,
                        "group": group,
                        "value": _round(number),
                    }
                )
    return pd.DataFrame.from_records(
        records, columns=["split", "scheme", "metric", "group", "value"]
    )


def _table(frame: pd.DataFrame, max_rows: int = 80) -> List[str]:
    """Render a DataFrame as Markdown.

    Args:
        frame: The table to render.
        max_rows: Rows to include before truncating.

    Returns:
        Markdown lines, with a truncation notice when rows are omitted.
    """
    if frame.empty:
        return ["_(no rows)_", ""]
    shown = frame.head(max_rows)
    lines = [
        "| " + " | ".join(str(column) for column in shown.columns) + " |",
        "| " + " | ".join("---" for _ in shown.columns) + " |",
    ]
    for _, row in shown.iterrows():
        cells = [
            "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)
            for value in row.tolist()
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if len(frame) > max_rows:
        lines.extend(["", f"_{len(frame) - max_rows} further row(s) omitted; see the CSV._"])
    lines.append("")
    return lines


def _scheme_section(scheme: SchemeReport, index: int) -> List[str]:
    """Render one grouping scheme as a Markdown section.

    Args:
        scheme: The scheme report.
        index: Section number.

    Returns:
        Markdown lines.
    """
    lines = [f"## {index}. {scheme.scheme.label}", ""]

    sizes = ", ".join(f"`{item.display}` n={item.size:,}" for item in scheme.stats)
    lines.extend([f"Group sizes: {sizes}", ""])

    thin = [item for item in scheme.stats if item.low_support]
    if thin:
        lines.extend(
            [
                f"> **{len(thin)} group(s) fall below the reliability threshold**: "
                + ", ".join(f"`{item.display}` (n={item.size})" for item in thin)
                + ". Their metrics carry wide intervals and must be reported with their sample "
                "size, never as bare point estimates.",
                "",
            ]
        )
    if scheme.excluded:
        lines.extend(
            [
                "> Excluded group(s): "
                + ", ".join(f"`{name}` ({reason})" for name, reason in scheme.excluded.items())
                + ".",
                "",
            ]
        )

    lines.extend(["### Per-group metrics", ""])
    frame = pd.DataFrame.from_records(
        [
            {
                "group": item.display,
                "n": item.size,
                "accuracy": _round(item.accuracy),
                "balanced acc": _round(item.balanced_accuracy),
                "precision": _round(item.macro_precision),
                "recall": _round(item.macro_recall),
                "macro F1": _round(item.macro_f1),
                "ROC-AUC": _round(item.roc_auc),
                "MCC": _round(item.mcc),
                "TPR": _round(item.tpr),
                "FPR": _round(item.fpr),
                "ECE": _round(item.calibration_error),
            }
            for item in scheme.stats
        ]
    )
    lines.extend(_table(frame))

    lines.extend(["### Fairness metrics", ""])
    # The interval column is labelled with the level actually configured, so a
    # report produced at 90% cannot be read as a 95% one.
    levels = {item.level for item in scheme.intervals.values()}
    column = f"{next(iter(levels)):.0%} CI" if len(levels) == 1 else "CI"
    rows = []
    for name, value in scheme.metrics.items():
        interval = scheme.intervals.get(name)
        verdict = ""
        if interval is not None:
            verdict = "not distinguishable from parity" if interval.spans_zero else "**non-zero**"
        rows.append(
            {
                "metric": name,
                "value": _round(value.value),
                column: (f"[{interval.lower:.4f}, {interval.upper:.4f}]" if interval else ""),
                "verdict": verdict,
                "worst group": value.worst_group or "",
            }
        )
    lines.extend(_table(pd.DataFrame.from_records(rows)))

    undefined = {
        name: value.undefined_groups
        for name, value in scheme.metrics.items()
        if value.undefined_groups
    }
    if undefined:
        lines.extend(
            [
                "Some metrics could not be computed for every group:",
                "",
                *[
                    f"- `{metric}`: "
                    + ", ".join(f"`{group}` ({reason})" for group, reason in groups.items())
                    for metric, groups in undefined.items()
                ],
                "",
                "_These are reported as undefined rather than as zero; a rate over an empty "
                "denominator is not a rate of zero._",
                "",
            ]
        )
    return lines


def render_markdown(report: FairnessReport) -> str:
    """Render the fairness report as Markdown.

    Args:
        report: The fairness report.

    Returns:
        The Markdown document.
    """
    lines: List[str] = [
        f"# Fairness evaluation: {report.split}",
        "",
        "Measured, not mitigated - this report quantifies disparity; it applies no correction.",
        "",
        "## 0. What qualifies these numbers",
        "",
        f"- **{report.num_samples:,} sample(s)** carry a usable Fitzpatrick annotation and enter "
        "the analysis.",
    ]
    if report.num_dropped:
        lines.append(
            f"- **{report.num_dropped:,} sample(s) were excluded** for having no usable skin-tone "
            "annotation. The effective sample size of this analysis is therefore smaller than the "
            "split."
        )
    lines.extend(
        [
            f"- Positive class set: {', '.join(f'`{name}`' for name in report.positive_classes)}. "
            "TPR, FPR, selection rate, predictive parity and ABROCA are all defined against it.",
            f"- Classes: {', '.join(f'`{name}`' for name in report.class_names)}.",
            "",
        ]
    )

    significant: List[str] = []
    for scheme in report.schemes:
        for name in scheme.significant:
            significant.append(f"`{scheme.scheme.key}` / `{name}`")
    if significant:
        lines.extend(
            [
                "**Disparities whose confidence interval excludes zero:** "
                + ", ".join(significant)
                + ".",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "_No disparity's confidence interval excludes zero. That is not evidence of "
                "fairness: with small groups the intervals are wide, and absence of evidence "
                "here is mostly a statement about sample size._",
                "",
            ]
        )

    for index, scheme in enumerate(report.schemes, start=1):
        lines.extend(_scheme_section(scheme, index))

    if report.context:
        lines.extend(
            [
                f"## {len(report.schemes) + 1}. Run context",
                "",
                *[f"- **{key}**: {value}" for key, value in sorted(report.context.items())],
                "",
            ]
        )
    return "\n".join(lines)


def write_fairness_reports(
    report: FairnessReport,
    output_dir: Path,
    *,
    formats: Optional[Sequence[ReportFormat]] = None,
    config: Optional[DataReportConfig] = None,
) -> List[Path]:
    """Write the fairness report in every requested format.

    Args:
        report: The fairness report.
        output_dir: Destination directory, created if absent.
        formats: Formats to emit. Defaults to CSV, JSON and Markdown.
        config: Report settings, consulted for the format list when ``formats``
            is omitted.

    Returns:
        The paths written.

    Raises:
        FairnessReportError: If the destination cannot be created or written.
    """
    selected = list(
        formats
        if formats is not None
        else (config.formats if config is not None else list(ReportFormat))
    )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise FairnessReportError(
            f"could not create the fairness report directory {output_dir}: {error}"
        ) from error

    written: List[Path] = []
    suffix = report.split
    try:
        if ReportFormat.CSV in selected:
            tables = {
                f"fairness_group_metrics_{suffix}.csv": group_metrics_frame(report),
                f"fairness_metrics_{suffix}.csv": fairness_metrics_frame(report),
                f"fairness_per_group_values_{suffix}.csv": per_group_metric_frame(report),
            }
            for name, frame in tables.items():
                path = output_dir / name
                frame.to_csv(path, index=False, encoding="utf-8")
                written.append(path)

        if ReportFormat.JSON in selected:
            path = output_dir / f"fairness_{suffix}.json"
            path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
            written.append(path)

        if ReportFormat.MARKDOWN in selected:
            path = output_dir / f"fairness_{suffix}.md"
            path.write_text(render_markdown(report), encoding="utf-8")
            written.append(path)
    except OSError as error:
        raise FairnessReportError(
            f"could not write the fairness report to {output_dir}: {error}"
        ) from error

    _LOGGER.info("Wrote %d fairness report file(s) to %s", len(written), output_dir)
    return written
