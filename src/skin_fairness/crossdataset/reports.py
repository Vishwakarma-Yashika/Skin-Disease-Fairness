"""Export of the cross-dataset baseline in CSV, JSON, Markdown and PDF.

The Markdown report is written for someone deciding whether a number in it can
be quoted. It therefore opens with the four facts that decide that - which
checkpoint was scored, whether any external corpus is contaminated, which
corpora could not be evaluated, and where the label spaces disagree - before
the master table appears. A comparison table read without those is easy to
over-read in exactly the direction the field is already biased towards.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from skin_fairness.crossdataset.comparison import (
    ComparisonReport,
    comparison_table,
    master_table,
)
from skin_fairness.crossdataset.evaluator import CrossDatasetResult
from skin_fairness.crossdataset.summary import ExperimentSummary
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "CrossDatasetReportError",
    "dataset_table",
    "group_table",
    "render_markdown",
    "wandb_payload",
    "write_cross_dataset_reports",
]

_LOGGER = get_logger(__name__)


class CrossDatasetReportError(SkinFairnessError):
    """Raised when the cross-dataset report cannot be written."""


def _round(value: Optional[float], digits: int = 4) -> Optional[float]:
    """Round a value for tabular output.

    Args:
        value: The value.
        digits: Decimal places.

    Returns:
        The rounded value, or ``None`` when undefined.
    """
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return round(float(value), digits)


def _cell(value: Any, digits: int = 4) -> str:
    """Render one Markdown table cell.

    Args:
        value: The value.
        digits: Decimal places for a number.

    Returns:
        The rendered cell, with an em dash for an undefined number so it cannot
        be confused with a measured zero.
    """
    if value is None:
        return "--"
    if isinstance(value, float):
        return "--" if not math.isfinite(value) else f"{value:.{digits}f}"
    return str(value)


def _table(frame: pd.DataFrame, max_rows: int = 120) -> List[str]:
    """Render a DataFrame as Markdown.

    Args:
        frame: The table.
        max_rows: Rows before truncation.

    Returns:
        Markdown lines.
    """
    if frame.empty:
        return ["_(no rows)_", ""]
    shown = frame.head(max_rows)
    lines = [
        "| " + " | ".join(str(column) for column in shown.columns) + " |",
        "| " + " | ".join("---" for _ in shown.columns) + " |",
    ]
    for _, row in shown.iterrows():
        lines.append("| " + " | ".join(_cell(value) for value in row.tolist()) + " |")
    if len(frame) > max_rows:
        lines.extend(["", f"_{len(frame) - max_rows} further row(s) omitted; see the CSV._"])
    lines.append("")
    return lines


def dataset_table(result: CrossDatasetResult) -> pd.DataFrame:
    """Describe every corpus that entered the protocol.

    Args:
        result: The completed evaluation.

    Returns:
        One row per corpus, covering what was scored and what qualifies it.
    """
    records: List[Dict[str, Any]] = []
    for evaluation in result.evaluations:
        contamination = evaluation.contamination
        records.append(
            {
                "dataset": evaluation.name,
                "role": "reference" if evaluation.is_reference else "external",
                "status": "ok" if evaluation.usable else "failed",
                "images_scored": evaluation.num_images,
                "classes_present": ", ".join(evaluation.covered_classes) or "--",
                "retention_rate": _round(evaluation.retention_rate),
                "tone_resolution": evaluation.plan.tone_resolution.value,
                "schemes_reported": ", ".join(evaluation.plan.schemes) or "--",
                "unknown_skin_tone": evaluation.tone_counts.get("unknown", 0),
                "contamination_checked": contamination is not None,
                "contaminated_images": (
                    int(contamination.num_contaminated) if contamination is not None else 0
                ),
                "failure_reason": evaluation.failure_reason or "",
            }
        )
    return pd.DataFrame.from_records(records)


def group_table(result: CrossDatasetResult) -> pd.DataFrame:
    """Render per-group metrics for every corpus and scheme.

    Args:
        result: The completed evaluation.

    Returns:
        One row per (dataset, scheme, group).
    """
    records: List[Dict[str, Any]] = []
    for evaluation in result.usable:
        if evaluation.fairness is None:
            continue
        for scheme in evaluation.fairness.schemes:
            for item in scheme.stats:
                payload = item.to_dict()
                records.append(
                    {
                        "dataset": evaluation.name,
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
                                "calibration_error",
                            )
                        },
                    }
                )
    return pd.DataFrame.from_records(records)


def class_support_table(result: CrossDatasetResult) -> pd.DataFrame:
    """Render the ground-truth class distribution of every corpus.

    Args:
        result: The completed evaluation.

    Returns:
        One row per (dataset, class), with counts and prevalence.

    Note:
        This is the table that explains most cross-corpus accuracy differences.
        Accuracy is prevalence-sensitive, so two corpora with the same model and
        different class balance produce different accuracies with no change in
        the model's behaviour at all.
    """
    records: List[Dict[str, Any]] = []
    for evaluation in result.usable:
        total = max(sum(evaluation.class_counts.values()), 1)
        for name, count in evaluation.class_counts.items():
            records.append(
                {
                    "dataset": evaluation.name,
                    "class": name,
                    "count": int(count),
                    "prevalence": round(count / total, 4),
                    "present": count > 0,
                }
            )
    return pd.DataFrame.from_records(
        records, columns=["dataset", "class", "count", "prevalence", "present"]
    )


def _interval(result: CrossDatasetResult, dataset: str, scheme: str, metric: str) -> str:
    """Render a corpus's within-corpus interval for one fairness metric.

    Args:
        result: The completed evaluation.
        dataset: Corpus name.
        scheme: Grouping scheme key.
        metric: Fairness metric name.

    Returns:
        The interval, or ``"--"`` when the fairness bootstrap was disabled or
        the metric was not reportable for that corpus.
    """
    evaluation = result.get(dataset)
    if evaluation is None or evaluation.fairness is None:
        return "--"
    try:
        scheme_report = evaluation.fairness.scheme(scheme)
    except KeyError:
        return "--"
    interval = scheme_report.intervals.get(metric)
    if interval is None:
        return "--"
    return f"[{interval.lower:.4f}, {interval.upper:.4f}]"


def _headline_section(result: CrossDatasetResult, summary: ExperimentSummary) -> List[str]:
    """Render the section that qualifies every number below it.

    Args:
        result: The completed evaluation.
        summary: The generated summary.

    Returns:
        Markdown lines.
    """
    checkpoint = result.checkpoint
    lines = [
        "# Cross-dataset baseline",
        "",
        "One checkpoint, evaluated on every corpus under identical preprocessing. No "
        "retraining, no fine-tuning, no per-corpus threshold tuning.",
        "",
        "## 0. What qualifies these numbers",
        "",
    ]
    if checkpoint is not None:
        lines.extend(
            [
                f"- **Checkpoint**: `{checkpoint.path.name}` "
                f"(sha256 `{checkpoint.sha256[:16]}...`"
                + (f", epoch {checkpoint.epoch}" if checkpoint.epoch is not None else "")
                + ").",
            ]
        )
        if checkpoint.unexpected_keys:
            lines.append(
                f"- The checkpoint carries {len(checkpoint.unexpected_keys)} parameter(s) the "
                "evaluated architecture does not use; they were ignored, not applied."
            )
    lines.extend(
        [
            f"- **Reference**: the held-out `{result.context.get('reference_split', 'test')}` "
            "split of the training corpus. Training rows are never scored.",
            f"- **Backbone**: `{result.context.get('backbone', 'unknown')}`; "
            f"classes: {', '.join(f'`{name}`' for name in result.class_names)}.",
            f"- **Positive class set**: "
            f"{', '.join(f'`{name}`' for name in result.positive_classes)}.",
            f"- **Seed**: {result.seed}.",
            "",
        ]
    )
    if summary.caveats:
        lines.extend(["> " + caveat.replace("\n", " ") + "\n" for caveat in summary.caveats])
        lines.append("")
    return lines


def render_markdown(
    result: CrossDatasetResult,
    report: ComparisonReport,
    summary: ExperimentSummary,
    *,
    scheme: str = "fitzpatrick_binned",
) -> str:
    """Render the cross-dataset report as Markdown.

    Args:
        result: The completed evaluation.
        report: The comparison report.
        summary: The generated summary.
        scheme: Grouping scheme for the headline fairness columns.

    Returns:
        The Markdown document.
    """
    lines = _headline_section(result, summary)

    lines.extend(["## 1. Master comparison", ""])
    master = master_table(result, scheme=scheme)
    display = master.copy()
    for column in display.columns:
        if display[column].dtype.kind == "f":
            display[column] = display[column].map(lambda value: _round(value))
    lines.extend(_table(display))
    lines.extend(
        [
            f"Fairness columns are read from the `{scheme}` grouping. A `--` means the metric "
            "was not reportable for that corpus, which is a different statement from zero.",
            "",
        ]
    )

    lines.extend(["## 2. Generalisation from the training corpus", ""])
    if not report.comparisons:
        lines.extend(["_No external corpus could be compared._", ""])
    else:
        records: List[Dict[str, Any]] = []
        for comparison in report.comparisons:
            for name, delta in comparison.overall.items():
                records.append(
                    {
                        "dataset": comparison.dataset,
                        "metric": name,
                        "reference": _round(delta.matched_reference),
                        "external": _round(delta.external),
                        "delta": _round(delta.delta),
                        "drop %": _round(delta.drop_percent, 2),
                        "CI": (
                            f"[{delta.ci_lower:.4f}, {delta.ci_upper:.4f}]"
                            if delta.ci_lower is not None and delta.ci_upper is not None
                            else "--"
                        ),
                        "verdict": (
                            "**established**"
                            if delta.significant
                            else "not distinguishable from zero"
                        ),
                    }
                )
        lines.extend(_table(pd.DataFrame.from_records(records)))
        lines.extend(
            [
                "`reference` is the training corpus restricted to the same label space as the "
                "external corpus, where they differ. Intervals come from "
                f"{report.bootstrap_samples} bootstrap resample(s) per side at "
                f"{report.confidence:.0%}.",
                "",
            ]
        )

    lines.extend(["## 3. Fairness across datasets", ""])
    fairness_records: List[Dict[str, Any]] = []
    for comparison in report.comparisons:
        for key, delta in comparison.fairness.items():
            scheme_key, _, metric_name = key.partition("/")
            fairness_records.append(
                {
                    "dataset": comparison.dataset,
                    "scheme / metric": key,
                    "reference": _round(delta.reference),
                    "reference CI": _interval(
                        result, comparison.reference, scheme_key, metric_name
                    ),
                    "external": _round(delta.external),
                    "external CI": _interval(result, comparison.dataset, scheme_key, metric_name),
                    "delta": _round(delta.delta),
                    "direction": (
                        "higher is better" if delta.higher_is_better else "lower is better"
                    ),
                    "worse on external": delta.degraded,
                }
            )
    lines.extend(_table(pd.DataFrame.from_records(fairness_records)))
    lines.extend(
        [
            "The two CI columns are within-corpus intervals from the fairness evaluation. The "
            "`delta` column has **no** interval of its own: a difference of two disparity "
            "metrics measured on different corpora is reported here as a descriptive "
            "difference, not a tested one. Where the two intervals overlap substantially, the "
            "delta should not be read as a change.",
            "",
        ]
    )

    lines.extend(["## 4. Per-group performance", ""])
    groups = group_table(result)
    if not groups.empty:
        columns = [
            "dataset",
            "scheme",
            "display",
            "n",
            "low_support",
            "accuracy",
            "macro_f1",
            "roc_auc",
            "mcc",
            "tpr",
            "fpr",
        ]
        lines.extend(_table(groups[[column for column in columns if column in groups.columns]]))
    else:
        lines.extend(["_(no group-conditional metrics were computable)_", ""])

    lines.extend(["## 5. Corpora and their coverage", ""])
    lines.extend(_table(dataset_table(result)))

    lines.extend(["### Class support", ""])
    lines.extend(
        [
            "Accuracy is prevalence-sensitive, so these counts explain much of the variation "
            "in the master table above.",
            "",
        ]
    )
    lines.extend(_table(class_support_table(result)))

    lines.extend(["## 6. Automatic summary", "", summary.text, ""])
    return "\n".join(lines)


def write_cross_dataset_reports(
    result: CrossDatasetResult,
    report: ComparisonReport,
    summary: ExperimentSummary,
    output_dir: Path,
    *,
    scheme: str = "fitzpatrick_binned",
    write_predictions: bool = True,
) -> List[Path]:
    """Write every export of the cross-dataset baseline.

    Args:
        result: The completed evaluation.
        report: The comparison report.
        summary: The generated summary.
        output_dir: Destination directory, created if absent.
        scheme: Grouping scheme for the headline fairness columns.
        write_predictions: Export per-sample predictions per corpus, which is
            what makes every number here re-derivable without re-running the
            model.

    Returns:
        The paths written.

    Raises:
        CrossDatasetReportError: If the destination cannot be created or written.
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise CrossDatasetReportError(
            f"could not create the report directory {output_dir}: {error}"
        ) from error

    written: List[Path] = []
    try:
        tables = {
            "master_comparison.csv": master_table(result, scheme=scheme),
            "dataset_coverage.csv": dataset_table(result),
            "metric_deltas.csv": comparison_table(report),
            "per_group_metrics.csv": group_table(result),
            "class_support.csv": class_support_table(result),
        }
        for name, frame in tables.items():
            path = output_dir / name
            frame.to_csv(path, index=False, encoding="utf-8")
            written.append(path)

        payload = {
            "result": result.to_dict(),
            "comparison": report.to_dict(),
            "summary": summary.to_dict(),
        }
        json_path = output_dir / "cross_dataset_results.json"
        json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        written.append(json_path)

        markdown_path = output_dir / "cross_dataset_report.md"
        markdown_path.write_text(
            render_markdown(result, report, summary, scheme=scheme), encoding="utf-8"
        )
        written.append(markdown_path)

        summary_path = output_dir / "experiment_summary.md"
        summary_path.write_text("# Experiment summary\n\n" + summary.text + "\n", encoding="utf-8")
        written.append(summary_path)

        if write_predictions:
            predictions_dir = output_dir / "predictions"
            predictions_dir.mkdir(parents=True, exist_ok=True)
            for evaluation in result.usable:
                if evaluation.predictions is None:
                    continue
                path = predictions_dir / f"predictions_{evaluation.name}.csv"
                evaluation.predictions.to_csv(path, index=False, encoding="utf-8")
                written.append(path)
    except OSError as error:
        raise CrossDatasetReportError(
            f"could not write the cross-dataset report to {output_dir}: {error}"
        ) from error

    _LOGGER.info("Wrote %d cross-dataset report file(s) to %s", len(written), output_dir)
    return written


def wandb_payload(result: CrossDatasetResult, report: ComparisonReport) -> Dict[str, float]:
    """Flatten the evaluation into scalars for experiment tracking.

    Args:
        result: The completed evaluation.
        report: The comparison report.

    Returns:
        A mapping such as ``{"cross_dataset/ddi/accuracy": 0.71, ...}``.
        Undefined values are omitted rather than logged as zero.
    """
    payload: Dict[str, float] = {}
    for evaluation in result.usable:
        base = f"cross_dataset/{evaluation.name}"
        payload[f"{base}/images"] = float(evaluation.num_images)
        for name, value in (evaluation.overall.metrics if evaluation.overall else {}).items():
            if math.isfinite(value):
                payload[f"{base}/{name}"] = float(value)
        if evaluation.fairness is not None:
            payload.update(evaluation.fairness.wandb_metrics(f"{base}/fairness"))

    for comparison in report.comparisons:
        base = f"cross_dataset_delta/{comparison.dataset}"
        for name, delta in comparison.overall.items():
            if math.isfinite(delta.delta):
                payload[f"{base}/{name}_delta"] = float(delta.delta)
            if delta.drop_percent is not None and math.isfinite(delta.drop_percent):
                payload[f"{base}/{name}_drop_percent"] = float(delta.drop_percent)
    return payload
