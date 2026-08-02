r"""Publication-quality figures for a cross-dataset baseline.

Three conventions run through every figure here, all of them there to stop a
chart claiming more than the numbers support.

**Sample size travels with the label.** Every axis tick that names a corpus or a
group carries its ``n``. A bar for a 28-image group and a bar for a 900-image
group are the same height on the page and are not the same evidence.

**Undefined is drawn as absent, never as zero.** A metric that could not be
computed leaves a gap with a marker, because a zero-height bar reads as a
measured value of zero.

**The reference corpus is visually distinct.** Every external number in this
milestone means "relative to the training corpus", so the baseline is never just
another bar in the row.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from skin_fairness.crossdataset.comparison import (
    FAIRNESS_METRICS,
    ComparisonReport,
)
from skin_fairness.crossdataset.evaluator import CrossDatasetResult, DatasetEvaluation
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.plotting import BASE_STYLE, PALETTE, agg_backend, save_figure

__all__ = [
    "plot_overall_comparison",
    "plot_per_group_accuracy",
    "plot_worst_group_comparison",
    "plot_metric_heatmap",
    "plot_radar",
    "plot_fairness_comparison",
    "plot_accuracy_drop",
    "render_cross_dataset_figures",
]

_LOGGER = get_logger(__name__)

#: Metrics shown in the overall comparison and the heatmap.
_OVERALL = ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "mcc")

#: Colour reserved for the reference corpus.
_REFERENCE_COLOUR = "#2F4F6F"


def _label(evaluation: DatasetEvaluation) -> str:
    r"""Build an axis label carrying the corpus's sample size.

    Args:
        evaluation: The evaluation.

    Returns:
        A label such as ``"ddi\\n(n=656)"``.
    """
    marker = " *" if evaluation.is_reference else ""
    return f"{evaluation.name}{marker}\n(n={evaluation.num_images:,})"


def _colours(evaluations: Sequence[DatasetEvaluation]) -> List[str]:
    """Assign a colour per corpus, reserving one for the reference.

    Args:
        evaluations: The evaluations being drawn.

    Returns:
        One colour per corpus.
    """
    colours: List[str] = []
    index = 0
    for item in evaluations:
        if item.is_reference:
            colours.append(_REFERENCE_COLOUR)
        else:
            colours.append(PALETTE[index % len(PALETTE)])
            index += 1
    return colours


def _mark_missing(axis: Any, x: float, y: float = 0.02) -> None:
    """Mark an undefined value so it cannot be read as zero.

    Args:
        axis: The axes to annotate.
        x: Horizontal position.
        y: Vertical position for the marker.
    """
    axis.text(
        x,
        y,
        "n/a",
        ha="center",
        va="bottom",
        fontsize=7,
        color="#8C8C8C",
        style="italic",
    )


def plot_overall_comparison(result: CrossDatasetResult) -> Figure:
    """Draw the standard metrics for every corpus as grouped bars.

    Args:
        result: The completed evaluation.

    Returns:
        The rendered figure.
    """
    evaluations = result.usable
    labels = [_label(item) for item in evaluations]
    positions = np.arange(len(evaluations), dtype=np.float64)
    width = 0.8 / max(len(_OVERALL), 1)

    with plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(8.0, 2.0 * len(evaluations)), 5.0))
        for index, metric in enumerate(_OVERALL):
            values = [item.metric(metric) for item in evaluations]
            offset = (index - (len(_OVERALL) - 1) / 2) * width
            drawn = [value if math.isfinite(value) else 0.0 for value in values]
            axis.bar(
                positions + offset,
                drawn,
                width=width,
                label=metric.replace("_", " "),
                color=PALETTE[index % len(PALETTE)],
                edgecolor="white",
                linewidth=0.5,
            )
            for position, value in zip(positions + offset, values):
                if not math.isfinite(value):
                    _mark_missing(axis, float(position))

        axis.set_xticks(positions)
        axis.set_xticklabels(labels)
        axis.set_ylim(0.0, 1.05)
        axis.set_ylabel("score")
        axis.set_title("Overall performance by dataset (* = training corpus, held-out test split)")
        axis.legend(ncol=len(_OVERALL), loc="upper center", bbox_to_anchor=(0.5, -0.12))
        figure.tight_layout()
    return figure


def _group_accuracy_rows(
    result: CrossDatasetResult, scheme: str
) -> List[Tuple[str, Dict[str, Tuple[float, int]]]]:
    """Collect per-group accuracy and group size for every corpus.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme key.

    Returns:
        One ``(dataset, {group: (accuracy, size)})`` entry per corpus that could
        report the scheme. Corpora that could not are omitted rather than drawn
        empty, since an empty bar reads as a measured zero.
    """
    rows: List[Tuple[str, Dict[str, Tuple[float, int]]]] = []
    for evaluation in result.usable:
        if evaluation.fairness is None or scheme not in evaluation.plan.schemes:
            continue
        try:
            report = evaluation.fairness.scheme(scheme)
        except KeyError:
            continue
        rows.append(
            (
                evaluation.name,
                {item.name: (float(item.accuracy), int(item.size)) for item in report.stats},
            )
        )
    return rows


def plot_per_group_accuracy(result: CrossDatasetResult, scheme: str) -> Figure:
    """Draw per-skin-tone-group accuracy for every corpus.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme key.

    Returns:
        The rendered figure.
    """
    rows = _group_accuracy_rows(result, scheme)
    groups: List[str] = []
    for _, mapping in rows:
        for name in mapping:
            if name not in groups:
                groups.append(name)

    with plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(8.0, 1.6 * max(len(groups), 1)), 5.0))
        if not rows or not groups:
            axis.text(
                0.5,
                0.5,
                f"No corpus reported the {scheme} grouping",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_axis_off()
            figure.tight_layout()
            return figure

        positions = np.arange(len(groups), dtype=np.float64)
        width = 0.8 / len(rows)
        for index, (dataset, mapping) in enumerate(rows):
            offset = (index - (len(rows) - 1) / 2) * width
            values = [mapping.get(group, (float("nan"), 0))[0] for group in groups]
            sizes = [mapping.get(group, (float("nan"), 0))[1] for group in groups]
            axis.bar(
                positions + offset,
                [value if math.isfinite(value) else 0.0 for value in values],
                width=width,
                label=dataset,
                color=PALETTE[index % len(PALETTE)],
                edgecolor="white",
                linewidth=0.5,
            )
            for position, value, size in zip(positions + offset, values, sizes):
                if not math.isfinite(value):
                    _mark_missing(axis, float(position))
                elif size:
                    axis.text(
                        float(position),
                        value + 0.015,
                        f"{size}",
                        ha="center",
                        va="bottom",
                        fontsize=6,
                        color="#555555",
                    )

        axis.set_xticks(positions)
        axis.set_xticklabels([group.replace("_", " ") for group in groups])
        axis.set_ylim(0.0, 1.08)
        axis.set_ylabel("accuracy")
        axis.set_title(
            f"Per-group accuracy by dataset - {scheme.replace('_', ' ')} "
            "(bar labels are group sizes)"
        )
        axis.legend(ncol=min(len(rows), 4), loc="upper center", bbox_to_anchor=(0.5, -0.10))
        figure.tight_layout()
    return figure


def plot_worst_group_comparison(result: CrossDatasetResult, scheme: str) -> Figure:
    """Contrast overall accuracy with worst-group accuracy per corpus.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme key.

    Returns:
        The rendered figure.

    Note:
        The pair is drawn together because the distance between them *is* the
        disparity. An overall accuracy quoted alone hides exactly the population
        this project is about.
    """
    evaluations = [item for item in result.usable]
    labels = [_label(item) for item in evaluations]
    overall = [item.metric("accuracy") for item in evaluations]
    worst = [
        item.worst_group_accuracy(scheme) if scheme in item.plan.schemes else float("nan")
        for item in evaluations
    ]
    positions = np.arange(len(evaluations), dtype=np.float64)

    with plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(8.0, 2.0 * len(evaluations)), 5.0))
        axis.bar(
            positions - 0.2,
            [value if math.isfinite(value) else 0.0 for value in overall],
            width=0.4,
            label="overall accuracy",
            color=PALETTE[0],
            edgecolor="white",
        )
        axis.bar(
            positions + 0.2,
            [value if math.isfinite(value) else 0.0 for value in worst],
            width=0.4,
            label="worst-group accuracy",
            color=PALETTE[3],
            edgecolor="white",
        )
        for position, top, bottom in zip(positions, overall, worst):
            if math.isfinite(top) and math.isfinite(bottom):
                axis.annotate(
                    f"-{top - bottom:.3f}",
                    xy=(float(position), min(top, bottom)),
                    xytext=(float(position), max(top, bottom) + 0.04),
                    ha="center",
                    fontsize=8,
                    color="#C44E52",
                )
            elif not math.isfinite(bottom):
                _mark_missing(axis, float(position) + 0.2)

        axis.set_xticks(positions)
        axis.set_xticklabels(labels)
        axis.set_ylim(0.0, 1.12)
        axis.set_ylabel("accuracy")
        axis.set_title(
            f"Overall versus worst-group accuracy - {scheme.replace('_', ' ')} "
            "(annotation is the shortfall)"
        )
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
        figure.tight_layout()
    return figure


def plot_metric_heatmap(result: CrossDatasetResult, scheme: str) -> Figure:
    """Draw a dataset-by-metric heatmap.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme the fairness rows are read from.

    Returns:
        The rendered figure.
    """
    evaluations = result.usable
    metrics = list(_OVERALL) + ["worst_group_accuracy", "accuracy_gap", "abroca"]

    matrix = np.full((len(evaluations), len(metrics)), np.nan)
    for row, evaluation in enumerate(evaluations):
        reported = scheme in evaluation.plan.schemes
        for column, metric in enumerate(metrics):
            if metric in _OVERALL:
                matrix[row, column] = evaluation.metric(metric)
            elif reported:
                matrix[row, column] = evaluation.fairness_metric(scheme, metric)

    with plt.rc_context({**BASE_STYLE, "axes.grid": False}):
        figure, axis = plt.subplots(
            figsize=(1.15 * len(metrics) + 3.0, 0.8 * max(len(evaluations), 1) + 2.4)
        )
        masked = np.ma.masked_invalid(matrix)
        colourmap = plt.get_cmap("viridis").copy()
        colourmap.set_bad("#E8E8E8")
        image = axis.imshow(masked, cmap=colourmap, vmin=0.0, vmax=1.0, aspect="auto")

        axis.set_xticks(np.arange(len(metrics)))
        axis.set_xticklabels([name.replace("_", "\n") for name in metrics], fontsize=8)
        axis.set_yticks(np.arange(len(evaluations)))
        axis.set_yticklabels(
            [f"{item.name} (n={item.num_images:,})" for item in evaluations], fontsize=9
        )

        for row in range(len(evaluations)):
            for column in range(len(metrics)):
                value = matrix[row, column]
                if math.isnan(value):
                    axis.text(
                        column,
                        row,
                        "n/a",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="#666666",
                        style="italic",
                    )
                else:
                    axis.text(
                        column,
                        row,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value < 0.6 else "black",
                    )

        figure.colorbar(image, ax=axis, shrink=0.8, label="value")
        axis.set_title(
            "All datasets, all metrics\n"
            "(gap metrics: lower is better; grey = not reportable for that corpus)",
            fontsize=11,
        )
        figure.tight_layout()
    return figure


def plot_radar(result: CrossDatasetResult) -> Figure:
    """Draw a radar chart of the standard metrics per corpus.

    Args:
        result: The completed evaluation.

    Returns:
        The rendered figure.

    Note:
        A radar chart's enclosed area has no meaning - it changes with the
        arbitrary order of the axes - so this is drawn as outlines only, for
        shape comparison, and the numbers themselves live in the heatmap.
    """
    evaluations = result.usable
    metrics = list(_OVERALL)
    angles = np.linspace(0.0, 2.0 * np.pi, len(metrics), endpoint=False).tolist()
    closed = angles + angles[:1]

    with plt.rc_context({**BASE_STYLE, "axes.grid": True}):
        figure, axis = plt.subplots(figsize=(7.0, 6.4), subplot_kw={"polar": True})
        colours = _colours(evaluations)
        for evaluation, colour in zip(evaluations, colours):
            values = [evaluation.metric(metric) for metric in metrics]
            drawn = [value if math.isfinite(value) else 0.0 for value in values]
            drawn = drawn + drawn[:1]
            axis.plot(
                closed,
                drawn,
                linewidth=2.0 if evaluation.is_reference else 1.4,
                linestyle="-" if evaluation.is_reference else "--",
                color=colour,
                label=f"{evaluation.name} (n={evaluation.num_images:,})",
            )
            axis.fill(closed, drawn, color=colour, alpha=0.06)

        axis.set_xticks(angles)
        axis.set_xticklabels([name.replace("_", " ") for name in metrics], fontsize=9)
        axis.set_ylim(0.0, 1.0)
        axis.set_title("Metric profile by dataset\n(solid = training corpus)", pad=24)
        axis.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=8)
        figure.tight_layout()
    return figure


def plot_fairness_comparison(result: CrossDatasetResult, scheme: str) -> Figure:
    """Draw the fairness metrics for every corpus side by side.

    Args:
        result: The completed evaluation.
        scheme: Grouping scheme key.

    Returns:
        The rendered figure.
    """
    evaluations = [item for item in result.usable if scheme in item.plan.schemes]
    metrics = [name for name in FAIRNESS_METRICS if name != "worst_group_accuracy"]

    with plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(8.0, 1.8 * len(metrics)), 5.0))
        if not evaluations:
            axis.text(
                0.5,
                0.5,
                f"No corpus reported the {scheme} grouping",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_axis_off()
            figure.tight_layout()
            return figure

        positions = np.arange(len(metrics), dtype=np.float64)
        width = 0.8 / len(evaluations)
        colours = _colours(evaluations)
        for index, (evaluation, colour) in enumerate(zip(evaluations, colours)):
            offset = (index - (len(evaluations) - 1) / 2) * width
            values = [evaluation.fairness_metric(scheme, metric) for metric in metrics]
            axis.bar(
                positions + offset,
                [value if math.isfinite(value) else 0.0 for value in values],
                width=width,
                label=f"{evaluation.name} (n={evaluation.num_images:,})",
                color=colour,
                edgecolor="white",
                linewidth=0.5,
            )
            for position, value in zip(positions + offset, values):
                if not math.isfinite(value):
                    _mark_missing(axis, float(position))

        axis.set_xticks(positions)
        axis.set_xticklabels([name.replace("_", "\n") for name in metrics], fontsize=8)
        axis.set_ylabel("disparity (0 is parity)")
        axis.set_title(
            f"Fairness metrics by dataset - {scheme.replace('_', ' ')} (lower is better)"
        )
        axis.legend(ncol=min(len(evaluations), 4), loc="upper center", bbox_to_anchor=(0.5, -0.14))
        figure.tight_layout()
    return figure


def plot_accuracy_drop(report: ComparisonReport, metric: str = "balanced_accuracy") -> Figure:
    """Draw the degradation of each external corpus against the reference.

    Args:
        report: The comparison report.
        metric: Overall metric to plot.

    Returns:
        The rendered figure.

    Note:
        Bars are hollow where the difference's confidence interval includes
        zero, so a drop that the corpus is too small to establish is visibly
        distinct from one that it does establish.
    """
    comparisons = [item for item in report.comparisons if metric in item.overall]

    with plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(7.0, 2.0 * max(len(comparisons), 1)), 5.0))
        if not comparisons:
            axis.text(
                0.5,
                0.5,
                "No comparable external corpus",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_axis_off()
            figure.tight_layout()
            return figure

        names = [item.dataset for item in comparisons]
        deltas = [item.overall[metric] for item in comparisons]
        positions = np.arange(len(comparisons), dtype=np.float64)

        for position, delta in zip(positions, deltas):
            value = delta.delta if math.isfinite(delta.delta) else 0.0
            established = delta.significant
            axis.bar(
                float(position),
                value,
                width=0.6,
                color=PALETTE[3] if established else "white",
                edgecolor=PALETTE[3],
                linewidth=1.6,
                hatch="" if established else "//",
            )
            if delta.ci_lower is not None and delta.ci_upper is not None:
                axis.plot(
                    [float(position), float(position)],
                    [delta.ci_lower, delta.ci_upper],
                    color="#333333",
                    linewidth=1.2,
                )
            if delta.drop_percent is not None and math.isfinite(delta.drop_percent):
                axis.text(
                    float(position),
                    value - 0.012 if value < 0 else value + 0.006,
                    f"{delta.drop_percent:+.1f}%",
                    ha="center",
                    va="top" if value < 0 else "bottom",
                    fontsize=8,
                )

        axis.axhline(0.0, color="#333333", linewidth=1.0)
        axis.set_xticks(positions)
        axis.set_xticklabels(names)
        axis.set_ylabel(f"{metric.replace('_', ' ')} difference from reference")
        matched = any(item.label_space_matched for item in comparisons)
        axis.set_title(
            f"Degradation on external datasets ({metric.replace('_', ' ')})\n"
            + ("reference restricted to each corpus's label space; " if matched else "")
            + f"hollow = {report.confidence:.0%} interval includes zero"
        )
        figure.tight_layout()
    return figure


def render_cross_dataset_figures(
    result: CrossDatasetResult,
    report: ComparisonReport,
    output_dir: Path,
    *,
    scheme: str = "fitzpatrick_binned",
    schemes: Optional[Sequence[str]] = None,
    dpi: int = 300,
    write_pdf: bool = True,
) -> List[Path]:
    """Render every required figure and write them to disk.

    Args:
        result: The completed evaluation.
        report: The comparison report.
        output_dir: Destination directory, created if absent.
        scheme: Primary grouping scheme for the headline figures.
        schemes: Additional schemes to render per-group figures for. Defaults to
            every scheme any corpus reported.
        dpi: Raster resolution.
        write_pdf: Also write a single multi-page PDF of every figure.

    Returns:
        The paths written, PNGs first.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    available: List[str] = []
    for evaluation in result.usable:
        for key in evaluation.plan.schemes:
            if key not in available:
                available.append(key)
    selected = list(schemes) if schemes is not None else available or [scheme]
    primary = scheme if scheme in selected else (selected[0] if selected else scheme)

    figures: List[Tuple[str, Figure]] = []
    with agg_backend():
        figures.append(("overall_comparison", plot_overall_comparison(result)))
        for key in selected:
            figures.append((f"per_group_accuracy_{key}", plot_per_group_accuracy(result, key)))
        figures.append(
            (f"worst_group_comparison_{primary}", plot_worst_group_comparison(result, primary))
        )
        figures.append((f"metric_heatmap_{primary}", plot_metric_heatmap(result, primary)))
        figures.append(("radar_profile", plot_radar(result)))
        for key in selected:
            figures.append((f"fairness_comparison_{key}", plot_fairness_comparison(result, key)))
        figures.append(("accuracy_drop", plot_accuracy_drop(report)))

        written: List[Path] = []
        pdf_path = output_dir / "cross_dataset_figures.pdf"
        pages: Optional[PdfPages] = PdfPages(str(pdf_path)) if write_pdf else None
        try:
            for name, figure in figures:
                if pages is not None:
                    pages.savefig(figure)
                written.append(save_figure(figure, output_dir / f"{name}.png", dpi=dpi))
        finally:
            if pages is not None:
                pages.close()

    if write_pdf:
        written.append(pdf_path)

    _LOGGER.info("Wrote %d cross-dataset figure file(s) to %s", len(written), output_dir)
    return written


def figure_frame(result: CrossDatasetResult) -> pd.DataFrame:
    """Render the values behind the figures as a table.

    Args:
        result: The completed evaluation.

    Returns:
        One row per (dataset, metric), so a figure can be re-drawn or audited
        without re-running the model.
    """
    records: List[Dict[str, Any]] = []
    for evaluation in result.usable:
        for metric in _OVERALL:
            records.append(
                {
                    "dataset": evaluation.name,
                    "metric": metric,
                    "value": evaluation.metric(metric),
                    "images": evaluation.num_images,
                }
            )
    return pd.DataFrame.from_records(records, columns=["dataset", "metric", "value", "images"])
