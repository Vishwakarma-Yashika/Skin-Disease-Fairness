r"""Publication-quality fairness figures.

Five figures per grouping scheme:

1. **Per-group metrics** - grouped bars, annotated with sample size, so a high
   score on a group of twelve cannot be read as a high score.
2. **Disparity summary** - every fairness metric with its bootstrap interval,
   with a zero line. A bar whose interval crosses zero is drawn hollow, because
   the single most common misreading of a fairness table is treating an
   indistinguishable gap as a finding.
3. **ROC curves per group** - the curves ABROCA integrates between, with the
   shaded area shown rather than only summarised.
4. **Rate comparison** - TPR and FPR side by side, which is what equalized odds
   is actually about.
5. **Calibration** - reliability by group, since a model can be accurate and
   still systematically over-confident on darker skin.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from skin_fairness.fairness.abroca import abroca_by_group, positive_labels, positive_scores
from skin_fairness.fairness.evaluator import FairnessReport, SchemeReport
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.plotting import BASE_STYLE, PALETTE, agg_backend, save_figure

__all__ = [
    "plot_group_metrics",
    "plot_disparities",
    "plot_group_roc",
    "plot_rate_comparison",
    "plot_calibration",
    "render_fairness_figures",
]

_LOGGER = get_logger(__name__)

#: Standard metrics drawn in the per-group figure.
_GROUP_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "mcc")


def _labels(scheme: SchemeReport) -> List[str]:
    r"""Build axis labels carrying each group's sample size.

    Args:
        scheme: The scheme report.

    Returns:
        Labels of the form ``"Dark (V-VI)\\n(n=214)"``. The size is part of the
        label rather than a footnote because it is what stops a reader
        over-interpreting a thin group.
    """
    return [f"{item.display}\n(n={item.size:,})" for item in scheme.stats]


def plot_group_metrics(scheme: SchemeReport) -> Figure:
    """Draw the standard metrics for every group.

    Args:
        scheme: The scheme report.

    Returns:
        The rendered figure.
    """
    names = _labels(scheme)
    positions = np.arange(len(names), dtype=np.float64)
    width = 0.8 / max(len(_GROUP_METRICS), 1)

    with agg_backend(), plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(7.0, 1.7 * len(names) + 3.0), 4.6))
        for index, metric in enumerate(_GROUP_METRICS):
            values = [getattr(item, metric) for item in scheme.stats]
            drawn = [value if math.isfinite(value) else 0.0 for value in values]
            axis.bar(
                positions + (index - (len(_GROUP_METRICS) - 1) / 2) * width,
                drawn,
                width=width,
                label=metric.replace("_", " "),
                color=PALETTE[index % len(PALETTE)],
                edgecolor="none",
            )

        for index, item in enumerate(scheme.stats):
            if item.low_support:
                axis.axvspan(index - 0.45, index + 0.45, color="#C44E52", alpha=0.07)

        axis.set_xticks(positions, labels=names)
        axis.set_ylim(-0.05, 1.05)
        axis.axhline(0.0, color="#666666", linewidth=0.8)
        axis.set_ylabel("score")
        axis.set_title(f"{scheme.split}: metrics by {scheme.scheme.label.lower()}")
        axis.legend(ncols=len(_GROUP_METRICS), fontsize=8, loc="lower right")
        figure.tight_layout()
        return figure


def plot_disparities(scheme: SchemeReport) -> Figure:
    """Draw every fairness metric with its confidence interval.

    Args:
        scheme: The scheme report.

    Returns:
        The rendered figure. Bars whose interval spans zero are hollow, marking
        them as not distinguishable from parity.
    """
    entries = [
        (name, value)
        for name, value in scheme.metrics.items()
        if math.isfinite(value.value) and not value.higher_is_better
    ]
    entries.sort(key=lambda item: item[1].value, reverse=True)

    with agg_backend(), plt.rc_context({**BASE_STYLE, "axes.grid.axis": "x"}):
        figure, axis = plt.subplots(figsize=(7.5, max(3.0, 0.45 * len(entries) + 1.8)))
        if not entries:
            axis.text(0.5, 0.5, "no disparity metric could be computed", ha="center")
            axis.set_axis_off()
            figure.tight_layout()
            return figure

        positions = np.arange(len(entries), dtype=np.float64)
        for offset, (name, value) in enumerate(entries):
            interval = scheme.intervals.get(name)
            indistinct = interval is not None and interval.spans_zero
            axis.barh(
                offset,
                value.value,
                color="none" if indistinct else PALETTE[3],
                edgecolor=PALETTE[3],
                hatch="///" if indistinct else None,
                height=0.62,
            )
            if interval is not None:
                axis.plot(
                    [interval.lower, interval.upper],
                    [offset, offset],
                    color="#333333",
                    linewidth=1.4,
                    solid_capstyle="butt",
                )

        axis.axvline(0.0, color="#666666", linewidth=1.0)
        axis.set_yticks(positions, labels=[name.replace("_", " ") for name, _ in entries])
        axis.invert_yaxis()
        axis.set_xlabel("disparity (0 = parity)")
        axis.set_title(
            f"{scheme.split}: disparities by {scheme.scheme.label.lower()}\n"
            "hollow = interval spans zero",
            fontsize=11,
        )
        figure.tight_layout()
        return figure


def plot_group_roc(
    scheme: SchemeReport,
    targets: np.ndarray,
    probabilities: np.ndarray,
    codes: np.ndarray,
    positive_indices: Sequence[int],
    reference: Optional[str] = None,
) -> Optional[Figure]:
    """Draw each group's ROC curve and shade the ABROCA area.

    Args:
        scheme: The scheme report.
        targets: Integer ground truth.
        probabilities: Class probabilities.
        codes: Group index per sample.
        positive_indices: Class indices forming the positive set.
        reference: Baseline group name.

    Returns:
        The rendered figure, or ``None`` when no group has both classes.
    """
    try:
        result = abroca_by_group(
            labels=positive_labels(targets, positive_indices),
            scores=positive_scores(probabilities, positive_indices),
            group_codes=codes,
            group_names=scheme.scheme.group_names,
            reference=reference,
        )
    except Exception as error:  # noqa: BLE001 - a missing curve must not kill the report
        _LOGGER.warning("Skipping the ROC figure: %s", error)
        return None

    display = {item.name: item.display for item in scheme.stats}
    with agg_backend(), plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(5.8, 5.4))
        grid = result.grid
        baseline = result.curves[result.reference][1]

        for index, (name, (_, curve)) in enumerate(sorted(result.curves.items())):
            is_reference = name == result.reference
            axis.plot(
                grid,
                curve,
                color=PALETTE[index % len(PALETTE)],
                linewidth=2.2 if is_reference else 1.6,
                linestyle="-" if is_reference else "--",
                label=(
                    f"{display.get(name, name)}"
                    + (
                        " (reference)"
                        if is_reference
                        else f"  ABROCA={result.per_group.get(name, float('nan')):.3f}"
                    )
                ),
            )
            if not is_reference:
                axis.fill_between(
                    grid, baseline, curve, color=PALETTE[index % len(PALETTE)], alpha=0.12
                )

        axis.plot([0, 1], [0, 1], color="#999999", linewidth=0.8, linestyle=":")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("false positive rate")
        axis.set_ylabel("true positive rate")
        axis.set_title(f"{scheme.split}: ROC by {scheme.scheme.label.lower()}")
        axis.legend(fontsize=8, loc="lower right")
        figure.tight_layout()
        return figure


def plot_rate_comparison(scheme: SchemeReport) -> Figure:
    """Draw true- and false-positive rates side by side.

    Args:
        scheme: The scheme report.

    Returns:
        The rendered figure. Equalized odds requires both bars to match across
        groups, so showing them together is what makes the constraint legible.
    """
    names = _labels(scheme)
    positions = np.arange(len(names), dtype=np.float64)

    with agg_backend(), plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(6.5, 1.6 * len(names) + 2.5), 4.2))
        for index, (metric, label) in enumerate((("tpr", "TPR"), ("fpr", "FPR"))):
            values = [getattr(item, metric) for item in scheme.stats]
            drawn = [value if math.isfinite(value) else 0.0 for value in values]
            bars = axis.bar(
                positions + (index - 0.5) * 0.36,
                drawn,
                width=0.36,
                label=label,
                color=PALETTE[index * 3],
                edgecolor="none",
            )
            for bar, value in zip(bars, values):
                if not math.isfinite(value):
                    axis.text(
                        bar.get_x() + bar.get_width() / 2,
                        0.02,
                        "n/a",
                        ha="center",
                        fontsize=7,
                        color="#B00020",
                        rotation=90,
                    )

        axis.set_xticks(positions, labels=names)
        axis.set_ylim(0, 1.05)
        axis.set_ylabel("rate")
        axis.set_title(
            f"{scheme.split}: true- and false-positive rate by " f"{scheme.scheme.label.lower()}"
        )
        axis.legend()
        figure.tight_layout()
        return figure


def plot_calibration(scheme: SchemeReport) -> Figure:
    """Draw calibration error and mean confidence per group.

    Args:
        scheme: The scheme report.

    Returns:
        The rendered figure, comparing each group's mean confidence with its
        accuracy - the gap between the two is over- or under-confidence.
    """
    names = _labels(scheme)
    positions = np.arange(len(names), dtype=np.float64)

    with agg_backend(), plt.rc_context(BASE_STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

        errors = [
            item.calibration_error if math.isfinite(item.calibration_error) else 0.0
            for item in scheme.stats
        ]
        axes[0].bar(positions, errors, color=PALETTE[5], edgecolor="none")
        axes[0].set_xticks(positions, labels=names)
        axes[0].set_ylabel("expected calibration error")
        axes[0].set_title("calibration error (lower is better)")

        confidence = [item.mean_confidence for item in scheme.stats]
        accuracy = [item.accuracy for item in scheme.stats]
        axes[1].bar(
            positions - 0.18,
            confidence,
            width=0.36,
            label="mean confidence",
            color=PALETTE[0],
            edgecolor="none",
        )
        axes[1].bar(
            positions + 0.18,
            accuracy,
            width=0.36,
            label="accuracy",
            color=PALETTE[2],
            edgecolor="none",
        )
        axes[1].set_xticks(positions, labels=names)
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("confidence vs accuracy")
        axes[1].legend(fontsize=8)

        figure.suptitle(f"{scheme.split}: calibration by {scheme.scheme.label.lower()}", y=1.02)
        figure.tight_layout()
        return figure


def render_fairness_figures(
    report: FairnessReport,
    output_dir: Path,
    *,
    targets: Optional[np.ndarray] = None,
    probabilities: Optional[np.ndarray] = None,
    codes_by_scheme: Optional[Dict[str, np.ndarray]] = None,
    positive_indices: Sequence[int] = (),
    reference: Optional[str] = None,
    dpi: int = 300,
    fmt: str = "png",
) -> List[Path]:
    """Render and save every fairness figure.

    Args:
        report: The fairness report.
        output_dir: Destination directory.
        targets: Integer ground truth, required for the ROC figure.
        probabilities: Class probabilities, required for the ROC figure.
        codes_by_scheme: Group codes per scheme key, required for the ROC figure.
        positive_indices: Class indices forming the positive set.
        reference: ABROCA baseline group.
        dpi: Output resolution.
        fmt: File extension.

    Returns:
        The paths written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for scheme in report.schemes:
        key = scheme.scheme.key
        stem = f"{key}_{scheme.split}"

        written.append(
            save_figure(plot_group_metrics(scheme), output_dir / f"group_metrics_{stem}.{fmt}", dpi)
        )
        written.append(
            save_figure(plot_disparities(scheme), output_dir / f"disparities_{stem}.{fmt}", dpi)
        )
        written.append(
            save_figure(plot_rate_comparison(scheme), output_dir / f"rates_{stem}.{fmt}", dpi)
        )
        written.append(
            save_figure(plot_calibration(scheme), output_dir / f"calibration_{stem}.{fmt}", dpi)
        )

        if targets is not None and probabilities is not None and codes_by_scheme is not None:
            codes = codes_by_scheme.get(key)
            if codes is not None:
                curve = plot_group_roc(
                    scheme, targets, probabilities, codes, positive_indices, reference
                )
                if curve is not None:
                    written.append(save_figure(curve, output_dir / f"roc_{stem}.{fmt}", dpi))

    _LOGGER.info("Wrote %d fairness figure(s) to %s", len(written), output_dir)
    return written
