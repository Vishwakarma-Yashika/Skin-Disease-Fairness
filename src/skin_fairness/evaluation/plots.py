"""Publication-quality figures for a training run.

Four figures are produced:

1. **Training curves** - loss and the monitored metric per epoch, with the
   selected checkpoint marked, so over-fitting and the selection point are
   visible together.
2. **Confusion matrix** - counts and row-normalised recall per class.
3. **Per-class metrics** - precision, recall and F1 side by side, annotated with
   support, because a recall of 1.00 on a class with four samples must not read
   like a recall of 1.00 on a class with four hundred.
4. **Learning rate** - the realised schedule, which is the quickest way to see
   that a warm-up or restart behaved as configured.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from skin_fairness.evaluation.metrics import EvaluationResult
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.plotting import BASE_STYLE, PALETTE, agg_backend, save_figure

__all__ = [
    "plot_training_curves",
    "plot_confusion_matrix",
    "plot_per_class_metrics",
    "plot_learning_rate",
    "render_training_figures",
]

_LOGGER = get_logger(__name__)


def plot_training_curves(
    history: Sequence[Mapping[str, Any]],
    monitor: str = "val/balanced_accuracy",
    *,
    best_epoch: Optional[int] = None,
) -> Optional[Figure]:
    """Draw loss and the monitored metric against epoch.

    Args:
        history: Per-epoch records.
        monitor: Metric key that drives checkpoint selection.
        best_epoch: Epoch of the selected checkpoint, marked on the plot.

    Returns:
        The figure, or ``None`` when the history is empty.
    """
    if not history:
        return None

    epochs = [int(record.get("epoch", index)) for index, record in enumerate(history)]
    with agg_backend(), plt.rc_context(BASE_STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

        for key, colour, label in (
            ("train/loss", PALETTE[0], "train"),
            ("val/loss", PALETTE[3], "validation"),
        ):
            values = [record.get(key) for record in history]
            if any(value is not None for value in values):
                axes[0].plot(epochs, values, marker="o", markersize=3, color=colour, label=label)
        axes[0].set_title("loss")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("loss")
        axes[0].legend()

        values = [record.get(monitor) for record in history]
        if any(value is not None for value in values):
            axes[1].plot(epochs, values, marker="o", markersize=3, color=PALETTE[2])
            finite = [value for value in values if value is not None and np.isfinite(value)]
            if best_epoch is not None and finite:
                axes[1].axvline(best_epoch, color=PALETTE[1], linestyle="--", linewidth=1.2)
                axes[1].annotate(
                    f"selected (epoch {best_epoch})",
                    (best_epoch, max(finite)),
                    textcoords="offset points",
                    xytext=(6, -12),
                    fontsize=8,
                    color=PALETTE[1],
                )
        axes[1].set_title(monitor)
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel(monitor.split("/")[-1])

        figure.tight_layout()
        return figure


def plot_confusion_matrix(result: EvaluationResult, *, normalise: bool = True) -> Figure:
    """Draw the confusion matrix.

    Args:
        result: Evaluation result carrying the matrix.
        normalise: Colour cells by row-normalised recall rather than raw counts.

    Returns:
        The rendered figure.

    Note:
        Colour comes from the row-normalised values but the annotation shows the
        raw count alongside the percentage. Colouring by raw count on an
        imbalanced corpus makes every rare class look identical regardless of how
        well it is classified.
    """
    matrix = result.confusion.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = matrix / matrix.sum(axis=1, keepdims=True)
    rates = np.nan_to_num(rates)
    shown = rates if normalise else matrix

    names = list(result.class_names)
    with agg_backend(), plt.rc_context({**BASE_STYLE, "axes.grid": False}):
        size = max(4.0, 0.85 * len(names) + 2.5)
        figure, axis = plt.subplots(figsize=(size + 1.0, size))
        image = axis.imshow(shown, cmap="Blues", vmin=0.0, vmax=1.0 if normalise else shown.max())

        axis.set_xticks(range(len(names)), labels=names)
        axis.set_yticks(range(len(names)), labels=names)
        axis.set_xlabel("predicted")
        axis.set_ylabel("true")
        if max((len(name) for name in names), default=0) > 10:
            plt.setp(axis.get_xticklabels(), rotation=30, ha="right")

        threshold = (1.0 if normalise else shown.max()) * 0.55
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                count = int(matrix[row, column])
                text = f"{count:,}\n{rates[row, column]:.0%}" if normalise else f"{count:,}"
                axis.text(
                    column,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if shown[row, column] > threshold else "#222222",
                )

        axis.set_title(f"{result.split}: confusion matrix (n={result.num_samples:,})")
        figure.colorbar(image, ax=axis, shrink=0.8, label="recall" if normalise else "count")
        figure.tight_layout()
        return figure


def plot_per_class_metrics(result: EvaluationResult) -> Figure:
    """Draw precision, recall and F1 per class.

    Args:
        result: Evaluation result.

    Returns:
        The rendered figure, with each class annotated by its support.
    """
    names = list(result.class_names)
    metrics = ("precision", "recall", "f1")
    positions = np.arange(len(names), dtype=np.float64)
    width = 0.26

    with agg_backend(), plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(max(6.0, 1.3 * len(names) + 2.5), 4.4))
        for index, metric in enumerate(metrics):
            values = [result.per_class[name][metric] for name in names]
            axis.bar(
                positions + (index - 1) * width,
                values,
                width=width,
                label=metric,
                color=PALETTE[index],
                edgecolor="none",
            )

        axis.set_xticks(
            positions,
            labels=[f"{name}\n(n={result.support.get(name, 0):,})" for name in names],
        )
        axis.set_ylim(0.0, 1.05)
        axis.set_ylabel("score")
        axis.set_title(f"{result.split}: per-class metrics")
        axis.legend(ncols=3, loc="upper right")
        figure.tight_layout()
        return figure


def plot_learning_rate(history: Sequence[Mapping[str, Any]]) -> Optional[Figure]:
    """Draw the realised learning-rate schedule.

    Args:
        history: Per-epoch records carrying ``learning_rate``.

    Returns:
        The figure, or ``None`` when no learning rate was recorded.
    """
    values = [record.get("learning_rate") for record in history]
    if not history or all(value is None for value in values):
        return None

    points = [
        (int(record.get("epoch", index)), float(record["learning_rate"]))
        for index, record in enumerate(history)
        if record.get("learning_rate") is not None
    ]
    with agg_backend(), plt.rc_context(BASE_STYLE):
        figure, axis = plt.subplots(figsize=(6.5, 3.6))
        axis.plot(
            [item[0] for item in points],
            [item[1] for item in points],
            marker="o",
            markersize=3,
            color=PALETTE[4],
        )
        axis.set_xlabel("epoch")
        axis.set_ylabel("learning rate")
        axis.set_title("learning-rate schedule")
        axis.set_yscale("log")
        figure.tight_layout()
        return figure


def render_training_figures(
    results: Sequence[EvaluationResult],
    output_dir: Path,
    *,
    history: Sequence[Mapping[str, Any]] = (),
    monitor: str = "val/balanced_accuracy",
    best_epoch: Optional[int] = None,
    dpi: int = 300,
    fmt: str = "png",
) -> List[Path]:
    """Render and save every figure for a run.

    Args:
        results: Evaluation results, one per split.
        output_dir: Destination directory.
        history: Per-epoch training history.
        monitor: Metric that drove checkpoint selection.
        best_epoch: Epoch of the selected checkpoint.
        dpi: Output resolution.
        fmt: File extension.

    Returns:
        The paths written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    curves = plot_training_curves(history, monitor, best_epoch=best_epoch)
    if curves is not None:
        written.append(save_figure(curves, output_dir / f"training_curves.{fmt}", dpi))

    schedule = plot_learning_rate(history)
    if schedule is not None:
        written.append(save_figure(schedule, output_dir / f"learning_rate.{fmt}", dpi))

    for result in results:
        written.append(
            save_figure(
                plot_confusion_matrix(result),
                output_dir / f"confusion_matrix_{result.split}.{fmt}",
                dpi,
            )
        )
        written.append(
            save_figure(
                plot_per_class_metrics(result),
                output_dir / f"per_class_metrics_{result.split}.{fmt}",
                dpi,
            )
        )

    _LOGGER.info("Wrote %d figure(s) to %s", len(written), output_dir)
    return written
