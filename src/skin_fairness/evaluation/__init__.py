"""Metrics and their CSV and figure artefacts.

This milestone reports overall and per-class classification metrics. The saved
predictions carry the skin-tone group of every sample, so the group-conditional
fairness metrics of Milestone 5 can be computed without retraining.
"""

from __future__ import annotations

from skin_fairness.evaluation.metrics import (
    EvaluationResult,
    MetricsError,
    compute_metrics,
    confusion_frame,
    history_frame,
    metrics_frame,
    per_class_frame,
    predictions_frame,
    summarise,
    write_tables,
)
from skin_fairness.evaluation.plots import (
    plot_confusion_matrix,
    plot_learning_rate,
    plot_per_class_metrics,
    plot_training_curves,
    render_training_figures,
)

__all__ = [
    "compute_metrics",
    "EvaluationResult",
    "MetricsError",
    "summarise",
    "metrics_frame",
    "per_class_frame",
    "confusion_frame",
    "history_frame",
    "predictions_frame",
    "write_tables",
    "render_training_figures",
    "plot_training_curves",
    "plot_confusion_matrix",
    "plot_per_class_metrics",
    "plot_learning_rate",
]
