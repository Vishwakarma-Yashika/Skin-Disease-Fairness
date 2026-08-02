"""Fairness measurement across skin tones.

This package measures disparity; it applies no mitigation. Every result is
reported at two granularities from the same predictions - the six Fitzpatrick
types and the light / medium / dark bins - because the two answer different
questions and a study that reports only one can reach a conclusion its own data
does not support.

Typical use::

    from skin_fairness import load_config
    from skin_fairness.fairness import FairnessEvaluator, load_predictions

    config = load_config("configs/experiment/baseline_efficientnet_b0_three_class.yaml")
    frame = load_predictions(run / "predictions" / "predictions_test.csv")
    report = FairnessEvaluator(config).evaluate_frame(frame)

    report.scheme("fitzpatrick_binned").metrics["equal_opportunity_difference"].value

Adding a metric requires one decorated function - see
:mod:`skin_fairness.fairness.registry`.
"""

from __future__ import annotations

# Importing the metric implementations is what populates the registry, so a
# bare `import skin_fairness.fairness` is enough to make every metric available.
from skin_fairness.fairness import metrics as _metrics  # noqa: F401
from skin_fairness.fairness.abroca import (
    AbrocaError,
    AbrocaResult,
    abroca_between,
    abroca_by_group,
    positive_labels,
    positive_scores,
    roc_on_grid,
)
from skin_fairness.fairness.evaluator import (
    ConfidenceInterval,
    FairnessEvaluationError,
    FairnessEvaluator,
    FairnessReport,
    SchemeReport,
    load_predictions,
)
from skin_fairness.fairness.groups import (
    GroupingScheme,
    binned_scheme,
    build_grouping_schemes,
    six_type_scheme,
)
from skin_fairness.fairness.metrics import (
    GroupContext,
    GroupStats,
    build_group_stats,
    expected_calibration_error,
)
from skin_fairness.fairness.plots import render_fairness_figures
from skin_fairness.fairness.registry import (
    FairnessMetricError,
    FairnessValue,
    MetricKey,
    compute_metric,
    describe_metric,
    metric_direction,
    register_metric,
    registered_metrics,
    unregister_metric,
)
from skin_fairness.fairness.reports import (
    FairnessReportError,
    fairness_metrics_frame,
    group_metrics_frame,
    per_group_metric_frame,
    render_markdown,
    write_fairness_reports,
)

__all__ = [
    # Evaluation
    "FairnessEvaluator",
    "FairnessReport",
    "SchemeReport",
    "ConfidenceInterval",
    "FairnessEvaluationError",
    "load_predictions",
    # Grouping
    "GroupingScheme",
    "build_grouping_schemes",
    "six_type_scheme",
    "binned_scheme",
    # Per-group statistics
    "GroupStats",
    "GroupContext",
    "build_group_stats",
    "expected_calibration_error",
    # Registry
    "register_metric",
    "unregister_metric",
    "compute_metric",
    "registered_metrics",
    "metric_direction",
    "describe_metric",
    "FairnessValue",
    "FairnessMetricError",
    "MetricKey",
    # ABROCA
    "abroca_by_group",
    "abroca_between",
    "roc_on_grid",
    "positive_scores",
    "positive_labels",
    "AbrocaResult",
    "AbrocaError",
    # Reporting
    "write_fairness_reports",
    "render_markdown",
    "group_metrics_frame",
    "fairness_metrics_frame",
    "per_group_metric_frame",
    "render_fairness_figures",
    "FairnessReportError",
]
