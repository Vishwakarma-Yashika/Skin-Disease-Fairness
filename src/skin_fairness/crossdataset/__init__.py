"""Cross-dataset baseline evaluation.

One trained checkpoint is scored on the training corpus's held-out test split
and on every external corpus, under identical preprocessing, with no retraining
and no per-corpus tuning. The question it answers is not "how good is the
model" but "does what the model learned on a light-skinned corpus survive
contact with a differently-distributed population, and does it survive equally
for every skin tone".

Typical use::

    from skin_fairness import load_config
    from skin_fairness.crossdataset import (
        CrossDatasetEvaluator, compare, summarise,
    )

    config = load_config("configs/experiment/baseline_efficientnet_b0_three_class.yaml")
    result = CrossDatasetEvaluator(config, run / "checkpoints" / "best.ckpt").run()
    report = compare(result)
    print(summarise(result, report).text)

Nothing here is specific to the baseline. A checkpoint produced by any future
mitigation method is evaluated by the same code path - see
:mod:`skin_fairness.crossdataset.inference`.
"""

from __future__ import annotations

from skin_fairness.crossdataset.comparison import (
    FAIRNESS_METRICS,
    OVERALL_METRICS,
    ComparisonReport,
    DatasetComparison,
    MetricDelta,
    compare,
    comparison_table,
    master_table,
)
from skin_fairness.crossdataset.evaluator import (
    CrossDatasetEvaluator,
    CrossDatasetResult,
    DatasetEvaluation,
)
from skin_fairness.crossdataset.inference import (
    CheckpointInfo,
    InferenceEngine,
    InferenceOutput,
)
from skin_fairness.crossdataset.plots import render_cross_dataset_figures
from skin_fairness.crossdataset.protocol import (
    CrossDatasetError,
    DatasetPlan,
    build_external_data_config,
    build_plans,
    label_space,
    tone_resolution_of,
)
from skin_fairness.crossdataset.reports import (
    CrossDatasetReportError,
    render_markdown,
    wandb_payload,
    write_cross_dataset_reports,
)
from skin_fairness.crossdataset.summary import ExperimentSummary, summarise

__all__ = [
    # Orchestration
    "CrossDatasetEvaluator",
    "CrossDatasetResult",
    "DatasetEvaluation",
    # Protocol
    "DatasetPlan",
    "build_plans",
    "build_external_data_config",
    "tone_resolution_of",
    "label_space",
    "CrossDatasetError",
    # Inference
    "InferenceEngine",
    "InferenceOutput",
    "CheckpointInfo",
    # Comparison
    "compare",
    "master_table",
    "comparison_table",
    "ComparisonReport",
    "DatasetComparison",
    "MetricDelta",
    "OVERALL_METRICS",
    "FAIRNESS_METRICS",
    # Narrative and export
    "summarise",
    "ExperimentSummary",
    "write_cross_dataset_reports",
    "render_markdown",
    "wandb_payload",
    "render_cross_dataset_figures",
    "CrossDatasetReportError",
]
