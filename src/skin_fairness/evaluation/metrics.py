"""Classification metrics, and their CSV and figure artefacts.

Reported per evaluation: accuracy, balanced accuracy, macro and weighted
precision / recall / F1, ROC-AUC, Matthews correlation, and the confusion
matrix, plus the same quantities per class.

Three choices are worth stating, because each concerns a way a metric can be
confidently wrong on this corpus:

* **Balanced accuracy is macro recall.** Both names are kept because the two
  shipped experiment configurations monitor them under different names, and
  silently having only one would break checkpoint selection for the other.
* **Undefined metrics are ``NaN``, never zero.** ROC-AUC for a class absent from
  the evaluation split is undefined; recording it as ``0.0`` would drag a macro
  average down and read as a model failure rather than as missing data.
* **Predictions are retained with their skin-tone group.** Milestone 5 computes
  the group-conditional metrics from the saved predictions, so no fairness
  analysis will require retraining.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "MetricsError",
    "EvaluationResult",
    "compute_metrics",
    "predictions_frame",
    "metrics_frame",
    "per_class_frame",
    "confusion_frame",
]

_LOGGER = get_logger(__name__)


class MetricsError(SkinFairnessError):
    """Raised when metrics cannot be computed from the supplied arrays."""


@dataclass(frozen=True)
class EvaluationResult:
    """Metrics computed for one split.

    Attributes:
        split: Split name.
        num_samples: Samples evaluated.
        loss: Mean loss, when the caller tracked it.
        metrics: Scalar metrics, keyed by name.
        per_class: Per-class metrics, keyed by class name.
        confusion: Confusion matrix with true labels on rows.
        class_names: Class vocabulary, defining the matrix ordering.
        support: Samples per class in the ground truth.
    """

    split: str
    num_samples: int
    loss: Optional[float]
    metrics: Dict[str, float]
    per_class: Dict[str, Dict[str, float]]
    confusion: np.ndarray
    class_names: Tuple[str, ...]
    support: Dict[str, int] = field(default_factory=dict)

    def prefixed(self, prefix: Optional[str] = None) -> Dict[str, float]:
        """Return the scalar metrics namespaced for logging.

        Args:
            prefix: Namespace to prepend. Defaults to :attr:`split`.

        Returns:
            A mapping such as ``{"val/accuracy": 0.81}``, ready for Weights &
            Biases. ``NaN`` values are omitted, because logging an undefined
            metric as a number invites it being read as one.
        """
        namespace = prefix if prefix is not None else self.split
        payload: Dict[str, float] = {}
        if self.loss is not None and np.isfinite(self.loss):
            payload[f"{namespace}/loss"] = float(self.loss)
        for name, value in self.metrics.items():
            if np.isfinite(value):
                payload[f"{namespace}/{name}"] = float(value)
        return payload

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the result for a JSON report.

        Returns:
            A JSON-serialisable dictionary. ``NaN`` becomes ``None`` so the
            output is valid JSON rather than the non-standard ``NaN`` literal.
        """

        def _clean(value: float) -> Optional[float]:
            return float(value) if np.isfinite(value) else None

        return {
            "split": self.split,
            "num_samples": self.num_samples,
            "loss": _clean(self.loss) if self.loss is not None else None,
            "metrics": {name: _clean(value) for name, value in self.metrics.items()},
            "per_class": {
                name: {key: _clean(value) for key, value in values.items()}
                for name, values in self.per_class.items()
            },
            "support": dict(self.support),
            "confusion": self.confusion.tolist(),
            "class_names": list(self.class_names),
        }


def _safe_roc_auc(
    targets: np.ndarray,
    probabilities: np.ndarray,
    num_classes: int,
) -> Tuple[float, Dict[int, float]]:
    """Compute macro one-vs-rest ROC-AUC, tolerating absent classes.

    Args:
        targets: ``(N,)`` integer ground truth.
        probabilities: ``(N, C)`` predicted class probabilities.
        num_classes: Size of the class vocabulary.

    Returns:
        A ``(macro_auc, per_class_auc)`` pair. Classes absent from ``targets``
        are omitted from the per-class mapping and excluded from the macro
        average; when fewer than two classes are present the macro value is
        ``NaN``.

    Note:
        ``sklearn`` raises when a class is missing. Catching that and returning
        ``NaN`` is deliberate: a fairness study evaluates on deliberately small
        strata where a class genuinely can be absent, and the run must continue
        while recording that the number does not exist.
    """
    present = np.unique(targets)
    if present.size < 2:
        _LOGGER.warning(
            "ROC-AUC is undefined: the evaluation split contains only class %s",
            present.tolist(),
        )
        return float("nan"), {}

    per_class: Dict[int, float] = {}
    for index in range(num_classes):
        positive = targets == index
        if positive.sum() == 0 or positive.sum() == targets.size:
            continue
        try:
            per_class[index] = float(
                roc_auc_score(positive.astype(np.int8), probabilities[:, index])
            )
        except ValueError as error:  # pragma: no cover - defensive
            _LOGGER.debug("ROC-AUC undefined for class %d: %s", index, error)

    macro = float(np.mean(list(per_class.values()))) if per_class else float("nan")
    return macro, per_class


def compute_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    *,
    split: str = "val",
    loss: Optional[float] = None,
) -> EvaluationResult:
    """Compute every reported metric for one split.

    Args:
        targets: ``(N,)`` integer ground truth.
        predictions: ``(N,)`` integer predicted classes.
        probabilities: ``(N, C)`` predicted class probabilities.
        class_names: Class vocabulary, defining the reporting order.
        split: Split name, used to namespace the logged metrics.
        loss: Mean loss over the split, when tracked.

    Returns:
        The computed metrics.

    Raises:
        MetricsError: If the arrays disagree in length, the probability matrix
            has the wrong width, or there are no samples.
    """
    targets = np.asarray(targets, dtype=np.int64).ravel()
    predictions = np.asarray(predictions, dtype=np.int64).ravel()
    probabilities = np.asarray(probabilities, dtype=np.float64)
    names = tuple(class_names)
    num_classes = len(names)

    if targets.size == 0:
        raise MetricsError(f"cannot compute metrics for the {split!r} split: no samples")
    if targets.shape != predictions.shape:
        raise MetricsError(
            f"targets and predictions disagree in length: {targets.shape} vs {predictions.shape}"
        )
    if probabilities.ndim != 2 or probabilities.shape[0] != targets.size:
        raise MetricsError(
            f"probabilities must be (N, C) aligned with {targets.size} target(s), got "
            f"{probabilities.shape}"
        )
    if probabilities.shape[1] != num_classes:
        raise MetricsError(
            f"probabilities have {probabilities.shape[1]} column(s) but {num_classes} class name(s) "
            "were supplied"
        )

    labels = list(range(num_classes))
    macro = precision_recall_fscore_support(
        targets, predictions, labels=labels, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        targets, predictions, labels=labels, average="weighted", zero_division=0
    )
    per_class_scores = precision_recall_fscore_support(
        targets, predictions, labels=labels, average=None, zero_division=0
    )
    auc_macro, auc_per_class = _safe_roc_auc(targets, probabilities, num_classes)

    # Balanced accuracy is macro recall; both names are reported because the
    # shipped configurations monitor them under different keys.
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(macro[1]),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "roc_auc": auc_macro,
        # Matthews correlation stays informative on an imbalanced corpus
        # where accuracy does not: predicting the majority class for every
        # sample scores high accuracy and an MCC of exactly zero.
        "mcc": float(matthews_corrcoef(targets, predictions)),
    }

    support = {names[index]: int(per_class_scores[3][index]) for index in range(num_classes)}
    per_class: Dict[str, Dict[str, float]] = {}
    for index, name in enumerate(names):
        per_class[name] = {
            "precision": float(per_class_scores[0][index]),
            "recall": float(per_class_scores[1][index]),
            "f1": float(per_class_scores[2][index]),
            "support": float(per_class_scores[3][index]),
            "roc_auc": float(auc_per_class.get(index, float("nan"))),
        }

    matrix = confusion_matrix(targets, predictions, labels=labels)

    absent = [name for name, count in support.items() if count == 0]
    if absent:
        _LOGGER.warning(
            "%d class(es) are absent from the %s split (%s); their recall and ROC-AUC are "
            "undefined and are reported as such rather than as zero",
            len(absent),
            split,
            absent,
        )

    return EvaluationResult(
        split=split,
        num_samples=int(targets.size),
        loss=loss,
        metrics=metrics,
        per_class=per_class,
        confusion=matrix,
        class_names=names,
        support=support,
    )


# ---------------------------------------------------------------------------
# Tabular artefacts
# ---------------------------------------------------------------------------


def metrics_frame(results: Sequence[EvaluationResult]) -> pd.DataFrame:
    """Render scalar metrics for one or more splits as a table.

    Args:
        results: Evaluation results.

    Returns:
        One row per split, one column per metric.
    """
    records: List[Dict[str, Any]] = []
    for result in results:
        record: Dict[str, Any] = {"split": result.split, "num_samples": result.num_samples}
        if result.loss is not None:
            record["loss"] = round(float(result.loss), 6)
        record.update({name: round(value, 6) for name, value in result.metrics.items()})
        records.append(record)
    return pd.DataFrame.from_records(records)


def per_class_frame(results: Sequence[EvaluationResult]) -> pd.DataFrame:
    """Render per-class metrics as a long table.

    Args:
        results: Evaluation results.

    Returns:
        One row per (split, class) pair.
    """
    records: List[Dict[str, Any]] = []
    for result in results:
        for name, values in result.per_class.items():
            record: Dict[str, Any] = {"split": result.split, "class": name}
            record.update({key: round(value, 6) for key, value in values.items()})
            records.append(record)
    return pd.DataFrame.from_records(records)


def confusion_frame(result: EvaluationResult) -> pd.DataFrame:
    """Render a confusion matrix as a labelled table.

    Args:
        result: The evaluation result.

    Returns:
        A square table with true labels on rows and predictions on columns.
    """
    return pd.DataFrame(
        result.confusion,
        index=pd.Index(list(result.class_names), name="true"),
        columns=pd.Index(list(result.class_names), name="predicted"),
    )


def predictions_frame(
    image_ids: Sequence[str],
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_names: Sequence[str],
    *,
    groups: Optional[np.ndarray] = None,
    group_names: Sequence[str] = (),
    skin_tones: Optional[np.ndarray] = None,
    split: str = "",
) -> pd.DataFrame:
    """Render per-sample predictions for storage.

    Args:
        image_ids: Identifier per sample.
        targets: Integer ground truth.
        predictions: Integer predictions.
        probabilities: ``(N, C)`` class probabilities.
        class_names: Class vocabulary.
        groups: Integer skin-tone group per sample.
        group_names: Skin-tone group vocabulary.
        skin_tones: Raw Fitzpatrick type per sample.
        split: Split name.

    Returns:
        One row per sample, carrying the identifier, the truth, the prediction,
        every class probability, and the skin-tone group.

    Note:
        The skin-tone columns are written even though this milestone reports no
        group-conditional metrics. They are what lets Milestone 5 compute the
        fairness metrics from saved predictions instead of retraining, and
        writing them now costs two columns.
    """
    names = list(class_names)
    payload: Dict[str, Any] = {
        "image_id": list(image_ids),
        "split": split,
        "target": np.asarray(targets, dtype=np.int64),
        "target_name": [names[int(value)] for value in targets],
        "prediction": np.asarray(predictions, dtype=np.int64),
        "prediction_name": [names[int(value)] for value in predictions],
        "correct": np.asarray(targets, dtype=np.int64) == np.asarray(predictions, dtype=np.int64),
    }
    if groups is not None:
        groups = np.asarray(groups, dtype=np.int64)
        payload["group"] = groups
        if group_names:
            payload["group_name"] = [
                group_names[int(value)] if 0 <= int(value) < len(group_names) else "unknown"
                for value in groups
            ]
    if skin_tones is not None:
        payload["skin_tone"] = np.asarray(skin_tones, dtype=np.int64)

    frame = pd.DataFrame(payload)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    for index, name in enumerate(names):
        frame[f"prob_{name}"] = probabilities[:, index]
    return frame


def summarise(result: EvaluationResult) -> str:
    """Render a one-line summary for the run log.

    Args:
        result: The evaluation result.

    Returns:
        A compact human-readable summary.
    """
    parts = [f"{result.split}: n={result.num_samples}"]
    if result.loss is not None:
        parts.append(f"loss={result.loss:.4f}")
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc"):
        value = result.metrics.get(key, float("nan"))
        parts.append(f"{key}={value:.4f}" if np.isfinite(value) else f"{key}=n/a")
    return "  ".join(parts)


def history_frame(history: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Render the per-epoch training history as a table.

    Args:
        history: One mapping per epoch.

    Returns:
        A table with one row per epoch, sorted by epoch.
    """
    if not history:
        return pd.DataFrame(columns=["epoch"])
    frame = pd.DataFrame.from_records(list(history))
    if "epoch" in frame.columns:
        frame = frame.sort_values("epoch").reset_index(drop=True)
    return frame


def write_tables(
    results: Sequence[EvaluationResult],
    output_dir: Path,
    *,
    history: Sequence[Mapping[str, Any]] = (),
) -> List[Path]:
    """Write every metric table as CSV.

    Args:
        results: Evaluation results to export.
        output_dir: Destination directory, created if absent.
        history: Per-epoch training history.

    Returns:
        The paths written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    tables: Dict[str, pd.DataFrame] = {
        "metrics.csv": metrics_frame(results),
        "metrics_per_class.csv": per_class_frame(results),
    }
    if history:
        tables["training_history.csv"] = history_frame(history)
    for result in results:
        tables[f"confusion_matrix_{result.split}.csv"] = confusion_frame(result)

    for name, table in tables.items():
        path = output_dir / name
        table.to_csv(path, index=name.startswith("confusion_matrix"), encoding="utf-8")
        written.append(path)

    _LOGGER.info("Wrote %d metric table(s) to %s", len(written), output_dir)
    return written
