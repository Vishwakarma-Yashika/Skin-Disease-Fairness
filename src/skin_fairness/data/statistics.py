"""Dataset statistics, computed once and reused by every report and figure.

The quantities here are chosen to answer the questions a reviewer of a fairness
paper will ask:

* How many usable images are there, and how many were lost on the way?
* How skewed is the diagnosis distribution, and how skewed is the skin-tone
  distribution?
* How sparse is the **joint** (class x skin-tone) grid - because that is where a
  per-group metric actually becomes unreliable, not in either margin.
* Did stratification survive the split, or did the rare cells drift?

Imbalance is reported three ways rather than one, because each answers a
different question: the imbalance ratio is the headline number, normalised
entropy is comparable across taxonomies of different size, and the effective
number of categories says how many classes the corpus behaves as if it has.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from skin_fairness.data.columns import (
    GROUP,
    GROUP_NAME,
    IMAGE_ID,
    LABEL,
    LABEL_NAME,
    SKIN_TONE,
    SPLIT,
    SUBJECT_ID,
)
from skin_fairness.enums import SplitName

__all__ = ["ImbalanceSummary", "DatasetStatistics", "compute_statistics"]

#: Split order used in every table, so reports are comparable at a glance.
_SPLITS: Tuple[str, ...] = tuple(name.value for name in SplitName)


@dataclass(frozen=True)
class ImbalanceSummary:
    """Concentration measures for one categorical distribution.

    Attributes:
        counts: Category name mapped to its sample count, including empty
            categories so that a missing class is visible rather than absent.
        total: Total samples across all categories.
        num_categories: Number of categories in the vocabulary.
        num_populated: Categories with at least one sample.
        largest: Name of the most frequent category.
        smallest: Name of the least frequent *populated* category.
        imbalance_ratio: Largest count divided by the smallest populated count.
        normalised_entropy: Shannon entropy divided by ``log(num_categories)``.
            ``1.0`` is perfectly uniform, ``0.0`` is fully concentrated; being
            normalised, it compares meaningfully between the 3-class and 9-class
            tasks.
        gini: Gini coefficient of the count distribution.
        effective_categories: ``exp(entropy)`` - the number of equally-sized
            categories the distribution behaves as if it had.
    """

    counts: Dict[str, int]
    total: int
    num_categories: int
    num_populated: int
    largest: Optional[str]
    smallest: Optional[str]
    imbalance_ratio: float
    normalised_entropy: float
    gini: float
    effective_categories: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the summary for a JSON report.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "counts": dict(self.counts),
            "total": self.total,
            "num_categories": self.num_categories,
            "num_populated": self.num_populated,
            "largest": self.largest,
            "smallest": self.smallest,
            "imbalance_ratio": round(self.imbalance_ratio, 4),
            "normalised_entropy": round(self.normalised_entropy, 4),
            "gini": round(self.gini, 4),
            "effective_categories": round(self.effective_categories, 4),
        }


def _summarise(counts: Dict[str, int]) -> ImbalanceSummary:
    """Compute concentration measures for a count mapping.

    Args:
        counts: Category name mapped to sample count.

    Returns:
        The populated summary. A distribution with no samples yields zeroed
        measures rather than a division error.
    """
    values = np.asarray(list(counts.values()), dtype=np.float64)
    total = float(values.sum())
    populated = values[values > 0]

    if total <= 0 or populated.size == 0:
        return ImbalanceSummary(
            counts=dict(counts),
            total=0,
            num_categories=len(counts),
            num_populated=0,
            largest=None,
            smallest=None,
            imbalance_ratio=0.0,
            normalised_entropy=0.0,
            gini=0.0,
            effective_categories=0.0,
        )

    proportions = populated / total
    entropy = float(-(proportions * np.log(proportions)).sum())
    max_entropy = math.log(len(counts)) if len(counts) > 1 else 0.0

    ordered = np.sort(values)
    index = np.arange(1, ordered.size + 1, dtype=np.float64)
    gini = float(
        (2.0 * (index * ordered).sum()) / (ordered.size * ordered.sum())
        - (ordered.size + 1.0) / ordered.size
    )

    names = list(counts)
    largest_index = int(np.argmax(values))
    populated_names = [name for name in names if counts[name] > 0]
    smallest_name = min(populated_names, key=lambda name: counts[name])

    return ImbalanceSummary(
        counts=dict(counts),
        total=int(total),
        num_categories=len(counts),
        num_populated=int(populated.size),
        largest=names[largest_index],
        smallest=smallest_name,
        imbalance_ratio=float(values.max() / populated.min()),
        normalised_entropy=float(entropy / max_entropy) if max_entropy > 0 else 1.0,
        gini=max(gini, 0.0),
        effective_categories=float(math.exp(entropy)),
    )


def _counts_for(frame: pd.DataFrame, column: str, vocabulary: Sequence[str]) -> Dict[str, int]:
    """Count rows per category, including categories with no rows.

    Args:
        frame: The table to count.
        column: Integer-coded column.
        vocabulary: Ordered category names.

    Returns:
        A mapping from category name to count.
    """
    counts = frame[column].value_counts() if len(frame) else pd.Series(dtype="int64")
    return {name: int(counts.get(index, 0)) for index, name in enumerate(vocabulary)}


@dataclass(frozen=True)
class DatasetStatistics:
    """Complete statistical description of a prepared dataset.

    Attributes:
        dataset: Registry name of the corpus.
        num_rows_raw: Rows read from the source metadata.
        num_rows_usable: Rows with both a mapped class and a mapped skin-tone
            group, after de-duplication - the number every later figure is based
            on.
        num_dropped_unmapped_label: Rows dropped for an unmappable diagnosis.
        num_dropped_unknown_group: Rows dropped for an unusable skin tone.
        num_dropped_duplicate: Rows dropped as near-duplicates.
        num_subjects: Distinct patient or lesion identifiers, or ``None`` when
            the corpus ships none.
        class_names: Class vocabulary.
        group_names: Skin-tone group vocabulary.
        class_distribution: Diagnosis concentration measures.
        group_distribution: Skin-tone concentration measures.
        cell_distribution: Joint (class x skin-tone) concentration measures.
        split_counts: Row count per split.
        split_class_counts: Per-split class counts.
        split_group_counts: Per-split skin-tone counts.
        cell_counts: Joint counts as a class-by-group grid.
        split_cell_counts: Joint counts per split.
        skin_tone_counts: Counts per raw Fitzpatrick type, which remain
            informative even when the run uses binned grouping.
        missing_values: Missing-cell count per source metadata column.
        stratification_drift: Largest absolute difference, per class and per
            group, between a split's proportion and the whole dataset's. Small
            values are the evidence that stratification worked.
    """

    dataset: str
    num_rows_raw: int
    num_rows_usable: int
    num_dropped_unmapped_label: int
    num_dropped_unknown_group: int
    num_dropped_duplicate: int
    num_subjects: Optional[int]
    class_names: Tuple[str, ...]
    group_names: Tuple[str, ...]
    class_distribution: ImbalanceSummary
    group_distribution: ImbalanceSummary
    cell_distribution: ImbalanceSummary
    split_counts: Dict[str, int] = field(default_factory=dict)
    split_class_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    split_group_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    cell_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    split_cell_counts: Dict[str, Dict[str, Dict[str, int]]] = field(default_factory=dict)
    skin_tone_counts: Dict[str, int] = field(default_factory=dict)
    missing_values: Dict[str, int] = field(default_factory=dict)
    stratification_drift: Dict[str, float] = field(default_factory=dict)

    @property
    def retention_rate(self) -> float:
        """Return the fraction of source rows that survived preparation.

        Returns:
            ``num_rows_usable / num_rows_raw``, or ``0.0`` for an empty corpus.
            A low value is not necessarily a defect, but it must be stated: the
            effective sample size of the fairness analysis is this number, not
            the headline dataset size.
        """
        if self.num_rows_raw <= 0:
            return 0.0
        return self.num_rows_usable / self.num_rows_raw

    @property
    def empty_cells(self) -> List[str]:
        """List (class, skin-tone) cells with no usable samples.

        Returns:
            Cell labels of the form ``"class | group"``. Every fairness metric
            conditioned on one of these is undefined.
        """
        return [
            f"{class_name} | {group_name}"
            for class_name, row in self.cell_counts.items()
            for group_name, count in row.items()
            if count == 0
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the statistics for a JSON report.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "dataset": self.dataset,
            "counts": {
                "rows_raw": self.num_rows_raw,
                "rows_usable": self.num_rows_usable,
                "retention_rate": round(self.retention_rate, 4),
                "dropped_unmapped_label": self.num_dropped_unmapped_label,
                "dropped_unknown_group": self.num_dropped_unknown_group,
                "dropped_duplicate": self.num_dropped_duplicate,
                "subjects": self.num_subjects,
            },
            "class_distribution": self.class_distribution.to_dict(),
            "group_distribution": self.group_distribution.to_dict(),
            "cell_distribution": self.cell_distribution.to_dict(),
            "skin_tone_counts": dict(self.skin_tone_counts),
            "cell_counts": {k: dict(v) for k, v in self.cell_counts.items()},
            "split_counts": dict(self.split_counts),
            "split_class_counts": {k: dict(v) for k, v in self.split_class_counts.items()},
            "split_group_counts": {k: dict(v) for k, v in self.split_group_counts.items()},
            "split_cell_counts": {
                split: {k: dict(v) for k, v in grid.items()}
                for split, grid in self.split_cell_counts.items()
            },
            "empty_cells": self.empty_cells,
            "missing_values": dict(self.missing_values),
            "stratification_drift": {k: round(v, 5) for k, v in self.stratification_drift.items()},
        }

    # -- Tabular views ------------------------------------------------------

    def class_frame(self) -> pd.DataFrame:
        """Render the class distribution as a table.

        Returns:
            One row per class with its count and share, plus per-split counts.
        """
        total = max(self.class_distribution.total, 1)
        records = []
        for name, count in self.class_distribution.counts.items():
            record: Dict[str, Any] = {
                "class": name,
                "count": count,
                "share": round(count / total, 4),
            }
            for split in _SPLITS:
                record[f"{split}_count"] = self.split_class_counts.get(split, {}).get(name, 0)
            records.append(record)
        return pd.DataFrame.from_records(records)

    def group_frame(self) -> pd.DataFrame:
        """Render the skin-tone distribution as a table.

        Returns:
            One row per group with its count and share, plus per-split counts.
        """
        total = max(self.group_distribution.total, 1)
        records = []
        for name, count in self.group_distribution.counts.items():
            record: Dict[str, Any] = {
                "group": name,
                "count": count,
                "share": round(count / total, 4),
            }
            for split in _SPLITS:
                record[f"{split}_count"] = self.split_group_counts.get(split, {}).get(name, 0)
            records.append(record)
        return pd.DataFrame.from_records(records)

    def cell_frame(self) -> pd.DataFrame:
        """Render the joint class-by-skin-tone grid as a long table.

        Returns:
            One row per (class, group) cell with its count, share and per-split
            counts. This is the table that shows where a fairness metric will be
            unreliable.
        """
        total = max(self.cell_distribution.total, 1)
        records = []
        for class_name, row in self.cell_counts.items():
            for group_name, count in row.items():
                record: Dict[str, Any] = {
                    "class": class_name,
                    "group": group_name,
                    "count": count,
                    "share": round(count / total, 4),
                }
                for split in _SPLITS:
                    record[f"{split}_count"] = (
                        self.split_cell_counts.get(split, {}).get(class_name, {}).get(group_name, 0)
                    )
                records.append(record)
        return pd.DataFrame.from_records(records)

    def split_frame(self) -> pd.DataFrame:
        """Render the split sizes as a table.

        Returns:
            One row per split with its count and share.
        """
        total = max(sum(self.split_counts.values()), 1)
        return pd.DataFrame.from_records(
            [
                {
                    "split": split,
                    "count": self.split_counts.get(split, 0),
                    "share": round(self.split_counts.get(split, 0) / total, 4),
                }
                for split in _SPLITS
            ]
        )

    def summary_frame(self) -> pd.DataFrame:
        """Render the headline numbers as a key/value table.

        Returns:
            One row per headline statistic.
        """
        records = [
            ("dataset", self.dataset),
            ("rows_raw", self.num_rows_raw),
            ("rows_usable", self.num_rows_usable),
            ("retention_rate", round(self.retention_rate, 4)),
            ("dropped_unmapped_label", self.num_dropped_unmapped_label),
            ("dropped_unknown_group", self.num_dropped_unknown_group),
            ("dropped_duplicate", self.num_dropped_duplicate),
            ("subjects", self.num_subjects if self.num_subjects is not None else "n/a"),
            ("num_classes", self.class_distribution.num_categories),
            ("num_groups", self.group_distribution.num_categories),
            ("class_imbalance_ratio", round(self.class_distribution.imbalance_ratio, 3)),
            ("group_imbalance_ratio", round(self.group_distribution.imbalance_ratio, 3)),
            ("cell_imbalance_ratio", round(self.cell_distribution.imbalance_ratio, 3)),
            ("class_normalised_entropy", round(self.class_distribution.normalised_entropy, 4)),
            ("group_normalised_entropy", round(self.group_distribution.normalised_entropy, 4)),
            ("empty_cells", len(self.empty_cells)),
        ]
        return pd.DataFrame.from_records(records, columns=["statistic", "value"])


def compute_statistics(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    group_names: Sequence[str],
    *,
    dataset: str = "",
    num_rows_raw: Optional[int] = None,
    num_dropped_unmapped_label: int = 0,
    num_dropped_unknown_group: int = 0,
    num_dropped_duplicate: int = 0,
    missing_values: Optional[Dict[str, int]] = None,
) -> DatasetStatistics:
    """Compute every statistic for a prepared dataset.

    Args:
        frame: The usable rows, optionally carrying a ``split`` column.
        class_names: Class vocabulary.
        group_names: Skin-tone group vocabulary.
        dataset: Registry name of the corpus.
        num_rows_raw: Rows read from the source metadata. Defaults to the size
            of ``frame`` when omitted.
        num_dropped_unmapped_label: Rows dropped for an unmappable diagnosis.
        num_dropped_unknown_group: Rows dropped for an unusable skin tone.
        num_dropped_duplicate: Rows dropped as near-duplicates.
        missing_values: Missing-cell count per source metadata column.

    Returns:
        The computed statistics.
    """
    classes = tuple(class_names)
    groups = tuple(group_names)

    class_counts = _counts_for(frame, LABEL, classes)
    group_counts = _counts_for(frame, GROUP, groups)

    cell_counts: Dict[str, Dict[str, int]] = {}
    pairs = frame.groupby([LABEL, GROUP]).size() if len(frame) else pd.Series(dtype="int64")
    for label_index, class_name in enumerate(classes):
        cell_counts[class_name] = {
            group_name: int(pairs.get((label_index, group_index), 0))
            for group_index, group_name in enumerate(groups)
        }
    flat_cells = {
        f"{class_name} | {group_name}": count
        for class_name, row in cell_counts.items()
        for group_name, count in row.items()
    }

    split_counts: Dict[str, int] = {}
    split_class_counts: Dict[str, Dict[str, int]] = {}
    split_group_counts: Dict[str, Dict[str, int]] = {}
    split_cell_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    drift: Dict[str, float] = {}

    if SPLIT in frame.columns and len(frame):
        total = len(frame)
        for split in _SPLITS:
            subset = frame[frame[SPLIT] == split]
            split_counts[split] = len(subset)
            split_class_counts[split] = _counts_for(subset, LABEL, classes)
            split_group_counts[split] = _counts_for(subset, GROUP, groups)

            grid = (
                subset.groupby([LABEL, GROUP]).size() if len(subset) else pd.Series(dtype="int64")
            )
            split_cell_counts[split] = {
                class_name: {
                    group_name: int(grid.get((label_index, group_index), 0))
                    for group_index, group_name in enumerate(groups)
                }
                for label_index, class_name in enumerate(classes)
            }

        for name, count in class_counts.items():
            overall = count / total if total else 0.0
            deltas = [
                abs(
                    (split_class_counts[split].get(name, 0) / max(split_counts[split], 1)) - overall
                )
                for split in _SPLITS
                if split_counts.get(split, 0) > 0
            ]
            drift[f"class:{name}"] = max(deltas) if deltas else 0.0
        for name, count in group_counts.items():
            overall = count / total if total else 0.0
            deltas = [
                abs(
                    (split_group_counts[split].get(name, 0) / max(split_counts[split], 1)) - overall
                )
                for split in _SPLITS
                if split_counts.get(split, 0) > 0
            ]
            drift[f"group:{name}"] = max(deltas) if deltas else 0.0

    skin_tone_counts: Dict[str, int] = {}
    if SKIN_TONE in frame.columns and len(frame):
        raw = frame[SKIN_TONE].value_counts().sort_index()
        skin_tone_counts = {f"fitzpatrick_{int(k)}": int(v) for k, v in raw.items() if int(k) > 0}

    subjects: Optional[int] = None
    if SUBJECT_ID in frame.columns and len(frame) and bool(frame[SUBJECT_ID].notna().any()):
        subjects = int(frame[SUBJECT_ID].nunique(dropna=True))

    return DatasetStatistics(
        dataset=dataset,
        num_rows_raw=num_rows_raw if num_rows_raw is not None else len(frame),
        num_rows_usable=len(frame),
        num_dropped_unmapped_label=num_dropped_unmapped_label,
        num_dropped_unknown_group=num_dropped_unknown_group,
        num_dropped_duplicate=num_dropped_duplicate,
        num_subjects=subjects,
        class_names=classes,
        group_names=groups,
        class_distribution=_summarise(class_counts),
        group_distribution=_summarise(group_counts),
        cell_distribution=_summarise(flat_cells),
        split_counts=split_counts,
        split_class_counts=split_class_counts,
        split_group_counts=split_group_counts,
        cell_counts=cell_counts,
        split_cell_counts=split_cell_counts,
        skin_tone_counts=skin_tone_counts,
        missing_values=dict(missing_values or {}),
        stratification_drift=drift,
    )


#: Referenced by report writers that join statistics back to raw metadata.
IDENTITY_COLUMNS: Tuple[str, ...] = (IMAGE_ID, LABEL_NAME, GROUP_NAME)
