"""PASSION - external evaluation only.

A dermatological image collection from Sub-Saharan Africa, dominated by
Fitzpatrick types IV-VI.  Its role in this project is to invert the skin-tone
distribution of Fitzpatrick17k: a model whose apparent fairness comes from a
light-skinned majority prior will fail here in a way that internal test metrics
cannot reveal.

The corpus fits the generic tabular path, so every column name is taken from
``configs/data/passion.yaml``.  Those names are marked ``(verify)`` there because
they depend on the release archive obtained; a mismatch is caught immediately by
:class:`~skin_fairness.data.metadata.MetadataReader`, which reports the columns
actually present.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from skin_fairness.data.columns import GROUP, LABEL, LABEL_NAME, SUBJECT_ID
from skin_fairness.data.registry import register_source
from skin_fairness.data.sources.base import TabularDatasetSource

__all__ = ["PassionSource"]


@register_source("passion")
class PassionSource(TabularDatasetSource):
    """Loader for the PASSION corpus.

    PASSION is predominantly an inflammatory-condition corpus, so under the
    three-class task it populates ``non-neoplastic`` almost exclusively.  That
    makes it a targeted probe of one class on dark skin rather than a balanced
    three-class benchmark, and the report says so rather than presenting an
    accuracy that looks comparable to Fitzpatrick17k's.
    """

    description = (
        "PASSION: dermatological images from Sub-Saharan Africa, dominated by "
        "Fitzpatrick IV-VI. External evaluation only."
    )

    def notes(self, frame: pd.DataFrame) -> List[str]:
        """Record the class concentration and any missing subject identifiers.

        Args:
            frame: The canonical table produced for this corpus.

        Returns:
            Remarks describing which classes are represented, how concentrated
            the label distribution is, and whether grouped splitting is possible.
        """
        remarks: List[str] = []
        usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)]

        if usable.empty:
            remarks.append(
                "No row maps to both a configured class and a configured skin-tone group. "
                "Check label_mapping and the skin-tone column name in configs/data/passion.yaml."
            )
            return remarks

        label_counts = usable[LABEL_NAME].value_counts()
        dominant = str(label_counts.index[0])
        share = float(label_counts.iloc[0]) / float(len(usable))
        if share >= 0.8:
            remarks.append(
                f"{share:.0%} of usable images belong to class {dominant!r}. PASSION is a "
                "targeted probe of that class on darker skin, not a balanced benchmark; "
                "report its metrics per class rather than as a single accuracy."
            )

        absent = [name for name in frame[LABEL_NAME].dropna().unique()]
        missing_classes = [
            name for name in self.config.label.resolved_class_names if name not in set(absent)
        ]
        if missing_classes:
            remarks.append(f"PASSION contributes no samples for class(es) {missing_classes}.")

        group_counts = usable[GROUP].value_counts()
        group_names = self.config.sensitive_attribute.group_names
        empty_groups = [
            group_names[index] for index in range(len(group_names)) if index not in group_counts
        ]
        if empty_groups:
            remarks.append(
                f"No usable images for skin-tone group(s) {empty_groups}; gap metrics involving "
                "them cannot be computed on this corpus."
            )

        if bool(frame[SUBJECT_ID].notna().any()):
            subjects = int(frame[SUBJECT_ID].nunique(dropna=True))
            remarks.append(
                f"Subject identifiers are available ({subjects} distinct subject(s)), so multiple "
                "images of one patient are grouped and leakage-safe splitting is possible."
            )
        return remarks
