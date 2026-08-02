"""DermaCon-IN - external evaluation only.

A clinical dermatology image collection from the Indian subcontinent,
concentrated in Fitzpatrick types III-V.  It fills the middle of the tone range
that Fitzpatrick17k (light-skewed) and PASSION (dark-skewed) both
under-represent, so the three external corpora together span the scale rather
than sampling only its ends.

The corpus ships a hierarchical diagnosis taxonomy.  ``label.label_column``
should name the level closest to the neoplastic / non-neoplastic distinction,
and ``dataset.label_mapping`` maps that level's vocabulary onto the configured
classes.  Anything left unmapped is reported and dropped rather than guessed,
because guessing a neoplastic label from a condition name is exactly the kind of
silent error that would invalidate a fairness comparison.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from skin_fairness.data.columns import GROUP, LABEL, RAW_LABEL, SUBJECT_ID
from skin_fairness.data.registry import register_source
from skin_fairness.data.sources.base import TabularDatasetSource

__all__ = ["DermaConINSource"]


@register_source("dermacon_in")
class DermaConINSource(TabularDatasetSource):
    """Loader for the DermaCon-IN corpus.

    Fits the generic tabular path entirely; every column name and the diagnosis
    mapping come from ``configs/data/dermacon_in.yaml``.
    """

    description = (
        "DermaCon-IN: clinical dermatology images from the Indian subcontinent, "
        "concentrated in Fitzpatrick III-V. External evaluation only."
    )

    def notes(self, frame: pd.DataFrame) -> List[str]:
        """Report mapping coverage and the skin-tone range actually observed.

        Args:
            frame: The canonical table produced for this corpus.

        Returns:
            Remarks quantifying how much of the source taxonomy the configured
            ``label_mapping`` covers, and which skin-tone groups are populated.
        """
        remarks: List[str] = []
        total = len(frame)
        if total == 0:
            return remarks

        unmapped = frame[frame[LABEL] < 0]
        if not unmapped.empty:
            distinct = int(unmapped[RAW_LABEL].nunique(dropna=True))
            share = len(unmapped) / total
            remarks.append(
                f"{len(unmapped)} of {total} row(s) ({share:.1%}) carry a diagnosis that "
                f"data.dataset.label_mapping does not cover, spanning {distinct} distinct raw "
                "value(s). Extend the mapping in configs/data/dermacon_in.yaml, or accept the "
                "reduced sample size - the unmapped rows are dropped, never guessed."
            )

        usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)]
        if not usable.empty:
            group_names = self.config.sensitive_attribute.group_names
            counts = usable[GROUP].value_counts()
            populated = {
                group_names[int(index)]: int(value)
                for index, value in counts.items()
                if 0 <= int(index) < len(group_names)
            }
            remarks.append(f"Usable images per skin-tone group: {populated}.")

        if bool(frame[SUBJECT_ID].notna().any()):
            subjects = int(frame[SUBJECT_ID].nunique(dropna=True))
            remarks.append(
                f"Subject identifiers are available ({subjects} distinct subject(s)), so "
                "leakage-safe grouped splitting is possible for this corpus."
            )
        return remarks
