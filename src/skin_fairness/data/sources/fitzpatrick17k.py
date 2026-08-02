"""Fitzpatrick17k - the primary training corpus.

Groh et al., *Evaluating Deep Neural Networks Trained on Clinical Images in
Dermatology with the Fitzpatrick 17k Dataset*, CVPR Workshops 2021.

The release ships a single CSV whose ``three_partition_label`` and
``nine_partition_label`` columns already contain the canonical class names used
by this project, and whose ``fitzpatrick_scale`` column already holds a
Fitzpatrick type in ``1..6`` (or ``-1``).  No translation is therefore required
and the generic tabular path applies unchanged; this class exists to register
the name, document the corpus's two consequential quirks, and surface them in
every dataset report.
"""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from skin_fairness.data.columns import GROUP, LABEL, SUBJECT_ID
from skin_fairness.data.registry import register_source
from skin_fairness.data.sources.base import TabularDatasetSource

__all__ = ["Fitzpatrick17kSource"]


@register_source("fitzpatrick17k")
class Fitzpatrick17kSource(TabularDatasetSource):
    """Loader for Fitzpatrick17k.

    Two properties of this corpus shape how the rest of the pipeline is
    configured, and both are recorded in the report rather than silently
    accommodated:

    1. **No patient or lesion identifier.** Grouped splitting is impossible, so
       ``configs/data/fitzpatrick17k.yaml`` sets ``split.strategy: stratified``.
       Near-duplicate images of one lesion can consequently straddle the
       train/test boundary, which is precisely why duplicate detection is
       enabled by default for this dataset rather than treated as optional.
    2. **A heavily light-skewed skin-tone distribution.** Fitzpatrick V-VI are a
       small minority. That imbalance is the phenomenon under study, so it is
       reported prominently and never "corrected" by discarding data.
    """

    description = (
        "Fitzpatrick17k: ~16.6k clinical images with Fitzpatrick I-VI annotations "
        "and 3-, 9- and 114-way diagnostic taxonomies."
    )

    #: The published metadata encodes an unassignable skin type as ``-1``; the
    #: canonical unknown sentinel already matches, so no alias is needed.
    @property
    def optional_columns(self) -> Tuple[str, ...]:
        """List the optional columns this corpus is known to ship.

        Returns:
            The base optional columns plus ``qc``, the quality-control
            annotation present for a manually reviewed subset.
        """
        return tuple(dict.fromkeys([*super().optional_columns, "qc"]))

    def notes(self, frame: pd.DataFrame) -> List[str]:
        """Record the corpus caveats that affect interpretation of results.

        Args:
            frame: The canonical table produced for this corpus.

        Returns:
            Remarks describing the absence of subject identifiers and the
            observed skin-tone skew.
        """
        remarks: List[str] = []

        if not bool(frame[SUBJECT_ID].notna().any()):
            remarks.append(
                "No patient or lesion identifier is available, so leakage-safe grouped "
                "splitting is impossible. Stratified splitting is used and near-duplicate "
                "detection bounds the residual leakage."
            )

        usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)]
        if not usable.empty:
            counts = usable[GROUP].value_counts()
            if len(counts) >= 2:
                largest, smallest = int(counts.max()), int(counts.min())
                ratio = largest / max(smallest, 1)
                remarks.append(
                    f"Skin-tone distribution is imbalanced: the largest group has {largest} "
                    f"usable image(s) and the smallest has {smallest} "
                    f"(imbalance ratio {ratio:.1f}x). This is the phenomenon under study, "
                    "not a defect to be corrected by discarding data."
                )

        return remarks
