"""DDI (Diverse Dermatology Images) - external evaluation only.

Daneshjou et al., *Disparities in dermatology AI performance on a diverse,
curated clinical image set*, Science Advances 2022.

DDI is the only corpus here whose native encoding genuinely differs from the
canonical one, so it is the only source that overrides both harmonisation hooks:

* ``skin_tone`` holds a pre-binned band - ``12``, ``34`` or ``56`` - rather than
  a Fitzpatrick type. Each band is represented by its lowest member, which is
  exact under the default light/medium/dark binning and is *rejected* when the
  configured grouping would split a band across two groups.
* ``malignant`` is a boolean rather than a diagnosis name, so the class is
  derived from it. DDI consequently contributes no ``non-neoplastic`` samples at
  all, which the report states explicitly rather than letting a three-class
  accuracy be read as comparable to Fitzpatrick17k's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import pandas as pd

from skin_fairness.config.schema import DataConfig
from skin_fairness.data.columns import LABEL_NAME
from skin_fairness.data.mapping import MappingOutcome
from skin_fairness.data.registry import register_source
from skin_fairness.data.sources.base import TabularDatasetSource
from skin_fairness.enums import SkinToneGranularity
from skin_fairness.exceptions import ConfigError
from skin_fairness.utils.logging import get_logger

__all__ = ["DDISource"]

_LOGGER = get_logger(__name__)

#: DDI skin-tone bands mapped to the Fitzpatrick types each contains.
_BAND_MEMBERS: Mapping[int, Tuple[int, ...]] = {
    12: (1, 2),
    34: (3, 4),
    56: (5, 6),
}

#: Values accepted in the boolean ``malignant`` column, which appears variously
#: as ``True``/``False``, ``1``/``0`` and ``"TRUE"``/``"FALSE"`` across exports.
_TRUE_VALUES = frozenset({"true", "t", "yes", "y", "1", "1.0", "malignant"})
_FALSE_VALUES = frozenset({"false", "f", "no", "n", "0", "0.0", "benign"})


@register_source("ddi")
class DDISource(TabularDatasetSource):
    """Loader for the Diverse Dermatology Images corpus.

    Raises:
        ConfigError: At construction, if six-group granularity is requested.
            DDI records only a band, so reporting per-Fitzpatrick-type metrics
            for it would fabricate a precision the annotations do not have.
    """

    description = (
        "DDI: 656 biopsy-proven clinical images curated for skin-tone balance. "
        "External evaluation only."
    )

    #: DDI records the bands 12 / 34 / 56, never an individual type.  Rows are
    #: mapped onto the band's lowest member so one grouping path serves every
    #: corpus, which means a six-way report would print "Fitzpatrick I" for a
    #: row that is only known to be I *or* II.  Declaring the resolution here
    #: lets a cross-corpus report drop the six-way view for DDI and say why.
    tone_resolution = SkinToneGranularity.BINNED

    #: Class names DDI can produce, in the order the boolean maps onto them.
    benign_class: str = "benign"
    malignant_class: str = "malignant"

    def __init__(self, config: DataConfig, root: Path) -> None:
        """Validate that the configured grouping is representable for DDI.

        Args:
            config: The data configuration section.
            root: Absolute dataset directory.

        Raises:
            ConfigError: If six-group granularity is requested, if a configured
                bin splits a DDI band, or if the class vocabulary lacks the
                benign or malignant class the boolean column maps onto.
        """
        super().__init__(config, root)
        sensitive = config.sensitive_attribute

        if sensitive.granularity is SkinToneGranularity.SIX:
            raise ConfigError(
                "data.sensitive_attribute.granularity: DDI records skin tone as the pre-binned "
                "bands 12 / 34 / 56, not as individual Fitzpatrick types, so six-group "
                "granularity cannot be reported for it. Use 'binned', or drop 'ddi' from "
                "evaluation.external_datasets."
            )

        for band, members in _BAND_MEMBERS.items():
            spanned = self.skin_tone_mapper.bins_covering(list(members))
            if len(spanned) != 1:
                raise ConfigError(
                    f"data.sensitive_attribute.bins: DDI band {band} covers Fitzpatrick types "
                    f"{list(members)}, which the configured bins split across "
                    f"{len(spanned)} groups. DDI cannot be evaluated under this grouping - "
                    "each band must fall entirely inside one group."
                )

        class_names = config.label.resolved_class_names
        missing = [
            name for name in (self.benign_class, self.malignant_class) if name not in class_names
        ]
        if missing:
            raise ConfigError(
                f"DDI derives its diagnosis from the boolean 'malignant' column and therefore "
                f"needs the class(es) {missing} in the configured vocabulary {list(class_names)}. "
                "Under a label scheme without them, map DDI explicitly via "
                "data.dataset.label_mapping or exclude it from evaluation."
            )

    @property
    def skin_tone_aliases(self) -> Mapping[str, int]:
        """Map each DDI band onto a representative Fitzpatrick type.

        Returns:
            A mapping from band spelling to the band's lowest Fitzpatrick type.
            The representative is exact for grouping purposes because the
            constructor has already verified that no configured bin splits a
            band.
        """
        aliases: Dict[str, int] = {}
        for band, members in _BAND_MEMBERS.items():
            aliases[str(band)] = members[0]
            aliases[f"{band}.0"] = members[0]
        return aliases

    def harmonise_labels(self, frame: pd.DataFrame) -> Tuple[pd.Series, MappingOutcome]:
        """Derive the diagnosis class from DDI's boolean malignancy column.

        Args:
            frame: The raw metadata table.

        Returns:
            A ``(raw_labels, outcome)`` pair. Rows whose boolean cannot be parsed
            are left unmapped and reported rather than defaulted to benign,
            because defaulting would understate malignancy exactly where the
            annotation is unreliable.
        """
        column = self.config.label.resolved_label_column
        raw = frame[column]

        def _to_class(value: object) -> object:
            if value is None or value is pd.NA:
                return pd.NA
            if isinstance(value, bool):
                return self.malignant_class if value else self.benign_class
            if isinstance(value, float) and pd.isna(value):
                return pd.NA
            text = str(value).strip().lower()
            if text in _TRUE_VALUES:
                return self.malignant_class
            if text in _FALSE_VALUES:
                return self.benign_class
            return pd.NA

        derived = raw.map(_to_class)
        outcome = self.label_mapper.map_series(derived)
        _LOGGER.debug(
            "DDI: derived %d benign and %d malignant label(s) from column %r",
            int((derived == self.benign_class).sum()),
            int((derived == self.malignant_class).sum()),
            column,
        )
        return raw, outcome

    def notes(self, frame: pd.DataFrame) -> List[str]:
        """Record the caveats that must accompany any DDI result.

        Args:
            frame: The canonical table produced for this corpus.

        Returns:
            Remarks naming the classes DDI cannot populate and the binned-only
            skin-tone limitation.
        """
        present = {str(name) for name in frame[LABEL_NAME].dropna().unique()}
        absent = [name for name in self.config.label.resolved_class_names if name not in present]

        remarks = [
            "Skin tone is recorded as the pre-binned bands 12 / 34 / 56, so DDI supports "
            "binned skin-tone reporting only; per-Fitzpatrick-type metrics are not available.",
        ]
        if absent:
            remarks.append(
                f"DDI contributes no samples for class(es) {absent}. Its metrics are a subset "
                "of the configured task and must not be compared directly with a full "
                f"{len(self.config.label.resolved_class_names)}-class result."
            )
        return remarks
