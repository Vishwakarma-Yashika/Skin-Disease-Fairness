"""Canonical column vocabulary of the harmonised metadata table.

Every dataset source, however different its native metadata, is reduced to a
single :class:`pandas.DataFrame` with exactly these columns.  Splitting,
validation, statistics, reporting and the PyTorch ``Dataset`` all read from that
one shape, which is what allows a new corpus to be added without touching
anything downstream of its source class.

The names are also the values that
:attr:`~skin_fairness.config.schema.SplitConfig.stratify_columns` refers to, so
``stratify_columns: [label, group]`` in YAML resolves to :data:`LABEL` and
:data:`GROUP` here.
"""

from __future__ import annotations

from typing import Tuple

__all__ = [
    "IMAGE_ID",
    "IMAGE_PATH",
    "SOURCE_INDEX",
    "RAW_LABEL",
    "LABEL_NAME",
    "LABEL",
    "RAW_SKIN_TONE",
    "SKIN_TONE",
    "GROUP_NAME",
    "GROUP",
    "SUBJECT_ID",
    "SPLIT",
    "CANONICAL_COLUMNS",
    "REQUIRED_CANONICAL_COLUMNS",
    "STRATIFIABLE_COLUMNS",
    "UNKNOWN_LABEL",
    "UNKNOWN_GROUP",
]

#: Stable identifier of an image within its dataset. Unique by contract.
IMAGE_ID: str = "image_id"

#: Absolute path to the image file on the current host.
IMAGE_PATH: str = "image_path"

#: Zero-based row index in the source metadata file, retained so that any
#: finding in a report can be traced back to a specific CSV line.
SOURCE_INDEX: str = "source_index"

#: Diagnosis exactly as it appears in the source metadata, before mapping.
RAW_LABEL: str = "raw_label"

#: Canonical class name after mapping. ``pandas.NA`` when unmappable.
LABEL_NAME: str = "label_name"

#: Integer class target. :data:`UNKNOWN_LABEL` when unmappable.
LABEL: str = "label"

#: Skin-tone value exactly as it appears in the source metadata.
RAW_SKIN_TONE: str = "raw_skin_tone"

#: Harmonised Fitzpatrick skin type in ``1..6``, or the configured unknown
#: sentinel. Every source maps its native encoding onto this scale.
SKIN_TONE: str = "skin_tone"

#: Skin-tone group name, for example ``"dark"``. ``pandas.NA`` when unknown.
GROUP_NAME: str = "group_name"

#: Integer skin-tone group index. :data:`UNKNOWN_GROUP` when unknown.
GROUP: str = "group"

#: Patient or lesion identifier, used as the grouping key that prevents split
#: leakage. ``pandas.NA`` for corpora that ship no such identifier.
SUBJECT_ID: str = "subject_id"

#: Split assignment: ``train``, ``val`` or ``test``.
SPLIT: str = "split"

#: Full canonical schema, in the order columns are written to disk.
CANONICAL_COLUMNS: Tuple[str, ...] = (
    IMAGE_ID,
    IMAGE_PATH,
    SOURCE_INDEX,
    RAW_LABEL,
    LABEL_NAME,
    LABEL,
    RAW_SKIN_TONE,
    SKIN_TONE,
    GROUP_NAME,
    GROUP,
    SUBJECT_ID,
)

#: Columns that must be present and populated before a table can be used for
#: training. :data:`SPLIT` is added by the splitter, so it is not required here.
REQUIRED_CANONICAL_COLUMNS: Tuple[str, ...] = (
    IMAGE_ID,
    IMAGE_PATH,
    LABEL,
    GROUP,
)

#: Columns that may be named in ``data.split.stratify_columns``.
STRATIFIABLE_COLUMNS: Tuple[str, ...] = (LABEL, GROUP, LABEL_NAME, GROUP_NAME, SKIN_TONE)

#: Integer marker for a diagnosis that could not be mapped onto the configured
#: class vocabulary. Negative so it can never collide with a valid index.
UNKNOWN_LABEL: int = -1

#: Integer marker for a skin tone that could not be assigned to a group.
UNKNOWN_GROUP: int = -1
