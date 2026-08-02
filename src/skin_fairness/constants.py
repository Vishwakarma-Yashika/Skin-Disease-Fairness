"""Domain constants for skin-tone fairness in dermatological image classification.

This module is deliberately dependency-free (standard library only) so that it
can be imported by configuration validation, data preparation scripts and
notebooks without pulling in PyTorch.

Two vocabularies are fixed here and used consistently by every later milestone:

* **Diagnostic labels** - the three-partition and nine-partition taxonomies
  published with Fitzpatrick17k.
* **Skin-tone groups** - the Fitzpatrick scale, either as six individual types
  or collapsed into the light / medium / dark bins used as the project default.

Both vocabularies are stored in a fixed, sorted order.  The index of a class or
group in these tuples *is* its integer encoding, so a checkpoint trained today
remains interpretable by an evaluation script run months later.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Mapping, Tuple

from skin_fairness.enums import LabelScheme, SkinToneGranularity

__all__ = [
    "PACKAGE_NAME",
    "THREE_CLASS_NAMES",
    "NINE_CLASS_NAMES",
    "LABEL_SCHEME_CLASS_NAMES",
    "LABEL_SCHEME_COLUMNS",
    "FITZPATRICK_TYPES",
    "FITZPATRICK_UNKNOWN",
    "FITZPATRICK_SIX_GROUP_NAMES",
    "SKIN_TONE_BIN_NAMES",
    "SKIN_TONE_BIN_DEFINITION",
    "FITZPATRICK_COLUMN",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "ITA_BOUNDARIES",
    "ITA_CATEGORY_NAMES",
    "DEFAULT_SPLIT_FRACTIONS",
    "class_names_for",
    "num_classes_for",
    "label_column_for",
    "group_names_for",
    "num_groups_for",
    "fitzpatrick_to_bin",
    "fitzpatrick_to_group_index",
    "group_index_map",
]

PACKAGE_NAME: str = "skin_fairness"

# ---------------------------------------------------------------------------
# Diagnostic label taxonomies
# ---------------------------------------------------------------------------

#: Primary task. Order defines the integer encoding 0, 1, 2.
THREE_CLASS_NAMES: Tuple[str, ...] = (
    "benign",
    "malignant",
    "non-neoplastic",
)

#: Secondary task. Order defines the integer encoding 0 through 8.
NINE_CLASS_NAMES: Tuple[str, ...] = (
    "benign dermal",
    "benign epidermal",
    "benign melanocyte",
    "genodermatoses",
    "inflammatory",
    "malignant cutaneous lymphoma",
    "malignant dermal",
    "malignant epidermal",
    "malignant melanoma",
)

#: Class vocabulary for each supported label scheme.
LABEL_SCHEME_CLASS_NAMES: Mapping[LabelScheme, Tuple[str, ...]] = MappingProxyType(
    {
        LabelScheme.THREE_CLASS: THREE_CLASS_NAMES,
        LabelScheme.NINE_CLASS: NINE_CLASS_NAMES,
    }
)

#: Default metadata column holding the raw label for each scheme.  These are the
#: column names shipped in the Fitzpatrick17k metadata CSV; other datasets
#: override them through their own YAML file.
LABEL_SCHEME_COLUMNS: Mapping[LabelScheme, str] = MappingProxyType(
    {
        LabelScheme.THREE_CLASS: "three_partition_label",
        LabelScheme.NINE_CLASS: "nine_partition_label",
    }
)

# ---------------------------------------------------------------------------
# Sensitive attribute: Fitzpatrick skin type
# ---------------------------------------------------------------------------

#: Valid Fitzpatrick skin types.  The scale is 1-indexed by convention (I-VI).
FITZPATRICK_TYPES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)

#: Sentinel used in metadata for images whose skin type could not be assigned.
#: Fitzpatrick17k encodes these as ``-1``.
FITZPATRICK_UNKNOWN: int = -1

#: Group vocabulary for :attr:`SkinToneGranularity.SIX`.
FITZPATRICK_SIX_GROUP_NAMES: Tuple[str, ...] = (
    "fitzpatrick_i",
    "fitzpatrick_ii",
    "fitzpatrick_iii",
    "fitzpatrick_iv",
    "fitzpatrick_v",
    "fitzpatrick_vi",
)

#: Group vocabulary for :attr:`SkinToneGranularity.BINNED` - the project default.
SKIN_TONE_BIN_NAMES: Tuple[str, ...] = ("light", "medium", "dark")

#: Fitzpatrick types belonging to each bin.
SKIN_TONE_BIN_DEFINITION: Mapping[str, Tuple[int, ...]] = MappingProxyType(
    {
        "light": (1, 2),
        "medium": (3, 4),
        "dark": (5, 6),
    }
)

#: Default metadata column holding the Fitzpatrick skin type.
FITZPATRICK_COLUMN: str = "fitzpatrick_scale"

# ---------------------------------------------------------------------------
# Individual Typology Angle (ITA)
# ---------------------------------------------------------------------------

#: Upper ITA boundaries (degrees) separating the six standard skin-tone
#: categories, ordered from lightest to darkest.  Used by Milestone 2 to derive
#: a skin-tone proxy for datasets that ship no Fitzpatrick annotation.
#: An ITA above ``55`` is "very light"; below ``-30`` is "dark".
ITA_BOUNDARIES: Tuple[float, ...] = (55.0, 41.0, 28.0, 10.0, -30.0)

#: Names of the six ITA categories delimited by :data:`ITA_BOUNDARIES`.
ITA_CATEGORY_NAMES: Tuple[str, ...] = (
    "very_light",
    "light",
    "intermediate",
    "tan",
    "brown",
    "dark",
)

# ---------------------------------------------------------------------------
# Image normalisation
# ---------------------------------------------------------------------------

#: ImageNet channel means (RGB), matching the statistics used to pretrain the
#: ``timm`` backbones this project fine-tunes.
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)

#: ImageNet channel standard deviations (RGB).
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

#: Default train/val/test proportions for the primary dataset.
DEFAULT_SPLIT_FRACTIONS: Tuple[float, float, float] = (0.70, 0.15, 0.15)


# ---------------------------------------------------------------------------
# Derivation helpers
# ---------------------------------------------------------------------------


def class_names_for(scheme: LabelScheme) -> Tuple[str, ...]:
    """Return the ordered class vocabulary for a label scheme.

    Args:
        scheme: The diagnostic label granularity.

    Returns:
        Class names in the order that defines their integer encoding.
    """
    return LABEL_SCHEME_CLASS_NAMES[scheme]


def num_classes_for(scheme: LabelScheme) -> int:
    """Return the number of output units required by a label scheme.

    Args:
        scheme: The diagnostic label granularity.

    Returns:
        The number of distinct classes.
    """
    return len(LABEL_SCHEME_CLASS_NAMES[scheme])


def label_column_for(scheme: LabelScheme) -> str:
    """Return the default metadata column holding the raw label.

    Args:
        scheme: The diagnostic label granularity.

    Returns:
        The Fitzpatrick17k column name for that scheme.
    """
    return LABEL_SCHEME_COLUMNS[scheme]


def group_names_for(granularity: SkinToneGranularity) -> Tuple[str, ...]:
    """Return the ordered skin-tone group vocabulary.

    Args:
        granularity: Six individual Fitzpatrick types, or three collapsed bins.

    Returns:
        Group names in the order that defines their integer encoding.
    """
    if granularity is SkinToneGranularity.SIX:
        return FITZPATRICK_SIX_GROUP_NAMES
    return SKIN_TONE_BIN_NAMES


def num_groups_for(granularity: SkinToneGranularity) -> int:
    """Return the number of skin-tone groups at a given granularity.

    Args:
        granularity: Six individual Fitzpatrick types, or three collapsed bins.

    Returns:
        The number of distinct groups.
    """
    return len(group_names_for(granularity))


def fitzpatrick_to_bin(fitzpatrick_type: int) -> str:
    """Collapse a Fitzpatrick type into its light / medium / dark bin.

    Args:
        fitzpatrick_type: An integer in ``1..6``.

    Returns:
        One of ``"light"``, ``"medium"`` or ``"dark"``.

    Raises:
        ValueError: If ``fitzpatrick_type`` is outside ``1..6``.  Unknown values
            must be filtered or imputed by the caller before this point, because
            silently bucketing them would corrupt every fairness statistic.
    """
    for bin_name, members in SKIN_TONE_BIN_DEFINITION.items():
        if fitzpatrick_type in members:
            return bin_name
    raise ValueError(
        f"Fitzpatrick type {fitzpatrick_type!r} is outside the valid range "
        f"{FITZPATRICK_TYPES}; unknown values ({FITZPATRICK_UNKNOWN}) must be "
        "dropped or imputed before binning."
    )


def group_index_map(granularity: SkinToneGranularity) -> Dict[int, int]:
    """Build the mapping from Fitzpatrick type to group index.

    Args:
        granularity: Six individual Fitzpatrick types, or three collapsed bins.

    Returns:
        A dictionary mapping each Fitzpatrick type in ``1..6`` to its zero-based
        group index, consistent with :func:`group_names_for`.
    """
    if granularity is SkinToneGranularity.SIX:
        return {fitzpatrick_type: fitzpatrick_type - 1 for fitzpatrick_type in FITZPATRICK_TYPES}
    bin_to_index = {name: index for index, name in enumerate(SKIN_TONE_BIN_NAMES)}
    return {
        fitzpatrick_type: bin_to_index[fitzpatrick_to_bin(fitzpatrick_type)]
        for fitzpatrick_type in FITZPATRICK_TYPES
    }


def fitzpatrick_to_group_index(fitzpatrick_type: int, granularity: SkinToneGranularity) -> int:
    """Encode a Fitzpatrick type as a zero-based group index.

    Args:
        fitzpatrick_type: An integer in ``1..6``.
        granularity: Six individual Fitzpatrick types, or three collapsed bins.

    Returns:
        The zero-based index of the group, consistent with :func:`group_names_for`.

    Raises:
        ValueError: If ``fitzpatrick_type`` is outside ``1..6``.
    """
    if fitzpatrick_type not in FITZPATRICK_TYPES:
        raise ValueError(
            f"Fitzpatrick type {fitzpatrick_type!r} is outside the valid range "
            f"{FITZPATRICK_TYPES}; unknown values ({FITZPATRICK_UNKNOWN}) must be "
            "dropped or imputed before encoding."
        )
    return group_index_map(granularity)[fitzpatrick_type]
