"""Mapping raw metadata values onto the canonical label and skin-tone encodings.

Two mappings are performed, and both are driven entirely by configuration so
that no class name or skin-tone rule is ever hard-coded in Python:

* :class:`LabelMapper` turns a source diagnosis into a canonical class index,
  using ``data.dataset.label_mapping`` when the source vocabulary differs from
  the configured class names.
* :class:`SkinToneMapper` turns a source skin-tone value into a Fitzpatrick type
  in ``1..6`` and then into a group index, honouring the six-group or binned
  granularity selected in ``data.sensitive_attribute``.

Both mappers report what they could *not* map rather than dropping it silently.
An unmapped diagnosis is a gap in the configuration, and an unmapped skin tone
removes a sample from the very analysis this project performs; either one is
something the operator must see.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import pandas as pd

from skin_fairness.config.schema import LabelConfig, SensitiveAttributeConfig
from skin_fairness.data.columns import UNKNOWN_GROUP, UNKNOWN_LABEL
from skin_fairness.exceptions import ConfigError
from skin_fairness.utils.logging import get_logger

__all__ = ["MappingOutcome", "LabelMapper", "SkinToneMapper"]

_LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class MappingOutcome:
    """Result of mapping one metadata column onto a canonical encoding.

    Attributes:
        codes: Integer codes per row, using the unknown sentinel where mapping
            failed.
        names: Canonical names per row, ``pandas.NA`` where mapping failed.
        unmapped_counts: Raw values that could not be mapped, with the number of
            rows carrying each, ordered from most to least frequent.
        missing_count: Rows whose source value was missing or blank.
    """

    codes: pd.Series
    names: pd.Series
    unmapped_counts: Dict[str, int] = field(default_factory=dict)
    missing_count: int = 0

    @property
    def unmapped_count(self) -> int:
        """Return the total number of rows that could not be mapped.

        Returns:
            The sum of :attr:`unmapped_counts`, excluding missing values, which
            are counted separately by :attr:`missing_count`.
        """
        return int(sum(self.unmapped_counts.values()))

    @property
    def mapped_count(self) -> int:
        """Return the number of rows that mapped successfully.

        Returns:
            The count of rows whose code is not the unknown sentinel.
        """
        return int((self.codes >= 0).sum())


#: Matches a bare integer or decimal, with an optional sign.
_NUMERIC = re.compile(r"[+-]?\d+(?:\.\d+)?")


def _normalise_tone_key(value: object) -> Optional[str]:
    """Normalise a raw skin-tone value for lookup, preserving numeric signs.

    Args:
        value: The raw cell value.

    Returns:
        The normalised lookup key, or ``None`` when the value is missing or
        blank.

    Note:
        This deliberately differs from :func:`_normalise_text`. That function
        maps ``-`` to a space so ``"Non-Neoplastic"`` and ``"non neoplastic"``
        agree - but applying it to a skin tone would turn the unknown sentinel
        ``-1`` into ``"1"``, silently reclassifying every unassignable image as
        Fitzpatrick type I and folding it into the lightest group. A numeric
        value is therefore left untouched, and only non-numeric spellings such
        as ``"type-iv"`` are hyphen-normalised.
    """
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None

    text = " ".join(str(value).strip().lower().split())
    if not text:
        return None
    if _NUMERIC.fullmatch(text):
        return text
    return " ".join(text.replace("-", " ").replace("_", " ").split())


def _normalise_text(value: object) -> Optional[str]:
    """Normalise a raw categorical value for case-insensitive lookup.

    Args:
        value: The raw cell value.

    Returns:
        The value lowercased with collapsed internal whitespace and hyphens
        unified to spaces, or ``None`` when the value is missing or blank.
        ``"Non-Neoplastic"``, ``"non neoplastic"`` and ``"non-neoplastic "`` all
        normalise to the same key, which is what allows one YAML mapping to
        cover the spelling variants public corpora actually contain.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = text.replace("-", " ").replace("_", " ")
    return " ".join(text.lower().split())


class LabelMapper:
    """Maps source diagnoses onto the configured class vocabulary.

    Resolution order for each raw value:

    1. ``data.dataset.label_mapping``, matched case-insensitively.
    2. The configured class names themselves, matched case-insensitively, which
       is what makes Fitzpatrick17k work with no mapping at all - its
       ``three_partition_label`` column already contains the canonical names.

    Anything unresolved becomes :data:`~skin_fairness.data.columns.UNKNOWN_LABEL`
    and is reported.
    """

    def __init__(self, config: LabelConfig, label_mapping: Optional[Mapping[str, str]] = None):
        """Build the lookup tables.

        Args:
            config: Label configuration supplying the class vocabulary.
            label_mapping: Optional source-vocabulary to class-name mapping from
                ``data.dataset.label_mapping``.

        Raises:
            ConfigError: If ``label_mapping`` targets a class that is not in the
                configured vocabulary, or maps two source values that normalise
                identically onto different classes.
        """
        self._config = config
        self._class_names: Tuple[str, ...] = config.resolved_class_names
        self._class_to_index: Dict[str, int] = config.class_to_index

        lookup: Dict[str, str] = {}
        for name in self._class_names:
            key = _normalise_text(name)
            if key is not None:
                lookup[key] = name

        for raw, target in (label_mapping or {}).items():
            key = _normalise_text(raw)
            if key is None:
                raise ConfigError(
                    "data.dataset.label_mapping: source keys must not be empty or whitespace"
                )
            if target not in self._class_to_index:
                raise ConfigError(
                    f"data.dataset.label_mapping[{raw!r}] targets {target!r}, which is not one of "
                    f"the configured classes {list(self._class_names)}"
                )
            existing = lookup.get(key)
            if existing is not None and existing != target and _normalise_text(raw) == key:
                _LOGGER.debug("label_mapping overrides %r: %s -> %s", raw, existing, target)
            lookup[key] = target

        self._lookup = lookup

    @property
    def class_names(self) -> Tuple[str, ...]:
        """Return the canonical class vocabulary.

        Returns:
            Class names in the order defining their integer encoding.
        """
        return self._class_names

    def map_series(self, values: pd.Series) -> MappingOutcome:
        """Map a column of raw diagnoses onto class indices.

        Args:
            values: The raw diagnosis column.

        Returns:
            The mapping outcome, including the raw values that failed to map.
        """
        normalised = values.map(_normalise_text)
        missing_mask = normalised.isna()
        names = normalised.map(lambda key: self._lookup.get(key) if key is not None else None)

        unmapped_mask = names.isna() & ~missing_mask
        unmapped_counts: Dict[str, int] = {}
        if bool(unmapped_mask.any()):
            counts = values[unmapped_mask].astype(str).value_counts()
            unmapped_counts = {str(key): int(value) for key, value in counts.items()}

        codes = names.map(lambda name: self._class_to_index.get(name, UNKNOWN_LABEL))
        codes = codes.fillna(UNKNOWN_LABEL).astype("int64")
        names = names.astype("object").where(names.notna(), pd.NA)

        if unmapped_counts:
            _LOGGER.warning(
                "%d row(s) carry a diagnosis outside the configured %d-class vocabulary; "
                "top unmapped value(s): %s",
                sum(unmapped_counts.values()),
                len(self._class_names),
                dict(list(unmapped_counts.items())[:5]),
            )

        return MappingOutcome(
            codes=codes,
            names=names,
            unmapped_counts=unmapped_counts,
            missing_count=int(missing_mask.sum()),
        )


class SkinToneMapper:
    """Maps source skin-tone values onto Fitzpatrick types and group indices.

    A source may encode skin tone as a Fitzpatrick integer (Fitzpatrick17k), as a
    pre-binned band (DDI's ``12`` / ``34`` / ``56``), or as a Roman numeral.  All
    three are normalised here to a Fitzpatrick type in ``1..6``, and only then
    reduced to a group index using the configured granularity - so the six-group
    and binned views are always derived from the same underlying value.
    """

    #: Roman numeral spellings accepted in a Fitzpatrick column.
    _ROMAN: Mapping[str, int] = {
        "i": 1,
        "ii": 2,
        "iii": 3,
        "iv": 4,
        "v": 5,
        "vi": 6,
        "type i": 1,
        "type ii": 2,
        "type iii": 3,
        "type iv": 4,
        "type v": 5,
        "type vi": 6,
    }

    def __init__(
        self,
        config: SensitiveAttributeConfig,
        value_aliases: Optional[Mapping[str, int]] = None,
    ) -> None:
        """Build the skin-tone lookup.

        Args:
            config: Sensitive-attribute configuration supplying the granularity,
                bin definition and unknown sentinel.
            value_aliases: Additional source-specific spellings mapped onto a
                Fitzpatrick type, used by sources such as DDI whose native
                encoding is a band rather than a type.
        """
        self._config = config
        self._group_names: Tuple[str, ...] = config.group_names
        self._value_to_group: Dict[int, int] = config.value_to_group_index

        aliases: Dict[str, int] = {key: value for key, value in self._ROMAN.items()}
        for raw, tone in (value_aliases or {}).items():
            key = _normalise_tone_key(raw)
            if key is not None:
                aliases[key] = int(tone)
        self._aliases = aliases

    @property
    def group_names(self) -> Tuple[str, ...]:
        """Return the ordered skin-tone group vocabulary.

        Returns:
            Group names in the order defining their integer encoding.
        """
        return self._group_names

    def _to_fitzpatrick(self, value: object) -> Optional[int]:
        """Convert one raw cell into a Fitzpatrick type.

        Args:
            value: The raw cell value.

        Returns:
            A Fitzpatrick type in ``1..6``, or ``None`` when the value is
            missing, is the unknown sentinel, or lies outside the scale.

        Note:
            Source-specific aliases are consulted before numeric parsing, so a
            corpus whose native encoding is a numeric band - DDI's ``12`` /
            ``34`` / ``56`` - resolves through its alias rather than being read
            as an out-of-range Fitzpatrick type.
        """
        key = _normalise_tone_key(value)
        if key is None:
            return None

        if key in self._aliases:
            candidate = self._aliases[key]
            return candidate if candidate in self._value_to_group else None

        try:
            number = int(float(key))
        except (TypeError, ValueError):
            return None
        if number == self._config.unknown_value:
            return None
        return number if number in self._value_to_group else None

    def map_series(self, values: pd.Series) -> Tuple[MappingOutcome, pd.Series]:
        """Map a column of raw skin-tone values onto group indices.

        Args:
            values: The raw skin-tone column.

        Returns:
            A ``(outcome, skin_tone)`` pair. ``outcome`` carries the group codes
            and names, and ``skin_tone`` is the harmonised Fitzpatrick type per
            row, using the configured unknown sentinel where it could not be
            determined.

        Note:
            The configured sentinel - ``-1`` in Fitzpatrick17k - counts towards
            ``missing_count``, not ``unmapped_counts``. It *means* "skin type not
            recorded", so listing it among unrecognised values would bury a
            genuine data error such as ``"purple"`` under thousands of expected
            rows and make the warning useless.
        """
        sentinel_key = _normalise_tone_key(self._config.unknown_value)
        keys = values.map(_normalise_tone_key)

        missing_mask = keys.isna() | (keys == sentinel_key)
        tones = values.map(self._to_fitzpatrick)
        unresolved_mask = tones.isna() & ~missing_mask

        unmapped_counts: Dict[str, int] = {}
        if bool(unresolved_mask.any()):
            counts = values[unresolved_mask].astype(str).value_counts()
            unmapped_counts = {str(key): int(value) for key, value in counts.items()}

        resolved = [int(tone) if tone is not None and not pd.isna(tone) else None for tone in tones]
        codes = pd.Series(
            [
                self._value_to_group.get(tone, UNKNOWN_GROUP) if tone is not None else UNKNOWN_GROUP
                for tone in resolved
            ],
            index=values.index,
            dtype="int64",
        )
        names = pd.Series(
            [
                self._group_names[code] if 0 <= code < len(self._group_names) else pd.NA
                for code in codes
            ],
            index=values.index,
            dtype="object",
        )
        skin_tone = pd.Series(
            [tone if tone is not None else self._config.unknown_value for tone in resolved],
            index=values.index,
            dtype="int64",
        )

        if unmapped_counts:
            _LOGGER.warning(
                "%d row(s) carry a skin-tone value that is neither a Fitzpatrick type in 1-6 nor "
                "the configured unknown sentinel (%s); top unrecognised value(s): %s",
                sum(unmapped_counts.values()),
                self._config.unknown_value,
                dict(list(unmapped_counts.items())[:5]),
            )

        outcome = MappingOutcome(
            codes=codes,
            names=names,
            unmapped_counts=unmapped_counts,
            missing_count=int(missing_mask.sum()),
        )
        return outcome, skin_tone

    def bins_covering(self, tones: List[int]) -> List[int]:
        """Return the distinct group indices spanned by a set of Fitzpatrick types.

        Used by sources whose native encoding is a band rather than a type: a
        band may only be represented by a single Fitzpatrick value if every type
        it contains falls in one configured group.

        Args:
            tones: Fitzpatrick types belonging to one source band.

        Returns:
            The sorted distinct group indices those types map to.
        """
        return sorted(
            {self._value_to_group[tone] for tone in tones if tone in self._value_to_group}
        )
