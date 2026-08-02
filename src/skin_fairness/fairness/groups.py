"""Skin-tone grouping schemes.

Fairness is reported at **both** granularities from the same run:

* ``fitzpatrick_six`` - the six Fitzpatrick types, I through VI;
* ``fitzpatrick_binned`` - light (I-II), medium (III-IV), dark (V-VI).

Both are derived from the raw Fitzpatrick type stored with every prediction, not
from whichever grouping the model happened to be trained under. That matters:
the binned view has the statistical power to support a confident claim, while
the six-way view is where a disparity actually lives - collapsing V and VI into
"dark" can average away a gap that exists only at type VI. Reporting one without
the other is how a fairness study reaches a conclusion its own data does not
support.

A scheme is pure configuration plus a mapping, so adding one (a Monk scale, say)
means appending to :func:`build_grouping_schemes` and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from skin_fairness.config.schema import SensitiveAttributeConfig
from skin_fairness.constants import FITZPATRICK_SIX_GROUP_NAMES, FITZPATRICK_TYPES
from skin_fairness.data.columns import UNKNOWN_GROUP
from skin_fairness.enums import SkinToneGranularity
from skin_fairness.utils.logging import get_logger

__all__ = [
    "GroupingScheme",
    "build_grouping_schemes",
    "six_type_scheme",
    "binned_scheme",
]

_LOGGER = get_logger(__name__)

#: Readable labels for the six Fitzpatrick types, used in tables and figures.
_SIX_LABELS: Tuple[str, ...] = (
    "Fitzpatrick I",
    "Fitzpatrick II",
    "Fitzpatrick III",
    "Fitzpatrick IV",
    "Fitzpatrick V",
    "Fitzpatrick VI",
)


@dataclass(frozen=True)
class GroupingScheme:
    """A named partition of Fitzpatrick skin types into reporting groups.

    Attributes:
        key: Stable identifier used in file names and metric keys.
        label: Human-readable name for headings.
        group_names: Ordered group vocabulary; position defines the encoding.
        mapping: Fitzpatrick type in ``1..6`` mapped to a group index.
        display_names: Optional prettier names for figures, aligned with
            :attr:`group_names`.
    """

    key: str
    label: str
    group_names: Tuple[str, ...]
    mapping: Mapping[int, int]
    display_names: Optional[Tuple[str, ...]] = None

    @property
    def num_groups(self) -> int:
        """Return the number of groups in the scheme.

        Returns:
            The size of :attr:`group_names`.
        """
        return len(self.group_names)

    def display(self, index: int) -> str:
        """Return the label to show for a group.

        Args:
            index: Zero-based group index.

        Returns:
            The display name when one is configured, otherwise the group name.
        """
        if self.display_names is not None and 0 <= index < len(self.display_names):
            return self.display_names[index]
        return self.group_names[index]

    def assign(self, skin_tones: Union[Sequence[int], np.ndarray]) -> np.ndarray:
        """Map raw Fitzpatrick types onto group indices.

        Args:
            skin_tones: Raw Fitzpatrick types, one per sample. Values outside
                ``1..6`` - including the unknown sentinel - are mapped to
                :data:`~skin_fairness.data.columns.UNKNOWN_GROUP`.

        Returns:
            An ``int64`` array of group indices.
        """
        tones = np.asarray(skin_tones, dtype=np.int64).ravel()
        codes = np.full(tones.shape, UNKNOWN_GROUP, dtype=np.int64)
        for tone, group in self.mapping.items():
            codes[tones == tone] = group
        return codes

    def counts(self, codes: np.ndarray) -> Dict[str, int]:
        """Count samples per group.

        Args:
            codes: Group indices from :meth:`assign`.

        Returns:
            A mapping from group name to count, including groups with no
            samples so an empty stratum is visible rather than absent.
        """
        codes = np.asarray(codes, dtype=np.int64)
        return {name: int((codes == index).sum()) for index, name in enumerate(self.group_names)}

    def populated(self, codes: np.ndarray, minimum: int = 1) -> List[int]:
        """List the group indices with at least ``minimum`` samples.

        Args:
            codes: Group indices from :meth:`assign`.
            minimum: Smallest count that counts as populated.

        Returns:
            Group indices in ascending order. Every gap metric is computed over
            these only; including an empty group would make a max-min gap
            undefined or, worse, silently equal to the populated maximum.
        """
        codes = np.asarray(codes, dtype=np.int64)
        return [index for index in range(self.num_groups) if int((codes == index).sum()) >= minimum]


def six_type_scheme() -> GroupingScheme:
    """Build the six-way Fitzpatrick scheme.

    Returns:
        A scheme with one group per Fitzpatrick type.
    """
    return GroupingScheme(
        key="fitzpatrick_six",
        label="Fitzpatrick type (I-VI)",
        group_names=FITZPATRICK_SIX_GROUP_NAMES,
        mapping={tone: tone - 1 for tone in FITZPATRICK_TYPES},
        display_names=_SIX_LABELS,
    )


def binned_scheme(config: Optional[SensitiveAttributeConfig] = None) -> GroupingScheme:
    """Build the binned light / medium / dark scheme.

    Args:
        config: Sensitive-attribute configuration supplying the bin definition.
            The project default (light I-II, medium III-IV, dark V-VI) is used
            when omitted.

    Returns:
        A scheme with one group per bin, in the configured order.
    """
    settings = config or SensitiveAttributeConfig()
    names = tuple(settings.bins.keys())
    mapping: Dict[int, int] = {}
    for index, members in enumerate(settings.bins.values()):
        for tone in members:
            mapping[int(tone)] = index

    labels = tuple(f"{name.capitalize()} ({_roman_range(settings.bins[name])})" for name in names)
    return GroupingScheme(
        key="fitzpatrick_binned",
        label="Skin-tone bin",
        group_names=names,
        mapping=mapping,
        display_names=labels,
    )


def _roman_range(members: Sequence[int]) -> str:
    """Render a set of Fitzpatrick types as a Roman-numeral range.

    Args:
        members: Fitzpatrick types belonging to one bin.

    Returns:
        A label such as ``"I-II"``, or a single numeral when the bin holds one
        type.
    """
    numerals = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
    ordered = sorted(int(member) for member in members)
    if not ordered:
        return ""
    if len(ordered) == 1:
        return numerals.get(ordered[0], str(ordered[0]))
    return f"{numerals.get(ordered[0], ordered[0])}-{numerals.get(ordered[-1], ordered[-1])}"


def build_grouping_schemes(
    config: Optional[SensitiveAttributeConfig] = None,
    *,
    include_six: bool = True,
    include_binned: bool = True,
) -> List[GroupingScheme]:
    """Build every grouping scheme the fairness report covers.

    Args:
        config: Sensitive-attribute configuration supplying the bin definition.
        include_six: Include the six-way Fitzpatrick scheme.
        include_binned: Include the binned scheme.

    Returns:
        The schemes to evaluate, in reporting order. Both are returned by
        default regardless of which granularity the model trained under, because
        the two views answer different questions and a run should not have to be
        repeated to see the other one.
    """
    schemes: List[GroupingScheme] = []
    if include_six:
        schemes.append(six_type_scheme())
    if include_binned:
        schemes.append(binned_scheme(config))

    if config is not None and config.granularity is SkinToneGranularity.SIX and include_binned:
        _LOGGER.debug(
            "The run trained with six-way grouping; the binned view is still reported, derived "
            "from the same raw Fitzpatrick types"
        )
    return schemes
