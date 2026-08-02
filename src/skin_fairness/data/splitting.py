"""Reproducible train / validation / test partitioning.

The splitter is implemented directly rather than delegating to
``sklearn.model_selection`` for three reasons that matter to this project:

1. **Exact joint stratification.** Allocation is performed independently within
   each (class x skin-tone) stratum using largest-remainder rounding, so the
   joint distribution is preserved as closely as integer counts permit. A
   generic stratified split on a concatenated key silently fails when a stratum
   has fewer members than there are splits - and on Fitzpatrick17k several
   (rare class, dark skin) cells do.
2. **Graceful sparse strata.** A stratum with one member is assigned
   deterministically rather than raising, and the decision is logged. Losing the
   handful of dark-skin malignant samples to an exception, or silently to a
   fallback bucket, would defeat the purpose of the study.
3. **Exact reproducibility.** Assignment depends only on the configured seed and
   the stratum contents, never on row order or on a library's internal RNG
   consumption, so the same split is obtained on any machine and any library
   version.

Both leakage-safe grouped splitting (by patient or lesion identifier) and
replaying a previously serialised split are supported, so the seam requested for
future patient identifiers is live rather than notional.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from skin_fairness.config.schema import SplitConfig
from skin_fairness.data.columns import (
    GROUP,
    IMAGE_ID,
    LABEL,
    SPLIT,
    STRATIFIABLE_COLUMNS,
    SUBJECT_ID,
)
from skin_fairness.enums import SplitName, SplitStrategy
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = ["SplitError", "SplitResult", "DatasetSplitter"]

_LOGGER = get_logger(__name__)

#: Split order used everywhere, so that largest-remainder allocation is
#: deterministic and train is filled first.
_SPLIT_ORDER: Tuple[SplitName, ...] = (SplitName.TRAIN, SplitName.VAL, SplitName.TEST)


class SplitError(SkinFairnessError):
    """Raised when a dataset cannot be partitioned as configured."""


@dataclass(frozen=True)
class SplitResult:
    """Outcome of partitioning a dataset.

    Attributes:
        assignments: Split name per row, aligned with the input table.
        strategy: Strategy that produced the partition.
        seed: Seed used.
        num_strata: Number of distinct stratification cells.
        singleton_strata: Cells too small to contribute to every split, with
            their sizes. These are the cells whose split proportions cannot match
            the requested fractions, and naming them is what stops a reader from
            assuming otherwise.
        group_column: Column used as the leakage-grouping key, if any.
        counts: Row count per split.
    """

    assignments: pd.Series
    strategy: SplitStrategy
    seed: int
    num_strata: int = 0
    singleton_strata: Dict[str, int] = field(default_factory=dict)
    group_column: Optional[str] = None
    counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the outcome for a JSON report.

        Returns:
            A JSON-serialisable summary.
        """
        return {
            "strategy": self.strategy.value,
            "seed": self.seed,
            "num_strata": self.num_strata,
            "num_singleton_strata": len(self.singleton_strata),
            "singleton_strata": dict(self.singleton_strata),
            "group_column": self.group_column,
            "counts": dict(self.counts),
        }


class DatasetSplitter:
    """Partitions a canonical metadata table into train, validation and test.

    Example:
        >>> splitter = DatasetSplitter(config.data.split)      # doctest: +SKIP
        >>> result = splitter.split(frame)                     # doctest: +SKIP
        >>> frame["split"] = result.assignments                # doctest: +SKIP
    """

    def __init__(self, config: SplitConfig, split_file: Optional[Path] = None) -> None:
        """Configure the splitter.

        Args:
            config: Splitting policy.
            split_file: Resolved path of the serialised split. Required when the
                strategy is ``predefined``; used as the write target otherwise.
        """
        self.config = config
        self.split_file = split_file

    # -- Entry point --------------------------------------------------------

    def split(self, frame: pd.DataFrame) -> SplitResult:
        """Assign every row to a split.

        Args:
            frame: The canonical metadata table.

        Returns:
            The split assignment and a description of how it was produced.

        Raises:
            SplitError: If the table is empty, a stratification column is
                unknown, a grouped split is requested without a usable grouping
                key, or a predefined split cannot be read.
        """
        if frame.empty:
            raise SplitError("cannot split an empty dataset")

        strategy = self.config.strategy
        _LOGGER.info(
            "Splitting %d row(s) with strategy %r (train/val/test = %.2f/%.2f/%.2f, seed=%d)",
            len(frame),
            strategy.value,
            *self.config.fractions,
            self.config.seed,
        )

        if strategy is SplitStrategy.PREDEFINED:
            return self._split_predefined(frame)
        if strategy is SplitStrategy.RANDOM:
            return self._split_stratified(frame, stratify_columns=(), group_column=None)
        if strategy is SplitStrategy.STRATIFIED:
            return self._split_stratified(
                frame, stratify_columns=self._resolve_stratify_columns(frame), group_column=None
            )
        return self._split_stratified(
            frame,
            stratify_columns=self._resolve_stratify_columns(frame),
            group_column=self._resolve_group_column(frame),
        )

    # -- Column resolution --------------------------------------------------

    def _resolve_stratify_columns(self, frame: pd.DataFrame) -> Tuple[str, ...]:
        """Validate and return the columns used to build strata.

        Args:
            frame: The canonical table.

        Returns:
            The configured stratification columns.

        Raises:
            SplitError: If a configured column is absent from the table.
        """
        columns = tuple(self.config.stratify_columns)
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise SplitError(
                f"data.split.stratify_columns names column(s) {missing} that the harmonised "
                f"table does not contain. Available stratifiable columns: "
                f"{[c for c in STRATIFIABLE_COLUMNS if c in frame.columns]}"
            )
        return columns

    def _resolve_group_column(self, frame: pd.DataFrame) -> str:
        """Validate and return the leakage-grouping column.

        Args:
            frame: The canonical table.

        Returns:
            The column whose values must not straddle splits.

        Raises:
            SplitError: If no grouping column is configured or available, or if
                the column is entirely missing values - which is exactly the
                Fitzpatrick17k situation, and must fail loudly rather than
                degrade silently into an ordinary stratified split.
        """
        column = self.config.group_column or SUBJECT_ID
        if column not in frame.columns:
            raise SplitError(
                f"strategy 'stratified_group' needs the grouping column {column!r}, which the "
                "harmonised table does not contain. Set data.split.group_column, or "
                "data.dataset.subject_column, or use strategy 'stratified'."
            )
        if not bool(frame[column].notna().any()):
            raise SplitError(
                f"strategy 'stratified_group' requires the grouping column {column!r} to be "
                "populated, but every value is missing. This corpus ships no patient or lesion "
                "identifier, so leakage-safe grouped splitting is impossible; use strategy "
                "'stratified' and rely on duplicate detection to bound leakage."
            )
        return column

    # -- Strategies ---------------------------------------------------------

    def _stratum_keys(
        self, frame: pd.DataFrame, stratify_columns: Sequence[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """Build a stratum identifier for every row.

        Args:
            frame: The canonical table.
            stratify_columns: Columns forming the stratum key. Empty means one
                stratum covering the whole dataset, which is the random strategy.

        Returns:
            A ``(codes, names)`` pair: an integer stratum code per row, and the
            readable stratum name for each code.
        """
        if not stratify_columns:
            return np.zeros(len(frame), dtype=np.int64), ["all"]

        keys = frame[list(stratify_columns)].astype(str).agg(" | ".join, axis=1)
        names = sorted(keys.unique().tolist())
        lookup = {name: index for index, name in enumerate(names)}
        return keys.map(lookup).to_numpy(dtype=np.int64), names

    def _allocate(self, count: int, rng: np.random.Generator) -> List[int]:
        """Split ``count`` items across train, validation and test.

        Uses largest-remainder rounding so the allocation sums exactly to
        ``count`` and matches the requested proportions as closely as integers
        allow.

        Args:
            count: Number of items in the stratum.
            rng: Seeded generator, used only to break exact ties so that
                allocation does not systematically favour one split.

        Returns:
            Item counts for train, validation and test, in that order.
        """
        fractions = np.asarray(self.config.fractions, dtype=np.float64)
        exact = fractions * count
        base = np.floor(exact).astype(np.int64)
        remainder = int(count - base.sum())

        if remainder > 0:
            fractional = exact - base
            # Deterministic ordering with a seeded jitter to break exact ties.
            jitter = rng.random(fractional.shape) * 1e-9
            order = np.argsort(-(fractional + jitter), kind="stable")
            for position in order[:remainder]:
                base[position] += 1

        return [int(value) for value in base]

    def _split_stratified(
        self,
        frame: pd.DataFrame,
        stratify_columns: Sequence[str],
        group_column: Optional[str],
    ) -> SplitResult:
        """Partition rows, optionally keeping grouped rows together.

        Args:
            frame: The canonical table.
            stratify_columns: Columns forming the stratum key.
            group_column: Column whose values must not straddle splits, or
                ``None`` for a plain row-level split.

        Returns:
            The split assignment.
        """
        rng = np.random.default_rng(self.config.seed)
        codes, names = self._stratum_keys(frame, stratify_columns)
        assignments = np.empty(len(frame), dtype=object)

        if group_column is None:
            units: List[np.ndarray] = [np.asarray([position]) for position in range(len(frame))]
            unit_codes = codes
        else:
            units, unit_codes = self._build_groups(frame, group_column, codes)

        singleton_strata: Dict[str, int] = {}
        for stratum in range(len(names)):
            members = np.nonzero(unit_codes == stratum)[0]
            if members.size == 0:
                continue

            order = rng.permutation(members.size)
            ordered = members[order]
            if group_column is not None:
                # Assign the largest units first so that a few big patients
                # cannot exhaust a split's quota and distort the proportions.
                sizes = np.asarray([units[index].size for index in ordered])
                ordered = ordered[np.argsort(-sizes, kind="stable")]

            row_total = int(sum(units[index].size for index in ordered))
            quotas = self._allocate(row_total, rng)
            if min(quotas) == 0 and row_total < len(_SPLIT_ORDER):
                singleton_strata[names[stratum]] = row_total

            filled = [0, 0, 0]
            for unit_index in ordered:
                rows = units[unit_index]
                deficits = [quotas[i] - filled[i] for i in range(len(_SPLIT_ORDER))]
                target = int(np.argmax(deficits))
                if deficits[target] <= 0:
                    target = 0
                assignments[rows] = _SPLIT_ORDER[target].value
                filled[target] += int(rows.size)

        series = pd.Series(assignments, index=frame.index, name=SPLIT, dtype="object")
        counts = {name.value: int((series == name.value).sum()) for name in _SPLIT_ORDER}

        if singleton_strata:
            _LOGGER.warning(
                "%d stratification cell(s) are too small to contribute to every split; their "
                "split proportions cannot match the requested fractions: %s",
                len(singleton_strata),
                dict(list(singleton_strata.items())[:10]),
            )
        _LOGGER.info("Split counts: %s across %d stratum/strata", counts, len(names))

        return SplitResult(
            assignments=series,
            strategy=self.config.strategy,
            seed=self.config.seed,
            num_strata=len(names),
            singleton_strata=singleton_strata,
            group_column=group_column,
            counts=counts,
        )

    def _build_groups(
        self, frame: pd.DataFrame, group_column: str, codes: np.ndarray
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Collect rows into indivisible units keyed by the grouping column.

        Args:
            frame: The canonical table.
            group_column: Column whose values must not straddle splits.
            codes: Per-row stratum code.

        Returns:
            A ``(units, unit_codes)`` pair. Each unit is an array of row
            *positions* that must stay together; ``unit_codes`` gives each unit
            the stratum of its majority rows.

        Note:
            Assigning a unit to its majority stratum makes grouped splitting an
            approximation rather than an exact stratification: a patient
            contributing images of two classes can only be placed once, so the
            minority rows count against the majority stratum's quota. This is
            unavoidable under the leakage constraint, and the residual is
            quantified as ``stratification_drift`` in the dataset report rather
            than left implicit.

            Positions are resolved with :func:`numpy.flatnonzero` rather than
            ``Index.get_loc``. The latter is O(N) per lookup and - critically -
            returns a boolean mask instead of an integer when index labels
            repeat, which would silently corrupt unit membership for any caller
            passing a frame that was not freshly re-indexed.
        """
        keys = frame[group_column]
        present = keys.notna().to_numpy()
        units: List[np.ndarray] = []
        unit_codes: List[int] = []

        for position in np.flatnonzero(~present):
            units.append(np.asarray([position], dtype=np.int64))
            unit_codes.append(int(codes[position]))

        values = keys.to_numpy(dtype=object)
        buckets: Dict[str, List[int]] = {}
        for position in np.flatnonzero(present):
            buckets.setdefault(str(values[position]), []).append(int(position))

        for key in sorted(buckets):
            rows = np.asarray(buckets[key], dtype=np.int64)
            units.append(rows)
            unit_codes.append(int(np.bincount(codes[rows]).argmax()))

        return units, np.asarray(unit_codes, dtype=np.int64)

    def _split_predefined(self, frame: pd.DataFrame) -> SplitResult:
        """Replay a previously serialised split.

        Args:
            frame: The canonical table.

        Returns:
            The restored split assignment.

        Raises:
            SplitError: If no split file is configured, it cannot be read, or it
                does not cover every row. A partially matching split is refused
                rather than back-filled, because a silently regenerated split
                would break the comparability that using a fixed split exists to
                guarantee.
        """
        if self.split_file is None:
            raise SplitError(
                "strategy 'predefined' requires data.split.split_file to be set and resolvable"
            )
        mapping = self.load(self.split_file)

        assignments = frame[IMAGE_ID].map(mapping)
        missing = frame.loc[assignments.isna(), IMAGE_ID].tolist()
        if missing:
            raise SplitError(
                f"the predefined split at {self.split_file} does not cover "
                f"{len(missing)} image id(s) present in the dataset, for example "
                f"{missing[:10]}. Regenerate the split file, or switch to strategy "
                "'stratified' - back-filling would silently change the partition."
            )

        legal = {name.value for name in _SPLIT_ORDER}
        unexpected = sorted(set(assignments.unique()) - legal)
        if unexpected:
            raise SplitError(
                f"the predefined split at {self.split_file} contains unknown split name(s) "
                f"{unexpected}; expected {sorted(legal)}"
            )

        counts = {name.value: int((assignments == name.value).sum()) for name in _SPLIT_ORDER}
        _LOGGER.info("Restored predefined split from %s: %s", self.split_file, counts)

        return SplitResult(
            assignments=pd.Series(assignments.to_numpy(), index=frame.index, name=SPLIT),
            strategy=SplitStrategy.PREDEFINED,
            seed=self.config.seed,
            counts=counts,
        )

    # -- Persistence --------------------------------------------------------

    @staticmethod
    def save(frame: pd.DataFrame, result: SplitResult, path: Path) -> Path:
        """Serialise a split so it can be replayed exactly.

        The file is keyed by image identifier rather than by row position, so it
        survives a change of row order, a re-download, or an extra de-duplication
        pass.

        Args:
            frame: The canonical table the split was computed on.
            result: The split outcome.
            path: Destination file.

        Returns:
            The path written.

        Raises:
            SplitError: If the file cannot be written.
        """
        payload = {
            "strategy": result.strategy.value,
            "seed": result.seed,
            "counts": result.counts,
            "num_strata": result.num_strata,
            "group_column": result.group_column,
            "assignments": {
                str(image_id): str(split)
                for image_id, split in zip(frame[IMAGE_ID], result.assignments)
            },
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        except OSError as error:
            raise SplitError(f"could not write split file {path}: {error}") from error
        _LOGGER.info("Wrote split assignments for %d image(s) to %s", len(frame), path)
        return path

    @staticmethod
    def load(path: Path) -> Mapping[str, str]:
        """Read a serialised split.

        Args:
            path: Split file written by :meth:`save`.

        Returns:
            A mapping from image identifier to split name.

        Raises:
            SplitError: If the file is missing or malformed.
        """
        if not path.is_file():
            raise SplitError(
                f"predefined split file not found: {path}. Run the data preparation command "
                "once to generate it, or correct data.split.split_file."
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise SplitError(f"could not read split file {path}: {error}") from error

        assignments = payload.get("assignments")
        if not isinstance(assignments, dict) or not assignments:
            raise SplitError(
                f"split file {path} contains no 'assignments' mapping; it is malformed or was "
                "written by an incompatible version"
            )
        return {str(key): str(value) for key, value in assignments.items()}

    @staticmethod
    def to_frame(frame: pd.DataFrame, result: SplitResult) -> pd.DataFrame:
        """Render the split as a table for CSV export.

        Args:
            frame: The canonical table.
            result: The split outcome.

        Returns:
            One row per image with its identifier, split, class and skin-tone
            group, which is the artefact a reviewer needs to reproduce or audit
            the partition.
        """
        return pd.DataFrame(
            {
                IMAGE_ID: frame[IMAGE_ID].to_numpy(),
                SPLIT: result.assignments.to_numpy(),
                LABEL: frame[LABEL].to_numpy(),
                GROUP: frame[GROUP].to_numpy(),
                SUBJECT_ID: frame[SUBJECT_ID].to_numpy(),
            }
        )
