"""Cross-corpus contamination detection.

The most consequential leakage in this project is not within a corpus but
*between* corpora.  Fitzpatrick17k is assembled from public dermatology atlases
(DermaAmin, Atlas Dermatologico).  DDI, PASSION and DermaCon-IN are curated
separately, but nothing guarantees that no image - or no re-encoded copy of one -
appears in both.  Any overlap means the external evaluation is scored partly on
training data, and the headline claim of the study ("performance generalises to a
skin-tone-balanced external set") is quietly false.

Within-corpus de-duplication cannot detect this: it only ever compares a corpus
with itself.  :class:`ContaminationDetector` compares the *training* corpus
against each external corpus using the same perceptual fingerprints, and reports
every match.

The result is deliberately a **report, not a silent filter**.  Removing an
overlapping image from the external set changes what is being measured, and that
is the researcher's decision to make and to disclose - not something a data
loader should do quietly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from skin_fairness.config.schema import DuplicateConfig
from skin_fairness.data.columns import GROUP_NAME, IMAGE_ID, IMAGE_PATH, LABEL_NAME, SPLIT
from skin_fairness.data.hashing import HashResult, cache_key, compute_hashes, hamming_distances
from skin_fairness.enums import SplitName
from skin_fairness.utils.logging import get_logger

__all__ = ["ContaminationMatch", "ContaminationReport", "ContaminationDetector"]

_LOGGER = get_logger(__name__)

#: Rows compared per block, bounding the temporary allocation.
_CHUNK = 256

#: Columns of the contamination table written to the report directory.
_REPORT_COLUMNS = (
    "external_dataset",
    "external_image_id",
    "external_label",
    "external_group",
    "train_image_id",
    "train_split",
    "train_label",
    "train_group",
    "distance",
    "label_agrees",
)


@dataclass(frozen=True)
class ContaminationMatch:
    """One image present in both the training corpus and an external corpus.

    Attributes:
        external_index: Row position in the external table.
        external_image_id: Identifier in the external corpus.
        train_index: Row position in the training table.
        train_image_id: Identifier in the training corpus.
        train_split: Split the training-corpus copy belongs to.
        distance: Hamming distance between the two fingerprints.
        external_label: Class name in the external corpus.
        train_label: Class name in the training corpus.
        external_group: Skin-tone group in the external corpus.
        train_group: Skin-tone group in the training corpus.
    """

    external_index: int
    external_image_id: str
    train_index: int
    train_image_id: str
    train_split: str
    distance: int
    external_label: str = ""
    train_label: str = ""
    external_group: str = ""
    train_group: str = ""

    @property
    def label_agrees(self) -> bool:
        """Report whether both corpora assign the same class.

        Returns:
            ``True`` when the labels match. A *disagreement* is doubly
            informative: the same image is annotated two different ways, so at
            least one corpus is wrong about it.
        """
        return self.external_label == self.train_label


@dataclass(frozen=True)
class ContaminationReport:
    """Outcome of comparing one external corpus against the training corpus.

    Attributes:
        train_dataset: Registry name of the training corpus.
        external_dataset: Registry name of the external corpus.
        enabled: Whether the comparison actually ran.
        method: Fingerprinting algorithm used.
        max_distance: Threshold applied.
        train_images: Training rows compared.
        external_images: External rows compared.
        matches: Every detected overlap.
    """

    train_dataset: str
    external_dataset: str
    enabled: bool
    method: str
    max_distance: int
    train_images: int = 0
    external_images: int = 0
    matches: List[ContaminationMatch] = field(default_factory=list)

    @property
    def num_contaminated(self) -> int:
        """Return how many external images appear in the training corpus.

        Returns:
            The number of distinct external rows with at least one match.
        """
        return len({match.external_index for match in self.matches})

    @property
    def contaminated_fraction(self) -> float:
        """Return the share of the external corpus that is contaminated.

        Returns:
            ``num_contaminated / external_images``, or ``0.0`` for an empty
            corpus. This is the number that must be disclosed alongside any
            external result.
        """
        if self.external_images <= 0:
            return 0.0
        return self.num_contaminated / self.external_images

    @property
    def leaked_from_training_split(self) -> int:
        """Count matches whose training copy is in the training split itself.

        Returns:
            The number of matches against a row the model will actually have
            been trained on. These are the unambiguous leaks; a match against
            the training corpus's own held-out split is a milder finding.
        """
        return len(
            {m.external_index for m in self.matches if m.train_split == SplitName.TRAIN.value}
        )

    @property
    def conflicting_labels(self) -> int:
        """Count matched pairs whose two corpora disagree on the diagnosis.

        Returns:
            The number of matches with differing class names.
        """
        return sum(1 for match in self.matches if not match.label_agrees)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the report for JSON output.

        Returns:
            A JSON-serialisable summary.
        """
        return {
            "train_dataset": self.train_dataset,
            "external_dataset": self.external_dataset,
            "enabled": self.enabled,
            "method": self.method,
            "max_distance": self.max_distance,
            "train_images": self.train_images,
            "external_images": self.external_images,
            "num_matches": len(self.matches),
            "num_contaminated": self.num_contaminated,
            "contaminated_fraction": round(self.contaminated_fraction, 5),
            "leaked_from_training_split": self.leaked_from_training_split,
            "conflicting_labels": self.conflicting_labels,
        }

    def to_frame(self) -> pd.DataFrame:
        """Render the matches as a table for CSV export.

        Returns:
            One row per matched pair. Empty with the correct columns when no
            overlap was found.
        """
        if not self.matches:
            return pd.DataFrame(columns=list(_REPORT_COLUMNS))
        return pd.DataFrame.from_records(
            [
                {
                    "external_dataset": self.external_dataset,
                    "external_image_id": match.external_image_id,
                    "external_label": match.external_label,
                    "external_group": match.external_group,
                    "train_image_id": match.train_image_id,
                    "train_split": match.train_split,
                    "train_label": match.train_label,
                    "train_group": match.train_group,
                    "distance": match.distance,
                    "label_agrees": match.label_agrees,
                }
                for match in self.matches
            ],
            columns=list(_REPORT_COLUMNS),
        )


class ContaminationDetector:
    """Compares an external evaluation corpus against the training corpus.

    Example:
        >>> detector = ContaminationDetector(config.data.duplicates)  # doctest: +SKIP
        >>> report = detector.compare(train_frame, ddi_frame, "fitzpatrick17k", "ddi")
        >>> report.contaminated_fraction                              # doctest: +SKIP
        0.0
    """

    def __init__(self, config: DuplicateConfig, cache: Optional[Dict[str, str]] = None) -> None:
        """Configure the detector.

        Args:
            config: Source of the fingerprint parameters - method, hash size,
                distance threshold and worker count - shared with within-corpus
                duplicate detection so both use the same notion of "the same
                image". Its ``enabled`` flag is *not* consulted; see
                :meth:`compare`.
            cache: Optional fingerprint cache, keyed as by
                :func:`~skin_fairness.data.hashing.cache_key`. The mapping is
                mutated in place, so passing one shared dictionary across several
                comparisons fingerprints each corpus only once.
        """
        self.config = config
        # `cache or {}` would be wrong: an empty dictionary supplied by the
        # caller is falsy, so the caller's object would be silently replaced and
        # every write would go to a throwaway dict.
        self.cache: Dict[str, str] = {} if cache is None else cache

    def _fingerprint(self, frame: pd.DataFrame) -> HashResult:
        """Fingerprint every image in a table, populating the shared cache.

        Args:
            frame: A canonical metadata table.

        Returns:
            The fingerprints and any failures.

        Note:
            Results are written back into :attr:`cache`. Without that the cache
            would only ever be read, and the training corpus - by far the larger
            of the two - would be re-hashed once per external dataset.
        """
        paths = [Path(str(value)) for value in frame[IMAGE_PATH].tolist()]
        result = compute_hashes(
            paths,
            method=self.config.method,
            hash_size=self.config.hash_size,
            workers=self.config.workers,
            cached=self.cache,
        )
        for position, digest in zip(result.indices.tolist(), result.hex_digests()):
            key = cache_key(paths[int(position)])
            if key is not None:
                self.cache[key] = digest
        return result

    def compare(
        self,
        train_frame: pd.DataFrame,
        external_frame: pd.DataFrame,
        train_dataset: str,
        external_dataset: str,
    ) -> ContaminationReport:
        """Find images shared between the training and external corpora.

        Args:
            train_frame: The prepared training table, ideally carrying a
                ``split`` column so leaks from the training split proper can be
                distinguished from matches against its held-out splits.
            external_frame: The prepared external table.
            train_dataset: Registry name of the training corpus.
            external_dataset: Registry name of the external corpus.

        Returns:
            The contamination report. An empty corpus yields a report with
            ``enabled=False`` so callers need no special case.
        """
        # Deliberately NOT gated on ``duplicates.enabled``. Within-corpus
        # de-duplication and cross-corpus contamination are separate decisions:
        # a study may legitimately keep every duplicate row while still needing
        # to know that its external evaluation set overlaps the training data.
        # The duplicate settings supply only the fingerprint parameters.
        if train_frame.empty or external_frame.empty:
            return ContaminationReport(
                train_dataset=train_dataset,
                external_dataset=external_dataset,
                enabled=False,
                method=self.config.method.value,
                max_distance=self.config.max_distance,
                train_images=len(train_frame),
                external_images=len(external_frame),
            )

        _LOGGER.info(
            "Checking %s (%d image(s)) for contamination from %s (%d image(s))",
            external_dataset,
            len(external_frame),
            train_dataset,
            len(train_frame),
        )

        train_hashes = self._fingerprint(train_frame)
        external_hashes = self._fingerprint(external_frame)
        if train_hashes.num_hashed == 0 or external_hashes.num_hashed == 0:
            _LOGGER.warning(
                "Contamination check skipped: %d training and %d external image(s) could be "
                "fingerprinted",
                train_hashes.num_hashed,
                external_hashes.num_hashed,
            )
            return ContaminationReport(
                train_dataset=train_dataset,
                external_dataset=external_dataset,
                enabled=True,
                method=self.config.method.value,
                max_distance=self.config.max_distance,
                train_images=train_hashes.num_hashed,
                external_images=external_hashes.num_hashed,
            )

        matches = self._match(train_frame, external_frame, train_hashes, external_hashes)

        report = ContaminationReport(
            train_dataset=train_dataset,
            external_dataset=external_dataset,
            enabled=True,
            method=self.config.method.value,
            max_distance=self.config.max_distance,
            train_images=train_hashes.num_hashed,
            external_images=external_hashes.num_hashed,
            matches=matches,
        )
        self._log(report)
        return report

    def _match(
        self,
        train_frame: pd.DataFrame,
        external_frame: pd.DataFrame,
        train_hashes: HashResult,
        external_hashes: HashResult,
    ) -> List[ContaminationMatch]:
        """Find fingerprint pairs within the threshold across the two corpora.

        Args:
            train_frame: The training table.
            external_frame: The external table.
            train_hashes: Training fingerprints.
            external_hashes: External fingerprints.

        Returns:
            One match per (external row, training row) pair within the distance
            threshold.
        """
        splits = (
            train_frame[SPLIT].astype(str).to_numpy()
            if SPLIT in train_frame.columns
            else np.full(len(train_frame), "unknown", dtype=object)
        )
        matches: List[ContaminationMatch] = []

        for start in range(0, external_hashes.num_hashed, _CHUNK):
            stop = min(start + _CHUNK, external_hashes.num_hashed)
            distances = hamming_distances(external_hashes.digests[start:stop], train_hashes.digests)
            rows, columns = np.nonzero(distances <= self.config.max_distance)
            if rows.size == 0:
                continue
            found = distances[rows, columns].astype(np.int64)

            for offset, column, distance in zip(rows.tolist(), columns.tolist(), found.tolist()):
                external_position = int(external_hashes.indices[start + offset])
                train_position = int(train_hashes.indices[column])
                external_row = external_frame.iloc[external_position]
                train_row = train_frame.iloc[train_position]
                matches.append(
                    ContaminationMatch(
                        external_index=external_position,
                        external_image_id=str(external_row[IMAGE_ID]),
                        train_index=train_position,
                        train_image_id=str(train_row[IMAGE_ID]),
                        train_split=str(splits[train_position]),
                        distance=int(distance),
                        external_label=str(external_row.get(LABEL_NAME, "")),
                        train_label=str(train_row.get(LABEL_NAME, "")),
                        external_group=str(external_row.get(GROUP_NAME, "")),
                        train_group=str(train_row.get(GROUP_NAME, "")),
                    )
                )

        matches.sort(key=lambda item: (item.external_index, item.distance))
        return matches

    @staticmethod
    def _log(report: ContaminationReport) -> None:
        """Write the contamination outcome to the run log.

        Args:
            report: The completed report.
        """
        if not report.matches:
            _LOGGER.info(
                "No contamination found: %s shares no image with %s",
                report.external_dataset,
                report.train_dataset,
            )
            return

        _LOGGER.error(
            "CONTAMINATION: %d of %d image(s) in %s (%.2f%%) also appear in %s; %d match the "
            "training split itself. External evaluation on %s is partly scored on training data "
            "and the overlap MUST be disclosed or removed before reporting any result.",
            report.num_contaminated,
            report.external_images,
            report.external_dataset,
            100.0 * report.contaminated_fraction,
            report.train_dataset,
            report.leaked_from_training_split,
            report.external_dataset,
        )
        if report.conflicting_labels:
            _LOGGER.error(
                "%d matched pair(s) carry different diagnoses in the two corpora, so at least "
                "one corpus is mislabelled for those images",
                report.conflicting_labels,
            )


def summarise_contamination(reports: Sequence[ContaminationReport]) -> Dict[str, Any]:
    """Combine several contamination reports into one summary.

    Args:
        reports: Reports for each external corpus.

    Returns:
        A JSON-serialisable summary keyed by external dataset name, plus the
        overall worst contaminated fraction.
    """
    per_dataset = {report.external_dataset: report.to_dict() for report in reports}
    worst: Tuple[str, float] = ("", 0.0)
    for report in reports:
        if report.contaminated_fraction > worst[1]:
            worst = (report.external_dataset, report.contaminated_fraction)
    return {
        "per_dataset": per_dataset,
        "worst_dataset": worst[0],
        "worst_contaminated_fraction": round(worst[1], 5),
        "any_contamination": any(report.matches for report in reports),
    }
