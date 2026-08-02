"""Near-duplicate image detection and removal.

Public dermatology corpora are assembled from atlases that republish the same
lesion at different resolutions and crops.  Those copies matter here for two
reasons, and the second is the one that concerns this project specifically:

1. A duplicate that straddles the train/test boundary inflates every reported
   metric.
2. Duplication is **not uniform across skin tones** - the light-skinned majority
   contributes most of the redundancy - so leaving duplicates in place distorts
   the measured disparity itself, not merely its level.

Detection therefore runs by default on the primary corpus, and its outcome is
recorded whether or not any rows are dropped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from skin_fairness.config.schema import DuplicateConfig
from skin_fairness.data.columns import GROUP_NAME, IMAGE_ID, IMAGE_PATH, LABEL_NAME
from skin_fairness.data.hashing import (
    HashResult,
    cache_key,
    cluster_pairs,
    compute_hashes,
    find_duplicate_pairs,
    hamming_distances,
    load_hash_cache,
    save_hash_cache,
)
from skin_fairness.enums import DuplicateAction
from skin_fairness.utils.logging import get_logger

__all__ = ["DuplicateCluster", "DuplicateReport", "DuplicateDetector"]

_LOGGER = get_logger(__name__)

#: Columns of the duplicate table written to the report directory.
_REPORT_COLUMNS = (
    "cluster_id",
    "cluster_size",
    "role",
    "row_index",
    "image_id",
    "image_path",
    "label_name",
    "group_name",
    "distance_to_representative",
    "spans_multiple_labels",
    "spans_multiple_groups",
)


@dataclass(frozen=True)
class DuplicateCluster:
    """One group of images judged to be the same picture.

    Attributes:
        cluster_id: Zero-based cluster index.
        members: Positional row indices belonging to the cluster, ascending.
        representative: Member retained when the action is ``keep_first``.
        distances: Hamming distance from each member to the representative.
        labels: Distinct class names observed across the members.
        groups: Distinct skin-tone group names observed across the members.
    """

    cluster_id: int
    members: List[int]
    representative: int
    distances: Dict[int, int] = field(default_factory=dict)
    labels: List[str] = field(default_factory=list)
    groups: List[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        """Return the number of images in the cluster.

        Returns:
            The member count.
        """
        return len(self.members)

    @property
    def spans_multiple_labels(self) -> bool:
        """Report whether the cluster's members disagree on the diagnosis.

        Returns:
            ``True`` when two visually identical images carry different class
            labels. This is a genuine annotation conflict, not merely
            redundancy, and is surfaced separately in the report.
        """
        return len(self.labels) > 1

    @property
    def spans_multiple_groups(self) -> bool:
        """Report whether the cluster's members disagree on the skin tone.

        Returns:
            ``True`` when two visually identical images carry different
            Fitzpatrick groups - a direct contradiction in the sensitive
            attribute this project measures fairness across.
        """
        return len(self.groups) > 1


@dataclass(frozen=True)
class DuplicateReport:
    """Outcome of a duplicate-detection pass.

    Attributes:
        dataset: Registry name of the corpus.
        enabled: Whether detection actually ran.
        method: Fingerprinting algorithm used.
        max_distance: Threshold applied.
        action: What was done with each cluster.
        total_images: Rows considered.
        hashed_images: Rows successfully fingerprinted.
        clusters: Detected clusters.
        dropped_indices: Positional row indices removed from the table.
        unhashable: Row index mapped to the reason it could not be
            fingerprinted; these rows are corrupted or unreadable.
    """

    dataset: str
    enabled: bool
    method: str
    max_distance: int
    action: str
    total_images: int
    hashed_images: int
    clusters: List[DuplicateCluster] = field(default_factory=list)
    dropped_indices: List[int] = field(default_factory=list)
    unhashable: Dict[int, str] = field(default_factory=dict)

    @property
    def num_clusters(self) -> int:
        """Return the number of duplicate clusters found.

        Returns:
            The cluster count.
        """
        return len(self.clusters)

    @property
    def num_duplicate_images(self) -> int:
        """Return how many images participate in a duplicate cluster.

        Returns:
            The total membership across all clusters.
        """
        return int(sum(cluster.size for cluster in self.clusters))

    @property
    def num_dropped(self) -> int:
        """Return how many rows were removed.

        Returns:
            The size of :attr:`dropped_indices`.
        """
        return len(self.dropped_indices)

    @property
    def conflicting_clusters(self) -> List[DuplicateCluster]:
        """List clusters whose members disagree on label or skin tone.

        Returns:
            Clusters representing an annotation conflict rather than benign
            redundancy. These deserve manual review before any result is
            published, because they indicate the metadata itself is inconsistent.
        """
        return [
            cluster
            for cluster in self.clusters
            if cluster.spans_multiple_labels or cluster.spans_multiple_groups
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the report for JSON output.

        Returns:
            A JSON-serialisable summary, including per-cluster detail.
        """
        return {
            "dataset": self.dataset,
            "enabled": self.enabled,
            "method": self.method,
            "max_distance": self.max_distance,
            "action": self.action,
            "total_images": self.total_images,
            "hashed_images": self.hashed_images,
            "num_clusters": self.num_clusters,
            "num_duplicate_images": self.num_duplicate_images,
            "num_dropped": self.num_dropped,
            "num_unhashable": len(self.unhashable),
            "num_conflicting_clusters": len(self.conflicting_clusters),
            "clusters": [
                {
                    "cluster_id": cluster.cluster_id,
                    "size": cluster.size,
                    "representative": cluster.representative,
                    "members": list(cluster.members),
                    "labels": list(cluster.labels),
                    "groups": list(cluster.groups),
                    "spans_multiple_labels": cluster.spans_multiple_labels,
                    "spans_multiple_groups": cluster.spans_multiple_groups,
                }
                for cluster in self.clusters
            ],
        }

    def to_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Render the clusters as a flat table for CSV export.

        Args:
            frame: The canonical table the cluster member indices address - that
                is, the table as it was *before* duplicate removal. Members that
                fall outside it are skipped rather than raising, so a caller that
                passes the reduced table gets a shorter report instead of a
                crash.

        Returns:
            One row per duplicate image, carrying its cluster, its role within
            the cluster, and the metadata needed to review it by hand. Empty with
            the correct columns when no duplicates were found.
        """
        records: List[Dict[str, Any]] = []
        for cluster in self.clusters:
            for member in cluster.members:
                if not 0 <= member < len(frame):
                    continue
                row = frame.iloc[member]
                records.append(
                    {
                        "cluster_id": cluster.cluster_id,
                        "cluster_size": cluster.size,
                        "role": (
                            "representative" if member == cluster.representative else "duplicate"
                        ),
                        "row_index": member,
                        "image_id": row[IMAGE_ID],
                        "image_path": row[IMAGE_PATH],
                        "label_name": row[LABEL_NAME],
                        "group_name": row[GROUP_NAME],
                        "distance_to_representative": cluster.distances.get(member, 0),
                        "spans_multiple_labels": cluster.spans_multiple_labels,
                        "spans_multiple_groups": cluster.spans_multiple_groups,
                    }
                )
        if not records:
            return pd.DataFrame(columns=list(_REPORT_COLUMNS))
        return pd.DataFrame.from_records(records, columns=list(_REPORT_COLUMNS))


class DuplicateDetector:
    """Finds and optionally removes near-duplicate images.

    Example:
        >>> detector = DuplicateDetector(config.data.duplicates)   # doctest: +SKIP
        >>> frame, report = detector.run(frame, dataset="fitzpatrick17k")
        >>> report.num_clusters                                     # doctest: +SKIP
        41
    """

    def __init__(self, config: DuplicateConfig, cache_path: Optional[Path] = None) -> None:
        """Configure the detector.

        Args:
            config: Duplicate-detection settings.
            cache_path: File used to persist fingerprints between runs. Caching
                is skipped when omitted or when ``config.cache`` is disabled.
        """
        self.config = config
        self.cache_path = cache_path

    # -- Cache --------------------------------------------------------------

    def load_cache(self) -> Dict[str, str]:
        """Read previously computed fingerprints.

        Public because cross-corpus contamination detection reuses the same
        cache, so a corpus is fingerprinted at most once per session however
        many comparisons it takes part in.

        Returns:
            A mapping from :func:`~skin_fairness.data.hashing.cache_key` to hex
            digest. Empty when caching is disabled.
        """
        if not self.config.cache:
            return {}
        return load_hash_cache(self.cache_path, self.config.method, self.config.hash_size)

    def _save_cache(self, paths: List[Path], result: HashResult) -> None:
        """Persist fingerprints for reuse by later runs.

        Args:
            paths: Image paths in input order.
            result: The fingerprints to store.
        """
        if not self.config.cache:
            return
        digests: Dict[str, str] = {}
        for position, digest in zip(result.indices.tolist(), result.hex_digests()):
            key = cache_key(paths[int(position)])
            if key is not None:
                digests[key] = digest
        save_hash_cache(self.cache_path, self.config.method, self.config.hash_size, digests)

    # -- Detection ----------------------------------------------------------

    def detect(self, frame: pd.DataFrame, dataset: str = "") -> DuplicateReport:
        """Fingerprint every image and group the near-duplicates.

        Args:
            frame: The canonical table. Row *positions*, not index labels, are
                used throughout, so the table need not be re-indexed first.
            dataset: Registry name of the corpus, recorded in the report.

        Returns:
            The detection outcome. When detection is disabled a report is still
            returned, with ``enabled=False`` and no clusters, so that callers and
            report writers need no special case.
        """
        total = len(frame)
        if not self.config.enabled or total == 0:
            return DuplicateReport(
                dataset=dataset,
                enabled=False,
                method=self.config.method.value,
                max_distance=self.config.max_distance,
                action=self.config.action.value,
                total_images=total,
                hashed_images=0,
            )

        paths = [Path(str(value)) for value in frame[IMAGE_PATH].tolist()]
        _LOGGER.info(
            "Fingerprinting %d image(s) with %s (hash_size=%d, max_distance=%d)",
            total,
            self.config.method.value,
            self.config.hash_size,
            self.config.max_distance,
        )

        result = compute_hashes(
            paths,
            method=self.config.method,
            hash_size=self.config.hash_size,
            workers=self.config.workers,
            cached=self.load_cache(),
        )
        self._save_cache(paths, result)

        pairs = find_duplicate_pairs(result.digests, self.config.max_distance)
        raw_clusters = cluster_pairs(pairs, result.num_hashed)

        clusters: List[DuplicateCluster] = []
        for cluster_id, compact_members in enumerate(raw_clusters):
            members = [int(result.indices[position]) for position in compact_members]
            representative = members[0]
            # Distances are measured directly against the representative rather
            # than looked up from the pair list. Clustering is transitively
            # closed, so a member linked only through an intermediate has no
            # direct pair - reporting that as distance 0 would claim an exact
            # match that was never observed.
            block = result.digests[np.asarray(compact_members, dtype=np.int64)]
            to_representative = hamming_distances(block[:1], block)[0]
            distances = {
                members[offset]: int(to_representative[offset]) for offset in range(len(members))
            }
            subset = frame.iloc[members]
            clusters.append(
                DuplicateCluster(
                    cluster_id=cluster_id,
                    members=members,
                    representative=representative,
                    distances=distances,
                    labels=sorted({str(v) for v in subset[LABEL_NAME].dropna().unique()}),
                    groups=sorted({str(v) for v in subset[GROUP_NAME].dropna().unique()}),
                )
            )

        report = DuplicateReport(
            dataset=dataset,
            enabled=True,
            method=self.config.method.value,
            max_distance=self.config.max_distance,
            action=self.config.action.value,
            total_images=total,
            hashed_images=result.num_hashed,
            clusters=clusters,
            unhashable=dict(result.failures),
        )

        conflicting = report.conflicting_clusters
        _LOGGER.info(
            "Duplicate detection: %d cluster(s) covering %d image(s); %d cluster(s) disagree on "
            "label or skin tone; %d image(s) unhashable",
            report.num_clusters,
            report.num_duplicate_images,
            len(conflicting),
            len(report.unhashable),
        )
        if conflicting:
            _LOGGER.warning(
                "%d duplicate cluster(s) contain conflicting annotations. Visually identical "
                "images carrying different labels or skin tones indicate a metadata problem "
                "that de-duplication hides rather than fixes; review the duplicate report.",
                len(conflicting),
            )
        return report

    # -- Application --------------------------------------------------------

    def apply(
        self, frame: pd.DataFrame, report: DuplicateReport
    ) -> Tuple[pd.DataFrame, DuplicateReport]:
        """Remove duplicate rows according to the configured action.

        Args:
            frame: The canonical table detection was run against.
            report: The detection outcome.

        Returns:
            A ``(frame, report)`` pair. The frame has duplicates removed and a
            fresh ``RangeIndex``.

        Note:
            :attr:`DuplicateReport.unhashable` is re-indexed onto the reduced
            frame, and entries for rows that were themselves dropped are
            discarded. Row indices in a report must always address the frame the
            report is returned with; carrying pre-removal positions forward would
            make every downstream consumer index out of range - or, worse, index
            the wrong row.
        """
        if not report.enabled or not report.clusters:
            return frame, report

        drop: List[int] = []
        if self.config.action is DuplicateAction.KEEP_FIRST:
            for cluster in report.clusters:
                drop.extend(m for m in cluster.members if m != cluster.representative)
        elif self.config.action is DuplicateAction.DROP_ALL:
            for cluster in report.clusters:
                drop.extend(cluster.members)

        def _rebuild(
            dropped: List[int], unhashable: Dict[int, str], clusters: List[DuplicateCluster]
        ) -> DuplicateReport:
            return DuplicateReport(
                dataset=report.dataset,
                enabled=report.enabled,
                method=report.method,
                max_distance=report.max_distance,
                action=report.action,
                total_images=report.total_images,
                hashed_images=report.hashed_images,
                clusters=clusters,
                dropped_indices=dropped,
                unhashable=unhashable,
            )

        if not drop:
            _LOGGER.info("Duplicate action %r removed no rows", self.config.action.value)
            return frame, _rebuild([], dict(report.unhashable), report.clusters)

        removed = np.asarray(sorted(set(drop)), dtype=np.int64)
        keep = np.ones(len(frame), dtype=bool)
        keep[removed] = False
        reduced = frame.loc[keep].reset_index(drop=True)

        # Position in the reduced frame for every retained row.
        new_position = np.cumsum(keep) - 1
        remapped = {
            int(new_position[old]): reason
            for old, reason in report.unhashable.items()
            if 0 <= old < len(frame) and keep[old]
        }
        # Cluster membership is reported against the ORIGINAL frame, which the
        # duplicate CSV is rendered from before filtering, so it is preserved
        # unchanged and consumers are told which frame it addresses.
        updated = _rebuild(sorted(removed.tolist()), remapped, report.clusters)

        _LOGGER.info(
            "Duplicate action %r removed %d row(s); %d remain (%d unhashable row(s) survived)",
            self.config.action.value,
            len(frame) - len(reduced),
            len(reduced),
            len(remapped),
        )
        return reduced, updated

    def run(self, frame: pd.DataFrame, dataset: str = "") -> Tuple[pd.DataFrame, DuplicateReport]:
        """Detect duplicates and apply the configured action in one call.

        Args:
            frame: The canonical table.
            dataset: Registry name of the corpus.

        Returns:
            A ``(frame, report)`` pair.
        """
        report = self.detect(frame, dataset=dataset)
        return self.apply(frame, report)
