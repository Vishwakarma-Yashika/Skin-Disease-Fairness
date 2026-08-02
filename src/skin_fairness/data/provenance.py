"""Dataset provenance: identity, versioning and content checksums.

A fairness result is reproducible only if the corpus it was computed on can be
identified exactly.  "Fitzpatrick17k" is not an identification: the public
release is distributed as a list of URLs, several of which have rotted, so two
researchers downloading it a year apart hold measurably different datasets - and
the difference is not uniform across skin tones, because the URLs that rot are
not randomly distributed.

This module records, for every prepared corpus:

* **name** - the registry key it was loaded through;
* **version** - the declared release, or a content-derived identifier;
* **download_date** - when the copy on disk was obtained;
* **sha256** - a checksum over the image corpus itself;
* **image_count** - how many image files are actually present;
* **metadata_sha256** - a checksum over the metadata file.

The records are merged into a single manifest at
``outputs/dataset_reports/version.json`` so that one artefact describes every
input to an experiment, and each per-dataset report embeds its own entry.

The manifest is also *checked*, not merely written: on a later run the observed
provenance is compared with the recorded one, and any drift is reported. That is
what turns the file from documentation into a reproducibility guarantee.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skin_fairness._version import __version__
from skin_fairness.enums import ChecksumMode
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "ProvenanceError",
    "DatasetProvenance",
    "sha256_file",
    "compute_dataset_checksum",
    "build_provenance",
    "read_manifest",
    "write_manifest",
    "compare_provenance",
    "read_checksum_cache",
    "write_checksum_cache",
    "IDENTITY_FIELDS",
]

_LOGGER = get_logger(__name__)

#: Bytes read per chunk when digesting a file.
_CHUNK = 1 << 20

#: Fields whose disagreement between runs means the dataset itself changed.
#: Compared by :func:`compare_provenance`; a difference in any of these
#: invalidates a reproduction attempt, whereas a different ``computed_at`` does
#: not.
IDENTITY_FIELDS: Tuple[str, ...] = (
    "version",
    "sha256",
    "image_count",
    "metadata_sha256",
)


class ProvenanceError(SkinFairnessError):
    """Raised when provenance cannot be computed, written or verified."""


@dataclass(frozen=True)
class DatasetProvenance:
    """Identity and content fingerprint of one prepared corpus.

    Attributes:
        dataset: Registry name of the corpus.
        version: Declared release identifier, or a content-derived one prefixed
            with ``auto-`` when none was declared.
        download_date: ISO date the copy on disk was obtained.
        sha256: Checksum over the image corpus, or ``""`` when the dataset
            checksum was disabled.
        image_count: Number of image files present on disk.
        metadata_sha256: Checksum over the metadata file.
        metadata_file: Absolute path of the metadata file.
        metadata_bytes: Size of the metadata file.
        metadata_rows: Rows read from the metadata file.
        image_bytes: Total size of the image files that were found.
        missing_images: Referenced image files that do not exist.
        checksum_mode: How :attr:`sha256` was computed.
        version_declared: Whether :attr:`version` came from configuration rather
            than being derived from content.
        download_date_declared: Whether :attr:`download_date` came from
            configuration rather than being inferred from a file timestamp.
        source_url: Where the corpus was obtained, when configured.
        computed_at: When this record was produced.
        tool_version: Version of this package that produced the record.
    """

    dataset: str
    version: str
    download_date: str
    sha256: str
    image_count: int
    metadata_sha256: str
    metadata_file: str = ""
    metadata_bytes: int = 0
    metadata_rows: int = 0
    image_bytes: int = 0
    missing_images: int = 0
    checksum_mode: str = ChecksumMode.FULL.value
    version_declared: bool = False
    download_date_declared: bool = False
    source_url: Optional[str] = None
    computed_at: str = ""
    tool_version: str = __version__

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the record for the manifest and the JSON report.

        Returns:
            A JSON-serialisable dictionary. The six required fields are listed
            first so the file reads naturally.
        """
        return {
            "dataset": self.dataset,
            "version": self.version,
            "download_date": self.download_date,
            "sha256": self.sha256,
            "image_count": self.image_count,
            "metadata_sha256": self.metadata_sha256,
            "metadata_file": self.metadata_file,
            "metadata_bytes": self.metadata_bytes,
            "metadata_rows": self.metadata_rows,
            "image_bytes": self.image_bytes,
            "missing_images": self.missing_images,
            "checksum_mode": self.checksum_mode,
            "version_declared": self.version_declared,
            "download_date_declared": self.download_date_declared,
            "source_url": self.source_url,
            "computed_at": self.computed_at,
            "tool_version": self.tool_version,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "DatasetProvenance":
        """Reconstruct a record previously written to a manifest.

        Args:
            payload: One dataset entry from the manifest.

        Returns:
            The reconstructed record.

        Raises:
            ProvenanceError: If a required field is absent.
        """
        required = (
            "dataset",
            "version",
            "download_date",
            "sha256",
            "image_count",
            "metadata_sha256",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise ProvenanceError(
                f"manifest entry is missing required field(s) {missing}; it was written by an "
                "incompatible version"
            )
        known = {field_.name for field_ in cls.__dataclass_fields__.values()}
        return cls(**{key: value for key, value in payload.items() if key in known})

    @property
    def is_content_verified(self) -> bool:
        """Report whether the record pins the image contents.

        Returns:
            ``True`` only for a full-content checksum. A ``fast`` or ``none``
            record identifies the corpus loosely and cannot detect an in-place
            edit, which any reproducibility claim based on it must acknowledge.
        """
        return self.checksum_mode == ChecksumMode.FULL.value and bool(self.sha256)

    def summary_lines(self) -> List[str]:
        """Render the record as Markdown bullet points.

        Returns:
            Lines for the dataset report.
        """
        lines = [
            f"- **Dataset**: `{self.dataset}`",
            f"- **Version**: `{self.version}`"
            + ("" if self.version_declared else "  _(derived from content; none declared)_"),
            f"- **Download date**: `{self.download_date}`"
            + (
                ""
                if self.download_date_declared
                else "  _(metadata file timestamp, used as a proxy)_"
            ),
            f"- **SHA256 (images)**: `{self.sha256 or 'not computed'}`"
            + f"  _(mode: {self.checksum_mode})_",
            f"- **Image count**: {self.image_count:,}"
            + (
                f"  _({self.missing_images:,} referenced file(s) missing)_"
                if self.missing_images
                else ""
            ),
            f"- **Metadata SHA256**: `{self.metadata_sha256}`",
            f"- Metadata file: `{self.metadata_file}` ({self.metadata_bytes:,} bytes, "
            f"{self.metadata_rows:,} rows)",
            f"- Image bytes: {self.image_bytes:,}",
            f"- Recorded at {self.computed_at} by skin-fairness {self.tool_version}",
        ]
        if self.source_url:
            lines.append(f"- Source: {self.source_url}")
        if not self.is_content_verified:
            lines.append(
                "- **Note**: the image contents are not pinned by a full checksum, so this record "
                "cannot detect an in-place edit. Set `data.provenance.checksum_mode: full` for a "
                "result intended for publication."
            )
        return lines


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Digest a file's contents.

    Args:
        path: File to digest.

    Returns:
        The lowercase hex SHA256 digest.

    Raises:
        ProvenanceError: If the file cannot be read.
    """
    digest = hashlib.sha256()
    try:
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(_CHUNK), b""):
                digest.update(block)
    except OSError as error:
        raise ProvenanceError(f"could not read {path} for checksumming: {error}") from error
    return digest.hexdigest()


def _stat_key(path: Path) -> Optional[str]:
    """Build a change-detecting cache key for a file.

    Args:
        path: File to describe.

    Returns:
        A ``"<size>:<mtime_ns>"`` string, or ``None`` when the file is absent.
    """
    try:
        info = path.stat()
    except OSError:
        return None
    return f"{info.st_size}:{info.st_mtime_ns}"


def compute_dataset_checksum(
    paths: Sequence[Path],
    root: Path,
    mode: ChecksumMode = ChecksumMode.FULL,
    *,
    workers: int = 8,
    cache: Optional[Dict[str, str]] = None,
) -> Tuple[str, int, int, int]:
    """Compute a deterministic checksum over a set of image files.

    The digest is order-independent by construction: per-file digests are paired
    with the file's path *relative to the dataset root* and combined in sorted
    order. The same corpus therefore produces the same checksum on Windows and
    Linux, on Colab and locally, whatever order the metadata happened to list.

    Args:
        paths: Image files referenced by the metadata. Duplicated paths are
            counted once.
        root: Dataset directory, used to make the recorded paths relative.
        mode: Whether to digest file contents, file stats, or neither.
        workers: Threads used for content digests.
        cache: Optional ``{stat_key: sha256}`` cache, mutated in place, so that
            a re-run costs one stat per file rather than a full re-read.

    Returns:
        A ``(digest, image_count, image_bytes, missing_count)`` tuple. The digest
        is ``""`` when ``mode`` is ``none``.
    """
    unique = sorted({Path(item) for item in paths}, key=lambda item: str(item))
    if mode is ChecksumMode.NONE:
        present = [item for item in unique if item.is_file()]
        total = sum(item.stat().st_size for item in present)
        return "", len(present), total, len(unique) - len(present)

    lookup = cache if cache is not None else {}

    def _relative(path: Path) -> str:
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return path.name

    def _entry(path: Path) -> Optional[Tuple[str, str, int]]:
        key = _stat_key(path)
        if key is None:
            return None
        size = int(key.split(":")[0])
        if mode is ChecksumMode.FAST:
            return _relative(path), hashlib.sha256(key.encode("utf-8")).hexdigest(), size

        cache_key = f"{path}|{key}"
        hit = lookup.get(cache_key)
        if hit is None:
            hit = sha256_file(path)
            lookup[cache_key] = hit
        return _relative(path), hit, size

    if workers and workers > 1 and mode is ChecksumMode.FULL:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            entries = list(pool.map(_entry, unique))
    else:
        entries = [_entry(path) for path in unique]

    found = [entry for entry in entries if entry is not None]
    found.sort(key=lambda entry: entry[0])

    aggregate = hashlib.sha256()
    aggregate.update(f"skin-fairness/dataset-checksum/1\0{mode.value}\n".encode("utf-8"))
    for relative, digest, _ in found:
        aggregate.update(f"{relative}\0{digest}\n".encode("utf-8"))

    return (
        aggregate.hexdigest(),
        len(found),
        sum(item[2] for item in found),
        len(unique) - len(found),
    )


# ---------------------------------------------------------------------------
# Record construction
# ---------------------------------------------------------------------------


def build_provenance(
    dataset: str,
    metadata_path: Path,
    image_paths: Sequence[Path],
    root: Path,
    *,
    mode: ChecksumMode = ChecksumMode.FULL,
    workers: int = 8,
    metadata_rows: int = 0,
    declared_version: Optional[str] = None,
    declared_download_date: Optional[str] = None,
    source_url: Optional[str] = None,
    cache: Optional[Dict[str, str]] = None,
) -> DatasetProvenance:
    """Build the provenance record for a prepared corpus.

    Args:
        dataset: Registry name of the corpus.
        metadata_path: Metadata file that was read.
        image_paths: Image files referenced by the metadata.
        root: Dataset directory.
        mode: Dataset checksum mode.
        workers: Threads used for content digests.
        metadata_rows: Rows read from the metadata file.
        declared_version: ``data.dataset.version``, when configured.
        declared_download_date: ``data.dataset.download_date``, when configured.
        source_url: ``data.dataset.source_url``, when configured.
        cache: Optional per-file digest cache, mutated in place.

    Returns:
        The completed record.

    Raises:
        ProvenanceError: If the metadata file cannot be read.

    Note:
        When no version is declared, one is derived from the metadata digest and
        prefixed with ``auto-``. That is reproducible and unambiguous, but it
        identifies *this copy* rather than a published release - which is why the
        record marks it as underived and the report says so.
    """
    metadata_digest = sha256_file(metadata_path)
    try:
        metadata_bytes = metadata_path.stat().st_size
        metadata_mtime = datetime.fromtimestamp(metadata_path.stat().st_mtime, tz=timezone.utc)
    except OSError as error:
        raise ProvenanceError(f"could not stat metadata file {metadata_path}: {error}") from error

    digest, count, image_bytes, missing = compute_dataset_checksum(
        image_paths, root, mode, workers=workers, cache=cache
    )

    declared = (declared_version or "").strip()
    version = declared or f"auto-{metadata_digest[:12]}"

    declared_date = (declared_download_date or "").strip()
    download_date = declared_date or metadata_mtime.date().isoformat()

    record = DatasetProvenance(
        dataset=dataset,
        version=version,
        download_date=download_date,
        sha256=digest,
        image_count=count,
        metadata_sha256=metadata_digest,
        metadata_file=str(metadata_path),
        metadata_bytes=metadata_bytes,
        metadata_rows=metadata_rows,
        image_bytes=image_bytes,
        missing_images=missing,
        checksum_mode=mode.value,
        version_declared=bool(declared),
        download_date_declared=bool(declared_date),
        source_url=source_url,
        computed_at=datetime.now(tz=timezone.utc).isoformat(timespec="seconds"),
    )

    _LOGGER.info(
        "Provenance for %s: version=%s date=%s images=%d sha256=%s metadata_sha256=%s",
        dataset,
        record.version,
        record.download_date,
        record.image_count,
        (record.sha256 or "n/a")[:16],
        record.metadata_sha256[:16],
    )
    if not declared:
        _LOGGER.warning(
            "No version declared for %s; recorded %r derived from the metadata digest. Set "
            "data.dataset.version to the published release identifier before reporting results.",
            dataset,
            record.version,
        )
    if missing:
        _LOGGER.warning(
            "%d image file(s) referenced by %s are absent, so the checksum covers only the "
            "%d file(s) actually present",
            missing,
            dataset,
            count,
        )
    return record


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def read_manifest(path: Path) -> Dict[str, Any]:
    """Read the provenance manifest.

    Args:
        path: Manifest file.

    Returns:
        The parsed manifest, or an empty skeleton when the file is absent.

    Raises:
        ProvenanceError: If the file exists but cannot be parsed. A corrupt
            manifest is not silently replaced: it may be the only record of what
            an earlier run consumed.
    """
    if not path.is_file():
        return {"schema": 1, "datasets": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProvenanceError(
            f"could not read the provenance manifest {path}: {error}. Move it aside if it is "
            "genuinely corrupt - it will not be overwritten automatically."
        ) from error
    if not isinstance(payload, dict) or "datasets" not in payload:
        raise ProvenanceError(f"provenance manifest {path} is malformed; expected a 'datasets' key")
    return payload


def write_manifest(path: Path, record: DatasetProvenance) -> Path:
    """Merge a record into the shared provenance manifest.

    Args:
        path: Manifest file, created if absent.
        record: The record to store, keyed by dataset name.

    Returns:
        The path written.

    Raises:
        ProvenanceError: If the manifest cannot be read or written.

    Note:
        Existing entries for other datasets are preserved, so preparing one
        corpus never discards the provenance of the others.
    """
    payload = read_manifest(path)
    datasets = payload.setdefault("datasets", {})
    datasets[record.dataset] = record.to_dict()
    payload["schema"] = 1
    payload["tool_version"] = __version__
    payload["updated_at"] = datetime.now(tz=timezone.utc).isoformat(timespec="seconds")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    except OSError as error:
        raise ProvenanceError(f"could not write the provenance manifest {path}: {error}") from error

    _LOGGER.info("Recorded provenance for %s in %s", record.dataset, path)
    return path


def read_checksum_cache(path: Path) -> Dict[str, str]:
    """Read the per-file digest cache.

    Args:
        path: Cache file.

    Returns:
        A mapping from ``"<path>|<size>:<mtime_ns>"`` to hex digest. Empty when
        the file is absent or unreadable - a lost cache costs time, never
        correctness, because every key already pins the file's size and mtime.
    """
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        _LOGGER.warning("Ignoring unreadable checksum cache %s: %s", path, error)
        return {}
    if not isinstance(payload, dict):
        return {}
    return {str(key): str(value) for key, value in payload.items()}


def write_checksum_cache(path: Path, cache: Dict[str, str]) -> None:
    """Persist the per-file digest cache.

    Args:
        path: Destination file.
        cache: Mapping to store.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache), encoding="utf-8")
    except OSError as error:
        _LOGGER.warning("Could not write the checksum cache %s: %s", path, error)


def compare_provenance(
    recorded: Optional[Dict[str, Any]], observed: DatasetProvenance
) -> List[str]:
    """Compare a stored provenance entry with a freshly computed one.

    Args:
        recorded: The manifest entry for this dataset, or ``None`` when the
            dataset has not been recorded before.
        observed: The record just computed.

    Returns:
        Human-readable descriptions of every identity field that changed. Empty
        when the dataset is unchanged or has no prior record.

    Note:
        Only :data:`IDENTITY_FIELDS` are compared. ``computed_at`` and
        ``tool_version`` differ on every run by design and say nothing about
        whether the data changed.
    """
    if not recorded:
        return []

    differences: List[str] = []
    current = observed.to_dict()
    for name in IDENTITY_FIELDS:
        before, after = recorded.get(name), current.get(name)
        if before is None or before == after:
            continue
        if name.endswith("sha256") and isinstance(before, str) and isinstance(after, str):
            before, after = before[:16] + "...", after[:16] + "..."
        differences.append(f"{name}: recorded {before!r}, observed {after!r}")

    if differences:
        _LOGGER.error(
            "Dataset %s differs from its recorded provenance: %s. Results computed on this copy "
            "are NOT comparable with earlier ones.",
            observed.dataset,
            "; ".join(differences),
        )
    return differences


#: Convenience alias used by report writers.
ProvenanceRecord = DatasetProvenance
