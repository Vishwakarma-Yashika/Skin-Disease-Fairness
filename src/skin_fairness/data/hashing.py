"""Image fingerprinting primitives for near-duplicate detection.

Implements MD5 plus three perceptual hashes (average, difference and DCT-based)
directly on NumPy and SciPy, which the project already depends on.  Avoiding an
extra package matters on Colab, where every additional install costs setup time
on every session.

The pairwise search is exact - no approximate index - but is executed as a
chunked, vectorised XOR-and-popcount over bit-packed fingerprints, so a
17,000-image corpus is compared in seconds within a bounded memory budget.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import dct

from skin_fairness.data.imageio import ImageLoadError, image_fingerprint_key, read_grayscale
from skin_fairness.enums import ImageHashMethod
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "HashingError",
    "HashResult",
    "cache_key",
    "load_hash_cache",
    "save_hash_cache",
    "compute_image_hash",
    "compute_hashes",
    "pack_hashes",
    "hamming_distances",
    "find_duplicate_pairs",
    "cluster_pairs",
]

_LOGGER = get_logger(__name__)

#: Popcount of every byte value, used to turn XORed fingerprints into Hamming
#: distances with a single vectorised lookup.
_POPCOUNT: np.ndarray = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
    axis=1, dtype=np.uint8
)

#: Rows compared per chunk in the pairwise search.  With a 64-bit fingerprint
#: this bounds the temporary at roughly ``chunk * n * 8`` bytes.
_DEFAULT_CHUNK = 256

#: Multiplier applied to ``hash_size`` when sampling the DCT for pHash.
_PHASH_OVERSAMPLE = 4


class HashingError(SkinFairnessError):
    """Raised when an image cannot be read or fingerprinted."""


@dataclass(frozen=True)
class HashResult:
    """Fingerprints computed for a collection of images.

    Attributes:
        digests: Bit-packed fingerprints, shape ``(n_ok, n_bytes)`` and dtype
            ``uint8``. Only successfully hashed images appear.
        indices: Positions in the input sequence that ``digests`` corresponds to.
        failures: Input position mapped to the reason hashing failed. These are
            precisely the corrupted or unreadable images.
        method: Algorithm used.
        num_bits: Width of each fingerprint in bits.
    """

    digests: np.ndarray
    indices: np.ndarray
    failures: Dict[int, str] = field(default_factory=dict)
    method: ImageHashMethod = ImageHashMethod.PHASH
    num_bits: int = 64

    @property
    def num_hashed(self) -> int:
        """Return how many images were fingerprinted successfully.

        Returns:
            The number of rows in :attr:`digests`.
        """
        return int(self.digests.shape[0])

    @property
    def num_failed(self) -> int:
        """Return how many images could not be fingerprinted.

        Returns:
            The size of :attr:`failures`.
        """
        return len(self.failures)

    def hex_digests(self) -> List[str]:
        """Render the fingerprints as hexadecimal strings.

        Returns:
            One lowercase hex string per successfully hashed image, in the order
            given by :attr:`indices`. Suitable for caching and for the duplicate
            report.
        """
        return [bytes(row).hex() for row in self.digests]


# ---------------------------------------------------------------------------
# Single-image hashing
# ---------------------------------------------------------------------------


def _load_grayscale(path: Path, size: int) -> np.ndarray:
    """Load an image as a square grayscale array.

    Args:
        path: Image file to read.
        size: Side length of the returned array.

    Returns:
        A ``(size, size)`` float64 array of luminance values.

    Raises:
        HashingError: If the file cannot be opened or decoded. Because this uses
            the same decoder as training, a hashing failure is proof that the
            image would also fail to load in an epoch - which is why the
            validator reuses these failures as its corruption census.
    """
    try:
        return read_grayscale(path, size)
    except ImageLoadError as error:
        raise HashingError(str(error)) from error


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    """Pack a flat boolean array into bytes.

    Args:
        bits: One-dimensional boolean array whose length is a multiple of eight.

    Returns:
        The packed big-endian byte string.
    """
    return np.packbits(bits.astype(np.uint8)).tobytes()


def _average_hash(path: Path, hash_size: int) -> bytes:
    """Compute the average hash of an image.

    Args:
        path: Image file to read.
        hash_size: Side length of the reduced image.

    Returns:
        A ``hash_size ** 2``-bit fingerprint, packed into bytes.

    Raises:
        HashingError: If the image cannot be decoded.
    """
    pixels = _load_grayscale(path, hash_size)
    return _bits_to_bytes((pixels > pixels.mean()).ravel())


def _difference_hash(path: Path, hash_size: int) -> bytes:
    """Compute the difference hash of an image.

    Compares each pixel with its right-hand neighbour, which makes the
    fingerprint invariant to global brightness - a real advantage for clinical
    photographs taken under varying illumination.

    Args:
        path: Image file to read.
        hash_size: Side length of the fingerprint grid.

    Returns:
        A ``hash_size ** 2``-bit fingerprint, packed into bytes.

    Raises:
        HashingError: If the image cannot be decoded.
    """
    pixels = _load_grayscale(path, hash_size + 1)[:hash_size, :]
    return _bits_to_bytes((pixels[:, 1:] > pixels[:, :-1]).ravel())


def _perceptual_hash(path: Path, hash_size: int) -> bytes:
    """Compute the DCT-based perceptual hash of an image.

    Args:
        path: Image file to read.
        hash_size: Side length of the retained low-frequency block.

    Returns:
        A ``hash_size ** 2``-bit fingerprint, packed into bytes.

    Raises:
        HashingError: If the image cannot be decoded.
    """
    size = hash_size * _PHASH_OVERSAMPLE
    pixels = _load_grayscale(path, size)
    transformed = dct(dct(pixels, axis=0, norm="ortho"), axis=1, norm="ortho")
    block = transformed[:hash_size, :hash_size]
    # Exclude the DC term from the median: it encodes mean brightness, which is
    # exactly the component a perceptual hash should ignore.
    reference = np.median(block.ravel()[1:])
    return _bits_to_bytes((block > reference).ravel())


def _md5_hash(path: Path) -> bytes:
    """Compute the MD5 digest of a file's raw bytes.

    Args:
        path: File to digest.

    Returns:
        The 16-byte digest.

    Raises:
        HashingError: If the file cannot be read.
    """
    digest = hashlib.md5()  # noqa: S324 - de-duplication only, not a security control
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    except OSError as error:
        raise HashingError(f"{path}: {type(error).__name__}: {error}") from error
    return digest.digest()


def compute_image_hash(
    path: Path,
    method: ImageHashMethod = ImageHashMethod.PHASH,
    hash_size: int = 8,
) -> bytes:
    """Fingerprint a single image.

    Args:
        path: Image file to fingerprint.
        method: Algorithm to use.
        hash_size: Side length of the reduced representation. Ignored for MD5.

    Returns:
        The packed fingerprint.

    Raises:
        HashingError: If the file cannot be read or decoded.
        ValueError: If ``hash_size`` is smaller than two.
    """
    if hash_size < 2:
        raise ValueError(f"hash_size must be at least 2, got {hash_size}")

    target = Path(path)
    if method is ImageHashMethod.MD5:
        return _md5_hash(target)
    if method is ImageHashMethod.AHASH:
        return _average_hash(target, hash_size)
    if method is ImageHashMethod.DHASH:
        return _difference_hash(target, hash_size)
    return _perceptual_hash(target, hash_size)


# ---------------------------------------------------------------------------
# Batch hashing
# ---------------------------------------------------------------------------


def cache_key(path: Path) -> Optional[str]:
    """Build the cache key for one image.

    Args:
        path: Image file.

    Returns:
        A key combining the path with the file's size and modification time, or
        ``None`` when the file cannot be stat-ed.

    Note:
        Keying on the path alone would silently reuse a stale fingerprint after
        a corpus is re-downloaded or an image replaced, so a corrected image
        would keep matching its old duplicates. Including the size and mtime
        makes a changed file miss the cache instead.
    """
    fingerprint = image_fingerprint_key(path)
    if fingerprint is None:
        return None
    return f"{path}|{fingerprint}"


def load_hash_cache(
    path: Optional[Path], method: ImageHashMethod, hash_size: int
) -> Dict[str, str]:
    """Read a fingerprint cache from disk.

    Args:
        path: Cache file. ``None`` yields an empty cache.
        method: Hashing algorithm the cache must have been built with.
        hash_size: Hash size the cache must have been built with.

    Returns:
        A mapping from :func:`cache_key` to hex digest. Empty when the file is
        absent, unreadable, or was built with different hashing parameters -
        reusing digests across a change of method or size would silently mix
        incompatible fingerprints.
    """
    if path is None or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        _LOGGER.warning("Ignoring unreadable hash cache %s: %s", path, error)
        return {}

    if payload.get("method") != method.value or int(payload.get("hash_size", -1)) != hash_size:
        _LOGGER.info("Hash cache %s was built with different settings; ignoring", path)
        return {}
    digests = payload.get("digests", {})
    return {str(key): str(value) for key, value in digests.items()}


def save_hash_cache(
    path: Optional[Path],
    method: ImageHashMethod,
    hash_size: int,
    digests: Mapping[str, str],
) -> None:
    """Write a fingerprint cache to disk.

    Args:
        path: Destination file. ``None`` disables persistence.
        method: Hashing algorithm the digests were produced with.
        hash_size: Hash size the digests were produced with.
        digests: Mapping from :func:`cache_key` to hex digest.

    Note:
        A write failure is logged and swallowed. The cache is an optimisation;
        losing it costs time, and refusing to continue over it would be worse
        than the problem.
    """
    if path is None:
        return
    payload = {"method": method.value, "hash_size": hash_size, "digests": dict(digests)}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    except OSError as error:
        _LOGGER.warning("Could not write hash cache %s: %s", path, error)


def compute_hashes(
    paths: Sequence[Path],
    method: ImageHashMethod = ImageHashMethod.PHASH,
    hash_size: int = 8,
    *,
    workers: int = 8,
    cached: Optional[Dict[str, str]] = None,
) -> HashResult:
    """Fingerprint a collection of images, optionally reusing cached digests.

    Args:
        paths: Image files to fingerprint.
        method: Algorithm to use.
        hash_size: Side length of the reduced representation.
        workers: Threads to use. Hashing is I/O bound, so threads avoid the
            process-spawn cost that would dominate on Windows and Colab. ``0``
            or ``1`` runs sequentially.
        cached: Optional mapping from :func:`cache_key` to hex digest, used to
            skip images that have already been fingerprinted.

    Returns:
        The fingerprints, the input positions they correspond to, and the
        failures - which double as the corrupted-image census, since an image
        that cannot be decoded cannot be hashed.
    """
    total = len(paths)
    num_bits = 128 if method is ImageHashMethod.MD5 else hash_size**2
    num_bytes = num_bits // 8

    digests: List[Optional[bytes]] = [None] * total
    failures: Dict[int, str] = {}
    lookup = cached or {}

    pending: List[int] = []
    for position, path in enumerate(paths):
        key = cache_key(path)
        hit = lookup.get(key) if key is not None else None
        if hit is not None:
            try:
                blob = bytes.fromhex(hit)
            except ValueError:
                blob = b""
            if len(blob) == num_bytes:
                digests[position] = blob
                continue
        pending.append(position)

    if lookup:
        _LOGGER.info(
            "Reused %d cached %s fingerprint(s); %d image(s) still to hash",
            total - len(pending),
            method.value,
            len(pending),
        )

    def _work(position: int) -> Tuple[int, Optional[bytes], Optional[str]]:
        try:
            return position, compute_image_hash(paths[position], method, hash_size), None
        except (HashingError, ValueError) as error:
            return position, None, str(error)

    if pending:
        if workers and workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results: Iterable[Tuple[int, Optional[bytes], Optional[str]]] = pool.map(
                    _work, pending
                )
                collected = list(results)
        else:
            collected = [_work(position) for position in pending]

        for position, computed, error in collected:
            if computed is None:
                failures[position] = error or "unknown hashing failure"
            else:
                digests[position] = computed

    ok_positions = [position for position, blob in enumerate(digests) if blob is not None]
    if ok_positions:
        matrix = np.frombuffer(
            b"".join(digests[position] or b"" for position in ok_positions), dtype=np.uint8
        ).reshape(len(ok_positions), num_bytes)
    else:
        matrix = np.empty((0, num_bytes), dtype=np.uint8)

    if failures:
        _LOGGER.warning(
            "%d of %d image(s) could not be fingerprinted; they are unreadable or corrupted",
            len(failures),
            total,
        )

    return HashResult(
        digests=matrix,
        indices=np.asarray(ok_positions, dtype=np.int64),
        failures=failures,
        method=method,
        num_bits=num_bits,
    )


def pack_hashes(digests: Sequence[bytes]) -> np.ndarray:
    """Stack raw fingerprints into a matrix suitable for the pairwise search.

    Args:
        digests: Equal-length fingerprints.

    Returns:
        A ``(n, n_bytes)`` uint8 array.

    Raises:
        ValueError: If the fingerprints are not all the same length.
    """
    if not digests:
        return np.empty((0, 0), dtype=np.uint8)
    widths = {len(item) for item in digests}
    if len(widths) != 1:
        raise ValueError(f"fingerprints must all be the same width, got widths {sorted(widths)}")
    width = widths.pop()
    return np.frombuffer(b"".join(digests), dtype=np.uint8).reshape(len(digests), width)


# ---------------------------------------------------------------------------
# Pairwise search
# ---------------------------------------------------------------------------


def hamming_distances(block: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Compute Hamming distances between two sets of packed fingerprints.

    Args:
        block: ``(a, n_bytes)`` uint8 array.
        reference: ``(b, n_bytes)`` uint8 array.

    Returns:
        An ``(a, b)`` array of bit distances, dtype ``int16`` so that
        fingerprints wider than 255 bits remain representable.
    """
    xored = np.bitwise_xor(block[:, None, :], reference[None, :, :])
    return _POPCOUNT[xored].sum(axis=2, dtype=np.int16)


def find_duplicate_pairs(
    digests: np.ndarray,
    max_distance: int,
    *,
    chunk_size: int = _DEFAULT_CHUNK,
) -> List[Tuple[int, int, int]]:
    """Find every pair of fingerprints within a Hamming distance.

    The search is exhaustive rather than approximate, so it cannot miss a pair.
    Cost is quadratic in the number of images, but the comparison is vectorised
    and processed in row blocks, which keeps the peak temporary at roughly
    ``chunk_size * n * n_bytes`` bytes regardless of corpus size.

    Args:
        digests: ``(n, n_bytes)`` uint8 array of packed fingerprints.
        max_distance: Largest distance still counted as a duplicate. ``0``
            requires an exact match.
        chunk_size: Rows compared per block.

    Returns:
        ``(i, j, distance)`` triples with ``i < j``, ordered by ``i`` then ``j``.

    Raises:
        ValueError: If ``max_distance`` is negative or ``chunk_size`` is not
            positive.
    """
    if max_distance < 0:
        raise ValueError(f"max_distance must be non-negative, got {max_distance}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")

    total = int(digests.shape[0])
    pairs: List[Tuple[int, int, int]] = []
    if total < 2:
        return pairs

    columns_index = np.arange(total, dtype=np.int64)
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        distances = hamming_distances(digests[start:stop], digests)

        # Keep only the strict upper triangle so each pair is emitted once.
        # Masking in NumPy rather than filtering in Python matters: on a corpus
        # with many visually similar images the candidate set can reach millions
        # of entries, and a per-pair Python loop would dominate the runtime.
        global_rows = np.arange(start, stop, dtype=np.int64)[:, None]
        upper = columns_index[None, :] > global_rows
        selected = (distances <= max_distance) & upper

        rows, columns = np.nonzero(selected)
        if rows.size == 0:
            continue
        found = distances[rows, columns].astype(np.int64)
        pairs.extend(
            zip(
                (rows + start).tolist(),
                columns.tolist(),
                found.tolist(),
            )
        )

    pairs.sort(key=lambda item: (item[0], item[1]))
    return pairs


def cluster_pairs(pairs: Sequence[Tuple[int, int, int]], size: int) -> List[List[int]]:
    """Group duplicate pairs into transitively closed clusters.

    Args:
        pairs: ``(i, j, distance)`` triples from :func:`find_duplicate_pairs`.
        size: Total number of fingerprints, so that isolated items are known.

    Returns:
        Clusters of two or more member indices, each sorted ascending, ordered
        by their smallest member. Transitive closure is deliberate: if A matches
        B and B matches C, all three are one lesion even when A and C differ by
        more than the threshold.
    """
    parent = list(range(size))

    def _find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    for left, right, _ in pairs:
        left_root, right_root = _find(left), _find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    groups: Dict[int, List[int]] = {}
    for node in range(size):
        groups.setdefault(_find(node), []).append(node)

    clusters = [sorted(members) for members in groups.values() if len(members) > 1]
    clusters.sort(key=lambda members: members[0])
    return clusters
