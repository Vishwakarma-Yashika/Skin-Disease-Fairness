"""The single image decoding path used by every part of the data layer.

Why this module exists
----------------------
An earlier revision decoded images two different ways: PIL in the validator and
OpenCV in the ``Dataset``.  With ``PIL.ImageFile.LOAD_TRUNCATED_IMAGES`` enabled,
PIL silently accepts a truncated JPEG while ``cv2.imdecode`` returns ``None`` for
the same file.  The validator therefore reported a clean corpus and training
then crashed on it - the exact failure the validator exists to prevent.

Every decode in this project now goes through :func:`decode_image`, and
:func:`verify_image` is defined as "``decode_image`` succeeds".  Validation
consequently proves the property that matters: *this file will load during
training*.

Truncated files
---------------
The permissive PIL flag is never set globally. A partially downloaded image is
reported as corrupted rather than silently padded with grey, because a
half-decoded lesion photograph is not a usable training sample and its silent
acceptance would bias whichever skin-tone group has the most rotted download
URLs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from skin_fairness.exceptions import SkinFairnessError

__all__ = [
    "ImageLoadError",
    "decode_image",
    "verify_image",
    "read_grayscale",
    "image_fingerprint_key",
]

#: Extensions recognised as images when deciding whether an identifier already
#: carries a file extension.
IMAGE_SUFFIXES: Tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".gif",
)


class ImageLoadError(SkinFairnessError):
    """Raised when an image referenced by the metadata cannot be read."""


def _read_bytes(path: Path) -> np.ndarray:
    """Read a file into a byte buffer.

    Args:
        path: File to read.

    Returns:
        A one-dimensional uint8 array of the file contents.

    Raises:
        ImageLoadError: If the file cannot be read or is empty.

    Note:
        The file is read here rather than passed to ``cv2.imread`` by name.
        OpenCV's reader uses the platform narrow-character API and silently
        returns ``None`` for a path containing non-ASCII characters, which on
        Windows would surface much later as an unexplained ``None``.
    """
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        raise ImageLoadError(f"could not read image {path}: {error}") from error
    if buffer.size == 0:
        raise ImageLoadError(f"image file is empty or missing: {path}")
    return buffer


def decode_image(path: Path) -> np.ndarray:
    """Decode an image file to an RGB array.

    This is the only decode path in the project. Anything it rejects will also
    fail during training, and anything it accepts will load.

    Args:
        path: Image file to decode.

    Returns:
        An ``HxWx3`` uint8 array in RGB order. Grayscale and RGBA sources are
        converted, so downstream transforms always see three channels.

    Raises:
        ImageLoadError: If the file is missing, empty, truncated, not an image,
            or has an unsupported channel count.
    """
    target = Path(path)
    buffer = _read_bytes(target)

    decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ImageLoadError(
            f"could not decode image {target}; the file is truncated, corrupted, or is not an "
            "image"
        )

    if decoded.ndim == 2:
        return cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
    if decoded.ndim != 3:
        raise ImageLoadError(f"unexpected array rank {decoded.ndim} in image {target}")
    if decoded.shape[2] == 4:
        return cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
    if decoded.shape[2] == 3:
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if decoded.shape[2] == 1:
        return cv2.cvtColor(decoded[:, :, 0], cv2.COLOR_GRAY2RGB)
    raise ImageLoadError(
        f"unsupported channel count {decoded.shape[2]} in image {target}; expected 1, 3 or 4"
    )


def verify_image(path: Path) -> Optional[str]:
    """Report whether an image will decode, without retaining the pixels.

    Args:
        path: Image file to check.

    Returns:
        ``None`` when the image decodes, otherwise the reason it did not.

    Note:
        Defined as "``decode_image`` succeeds" rather than as a cheaper header
        check, so that a clean validation report is a guarantee about training
        rather than an approximation of one.
    """
    try:
        decode_image(path)
    except ImageLoadError as error:
        return str(error)
    return None


def read_grayscale(path: Path, size: int) -> np.ndarray:
    """Decode an image and reduce it to a square grayscale array.

    Args:
        path: Image file to read.
        size: Side length of the returned array.

    Returns:
        A ``(size, size)`` float64 array of luminance values.

    Raises:
        ImageLoadError: If the image cannot be decoded.

    Note:
        ``INTER_AREA`` is used for the reduction. It integrates over the source
        pixels rather than sampling them, which is what makes a perceptual hash
        stable across the re-encodings and rescalings that produce duplicates in
        published dermatology atlases.
    """
    rgb = decode_image(path)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(grey, (size, size), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float64)


def image_fingerprint_key(path: Path) -> Optional[str]:
    """Build a cache key that changes when the file on disk changes.

    Args:
        path: Image file to describe.

    Returns:
        A ``"<size>:<mtime_ns>"`` string, or ``None`` when the file cannot be
        stat-ed. Caching a fingerprint against the path alone would silently
        reuse a stale hash after a corpus is re-downloaded or an image replaced.
    """
    try:
        info = Path(path).stat()
    except OSError:
        return None
    return f"{info.st_size}:{info.st_mtime_ns}"
