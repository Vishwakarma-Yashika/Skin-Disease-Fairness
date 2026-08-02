"""Single source of truth for the package version.

The value here is mirrored by ``pyproject.toml`` and recorded in every run's
``environment.json``, so a checkpoint can always be traced back to the code
revision that produced it.
"""

from __future__ import annotations

__all__ = ["__version__", "VERSION_INFO"]

#: Semantic version of the package.
__version__: str = "0.1.0"

#: Machine-readable form of :data:`__version__`.
VERSION_INFO: tuple[int, int, int] = tuple(  # type: ignore[assignment]
    int(part) for part in __version__.split(".")
)
