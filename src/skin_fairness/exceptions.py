"""Exception hierarchy for the :mod:`skin_fairness` package.

Every error raised deliberately by this project derives from
:class:`SkinFairnessError`, which lets callers distinguish project failures from
third-party failures (``torch``, ``timm``, ``albumentations``) without resorting
to bare ``except Exception`` handlers.
"""

from __future__ import annotations

__all__ = [
    "SkinFairnessError",
    "ConfigError",
    "PathResolutionError",
    "DependencyError",
    "CheckpointError",
]


class SkinFairnessError(Exception):
    """Base class for every exception raised by :mod:`skin_fairness`."""


class ConfigError(SkinFairnessError):
    """Raised when a configuration is malformed, invalid or self-inconsistent.

    The message always identifies the offending key using its fully qualified
    dotted path (for example ``data.loader.batch_size``) so that a failure can
    be traced back to a specific line in a YAML file.
    """


class PathResolutionError(SkinFairnessError):
    """Raised when a filesystem root cannot be resolved, created or written to."""


class DependencyError(SkinFairnessError):
    """Raised when an optional third-party dependency is required but missing."""


class CheckpointError(SkinFairnessError):
    """Raised when a checkpoint cannot be written, located or restored."""
