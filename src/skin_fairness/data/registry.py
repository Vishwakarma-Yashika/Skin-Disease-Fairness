"""Registry mapping dataset names in YAML onto source implementations.

Adding a corpus to this project means writing one
:class:`~skin_fairness.data.sources.base.DatasetSource` subclass and decorating
it with :func:`register_source`.  Nothing else changes: the registry is the only
place that knows which class handles which ``data.dataset.name``, so switching
datasets is purely a configuration edit, exactly as required.

Example:
    >>> from skin_fairness.data.registry import register_source, get_source_class
    >>> @register_source("my_corpus")                        # doctest: +SKIP
    ... class MyCorpusSource(TabularDatasetSource):
    ...     '''Loader for My Corpus.'''
    >>> get_source_class("my_corpus")                        # doctest: +SKIP
    <class 'MyCorpusSource'>
"""

from __future__ import annotations

import difflib
from typing import Callable, Dict, List, Type, TypeVar

from skin_fairness.exceptions import ConfigError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "register_source",
    "get_source_class",
    "available_sources",
    "is_registered",
    "clear_registry",
]

_LOGGER = get_logger(__name__)

#: Name to implementation map. Populated by :func:`register_source` at import
#: time; :mod:`skin_fairness.data.sources` imports every module so that simply
#: importing :mod:`skin_fairness.data` is enough to populate it.
_REGISTRY: Dict[str, type] = {}

_T = TypeVar("_T", bound=type)


def _normalise(name: str) -> str:
    """Normalise a dataset name for case- and separator-insensitive lookup.

    Args:
        name: The raw dataset name.

    Returns:
        The name lowercased, trimmed, and with hyphens replaced by underscores,
        so that ``DermaCon-IN``, ``dermacon_in`` and ``dermacon-in`` all resolve
        to the same implementation.
    """
    return name.strip().lower().replace("-", "_")


def register_source(name: str) -> Callable[[_T], _T]:
    """Return a decorator registering a dataset source under ``name``.

    Args:
        name: Value that ``data.dataset.name`` must take to select this class.

    Returns:
        A class decorator that records the class and returns it unchanged.

    Raises:
        ConfigError: If ``name`` is blank, or a different class is already
            registered under it.  Re-registering the *same* class is permitted,
            which makes module reloads in a notebook harmless.
    """

    def decorator(cls: _T) -> _T:
        key = _normalise(name)
        if not key:
            raise ConfigError("dataset source name must not be empty")
        existing = _REGISTRY.get(key)
        if existing is not None and existing is not cls:
            raise ConfigError(
                f"dataset source {name!r} is already registered to "
                f"{existing.__module__}.{existing.__qualname__}; choose a different name"
            )
        _REGISTRY[key] = cls
        setattr(cls, "registry_name", key)
        _LOGGER.debug("Registered dataset source %r -> %s", key, cls.__qualname__)
        return cls

    return decorator


def get_source_class(name: str) -> type:
    """Look up the source implementation for a dataset name.

    Args:
        name: Value of ``data.dataset.name``.

    Returns:
        The registered class.

    Raises:
        ConfigError: If no implementation is registered, with the list of names
            that are, plus a suggestion when the name is close to a real one.
    """
    key = _normalise(name)
    if key in _REGISTRY:
        return _REGISTRY[key]

    known = available_sources()
    suggestions = difflib.get_close_matches(key, known, n=3, cutoff=0.6)
    hint = (
        f" Did you mean {' or '.join(repr(item) for item in suggestions)}?" if suggestions else ""
    )
    raise ConfigError(
        f"no dataset source is registered for data.dataset.name={name!r}. "
        f"Registered sources: {known}.{hint}"
    )


def available_sources() -> List[str]:
    """List every registered dataset name.

    Returns:
        Registered names in alphabetical order.
    """
    return sorted(_REGISTRY)


def is_registered(name: str) -> bool:
    """Report whether a dataset name has an implementation.

    Args:
        name: Value of ``data.dataset.name``.

    Returns:
        ``True`` when a source class is registered under that name.
    """
    return _normalise(name) in _REGISTRY


def clear_registry() -> None:
    """Remove every registration.

    Intended for tests that register throwaway sources and must not leak them
    into other tests.  Production code has no reason to call it.
    """
    _REGISTRY.clear()
