"""Dataset source implementations, one per supported corpus.

Importing this package registers every source, so
:func:`~skin_fairness.data.registry.get_source_class` can resolve any configured
``data.dataset.name`` without the caller importing anything corpus-specific.

To add a corpus: create a module here, subclass
:class:`~skin_fairness.data.sources.base.TabularDatasetSource` (or
:class:`~skin_fairness.data.sources.base.DatasetSource` when genuine translation
is needed), decorate it with
:func:`~skin_fairness.data.registry.register_source`, import it below, and add a
YAML file under ``configs/data/``.  No other file changes.
"""

from __future__ import annotations

from skin_fairness.data.sources.base import (
    DatasetSource,
    HarmonisationReport,
    TabularDatasetSource,
)
from skin_fairness.data.sources.ddi import DDISource
from skin_fairness.data.sources.dermacon_in import DermaConINSource
from skin_fairness.data.sources.fitzpatrick17k import Fitzpatrick17kSource
from skin_fairness.data.sources.passion import PassionSource

__all__ = [
    "DatasetSource",
    "TabularDatasetSource",
    "HarmonisationReport",
    "Fitzpatrick17kSource",
    "DDISource",
    "PassionSource",
    "DermaConINSource",
]
