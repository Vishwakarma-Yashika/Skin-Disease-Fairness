"""Command-line entry points.

Milestone 1 ships the configuration inspector. Later milestones add
``prepare_data``, ``train`` and ``evaluate`` alongside it, all sharing the
argument conventions established here: a config path, repeatable ``--override``
assignments, and ``--configs-root`` for non-standard layouts.
"""

from __future__ import annotations

__all__: list[str] = []
