"""Shared Matplotlib helpers.

Figures must render in a headless Colab cell and in CI, which requires the
``Agg`` backend. Selecting it at import time would be wrong: importing any part
of this package would then silently kill interactive plotting for the rest of a
notebook session. :func:`agg_backend` therefore switches only for the duration of
a render and restores whatever was active before.

The helper lives in :mod:`skin_fairness.utils` rather than beside either set of
plots because both the data layer and the evaluation layer need it, and a
duplicated backend-restoration routine is exactly the kind of thing that
diverges and leaves one of them leaking global state.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from skin_fairness.utils.logging import get_logger

__all__ = ["agg_backend", "BASE_STYLE", "PALETTE", "save_figure"]

_LOGGER = get_logger(__name__)

#: Qualitative palette that stays distinguishable in greyscale print and is safe
#: for the most common forms of colour-vision deficiency.
PALETTE = (
    "#4C72B0",
    "#DD8452",
    "#55A868",
    "#C44E52",
    "#8172B3",
    "#937860",
    "#DA8BC3",
    "#8C8C8C",
    "#CCB974",
    "#64B5CD",
)

#: Baseline rc parameters shared by every figure this project produces.
BASE_STYLE: Dict[str, Any] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "font.size": 10,
}


@contextmanager
def agg_backend() -> Iterator[None]:
    """Temporarily select the headless ``Agg`` backend.

    Yields:
        Control while ``Agg`` is active.

    Note:
        The previous backend is restored on exit, including when rendering
        raises.
    """
    previous = matplotlib.get_backend()
    if previous.lower() == "agg":
        yield
        return
    matplotlib.use("Agg", force=True)
    try:
        yield
    finally:
        try:
            matplotlib.use(previous, force=True)
        except Exception:  # noqa: BLE001 - restoring must never mask a real error
            _LOGGER.debug("Could not restore the %s matplotlib backend", previous)


def save_figure(figure: Figure, path: Path, dpi: int = 300) -> Path:
    """Write a figure to disk and release it.

    Args:
        figure: The figure to save.
        path: Destination file. Parent directories are created as needed.
        dpi: Output resolution.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    _LOGGER.debug("Wrote figure %s", path)
    return path
