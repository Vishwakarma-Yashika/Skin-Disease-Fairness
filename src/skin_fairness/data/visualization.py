"""Publication-quality figures describing a prepared dataset.

Four figures are produced, in the order a reader needs them:

1. **Class distribution** - how skewed the diagnostic task is.
2. **Skin-tone distribution** - how skewed the representation is, with the
   imbalance ratio stated on the figure rather than left to be inferred.
3. **Class-by-skin-tone heatmap** - the joint grid, annotated with counts and
   with under-supported cells marked. This is the figure that shows *where* a
   per-group metric will be unreliable, which neither margin can reveal.
4. **Sample grids** - representative images per class, and optionally per
   (class, skin tone), so that a qualitative check of the harmonisation is
   possible without opening the data directory.

Backend handling
----------------
Figures must render in a headless Colab cell and in CI, which requires the
``Agg`` backend. Selecting it at import time would be wrong, though: importing
:mod:`skin_fairness.data` would then silently kill interactive plotting for the
rest of the user's notebook session. The backend is therefore switched only for
the duration of a render, by :func:`_agg_backend`, and restored afterwards.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.container import BarContainer
from matplotlib.figure import Figure

from skin_fairness.config.schema import DataReportConfig
from skin_fairness.data.columns import GROUP, IMAGE_PATH, LABEL
from skin_fairness.data.imageio import ImageLoadError, decode_image
from skin_fairness.data.statistics import DatasetStatistics
from skin_fairness.utils.logging import get_logger

__all__ = [
    "render_figures",
    "plot_class_distribution",
    "plot_group_distribution",
    "plot_cell_heatmap",
    "plot_sample_grid",
]

_LOGGER = get_logger(__name__)

#: Qualitative palette that stays distinguishable in greyscale print and is
#: safe for the most common forms of colour-vision deficiency.
_PALETTE: Tuple[str, ...] = (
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

#: Sequential colormap used for the joint count heatmap.
_HEATMAP_CMAP = "YlGnBu"

_BASE_STYLE: Dict[str, object] = {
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
def _agg_backend() -> Iterator[None]:
    """Temporarily select the headless ``Agg`` backend.

    Yields:
        Control while ``Agg`` is active.

    Note:
        The previous backend is restored on exit, including when rendering
        raises. Permanently switching the backend at import time would break
        interactive plotting for anyone who merely imports this package.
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


def _save(figure: Figure, path: Path, config: DataReportConfig) -> Path:
    """Write a figure to disk and release it.

    Args:
        figure: The figure to save.
        path: Destination file.
        config: Report settings supplying the resolution.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=config.figure_dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    _LOGGER.debug("Wrote figure %s", path)
    return path


def _truncate(counts: Dict[str, int], limit: int) -> Tuple[List[str], List[int]]:
    """Reduce a category count mapping to at most ``limit`` bars.

    Args:
        counts: Category name mapped to count.
        limit: Largest number of bars to draw.

    Returns:
        A ``(names, values)`` pair. When the vocabulary is longer than the
        limit, the smallest categories are aggregated into a final ``other``
        bar, so the tail is visible as mass rather than silently dropped.
    """
    if len(counts) <= limit:
        return list(counts), list(counts.values())
    ordered = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    head = ordered[: limit - 1]
    tail_total = sum(value for _, value in ordered[limit - 1 :])
    names = [name for name, _ in head] + [f"other ({len(ordered) - limit + 1})"]
    values = [value for _, value in head] + [tail_total]
    return names, values


def _annotate_bars(container: BarContainer, axis: plt.Axes, values: Sequence[float]) -> None:
    """Write the count above each bar.

    Args:
        container: The bar container returned by :meth:`matplotlib.axes.Axes.bar`.
        axis: The axes holding the bars.
        values: Bar heights, used to size the headroom above the tallest bar.
    """
    for rectangle, value in zip(container.patches, values):
        axis.annotate(
            f"{int(value):,}",
            (rectangle.get_x() + rectangle.get_width() / 2.0, rectangle.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 2),
            textcoords="offset points",
        )
    span = max(values) if len(values) else 0
    if span:
        axis.set_ylim(0, span * 1.12)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_class_distribution(statistics: DatasetStatistics, config: DataReportConfig) -> Figure:
    """Draw the diagnosis distribution.

    Args:
        statistics: Computed dataset statistics.
        config: Report settings.

    Returns:
        The rendered figure.
    """
    with _agg_backend(), plt.rc_context(_BASE_STYLE):
        names, values = _truncate(
            statistics.class_distribution.counts, config.max_categories_in_figures
        )
        figure, axis = plt.subplots(figsize=(max(6.0, 0.75 * len(names) + 2.0), 4.2))
        colours = [_PALETTE[index % len(_PALETTE)] for index in range(len(names))]
        bars = axis.bar(names, values, color=colours, edgecolor="none")
        _annotate_bars(bars, axis, values)

        summary = statistics.class_distribution
        axis.set_title(
            f"{statistics.dataset}: diagnosis distribution "
            f"({summary.total:,} usable images, imbalance {summary.imbalance_ratio:.1f}x)"
        )
        axis.set_xlabel("class")
        axis.set_ylabel("images")
        if max((len(name) for name in names), default=0) > 10:
            plt.setp(axis.get_xticklabels(), rotation=30, ha="right")
        figure.tight_layout()
        return figure


def plot_group_distribution(statistics: DatasetStatistics, config: DataReportConfig) -> Figure:
    """Draw the skin-tone distribution, with the raw Fitzpatrick view beside it.

    Args:
        statistics: Computed dataset statistics.
        config: Report settings.

    Returns:
        The rendered figure. When per-type counts are available, the grouped and
        ungrouped views are drawn side by side, because a binned chart alone
        hides how the underlying types are distributed within each bin.
    """
    with _agg_backend(), plt.rc_context(_BASE_STYLE):
        has_tones = bool(statistics.skin_tone_counts)
        figure, axes = plt.subplots(
            1, 2 if has_tones else 1, figsize=(11.0 if has_tones else 6.0, 4.2), squeeze=False
        )

        names = list(statistics.group_distribution.counts)
        values = list(statistics.group_distribution.counts.values())
        left = axes[0][0]
        group_bars = left.bar(
            names,
            values,
            color=[_PALETTE[index % len(_PALETTE)] for index in range(len(names))],
            edgecolor="none",
        )
        _annotate_bars(group_bars, left, values)
        summary = statistics.group_distribution
        left.set_title(
            f"skin-tone groups (imbalance {summary.imbalance_ratio:.1f}x, "
            f"entropy {summary.normalised_entropy:.2f})"
        )
        left.set_xlabel("skin-tone group")
        left.set_ylabel("images")

        if has_tones:
            tone_names = list(statistics.skin_tone_counts)
            tone_values = list(statistics.skin_tone_counts.values())
            right = axes[0][1]
            tone_bars = right.bar(
                [name.replace("fitzpatrick_", "type ") for name in tone_names],
                tone_values,
                color="#4C72B0",
                edgecolor="none",
            )
            _annotate_bars(tone_bars, right, tone_values)
            right.set_title("Fitzpatrick type (ungrouped)")
            right.set_xlabel("Fitzpatrick type")
            right.set_ylabel("images")

        figure.suptitle(f"{statistics.dataset}: skin-tone representation", y=1.02)
        figure.tight_layout()
        return figure


def plot_cell_heatmap(statistics: DatasetStatistics, config: DataReportConfig) -> Figure:
    """Draw the joint class-by-skin-tone count grid.

    Args:
        statistics: Computed dataset statistics.
        config: Report settings.

    Returns:
        The rendered figure. Each cell is annotated with its count, and empty
        cells are marked, because an empty cell means the corresponding
        group-conditional metric does not exist.
    """
    with _agg_backend(), plt.rc_context({**_BASE_STYLE, "axes.grid": False}):
        classes = list(statistics.cell_counts)
        groups = list(statistics.group_names)
        matrix = np.asarray(
            [[statistics.cell_counts[c].get(g, 0) for g in groups] for c in classes],
            dtype=np.float64,
        )

        figure, axis = plt.subplots(
            figsize=(max(5.0, 1.1 * len(groups) + 3.0), max(3.5, 0.5 * len(classes) + 2.0))
        )
        image = axis.imshow(matrix, cmap=_HEATMAP_CMAP, aspect="auto")

        axis.set_xticks(range(len(groups)), labels=groups)
        axis.set_yticks(range(len(classes)), labels=classes)
        axis.set_xlabel("skin-tone group")
        axis.set_ylabel("class")

        threshold = matrix.max() * 0.55 if matrix.size else 0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                count = int(matrix[row, column])
                axis.text(
                    column,
                    row,
                    "0" if count == 0 else f"{count:,}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if matrix[row, column] > threshold else "#222222",
                    fontweight="bold" if count == 0 else "normal",
                )

        empty = len(statistics.empty_cells)
        axis.set_title(
            f"{statistics.dataset}: images per class and skin tone"
            + (f"  -  {empty} empty cell(s)" if empty else "")
        )
        figure.colorbar(image, ax=axis, shrink=0.85, label="images")
        figure.tight_layout()
        return figure


def plot_sample_grid(
    frame: pd.DataFrame,
    class_names: Sequence[str],
    group_names: Sequence[str],
    config: DataReportConfig,
    *,
    by_group: bool = False,
    seed: int = 42,
    title: str = "",
) -> Optional[Figure]:
    """Draw a grid of representative images.

    Args:
        frame: The usable rows.
        class_names: Class vocabulary.
        group_names: Skin-tone group vocabulary.
        config: Report settings supplying the samples per class.
        by_group: Draw one column per skin-tone group and one row per class,
            instead of a row of examples per class.
        seed: Seed for the deterministic sample choice, so the same images are
            shown on every run and the figure can be regenerated for a paper.
        title: Figure title.

    Returns:
        The rendered figure, or ``None`` when no image could be loaded - which
        happens legitimately when reports are generated on a machine holding the
        metadata but not the pixels.
    """
    rng = np.random.default_rng(seed)

    def _pick(subset: pd.DataFrame, count: int) -> List[int]:
        if subset.empty:
            return []
        size = min(count, len(subset))
        chosen = rng.choice(len(subset), size=size, replace=False)
        return [int(subset.index[position]) for position in np.sort(chosen)]

    def _draw(axis: plt.Axes, row_label: object) -> bool:
        try:
            image = decode_image(Path(str(frame.loc[row_label, IMAGE_PATH])))
        except ImageLoadError:
            axis.set_facecolor("#EEEEEE")
            axis.text(0.5, 0.5, "unreadable", ha="center", va="center", fontsize=7, color="#888888")
            axis.set_xticks([])
            axis.set_yticks([])
            return False
        axis.imshow(image)
        axis.set_xticks([])
        axis.set_yticks([])
        return True

    with _agg_backend(), plt.rc_context({**_BASE_STYLE, "axes.grid": False}):
        if by_group:
            columns = max(len(group_names), 1)
            figure, axes = plt.subplots(
                len(class_names),
                columns,
                figsize=(1.8 * columns + 1.5, 1.8 * len(class_names) + 1.0),
                squeeze=False,
            )
            loaded = 0
            for row_index, class_name in enumerate(class_names):
                for column_index, group_name in enumerate(group_names):
                    axis = axes[row_index][column_index]
                    subset = frame[(frame[LABEL] == row_index) & (frame[GROUP] == column_index)]
                    picks = _pick(subset, 1)
                    if picks:
                        loaded += int(_draw(axis, picks[0]))
                    else:
                        axis.set_facecolor("#F5F5F5")
                        axis.text(
                            0.5,
                            0.5,
                            "no data",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="#B00020",
                        )
                        axis.set_xticks([])
                        axis.set_yticks([])
                    if row_index == 0:
                        axis.set_title(group_name, fontsize=10)
                    if column_index == 0:
                        axis.set_ylabel(class_name, fontsize=9, rotation=0, ha="right", va="center")
        else:
            columns = config.samples_per_class
            figure, axes = plt.subplots(
                len(class_names),
                columns,
                figsize=(1.8 * columns + 1.5, 1.8 * len(class_names) + 1.0),
                squeeze=False,
            )
            loaded = 0
            for row_index, class_name in enumerate(class_names):
                subset = frame[frame[LABEL] == row_index]
                picks = _pick(subset, columns)
                for column_index in range(columns):
                    axis = axes[row_index][column_index]
                    if column_index < len(picks):
                        loaded += int(_draw(axis, picks[column_index]))
                    else:
                        axis.axis("off")
                    if column_index == 0:
                        axis.set_ylabel(class_name, fontsize=9, rotation=0, ha="right", va="center")

        if loaded == 0:
            plt.close(figure)
            _LOGGER.warning(
                "Skipped the sample grid: no image could be loaded. Reports were probably "
                "generated on a machine that holds the metadata but not the image files."
            )
            return None

        figure.suptitle(title or "sample images", y=1.0)
        figure.tight_layout()
        return figure


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def render_figures(
    statistics: DatasetStatistics,
    frame: pd.DataFrame,
    config: DataReportConfig,
    output_dir: Path,
    *,
    seed: int = 42,
) -> List[Path]:
    """Render and save every configured figure.

    Args:
        statistics: Computed dataset statistics.
        frame: The usable rows, used for the sample grids.
        config: Report settings.
        output_dir: Directory receiving the figures.
        seed: Seed for the deterministic sample choice.

    Returns:
        Paths of the figures written, in the order they were produced. Empty
        when figure generation is disabled.
    """
    if not config.figures:
        _LOGGER.info("Figure generation is disabled (data.reports.figures=false)")
        return []

    suffix = config.figure_format.lower()
    written: List[Path] = []

    with _agg_backend():
        written.append(
            _save(
                plot_class_distribution(statistics, config),
                output_dir / f"class_distribution.{suffix}",
                config,
            )
        )
        written.append(
            _save(
                plot_group_distribution(statistics, config),
                output_dir / f"skin_tone_distribution.{suffix}",
                config,
            )
        )
        written.append(
            _save(
                plot_cell_heatmap(statistics, config),
                output_dir / f"class_by_skin_tone_heatmap.{suffix}",
                config,
            )
        )

        grid = plot_sample_grid(
            frame,
            statistics.class_names,
            statistics.group_names,
            config,
            by_group=False,
            seed=seed,
            title=f"{statistics.dataset}: sample images per class",
        )
        if grid is not None:
            written.append(_save(grid, output_dir / f"samples_per_class.{suffix}", config))

        if config.sample_grid_by_group:
            joint = plot_sample_grid(
                frame,
                statistics.class_names,
                statistics.group_names,
                config,
                by_group=True,
                seed=seed,
                title=f"{statistics.dataset}: sample images per class and skin tone",
            )
            if joint is not None:
                written.append(
                    _save(joint, output_dir / f"samples_per_class_and_skin_tone.{suffix}", config)
                )

    _LOGGER.info("Wrote %d figure(s) to %s", len(written), output_dir)
    return written
