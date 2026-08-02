"""The PyTorch ``Dataset`` over a harmonised metadata table.

Every item carries the sensitive attribute alongside the image and the label.
That is the single most important structural decision in this file: the
skin-tone group travels with the sample through the collate function, the
sampler, the loss and the metric aggregator, so a group-conditional objective in
Milestone 6 needs no parallel bookkeeping and cannot silently desynchronise from
the batch it describes.

Images are loaded lazily, one at a time, decoded straight to RGB, and never
cached in the parent process, so memory is bounded by the batch rather than by
the corpus.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from skin_fairness.data.columns import (
    GROUP,
    IMAGE_ID,
    IMAGE_PATH,
    LABEL,
    REQUIRED_CANONICAL_COLUMNS,
    SKIN_TONE,
)
from skin_fairness.data.imageio import ImageLoadError, decode_image
from skin_fairness.utils.logging import get_logger

__all__ = ["ImageLoadError", "Sample", "SkinDiseaseDataset", "load_rgb_image"]

_LOGGER = get_logger(__name__)

#: Keys of the dictionary returned by :meth:`SkinDiseaseDataset.__getitem__`.
SAMPLE_KEYS: Tuple[str, ...] = ("image", "label", "group", "index", "skin_tone")


@dataclass(frozen=True)
class Sample:
    """One decoded, transformed training example.

    Attributes:
        image: Normalised ``CHW`` float tensor.
        label: Diagnosis class index.
        group: Skin-tone group index.
        index: Row position in the underlying table, which lets any prediction
            be joined back to its metadata for per-sample fairness analysis.
        skin_tone: Raw Fitzpatrick type, retained so that a run using the binned
            grouping can still report per-type breakdowns without re-loading the
            metadata.
    """

    image: torch.Tensor
    label: int
    group: int
    index: int
    skin_tone: int


def load_rgb_image(path: Path) -> np.ndarray:
    """Read an image file as an RGB array.

    Thin alias for :func:`skin_fairness.data.imageio.decode_image`, kept so that
    dataset code reads naturally. Sharing one decoder with the validator is what
    guarantees that a corpus reported as clean will actually load during
    training.

    Args:
        path: Image file to read.

    Returns:
        An ``HxWx3`` uint8 array in RGB order.

    Raises:
        ImageLoadError: If the file is missing, unreadable or not decodable.
    """
    return decode_image(Path(path))


class SkinDiseaseDataset(Dataset):
    """Lazily-loaded dataset over one split of a harmonised metadata table.

    Example:
        >>> dataset = SkinDiseaseDataset(              # doctest: +SKIP
        ...     frame=train_frame,
        ...     transform=train_pipeline,
        ...     class_names=config.class_names,
        ...     group_names=config.group_names,
        ... )
        >>> sample = dataset[0]                         # doctest: +SKIP
        >>> sample["image"].shape                       # doctest: +SKIP
        torch.Size([3, 224, 224])
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        transform: Optional[Any] = None,
        *,
        class_names: Sequence[str] = (),
        group_names: Sequence[str] = (),
        split: str = "",
        strict: bool = True,
    ) -> None:
        """Bind a dataset to a table and a transform pipeline.

        Args:
            frame: Rows for one split of the canonical table. It is copied and
                re-indexed, so the caller's frame is never mutated and positional
                indexing is always valid.
            transform: Albumentations pipeline applied to each image. When
                omitted the raw RGB array is returned, which is what the sample
                grid in the dataset report needs.
            class_names: Class vocabulary, retained for reporting.
            group_names: Skin-tone group vocabulary, retained for reporting.
            split: Split name, used in log messages and error text.
            strict: Raise when an image fails to load. Leave this enabled: a
                silently substituted blank image would train the model on
                nothing while reporting a normal loss, and would do so
                disproportionately for whichever group has the most broken
                downloads.

        Raises:
            ValueError: If a required canonical column is absent, or a label or
                group value is negative - meaning unusable rows were not filtered
                out before construction.
        """
        missing = [column for column in REQUIRED_CANONICAL_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(
                f"the metadata table is missing required column(s) {missing}; "
                f"expected {list(REQUIRED_CANONICAL_COLUMNS)}"
            )

        self._frame = frame.reset_index(drop=True).copy()
        self.transform = transform
        self.class_names = tuple(class_names)
        self.group_names = tuple(group_names)
        self.split = split
        self.strict = strict

        if len(self._frame) and bool((self._frame[LABEL] < 0).any()):
            count = int((self._frame[LABEL] < 0).sum())
            raise ValueError(
                f"{count} row(s) carry an unmapped diagnosis. Filter unusable rows before "
                "constructing a dataset; training on the unknown sentinel would create a "
                "phantom class."
            )
        if len(self._frame) and bool((self._frame[GROUP] < 0).any()):
            count = int((self._frame[GROUP] < 0).sum())
            raise ValueError(
                f"{count} row(s) carry an unmapped skin-tone group. Filter unusable rows before "
                "constructing a dataset; an unknown pseudo-group would contaminate every "
                "group-conditional metric."
            )

        self._paths: List[str] = self._frame[IMAGE_PATH].astype(str).tolist()
        self._labels: np.ndarray = self._frame[LABEL].to_numpy(dtype=np.int64)
        self._groups: np.ndarray = self._frame[GROUP].to_numpy(dtype=np.int64)
        self._tones: np.ndarray = (
            self._frame[SKIN_TONE].to_numpy(dtype=np.int64)
            if SKIN_TONE in self._frame.columns
            else np.full(len(self._frame), -1, dtype=np.int64)
        )

        _LOGGER.debug(
            "Constructed %s dataset with %d sample(s) over %d class(es) and %d group(s)",
            split or "unnamed",
            len(self._frame),
            len(self.class_names),
            len(self.group_names),
        )

    # -- Introspection ------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of samples.

        Returns:
            The row count.
        """
        return len(self._frame)

    @property
    def frame(self) -> pd.DataFrame:
        """Return the underlying metadata table.

        Returns:
            A copy-on-write view of the rows this dataset serves.
        """
        return self._frame

    @property
    def labels(self) -> np.ndarray:
        """Return the class index of every sample.

        Returns:
            An ``int64`` array aligned with the dataset order, consumed by the
            samplers and by class-weight derivation without touching the images.
        """
        return self._labels

    @property
    def groups(self) -> np.ndarray:
        """Return the skin-tone group index of every sample.

        Returns:
            An ``int64`` array aligned with the dataset order.
        """
        return self._groups

    def class_counts(self) -> Dict[str, int]:
        """Count samples per class.

        Returns:
            A mapping from class name to sample count, including classes with
            no samples so that an empty class is visible rather than absent.
        """
        counts = pd.Series(self._labels).value_counts()
        return {name: int(counts.get(index, 0)) for index, name in enumerate(self.class_names)}

    def group_counts(self) -> Dict[str, int]:
        """Count samples per skin-tone group.

        Returns:
            A mapping from group name to sample count, including empty groups.
        """
        counts = pd.Series(self._groups).value_counts()
        return {name: int(counts.get(index, 0)) for index, name in enumerate(self.group_names)}

    def image_id(self, index: int) -> str:
        """Return the image identifier at a position.

        Args:
            index: Positional index into the dataset.

        Returns:
            The image identifier, used to join predictions back to metadata.
        """
        return str(self._frame.iloc[index][IMAGE_ID])

    # -- Item access --------------------------------------------------------

    def load_raw(self, index: int) -> np.ndarray:
        """Load one image without applying the transform pipeline.

        Args:
            index: Positional index into the dataset.

        Returns:
            An ``HxWx3`` uint8 RGB array.

        Raises:
            ImageLoadError: If the image cannot be read.
        """
        return load_rgb_image(Path(self._paths[index]))

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Load, transform and return one sample.

        Args:
            index: Positional index into the dataset.

        Returns:
            A dictionary with ``image``, ``label``, ``group``, ``index`` and
            ``skin_tone``. A dictionary rather than a tuple is returned so that
            Milestone 6 can add fields - per-sample weights, adversary targets -
            without changing every call site.

        Raises:
            IndexError: If ``index`` is out of range.
            ImageLoadError: If the image cannot be read and ``strict`` is set.
        """
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(
                f"index {index} is out of range for a dataset of {len(self)} sample(s)"
            )

        try:
            image = load_rgb_image(Path(self._paths[index]))
        except ImageLoadError as error:
            if self.strict:
                raise ImageLoadError(
                    f"{error} (split={self.split!r}, index={index}, "
                    f"image_id={self.image_id(index)}). Run the data preparation command with "
                    "data.validation.verify_images_decodable=true to find every such file up "
                    "front."
                ) from error
            _LOGGER.error("Skipping unreadable image at index %d: %s", index, error)
            image = np.zeros((8, 8, 3), dtype=np.uint8)

        if self.transform is not None:
            transformed = self.transform(image=image)["image"]
        else:
            transformed = image

        return {
            "image": transformed,
            "label": int(self._labels[index]),
            "group": int(self._groups[index]),
            "index": int(index),
            "skin_tone": int(self._tones[index]),
        }

    def sample(self, index: int) -> Sample:
        """Return one sample as a typed record.

        Args:
            index: Positional index into the dataset.

        Returns:
            The sample as a :class:`Sample`. Convenient for interactive
            inspection; the training loop uses :meth:`__getitem__` so that the
            default collate machinery applies.

        Raises:
            TypeError: If no transform is configured, so ``image`` would not be
                a tensor.
        """
        item = self[index]
        if not isinstance(item["image"], torch.Tensor):
            raise TypeError(
                "Sample requires a transform pipeline that produces a tensor; this dataset was "
                "constructed without one"
            )
        return Sample(
            image=item["image"],
            label=item["label"],
            group=item["group"],
            index=item["index"],
            skin_tone=item["skin_tone"],
        )
