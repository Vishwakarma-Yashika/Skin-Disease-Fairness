"""Batch assembly.

A dedicated collate function exists rather than relying on the PyTorch default
for one reason: the batch must be a *typed* object that carries the skin-tone
group as a first-class field.  Group-conditional losses in Milestone 6 and
group-conditional metrics in Milestone 5 then read ``batch.groups`` directly,
and it is structurally impossible for the groups to fall out of alignment with
the images they describe.

:class:`Batch` also behaves like a mapping, so code written against a plain
dictionary keeps working.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Sequence

import torch

from skin_fairness.exceptions import SkinFairnessError

__all__ = ["CollateError", "Batch", "collate_samples"]


class CollateError(SkinFairnessError):
    """Raised when a batch cannot be assembled from its samples."""


@dataclass(frozen=True)
class Batch(Mapping[str, Any]):
    """One assembled training batch.

    Attributes:
        images: Stacked images, shape ``(B, C, H, W)``.
        labels: Diagnosis targets, shape ``(B,)`` and dtype ``int64``.
        groups: Skin-tone group indices, shape ``(B,)`` and dtype ``int64``.
        indices: Row positions in the split's metadata table, shape ``(B,)``.
            These are what let a prediction be joined back to its image
            identifier, class and skin tone for per-sample fairness analysis.
        skin_tones: Raw Fitzpatrick types, shape ``(B,)``. Present even when the
            run uses binned grouping, so a per-type breakdown can be produced
            from saved predictions without re-reading the metadata.
    """

    images: torch.Tensor
    labels: torch.Tensor
    groups: torch.Tensor
    indices: torch.Tensor
    skin_tones: torch.Tensor

    #: Field order used by :meth:`__iter__` and mapping-style access.
    _FIELDS = ("images", "labels", "groups", "indices", "skin_tones")

    def __len__(self) -> int:
        """Return the number of mapping keys.

        Returns:
            The number of fields, which is what ``Mapping`` semantics require.
            Use :attr:`batch_size` for the number of samples.
        """
        return len(self._FIELDS)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the field names.

        Yields:
            Each field name in declaration order.
        """
        return iter(self._FIELDS)

    def __getitem__(self, key: str) -> torch.Tensor:
        """Return a field by name.

        Args:
            key: Field name.

        Returns:
            The corresponding tensor.

        Raises:
            KeyError: If ``key`` is not a field of this batch.
        """
        if key not in self._FIELDS:
            raise KeyError(f"{key!r} is not a batch field; expected one of {list(self._FIELDS)}")
        value: torch.Tensor = getattr(self, key)
        return value

    @property
    def batch_size(self) -> int:
        """Return the number of samples in the batch.

        Returns:
            The leading dimension of :attr:`images`.
        """
        return int(self.images.shape[0])

    def to(self, device: torch.device, *, non_blocking: bool = False) -> "Batch":
        """Move every tensor in the batch to a device.

        Args:
            device: Target device.
            non_blocking: Request an asynchronous copy, which overlaps the
                host-to-device transfer with computation when the source memory
                is pinned.

        Returns:
            A new batch on the target device.
        """
        return Batch(
            images=self.images.to(device, non_blocking=non_blocking),
            labels=self.labels.to(device, non_blocking=non_blocking),
            groups=self.groups.to(device, non_blocking=non_blocking),
            indices=self.indices.to(device, non_blocking=non_blocking),
            skin_tones=self.skin_tones.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self) -> "Batch":
        """Page-lock every tensor in the batch.

        Returns:
            A new batch backed by pinned memory. Named exactly this so that
            ``DataLoader(pin_memory=True)`` finds and uses it, which the default
            machinery cannot do for a custom type.
        """
        return Batch(
            images=self.images.pin_memory(),
            labels=self.labels.pin_memory(),
            groups=self.groups.pin_memory(),
            indices=self.indices.pin_memory(),
            skin_tones=self.skin_tones.pin_memory(),
        )

    def as_dict(self) -> Dict[str, torch.Tensor]:
        """Return the batch as a plain dictionary.

        Returns:
            A mapping from field name to tensor.
        """
        return {name: getattr(self, name) for name in self._FIELDS}


def collate_samples(samples: Sequence[Mapping[str, Any]]) -> Batch:
    """Assemble a list of dataset items into a :class:`Batch`.

    Args:
        samples: Items returned by
            :meth:`~skin_fairness.data.dataset.SkinDiseaseDataset.__getitem__`.

    Returns:
        The assembled batch.

    Raises:
        CollateError: If the list is empty, an item lacks a required key, or the
            images have inconsistent shapes - which means the evaluation
            pipeline is resizing non-deterministically and every metric computed
            from it would be suspect.
    """
    if not samples:
        raise CollateError("cannot collate an empty list of samples")

    required = ("image", "label", "group", "index", "skin_tone")
    missing = [key for key in required if key not in samples[0]]
    if missing:
        raise CollateError(
            f"sample is missing key(s) {missing}; expected {list(required)}. "
            "Was the dataset constructed without a transform pipeline?"
        )

    images: List[torch.Tensor] = []
    for position, sample in enumerate(samples):
        image = sample["image"]
        if not isinstance(image, torch.Tensor):
            raise CollateError(
                f"sample {position} holds an image of type {type(image).__name__}, not a tensor. "
                "The dataset must be constructed with a transform pipeline ending in ToTensorV2."
            )
        images.append(image)

    shapes = {tuple(image.shape) for image in images}
    if len(shapes) != 1:
        raise CollateError(
            f"batch contains images of differing shapes {sorted(shapes)}. Every pipeline must "
            "produce a fixed size; check data.transforms.resize_mode and image_size."
        )

    return Batch(
        images=torch.stack(images, dim=0),
        labels=torch.as_tensor([int(item["label"]) for item in samples], dtype=torch.long),
        groups=torch.as_tensor([int(item["group"]) for item in samples], dtype=torch.long),
        indices=torch.as_tensor([int(item["index"]) for item in samples], dtype=torch.long),
        skin_tones=torch.as_tensor([int(item["skin_tone"]) for item in samples], dtype=torch.long),
    )
