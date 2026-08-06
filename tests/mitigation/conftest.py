"""Fixtures for the bias-mitigation tests.

These tests exercise the objective, not the data pipeline, so they build
configurations directly and feed synthetic batches. That keeps them fast and
makes the failure messages point at the loss rather than at a corpus fixture.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest
import torch
from torch import nn

from skin_fairness.config import ExperimentConfig, build_dataclass
from skin_fairness.data.collate import Batch

IMAGE_SIZE = 8
NUM_CLASSES = 3
NUM_GROUPS = 3


def make_config(**overrides: Any) -> ExperimentConfig:
    """Build a validated configuration for a mitigation test.

    Args:
        **overrides: Sections merged over the defaults, one level deep.

    Returns:
        The constructed configuration. Three classes and three skin-tone groups,
        matching the project's primary task.
    """
    tree: Dict[str, Any] = {
        "name": "unit_mitigation",
        "seed": 3,
        "device": "cpu",
        "data": {
            "dataset": {
                "name": "fitzpatrick17k",
                "root": "fitzpatrick17k",
                "metadata_file": "fitzpatrick17k.csv",
                "image_dir": "images",
                "image_column": "md5hash",
            },
            "split": {"strategy": "stratified"},
        },
        "training": {"amp": {"enabled": False}},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(tree.get(key), dict):
            merged = dict(tree[key])
            for inner, item in value.items():
                if isinstance(item, dict) and isinstance(merged.get(inner), dict):
                    merged[inner] = {**merged[inner], **item}
                else:
                    merged[inner] = item
            tree[key] = merged
        else:
            tree[key] = value
    return build_dataclass(ExperimentConfig, tree)  # type: ignore[no-any-return]


def mitigation_config(method: str, **settings: Any) -> ExperimentConfig:
    """Build a configuration selecting one mitigation method.

    Args:
        method: The ``fairness.mitigation.method`` value.
        **settings: Additional keys placed under ``fairness.mitigation``.

    Returns:
        The constructed configuration.
    """
    return make_config(fairness={"mitigation": {"method": method, **settings}})


class TinyClassifier(nn.Module):
    """A minimal differentiable classifier over flattened images."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        """Build the classifier.

        Args:
            num_classes: Size of the output layer.
        """
        super().__init__()
        self.linear = nn.Linear(3 * IMAGE_SIZE * IMAGE_SIZE, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Map images to class logits.

        Args:
            images: Batch of images, shape ``(B, 3, H, W)``.

        Returns:
            Logits, shape ``(B, num_classes)``.
        """
        return self.linear(images.flatten(1))


class ConstantLogits(nn.Module):
    """Returns fixed logits, so a test can dictate each sample's loss exactly."""

    def __init__(self, logits: torch.Tensor) -> None:
        """Store the logits to return.

        Args:
            logits: The tensor every forward pass returns, shape
                ``(B, num_classes)``.
        """
        super().__init__()
        self.logits = nn.Parameter(logits.clone())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return the stored logits, ignoring the input.

        Args:
            images: Ignored.

        Returns:
            The stored logits.
        """
        return self.logits


def make_batch(
    labels: list[int],
    groups: list[int],
    *,
    seed: int = 0,
    images: Optional[torch.Tensor] = None,
) -> Batch:
    """Assemble a synthetic batch.

    Args:
        labels: Class index per sample.
        groups: Skin-tone group index per sample, same length as ``labels``.
        seed: Seed for the random images.
        images: Explicit images, when the test needs to control them.

    Returns:
        A batch carrying images, labels, groups, indices and skin tones.
    """
    size = len(labels)
    if images is None:
        generator = torch.Generator().manual_seed(seed)
        images = torch.randn(size, 3, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
    return Batch(
        images=images,
        labels=torch.tensor(labels, dtype=torch.int64),
        groups=torch.tensor(groups, dtype=torch.int64),
        indices=torch.arange(size, dtype=torch.int64),
        skin_tones=torch.tensor(groups, dtype=torch.int64) * 2 + 1,
    )


@pytest.fixture
def device() -> torch.device:
    """Return the device the mitigation tests run on.

    Returns:
        Always CPU: these tests check arithmetic, not kernels.
    """
    return torch.device("cpu")


@pytest.fixture
def criterion() -> nn.Module:
    """Return a standard cross-entropy objective.

    Returns:
        The criterion, with the default ``mean`` reduction.
    """
    return nn.CrossEntropyLoss()


@pytest.fixture
def model() -> nn.Module:
    """Return a tiny trainable classifier.

    Returns:
        The model, in training mode.
    """
    torch.manual_seed(0)
    return TinyClassifier()
