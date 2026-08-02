"""Fixtures for the training-system tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from skin_fairness.config import build_dataclass
from skin_fairness.config.schema import ExperimentConfig, ModelConfig
from skin_fairness.data import SkinDataModule

CLASSES = ("benign", "malignant", "non-neoplastic")


def build_learnable_corpus(root: Path, rows: int = 120, size: int = 40) -> Path:
    """Write a synthetic corpus whose classes are separable.

    Each class gets a faint bias in one colour channel, so a model can reach
    well above chance in a handful of epochs. Without that, a trainer test could
    not distinguish "the loop works" from "the loop silently does nothing".

    Args:
        root: Directory to build under.
        rows: Number of images.
        size: Image side length.

    Returns:
        The dataset directory.
    """
    dataset = root / "fitzpatrick17k"
    images = dataset / "images"
    images.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    records: List[Dict[str, Any]] = []
    for index in range(rows):
        label = index % 3
        array = rng.integers(0, 190, (size, size, 3), dtype=np.uint8)
        array[..., label] = np.clip(array[..., label].astype(int) + 60, 0, 255).astype(np.uint8)
        Image.fromarray(array).save(images / f"i{index:04d}.jpg")
        records.append(
            {
                "md5hash": f"i{index:04d}",
                "three_partition_label": CLASSES[label],
                "nine_partition_label": "inflammatory",
                "fitzpatrick_scale": int(rng.choice([1, 2, 3, 4, 5, 6])),
                "url": "",
            }
        )
    pd.DataFrame(records).to_csv(dataset / "m.csv", index=False)
    return dataset


def training_config(project_root: Path, dataset: Path, **overrides: Any) -> ExperimentConfig:
    """Build a small but complete experiment configuration.

    Args:
        project_root: Directory receiving outputs and caches.
        dataset: The dataset directory produced by :func:`build_learnable_corpus`.
        **overrides: Sections merged over the defaults.

    Returns:
        The validated configuration.
    """
    tree: Dict[str, Any] = {
        "name": "unit_training",
        "seed": 11,
        "deterministic": True,
        "device": "cpu",
        "paths": {
            "project_root": str(project_root),
            "data_root": str(dataset.parent),
            "mount_drive": False,
            "use_drive_for_data": False,
            "use_drive_for_outputs": False,
        },
        "data": {
            "dataset": {
                "name": "fitzpatrick17k",
                "root": dataset.name,
                "metadata_file": "m.csv",
                "image_dir": "images",
                "image_column": "md5hash",
            },
            "split": {"strategy": "stratified", "split_file": None},
            "transforms": {"image_size": 32},
            "loader": {
                "batch_size": 8,
                "eval_batch_size": 16,
                "num_workers": 0,
                "pin_memory": False,
                "persistent_workers": False,
                "drop_last": False,
            },
            "duplicates": {"enabled": False},
            "validation": {
                "decode_workers": 0,
                "fail_on_missing_split_coverage": False,
                "max_missing_image_fraction": 1.0,
            },
            "reports": {"enabled": False, "figures": False},
            "provenance": {"enabled": False},
        },
        "model": {
            "backbone": "efficientnet_b0",
            "pretrained": False,
            "channels_last": False,
            "drop_rate": 0.0,
            "drop_path_rate": 0.0,
        },
        "optimizer": {"name": "adamw", "lr": 1.0e-3},
        "scheduler": {"name": "cosine", "warmup_epochs": 0},
        "training": {
            "epochs": 2,
            "amp": {"enabled": False},
            "progress_bar": False,
            "early_stopping": {"enabled": False, "patience": 2},
            "checkpoint": {"monitor": "val/balanced_accuracy", "mode": "max"},
        },
        "wandb": {"enabled": False},
        "logging": {"log_to_file": False},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(tree.get(key), dict):
            tree[key] = _merge(tree[key], value)
        else:
            tree[key] = value
    return build_dataclass(ExperimentConfig, tree)  # type: ignore[no-any-return]


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge two configuration fragments.

    Args:
        base: Lower-precedence fragment.
        override: Higher-precedence fragment.

    Returns:
        The merged fragment.
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """Return a small separable corpus.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        The dataset directory.
    """
    return build_learnable_corpus(tmp_path / "data")


@pytest.fixture
def config(tmp_path: Path, corpus: Path) -> ExperimentConfig:
    """Return a complete configuration bound to the corpus.

    Args:
        tmp_path: pytest's per-test temporary directory.
        corpus: The dataset directory.

    Returns:
        The validated configuration.
    """
    return training_config(tmp_path / "project", corpus)


@pytest.fixture
def datamodule(config: ExperimentConfig) -> SkinDataModule:
    """Return a prepared data module.

    Args:
        config: The experiment configuration.

    Returns:
        The prepared module.
    """
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)
    return module


@pytest.fixture
def tiny_model_config() -> ModelConfig:
    """Return a model configuration that builds quickly and offline.

    Returns:
        An EfficientNet-B0 configuration with no pretrained download.
    """
    return ModelConfig(backbone="efficientnet_b0", pretrained=False, channels_last=False)


def fake_predictions(
    num_samples: int = 60, num_classes: int = 3, seed: int = 0, accuracy: float = 0.8
):
    """Generate targets, predictions and probabilities with a known accuracy.

    Args:
        num_samples: Number of samples.
        num_classes: Size of the class vocabulary.
        seed: RNG seed.
        accuracy: Approximate fraction of correct predictions.

    Returns:
        A ``(targets, predictions, probabilities)`` triple.
    """
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, num_classes, num_samples)
    predictions = targets.copy()
    flip = rng.random(num_samples) > accuracy
    predictions[flip] = (predictions[flip] + 1) % num_classes

    probabilities = rng.random((num_samples, num_classes)) * 0.2
    probabilities[np.arange(num_samples), predictions] += 1.0
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    return targets, predictions, probabilities


def logits_for(num_samples: int, num_classes: int, seed: int = 0) -> torch.Tensor:
    """Return reproducible random logits.

    Args:
        num_samples: Batch size.
        num_classes: Number of classes.
        seed: RNG seed.

    Returns:
        A ``(num_samples, num_classes)`` tensor.
    """
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(num_samples, num_classes, generator=generator)
