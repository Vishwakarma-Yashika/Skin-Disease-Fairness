"""Fixtures for the fairness tests.

The central helper here is :func:`predictions_factory`, which synthesises a
prediction table with a *known* disparity: per-group accuracy is dialled in by
the caller, so a test can assert that the framework recovers the disparity it
was given rather than merely that it produces a number.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import pytest

from skin_fairness.config import ExperimentConfig, build_dataclass
from skin_fairness.fairness.groups import GroupingScheme

CLASS_NAMES = ("benign", "malignant", "non-neoplastic")


def make_predictions(
    accuracy_by_tone: Mapping[int, float],
    *,
    per_tone: int = 120,
    seed: int = 0,
    num_classes: int = 3,
    confidence: float = 0.8,
    class_names: Sequence[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Build a prediction table whose per-group accuracy is known in advance.

    Args:
        accuracy_by_tone: Target accuracy for each Fitzpatrick type.  A tone
            mapped to ``0.6`` will be right on close to 60% of its rows.
        per_tone: Rows generated per tone.
        seed: Seed for the generator.
        num_classes: Size of the class vocabulary.
        confidence: Probability mass placed on the predicted class.
        class_names: Class vocabulary.

    Returns:
        A frame carrying the columns the evaluator consumes: ``target``,
        ``prediction``, ``skin_tone`` and one ``prob_<class>`` column per class.
    """
    rng = np.random.default_rng(seed)
    tones: List[int] = []
    targets: List[int] = []
    predictions: List[int] = []

    for tone, accuracy in accuracy_by_tone.items():
        for _ in range(per_tone):
            target = int(rng.integers(0, num_classes))
            if rng.random() < accuracy:
                prediction = target
            else:
                prediction = int((target + rng.integers(1, num_classes)) % num_classes)
            tones.append(int(tone))
            targets.append(target)
            predictions.append(prediction)

    size = len(tones)
    probabilities = np.full((size, num_classes), (1.0 - confidence) / (num_classes - 1))
    probabilities[np.arange(size), predictions] = confidence

    names = list(class_names)[:num_classes]
    frame = pd.DataFrame(
        {
            "image_id": [f"img{index:05d}" for index in range(size)],
            "split": "test",
            "target": targets,
            "target_name": [names[value] for value in targets],
            "prediction": predictions,
            "prediction_name": [names[value] for value in predictions],
            "correct": np.asarray(targets) == np.asarray(predictions),
            "skin_tone": tones,
        }
    )
    for index, name in enumerate(names):
        frame[f"prob_{name}"] = probabilities[:, index]
    return frame


@pytest.fixture
def predictions_factory() -> Callable[..., pd.DataFrame]:
    """Return the prediction-table builder.

    Returns:
        :func:`make_predictions`.
    """
    return make_predictions


@pytest.fixture
def predictions(predictions_factory: Callable[..., pd.DataFrame]) -> pd.DataFrame:
    """Return predictions with accuracy falling monotonically from type I to VI.

    Returns:
        A frame covering all six Fitzpatrick types.
    """
    return predictions_factory({1: 0.92, 2: 0.90, 3: 0.82, 4: 0.74, 5: 0.64, 6: 0.52}, per_tone=150)


@pytest.fixture
def fairness_config_factory(tmp_path) -> Callable[..., ExperimentConfig]:
    """Return a builder for experiment configurations used by fairness tests.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        A callable accepting overrides for the ``fairness`` and
        ``sensitive_attribute`` sections.
    """

    def _build(
        fairness: Optional[Dict[str, Any]] = None,
        sensitive: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> ExperimentConfig:
        tree: Dict[str, Any] = {
            "name": "fairness_test",
            "seed": 11,
            "paths": {
                "project_root": str(tmp_path),
                "mount_drive": False,
                "use_drive_for_data": False,
                "use_drive_for_outputs": False,
            },
            "data": {
                "dataset": {
                    "name": "fitzpatrick17k",
                    "root": "fitzpatrick17k",
                    "metadata_file": "meta.csv",
                    "image_dir": "images",
                    "image_column": "md5hash",
                },
                "split": {"strategy": "stratified"},
                "reports": {"figure_dpi": 72},
            },
            "fairness": {"bootstrap_samples": 0, **(fairness or {})},
            "wandb": {"enabled": False},
            "logging": {"log_to_file": False},
        }
        if sensitive:
            tree["data"]["sensitive_attribute"] = sensitive
        tree.update(extra)
        return build_dataclass(ExperimentConfig, tree)

    return _build


@pytest.fixture
def fairness_config(fairness_config_factory: Callable[..., ExperimentConfig]) -> ExperimentConfig:
    """Return a configuration with the bootstrap disabled for speed.

    Returns:
        The configuration.
    """
    return fairness_config_factory()


@pytest.fixture
def toy_scheme() -> GroupingScheme:
    """Return a two-group scheme for testing metric primitives directly.

    Returns:
        A scheme mapping tones 1-3 to ``light`` and 4-6 to ``dark``.
    """
    return GroupingScheme(
        key="toy",
        label="Toy grouping",
        group_names=("light", "dark"),
        mapping={1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1},
        display_names=("Light", "Dark"),
    )
