"""Model construction.

Every backbone is built through ``timm`` as a feature extractor and given this
project's own classification head, so the trainer sees one interface regardless
of architecture and a new backbone is a YAML change.
"""

from __future__ import annotations

from skin_fairness.models.model import (
    ClassificationHead,
    ModelEma,
    ModelError,
    ModelSummary,
    SkinDiseaseClassifier,
    available_backbones,
    build_model,
    iter_trainable,
    unwrap_model,
)

__all__ = [
    "build_model",
    "SkinDiseaseClassifier",
    "ClassificationHead",
    "ModelEma",
    "ModelSummary",
    "ModelError",
    "available_backbones",
    "unwrap_model",
    "iter_trainable",
]
