"""Fairness in deep learning-based skin disease classification across skin tones.

This package implements a complete, reproducible pipeline for training and
auditing dermatological image classifiers with explicit measurement of
performance disparities across Fitzpatrick skin tones.

Primary entry point:
    :func:`skin_fairness.config.load_config` builds a fully validated
    :class:`~skin_fairness.config.schema.ExperimentConfig` from YAML. Every other
    component of the project is driven by that object.

Example:
    >>> from skin_fairness import load_config                  # doctest: +SKIP
    >>> config = load_config("configs/experiment/baseline_resnet50_three_class.yaml")
    >>> config.num_classes, config.group_names                 # doctest: +SKIP
    (3, ('light', 'medium', 'dark'))
"""

from __future__ import annotations

from skin_fairness._version import VERSION_INFO, __version__
from skin_fairness.config import (
    ExperimentConfig,
    config_to_dict,
    load_config,
    load_config_dict,
    save_config,
)
from skin_fairness.enums import (
    FairnessMetric,
    LabelScheme,
    MitigationMethod,
    SkinToneGranularity,
)
from skin_fairness.exceptions import (
    CheckpointError,
    ConfigError,
    DependencyError,
    PathResolutionError,
    SkinFairnessError,
)

__all__ = [
    "__version__",
    "VERSION_INFO",
    "ExperimentConfig",
    "load_config",
    "load_config_dict",
    "config_to_dict",
    "save_config",
    "LabelScheme",
    "SkinToneGranularity",
    "MitigationMethod",
    "FairnessMetric",
    "SkinFairnessError",
    "ConfigError",
    "PathResolutionError",
    "DependencyError",
    "CheckpointError",
]
