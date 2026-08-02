"""Typed, composable YAML configuration for every experiment.

The public surface is deliberately small:

* :func:`load_config` - the one supported way to build an experiment
  configuration.
* :func:`config_to_dict` and :func:`save_config` - serialisation for run
  directories and experiment tracking.
* The dataclasses in :mod:`skin_fairness.config.schema` - imported for type
  annotations throughout the codebase.
"""

from __future__ import annotations

from skin_fairness.config.loader import (
    apply_overrides,
    build_dataclass,
    compose_config_dict,
    config_to_dict,
    deep_merge,
    find_configs_root,
    flatten_config,
    load_config,
    load_config_dict,
    resolve_interpolations,
    save_config,
)
from skin_fairness.config.schema import (
    AmpConfig,
    AugmentationConfig,
    CalibrationConfig,
    CheckpointConfig,
    DataConfig,
    DataLoaderConfig,
    DatasetSpec,
    EarlyStoppingConfig,
    EmaConfig,
    EvaluationConfig,
    ExperimentConfig,
    FairnessConfig,
    LabelConfig,
    LoggingConfig,
    LossConfig,
    MitigationConfig,
    ModelConfig,
    OptimizerConfig,
    PathsConfig,
    SamplerConfig,
    SchedulerConfig,
    SensitiveAttributeConfig,
    SplitConfig,
    TrainingConfig,
    TransformConfig,
    WandbConfig,
)

__all__ = [
    # Loading
    "load_config",
    "load_config_dict",
    "compose_config_dict",
    "build_dataclass",
    "deep_merge",
    "apply_overrides",
    "resolve_interpolations",
    "find_configs_root",
    # Serialisation
    "config_to_dict",
    "flatten_config",
    "save_config",
    # Schema
    "ExperimentConfig",
    "PathsConfig",
    "DataConfig",
    "DatasetSpec",
    "LabelConfig",
    "SensitiveAttributeConfig",
    "SplitConfig",
    "TransformConfig",
    "AugmentationConfig",
    "SamplerConfig",
    "DataLoaderConfig",
    "ModelConfig",
    "EmaConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    "LossConfig",
    "TrainingConfig",
    "AmpConfig",
    "EarlyStoppingConfig",
    "CheckpointConfig",
    "FairnessConfig",
    "MitigationConfig",
    "EvaluationConfig",
    "CalibrationConfig",
    "WandbConfig",
    "LoggingConfig",
]
