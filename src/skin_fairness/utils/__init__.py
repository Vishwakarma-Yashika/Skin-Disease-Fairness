"""Cross-cutting utilities: reproducibility, paths, logging, devices, tracking.

Every module here is dependency-light and free of project-specific logic, so it
can be imported by data preparation scripts, notebooks and the training engine
alike without creating import cycles.
"""

from __future__ import annotations

from skin_fairness.utils.device import (
    DeviceInfo,
    empty_cache,
    get_device_info,
    memory_summary,
    resolve_amp_dtype,
    resolve_device,
)
from skin_fairness.utils.logging import (
    get_logger,
    log_key_values,
    log_section,
    setup_logging,
    teardown_logging,
)
from skin_fairness.utils.paths import (
    PathResolver,
    RunPaths,
    describe_environment,
    is_colab,
    is_kaggle,
)
from skin_fairness.utils.seed import (
    RngState,
    capture_rng_state,
    derive_seed,
    enable_determinism,
    make_generator,
    restore_rng_state,
    seed_everything,
    seed_worker,
)
from skin_fairness.utils.wandb_logger import WandbLogger

__all__ = [
    # Reproducibility
    "seed_everything",
    "enable_determinism",
    "seed_worker",
    "make_generator",
    "derive_seed",
    "capture_rng_state",
    "restore_rng_state",
    "RngState",
    # Paths
    "PathResolver",
    "RunPaths",
    "is_colab",
    "is_kaggle",
    "describe_environment",
    # Logging
    "setup_logging",
    "teardown_logging",
    "get_logger",
    "log_section",
    "log_key_values",
    # Devices
    "resolve_device",
    "get_device_info",
    "resolve_amp_dtype",
    "memory_summary",
    "empty_cache",
    "DeviceInfo",
    # Tracking
    "WandbLogger",
]
