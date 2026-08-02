"""The training system: objectives, optimisation, scheduling and the loop.

The trainer is backbone-agnostic and, for this milestone, fairness-agnostic: it
applies no group-conditional objective. It does keep the skin-tone group attached
to every batch, which is the seam Milestone 6 attaches to.
"""

from __future__ import annotations

from skin_fairness.training.checkpoint import CheckpointManager, TrainingState
from skin_fairness.training.losses import (
    FocalLoss,
    LDAMLoss,
    LossError,
    build_loss,
    class_counts_from,
    compute_class_weights,
)
from skin_fairness.training.optimizer import (
    OptimizerError,
    build_optimizer,
    build_parameter_groups,
    resolve_eps,
)
from skin_fairness.training.scheduler import SchedulerBundle, SchedulerError, build_scheduler
from skin_fairness.training.trainer import EpochResult, Trainer, TrainerError

__all__ = [
    # Objectives
    "build_loss",
    "compute_class_weights",
    "class_counts_from",
    "FocalLoss",
    "LDAMLoss",
    "LossError",
    # Optimisation
    "build_optimizer",
    "build_parameter_groups",
    "resolve_eps",
    "OptimizerError",
    # Scheduling
    "build_scheduler",
    "SchedulerBundle",
    "SchedulerError",
    # Loop
    "Trainer",
    "EpochResult",
    "TrainerError",
    "CheckpointManager",
    "TrainingState",
]
