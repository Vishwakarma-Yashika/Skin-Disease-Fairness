"""Learning-rate schedules, with warm-up applied uniformly.

``CosineAnnealingLR`` is the project default. Every schedule is wrapped in the
same linear warm-up so that the first epochs are comparable across schedules,
and so a randomly initialised head does not send a large gradient through an
otherwise well-conditioned backbone on step one.

Two details matter for correctness and are handled here rather than by the
caller:

* **Per-group base rates are preserved.** Warm-up is expressed as a multiplier on
  whatever rate each parameter group was given, so the backbone/head split
  established by :mod:`skin_fairness.training.optimizer` survives it. A warm-up
  that reset every group to one rate would silently discard that split.
* **Stepping cadence is explicit.** A schedule is either per-epoch or per-step,
  and :class:`SchedulerBundle` refuses to be stepped on the wrong cadence rather
  than quietly advancing the wrong number of times.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, cast

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from skin_fairness.config.schema import SchedulerConfig
from skin_fairness.enums import ScheduleInterval, SchedulerName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = ["SchedulerError", "SchedulerBundle", "build_scheduler"]

_LOGGER = get_logger(__name__)


class SchedulerError(SkinFairnessError):
    """Raised when a learning-rate schedule cannot be constructed or stepped."""


@dataclass
class SchedulerBundle:
    """A schedule together with the cadence it must be stepped on.

    Attributes:
        scheduler: The wrapped PyTorch scheduler, or ``None`` for a constant
            rate with no warm-up.
        interval: Whether the schedule advances per epoch or per optimizer step.
        monitors_metric: Whether stepping requires a validation metric, which is
            true only for the plateau schedule.
        name: Schedule name, for logging.
    """

    scheduler: Optional[LRScheduler]
    interval: ScheduleInterval
    monitors_metric: bool
    name: str

    def step(
        self,
        interval: ScheduleInterval,
        metric: Optional[float] = None,
    ) -> None:
        """Advance the schedule if the cadence matches.

        Args:
            interval: The cadence of the call site - epoch boundary or optimizer
                step.
            metric: The monitored validation metric, required by the plateau
                schedule.

        Raises:
            SchedulerError: If the plateau schedule is stepped without a metric.
                Stepping it with a placeholder would silently decay the learning
                rate on a schedule unrelated to the model's progress.
        """
        if self.scheduler is None or interval is not self.interval:
            return
        if self.monitors_metric:
            if metric is None:
                raise SchedulerError(
                    f"the {self.name!r} schedule reacts to a validation metric but none was "
                    "supplied; check scheduler.monitor names a metric the evaluator produces"
                )
            plateau = cast(Any, self.scheduler)
            plateau.step(metric)
        else:
            self.scheduler.step()

    def last_lr(self, optimizer: Optimizer) -> List[float]:
        """Return the current learning rate of every parameter group.

        Args:
            optimizer: The optimizer being scheduled.

        Returns:
            One rate per group, read from the optimizer so the value logged is
            the one actually in use.
        """
        return [float(group["lr"]) for group in optimizer.param_groups]

    def state_dict(self) -> Optional[Dict[str, Any]]:
        """Return the schedule state for checkpointing.

        Returns:
            The wrapped scheduler's state, or ``None`` when there is no schedule.
        """
        return None if self.scheduler is None else self.scheduler.state_dict()

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        """Restore the schedule state from a checkpoint.

        Args:
            state: Previously saved state, or ``None``.
        """
        if self.scheduler is not None and state is not None:
            self.scheduler.load_state_dict(state)


def _steps_for(config: SchedulerConfig, epochs: int, steps_per_epoch: int) -> int:
    """Return the schedule length in its own units.

    Args:
        config: Schedule configuration.
        epochs: Total training epochs.
        steps_per_epoch: Optimizer steps per epoch.

    Returns:
        Total epochs for a per-epoch schedule, total optimizer steps otherwise.
    """
    if config.interval is ScheduleInterval.EPOCH:
        return max(epochs, 1)
    return max(epochs * max(steps_per_epoch, 1), 1)


def _warmup_length(config: SchedulerConfig, steps_per_epoch: int) -> int:
    """Return the warm-up length in schedule units.

    Args:
        config: Schedule configuration.
        steps_per_epoch: Optimizer steps per epoch.

    Returns:
        The number of warm-up epochs or steps.
    """
    if config.warmup_epochs <= 0:
        return 0
    if config.interval is ScheduleInterval.EPOCH:
        return config.warmup_epochs
    return config.warmup_epochs * max(steps_per_epoch, 1)


def _build_core(
    optimizer: Optimizer,
    config: SchedulerConfig,
    total: int,
    warmup: int,
) -> Optional[LRScheduler]:
    """Build the schedule that follows the warm-up.

    Args:
        optimizer: The optimizer to schedule.
        config: Schedule configuration.
        total: Total schedule length.
        warmup: Warm-up length, subtracted from the cosine horizon so the rate
            reaches its floor exactly at the end of training.

    Returns:
        The constructed scheduler, or ``None`` for a constant rate.

    Raises:
        SchedulerError: If the schedule name is unsupported.
    """
    remaining = max(total - warmup, 1)

    if config.name is SchedulerName.CONSTANT:
        return None
    if config.name is SchedulerName.COSINE:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=remaining, eta_min=config.min_lr
        )
    if config.name is SchedulerName.STEP:
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.step_size, gamma=config.gamma
        )
    if config.name is SchedulerName.MULTISTEP:
        milestones = [max(item - warmup, 1) for item in config.milestones]
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=config.gamma
        )
    if config.name is SchedulerName.EXPONENTIAL:
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config.gamma)
    if config.name is SchedulerName.PLATEAU:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config.factor,
            patience=config.patience,
            min_lr=config.min_lr,
        )
    if config.name is SchedulerName.ONECYCLE:
        peak = (
            config.max_lr
            if config.max_lr is not None
            else max(float(group["lr"]) for group in optimizer.param_groups)
        )
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=peak,
            total_steps=max(total, 1),
            pct_start=config.pct_start,
        )
    raise SchedulerError(f"unsupported scheduler {config.name!r}")  # pragma: no cover


def build_scheduler(
    optimizer: Optimizer,
    config: SchedulerConfig,
    *,
    epochs: int,
    steps_per_epoch: int,
) -> SchedulerBundle:
    """Construct the configured schedule, including warm-up.

    Args:
        optimizer: The optimizer to schedule.
        config: Schedule configuration.
        epochs: Total training epochs.
        steps_per_epoch: Optimizer steps per epoch, used to convert an epoch
            warm-up into steps for a per-step schedule.

    Returns:
        The schedule together with the cadence it must be stepped on.

    Raises:
        SchedulerError: If the schedule cannot be constructed.

    Note:
        The plateau schedule reacts to a metric and cannot be composed with a
        multiplicative warm-up, so it is built without one and the omission is
        logged rather than silently ignored. ``OneCycleLR`` contains its own
        warm-up for the same reason.
    """
    total = _steps_for(config, epochs, steps_per_epoch)
    warmup = _warmup_length(config, steps_per_epoch)

    if config.name is SchedulerName.PLATEAU:
        if warmup:
            _LOGGER.warning(
                "scheduler.warmup_epochs=%d is ignored by the plateau schedule, which reacts to "
                "a validation metric rather than following a fixed curve",
                config.warmup_epochs,
            )
        core = _build_core(optimizer, config, total, 0)
        return SchedulerBundle(core, config.interval, True, config.name.value)

    if config.name is SchedulerName.ONECYCLE:
        if warmup:
            _LOGGER.info(
                "scheduler.warmup_epochs is ignored by the onecycle schedule, which warms up "
                "internally via pct_start=%.2f",
                config.pct_start,
            )
        core = _build_core(optimizer, config, total, 0)
        return SchedulerBundle(core, config.interval, False, config.name.value)

    core = _build_core(optimizer, config, total, warmup)

    if warmup > 0:
        # A multiplicative warm-up preserves each group's own base rate, so the
        # backbone/head split survives it.
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=config.warmup_start_factor,
            end_factor=1.0,
            total_iters=warmup,
        )
        if core is None:
            scheduler: Optional[LRScheduler] = warmup_scheduler
        else:
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_scheduler, core], milestones=[warmup]
            )
    else:
        scheduler = core

    _LOGGER.info(
        "Scheduler: %s over %d %s(s) with %d warm-up %s(s) (min_lr=%g)",
        config.name.value,
        total,
        config.interval.value,
        warmup,
        config.interval.value,
        config.min_lr,
    )
    return SchedulerBundle(scheduler, config.interval, False, config.name.value)
