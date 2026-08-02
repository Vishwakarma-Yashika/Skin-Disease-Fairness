"""Checkpoint writing, selection and resumption.

A checkpoint here is a complete description of the training state, not just the
weights: optimizer, scheduler, gradient scaler, EMA shadow, epoch, global step,
the monitored-metric history, the Weights & Biases run id, and the RNG state of
Python, NumPy and Torch.

The RNG state is what makes ``resume`` mean *resume* rather than *restart from
these weights*. Without it a run interrupted at epoch 12 continues with a
different augmentation and sampling trajectory, and the result is no longer the
one the configuration describes - which matters here because a Colab runtime
disconnect is routine, not exceptional.

Writes are atomic: the payload goes to a temporary file that is then renamed.
A checkpoint half-written when a runtime is reclaimed would otherwise be
indistinguishable from a complete one, and would fail on load hours later.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from skin_fairness.config.schema import CheckpointConfig
from skin_fairness.enums import MonitorMode, ResumeMode
from skin_fairness.exceptions import CheckpointError
from skin_fairness.models.model import unwrap_model
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.seed import capture_rng_state, restore_rng_state

__all__ = ["TrainingState", "CheckpointManager"]

_LOGGER = get_logger(__name__)

#: Format version, so a future change can be detected rather than misread.
CHECKPOINT_FORMAT = 1


@dataclass
class TrainingState:
    """Mutable training progress carried across epochs and checkpoints.

    Attributes:
        epoch: Epochs completed.
        global_step: Optimizer steps taken.
        best_metric: Best value of the monitored metric so far.
        best_epoch: Epoch that produced :attr:`best_metric`.
        epochs_without_improvement: Validation rounds since the last improvement.
        history: One record per epoch.
        wandb_run_id: Identifier of the tracking run, so a resumed run reattaches
            to it instead of creating a second, disconnected one.
    """

    epoch: int = 0
    global_step: int = 0
    best_metric: Optional[float] = None
    best_epoch: Optional[int] = None
    epochs_without_improvement: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)
    wandb_run_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the progress for a checkpoint.

        Returns:
            A plain dictionary.
        """
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
            "history": list(self.history),
            "wandb_run_id": self.wandb_run_id,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "TrainingState":
        """Restore progress from a checkpoint.

        Args:
            payload: Previously serialised progress.

        Returns:
            The restored state.
        """
        return cls(
            epoch=int(payload.get("epoch", 0)),
            global_step=int(payload.get("global_step", 0)),
            best_metric=payload.get("best_metric"),
            best_epoch=payload.get("best_epoch"),
            epochs_without_improvement=int(payload.get("epochs_without_improvement", 0)),
            history=list(payload.get("history", [])),
            wandb_run_id=payload.get("wandb_run_id"),
        )


class CheckpointManager:
    """Writes, prunes and restores training checkpoints.

    Example:
        >>> manager = CheckpointManager(config.training.checkpoint, paths.checkpoints)
        >>> manager.save(state, model, optimizer, ...)          # doctest: +SKIP
        >>> resumed = manager.resume(model, optimizer, ...)     # doctest: +SKIP
    """

    def __init__(self, config: CheckpointConfig, directory: Path) -> None:
        """Bind the manager to a checkpoint directory.

        Args:
            config: Checkpoint policy.
            directory: Directory receiving the checkpoints.
        """
        self.config = config
        self.directory = Path(directory)
        self._tracked: List[Tuple[float, Path]] = []

    # -- Paths --------------------------------------------------------------

    @property
    def last_path(self) -> Path:
        """Return the rolling most-recent checkpoint path.

        Returns:
            ``<directory>/last.ckpt`` - the file automatic resumption reads.
        """
        return self.directory / "last.ckpt"

    @property
    def best_path(self) -> Path:
        """Return the best-checkpoint path.

        Returns:
            ``<directory>/best.ckpt``.
        """
        return self.directory / "best.ckpt"

    def _format_name(self, epoch: int, step: int, value: float) -> str:
        """Render a top-k checkpoint filename from the configured template.

        Args:
            epoch: Epoch number.
            step: Global step.
            value: Monitored metric value.

        Returns:
            A filesystem-safe filename.
        """
        monitor = self.config.monitor.replace("/", "_")
        try:
            return self.config.filename_template.format(
                epoch=epoch, step=step, monitor=monitor, value=value
            )
        except (KeyError, ValueError) as error:
            _LOGGER.warning(
                "training.checkpoint.filename_template is invalid (%s); using a default name",
                error,
            )
            return f"epoch{epoch:03d}-{monitor}{value:.4f}.ckpt"

    # -- Writing ------------------------------------------------------------

    def _is_better(self, value: float, reference: Optional[float]) -> bool:
        """Report whether a metric value improves on the reference.

        Args:
            value: Candidate value.
            reference: Best value so far, or ``None``.

        Returns:
            ``True`` when the candidate is an improvement in the configured
            direction. A non-finite candidate never wins, so a diverged epoch
            producing ``NaN`` cannot become the selected checkpoint.
        """
        if not torch.isfinite(torch.tensor(float(value))):
            return False
        if reference is None:
            return True
        if self.config.mode is MonitorMode.MAX:
            return value > reference
        return value < reference

    def _atomic_write(self, payload: Dict[str, Any], path: Path) -> None:
        """Write a checkpoint atomically.

        Args:
            payload: The checkpoint contents.
            path: Destination file.

        Raises:
            CheckpointError: If the file cannot be written.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        except OSError as error:
            temporary.unlink(missing_ok=True)
            raise CheckpointError(f"could not write checkpoint {path}: {error}") from error

    def _build_payload(
        self,
        state: TrainingState,
        model: nn.Module,
        *,
        optimizer: Optional[Optimizer],
        scheduler_state: Optional[Dict[str, Any]],
        scaler: Optional[Any],
        ema: Optional[nn.Module],
        metric: Optional[float],
        config_snapshot: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Assemble the complete checkpoint payload.

        Args:
            state: Current training progress.
            model: The live model.
            optimizer: Optimizer whose state to embed.
            scheduler_state: Scheduler state to embed.
            scaler: Gradient scaler whose state to embed.
            ema: EMA wrapper whose averaged weights to embed.
            metric: The monitored metric for this epoch.
            config_snapshot: The resolved configuration.

        Returns:
            The payload, containing everything needed to continue the run - not
            merely to reload the weights.
        """
        payload: Dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "state": state.to_dict(),
            "model": unwrap_model(model).state_dict(),
            "metric": metric,
            "monitor": self.config.monitor,
            "mode": self.config.mode.value,
        }
        if config_snapshot is not None:
            payload["config"] = config_snapshot
        if ema is not None:
            payload["ema"] = unwrap_model(ema).state_dict()
        if self.config.save_optimizer_state:
            if optimizer is not None:
                payload["optimizer"] = optimizer.state_dict()
            if scheduler_state is not None:
                payload["scheduler"] = scheduler_state
            if scaler is not None:
                payload["scaler"] = scaler.state_dict()
        if self.config.save_rng_state:
            payload["rng"] = capture_rng_state().to_dict()
        return payload

    def save(
        self,
        state: TrainingState,
        model: nn.Module,
        *,
        optimizer: Optional[Optimizer] = None,
        scheduler_state: Optional[Dict[str, Any]] = None,
        scaler: Optional[Any] = None,
        ema: Optional[nn.Module] = None,
        metric: Optional[float] = None,
        config_snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Path]:
        """Write the checkpoints this epoch calls for.

        Args:
            state: Current training progress.
            model: The live model.
            optimizer: Optimizer, saved when the policy asks for it.
            scheduler_state: Scheduler state.
            scaler: Gradient scaler.
            ema: EMA wrapper, whose averaged weights are saved alongside.
            metric: The monitored metric for this epoch.
            config_snapshot: The resolved configuration, embedded so a checkpoint
                is self-describing.

        Returns:
            A mapping of what was written, keyed by ``last``, ``best`` and
            ``topk``.
        """
        if not self.config.enabled:
            return {}

        payload = self._build_payload(
            state,
            model,
            optimizer=optimizer,
            scheduler_state=scheduler_state,
            scaler=scaler,
            ema=ema,
            metric=metric,
            config_snapshot=config_snapshot,
        )
        written: Dict[str, Path] = {}

        if self.config.save_last:
            self._atomic_write(payload, self.last_path)
            written["last"] = self.last_path

        if metric is not None and self._is_better(metric, state.best_metric):
            self._atomic_write(payload, self.best_path)
            written["best"] = self.best_path
            _LOGGER.info(
                "New best %s=%.5f at epoch %d -> %s",
                self.config.monitor,
                metric,
                state.epoch,
                self.best_path.name,
            )

        if metric is not None and self.config.save_top_k != 0:
            path = self.directory / self._format_name(state.epoch, state.global_step, metric)
            self._atomic_write(payload, path)
            written["topk"] = path
            self._tracked.append((float(metric), path))
            self._prune()

        if (
            self.config.save_every_n_epochs
            and state.epoch % self.config.save_every_n_epochs == 0
            and "topk" not in written
        ):
            path = self.directory / f"epoch{state.epoch:03d}.ckpt"
            self._atomic_write(payload, path)
            written["periodic"] = path

        return written

    def _prune(self) -> None:
        """Delete checkpoints that fall outside the retention policy."""
        keep = self.config.save_top_k
        if keep < 0:
            return
        reverse = self.config.mode is MonitorMode.MAX
        self._tracked.sort(key=lambda item: item[0], reverse=reverse)
        for _, path in self._tracked[keep:]:
            try:
                path.unlink(missing_ok=True)
            except OSError as error:  # pragma: no cover - defensive
                _LOGGER.warning("Could not remove old checkpoint %s: %s", path, error)
        self._tracked = self._tracked[:keep]

    # -- Reading ------------------------------------------------------------

    def resolve_resume_path(self) -> Optional[Path]:
        """Decide which checkpoint to resume from.

        Returns:
            The checkpoint path, or ``None`` to start from scratch.

        Raises:
            CheckpointError: If an explicit path is configured but absent. A
                missing explicit path is silently ignorable only at the cost of
                starting a fresh run the operator believed was a continuation.
        """
        if self.config.resume_mode is ResumeMode.NONE:
            return None
        if self.config.resume_mode is ResumeMode.PATH:
            path = Path(self.config.resume_path or "")
            if not path.is_file():
                raise CheckpointError(
                    f"training.checkpoint.resume_path={path} does not exist. Correct it, or set "
                    "resume_mode to 'auto' to continue from last.ckpt when one exists."
                )
            return path
        if self.last_path.is_file():
            return self.last_path
        _LOGGER.info("No %s found; starting from scratch", self.last_path.name)
        return None

    @staticmethod
    def load(path: Path, map_location: str = "cpu") -> Dict[str, Any]:
        """Read a checkpoint from disk.

        Args:
            path: Checkpoint file.
            map_location: Device to map tensors to.

        Returns:
            The checkpoint payload.

        Raises:
            CheckpointError: If the file is missing or unreadable.
        """
        if not Path(path).is_file():
            raise CheckpointError(f"checkpoint not found: {path}")
        try:
            payload = torch.load(path, map_location=map_location, weights_only=False)
        except Exception as error:  # noqa: BLE001 - torch raises a variety of types
            raise CheckpointError(f"could not read checkpoint {path}: {error}") from error
        if not isinstance(payload, dict) or "model" not in payload:
            raise CheckpointError(f"{path} is not a checkpoint written by this project")
        return payload

    def restore(
        self,
        payload: Dict[str, Any],
        model: nn.Module,
        *,
        optimizer: Optional[Optimizer] = None,
        scaler: Optional[Any] = None,
        ema: Optional[nn.Module] = None,
        strict: Optional[bool] = None,
    ) -> Tuple[TrainingState, Optional[Dict[str, Any]]]:
        """Restore training state from a checkpoint payload.

        Args:
            payload: A checkpoint read by :meth:`load`.
            model: The model to load weights into.
            optimizer: Optimizer to restore, when present in the payload.
            scaler: Gradient scaler to restore.
            ema: EMA wrapper to restore.
            strict: Override for ``config.strict_load``.

        Returns:
            A ``(state, scheduler_state)`` pair. The scheduler state is returned
            rather than applied because the scheduler is built after the
            optimizer and may not exist yet.

        Raises:
            CheckpointError: If the weights do not fit the model.
        """
        exact = self.config.strict_load if strict is None else strict
        try:
            unwrap_model(model).load_state_dict(payload["model"], strict=exact)
        except RuntimeError as error:
            raise CheckpointError(
                f"checkpoint weights do not fit the configured model: {error}. The checkpoint was "
                "probably written with a different model.backbone or label scheme."
            ) from error

        if ema is not None and "ema" in payload:
            try:
                unwrap_model(ema).load_state_dict(payload["ema"], strict=exact)
            except RuntimeError as error:  # pragma: no cover - defensive
                _LOGGER.warning("Could not restore EMA weights: %s", error)

        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        if scaler is not None and "scaler" in payload:
            scaler.load_state_dict(payload["scaler"])

        if "rng" in payload:
            restore_rng_state(payload["rng"])
            _LOGGER.info("Restored RNG state; the run continues its original trajectory")
        else:
            _LOGGER.warning(
                "The checkpoint carries no RNG state, so augmentation and sampling will follow a "
                "new trajectory. The resumed run is statistically comparable but not identical."
            )

        state = TrainingState.from_dict(payload.get("state", {}))
        _LOGGER.info(
            "Resumed at epoch %d (global step %d, best %s=%s)",
            state.epoch,
            state.global_step,
            self.config.monitor,
            f"{state.best_metric:.5f}" if state.best_metric is not None else "n/a",
        )
        return state, payload.get("scheduler")

    def copy_best_to(self, destination: Path) -> Optional[Path]:
        """Copy the best checkpoint elsewhere, for archiving.

        Args:
            destination: Target path.

        Returns:
            The path written, or ``None`` when no best checkpoint exists.
        """
        if not self.best_path.is_file():
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.best_path, destination)
        return destination
