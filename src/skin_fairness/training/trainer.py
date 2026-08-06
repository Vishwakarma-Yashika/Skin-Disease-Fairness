"""The training loop.

:class:`Trainer` is deliberately backbone-agnostic: it receives an
``nn.Module``, a loss, an optimizer and a schedule, and knows nothing about which
architecture produced the logits. Adding ResNet-50, EfficientNet-B3, ConvNeXt or
ViT is therefore a YAML change - the requirement this class exists to satisfy.

It is also mitigation-agnostic: the group-conditional objective lives behind the
:class:`~skin_fairness.mitigation.base.Mitigator` interface, and this loop only
asks it for a loss. The default strategy is unmitigated empirical risk
minimisation, which is exactly the computation this loop performed before
mitigation existed - so a baseline run is unchanged, and the comparison every
mitigated arm is measured against stays honest.

Responsibilities:

* mixed-precision forward/backward with gradient scaling;
* gradient accumulation and clipping;
* per-step or per-epoch scheduling;
* EMA maintenance;
* validation, early stopping and checkpoint selection;
* metric logging to Weights & Biases and to the run log.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from skin_fairness.config.schema import ExperimentConfig
from skin_fairness.data.collate import Batch
from skin_fairness.enums import MonitorMode, ScheduleInterval, SplitName
from skin_fairness.evaluation.metrics import EvaluationResult, compute_metrics, summarise
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.mitigation.base import Mitigator
from skin_fairness.mitigation.simple import ErmMitigator
from skin_fairness.models.model import ModelEma
from skin_fairness.training.checkpoint import CheckpointManager, TrainingState
from skin_fairness.training.scheduler import SchedulerBundle
from skin_fairness.utils.device import resolve_amp_dtype
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.wandb_logger import WandbLogger

__all__ = ["TrainerError", "EpochResult", "Trainer"]

_LOGGER = get_logger(__name__)


class TrainerError(SkinFairnessError):
    """Raised when training cannot proceed."""


@dataclass(frozen=True)
class EpochResult:
    """Outcome of one training epoch.

    Attributes:
        epoch: Epoch number, one-based.
        train_loss: Mean training loss.
        learning_rate: Learning rate of the first parameter group at epoch end.
        duration_seconds: Wall-clock time.
        validation: Validation metrics, absent on epochs where validation was
            skipped.
        grad_norm: Mean pre-clipping gradient norm, a cheap early indicator of
            divergence.
    """

    epoch: int
    train_loss: float
    learning_rate: float
    duration_seconds: float
    validation: Optional[EvaluationResult] = None
    grad_norm: float = float("nan")

    def to_record(self) -> Dict[str, Any]:
        """Render the epoch as a history record.

        Returns:
            A flat mapping suitable for the history table and for W&B.
        """
        record: Dict[str, Any] = {
            "epoch": self.epoch,
            "train/loss": round(self.train_loss, 6),
            "learning_rate": self.learning_rate,
            "duration_seconds": round(self.duration_seconds, 2),
        }
        if np.isfinite(self.grad_norm):
            record["train/grad_norm"] = round(self.grad_norm, 6)
        if self.validation is not None:
            record.update(self.validation.prefixed("val"))
        return record


class Trainer:
    """Runs the training loop for one experiment.

    Example:
        >>> trainer = Trainer(config, model, loss, optimizer, scheduler, ...)
        >>> state = trainer.fit(train_loader, val_loader)       # doctest: +SKIP
        >>> result = trainer.evaluate(test_loader, SplitName.TEST)
    """

    def __init__(
        self,
        config: ExperimentConfig,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: Optimizer,
        scheduler: SchedulerBundle,
        *,
        device: torch.device,
        checkpoints: CheckpointManager,
        wandb: Optional[WandbLogger] = None,
        state: Optional[TrainingState] = None,
        ema: Optional[ModelEma] = None,
        config_snapshot: Optional[Dict[str, Any]] = None,
        mitigator: Optional[Mitigator] = None,
    ) -> None:
        """Assemble the trainer.

        Args:
            config: The validated experiment configuration.
            model: Any classifier producing ``(B, num_classes)`` logits.
            criterion: The loss function.
            optimizer: The optimizer.
            scheduler: The schedule and its stepping cadence.
            device: Device to train on.
            checkpoints: Checkpoint manager.
            wandb: Experiment tracker. Logging is a no-op when omitted.
            state: Restored progress, when resuming.
            ema: EMA wrapper, when weight averaging is enabled.
            config_snapshot: Resolved configuration embedded in checkpoints.
            mitigator: Bias-mitigation strategy. Defaults to unmitigated
                empirical risk minimisation, which reproduces the loop's
                behaviour before mitigation was introduced.
        """
        self.config = config
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoints = checkpoints
        self.wandb = wandb
        self.state = state or TrainingState()
        self.ema = ema
        self.config_snapshot = config_snapshot
        self.mitigator = mitigator or ErmMitigator(config, device=device)

        training = config.training
        self.amp_dtype = resolve_amp_dtype(
            training.amp.dtype,
            _device_info(device),
            enabled=training.amp.enabled,
        )
        self.scaler = _build_scaler(device, training.amp, self.amp_dtype)
        self.class_names = config.class_names
        self.group_names = config.group_names
        self._stop_reason: Optional[str] = None
        #: Per-epoch diagnostics from the mitigation strategy, refreshed by
        #: :meth:`train_one_epoch` and merged into the epoch record.
        self.last_mitigation_metrics: Dict[str, float] = {}

    # -- Properties ---------------------------------------------------------

    @property
    def stop_reason(self) -> Optional[str]:
        """Return why training ended, when it ended early.

        Returns:
            A human-readable reason, or ``None`` when the full schedule ran.
        """
        return self._stop_reason

    @property
    def evaluation_model(self) -> nn.Module:
        """Return the model used for validation and test.

        Returns:
            The EMA-averaged model when averaging is enabled and configured for
            evaluation, otherwise the live model.
        """
        if self.ema is not None and self.config.model.ema.evaluate_ema:
            return self.ema.module
        return self.model

    # -- Training -----------------------------------------------------------

    def _autocast(self) -> Any:
        """Return the autocast context for the configured precision.

        Returns:
            A ``torch.autocast`` context, or a null context when mixed precision
            is disabled or unavailable on this device.
        """
        if self.amp_dtype is None:
            return _NullContext()
        return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)

    def train_one_epoch(self, loader: DataLoader, epoch: int) -> Tuple[float, float]:
        """Run one training epoch.

        Args:
            loader: Training loader.
            epoch: Epoch number, one-based.

        Returns:
            A ``(mean_loss, mean_grad_norm)`` pair.

        Raises:
            TrainerError: If the loss becomes non-finite, which is reported at
                the step it happens rather than left to surface as ``NaN``
                metrics several epochs later.
        """
        self.model.train()
        accumulation = max(self.config.training.grad_accum_steps, 1)
        clip = self.config.training.grad_clip_norm
        log_every = self.config.training.log_every_n_steps

        total_loss = 0.0
        total_samples = 0
        grad_norms: List[float] = []
        mitigation_totals: Dict[str, float] = {}
        self.optimizer.zero_grad(set_to_none=True)
        self.mitigator.on_epoch_start(epoch)

        progress = _progress(loader, enabled=self.config.training.progress_bar, epoch=epoch)
        for index, batch in enumerate(progress):
            batch = _to_device(batch, self.device, self.config.model.channels_last)

            with self._autocast():
                output = self.mitigator.compute(
                    model=self.model,
                    criterion=self.criterion,
                    batch=batch,
                    epoch=epoch,
                )
            loss = output.loss

            if not torch.isfinite(loss):
                raise TrainerError(
                    f"loss became {loss.item()} at epoch {epoch}, step {self.state.global_step} "
                    f"under mitigation {self.mitigator.method.value!r}. "
                    "Lower optimizer.lr, enable training.grad_clip_norm, or switch "
                    "training.amp.dtype to bfloat16."
                )

            for key, value in output.metrics.items():
                mitigation_totals[key] = mitigation_totals.get(key, 0.0) + float(value)

            scaled = loss / accumulation
            if self.scaler is not None:
                self.scaler.scale(scaled).backward()
            else:
                scaled.backward()

            is_step = (index + 1) % accumulation == 0 or (index + 1) == len(loader)
            if is_step:
                if clip is not None:
                    if self.scaler is not None:
                        self.scaler.unscale_(self.optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                    grad_norms.append(float(norm))

                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)
                self.state.global_step += 1

                if self.ema is not None:
                    self.ema.update(self.model)
                self.scheduler.step(ScheduleInterval.STEP)

                if self.state.global_step % log_every == 0:
                    self._log_step(loss.item())

            size = int(batch.labels.shape[0])
            total_loss += float(loss.item()) * size
            total_samples += size

            if (
                self.config.training.max_steps is not None
                and self.state.global_step >= self.config.training.max_steps
            ):
                self._stop_reason = f"reached training.max_steps={self.config.training.max_steps}"
                break

        mean_loss = total_loss / max(total_samples, 1)
        mean_norm = float(np.mean(grad_norms)) if grad_norms else float("nan")

        # Averaged over steps rather than samples: these are properties of the
        # optimisation (a group weight, a penalty magnitude), not of the data.
        steps = max(index + 1, 1)
        self.last_mitigation_metrics = {
            key: value / steps for key, value in mitigation_totals.items()
        }
        return mean_loss, mean_norm

    def _log_step(self, loss: float) -> None:
        """Log a training step to the experiment tracker.

        Args:
            loss: The step's loss value.
        """
        if self.wandb is None:
            return
        self.wandb.log(
            {
                "train/step_loss": loss,
                "train/learning_rate": self.scheduler.last_lr(self.optimizer)[0],
                "epoch": self.state.epoch,
            },
            step=self.state.global_step,
        )

    # -- Evaluation ---------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        split: SplitName,
        *,
        collect_predictions: bool = False,
    ) -> Tuple[EvaluationResult, Optional[Dict[str, np.ndarray]]]:
        """Evaluate the model on one split.

        Args:
            loader: Loader for the split.
            split: Which split is being evaluated.
            collect_predictions: Also return the per-sample arrays, so they can
                be written to disk.

        Returns:
            A ``(result, predictions)`` pair. ``predictions`` is ``None`` unless
            requested, and otherwise carries targets, predictions,
            probabilities, dataset indices, skin-tone groups and raw Fitzpatrick
            types.
        """
        model = self.evaluation_model
        model.eval()

        targets: List[np.ndarray] = []
        predicted: List[np.ndarray] = []
        probabilities: List[np.ndarray] = []
        groups: List[np.ndarray] = []
        tones: List[np.ndarray] = []
        indices: List[np.ndarray] = []
        total_loss = 0.0
        total_samples = 0

        for batch in loader:
            batch = _to_device(batch, self.device, self.config.model.channels_last)
            with self._autocast():
                logits = model(batch.images)
                loss = self.criterion(logits, batch.labels)

            probability = torch.softmax(logits.float(), dim=1)
            size = int(batch.labels.shape[0])
            total_loss += float(loss.item()) * size
            total_samples += size

            targets.append(batch.labels.detach().cpu().numpy())
            predicted.append(probability.argmax(dim=1).detach().cpu().numpy())
            probabilities.append(probability.detach().cpu().numpy())
            groups.append(batch.groups.detach().cpu().numpy())
            tones.append(batch.skin_tones.detach().cpu().numpy())
            indices.append(batch.indices.detach().cpu().numpy())

        if total_samples == 0:
            raise TrainerError(f"the {split.value!r} split produced no batches")

        arrays = {
            "targets": np.concatenate(targets),
            "predictions": np.concatenate(predicted),
            "probabilities": np.concatenate(probabilities),
            "groups": np.concatenate(groups),
            "skin_tones": np.concatenate(tones),
            "indices": np.concatenate(indices),
        }
        result = compute_metrics(
            arrays["targets"],
            arrays["predictions"],
            arrays["probabilities"],
            self.class_names,
            split=split.value,
            loss=total_loss / max(total_samples, 1),
        )
        return result, (arrays if collect_predictions else None)

    # -- Fit ----------------------------------------------------------------

    def _should_validate(self, epoch: int) -> bool:
        """Report whether validation runs after this epoch.

        Args:
            epoch: Epoch number, one-based.

        Returns:
            ``True`` on the configured cadence and always on the final epoch, so
            the last epoch is never left unevaluated.
        """
        cadence = self.config.training.validate_every_n_epochs
        return epoch % cadence == 0 or epoch == self.config.training.epochs

    def _improved(self, value: float) -> bool:
        """Report whether the monitored metric improved by more than the delta.

        Args:
            value: The current metric value.

        Returns:
            ``True`` when the value beats the best so far by at least
            ``min_delta``.
        """
        stopping = self.config.training.early_stopping
        best = self.state.best_metric
        if best is None:
            return True
        if not math.isfinite(value):
            return False
        if stopping.mode is MonitorMode.MAX:
            return value > best + stopping.min_delta
        return value < best - stopping.min_delta

    def _monitored_value(self, result: Optional[EvaluationResult]) -> Optional[float]:
        """Extract the metric that drives checkpointing and early stopping.

        Args:
            result: The validation result, if validation ran.

        Returns:
            The monitored value, or ``None`` when unavailable.

        Raises:
            TrainerError: If the configured monitor names a metric the evaluator
                does not produce - which would otherwise silently disable
                checkpoint selection for the whole run.
        """
        if result is None:
            return None
        key = self.config.training.checkpoint.monitor.split("/")[-1]
        if key not in result.metrics:
            raise TrainerError(
                f"training.checkpoint.monitor={self.config.training.checkpoint.monitor!r} names "
                f"{key!r}, which is not computed. Available metrics: "
                f"{sorted(result.metrics)}"
            )
        return float(result.metrics[key])

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> TrainingState:
        """Train for the configured number of epochs.

        Args:
            train_loader: Training loader.
            val_loader: Validation loader. Without one, no checkpoint selection
                or early stopping is possible and both are skipped.

        Returns:
            The final training state.
        """
        epochs = self.config.training.epochs
        start = self.state.epoch + 1
        if start > epochs:
            _LOGGER.info("Nothing to do: %d epoch(s) already completed", self.state.epoch)
            return self.state

        if val_loader is None:
            _LOGGER.warning(
                "No validation loader: checkpoint selection and early stopping are disabled, and "
                "only the last checkpoint will be written"
            )

        _LOGGER.info(
            "Training epochs %d-%d on %s (amp=%s, effective batch %d)",
            start,
            epochs,
            self.device,
            self.amp_dtype if self.amp_dtype is not None else "off",
            self.config.effective_batch_size,
        )

        for epoch in range(start, epochs + 1):
            self.state.epoch = epoch
            began = time.perf_counter()

            train_loss, grad_norm = self.train_one_epoch(train_loader, epoch)

            validation: Optional[EvaluationResult] = None
            if val_loader is not None and self._should_validate(epoch):
                validation, _ = self.evaluate(val_loader, SplitName.VAL)

            monitored = self._monitored_value(validation)
            self.scheduler.step(ScheduleInterval.EPOCH, monitored)

            result = EpochResult(
                epoch=epoch,
                train_loss=train_loss,
                learning_rate=self.scheduler.last_lr(self.optimizer)[0],
                duration_seconds=time.perf_counter() - began,
                validation=validation,
                grad_norm=grad_norm,
            )
            record = result.to_record()
            record.update(self.last_mitigation_metrics)
            self.state.history.append(record)

            _LOGGER.info(
                "epoch %d/%d  train_loss=%.4f  lr=%.2e  %s  (%.1fs)",
                epoch,
                epochs,
                train_loss,
                result.learning_rate,
                summarise(validation) if validation is not None else "no validation",
                result.duration_seconds,
            )
            if self.wandb is not None:
                self.wandb.log(record, step=self.state.global_step)

            improved = monitored is not None and self._improved(monitored)
            self.checkpoints.save(
                self.state,
                self.model,
                optimizer=self.optimizer,
                scheduler_state=self.scheduler.state_dict(),
                scaler=self.scaler,
                ema=self.ema,
                metric=monitored,
                config_snapshot=self.config_snapshot,
            )
            if improved and monitored is not None:
                self.state.best_metric = monitored
                self.state.best_epoch = epoch
                self.state.epochs_without_improvement = 0
            elif monitored is not None:
                self.state.epochs_without_improvement += 1

            if self._should_stop_early(monitored):
                break
            if self._stop_reason is not None:
                _LOGGER.info("Stopping: %s", self._stop_reason)
                break

            if (
                self.config.training.empty_cache_every_n_epochs
                and epoch % self.config.training.empty_cache_every_n_epochs == 0
            ):
                from skin_fairness.utils.device import empty_cache

                empty_cache(self.device)

        _LOGGER.info(
            "Training finished after %d epoch(s); best %s=%s at epoch %s",
            self.state.epoch,
            self.config.training.checkpoint.monitor,
            f"{self.state.best_metric:.5f}" if self.state.best_metric is not None else "n/a",
            self.state.best_epoch if self.state.best_epoch is not None else "n/a",
        )
        return self.state

    def _should_stop_early(self, monitored: Optional[float]) -> bool:
        """Decide whether early stopping triggers.

        Args:
            monitored: The monitored metric for this epoch, if any.

        Returns:
            ``True`` when patience is exhausted and any configured baseline has
            been reached.
        """
        stopping = self.config.training.early_stopping
        if not stopping.enabled or monitored is None:
            return False

        if stopping.baseline is not None:
            reached = (
                monitored >= stopping.baseline
                if stopping.mode is MonitorMode.MAX
                else monitored <= stopping.baseline
            )
            if not reached:
                return False

        if self.state.epochs_without_improvement >= stopping.patience:
            self._stop_reason = (
                f"early stopping: {stopping.monitor} did not improve by {stopping.min_delta} "
                f"for {stopping.patience} validation round(s)"
            )
            _LOGGER.info("Stopping: %s", self._stop_reason)
            return True
        return False

    def load_best(self) -> bool:
        """Reload the best checkpoint into the model.

        Returns:
            ``True`` when the best checkpoint was loaded, ``False`` when none
            exists and the current weights are kept.

        Note:
            Called before the final test evaluation so that the reported test
            metrics belong to the selected model rather than to whatever the last
            epoch happened to produce.
        """
        if not self.checkpoints.best_path.is_file():
            _LOGGER.warning(
                "No best checkpoint to load; evaluating the final-epoch weights instead"
            )
            return False
        payload = CheckpointManager.load(self.checkpoints.best_path, map_location=str(self.device))
        self.checkpoints.restore(payload, self.model, ema=self.ema)
        _LOGGER.info(
            "Loaded the best checkpoint (epoch %s) for final evaluation",
            payload.get("state", {}).get("epoch", "?"),
        )
        return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _NullContext:
    """A no-op context manager standing in for autocast when it is disabled."""

    def __enter__(self) -> None:
        """Enter the context, doing nothing."""
        return None

    def __exit__(self, *exception: Any) -> None:
        """Leave the context, doing nothing.

        Args:
            *exception: Exception information, ignored.
        """
        return None


def _device_info(device: torch.device) -> Any:
    """Describe a device for the mixed-precision resolver.

    Args:
        device: The device in use.

    Returns:
        The device description.
    """
    from skin_fairness.utils.device import get_device_info

    return get_device_info(device)


def _build_scaler(device: torch.device, amp: Any, dtype: Optional[torch.dtype]) -> Optional[Any]:
    """Create the gradient scaler, when one is needed.

    Args:
        device: Training device.
        amp: Mixed-precision configuration.
        dtype: Resolved autocast dtype.

    Returns:
        A ``GradScaler`` for float16 on CUDA, otherwise ``None``. bfloat16 has
        the dynamic range to train without loss scaling, and a scaler on CPU
        would be a no-op that only complicates the checkpoint.
    """
    if dtype is not torch.float16 or device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler(
            device.type, init_scale=amp.init_scale, growth_interval=amp.growth_interval
        )
    except (AttributeError, TypeError):  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(
            init_scale=amp.init_scale, growth_interval=amp.growth_interval
        )


def _to_device(batch: Batch, device: torch.device, channels_last: bool) -> Batch:
    """Move a batch to the training device.

    Args:
        batch: The assembled batch.
        device: Target device.
        channels_last: Convert images to the channels-last memory format.

    Returns:
        The batch on the target device.
    """
    moved = batch.to(device, non_blocking=device.type == "cuda")
    if channels_last:
        return Batch(
            images=moved.images.contiguous(memory_format=torch.channels_last),
            labels=moved.labels,
            groups=moved.groups,
            indices=moved.indices,
            skin_tones=moved.skin_tones,
        )
    return moved


def _progress(loader: DataLoader, *, enabled: bool, epoch: int) -> Any:
    """Wrap a loader in a progress bar when one is wanted and available.

    Args:
        loader: The loader to iterate.
        enabled: Whether a progress bar was requested.
        epoch: Epoch number, shown in the bar description.

    Returns:
        The loader, wrapped in ``tqdm`` when possible and returned unchanged
        otherwise.
    """
    if not enabled:
        return loader
    try:
        from tqdm.auto import tqdm
    except ImportError:  # pragma: no cover - tqdm is a declared dependency
        return loader
    return tqdm(loader, desc=f"epoch {epoch}", leave=False, dynamic_ncols=True)


def resolve_run_directory(path: Path) -> Path:
    """Return an existing run directory, creating it when absent.

    Args:
        path: The directory to ensure.

    Returns:
        The directory path.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path
