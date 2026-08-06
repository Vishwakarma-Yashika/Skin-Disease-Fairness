"""The interface every bias-mitigation method implements.

A mitigator owns one thing: turning a batch into a scalar training loss. That is
deliberately the *only* responsibility, because it is the smallest surface that
covers re-weighting, robust optimisation and path regularisation without the
trainer needing to know which of them is running. The trainer calls
:meth:`Mitigator.compute` and back-propagates whatever comes back; the baseline
implementation reproduces plain empirical risk minimisation exactly, so an
unmitigated run is bit-for-bit what it was before this module existed.

Three design constraints are worth stating, because they are not obvious and
each one was chosen to prevent a specific silent failure:

* **Statistics are fitted once, from the training split.** A method that derives
  weights from group frequency computes them in :meth:`Mitigator.prepare` over
  the whole split, never per batch. Per-batch frequency is a different and much
  noisier estimator, and using it would make the objective depend on the batch
  size.
* **Mutable state is checkpointed.** Group-DRO carries group weights that evolve
  across training. Resuming without them silently restarts the robust objective
  from uniform, which is not the same run. :meth:`Mitigator.state_dict` exists so
  that cannot happen.
* **Per-sample losses are obtained without assuming the criterion's reduction.**
  :func:`elementwise_loss` swaps the reduction and restores it, so a mitigator
  works with whatever objective the experiment configured.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Mapping, Optional

import numpy as np
import torch
from torch import nn

from skin_fairness.enums import MitigationMethod
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from skin_fairness.config.schema import ExperimentConfig
    from skin_fairness.data.collate import Batch

__all__ = [
    "MitigationError",
    "MitigationOutput",
    "Mitigator",
    "elementwise_loss",
]

_LOGGER = get_logger(__name__)


class MitigationError(SkinFairnessError):
    """Raised when a mitigation strategy is misconfigured or cannot proceed."""


@dataclass(frozen=True)
class MitigationOutput:
    """What one mitigated training step produced.

    Attributes:
        loss: The scalar to back-propagate.
        logits: Class logits for the batch, shape ``(B, num_classes)``. Returned
            so the trainer can report training-set behaviour without a second
            forward pass.
        metrics: Diagnostic scalars specific to the method - the worst group's
            loss under Group-DRO, the regulariser's magnitude under Fair Mixup.
            These are what make an accuracy/disparity trade-off legible while a
            run is still in progress rather than only afterwards.
    """

    loss: torch.Tensor
    logits: torch.Tensor
    metrics: Mapping[str, float] = field(default_factory=dict)


def elementwise_loss(
    criterion: nn.Module,
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute the per-sample loss whatever reduction the criterion carries.

    Args:
        criterion: The configured objective.
        logits: Model outputs, shape ``(B, num_classes)``.
        targets: Class indices, shape ``(B,)``.

    Returns:
        One loss value per sample, shape ``(B,)``.

    Raises:
        MitigationError: If the criterion exposes no ``reduction`` attribute, or
            returns something that is not one value per sample. Both would
            otherwise surface as a broadcasting bug inside a weighted sum, where
            the cause is far from the symptom.
    """
    if not hasattr(criterion, "reduction"):
        raise MitigationError(
            f"{type(criterion).__name__} exposes no 'reduction' attribute, so per-sample "
            "losses cannot be recovered from it. Every mitigation method except 'none' "
            "needs them. Use a criterion that supports reduction='none'."
        )

    # setattr rather than plain assignment: nn.Module's typed __setattr__ only
    # admits tensors and submodules, so mypy rejects writing a string field even
    # though every torch loss carries one.
    original = getattr(criterion, "reduction")
    setattr(criterion, "reduction", "none")
    try:
        values = criterion(logits, targets)
    finally:
        setattr(criterion, "reduction", original)

    if values.ndim != 1 or values.shape[0] != targets.shape[0]:
        raise MitigationError(
            f"{type(criterion).__name__} with reduction='none' returned shape "
            f"{tuple(values.shape)}, expected ({targets.shape[0]},). A mitigation method "
            "cannot weight a loss it cannot attribute to individual samples."
        )
    return values


class Mitigator(ABC):
    """Base class for bias-mitigation strategies.

    Subclasses implement :meth:`compute` and, when they depend on the training
    distribution, :meth:`prepare`.

    Attributes:
        method: The enum member this class implements. Set by subclasses and
            used by the registry.
    """

    method: ClassVar[MitigationMethod]

    def __init__(self, config: "ExperimentConfig", *, device: torch.device) -> None:
        """Store the configuration this strategy runs under.

        Args:
            config: The validated experiment configuration.
            device: Device tensors owned by this strategy must live on.
        """
        self.config = config
        self.device = device
        self.settings = config.fairness.mitigation
        self.num_classes = config.num_classes
        self.num_groups = config.num_groups
        self.group_names = config.group_names

    # -- Lifecycle ----------------------------------------------------------

    def prepare(self, labels: np.ndarray, groups: np.ndarray) -> None:
        """Fit any statistic derived from the training split.

        Called once, before the first epoch, with the whole training split
        rather than a batch.

        Args:
            labels: Class index per training sample.
            groups: Skin-tone group index per training sample.
        """

    def on_epoch_start(self, epoch: int) -> None:
        """Notify the strategy that an epoch is beginning.

        Args:
            epoch: Epoch number, one-based.
        """

    # -- The one required method --------------------------------------------

    @abstractmethod
    def compute(
        self,
        *,
        model: nn.Module,
        criterion: nn.Module,
        batch: "Batch",
        epoch: int,
    ) -> MitigationOutput:
        """Run the forward pass and produce the loss to back-propagate.

        Args:
            model: The classifier, already in training mode and on device.
            criterion: The configured objective.
            batch: One training batch, already moved to device.
            epoch: Epoch number, one-based.

        Returns:
            The loss, the batch's logits, and any diagnostic scalars.
        """

    # -- Resumable state ----------------------------------------------------

    def state_dict(self) -> Dict[str, Any]:
        """Return state that must survive a checkpoint/resume cycle.

        Returns:
            A JSON-and-torch-serialisable mapping. Empty for stateless methods.
        """
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore state written by :meth:`state_dict`.

        Args:
            state: A previously saved mapping.
        """

    # -- Reporting ----------------------------------------------------------

    def describe(self) -> str:
        """Return a one-line human-readable summary of the active strategy.

        Returns:
            Text suitable for a log line or a run report.
        """
        return self.method.value

    def _group_counts(self, groups: torch.Tensor) -> torch.Tensor:
        """Count samples per group within a batch.

        Args:
            groups: Group index per sample, shape ``(B,)``.

        Returns:
            Counts per group, shape ``(num_groups,)``, as float.
        """
        return torch.bincount(groups, minlength=self.num_groups).to(dtype=torch.float32)


def cell_weight_table(
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    num_classes: int,
    num_groups: int,
    temperature: float,
    by_class_and_group: bool,
) -> np.ndarray:
    """Derive loss weights for each (class, group) cell of the training split.

    Weighting by the joint cell rather than the group marginal matters because
    the two are confounded in the corpora this project uses: malignant cases are
    both rarer overall and rarer still on darker skin, so correcting the group
    marginal alone leaves the cell that actually drives the disparity
    under-weighted.

    Args:
        labels: Class index per training sample.
        groups: Group index per training sample.
        num_classes: Size of the class vocabulary.
        num_groups: Size of the group vocabulary.
        temperature: Tempering exponent. ``1.0`` fully inverts the empirical
            frequency; ``0.0`` gives uniform weights.
        by_class_and_group: Weight by the joint cell when ``True``, by the group
            marginal when ``False``.

    Returns:
        A ``(num_classes, num_groups)`` table of float64 weights, normalised so
        that the mean weight over the training split is ``1.0``. That
        normalisation is what keeps the effective learning rate unchanged when
        the weighting scheme changes, matching the convention already used for
        class weights and sampling weights elsewhere in the project.

    Raises:
        MitigationError: If the split is empty or the inputs disagree in length.
    """
    if labels.shape[0] != groups.shape[0]:
        raise MitigationError(
            f"labels and groups must be the same length, got {labels.shape[0]} "
            f"and {groups.shape[0]}"
        )
    if labels.size == 0:
        raise MitigationError("cannot derive mitigation weights from an empty training split")

    counts = np.zeros((num_classes, num_groups), dtype=np.float64)
    np.add.at(counts, (labels.astype(np.int64), groups.astype(np.int64)), 1.0)

    if not by_class_and_group:
        # Collapse onto the group marginal, then broadcast back so that the
        # lookup in `compute` stays a single indexing operation either way.
        marginal = counts.sum(axis=0, keepdims=True)
        counts = np.repeat(marginal, num_classes, axis=0)

    total = counts.sum()
    frequency = np.divide(counts, total, out=np.zeros_like(counts), where=counts > 0)

    table: np.ndarray = np.zeros_like(counts)
    populated = frequency > 0
    table[populated] = np.exp(-temperature * np.log(frequency[populated]))

    # Normalise over the samples, not over the cells: a cell holding three
    # images must not pull the mean as hard as one holding three thousand.
    per_sample_mean = float((table[labels.astype(np.int64), groups.astype(np.int64)]).mean())
    if per_sample_mean > 0:
        table = table / per_sample_mean

    empty = int((counts == 0).sum())
    if empty:
        _LOGGER.warning(
            "%d of %d (class, group) cell(s) have no training samples and receive weight 0; "
            "no amount of re-weighting can teach a class the model has never seen on a "
            "given skin tone.",
            empty,
            counts.size,
        )
    _LOGGER.info(
        "Mitigation cell weights: range %.3f - %.3f over %d populated cell(s) "
        "(temperature=%.2f, smallest populated cell %d sample(s))",
        float(table[populated].min()) if populated.any() else 0.0,
        float(table[populated].max()) if populated.any() else 0.0,
        int(populated.sum()),
        temperature,
        int(counts[counts > 0].min()) if populated.any() else 0,
    )
    return table


def resolve_positive_classes(config: "ExperimentConfig") -> Optional[torch.Tensor]:
    """Return the positive-class indices as a tensor, when the task defines them.

    Args:
        config: The experiment configuration.

    Returns:
        A 1-D int64 tensor of class indices, or ``None`` when no positive class
        is configured.
    """
    indices = getattr(config, "positive_class_indices", None)
    if not indices:
        return None
    return torch.as_tensor(list(indices), dtype=torch.int64)
