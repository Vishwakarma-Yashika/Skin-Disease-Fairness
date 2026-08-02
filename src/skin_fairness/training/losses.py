"""Classification objectives and class-imbalance weighting.

Four objectives are provided, all selected from YAML:

* **cross_entropy** - the baseline, optionally label-smoothed.
* **focal** - down-weights easy examples.
* **class_balanced** - effective-number reweighting (Cui et al., 2019).
* **ldam** - label-distribution-aware margins (Cao et al., 2019).

These handle *diagnostic* imbalance. They are deliberately not fairness
mitigation: none of them looks at the skin-tone group, and applying them changes
how rare diagnoses are treated, not how skin-tone groups are treated. The
group-conditional objectives belong to Milestone 6 and are not implemented here.

Class weights are derived from the training split's label distribution rather
than configured by hand, so they stay correct when the split or the label scheme
changes. Every derived weight vector is normalised to mean ``1.0``, which keeps
the effective learning rate constant when the weighting scheme changes - without
that, switching from ``none`` to ``inverse`` silently rescales every gradient and
the comparison between the two runs measures the learning rate as much as the
weighting.
"""

from __future__ import annotations

from typing import Optional, Sequence, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from skin_fairness.config.schema import LossConfig
from skin_fairness.enums import ClassWeighting, LossName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "LossError",
    "FocalLoss",
    "LDAMLoss",
    "compute_class_weights",
    "class_counts_from",
    "build_loss",
]

_LOGGER = get_logger(__name__)


class LossError(SkinFairnessError):
    """Raised when a loss function cannot be constructed."""


def class_counts_from(labels: Sequence[int], num_classes: int) -> np.ndarray:
    """Count training samples per class.

    Args:
        labels: Integer class targets.
        num_classes: Size of the class vocabulary.

    Returns:
        An ``int64`` array of length ``num_classes``, including zeros for classes
        with no samples so the vector always aligns with the vocabulary.
    """
    counts = np.zeros(num_classes, dtype=np.int64)
    values, observed = np.unique(np.asarray(labels, dtype=np.int64), return_counts=True)
    for value, count in zip(values.tolist(), observed.tolist()):
        if 0 <= value < num_classes:
            counts[value] = count
    return counts


def compute_class_weights(
    counts: np.ndarray,
    scheme: ClassWeighting,
    *,
    manual: Optional[Sequence[float]] = None,
    effective_number_beta: float = 0.9999,
    normalise: bool = True,
) -> Optional[np.ndarray]:
    """Derive per-class loss weights from the training distribution.

    Args:
        counts: Samples per class.
        scheme: How to derive the weights.
        manual: Explicit weights, required for :attr:`ClassWeighting.MANUAL`.
        effective_number_beta: ``beta`` for effective-number reweighting.
        normalise: Rescale to mean ``1.0``.

    Returns:
        A float64 weight per class, or ``None`` when no weighting is applied.

    Raises:
        LossError: If manual weights are requested but absent or the wrong
            length, or if every class is empty.

    Note:
        Classes with no training samples receive weight zero rather than an
        infinite one. An absent class cannot be learned, and letting its inverse
        frequency diverge would make the loss ``inf`` at the first batch.
    """
    if scheme is ClassWeighting.NONE:
        return None

    if scheme is ClassWeighting.MANUAL:
        if manual is None:
            raise LossError(
                "loss.class_weighting is 'manual' but loss.manual_class_weights is not set"
            )
        weights = np.asarray(manual, dtype=np.float64)
        if weights.shape[0] != counts.shape[0]:
            raise LossError(
                f"loss.manual_class_weights has {weights.shape[0]} entries but there are "
                f"{counts.shape[0]} classes"
            )
    else:
        totals = counts.astype(np.float64)
        if totals.sum() <= 0:
            raise LossError("cannot derive class weights: the training split has no samples")
        populated = totals > 0

        weights = np.zeros_like(totals)
        if scheme is ClassWeighting.INVERSE:
            weights[populated] = 1.0 / totals[populated]
        elif scheme is ClassWeighting.INVERSE_SQRT:
            weights[populated] = 1.0 / np.sqrt(totals[populated])
        elif scheme is ClassWeighting.EFFECTIVE_NUMBER:
            beta = effective_number_beta
            effective = 1.0 - np.power(beta, totals[populated])
            weights[populated] = (1.0 - beta) / np.maximum(effective, 1e-12)
        else:  # pragma: no cover - guarded by the enum
            raise LossError(f"unsupported class weighting scheme {scheme!r}")

        if not populated.all():
            _LOGGER.warning(
                "%d class(es) have no training samples and receive weight 0; they cannot be "
                "learned and their recall will be undefined",
                int((~populated).sum()),
            )

    if normalise and weights.sum() > 0:
        weights = weights * (weights.size / weights.sum())

    _LOGGER.info(
        "Class weights (%s): %s",
        scheme.value,
        np.array2string(weights, precision=3, suppress_small=True),
    )
    return weights


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017) for multi-class classification.

    Down-weights examples the model already classifies confidently, which
    concentrates the gradient on the hard cases - on this corpus, largely the
    rare diagnoses.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        """Configure the loss.

        Args:
            gamma: Focusing parameter. ``0`` reduces to weighted cross entropy.
            weight: Optional per-class weights.
            label_smoothing: Label smoothing applied to the underlying cross
                entropy.
            reduction: ``mean``, ``sum`` or ``none``.
        """
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the focal loss.

        Args:
            logits: ``(B, C)`` unnormalised scores.
            targets: ``(B,)`` integer class targets.

        Returns:
            The reduced loss.
        """
        weight = cast(Optional[torch.Tensor], self.weight)
        cross_entropy = F.cross_entropy(
            logits,
            targets,
            weight=weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # exp(-CE) is the probability of the true class, computed without a
        # second softmax and without leaving log space until the end.
        probability = torch.exp(-cross_entropy.detach().clamp(max=80.0))
        loss = ((1.0 - probability) ** self.gamma) * cross_entropy

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin loss (Cao et al., 2019).

    Enforces a larger decision margin for rarer classes, with the margin scaled
    by the inverse fourth root of the class frequency.
    """

    def __init__(
        self,
        class_counts: np.ndarray,
        max_margin: float = 0.5,
        scale: float = 30.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        """Configure the loss.

        Args:
            class_counts: Training samples per class.
            max_margin: Largest margin, assigned to the rarest populated class.
            scale: Logit scale applied before the softmax.
            weight: Optional per-class weights.
            reduction: ``mean``, ``sum`` or ``none``.

        Raises:
            LossError: If no class has any samples.
        """
        super().__init__()
        counts = np.asarray(class_counts, dtype=np.float64)
        if counts.sum() <= 0:
            raise LossError("LDAM needs a non-empty training split to size its margins")

        margins = np.zeros_like(counts)
        populated = counts > 0
        margins[populated] = 1.0 / np.power(counts[populated], 0.25)
        if margins.max() > 0:
            margins = margins * (max_margin / margins.max())

        self.register_buffer("margins", torch.as_tensor(margins, dtype=torch.float32))
        self.register_buffer("weight", weight if weight is not None else None)
        self.scale = scale
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the margin-adjusted loss.

        Args:
            logits: ``(B, C)`` unnormalised scores.
            targets: ``(B,)`` integer class targets.

        Returns:
            The reduced loss.
        """
        margin_table = cast(torch.Tensor, self.margins)
        margins = margin_table.to(logits.dtype)[targets]
        adjusted = logits.clone()
        adjusted.scatter_(
            1,
            targets.unsqueeze(1),
            (logits.gather(1, targets.unsqueeze(1)).squeeze(1) - margins).unsqueeze(1),
        )
        return F.cross_entropy(
            self.scale * adjusted,
            targets,
            weight=cast(Optional[torch.Tensor], self.weight),
            reduction=self.reduction,
        )


def build_loss(
    config: LossConfig,
    class_counts: np.ndarray,
    *,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Construct the configured objective.

    Args:
        config: Loss configuration.
        class_counts: Training samples per class, used to derive weights and
            margins from the data rather than from hand-set constants.
        device: Device the weights should live on.

    Returns:
        The loss module.

    Raises:
        LossError: If the configuration is inconsistent.
    """
    weights = compute_class_weights(
        class_counts,
        config.class_weighting,
        manual=config.manual_class_weights,
        effective_number_beta=config.effective_number_beta,
        normalise=config.weight_normalisation,
    )
    weight_tensor = (
        torch.as_tensor(weights, dtype=torch.float32, device=device)
        if weights is not None
        else None
    )

    if config.name is LossName.CROSS_ENTROPY:
        loss: nn.Module = nn.CrossEntropyLoss(
            weight=weight_tensor, label_smoothing=config.label_smoothing
        )
    elif config.name is LossName.FOCAL:
        alpha = (
            torch.as_tensor(config.focal_alpha, dtype=torch.float32, device=device)
            if config.focal_alpha is not None
            else weight_tensor
        )
        loss = FocalLoss(
            gamma=config.focal_gamma, weight=alpha, label_smoothing=config.label_smoothing
        )
    elif config.name is LossName.CLASS_BALANCED:
        # Class-balanced training *is* effective-number weighting on top of
        # cross entropy; deriving it here means the config cannot express the
        # contradictory combination of `class_balanced` with `weighting: none`.
        balanced = compute_class_weights(
            class_counts,
            ClassWeighting.EFFECTIVE_NUMBER,
            effective_number_beta=config.effective_number_beta,
            normalise=config.weight_normalisation,
        )
        loss = nn.CrossEntropyLoss(
            weight=torch.as_tensor(balanced, dtype=torch.float32, device=device),
            label_smoothing=config.label_smoothing,
        )
    elif config.name is LossName.LDAM:
        loss = LDAMLoss(
            class_counts=class_counts,
            max_margin=config.ldam_max_margin,
            scale=config.ldam_scale,
            weight=weight_tensor,
        )
    else:  # pragma: no cover - guarded by the enum
        raise LossError(f"unsupported loss {config.name!r}")

    if device is not None:
        loss = loss.to(device)

    _LOGGER.info(
        "Loss: %s (label_smoothing=%.3f, class_weighting=%s)",
        config.name.value,
        config.label_smoothing,
        config.class_weighting.value,
    )
    return loss
