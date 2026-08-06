"""Strategies whose objective is a fixed re-weighting of the standard loss.

Three methods live here because they share one shape - compute the loss, apply
weights that do not change during training:

* **none** - the unmitigated control arm. It calls the criterion exactly as the
  trainer did before this package existed, so the baseline every mitigated run
  is measured against is genuinely unchanged.
* **reweight** - scales each sample's loss by the inverse frequency of its
  (class, skin-tone group) cell.
* **resample** - moves the same correction into the sampler, so batches arrive
  balanced and batch-normalisation statistics are balanced too, which loss
  weighting cannot achieve.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Mapping

import numpy as np
import torch
from torch import nn

from skin_fairness.enums import MitigationMethod, SamplerName
from skin_fairness.mitigation.base import (
    MitigationError,
    MitigationOutput,
    Mitigator,
    cell_weight_table,
    elementwise_loss,
)
from skin_fairness.mitigation.registry import register_mitigator
from skin_fairness.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from skin_fairness.data.collate import Batch

__all__ = ["ErmMitigator", "ReweightMitigator", "ResampleMitigator"]

_LOGGER = get_logger(__name__)


@register_mitigator
class ErmMitigator(Mitigator):
    """Unmitigated empirical risk minimisation - the control arm.

    This must stay a literal pass-through. Its purpose is to establish the size
    of the disparity that standard training produces, and it can only do that if
    it is the same computation the project ran before mitigation existed.
    """

    method = MitigationMethod.NONE

    def compute(
        self,
        *,
        model: nn.Module,
        criterion: nn.Module,
        batch: "Batch",
        epoch: int,
    ) -> MitigationOutput:
        """Run a standard forward pass.

        Args:
            model: The classifier.
            criterion: The configured objective, used with its own reduction.
            batch: One training batch.
            epoch: Epoch number, unused.

        Returns:
            The unweighted loss and the batch's logits.
        """
        logits = model(batch.images)
        loss = criterion(logits, batch.labels)
        return MitigationOutput(loss=loss, logits=logits)

    def describe(self) -> str:
        """Describe the control arm.

        Returns:
            A one-line summary.
        """
        return "none (unmitigated empirical risk minimisation)"


@register_mitigator
class ReweightMitigator(Mitigator):
    """Static loss re-weighting by (class, skin-tone group) cell frequency."""

    method = MitigationMethod.REWEIGHT

    def __init__(self, config: Any, *, device: torch.device) -> None:
        """Initialise with an unfitted weight table.

        Args:
            config: The experiment configuration.
            device: Device the weight table lives on.
        """
        super().__init__(config, device=device)
        self._weights: torch.Tensor | None = None

    def prepare(self, labels: np.ndarray, groups: np.ndarray) -> None:
        """Derive the weight table from the training split.

        Args:
            labels: Class index per training sample.
            groups: Group index per training sample.
        """
        table = cell_weight_table(
            labels,
            groups,
            num_classes=self.num_classes,
            num_groups=self.num_groups,
            temperature=self.settings.reweight_temperature,
            by_class_and_group=self.settings.reweight_by_class_and_group,
        )
        self._weights = torch.as_tensor(table, dtype=torch.float32, device=self.device)

    def compute(
        self,
        *,
        model: nn.Module,
        criterion: nn.Module,
        batch: "Batch",
        epoch: int,
    ) -> MitigationOutput:
        """Weight each sample's loss by its cell weight.

        Args:
            model: The classifier.
            criterion: The configured objective.
            batch: One training batch.
            epoch: Epoch number, unused.

        Returns:
            The weighted mean loss, the logits, and the batch's mean weight.

        Raises:
            MitigationError: If :meth:`prepare` was not called first, which would
                otherwise train an unweighted model under a re-weighting label.
        """
        if self._weights is None:
            raise MitigationError(
                "ReweightMitigator.prepare() must be called with the training split "
                "before the first training step."
            )

        logits = model(batch.images)
        per_sample = elementwise_loss(criterion, logits, batch.labels)
        weights = self._weights[batch.labels, batch.groups].to(dtype=per_sample.dtype)

        # The table is normalised to mean 1.0 over the training split, so the
        # plain mean of (loss * weight) is an unbiased estimate of the weighted
        # risk and leaves the effective learning rate unchanged. A
        # self-normalised weighted mean would be lower variance but biased, and
        # would silently do nothing on a batch drawn from a single cell.
        loss = (per_sample * weights).mean()
        return MitigationOutput(
            loss=loss,
            logits=logits,
            metrics={"mitigation/mean_sample_weight": float(weights.mean().item())},
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return the fitted weight table.

        Returns:
            The table, so a resumed run cannot silently refit it against a
            different split.
        """
        if self._weights is None:
            return {}
        return {"weights": self._weights.detach().cpu()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a saved weight table.

        Args:
            state: A mapping produced by :meth:`state_dict`.
        """
        saved = state.get("weights")
        if saved is not None:
            self._weights = torch.as_tensor(saved, dtype=torch.float32, device=self.device)

    def describe(self) -> str:
        """Describe the weighting scheme.

        Returns:
            A one-line summary.
        """
        basis = "class x group cell" if self.settings.reweight_by_class_and_group else "group"
        return f"reweight (by {basis}, temperature={self.settings.reweight_temperature:g})"


@register_mitigator
class ResampleMitigator(Mitigator):
    """Group-balanced resampling - the sampler carries the correction.

    The loss is computed exactly as in the control arm. What differs is the
    distribution the batches are drawn from, which the data layer's
    ``class_group_balanced`` sampler supplies.
    """

    method = MitigationMethod.RESAMPLE

    def __init__(self, config: Any, *, device: torch.device) -> None:
        """Verify the sampler actually performs the balancing.

        Args:
            config: The experiment configuration.
            device: Unused by this strategy.

        Raises:
            MitigationError: If the configured sampler does not balance over
                skin-tone groups. Without this check the run would be an
                unmitigated baseline wearing a mitigation label, and would be
                compared against the real baseline as though it differed.
        """
        super().__init__(config, device=device)
        sampler = config.data.sampler.name
        balancing = (SamplerName.CLASS_GROUP_BALANCED, SamplerName.GROUP_BALANCED)
        if sampler not in balancing:
            raise MitigationError(
                f"fairness.mitigation.method is 'resample' but data.sampler.name is "
                f"{sampler.value!r}, which does not balance over skin-tone groups. This "
                "combination would train an unmitigated baseline and report it as a "
                "mitigated arm. Set data.sampler.name to 'class_group_balanced'."
            )
        self._sampler = sampler

    def compute(
        self,
        *,
        model: nn.Module,
        criterion: nn.Module,
        batch: "Batch",
        epoch: int,
    ) -> MitigationOutput:
        """Run a standard forward pass over an already-balanced batch.

        Args:
            model: The classifier.
            criterion: The configured objective.
            batch: One balanced training batch.
            epoch: Epoch number, unused.

        Returns:
            The loss, the logits, and the batch's group entropy - a direct check
            that the sampler is delivering the balance it promises.
        """
        logits = model(batch.images)
        loss = criterion(logits, batch.labels)

        counts = self._group_counts(batch.groups)
        share = counts / counts.sum().clamp_min(1.0)
        present = share > 0
        entropy = float(-(share[present] * share[present].log()).sum().item())
        return MitigationOutput(
            loss=loss,
            logits=logits,
            metrics={"mitigation/batch_group_entropy": entropy},
        )

    def describe(self) -> str:
        """Describe the sampling scheme.

        Returns:
            A one-line summary.
        """
        return f"resample (sampler={self._sampler.value}, alpha={self.config.data.sampler.alpha:g})"
