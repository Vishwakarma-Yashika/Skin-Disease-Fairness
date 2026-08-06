"""Group distributionally robust optimisation over skin-tone groups.

Instead of minimising the average loss, minimise the loss of the worst-served
group. A weight vector over groups is maintained across training and updated by
exponentiated gradient ascent, so weight flows towards whichever group is
currently doing worst and the optimiser is pulled towards it.

Reference: Sagawa, Koh, Hashimoto and Liang, "Distributionally robust neural
networks for group shifts", ICLR 2020.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Mapping

import numpy as np
import torch
from torch import nn

from skin_fairness.enums import MitigationMethod
from skin_fairness.mitigation.base import MitigationOutput, Mitigator, elementwise_loss
from skin_fairness.mitigation.registry import register_mitigator
from skin_fairness.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from skin_fairness.data.collate import Batch

__all__ = ["GroupDroMitigator"]

_LOGGER = get_logger(__name__)


@register_mitigator
class GroupDroMitigator(Mitigator):
    """Minimise the worst skin-tone group's loss rather than the average."""

    method = MitigationMethod.GROUP_DRO

    def __init__(self, config: Any, *, device: torch.device) -> None:
        """Initialise the group weights to uniform.

        Args:
            config: The experiment configuration.
            device: Device the weight vector lives on.
        """
        super().__init__(config, device=device)
        self._weights = torch.full(
            (self.num_groups,),
            1.0 / max(self.num_groups, 1),
            dtype=torch.float32,
            device=device,
        )
        self._seen = torch.zeros(self.num_groups, dtype=torch.float64, device=device)

    def prepare(self, labels: np.ndarray, groups: np.ndarray) -> None:
        """Warn when a group is too small for a robust objective to be stable.

        Args:
            labels: Class index per training sample, unused.
            groups: Group index per training sample.
        """
        counts = np.bincount(groups.astype(np.int64), minlength=self.num_groups)
        for index, count in enumerate(counts):
            name = self.group_names[index] if index < len(self.group_names) else str(index)
            if count == 0:
                _LOGGER.warning(
                    "Group %r has no training samples; Group-DRO cannot raise a group it "
                    "never sees, and its weight will drift upward without ever being "
                    "corrected.",
                    name,
                )
            elif count < 50:
                _LOGGER.warning(
                    "Group %r has only %d training sample(s). The worst-group objective "
                    "will chase its noise; expect an unstable validation curve and raise "
                    "optimizer.weight_decay.",
                    name,
                    int(count),
                )

    def compute(
        self,
        *,
        model: nn.Module,
        criterion: nn.Module,
        batch: "Batch",
        epoch: int,
    ) -> MitigationOutput:
        """Compute the robust loss and advance the group weights.

        Args:
            model: The classifier.
            criterion: The configured objective.
            batch: One training batch.
            epoch: Epoch number, unused.

        Returns:
            The robust loss, the logits, and per-group diagnostics including the
            worst group's loss and its current weight.
        """
        logits = model(batch.images)
        per_sample = elementwise_loss(criterion, logits, batch.labels)

        counts = self._group_counts(batch.groups).to(per_sample.device)
        present = counts > 0

        totals = torch.zeros(self.num_groups, dtype=per_sample.dtype, device=per_sample.device)
        totals = totals.index_add(0, batch.groups, per_sample)

        if self.settings.group_dro_normalise_loss:
            # Divide by group size so the largest group does not dominate the
            # maximum merely by contributing more terms - which would defeat the
            # objective entirely.
            group_loss = totals / counts.clamp_min(1.0).to(per_sample.dtype)
        else:
            group_loss = totals

        # Exponentiated gradient ascent on the weights, using detached losses:
        # the weights are the adversary's variables, not the model's.
        with torch.no_grad():
            detached = group_loss.detach().to(self._weights.dtype)
            step = float(self.settings.group_dro_step_size)
            updated = self._weights.clone()
            updated[present] = self._weights[present] * torch.exp(step * detached[present])
            total = updated.sum()
            if torch.isfinite(total) and total > 0:
                self._weights = updated / total
            self._seen += counts.to(self._seen.dtype)

        # Restricting to the groups actually present, then renormalising, is
        # identical to the reference formulation when every group appears in the
        # batch. When one does not, it keeps the loss on a comparable scale
        # instead of silently shrinking the gradient by that group's weight.
        weights = self._weights.to(per_sample.dtype)
        mass = weights[present].sum().clamp_min(torch.finfo(per_sample.dtype).eps)
        loss = (weights[present] * group_loss[present]).sum() / mass

        metrics: Dict[str, float] = {
            "mitigation/worst_group_loss": float(group_loss[present].max().item()),
            "mitigation/group_weight_max": float(self._weights.max().item()),
            "mitigation/groups_in_batch": float(int(present.sum().item())),
        }
        for index in range(self.num_groups):
            name = self.group_names[index] if index < len(self.group_names) else str(index)
            metrics[f"mitigation/group_weight/{name}"] = float(self._weights[index].item())
        return MitigationOutput(loss=loss, logits=logits, metrics=metrics)

    def state_dict(self) -> Dict[str, Any]:
        """Return the evolving group weights.

        Returns:
            The weight vector and the per-group sample counts seen so far.

        Note:
            These must be checkpointed. Resuming from uniform weights restarts
            the robust objective mid-run, which is a different experiment from
            the one the checkpoint came from.
        """
        return {
            "weights": self._weights.detach().cpu(),
            "seen": self._seen.detach().cpu(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore saved group weights.

        Args:
            state: A mapping produced by :meth:`state_dict`.
        """
        weights = state.get("weights")
        if weights is not None:
            restored = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
            if restored.shape == self._weights.shape:
                self._weights = restored
            else:
                _LOGGER.warning(
                    "Checkpoint holds %d Group-DRO weight(s) but this run has %d group(s); "
                    "falling back to uniform weights.",
                    int(restored.numel()),
                    self.num_groups,
                )
        seen = state.get("seen")
        if seen is not None:
            restored_seen = torch.as_tensor(seen, dtype=torch.float64, device=self.device)
            if restored_seen.shape == self._seen.shape:
                self._seen = restored_seen

    def describe(self) -> str:
        """Describe the robust objective.

        Returns:
            A one-line summary.
        """
        mode = "group-mean" if self.settings.group_dro_normalise_loss else "group-sum"
        return (
            f"group_dro (step_size={self.settings.group_dro_step_size:g}, {mode} losses, "
            f"{self.num_groups} group(s))"
        )
