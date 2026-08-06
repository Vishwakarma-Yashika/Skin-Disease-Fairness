r"""Fair Mixup: regularise the decision function along cross-group paths.

Where adversarial debiasing removes group information from the representation,
this regularises the model's output to change smoothly as an input is
interpolated between two skin-tone groups. Empirically that costs less accuracy
for a comparable reduction in disparity, because it constrains the decision
function rather than destroying information the classifier may legitimately use.

The penalty is the magnitude of the directional derivative of the model's
positive-class probability along the interpolation path, averaged over the
groups present in the batch:

.. math::

    \\Omega = \\left| \\mathbb{E}\\left[ \\nabla_{x_t} f(x_t) \\cdot (x_a - x_b)
    \\right] \\right|, \\quad x_t = t x_a + (1 - t) x_b

Reference: Chuang and Mroueh, "Fair mixup: fairness via interpolation",
ICLR 2021.

Two interactions are worth knowing before using this arm. The penalty needs a
second-order gradient, which is incompatible with float16 loss scaling - the
constructor refuses that combination rather than producing quietly wrong
gradients. And the interpolated images pass through the model in training mode,
so they contribute to batch-normalisation running statistics, matching the
reference implementation.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from skin_fairness.enums import AmpDtype, MitigationMethod
from skin_fairness.mitigation.base import (
    MitigationError,
    MitigationOutput,
    Mitigator,
    resolve_positive_classes,
)
from skin_fairness.mitigation.registry import register_mitigator
from skin_fairness.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from skin_fairness.data.collate import Batch

__all__ = ["FairMixupMitigator"]

_LOGGER = get_logger(__name__)


@register_mitigator
class FairMixupMitigator(Mitigator):
    """Penalise variation of the output along paths between skin-tone groups."""

    method = MitigationMethod.FAIR_MIXUP

    def __init__(self, config: Any, *, device: torch.device) -> None:
        """Validate that the run can support a second-order penalty.

        Args:
            config: The experiment configuration.
            device: Training device.

        Raises:
            MitigationError: If float16 loss scaling is active, or the task
                defines no positive class for the penalty to be measured on.
        """
        super().__init__(config, device=device)

        amp = config.training.amp
        if amp.enabled and amp.dtype is AmpDtype.FLOAT16 and device.type == "cuda":
            raise MitigationError(
                "fair_mixup needs a second-order gradient, which float16 loss scaling "
                "computes incorrectly - the penalty would be silently wrong rather than "
                "failing. Set training.amp.dtype to 'bfloat16' (preferred on Ampere and "
                "newer) or training.amp.enabled to false for this arm."
            )

        positive = resolve_positive_classes(config)
        if positive is None:
            raise MitigationError(
                "fair_mixup measures how the positive-class probability changes between "
                "skin-tone groups, so fairness.positive_classes must name at least one "
                "class. Set it to the class whose misdiagnosis carries the clinical cost "
                "- 'malignant' for the three-class task."
            )
        self._positive = positive.to(device)

        mixup_alpha = getattr(config.data.augmentation, "mixup_alpha", 0.0)
        if mixup_alpha:
            _LOGGER.warning(
                "data.augmentation.mixup_alpha is %.3g while fairness.mitigation.method is "
                "'fair_mixup'. Two unrelated mixing schemes will be applied to the same "
                "batch, which confounds the ablation. Set the standard mixup to 0.",
                float(mixup_alpha),
            )

        self._beta = torch.distributions.Beta(
            torch.tensor(float(self.settings.fair_mixup_alpha)),
            torch.tensor(float(self.settings.fair_mixup_alpha)),
        )
        self._skipped_batches = 0

    def prepare(self, labels: np.ndarray, groups: np.ndarray) -> None:
        """Warn when the batch size makes cross-group pairing unlikely.

        Args:
            labels: Class index per training sample, unused.
            groups: Group index per training sample.
        """
        counts = np.bincount(groups.astype(np.int64), minlength=self.num_groups)
        share = counts / max(counts.sum(), 1)
        rarest = float(share.min()) if share.size else 0.0
        batch = self.config.effective_batch_size
        expected = rarest * batch
        if expected < 2.0:
            _LOGGER.warning(
                "The rarest skin-tone group is %.1f%% of the training split, so a batch of "
                "%d contains about %.1f of its samples. Fair Mixup can only regularise "
                "pairs it can form; raise the batch size or use a group-balanced sampler, "
                "or the penalty will be computed from very few pairs.",
                100.0 * rarest,
                batch,
                expected,
            )

    def _pair_indices(
        self, groups: torch.Tensor
    ) -> List[Tuple[int, int, torch.Tensor, torch.Tensor]]:
        """Find equally sized index subsets for every present pair of groups.

        Args:
            groups: Group index per sample, shape ``(B,)``.

        Returns:
            One ``(group_a, group_b, indices_a, indices_b)`` tuple per pair of
            distinct groups both present in the batch, with the two index
            tensors truncated to a common length.
        """
        members = {
            index: torch.nonzero(groups == index, as_tuple=False).flatten()
            for index in range(self.num_groups)
        }
        pairs: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
        for first, second in combinations(range(self.num_groups), 2):
            left, right = members[first], members[second]
            size = int(min(left.numel(), right.numel()))
            if size == 0:
                continue
            pairs.append((first, second, left[:size], right[:size]))
        return pairs

    def _penalty(
        self,
        model: nn.Module,
        images: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Compute the directional-derivative penalty for one group pair.

        Args:
            model: The classifier.
            images: The batch's images.
            left: Indices of the first group's samples.
            right: Indices of the second group's samples, same length.

        Returns:
            A scalar penalty, or ``None`` when autograd produced no gradient -
            which happens if the model does not depend on its input, and is a
            condition worth skipping rather than crashing on.
        """
        first = images.index_select(0, left).float()
        second = images.index_select(0, right).float()

        ratio = self._beta.sample().to(device=images.device, dtype=first.dtype)
        blended = (ratio * first + (1.0 - ratio) * second).requires_grad_(True)

        logits = model(blended).float()
        probability = torch.softmax(logits, dim=1).index_select(1, self._positive).sum(dim=1)

        gradient = torch.autograd.grad(
            outputs=probability.sum(),
            inputs=blended,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if gradient is None:
            return None

        direction = (first - second).detach()
        directional = (gradient * direction).flatten(1).sum(dim=1)
        return directional.mean().abs()

    def compute(
        self,
        *,
        model: nn.Module,
        criterion: nn.Module,
        batch: "Batch",
        epoch: int,
    ) -> MitigationOutput:
        """Add the cross-group path penalty to the classification loss.

        Args:
            model: The classifier.
            criterion: The configured objective.
            batch: One training batch.
            epoch: Epoch number, unused.

        Returns:
            The regularised loss, the logits, and the penalty's magnitude.
        """
        logits = model(batch.images)
        classification = criterion(logits, batch.labels)

        pairs = self._pair_indices(batch.groups)
        penalties: List[torch.Tensor] = []

        # The penalty is a second-order quantity; computing it in full precision
        # keeps the double backward numerically sane even when the forward pass
        # runs under bfloat16 autocast.
        autocast_off = torch.autocast(device_type=batch.images.device.type, enabled=False)
        with autocast_off:
            for _, _, left, right in pairs:
                value = self._penalty(model, batch.images, left, right)
                if value is not None:
                    penalties.append(value)

        if not penalties:
            self._skipped_batches += 1
            if self._skipped_batches in (1, 10, 100, 1000):
                _LOGGER.warning(
                    "Fair Mixup formed no cross-group pair in %d batch(es) so far; those "
                    "steps are plain empirical risk minimisation. Check the sampler and "
                    "the batch size.",
                    self._skipped_batches,
                )
            return MitigationOutput(
                loss=classification,
                logits=logits,
                metrics={"mitigation/fair_mixup_penalty": 0.0, "mitigation/fair_mixup_pairs": 0.0},
            )

        penalty = torch.stack(penalties).mean().to(classification.dtype)
        loss = classification + float(self.settings.fair_mixup_lambda) * penalty
        return MitigationOutput(
            loss=loss,
            logits=logits,
            metrics={
                "mitigation/fair_mixup_penalty": float(penalty.detach().item()),
                "mitigation/fair_mixup_pairs": float(len(penalties)),
                "mitigation/classification_loss": float(classification.detach().item()),
            },
        )

    def state_dict(self) -> Dict[str, Any]:
        """Return the count of batches that formed no pair.

        Returns:
            A mapping carrying the skip counter, so the warning cadence and the
            run report survive a resume.
        """
        return {"skipped_batches": int(self._skipped_batches)}

    def load_state_dict(self, state: Any) -> None:
        """Restore the skip counter.

        Args:
            state: A mapping produced by :meth:`state_dict`.
        """
        self._skipped_batches = int(state.get("skipped_batches", 0))

    def describe(self) -> str:
        """Describe the regulariser.

        Returns:
            A one-line summary.
        """
        return (
            f"fair_mixup (alpha={self.settings.fair_mixup_alpha:g}, "
            f"lambda={self.settings.fair_mixup_lambda:g})"
        )
