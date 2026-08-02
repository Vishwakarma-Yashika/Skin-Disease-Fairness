"""Training-set sampling strategies.

Three balancing schemes are offered beyond ordinary shuffling, all built from
inverse-frequency weights over a categorical key:

* by **class**, correcting diagnostic imbalance;
* by **skin-tone group**, correcting representation imbalance;
* by the **joint (class, group) cell**, which is the one that matters here.

The joint scheme is the default recommendation because the two imbalances are
confounded in Fitzpatrick17k: malignant cases are rarer overall *and* rarer
still on dark skin, so correcting either marginal alone leaves the cell that
actually drives the disparity under-weighted.

``sampler.alpha`` tempers every scheme. ``1.0`` fully inverts the empirical
frequency, ``0.0`` reduces to uniform sampling, and intermediate values trade
part of the correction for lower gradient variance - which usually generalises
better when the smallest cell holds only a few dozen images.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Sampler, WeightedRandomSampler

from skin_fairness.config.schema import SamplerConfig
from skin_fairness.enums import SamplerName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = ["SamplerError", "compute_sample_weights", "build_sampler", "describe_weights"]

_LOGGER = get_logger(__name__)


class SamplerError(SkinFairnessError):
    """Raised when a sampling strategy cannot be constructed."""


def _cell_keys(labels: np.ndarray, groups: np.ndarray, name: SamplerName) -> np.ndarray:
    """Build the categorical key each sampling scheme balances over.

    Args:
        labels: Class index per sample.
        groups: Skin-tone group index per sample.
        name: Sampling strategy.

    Returns:
        An integer key per sample.

    Raises:
        SamplerError: If the strategy does not use weights.
    """
    if name is SamplerName.WEIGHTED_CLASS:
        return labels
    if name is SamplerName.GROUP_BALANCED:
        return groups
    if name is SamplerName.CLASS_GROUP_BALANCED:
        num_groups = int(groups.max()) + 1 if groups.size else 1
        return labels * max(num_groups, 1) + groups
    raise SamplerError(f"sampler {name.value!r} does not use per-sample weights")


def compute_sample_weights(
    labels: np.ndarray,
    groups: np.ndarray,
    config: SamplerConfig,
) -> np.ndarray:
    """Derive the per-sample sampling weight.

    Args:
        labels: Class index per sample.
        groups: Skin-tone group index per sample.
        config: Sampling policy.

    Returns:
        A float64 weight per sample, normalised to mean ``1.0`` so that changing
        the scheme does not implicitly change the number of gradient updates per
        epoch.

    Raises:
        SamplerError: If the inputs disagree in length or are empty, or if the
            strategy does not use weights.
    """
    if labels.shape[0] != groups.shape[0]:
        raise SamplerError(
            f"labels and groups must be the same length, got {labels.shape[0]} and "
            f"{groups.shape[0]}"
        )
    if labels.size == 0:
        raise SamplerError("cannot compute sampling weights for an empty dataset")

    keys = _cell_keys(labels.astype(np.int64), groups.astype(np.int64), config.name)
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)

    # Inverse frequency, tempered by alpha: alpha=1 fully balances, alpha=0 is
    # uniform. Working in log space keeps the exponentiation numerically stable
    # when a cell is three orders of magnitude rarer than the largest.
    frequency = counts.astype(np.float64) / float(keys.size)
    weights_per_key = np.exp(-config.alpha * np.log(frequency))
    weights = weights_per_key[inverse]
    weights = weights / weights.mean()

    _LOGGER.info(
        "Computed %s sampling weights over %d cell(s); weight range %.3f - %.3f "
        "(alpha=%.2f, smallest cell %d sample(s))",
        config.name.value,
        unique.size,
        float(weights.min()),
        float(weights.max()),
        config.alpha,
        int(counts.min()),
    )
    return weights


def build_sampler(
    labels: np.ndarray,
    groups: np.ndarray,
    config: SamplerConfig,
    generator: Optional[torch.Generator] = None,
) -> Optional[Sampler[int]]:
    """Construct the training sampler described by the configuration.

    Args:
        labels: Class index per sample.
        groups: Skin-tone group index per sample.
        config: Sampling policy.
        generator: Seeded generator, so the sample order is reproducible and a
            resumed run draws the same sequence.

    Returns:
        A :class:`~torch.utils.data.WeightedRandomSampler`, or ``None`` for the
        ``random`` strategy - which signals to the loader factory that ordinary
        shuffling should be used instead.

    Raises:
        SamplerError: If weights cannot be computed for the requested strategy.
    """
    if config.name is SamplerName.RANDOM:
        _LOGGER.info("Using shuffled sampling over %d sample(s)", labels.shape[0])
        return None

    weights = compute_sample_weights(labels, groups, config)
    num_samples = config.num_samples if config.num_samples is not None else int(labels.shape[0])

    return WeightedRandomSampler(
        weights=[float(value) for value in weights],
        num_samples=num_samples,
        replacement=config.replacement,
        generator=generator,
    )


def describe_weights(
    labels: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
    class_names: Tuple[str, ...],
    group_names: Tuple[str, ...],
) -> Dict[str, float]:
    """Summarise the expected sampling share of each (class, group) cell.

    This is what makes a balancing scheme auditable: it reports the distribution
    the sampler will actually produce, rather than the one the configuration
    intends.

    Args:
        labels: Class index per sample.
        groups: Skin-tone group index per sample.
        weights: Per-sample weights from :func:`compute_sample_weights`.
        class_names: Class vocabulary.
        group_names: Skin-tone group vocabulary.

    Returns:
        A mapping from ``"class | group"`` to that cell's expected share of
        drawn samples, summing to ``1.0``.
    """
    total = float(weights.sum())
    shares: Dict[str, float] = {}
    for label_index, class_name in enumerate(class_names):
        for group_index, group_name in enumerate(group_names):
            mask = (labels == label_index) & (groups == group_index)
            share = float(weights[mask].sum()) / total if total > 0 else 0.0
            shares[f"{class_name} | {group_name}"] = share
    return shares
