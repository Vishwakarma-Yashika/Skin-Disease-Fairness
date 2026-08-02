"""DataLoader construction.

Every ``DataLoader`` setting the requirements name - ``num_workers``,
``pin_memory``, ``persistent_workers``, ``prefetch_factor``, ``drop_last`` -
comes from ``data.loader`` in YAML.  Two of them cannot be passed through
verbatim, and the derived properties added in Milestone 1 handle that:
``persistent_workers=True`` is rejected by PyTorch when ``num_workers=0``, and
``prefetch_factor`` must be ``None`` in the same situation.  Both are common on
Colab, where a CPU-only debugging session runs with no workers.

Reproducibility is enforced here too, and it takes more than seeding the global
RNGs. Albumentations 2.x keeps private generators inside each ``Compose``, so
``seed_worker`` alone leaves augmentation unseeded. :func:`_worker_init` therefore
seeds the global streams *and* reseeds the worker's copy of the pipeline from
``torch.initial_seed()``, which PyTorch derives from the DataLoader's generator.
That yields all three properties at once:

* reproducible - the whole chain descends from ``config.seed``;
* decorrelated - each worker draws a different augmentation stream;
* non-repeating - the stream advances every epoch instead of replaying.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader

from skin_fairness.config.schema import DataLoaderConfig, SamplerConfig
from skin_fairness.data.collate import collate_samples
from skin_fairness.data.dataset import SkinDiseaseDataset
from skin_fairness.data.samplers import build_sampler
from skin_fairness.data.transforms import reseed_pipeline
from skin_fairness.enums import SplitName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.seed import derive_seed, make_generator, seed_worker

__all__ = ["LoaderError", "build_dataloader"]

_LOGGER = get_logger(__name__)


class LoaderError(SkinFairnessError):
    """Raised when a DataLoader cannot be constructed."""


def _worker_init(worker_id: int) -> None:
    """Seed every random stream a DataLoader worker touches.

    Args:
        worker_id: Index of the worker, supplied by PyTorch.

    Note:
        ``torch.initial_seed()`` inside a worker is derived by PyTorch from the
        DataLoader's generator and the epoch, so deriving the Albumentations
        seed from it makes the augmentation stream reproducible from
        ``config.seed`` while still differing across workers and across epochs.
    """
    seed_worker(worker_id)

    info = torch.utils.data.get_worker_info()
    if info is None:  # pragma: no cover - only reachable outside a worker
        return
    transform = getattr(info.dataset, "transform", None)
    reseed_pipeline(transform, derive_seed(int(torch.initial_seed()), "albumentations", worker_id))


def build_dataloader(
    dataset: SkinDiseaseDataset,
    loader_config: DataLoaderConfig,
    split: SplitName,
    *,
    sampler_config: Optional[SamplerConfig] = None,
    seed: int = 42,
    drop_last: Optional[bool] = None,
) -> DataLoader:
    """Build the DataLoader for one split.

    Args:
        dataset: The dataset to iterate.
        loader_config: ``DataLoader`` settings from ``data.loader``.
        split: Which split this loader serves. Training shuffles or samples;
            validation and test iterate in a fixed order so that saved
            predictions align across runs.
        sampler_config: Sampling policy. Used for the training split only;
            omitted or ``None`` falls back to shuffling.
        seed: Experiment seed. A distinct sub-seed is derived per split so the
            splits do not share an RNG stream.
        drop_last: Override for ``loader_config.drop_last``. Ignored outside the
            training split - dropping an incomplete evaluation batch would
            silently discard samples from the metrics, and the discarded tail is
            not distributed evenly across skin tones.

    Returns:
        The constructed loader.

    Raises:
        LoaderError: If the dataset is empty, or if the configuration would
            produce no batches at all.
    """
    if len(dataset) == 0:
        raise LoaderError(
            f"the {split.value!r} split contains no samples. Check the split fractions in "
            "data.split and the validation report for rows dropped during harmonisation."
        )

    is_train = split is SplitName.TRAIN
    batch_size = loader_config.batch_size if is_train else loader_config.resolved_eval_batch_size
    effective_drop_last = (
        (loader_config.drop_last if drop_last is None else drop_last) if is_train else False
    )

    if is_train and effective_drop_last and len(dataset) < batch_size:
        raise LoaderError(
            f"the training split holds {len(dataset)} sample(s), fewer than the batch size "
            f"{batch_size}, and drop_last is enabled, so no batch would ever be produced. "
            "Reduce data.loader.batch_size or set data.loader.drop_last=false."
        )

    if is_train and not effective_drop_last and len(dataset) % batch_size == 1:
        # Batch normalisation cannot compute a batch statistic from one sample
        # and raises mid-epoch. The tail batch is a single sample exactly when
        # the split size is one more than a multiple of the batch size, which is
        # easy to hit and produces a crash hours into a run.
        _LOGGER.warning(
            "the %s split has %d sample(s) and batch_size=%d, so the final batch would hold a "
            "single sample and batch normalisation would fail. Enabling drop_last for this "
            "loader; set data.loader.batch_size differently to keep every sample.",
            split.value,
            len(dataset),
            batch_size,
        )
        effective_drop_last = True

    sampler = None
    if is_train and sampler_config is not None:
        sampler = build_sampler(
            labels=dataset.labels,
            groups=dataset.groups,
            config=sampler_config,
            generator=make_generator(derive_seed(seed, "sampler", split.value)),
        )

    generator: Optional[torch.Generator] = None
    shuffle = False
    if is_train:
        generator = make_generator(derive_seed(seed, "loader", split.value))
        shuffle = sampler is None

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=loader_config.num_workers,
        collate_fn=collate_samples,
        pin_memory=loader_config.pin_memory,
        drop_last=effective_drop_last,
        persistent_workers=loader_config.effective_persistent_workers,
        prefetch_factor=loader_config.effective_prefetch_factor,
        timeout=loader_config.timeout if loader_config.num_workers > 0 else 0,
        worker_init_fn=_worker_init,
        generator=generator,
    )

    _LOGGER.info(
        "Built %s loader: %d sample(s), batch_size=%d, workers=%d, shuffle=%s, sampler=%s, "
        "drop_last=%s, pin_memory=%s -> %d batch(es)",
        split.value,
        len(dataset),
        batch_size,
        loader_config.num_workers,
        shuffle,
        type(sampler).__name__ if sampler is not None else "none",
        effective_drop_last,
        loader_config.pin_memory,
        len(loader),
    )
    return loader
