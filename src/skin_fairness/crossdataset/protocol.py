"""The evaluation protocol: what is held fixed across corpora, and what cannot be.

A cross-dataset number is only interpretable if everything except the corpus is
held constant. This module builds each corpus's configuration by taking its
layout and label mapping from its own YAML and *overriding* everything that must
match the training run - the label scheme, the transforms, and the whole
sensitive-attribute definition.

It also answers the two questions that decide what may honestly be reported for
a given corpus:

**How finely is skin tone annotated?** DDI records the bands 12 / 34 / 56, and
the loader maps each onto its lowest member so that one grouping code path
serves every corpus. A six-way table built on that would print "Fitzpatrick I"
for a row known only to be I *or* II. :class:`DatasetPlan` reads the loader's
declared ``tone_resolution`` and drops the six-way view for such a corpus.

**Which classes can the corpus populate?** DDI derives its diagnosis from a
boolean, so it holds no ``non-neoplastic`` samples; PASSION is almost entirely
that one class. Accuracy on a two-class corpus is not the same quantity as
accuracy on a three-class one, so the covered label space is recorded per corpus
and drives the label-space-matched comparison in
:mod:`skin_fairness.crossdataset.comparison`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from skin_fairness.config.loader import build_dataclass, compose_config_dict, config_to_dict
from skin_fairness.config.schema import DataConfig, ExperimentConfig
from skin_fairness.data.columns import LABEL, SKIN_TONE
from skin_fairness.data.registry import get_source_class
from skin_fairness.enums import SkinToneGranularity
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "CrossDatasetError",
    "DatasetPlan",
    "build_external_data_config",
    "build_plans",
    "label_space",
    "tone_resolution_of",
]

_LOGGER = get_logger(__name__)

#: The Fitzpatrick types a group-conditional analysis can use.
_VALID_TONES = (1, 2, 3, 4, 5, 6)


class CrossDatasetError(SkinFairnessError):
    """Raised when a cross-dataset evaluation cannot be set up or completed."""


def build_external_data_config(
    config: ExperimentConfig, name: str, configs_root: Optional[Path] = None
) -> DataConfig:
    """Build a ``DataConfig`` for an external evaluation corpus.

    The corpus's own YAML supplies its dataset layout and label mapping; the
    experiment supplies everything that must be *identical* across corpora for
    their metrics to be comparable.

    Four things are inherited deliberately, and getting any of them wrong makes
    the external numbers incomparable rather than merely different:

    * ``label.scheme`` - a 3-class model cannot be scored on a 9-class target.
    * ``transforms`` - a model evaluated at a different resolution, or with
      different normalisation statistics, is a different experiment.
    * ``loader`` - so batch composition and worker seeding match.
    * the whole ``sensitive_attribute`` grouping - granularity, bin definition
      and unknown sentinel. Inheriting only the granularity would let a corpus
      keep its own ``bins``, so "dark" could mean Fitzpatrick V-VI on one corpus
      and IV-VI on another while both were reported in the same table.

    Args:
        config: The experiment configuration.
        name: Dataset name, matching a file under ``configs/data/``.
        configs_root: Root of the configuration tree. ``configs`` when omitted.

    Returns:
        The constructed data configuration.

    Raises:
        ConfigError: If the dataset's YAML cannot be composed or is invalid.
    """
    root = Path(configs_root) if configs_root is not None else Path("configs")
    tree = compose_config_dict(root / "data" / f"{name}.yaml", root)

    sensitive = config.data.sensitive_attribute
    inherited = tree.setdefault("sensitive_attribute", {})
    inherited["granularity"] = sensitive.granularity.value
    inherited["bins"] = {key: list(value) for key, value in sensitive.bins.items()}
    inherited["unknown_value"] = sensitive.unknown_value
    inherited["min_group_size"] = sensitive.min_group_size

    tree.setdefault("label", {})["scheme"] = config.data.label.scheme.value
    tree["transforms"] = config_to_dict(config.data.transforms)
    tree["loader"] = config_to_dict(config.data.loader)

    # Force the role rather than trusting the corpus's own YAML. In this
    # protocol any corpus that is not the training corpus is external by
    # definition, and a stray `role: train` would make the data module cache
    # *this* corpus as the primary one - silently changing the baseline that
    # every later contamination check compares against.
    tree.setdefault("dataset", {})["role"] = "external"

    built: DataConfig = build_dataclass(DataConfig, tree)
    return built


def tone_resolution_of(dataset_name: str) -> SkinToneGranularity:
    """Report the finest skin-tone grouping a corpus's annotation supports.

    Args:
        dataset_name: Registry name of the corpus.

    Returns:
        The declared resolution, defaulting to
        :attr:`~skin_fairness.enums.SkinToneGranularity.SIX` for a corpus whose
        loader is not registered - the caller will fail later for a better
        reason than an unknown grouping.

    Note:
        The class attribute is read without instantiating the loader, so this
        question can be answered before any data file is touched.
    """
    try:
        source = get_source_class(dataset_name)
    except SkinFairnessError:
        return SkinToneGranularity.SIX
    resolution = getattr(source, "tone_resolution", SkinToneGranularity.SIX)
    return SkinToneGranularity.parse(resolution)


def label_space(frame: pd.DataFrame, class_names: Tuple[str, ...]) -> Tuple[str, ...]:
    """List the classes a prepared corpus actually populates.

    Args:
        frame: The prepared metadata table.
        class_names: The full class vocabulary.

    Returns:
        The class names present in the ground truth, in vocabulary order.

    Note:
        This is the quantity that makes a cross-corpus accuracy comparison
        honest or misleading. A corpus covering two of three classes poses an
        easier problem, so its accuracy is not comparable with a three-class
        corpus's until the reference is restricted to the same subset.
    """
    if LABEL not in frame.columns or frame.empty:
        return ()
    present = set(int(value) for value in frame[LABEL].unique())
    return tuple(name for index, name in enumerate(class_names) if index in present)


@dataclass
class DatasetPlan:
    """What will be evaluated for one corpus, and what may be reported for it.

    Attributes:
        name: Registry name of the corpus.
        data_config: The configuration it will be prepared with.
        is_reference: Whether this is the training corpus, against which the
            external corpora are compared.
        tone_resolution: The finest grouping its annotation supports.
        schemes: Grouping scheme keys that may be reported for it.
        suppressed_schemes: Scheme keys withheld, mapped to the reason.
        available: Whether the corpus could be located on disk.
        skip_reason: Why it was skipped, when it was.
    """

    name: str
    data_config: DataConfig
    is_reference: bool = False
    tone_resolution: SkinToneGranularity = SkinToneGranularity.SIX
    schemes: Tuple[str, ...] = ()
    suppressed_schemes: Dict[str, str] = field(default_factory=dict)
    available: bool = True
    skip_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the plan.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "dataset": self.name,
            "role": "reference" if self.is_reference else "external",
            "tone_resolution": self.tone_resolution.value,
            "schemes_reported": list(self.schemes),
            "schemes_suppressed": dict(self.suppressed_schemes),
            "available": self.available,
            "skip_reason": self.skip_reason,
        }


def _scheme_availability(
    dataset_name: str, resolution: SkinToneGranularity
) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    """Decide which grouping schemes may be reported for a corpus.

    Args:
        dataset_name: Registry name of the corpus.
        resolution: The corpus's declared tone resolution.

    Returns:
        A ``(reported, suppressed)`` pair.
    """
    if resolution is SkinToneGranularity.SIX:
        return ("fitzpatrick_six", "fitzpatrick_binned"), {}

    reason = (
        f"{dataset_name} records skin tone only as a pre-binned band, so each row is mapped "
        "onto its band's lowest Fitzpatrick type. A per-type table would report a precision "
        "the annotation does not have."
    )
    return ("fitzpatrick_binned",), {"fitzpatrick_six": reason}


def build_plans(
    config: ExperimentConfig,
    *,
    configs_root: Optional[Path] = None,
    datasets: Optional[List[str]] = None,
    include_reference: bool = True,
) -> List[DatasetPlan]:
    """Build the evaluation plan for every corpus in the protocol.

    Args:
        config: The experiment configuration.
        configs_root: Root of the configuration tree.
        datasets: External corpora to evaluate. Defaults to
            ``evaluation.external_datasets``.
        include_reference: Include the training corpus as the comparison
            baseline. Every reported drop is measured against it, so it is only
            excluded when re-rendering a report from cached results.

    Returns:
        The plans, reference corpus first.

    Raises:
        CrossDatasetError: If a named corpus has no configuration file.
    """
    plans: List[DatasetPlan] = []

    if include_reference:
        reference_name = config.data.dataset.name
        plans.append(
            DatasetPlan(
                name=reference_name,
                data_config=config.data,
                is_reference=True,
                tone_resolution=tone_resolution_of(reference_name),
                schemes=_scheme_availability(reference_name, tone_resolution_of(reference_name))[0],
                suppressed_schemes=_scheme_availability(
                    reference_name, tone_resolution_of(reference_name)
                )[1],
            )
        )

    names = datasets if datasets is not None else list(config.evaluation.external_datasets)
    for name in names:
        if name == config.data.dataset.name and include_reference:
            _LOGGER.warning(
                "Skipping %r in the external list: it is the training corpus and is already "
                "evaluated as the reference",
                name,
            )
            continue
        try:
            data_config = build_external_data_config(config, name, configs_root)
        except SkinFairnessError as error:
            raise CrossDatasetError(
                f"could not build the evaluation configuration for {name!r}: {error}"
            ) from error

        resolution = tone_resolution_of(name)
        schemes, suppressed = _scheme_availability(name, resolution)
        plans.append(
            DatasetPlan(
                name=name,
                data_config=data_config,
                is_reference=False,
                tone_resolution=resolution,
                schemes=schemes,
                suppressed_schemes=suppressed,
            )
        )

    if not plans:
        raise CrossDatasetError(
            "no corpus to evaluate. Populate evaluation.external_datasets, or pass --dataset."
        )
    return plans


def tone_coverage(frame: pd.DataFrame) -> Dict[str, int]:
    """Count the usable Fitzpatrick annotations in a prepared corpus.

    Args:
        frame: The prepared metadata table.

    Returns:
        A mapping from ``"fitzpatrick_<n>"`` to its count, plus ``"unknown"``.

    Note:
        Reported per corpus because an external result rests on the size of its
        smallest group, not on the size of the corpus.
    """
    counts: Dict[str, int] = {f"fitzpatrick_{tone}": 0 for tone in _VALID_TONES}
    counts["unknown"] = 0
    if SKIN_TONE not in frame.columns:
        return counts

    tones = frame[SKIN_TONE].to_numpy()
    for tone in _VALID_TONES:
        counts[f"fitzpatrick_{tone}"] = int((tones == tone).sum())
    counts["unknown"] = int((~np.isin(tones, _VALID_TONES)).sum())
    return counts


def describe_role(plan: DatasetPlan) -> str:
    """Render a corpus's role for a report heading.

    Args:
        plan: The dataset plan.

    Returns:
        ``"training corpus"`` or ``"external"``.
    """
    if plan.is_reference:
        return "training corpus"
    return str(plan.data_config.dataset.role)
