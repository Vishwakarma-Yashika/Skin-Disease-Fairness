"""Prepare, validate and report on the datasets named by an experiment.

Run this once per dataset download. It harmonises the metadata, detects
near-duplicates, runs every data-quality check, computes the split, and writes
the reports and figures - all before any GPU time is committed.

Example:
    Prepare the primary corpus and its external evaluation sets::

        python -m skin_fairness.cli.prepare_data
            configs/experiment/baseline_resnet50_three_class.yaml --external

    Perform a thorough one-off check of a fresh download::

        python -m skin_fairness.cli.prepare_data
            configs/experiment/baseline_resnet50_three_class.yaml
            -o data.validation.verify_images_decodable=true
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from skin_fairness._version import __version__
from skin_fairness.config import (
    ExperimentConfig,
    build_dataclass,
    compose_config_dict,
    config_to_dict,
    find_configs_root,
    load_config,
)
from skin_fairness.config.schema import DataConfig
from skin_fairness.data import SkinDataModule
from skin_fairness.data.contamination import ContaminationReport, summarise_contamination
from skin_fairness.data.datamodule import PreparedDataset
from skin_fairness.enums import SplitName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger, log_key_values, log_section, setup_logging
from skin_fairness.utils.paths import PathResolver
from skin_fairness.utils.seed import seed_everything

__all__ = ["main", "build_parser"]

_LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="skin-fairness-prepare-data",
        description="Harmonise, validate, split and report on the configured datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("config", type=Path, help="path to an experiment YAML file")
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted-path override, repeatable",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=None,
        help="root of the configuration tree; inferred from the config path when omitted",
    )
    parser.add_argument(
        "--external",
        action="store_true",
        help="also prepare the corpora listed in evaluation.external_datasets",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        metavar="NAME",
        help="prepare only this dataset (a name under configs/data/)",
    )
    parser.add_argument(
        "--no-reports",
        action="store_true",
        help="skip writing reports and figures",
    )
    parser.add_argument(
        "--no-mount",
        action="store_true",
        help="never mount Google Drive while resolving paths",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="record validation failures and carry on instead of aborting",
    )
    parser.add_argument(
        "--check-loaders",
        action="store_true",
        help="build every DataLoader and pull one batch, verifying the pipeline end to end",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _external_data_config(
    config: ExperimentConfig, name: str, configs_root: Optional[Path]
) -> DataConfig:
    """Build a ``DataConfig`` for an external evaluation corpus.

    The corpus's own YAML supplies its dataset layout and label mapping; the
    experiment supplies everything that must be *identical* across corpora for
    their metrics to be comparable.

    Three things are inherited deliberately, and getting any of them wrong makes
    the external numbers incomparable rather than merely different:

    * ``label.scheme`` - a 3-class model cannot be scored on a 9-class target.
    * ``transforms`` - a model evaluated at a different resolution is a
      different experiment.
    * the whole ``sensitive_attribute`` grouping - granularity, bin definition
      and unknown sentinel. Inheriting only the granularity would let a corpus
      keep its own ``bins``, so "dark" could mean Fitzpatrick V-VI on one corpus
      and IV-VI on another while both were reported in the same table.

    Args:
        config: The experiment configuration.
        name: Dataset name, matching a file under ``configs/data/``.
        configs_root: Root of the configuration tree.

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

    built: DataConfig = build_dataclass(DataConfig, tree)
    return built


def _log_summary(prepared: PreparedDataset) -> None:
    """Write the headline numbers for a prepared corpus to the run log.

    Args:
        prepared: The preparation result.
    """
    statistics = prepared.statistics
    log_key_values(
        _LOGGER,
        {
            "rows in source": f"{statistics.num_rows_raw:,}",
            "usable rows": f"{statistics.num_rows_usable:,} "
            f"({statistics.retention_rate:.1%} retained)",
            "dropped: unmapped diagnosis": f"{prepared.dropped_unmapped_label:,}",
            "dropped: unusable skin tone": f"{prepared.dropped_unknown_group:,}",
            "dropped: duplicates": f"{prepared.duplicates.num_dropped:,}",
            "duplicate clusters": f"{prepared.duplicates.num_clusters:,}",
            "conflicting clusters": f"{len(prepared.duplicates.conflicting_clusters):,}",
            "class counts": statistics.class_distribution.counts,
            "class imbalance": f"{statistics.class_distribution.imbalance_ratio:.2f}x",
            "skin-tone counts": statistics.group_distribution.counts,
            "skin-tone imbalance": f"{statistics.group_distribution.imbalance_ratio:.2f}x",
            "empty cells": statistics.empty_cells or "none",
            "split counts": statistics.split_counts or "n/a (external corpus)",
            "validation": f"{len(prepared.validation.errors)} error(s), "
            f"{len(prepared.validation.warnings)} warning(s)",
        },
        title=f"summary: {prepared.name}",
    )


def _check_loaders(module: SkinDataModule) -> Dict[str, Any]:
    """Build every loader and pull one batch from each.

    Args:
        module: The prepared data module.

    Returns:
        A mapping from split name to a description of the batch produced, or to
        the error encountered. This is the end-to-end proof that the pipeline
        works: metadata to tensor, including image decoding and augmentation.
    """
    outcome: Dict[str, Any] = {}
    for split in SplitName:
        try:
            loader = module.dataloader(split)
            batch = next(iter(loader))
        except (SkinFairnessError, StopIteration, RuntimeError) as error:
            outcome[split.value] = f"FAILED: {type(error).__name__}: {error}"
            _LOGGER.error("Loader check failed for %s: %s", split.value, error)
            continue
        outcome[split.value] = {
            "batches": len(loader),
            "batch_size": batch.batch_size,
            "images": list(batch.images.shape),
            "dtype": str(batch.images.dtype),
            "labels": sorted({int(v) for v in batch.labels.tolist()}),
            "groups": sorted({int(v) for v in batch.groups.tolist()}),
        }
        _LOGGER.info("Loader check %s: %s", split.value, outcome[split.value])
    return outcome


def _resolve_targets(
    config: ExperimentConfig, args: argparse.Namespace
) -> List[Tuple[str, Optional[DataConfig]]]:
    """Decide which corpora to prepare.

    Args:
        config: The experiment configuration.
        args: Parsed command-line arguments.

    Returns:
        ``(name, data_config)`` pairs. A ``None`` configuration means the
        experiment's own primary dataset.
    """
    if args.only:
        if args.only == config.data.dataset.name:
            return [(config.data.dataset.name, None)]
        return [(args.only, _external_data_config(config, args.only, args.configs_root))]

    targets: List[Tuple[str, Optional[DataConfig]]] = [(config.data.dataset.name, None)]
    if args.external:
        for name in config.evaluation.external_datasets:
            targets.append((name, _external_data_config(config, name, args.configs_root)))
    return targets


def _check_contamination(
    module: SkinDataModule,
    prepared: Dict[str, PreparedDataset],
    configs: Dict[str, DataConfig],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Check every external corpus for images shared with the training corpus.

    Args:
        module: The data module, with the primary corpus already prepared.
        prepared: Corpora that were successfully prepared, keyed by name. They
            are reused rather than re-prepared, so the check costs only the
            fingerprinting.
        configs: Data configurations for the external corpora, keyed by name.
        args: Parsed command-line arguments.

    Returns:
        A JSON-serialisable summary, and writes the matched pairs to the
        external corpus's report directory.

    Note:
        Overlap between Fitzpatrick17k and an external evaluation corpus would
        make that evaluation partly a training-set score. It is reported, never
        silently removed - deleting the overlap changes what the external metric
        measures, and that is a disclosure decision.
    """
    try:
        primary_name = module.prepared.name
    except SkinFairnessError:
        # Reachable via ``--only <external>``, where the training corpus was
        # never prepared and there is therefore nothing to compare against.
        _LOGGER.info(
            "Skipping the contamination check: the training corpus was not prepared in this run"
        )
        return {"skipped": "training corpus not prepared"}

    summaries: Dict[str, Any] = {}
    reports: List[ContaminationReport] = []
    for name, external in prepared.items():
        if name == primary_name:
            continue
        try:
            report = module.check_contamination(external, data_config=configs.get(name))
        except SkinFairnessError as error:
            summaries[name] = f"FAILED: {error}"
            _LOGGER.error("Contamination check failed for %s: %s", name, error)
            continue

        reports.append(report)
        summaries[name] = report.to_dict()
        if report.matches and not args.no_reports:
            destination = module.report_dir(name) / "contamination.csv"
            destination.parent.mkdir(parents=True, exist_ok=True)
            report.to_frame().to_csv(destination, index=False, encoding="utf-8")
            print(
                f"CONTAMINATION in {name}: {report.num_contaminated} of "
                f"{report.external_images} image(s) also appear in {primary_name} "
                f"-> {destination}"
            )

    return {"per_dataset": summaries, **summarise_contamination(reports)}


def _prepare_targets(
    module: SkinDataModule,
    targets: Sequence[Tuple[str, Optional[DataConfig]]],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[str], Dict[str, PreparedDataset]]:
    """Prepare every requested corpus, recording failures rather than aborting.

    Args:
        module: The data module.
        targets: Corpora to prepare.
        args: Parsed command-line arguments.

    Returns:
        An ``(outcomes, failures, prepared)`` triple. Continuing after one corpus
        fails is deliberate: a single mis-configured external dataset should not
        hide the state of the others.
    """
    outcomes: Dict[str, Any] = {}
    failures: List[str] = []
    results: Dict[str, PreparedDataset] = {}

    for name, data_config in targets:
        try:
            prepared = module.prepare(
                dataset_config=data_config,
                write_reports_to_disk=not args.no_reports,
                raise_on_validation_error=not args.continue_on_error,
            )
        except SkinFairnessError as error:
            failures.append(name)
            outcomes[name] = f"FAILED: {error}"
            _LOGGER.error("Preparation failed for %s: %s", name, error)
            print(f"error preparing {name}: {error}", file=sys.stderr)
            continue

        results[name] = prepared
        _log_summary(prepared)
        outcomes[name] = module.summary() if data_config is None else prepared.statistics.to_dict()
        if not args.no_reports:
            print(f"Reports for {name}: {module.report_dir(name)}")

    return outcomes, failures, results


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the data preparation command.

    Args:
        argv: Command-line arguments. ``sys.argv[1:]`` is used when omitted.

    Returns:
        ``0`` when every requested dataset was prepared, ``1`` otherwise.
    """
    args = build_parser().parse_args(argv)
    setup_logging()

    try:
        config = load_config(args.config, overrides=args.override, configs_root=args.configs_root)
    except SkinFairnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    seed_everything(config.seed)
    resolver = PathResolver(config.paths, mount=False if args.no_mount else None)
    setup_logging(config.logging, log_dir=resolver.output_root / "logs")

    log_section(_LOGGER, f"data preparation: {config.name}")
    log_key_values(
        _LOGGER,
        {
            **resolver.to_dict(),
            "label scheme": config.data.label.scheme.value,
            "classes": list(config.class_names),
            "skin-tone granularity": config.data.sensitive_attribute.granularity.value,
            "groups": list(config.group_names),
            "seed": config.seed,
        },
    )

    module = SkinDataModule(config, resolver=resolver)
    # Resolve the configuration tree from the experiment file rather than the
    # working directory, so the command behaves identically wherever it is run.
    args.configs_root = args.configs_root or find_configs_root(Path(args.config))
    try:
        targets = _resolve_targets(config, args)
    except SkinFairnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    outcomes, failures, prepared = _prepare_targets(module, targets, args)

    external_configs = {name: cfg for name, cfg in targets if cfg is not None}
    if external_configs and not failures:
        log_section(_LOGGER, "cross-corpus contamination")
        outcomes["contamination"] = _check_contamination(module, prepared, external_configs, args)

    if args.check_loaders and not failures:
        log_section(_LOGGER, "loader check")
        outcomes["loaders"] = _check_loaders(module)

    log_section(_LOGGER, "done")
    print(json.dumps(outcomes, indent=2, default=str))

    if failures:
        print(f"\n{len(failures)} dataset(s) failed: {failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
