r"""Evaluate one checkpoint across every configured corpus.

This is the Milestone 6 command. It loads a single set of weights, scores them
on the training corpus's held-out test split and on every external corpus under
identical preprocessing, compares the results, and writes the baseline that
fairness-aware methods will later be measured against.

It never trains, never fine-tunes and never tunes a threshold per corpus. A
corpus that cannot be located is skipped with its reason recorded rather than
aborting the run, so one undownloaded dataset does not discard the corpora that
are present.

Example:
    Evaluate the best checkpoint of the most recent run::

        python -m skin_fairness.cli.cross_dataset \
            configs/experiment/baseline_efficientnet_b0_three_class.yaml

    Evaluate a specific checkpoint into a chosen directory::

        python -m skin_fairness.cli.cross_dataset \
            configs/experiment/baseline_efficientnet_b0_three_class.yaml \
            --checkpoint outputs/.../checkpoints/best.ckpt \
            --output results/baseline_cross_dataset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from skin_fairness._version import __version__
from skin_fairness.config import ExperimentConfig, load_config
from skin_fairness.crossdataset.comparison import compare, master_table
from skin_fairness.crossdataset.evaluator import CrossDatasetEvaluator
from skin_fairness.crossdataset.plots import render_cross_dataset_figures
from skin_fairness.crossdataset.protocol import CrossDatasetError
from skin_fairness.crossdataset.reports import wandb_payload, write_cross_dataset_reports
from skin_fairness.crossdataset.summary import summarise
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.training.checkpoint import CheckpointManager
from skin_fairness.utils.logging import get_logger, log_key_values, log_section, setup_logging
from skin_fairness.utils.paths import PathResolver
from skin_fairness.utils.seed import seed_everything
from skin_fairness.utils.wandb_logger import WandbLogger

__all__ = ["main", "build_parser"]

_LOGGER = get_logger(__name__)

#: Where the baseline is written when no destination is given. Fixed by the
#: milestone specification so that a reader of the repository finds it without
#: knowing which run produced it.
DEFAULT_OUTPUT = Path("results") / "baseline_cross_dataset"


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="skin-fairness-cross-dataset",
        description="Evaluate one checkpoint across every configured dataset.",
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
        "--checkpoint",
        type=Path,
        default=None,
        help="checkpoint to evaluate; the best checkpoint of the most recent run when omitted",
    )
    parser.add_argument(
        "--run",
        type=Path,
        default=None,
        help="run directory to take the checkpoint from",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        metavar="NAME",
        help="external corpus to evaluate, repeatable; defaults to evaluation.external_datasets",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"destination directory; {DEFAULT_OUTPUT.as_posix()} when omitted",
    )
    parser.add_argument(
        "--scheme",
        default="fitzpatrick_binned",
        help="grouping scheme the headline fairness columns are read from",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=200,
        help="bootstrap resamples per side for the difference intervals; 0 disables them",
    )
    parser.add_argument("--no-figures", action="store_true", help="skip figure rendering")
    parser.add_argument(
        "--no-contamination-check",
        action="store_true",
        help="skip the train/external overlap check (not recommended: the check is what "
        "establishes that an external number measures generalisation)",
    )
    parser.add_argument(
        "--no-mount", action="store_true", help="never mount Google Drive while resolving paths"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _resolve_checkpoint(
    config: ExperimentConfig,
    resolver: PathResolver,
    checkpoint: Optional[Path],
    run: Optional[Path],
) -> Path:
    """Locate the checkpoint to evaluate.

    Args:
        config: The experiment configuration.
        resolver: Path resolver.
        checkpoint: Explicit checkpoint path, if given.
        run: Explicit run directory, if given.

    Returns:
        The checkpoint path.

    Raises:
        CrossDatasetError: If no checkpoint can be located.
    """
    if checkpoint is not None:
        return Path(checkpoint)

    dirname = config.training.checkpoint.dirname

    if run is not None:
        directory = Path(run) / dirname
        manager = CheckpointManager(config.training.checkpoint, directory)
        if not manager.best_path.is_file():
            raise CrossDatasetError(
                f"no {manager.best_path.name} in {directory}. Pass --checkpoint explicitly."
            )
        return manager.best_path

    latest = resolver.find_latest_run(config)
    if latest is None:
        raise CrossDatasetError(
            f"no run directory found for experiment {config.name!r} under "
            f"{resolver.output_root}. Train a model first, or pass --checkpoint."
        )
    manager = CheckpointManager(config.training.checkpoint, latest.checkpoints)
    if not manager.best_path.is_file():
        raise CrossDatasetError(
            f"the most recent run {latest.root} has no {manager.best_path.name}. "
            "Pass --checkpoint explicitly."
        )
    _LOGGER.info("Evaluating the best checkpoint of the most recent run: %s", manager.best_path)
    return manager.best_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the cross-dataset evaluation command.

    Args:
        argv: Command-line arguments. ``sys.argv[1:]`` is used when omitted.

    Returns:
        ``0`` on success, ``1`` when the evaluation could not be produced, and
        ``2`` when it completed but an external corpus is contaminated - a
        distinct code, because those results exist but must not be reported as
        external validation.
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
    output = Path(args.output) if args.output else DEFAULT_OUTPUT

    try:
        checkpoint = _resolve_checkpoint(config, resolver, args.checkpoint, args.run)
    except SkinFairnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    setup_logging(config.logging, log_dir=output / "logs")
    log_section(_LOGGER, f"cross-dataset baseline: {config.name}")
    log_key_values(
        _LOGGER,
        {
            "checkpoint": str(checkpoint),
            "output": str(output),
            "reference": config.data.dataset.name,
            "external": args.dataset or list(config.evaluation.external_datasets),
            "classes": list(config.class_names),
            "grouping": args.scheme,
            "bootstrap": f"{args.bootstrap} resample(s) per side",
        },
    )

    wandb = WandbLogger(config)
    wandb.start(run_name=f"{config.name}-cross-dataset", run_dir=output, tags=["cross-dataset"])

    try:
        evaluator = CrossDatasetEvaluator(
            config,
            checkpoint,
            resolver=resolver,
            configs_root=args.configs_root,
            datasets=args.dataset or None,
            check_contamination=not args.no_contamination_check,
        )
        result = evaluator.run()
    except SkinFairnessError as error:
        wandb.finish(exit_code=1)
        print(f"error: {error}", file=sys.stderr)
        return 1

    report = compare(result, bootstrap_samples=max(args.bootstrap, 0))
    summary = summarise(result, report, scheme=args.scheme)

    written: List[Path] = list(
        write_cross_dataset_reports(result, report, summary, output, scheme=args.scheme)
    )
    figures: List[Path] = []
    if not args.no_figures:
        figures = render_cross_dataset_figures(
            result,
            report,
            output / "figures",
            scheme=args.scheme,
            dpi=config.data.reports.figure_dpi,
        )
        written.extend(figures)

    wandb.log(wandb_payload(result, report))
    wandb.update_summary(wandb_payload(result, report))
    wandb.log_table("cross_dataset/master", master_table(result, scheme=args.scheme))
    for path in figures:
        if path.suffix.lower() == ".png":
            wandb.log_image(f"cross_dataset/{path.stem}", path, caption=path.stem)
    wandb.log_artifact(output, name=f"{config.name}-cross-dataset", artifact_type="evaluation")
    wandb.finish()

    log_section(_LOGGER, "done")
    print(f"Cross-dataset baseline: {output}  ({len(written)} file(s))")
    print()
    print(summary.text)

    contaminated = [item.name for item in result.externals if item.contaminated]
    if contaminated:
        print(
            f"\nWARNING: {', '.join(contaminated)} share images with the training corpus; "
            "their numbers are not external validation.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
