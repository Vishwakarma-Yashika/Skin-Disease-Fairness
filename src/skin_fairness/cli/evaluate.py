r"""Measure fairness across skin tones for a finished training run.

This command reads the predictions a run already wrote and produces the fairness
report. It never loads a model and never retrains: every quantity it needs -
the target, the prediction, the class probabilities and the raw Fitzpatrick type
of each sample - was recorded by the training run for exactly this purpose.

That separation matters in practice. A fairness analysis is re-run far more
often than a model is trained: to add a metric, to change the positive class, to
compare groupings. Coupling it to training would make each of those cost GPU
hours and, worse, would make the numbers non-comparable across attempts.

Example:
    Evaluate the test split of the most recent run::

        python -m skin_fairness.cli.evaluate
            configs/experiment/baseline_efficientnet_b0_three_class.yaml

    Evaluate a specific run and split::

        python -m skin_fairness.cli.evaluate
            configs/experiment/baseline_efficientnet_b0_three_class.yaml
            --run outputs/skin-disease-fairness/my-run --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from skin_fairness._version import __version__
from skin_fairness.config import ExperimentConfig, load_config
from skin_fairness.enums import SplitName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.fairness.evaluator import (
    FairnessEvaluationError,
    FairnessEvaluator,
    FairnessReport,
    load_predictions,
)
from skin_fairness.fairness.plots import render_fairness_figures
from skin_fairness.fairness.reports import write_fairness_reports
from skin_fairness.utils.logging import get_logger, log_key_values, log_section, setup_logging
from skin_fairness.utils.paths import PathResolver, RunPaths
from skin_fairness.utils.seed import seed_everything
from skin_fairness.utils.wandb_logger import WandbLogger

__all__ = ["main", "build_parser"]

_LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="skin-fairness-evaluate",
        description="Measure fairness across skin tones for a finished run.",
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
        "--run",
        type=Path,
        default=None,
        help="run directory to evaluate; the most recent matching run when omitted",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="evaluate this predictions CSV directly, bypassing run discovery",
    )
    parser.add_argument(
        "--split",
        action="append",
        default=[],
        choices=[item.value for item in SplitName],
        help="split(s) to evaluate; defaults to val and test",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="directory for the fairness artefacts; <run>/fairness when omitted",
    )
    parser.add_argument("--no-figures", action="store_true", help="skip figure rendering")
    parser.add_argument(
        "--no-mount", action="store_true", help="never mount Google Drive while resolving paths"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _resolve_run(
    config: ExperimentConfig, resolver: PathResolver, requested: Optional[Path]
) -> RunPaths:
    """Locate the run directory to evaluate.

    Args:
        config: The experiment configuration.
        resolver: Path resolver.
        requested: Explicit run directory, if given.

    Returns:
        The run directory layout.

    Raises:
        FairnessEvaluationError: If no run directory can be found.
    """
    if requested is not None:
        path = Path(requested)
        if not path.is_dir():
            raise FairnessEvaluationError(f"run directory not found: {path}")
        return RunPaths.build(path, config.training.checkpoint.dirname)

    existing = resolver.find_latest_run(config)
    if existing is None:
        raise FairnessEvaluationError(
            f"no run directory found for experiment {config.name!r} under "
            f"{resolver.output_root}. Train a model first, or pass --run."
        )
    _LOGGER.info("Evaluating the most recent run: %s", existing.root)
    return existing


def _evaluate_split(
    evaluator: FairnessEvaluator,
    path: Path,
    split: str,
    context: Dict[str, Any],
) -> tuple[FairnessReport, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Evaluate one split's predictions.

    Args:
        evaluator: The fairness evaluator.
        path: Predictions CSV.
        split: Split name.
        context: Provenance recorded with the report.

    Returns:
        A ``(report, targets, probabilities, codes_by_scheme)`` tuple, where the
        extra arrays feed the ROC figure.
    """
    frame = load_predictions(path)
    report = evaluator.evaluate_frame(frame, split=split, context=context)

    tones = frame["skin_tone"].to_numpy()
    usable = np.isin(tones, [1, 2, 3, 4, 5, 6])
    targets = frame["target"].to_numpy()[usable]
    probabilities = frame[[f"prob_{name}" for name in evaluator.class_names]].to_numpy()[usable]
    codes = {scheme.key: scheme.assign(tones[usable]) for scheme in evaluator.schemes}
    return report, targets, probabilities, codes


def _resolve_sources(
    args: argparse.Namespace, config: ExperimentConfig, resolver: PathResolver
) -> Tuple[Dict[str, Path], Path]:
    """Decide which predictions files to evaluate and where to write the results.

    Args:
        args: Parsed command-line arguments.
        config: The experiment configuration.
        resolver: Path resolver, used to find the most recent run.

    Returns:
        A ``(sources, output)`` pair mapping split name to predictions path, and
        the directory the artefacts belong in.

    Raises:
        FairnessEvaluationError: If no run directory can be found.
    """
    if args.predictions is not None:
        sources = {args.split[0] if args.split else "test": Path(args.predictions)}
        output = Path(args.output) if args.output else Path(args.predictions).parent
        return sources, output

    run = _resolve_run(config, resolver, args.run)
    splits = args.split or [SplitName.VAL.value, SplitName.TEST.value]
    sources = {name: run.predictions / f"predictions_{name}.csv" for name in splits}
    output = Path(args.output) if args.output else run.root / "fairness"
    return sources, output


def _summarise(reports: Dict[str, FairnessReport], output: Path, written: int) -> None:
    """Print the headline disparities to standard output.

    Args:
        reports: The reports produced, keyed by split.
        output: Directory the artefacts were written to.
        written: Number of files written.
    """
    print(f"Fairness artefacts: {output}  ({written} file(s))")
    for split, report in reports.items():
        for scheme in report.schemes:
            headline = {
                name: round(value.value, 4)
                for name, value in scheme.metrics.items()
                if np.isfinite(value.value)
            }
            print(f"  {split} / {scheme.scheme.key}: {json.dumps(headline)}")
            if scheme.significant:
                print(f"    interval excludes zero: {scheme.significant}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the fairness evaluation command.

    Args:
        argv: Command-line arguments. ``sys.argv[1:]`` is used when omitted.

    Returns:
        ``0`` on success, ``1`` when no split could be evaluated.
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

    try:
        sources, output = _resolve_sources(args, config, resolver)
    except SkinFairnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    setup_logging(config.logging, log_dir=output / "logs")
    log_section(_LOGGER, f"fairness evaluation: {config.name}")
    log_key_values(
        _LOGGER,
        {
            "output": str(output),
            "classes": list(config.class_names),
            "positive classes": list(config.fairness.positive_classes),
            "metrics": [item.value for item in config.fairness.metrics],
            "bootstrap": f"{config.fairness.bootstrap_samples} resample(s) at "
            f"{config.fairness.bootstrap_confidence:.0%}",
            "reference group": config.fairness.reference_group or "largest group",
        },
    )

    evaluator = FairnessEvaluator(config)
    wandb = WandbLogger(config)
    wandb.start(run_name=f"{config.name}-fairness", run_dir=output, tags=["fairness"])

    written: List[Path] = []
    reports: Dict[str, FairnessReport] = {}
    failures: List[str] = []

    for split, path in sources.items():
        if not path.is_file():
            _LOGGER.warning("Skipping %s: no predictions at %s", split, path)
            continue
        try:
            report, targets, probabilities, codes = _evaluate_split(
                evaluator,
                path,
                split,
                context={
                    "experiment": config.name,
                    "backbone": config.model.backbone,
                    "predictions": str(path),
                    "label_scheme": config.data.label.scheme.value,
                },
            )
        except SkinFairnessError as error:
            failures.append(split)
            _LOGGER.error("Fairness evaluation failed for %s: %s", split, error)
            print(f"error evaluating {split}: {error}", file=sys.stderr)
            continue

        reports[split] = report
        written.extend(write_fairness_reports(report, output, config=config.data.reports))
        if not args.no_figures and config.data.reports.figures:
            written.extend(
                render_fairness_figures(
                    report,
                    output / "figures",
                    targets=targets,
                    probabilities=probabilities,
                    codes_by_scheme=codes,
                    positive_indices=config.positive_class_indices,
                    reference=config.fairness.reference_group,
                    dpi=config.data.reports.figure_dpi,
                    fmt=config.data.reports.figure_format,
                )
            )
        wandb.log(report.wandb_metrics(f"fairness/{split}"))
        wandb.update_summary(report.wandb_metrics(f"final_fairness/{split}"))

    wandb.finish()

    if not reports:
        print("error: no split could be evaluated", file=sys.stderr)
        return 1

    log_section(_LOGGER, "done")
    _summarise(reports, output, len(written))
    return 1 if failures else 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
