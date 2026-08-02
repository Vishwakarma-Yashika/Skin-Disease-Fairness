"""Resolve, validate and display an experiment configuration.

This is the fastest way to check that a YAML change does what was intended
before spending GPU time on it. It performs the full load - composition,
overrides, interpolation and validation - and prints the resolved result along
with the derived quantities that the training engine will use.

Example:
    Inspect the primary baseline with a shortened schedule::

        python -m skin_fairness.cli.inspect_config
            configs/experiment/baseline_resnet50_three_class.yaml
            --override training.epochs=5 --show summary
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import yaml

from skin_fairness._version import __version__
from skin_fairness.config import ExperimentConfig, config_to_dict, load_config, save_config
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import setup_logging
from skin_fairness.utils.paths import PathResolver, describe_environment

__all__ = ["main", "build_parser", "summarise"]

_RULE_WIDTH = 88


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="skin-fairness-config",
        description="Resolve, validate and display an experiment configuration.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "config",
        type=Path,
        help="path to an experiment YAML file under configs/experiment/",
    )
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="dotted-path override, repeatable (e.g. -o training.epochs=5 -o seed=7)",
    )
    parser.add_argument(
        "--configs-root",
        type=Path,
        default=None,
        help="root of the configuration tree; inferred from the config path when omitted",
    )
    parser.add_argument(
        "--show",
        choices=("summary", "yaml", "json", "paths", "environment", "all"),
        default="summary",
        help="which view of the resolved configuration to print",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="write the resolved configuration to this YAML file",
    )
    parser.add_argument(
        "--no-mount",
        action="store_true",
        help="never mount Google Drive while resolving paths",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def summarise(config: ExperimentConfig) -> List[str]:
    """Render the derived quantities that drive an experiment.

    These are the values a reader of a YAML file cannot see directly: the class
    and group vocabularies, the effective batch size, and whether the fairness
    setup is self-consistent.

    Args:
        config: The resolved configuration.

    Returns:
        Lines ready to be printed.
    """
    data = config.data
    training = config.training
    fairness = config.fairness

    rows: List[tuple[str, object]] = [
        ("experiment", config.name),
        ("project", config.project),
        ("seed", config.seed),
        ("deterministic", config.deterministic),
        ("device", config.device),
        ("", ""),
        ("dataset", f"{data.dataset.name}  (role={data.dataset.role})"),
        ("dataset root", data.dataset.root),
        ("label scheme", data.label.scheme.value),
        ("num classes", f"{config.num_classes}  {list(config.class_names)}"),
        ("label column", data.label.resolved_label_column),
        ("", ""),
        ("sensitive attribute", data.sensitive_attribute.name),
        ("granularity", data.sensitive_attribute.granularity.value),
        ("num groups", f"{config.num_groups}  {list(config.group_names)}"),
        ("group mapping", data.sensitive_attribute.value_to_group_index),
        ("drop unknown tone", data.sensitive_attribute.drop_unknown),
        ("min group size", data.sensitive_attribute.min_group_size),
        ("", ""),
        ("split strategy", data.split.strategy.value),
        ("split fractions", data.split.fractions),
        ("split seed", data.split.seed),
        ("group column", data.split.group_column or data.dataset.subject_column or "-"),
        ("", ""),
        ("backbone", config.model.backbone),
        ("pretrained", config.model.pretrained),
        ("image size", data.transforms.image_size),
        ("chromatic augmentation", data.augmentation.chromatic_enabled),
        ("", ""),
        ("epochs", training.epochs),
        ("batch size", data.loader.batch_size),
        ("grad accumulation", training.grad_accum_steps),
        ("effective batch", config.effective_batch_size),
        ("eval batch size", data.loader.resolved_eval_batch_size),
        ("sampler", data.sampler.name.value),
        ("optimizer", f"{config.optimizer.name.value} @ lr={config.optimizer.lr:g}"),
        ("scheduler", f"{config.scheduler.name.value} / {config.scheduler.interval.value}"),
        ("loss", config.loss.name.value),
        ("amp", f"{training.amp.enabled} ({training.amp.dtype.value})"),
        ("grad scaler", training.amp.needs_grad_scaler),
        ("", ""),
        ("mitigation", fairness.mitigation.method.value),
        ("primary fairness metric", fairness.primary_metric.value),
        ("positive classes", f"{fairness.positive_classes} -> {config.positive_class_indices}"),
        ("reference group", fairness.reference_group or "max-min across all groups"),
        ("bootstrap samples", fairness.bootstrap_samples),
        ("needs group at test", fairness.mitigation.requires_group_labels_at_inference),
        ("", ""),
        ("checkpoint monitor", f"{training.checkpoint.monitor} ({training.checkpoint.mode.value})"),
        ("resume mode", training.checkpoint.resume_mode.value),
        ("early stopping", training.early_stopping.enabled),
        ("external datasets", config.evaluation.external_datasets),
        ("calibration", config.evaluation.calibration.method.value),
        ("wandb", f"{config.wandb.effective_mode.value} -> {config.wandb.project}"),
    ]

    width = max(len(key) for key, _ in rows if key)
    lines: List[str] = []
    for key, value in rows:
        lines.append("" if not key else f"  {key:<{width}} : {value}")
    return lines


def _banner(title: str) -> None:
    """Print a horizontal rule with a title, used to separate views.

    Args:
        title: Section title.
    """
    print("-" * _RULE_WIDTH)
    print(title)
    print("-" * _RULE_WIDTH)


def _print_summary(config: ExperimentConfig, source: Path) -> None:
    """Print the derived-quantity summary view.

    Args:
        config: The resolved configuration.
        source: Path of the configuration file, echoed as a header.
    """
    print(f"Resolved configuration: {source}")
    print("-" * _RULE_WIDTH)
    print("\n".join(summarise(config)))


def _print_yaml(config: ExperimentConfig) -> None:
    """Print the full resolved configuration as YAML.

    Args:
        config: The resolved configuration.
    """
    print(yaml.safe_dump(config_to_dict(config), sort_keys=False, default_flow_style=False))


def _print_json(config: ExperimentConfig) -> None:
    """Print the full resolved configuration as JSON.

    Args:
        config: The resolved configuration.
    """
    print(json.dumps(config_to_dict(config), indent=2, sort_keys=False))


def _print_paths(config: ExperimentConfig, *, mount: Optional[bool]) -> None:
    """Print the resolved filesystem roots and the run name that would be used.

    Args:
        config: The resolved configuration.
        mount: Override for Google Drive mounting; ``False`` never mounts.
    """
    resolver = PathResolver(config.paths, mount=mount)
    payload = resolver.to_dict()
    payload["run_name"] = resolver.format_run_name(config)
    payload["run_root"] = str(resolver.run_root(config, payload["run_name"]))
    print(json.dumps(payload, indent=2))


def _print_environment() -> None:
    """Print the interpreter, library and hardware description."""
    print(json.dumps(describe_environment(), indent=2, sort_keys=True))


def _render(config: ExperimentConfig, args: argparse.Namespace) -> None:
    """Print whichever views the ``--show`` option selected.

    Args:
        config: The resolved configuration.
        args: Parsed command-line arguments.
    """
    show = args.show
    everything = show == "all"
    mount = False if args.no_mount else None

    if everything or show == "summary":
        _print_summary(config, args.config)
    if everything or show == "yaml":
        if everything:
            _banner("Full configuration")
        _print_yaml(config)
    if show == "json":
        _print_json(config)
    if everything or show == "paths":
        if everything:
            _banner("Resolved paths")
        _print_paths(config, mount=mount)
    if everything or show == "environment":
        if everything:
            _banner("Environment")
        _print_environment()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the configuration inspector.

    Args:
        argv: Command-line arguments. ``sys.argv[1:]`` is used when omitted.

    Returns:
        ``0`` on success, ``1`` when the configuration is invalid or cannot be
        written.
    """
    args = build_parser().parse_args(argv)
    setup_logging()

    try:
        config = load_config(
            args.config,
            overrides=args.override,
            configs_root=args.configs_root,
        )
        _render(config, args)
        if args.save is not None:
            print(f"Wrote resolved configuration to {save_config(config, args.save)}")
    except SkinFairnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
