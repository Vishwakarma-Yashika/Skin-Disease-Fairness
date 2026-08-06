r"""Train a baseline classifier on the configured dataset.

Everything the run does is determined by the experiment YAML; this module only
wires the pieces together in a fixed order:

1. load and validate the configuration, then seed every RNG;
2. resolve the run directory - reusing the previous one when resuming, so a
   Colab reconnect continues the same run rather than starting a second;
3. prepare the data through the Milestone 2 pipeline;
4. build the model, loss, optimizer and schedule;
5. restore from a checkpoint when one applies;
6. train, then evaluate the *selected* checkpoint on validation and test;
7. write metrics, predictions and figures into the run directory.

Example:
    Train the baseline::

        python -m skin_fairness.cli.train \\
            configs/experiment/baseline_efficientnet_b0_three_class.yaml

    Resume after a disconnect - the same command, because ``resume_mode: auto``
    finds ``last.ckpt`` in the previous run directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from skin_fairness._version import __version__
from skin_fairness.config import ExperimentConfig, config_to_dict, load_config, save_config
from skin_fairness.data import SkinDataModule
from skin_fairness.data.columns import IMAGE_ID
from skin_fairness.enums import SplitName
from skin_fairness.evaluation.metrics import (
    EvaluationResult,
    predictions_frame,
    summarise,
    write_tables,
)
from skin_fairness.evaluation.plots import render_training_figures
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.mitigation import build_mitigator
from skin_fairness.mitigation.base import Mitigator
from skin_fairness.models.model import ModelEma, build_model
from skin_fairness.training.checkpoint import CheckpointManager, TrainingState
from skin_fairness.training.losses import build_loss, class_counts_from
from skin_fairness.training.optimizer import build_optimizer
from skin_fairness.training.scheduler import build_scheduler
from skin_fairness.training.trainer import Trainer
from skin_fairness.utils.device import get_device_info, resolve_device
from skin_fairness.utils.logging import get_logger, log_key_values, log_section, setup_logging
from skin_fairness.utils.paths import PathResolver, RunPaths, describe_environment
from skin_fairness.utils.seed import enable_determinism, seed_everything
from skin_fairness.utils.wandb_logger import WandbLogger

__all__ = ["main", "build_parser"]

_LOGGER = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="skin-fairness-train",
        description="Train a baseline skin-disease classifier.",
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
        "--run-name",
        type=str,
        default=None,
        help="explicit run directory name; rendered from paths.run_name_template when omitted",
    )
    parser.add_argument(
        "--no-mount", action="store_true", help="never mount Google Drive while resolving paths"
    )
    parser.add_argument(
        "--no-reports",
        action="store_true",
        help="skip the dataset preparation reports (training reports are always written)",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _resolve_run(
    config: ExperimentConfig, resolver: PathResolver, run_name: Optional[str]
) -> RunPaths:
    """Decide which run directory to use.

    Args:
        config: The experiment configuration.
        resolver: Path resolver.
        run_name: Explicit run directory name, if given.

    Returns:
        The run directory layout.

    Note:
        Under ``resume_mode: auto`` an existing run directory that already holds
        ``last.ckpt`` is reused. Creating a fresh directory would leave the
        checkpoint behind and silently restart training from scratch - the exact
        failure automatic resumption exists to prevent.
    """
    if run_name is not None:
        return resolver.create_run(config, run_name=run_name)

    if config.training.checkpoint.resume_mode.value == "auto":
        existing = resolver.find_latest_run(config)
        if existing is not None and existing.last_checkpoint.is_file():
            _LOGGER.info("Resuming into the existing run directory %s", existing.root)
            return existing.create()

    return resolver.create_run(config)


def _build_everything(
    config: ExperimentConfig,
    module: SkinDataModule,
    device: torch.device,
    paths: RunPaths,
) -> Tuple[Any, Any, Any, Any, CheckpointManager, Optional[ModelEma], Dict[str, Any], Mitigator]:
    """Construct the model, loss, optimizer, schedule and checkpoint manager.

    Args:
        config: The experiment configuration.
        module: The prepared data module.
        device: Training device.
        paths: Run directory layout.

    Returns:
        A tuple of ``(model, criterion, optimizer, scheduler, checkpoints, ema,
        summary, mitigator)``.
    """
    model, summary = build_model(config.model, config.num_classes, device=device)

    train_dataset = module.dataset(SplitName.TRAIN)
    counts = class_counts_from(train_dataset.labels.tolist(), config.num_classes)
    criterion = build_loss(config.loss, counts, device=device)

    # Fitted against the whole training split, before any batch is drawn: a
    # strategy that derives weights from group frequency must see the real
    # distribution, not a sample of it.
    mitigator = build_mitigator(config, device=device)
    mitigator.prepare(train_dataset.labels, train_dataset.groups)

    optimizer = build_optimizer(model, config.optimizer, config.training.amp)

    steps_per_epoch = max(
        len(module.dataloader(SplitName.TRAIN)) // max(config.training.grad_accum_steps, 1), 1
    )
    scheduler = build_scheduler(
        optimizer,
        config.scheduler,
        epochs=config.training.epochs,
        steps_per_epoch=steps_per_epoch,
    )

    ema = None
    if config.model.ema.enabled:
        ema = ModelEma(
            model, decay=config.model.ema.decay, warmup_steps=config.model.ema.warmup_steps
        )
        _LOGGER.info(
            "Weight averaging enabled (decay=%.5f, warmup=%d step(s), evaluated=%s)",
            config.model.ema.decay,
            config.model.ema.warmup_steps,
            config.model.ema.evaluate_ema,
        )

    checkpoints = CheckpointManager(config.training.checkpoint, paths.checkpoints)
    return model, criterion, optimizer, scheduler, checkpoints, ema, summary.to_dict(), mitigator


def _save_predictions(
    result: EvaluationResult,
    arrays: Dict[str, np.ndarray],
    module: SkinDataModule,
    split: SplitName,
    paths: RunPaths,
) -> Path:
    """Write per-sample predictions for one split.

    Args:
        result: The evaluation result.
        arrays: Per-sample arrays from the trainer.
        module: The prepared data module, used to recover image identifiers.
        split: The split evaluated.
        paths: Run directory layout.

    Returns:
        The path written.
    """
    frame = module.prepared.subset(split)
    identifiers = frame[IMAGE_ID].to_numpy()[arrays["indices"]]

    table = predictions_frame(
        image_ids=[str(value) for value in identifiers],
        targets=arrays["targets"],
        predictions=arrays["predictions"],
        probabilities=arrays["probabilities"],
        class_names=result.class_names,
        groups=arrays["groups"],
        group_names=module.config.group_names,
        skin_tones=arrays["skin_tones"],
        split=split.value,
    )
    path = paths.predictions / f"predictions_{split.value}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8")
    _LOGGER.info("Wrote %d prediction(s) for %s to %s", len(table), split.value, path)
    return path


def _final_evaluation(
    trainer: Trainer,
    module: SkinDataModule,
    config: ExperimentConfig,
    paths: RunPaths,
) -> List[EvaluationResult]:
    """Evaluate the selected checkpoint and write its artefacts.

    Args:
        trainer: The trainer, after fitting.
        module: The prepared data module.
        config: The experiment configuration.
        paths: Run directory layout.

    Returns:
        The evaluation results, one per split scored.
    """
    trainer.load_best()

    splits: List[SplitName] = [SplitName.VAL]
    if config.training.evaluate_test_at_end:
        splits.append(SplitName.TEST)

    results: List[EvaluationResult] = []
    for split in splits:
        try:
            loader = module.dataloader(split)
        except SkinFairnessError as error:
            _LOGGER.warning("Skipping the %s split: %s", split.value, error)
            continue

        result, arrays = trainer.evaluate(loader, split, collect_predictions=True)
        results.append(result)
        _LOGGER.info("FINAL %s", summarise(result))
        if arrays is not None and config.evaluation.save_predictions:
            _save_predictions(result, arrays, module, split, paths)

    return results


def _write_artifacts(
    results: Sequence[EvaluationResult],
    trainer: Trainer,
    config: ExperimentConfig,
    paths: RunPaths,
) -> List[Path]:
    """Write metric tables and figures for the run.

    Args:
        results: Final evaluation results.
        trainer: The trainer, for its history.
        config: The experiment configuration.
        paths: Run directory layout.

    Returns:
        The paths written.
    """
    written = write_tables(results, paths.reports, history=trainer.state.history)

    summary = {
        "experiment": config.name,
        "backbone": config.model.backbone,
        "epochs_completed": trainer.state.epoch,
        "best_epoch": trainer.state.best_epoch,
        "best_metric": trainer.state.best_metric,
        "monitor": config.training.checkpoint.monitor,
        "stop_reason": trainer.stop_reason,
        "results": [result.to_dict() for result in results],
    }
    summary_path = paths.reports / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    written.append(summary_path)

    if config.data.reports.figures:
        written.extend(
            render_training_figures(
                results,
                paths.figures,
                history=trainer.state.history,
                monitor=config.training.checkpoint.monitor,
                best_epoch=trainer.state.best_epoch,
                dpi=config.data.reports.figure_dpi,
                fmt=config.data.reports.figure_format,
            )
        )
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the training command.

    Args:
        argv: Command-line arguments. ``sys.argv[1:]`` is used when omitted.

    Returns:
        ``0`` on success, ``1`` when the run could not complete.
    """
    args = build_parser().parse_args(argv)
    setup_logging()

    try:
        config = load_config(args.config, overrides=args.override, configs_root=args.configs_root)
    except SkinFairnessError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    seed_everything(config.seed)
    enable_determinism(config.deterministic, cudnn_benchmark=config.cudnn_benchmark)

    resolver = PathResolver(config.paths, mount=False if args.no_mount else None)
    paths = _resolve_run(config, resolver, args.run_name)
    setup_logging(config.logging, log_dir=paths.logs)
    save_config(config, paths.config_file)
    paths.write_environment(resolver.project_root)

    device = resolve_device(config.device)
    info = get_device_info(device)

    log_section(_LOGGER, f"training: {config.name}")
    log_key_values(
        _LOGGER,
        {
            "run directory": str(paths.root),
            "device": f"{device} ({info.name})",
            "seed": config.seed,
            "deterministic": config.deterministic,
            "backbone": config.model.backbone,
            "classes": f"{config.num_classes} {list(config.class_names)}",
            "groups": f"{config.num_groups} {list(config.group_names)}",
            "epochs": config.training.epochs,
            "effective batch": config.effective_batch_size,
            "monitor": f"{config.training.checkpoint.monitor} "
            f"({config.training.checkpoint.mode.value})",
        },
    )

    try:
        module = SkinDataModule(config, resolver=resolver)
        module.prepare(write_reports_to_disk=not args.no_reports)

        (
            model,
            criterion,
            optimizer,
            scheduler,
            checkpoints,
            ema,
            summary,
            mitigator,
        ) = _build_everything(config, module, device, paths)

        state = TrainingState()
        resume_path = checkpoints.resolve_resume_path()
        scheduler_state = None
        if resume_path is not None:
            payload = CheckpointManager.load(resume_path, map_location=str(device))
            state, scheduler_state = checkpoints.restore(
                payload, model, optimizer=optimizer, ema=ema
            )
            scheduler.load_state_dict(scheduler_state)

        wandb = WandbLogger(config)
        wandb.start(
            run_name=paths.root.name,
            run_dir=paths.root,
            resume_id=state.wandb_run_id,
            extra_config={
                "run_directory": str(paths.root),
                "device": info.to_dict(),
                "model": summary,
                "data": module.summary(),
                "environment": describe_environment(resolver.project_root),
            },
        )
        state.wandb_run_id = wandb.run_id or state.wandb_run_id
        wandb.watch(model)

        trainer = Trainer(
            config,
            model,
            criterion,
            optimizer,
            scheduler,
            device=device,
            checkpoints=checkpoints,
            wandb=wandb,
            state=state,
            ema=ema,
            config_snapshot=config_to_dict(config),
            mitigator=mitigator,
        )

        trainer.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))
        results = _final_evaluation(trainer, module, config, paths)
        written = _write_artifacts(results, trainer, config, paths)

        if wandb.active:
            wandb.update_summary(
                {
                    "best_epoch": trainer.state.best_epoch,
                    "best_metric": trainer.state.best_metric,
                    **{
                        key: value
                        for result in results
                        for key, value in result.prefixed(f"final/{result.split}").items()
                    },
                }
            )
        wandb.finish()

    except SkinFairnessError as error:
        _LOGGER.error("Training failed: %s", error)
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive use
        _LOGGER.warning("Interrupted; the last checkpoint remains in %s", paths.checkpoints)
        return 1

    log_section(_LOGGER, "done")
    print(f"Run directory : {paths.root}")
    print(f"Checkpoints   : {paths.checkpoints}")
    print(f"Reports       : {paths.reports}  ({len(written)} file(s))")
    for result in results:
        print(f"  {summarise(result)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
