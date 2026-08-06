"""Tests for metrics, artefacts, checkpointing and the training loop."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from skin_fairness.config.schema import CheckpointConfig, ExperimentConfig
from skin_fairness.data import SkinDataModule
from skin_fairness.enums import SplitName
from skin_fairness.evaluation.metrics import (
    MetricsError,
    compute_metrics,
    confusion_frame,
    metrics_frame,
    per_class_frame,
    predictions_frame,
    summarise,
    write_tables,
)
from skin_fairness.evaluation.plots import render_training_figures
from skin_fairness.exceptions import CheckpointError
from skin_fairness.models.model import build_model
from skin_fairness.training.checkpoint import CheckpointManager, TrainingState
from skin_fairness.training.losses import build_loss, class_counts_from
from skin_fairness.training.optimizer import build_optimizer
from skin_fairness.training.scheduler import build_scheduler
from skin_fairness.training.trainer import Trainer, TrainerError

from .conftest import fake_predictions, training_config

CLASSES = ("benign", "malignant", "non-neoplastic")

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_perfect_predictions_score_one() -> None:
    targets = np.array([0, 1, 2, 0, 1, 2])
    probabilities = np.eye(3)[targets]
    result = compute_metrics(targets, targets, probabilities, CLASSES, split="val")

    for key in ("accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall"):
        assert result.metrics[key] == pytest.approx(1.0)
    assert result.metrics["roc_auc"] == pytest.approx(1.0)
    assert np.array_equal(result.confusion, np.eye(3, dtype=int) * 2)


def test_balanced_accuracy_equals_macro_recall() -> None:
    # The two shipped experiments monitor these under different names; if they
    # ever diverged, one of them would silently select the wrong checkpoint.
    targets, predictions, probabilities = fake_predictions(120, accuracy=0.7)
    result = compute_metrics(targets, predictions, probabilities, CLASSES)
    assert result.metrics["balanced_accuracy"] == pytest.approx(result.metrics["macro_recall"])


def test_accuracy_matches_a_hand_count() -> None:
    targets = np.array([0, 0, 1, 1, 2, 2])
    predictions = np.array([0, 1, 1, 1, 2, 0])
    probabilities = np.eye(3)[predictions]
    result = compute_metrics(targets, predictions, probabilities, CLASSES)
    assert result.metrics["accuracy"] == pytest.approx(4 / 6)


def test_an_absent_class_yields_nan_not_zero() -> None:
    # Reporting an undefined ROC-AUC as 0.0 would drag the macro average down
    # and read as a model failure rather than as missing data.
    targets = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 0])
    probabilities = np.eye(3)[predictions]
    result = compute_metrics(targets, predictions, probabilities, CLASSES)

    assert np.isnan(result.per_class["non-neoplastic"]["roc_auc"])
    assert result.support["non-neoplastic"] == 0
    assert np.isfinite(result.metrics["roc_auc"])


def test_roc_auc_is_undefined_for_a_single_class_split() -> None:
    targets = np.zeros(8, dtype=int)
    probabilities = np.eye(3)[targets]
    result = compute_metrics(targets, targets, probabilities, CLASSES)
    assert np.isnan(result.metrics["roc_auc"])


def test_nan_metrics_are_omitted_from_logging_and_nulled_in_json() -> None:
    targets = np.zeros(6, dtype=int)
    probabilities = np.eye(3)[targets]
    result = compute_metrics(targets, targets, probabilities, CLASSES, split="val", loss=0.5)

    assert "val/roc_auc" not in result.prefixed()
    assert result.prefixed()["val/accuracy"] == pytest.approx(1.0)
    payload = result.to_dict()
    assert payload["metrics"]["roc_auc"] is None
    json.dumps(payload)  # must be valid JSON, not the NaN literal


def test_mismatched_arrays_are_rejected() -> None:
    with pytest.raises(MetricsError, match="no samples"):
        compute_metrics(np.array([]), np.array([]), np.zeros((0, 3)), CLASSES)
    with pytest.raises(MetricsError, match="disagree in length"):
        compute_metrics(np.array([0, 1]), np.array([0]), np.zeros((2, 3)), CLASSES)
    with pytest.raises(MetricsError, match="column"):
        compute_metrics(np.array([0, 1]), np.array([0, 1]), np.zeros((2, 5)), CLASSES)


def test_confusion_matrix_orientation_is_true_by_predicted() -> None:
    targets = np.array([0, 0, 0, 1])
    predictions = np.array([1, 1, 1, 1])
    probabilities = np.eye(3)[predictions]
    result = compute_metrics(targets, predictions, probabilities, CLASSES)

    assert result.confusion[0, 1] == 3, "three true-benign predicted malignant"
    assert result.confusion[1, 1] == 1
    frame = confusion_frame(result)
    assert frame.index.name == "true" and frame.columns.name == "predicted"


def test_tables_cover_every_split_and_class() -> None:
    results = [
        compute_metrics(*fake_predictions(60, seed=s), CLASSES, split=name, loss=0.4)
        for s, name in ((1, "val"), (2, "test"))
    ]
    scalar = metrics_frame(results)
    per_class = per_class_frame(results)

    assert list(scalar["split"]) == ["val", "test"]
    assert {"accuracy", "macro_f1", "roc_auc", "loss"} <= set(scalar.columns)
    assert len(per_class) == 2 * len(CLASSES)


def test_predictions_carry_the_skin_tone_for_milestone_five() -> None:
    targets, predictions, probabilities = fake_predictions(20)
    frame = predictions_frame(
        image_ids=[f"i{i}" for i in range(20)],
        targets=targets,
        predictions=predictions,
        probabilities=probabilities,
        class_names=CLASSES,
        groups=np.array([0, 1, 2] * 6 + [0, 1]),
        group_names=("light", "medium", "dark"),
        skin_tones=np.array([1, 3, 5] * 6 + [1, 3]),
        split="test",
    )
    assert {"group", "group_name", "skin_tone"} <= set(frame.columns)
    assert {f"prob_{name}" for name in CLASSES} <= set(frame.columns)
    assert frame["correct"].sum() == int((targets == predictions).sum())


def test_metric_tables_and_figures_are_written(tmp_path: Path) -> None:
    results = [compute_metrics(*fake_predictions(60), CLASSES, split="test", loss=0.3)]
    history = [
        {
            "epoch": e,
            "train/loss": 1.0 / e,
            "val/loss": 1.1 / e,
            "val/balanced_accuracy": 0.5 + 0.05 * e,
            "learning_rate": 1e-3 / e,
        }
        for e in range(1, 6)
    ]

    tables = write_tables(results, tmp_path / "reports", history=history)
    names = {path.name for path in tables}
    assert {
        "metrics.csv",
        "metrics_per_class.csv",
        "training_history.csv",
        "confusion_matrix_test.csv",
    } <= names
    assert all(path.stat().st_size > 0 for path in tables)

    figures = render_training_figures(
        results, tmp_path / "figures", history=history, best_epoch=4, dpi=72
    )
    figure_names = {path.name for path in figures}
    assert {
        "training_curves.png",
        "learning_rate.png",
        "confusion_matrix_test.png",
        "per_class_metrics_test.png",
    } <= figure_names
    assert all(path.stat().st_size > 1000 for path in figures)


def test_the_summary_line_is_readable() -> None:
    result = compute_metrics(*fake_predictions(30), CLASSES, split="val", loss=0.42)
    text = summarise(result)
    assert "val:" in text and "accuracy=" in text and "loss=0.42" in text


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def _tiny_setup(config: ExperimentConfig):
    model, _ = build_model(config.model, config.num_classes)
    counts = class_counts_from([0, 1, 2] * 10, config.num_classes)
    criterion = build_loss(config.loss, counts)
    optimizer = build_optimizer(model, config.optimizer, config.training.amp)
    scheduler = build_scheduler(
        optimizer, config.scheduler, epochs=config.training.epochs, steps_per_epoch=4
    )
    return model, criterion, optimizer, scheduler


def test_a_checkpoint_carries_everything_needed_to_resume(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    model, _, optimizer, scheduler = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    state = TrainingState(epoch=3, global_step=42, best_metric=0.7, best_epoch=2)

    written = manager.save(
        state, model, optimizer=optimizer, scheduler_state=scheduler.state_dict(), metric=0.8
    )
    assert {"last", "best", "topk"} <= set(written)

    payload = CheckpointManager.load(manager.last_path)
    assert {"model", "optimizer", "scheduler", "rng", "state"} <= set(payload)
    assert payload["state"]["epoch"] == 3 and payload["state"]["global_step"] == 42


def test_restoring_recovers_the_weights_and_progress(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    model, _, optimizer, scheduler = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05)
    manager.save(
        TrainingState(epoch=5, global_step=99, best_metric=0.9),
        model,
        optimizer=optimizer,
        scheduler_state=scheduler.state_dict(),
        metric=0.9,
    )

    fresh, _, fresh_optimizer, _ = _tiny_setup(config)
    payload = CheckpointManager.load(manager.last_path)
    state, scheduler_state = manager.restore(payload, fresh, optimizer=fresh_optimizer)

    assert state.epoch == 5 and state.global_step == 99 and state.best_metric == 0.9
    assert scheduler_state is not None
    for left, right in zip(model.parameters(), fresh.parameters()):
        assert torch.allclose(left, right)


def test_only_an_improvement_replaces_the_best_checkpoint(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    model, _, optimizer, _ = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    state = TrainingState(epoch=1)

    assert "best" in manager.save(state, model, optimizer=optimizer, metric=0.5)
    state.best_metric = 0.5
    state.epoch = 2
    assert "best" not in manager.save(state, model, optimizer=optimizer, metric=0.4)
    state.epoch = 3
    assert "best" in manager.save(state, model, optimizer=optimizer, metric=0.6)


def test_a_nan_metric_never_wins_selection(config: ExperimentConfig, tmp_path: Path) -> None:
    model, _, optimizer, _ = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    written = manager.save(TrainingState(epoch=1), model, optimizer=optimizer, metric=float("nan"))
    assert "best" not in written


def test_top_k_retention_prunes_the_worst(config: ExperimentConfig, tmp_path: Path) -> None:
    checkpoint_config = CheckpointConfig(**{**config.training.checkpoint.__dict__, "save_top_k": 2})
    model, _, optimizer, _ = _tiny_setup(config)
    manager = CheckpointManager(checkpoint_config, tmp_path / "ckpt")

    for epoch, metric in enumerate([0.4, 0.9, 0.5, 0.8], start=1):
        manager.save(TrainingState(epoch=epoch), model, optimizer=optimizer, metric=metric)

    kept = sorted(p.name for p in (tmp_path / "ckpt").glob("epoch*.ckpt"))
    assert len(kept) == 2
    assert any("0.9000" in name for name in kept) and any("0.8000" in name for name in kept)


def test_resume_path_resolution_honours_the_mode(config: ExperimentConfig, tmp_path: Path) -> None:
    model, _, optimizer, _ = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    assert manager.resolve_resume_path() is None  # nothing to resume yet

    manager.save(TrainingState(epoch=1), model, optimizer=optimizer, metric=0.5)
    assert manager.resolve_resume_path() == manager.last_path

    never = CheckpointManager(
        CheckpointConfig(**{**config.training.checkpoint.__dict__, "resume_mode": "none"}),
        tmp_path / "ckpt",
    )
    assert never.resolve_resume_path() is None

    explicit = CheckpointManager(
        CheckpointConfig(
            **{
                **config.training.checkpoint.__dict__,
                "resume_mode": "path",
                "resume_path": str(tmp_path / "absent.ckpt"),
            }
        ),
        tmp_path / "ckpt",
    )
    with pytest.raises(CheckpointError, match="does not exist"):
        explicit.resolve_resume_path()


def test_a_checkpoint_for_a_different_model_is_rejected(
    config: ExperimentConfig, tmp_path: Path
) -> None:
    model, _, optimizer, _ = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    manager.save(TrainingState(epoch=1), model, optimizer=optimizer, metric=0.5)

    other, _ = build_model(config.model, num_classes=9)
    payload = CheckpointManager.load(manager.last_path)
    with pytest.raises(CheckpointError, match="do not fit the configured model"):
        manager.restore(payload, other)


def test_a_missing_or_invalid_checkpoint_is_reported(tmp_path: Path) -> None:
    with pytest.raises(CheckpointError, match="not found"):
        CheckpointManager.load(tmp_path / "absent.ckpt")

    bogus = tmp_path / "bogus.ckpt"
    torch.save({"nothing": 1}, bogus)
    with pytest.raises(CheckpointError, match="not a checkpoint"):
        CheckpointManager.load(bogus)


def test_no_partial_checkpoint_survives_a_write(config: ExperimentConfig, tmp_path: Path) -> None:
    model, _, optimizer, _ = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    manager.save(TrainingState(epoch=1), model, optimizer=optimizer, metric=0.5)
    assert not list((tmp_path / "ckpt").glob("*.tmp")), "temporary files must not be left behind"


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


def _trainer(config: ExperimentConfig, module: SkinDataModule, tmp_path: Path, **kwargs):
    model, criterion, optimizer, scheduler = _tiny_setup(config)
    manager = CheckpointManager(config.training.checkpoint, tmp_path / "ckpt")
    return Trainer(
        config,
        model,
        criterion,
        optimizer,
        scheduler,
        device=torch.device("cpu"),
        checkpoints=manager,
        **kwargs,
    )


def test_the_loop_runs_every_epoch_and_records_it(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    trainer = _trainer(config, datamodule, tmp_path)
    state = trainer.fit(
        datamodule.dataloader(SplitName.TRAIN), datamodule.dataloader(SplitName.VAL)
    )

    assert state.epoch == config.training.epochs
    assert len(state.history) == config.training.epochs
    assert state.global_step > 0
    assert all(np.isfinite(record["train/loss"]) for record in state.history)


def test_the_loop_can_overfit_a_single_batch(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    # The direct proof that gradients flow and the optimizer applies them.
    # Asserting that loss falls over two epochs of a full split would instead be
    # testing convergence speed, which is noise at this scale.
    from torch.utils.data import DataLoader

    from skin_fairness.data.collate import collate_samples
    from skin_fairness.data.dataset import SkinDiseaseDataset

    frame = datamodule.prepared.subset(SplitName.TRAIN).head(8)
    dataset = SkinDiseaseDataset(
        frame=frame,
        transform=datamodule.transforms[SplitName.VAL],  # deterministic geometry
        class_names=config.class_names,
        group_names=config.group_names,
        split="train",
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_samples)

    model, criterion, optimizer, scheduler = _tiny_setup(config)
    trainer = Trainer(
        config,
        model,
        criterion,
        optimizer,
        scheduler,
        device=torch.device("cpu"),
        checkpoints=CheckpointManager(config.training.checkpoint, tmp_path / "overfit"),
    )

    first, _ = trainer.train_one_epoch(loader, epoch=1)
    for epoch in range(2, 26):
        last, _ = trainer.train_one_epoch(loader, epoch=epoch)

    assert (
        last < first * 0.5
    ), f"25 steps on one fixed batch must drive the loss down; got {first:.4f} -> {last:.4f}"


def test_validation_metrics_are_recorded_each_epoch(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    trainer = _trainer(config, datamodule, tmp_path)
    state = trainer.fit(
        datamodule.dataloader(SplitName.TRAIN), datamodule.dataloader(SplitName.VAL)
    )
    for record in state.history:
        assert "val/accuracy" in record and "val/balanced_accuracy" in record
        assert "learning_rate" in record


def test_evaluation_returns_aligned_per_sample_arrays(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    trainer = _trainer(config, datamodule, tmp_path)
    loader = datamodule.dataloader(SplitName.TEST)
    result, arrays = trainer.evaluate(loader, SplitName.TEST, collect_predictions=True)

    assert arrays is not None
    size = len(datamodule.dataset(SplitName.TEST))
    for key in ("targets", "predictions", "groups", "skin_tones", "indices"):
        assert arrays[key].shape == (size,)
    assert arrays["probabilities"].shape == (size, config.num_classes)
    assert result.num_samples == size
    assert np.allclose(arrays["probabilities"].sum(axis=1), 1.0, atol=1e-5)


def test_an_unknown_monitor_is_reported_rather_than_ignored(corpus: Path, tmp_path: Path) -> None:
    # Silently failing to find the monitored metric would disable checkpoint
    # selection for the whole run.
    config = training_config(
        tmp_path / "project",
        corpus,
        training={"checkpoint": {"monitor": "val/not_a_metric"}},
    )
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)
    trainer = _trainer(config, module, tmp_path)

    with pytest.raises(TrainerError, match="not computed"):
        trainer.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))


def test_early_stopping_halts_a_flat_run(corpus: Path, tmp_path: Path) -> None:
    config = training_config(
        tmp_path / "project",
        corpus,
        # A negligible learning rate plus an unreachable improvement threshold
        # guarantees the monitored metric never improves.
        optimizer={"lr": 1.0e-12},
        training={
            "epochs": 8,
            "early_stopping": {"enabled": True, "patience": 2, "min_delta": 0.9},
        },
    )
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)
    trainer = _trainer(config, module, tmp_path)
    state = trainer.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))

    assert state.epoch < 8
    assert trainer.stop_reason is not None and "early stopping" in trainer.stop_reason


def test_max_steps_stops_the_run(corpus: Path, tmp_path: Path) -> None:
    config = training_config(tmp_path / "project", corpus, training={"epochs": 5, "max_steps": 3})
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)
    trainer = _trainer(config, module, tmp_path)
    state = trainer.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))

    assert state.global_step <= 4
    assert trainer.stop_reason is not None and "max_steps" in trainer.stop_reason


def test_resuming_continues_rather_than_restarting(corpus: Path, tmp_path: Path) -> None:
    config = training_config(tmp_path / "project", corpus, training={"epochs": 2})
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)

    first = _trainer(config, module, tmp_path)
    first.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))
    assert first.state.epoch == 2

    longer = training_config(tmp_path / "project", corpus, training={"epochs": 4})
    manager = CheckpointManager(longer.training.checkpoint, tmp_path / "ckpt")
    model, criterion, optimizer, scheduler = _tiny_setup(longer)
    payload = CheckpointManager.load(manager.last_path)
    state, scheduler_state = manager.restore(payload, model, optimizer=optimizer)
    scheduler.load_state_dict(scheduler_state)

    resumed = Trainer(
        longer,
        model,
        criterion,
        optimizer,
        scheduler,
        device=torch.device("cpu"),
        checkpoints=manager,
        state=state,
    )
    final = resumed.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))

    assert final.epoch == 4
    assert len(final.history) == 4, "the resumed run must extend the history, not restart it"
    assert [record["epoch"] for record in final.history] == [1, 2, 3, 4]


def test_gradient_accumulation_reduces_the_step_count(corpus: Path, tmp_path: Path) -> None:
    plain = training_config(tmp_path / "a", corpus, training={"epochs": 1, "grad_accum_steps": 1})
    accumulated = training_config(
        tmp_path / "b", corpus, training={"epochs": 1, "grad_accum_steps": 2}
    )

    steps = []
    for index, config in enumerate((plain, accumulated)):
        module = SkinDataModule(config)
        module.prepare(write_reports_to_disk=False)
        trainer = _trainer(config, module, tmp_path / f"run{index}")
        state = trainer.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))
        steps.append(state.global_step)

    assert steps[1] < steps[0], "accumulating two micro-batches must halve the optimizer steps"


def test_the_best_checkpoint_is_reloaded_for_final_evaluation(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    trainer = _trainer(config, datamodule, tmp_path)
    trainer.fit(datamodule.dataloader(SplitName.TRAIN), datamodule.dataloader(SplitName.VAL))
    assert trainer.load_best() is True


def test_loading_the_best_is_graceful_when_none_exists(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    trainer = _trainer(config, datamodule, tmp_path / "empty")
    assert trainer.load_best() is False


def test_the_trainer_is_backbone_agnostic(corpus: Path, tmp_path: Path) -> None:
    # The requirement: adding a backbone must not touch the trainer.
    config = training_config(
        tmp_path / "project", corpus, model={"backbone": "resnet50", "pretrained": False}
    )
    module = SkinDataModule(config)
    module.prepare(write_reports_to_disk=False)
    trainer = _trainer(config, module, tmp_path)
    state = trainer.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))
    assert state.epoch == config.training.epochs


def test_training_is_reproducible_for_a_fixed_seed(corpus: Path, tmp_path: Path) -> None:
    def run(index: int) -> list:
        config = training_config(tmp_path / f"run{index}", corpus, training={"epochs": 2})
        from skin_fairness.utils.seed import seed_everything

        seed_everything(config.seed)
        module = SkinDataModule(config)
        module.prepare(write_reports_to_disk=False)
        trainer = _trainer(config, module, tmp_path / f"ckpt{index}")
        state = trainer.fit(module.dataloader(SplitName.TRAIN), module.dataloader(SplitName.VAL))
        return [round(record["train/loss"], 6) for record in state.history]

    assert run(0) == run(1), "the same seed must reproduce the same training trajectory"


# --------------------------------------------------------------- bias mitigation


def test_the_default_strategy_is_the_unmitigated_baseline(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    """A trainer built without a mitigator must behave exactly as it always did."""
    from skin_fairness.mitigation import ErmMitigator

    trainer = _trainer(config, datamodule, tmp_path)

    assert isinstance(trainer.mitigator, ErmMitigator)


def test_a_mitigated_run_records_its_diagnostics_in_the_epoch_history(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    """Group-DRO's weights must be legible per epoch, not only at the end.

    An accuracy/disparity trade-off that can only be seen after the run is over
    is a trade-off nobody can steer.
    """
    from skin_fairness.mitigation import GroupDroMitigator

    mitigator = GroupDroMitigator(config, device=torch.device("cpu"))
    train = datamodule.dataset(SplitName.TRAIN)
    mitigator.prepare(train.labels, train.groups)

    trainer = _trainer(config, datamodule, tmp_path, mitigator=mitigator)
    state = trainer.fit(
        datamodule.dataloader(SplitName.TRAIN), datamodule.dataloader(SplitName.VAL)
    )

    for record in state.history:
        assert "mitigation/worst_group_loss" in record
        assert np.isfinite(record["mitigation/worst_group_loss"])
    for name in config.group_names:
        assert f"mitigation/group_weight/{name}" in state.history[-1]

    weights = mitigator.state_dict()["weights"]
    assert float(weights.sum()) == pytest.approx(1.0)


def test_a_reweighted_run_trains_and_stays_finite(
    config: ExperimentConfig, datamodule: SkinDataModule, tmp_path: Path
) -> None:
    """The weighted objective must survive a real epoch over a real loader."""
    from skin_fairness.mitigation import ReweightMitigator

    mitigator = ReweightMitigator(config, device=torch.device("cpu"))
    train = datamodule.dataset(SplitName.TRAIN)
    mitigator.prepare(train.labels, train.groups)

    trainer = _trainer(config, datamodule, tmp_path, mitigator=mitigator)
    state = trainer.fit(
        datamodule.dataloader(SplitName.TRAIN), datamodule.dataloader(SplitName.VAL)
    )

    assert all(np.isfinite(record["train/loss"]) for record in state.history)
    assert state.history[-1]["mitigation/mean_sample_weight"] > 0.0
