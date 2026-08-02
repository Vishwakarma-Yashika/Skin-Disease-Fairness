"""Tests for the model, objectives, optimizer grouping and schedules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from skin_fairness.config.schema import (
    AmpConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    SchedulerConfig,
)
from skin_fairness.enums import (
    AmpDtype,
    ClassWeighting,
    LossName,
    OptimizerName,
    ScheduleInterval,
    SchedulerName,
)
from skin_fairness.models.model import (
    ClassificationHead,
    ModelEma,
    ModelError,
    build_model,
    unwrap_model,
)
from skin_fairness.training.losses import (
    FocalLoss,
    LDAMLoss,
    LossError,
    build_loss,
    class_counts_from,
    compute_class_weights,
)
from skin_fairness.training.optimizer import (
    OptimizerError,
    build_optimizer,
    build_parameter_groups,
    resolve_eps,
)
from skin_fairness.training.scheduler import SchedulerError, build_scheduler

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def test_the_baseline_backbone_builds_and_runs(tiny_model_config: ModelConfig) -> None:
    model, summary = build_model(tiny_model_config, num_classes=3)
    logits = model(torch.randn(2, 3, 32, 32))

    assert logits.shape == (2, 3)
    assert summary.backbone == "efficientnet_b0"
    assert summary.num_classes == 3
    assert summary.num_features == model.num_features > 0
    assert summary.trainable_parameters == summary.total_parameters


@pytest.mark.parametrize(
    "backbone",
    [
        "efficientnet_b0",
        "resnet50",
        "convnext_tiny",
        "vit_base_patch16_224",
        "swin_tiny_patch4_window7_224",
    ],
)
def test_any_timm_backbone_works_without_touching_the_trainer(backbone: str) -> None:
    # The requirement is that a new backbone is a YAML change. Every one of these
    # goes through the same feature-extractor path and yields the same interface.
    size = 224 if ("vit" in backbone or "swin" in backbone) else 32
    pool = "token" if backbone.startswith("vit") else "avg"
    config = ModelConfig(backbone=backbone, pretrained=False, global_pool=pool)

    model, summary = build_model(config, num_classes=3)
    model.eval()  # batch norm needs more than one sample in training mode
    with torch.no_grad():
        logits = model(torch.randn(2, 3, size, size))

    assert logits.shape == (2, 3)
    assert summary.num_features > 0
    assert hasattr(model, "forward_features") and hasattr(model, "backbone")


def test_the_head_width_follows_the_class_count(tiny_model_config: ModelConfig) -> None:
    for classes in (2, 3, 9):
        model, summary = build_model(tiny_model_config, num_classes=classes)
        model.eval()
        with torch.no_grad():
            assert model(torch.randn(2, 3, 32, 32)).shape == (2, classes)
        assert summary.num_classes == classes


def test_too_few_classes_is_rejected(tiny_model_config: ModelConfig) -> None:
    with pytest.raises(ModelError, match="at least 2"):
        build_model(tiny_model_config, num_classes=1)


def test_an_unknown_backbone_is_reported() -> None:
    with pytest.raises(ModelError, match="unknown backbone|could not create"):
        build_model(ModelConfig(backbone="not_a_real_model", pretrained=False), num_classes=3)


def test_features_are_exposed_for_later_milestones(tiny_model_config: ModelConfig) -> None:
    # Milestone 6's adversary attaches here; the seam must exist now.
    model, summary = build_model(tiny_model_config, num_classes=3)
    features = model.forward_features(torch.randn(2, 3, 32, 32))
    assert features.shape == (2, summary.num_features)


def test_a_hidden_head_layer_is_used_when_configured(tiny_model_config: ModelConfig) -> None:
    config = ModelConfig(
        **{**tiny_model_config.__dict__, "head_hidden_dim": 64, "head_dropout": 0.1}
    )
    model, summary = build_model(config, num_classes=3)
    linears = [m for m in model.head.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == 2 and linears[0].out_features == 64
    assert summary.head_hidden_dim == 64


def test_freezing_the_backbone_leaves_only_the_head_trainable(
    tiny_model_config: ModelConfig,
) -> None:
    config = ModelConfig(**{**tiny_model_config.__dict__, "freeze_backbone": True})
    model, summary = build_model(config, num_classes=3)

    assert all(not p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())
    assert summary.frozen_parameters > 0
    assert summary.trainable_parameters == sum(p.numel() for p in model.head.parameters())


def test_partial_freezing_stops_at_the_named_module(tiny_model_config: ModelConfig) -> None:
    first = next(name for name, _ in build_model(tiny_model_config, 3)[0].backbone.named_children())
    config = ModelConfig(**{**tiny_model_config.__dict__, "freeze_until": first})
    model, _ = build_model(config, num_classes=3)

    frozen = [n for n, p in model.backbone.named_parameters() if not p.requires_grad]
    trainable = [n for n, p in model.backbone.named_parameters() if p.requires_grad]
    assert frozen and trainable, "partial freezing must leave something on each side"
    assert all(name.startswith(first) for name in frozen)


def test_an_unknown_freeze_target_is_rejected(tiny_model_config: ModelConfig) -> None:
    config = ModelConfig(**{**tiny_model_config.__dict__, "freeze_until": "nope"})
    with pytest.raises(ModelError, match="not a top-level module"):
        build_model(config, num_classes=3)


def test_frozen_batchnorm_stays_in_eval_mode(tiny_model_config: ModelConfig) -> None:
    config = ModelConfig(**{**tiny_model_config.__dict__, "freeze_batchnorm": True})
    model, _ = build_model(config, num_classes=3)
    model.train()

    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert norms and all(not m.training for m in norms)
    assert all(not p.requires_grad for m in norms for p in m.parameters())


def test_missing_local_weights_are_reported(tiny_model_config: ModelConfig, tmp_path: Path) -> None:
    config = ModelConfig(
        **{
            **tiny_model_config.__dict__,
            "pretrained": True,
            "pretrained_path": str(tmp_path / "x.pt"),
        }
    )
    with pytest.raises(ModelError, match="does not exist"):
        build_model(config, num_classes=3)


def test_local_weights_round_trip(tiny_model_config: ModelConfig, tmp_path: Path) -> None:
    source, _ = build_model(tiny_model_config, num_classes=3)
    path = tmp_path / "backbone.pt"
    torch.save(source.backbone.state_dict(), path)

    config = ModelConfig(
        **{**tiny_model_config.__dict__, "pretrained": True, "pretrained_path": str(path)}
    )
    loaded, summary = build_model(config, num_classes=3)
    assert summary.pretrained_source == str(path)
    for left, right in zip(source.backbone.parameters(), loaded.backbone.parameters()):
        assert torch.allclose(left, right)


def test_the_head_starts_near_uniform(tiny_model_config: ModelConfig) -> None:
    model, _ = build_model(tiny_model_config, num_classes=3)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.randn(16, 3, 32, 32)), dim=1)
    assert float(probabilities.mean(dim=0).max()) < 0.6, "no class should start strongly preferred"


def test_ema_tracks_the_live_model(tiny_model_config: ModelConfig) -> None:
    model, _ = build_model(tiny_model_config, num_classes=3)
    ema = ModelEma(model, decay=0.5, warmup_steps=0)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    before = next(iter(ema.module.parameters())).clone()
    ema.update(model)
    after = next(iter(ema.module.parameters()))

    assert not torch.allclose(before, after), "the average must move towards the live weights"
    assert ema.updates == 1
    with torch.no_grad():
        assert ema(torch.randn(2, 3, 32, 32)).shape == (2, 3)


def test_ema_warmup_starts_slow(tiny_model_config: ModelConfig) -> None:
    model, _ = build_model(tiny_model_config, num_classes=3)
    ema = ModelEma(model, decay=0.99, warmup_steps=100)
    ema.updates = 0
    assert ema._current_decay() == pytest.approx(0.0, abs=1e-9)
    ema.updates = 10_000
    assert ema._current_decay() == pytest.approx(0.99, rel=1e-6)


def test_unwrap_returns_the_plain_module(tiny_model_config: ModelConfig) -> None:
    model, _ = build_model(tiny_model_config, num_classes=3)
    assert unwrap_model(model) is model
    assert unwrap_model(ModelEma(model)) is not None


def test_the_head_rejects_degenerate_geometry() -> None:
    with pytest.raises(ModelError, match="invalid head geometry"):
        ClassificationHead(in_features=0, num_classes=3)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def test_class_counts_include_empty_classes() -> None:
    counts = class_counts_from([0, 0, 2], num_classes=4)
    assert counts.tolist() == [2, 0, 1, 0]


def test_no_weighting_returns_none() -> None:
    assert compute_class_weights(np.array([10, 10]), ClassWeighting.NONE) is None


def test_inverse_weighting_favours_the_rare_class() -> None:
    weights = compute_class_weights(np.array([90, 10]), ClassWeighting.INVERSE)
    assert weights is not None
    assert weights[1] > weights[0]
    assert weights.mean() == pytest.approx(1.0)


def test_effective_number_weighting_is_bounded_by_inverse() -> None:
    counts = np.array([1000, 10])
    inverse = compute_class_weights(counts, ClassWeighting.INVERSE)
    effective = compute_class_weights(counts, ClassWeighting.EFFECTIVE_NUMBER)
    assert inverse is not None and effective is not None
    assert effective[1] / effective[0] < inverse[1] / inverse[0]


def test_an_empty_class_gets_zero_weight_not_infinity() -> None:
    weights = compute_class_weights(np.array([10, 0, 5]), ClassWeighting.INVERSE)
    assert weights is not None
    assert weights[1] == 0.0 and np.isfinite(weights).all()


def test_manual_weights_must_match_the_class_count() -> None:
    with pytest.raises(LossError, match="entries"):
        compute_class_weights(np.array([5, 5, 5]), ClassWeighting.MANUAL, manual=[1.0, 2.0])
    with pytest.raises(LossError, match="manual_class_weights is not set"):
        compute_class_weights(np.array([5, 5]), ClassWeighting.MANUAL)


def test_weights_cannot_be_derived_from_an_empty_split() -> None:
    with pytest.raises(LossError, match="no samples"):
        compute_class_weights(np.array([0, 0]), ClassWeighting.INVERSE)


@pytest.mark.parametrize(
    "name", [LossName.CROSS_ENTROPY, LossName.FOCAL, LossName.CLASS_BALANCED, LossName.LDAM]
)
def test_every_objective_builds_and_produces_a_finite_gradient(name: LossName) -> None:
    counts = class_counts_from([0] * 40 + [1] * 12 + [2] * 25, 3)
    criterion = build_loss(LossConfig(name=name), counts)

    logits = torch.randn(8, 3, requires_grad=True)
    targets = torch.randint(0, 3, (8,))
    loss = criterion(logits, targets)
    loss.backward()

    assert torch.isfinite(loss) and loss.item() > 0
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_focal_reduces_to_cross_entropy_at_gamma_zero() -> None:
    logits = torch.randn(16, 3)
    targets = torch.randint(0, 3, (16,))
    focal = FocalLoss(gamma=0.0)(logits, targets)
    plain = nn.CrossEntropyLoss()(logits, targets)
    assert focal.item() == pytest.approx(plain.item(), rel=1e-5)


def test_focal_down_weights_confident_examples() -> None:
    confident = torch.tensor([[8.0, -8.0, -8.0]])
    target = torch.tensor([0])
    assert (
        FocalLoss(gamma=2.0)(confident, target).item()
        < nn.CrossEntropyLoss()(confident, target).item()
    )


def test_ldam_needs_a_non_empty_split() -> None:
    with pytest.raises(LossError, match="non-empty"):
        LDAMLoss(class_counts=np.zeros(3))


def test_ldam_gives_the_rarest_class_the_largest_margin() -> None:
    loss = LDAMLoss(class_counts=np.array([1000, 10, 100]), max_margin=0.5)
    margins = loss.margins.numpy()
    assert margins[1] == pytest.approx(0.5)
    assert margins[1] > margins[2] > margins[0]


def test_label_smoothing_raises_the_floor() -> None:
    counts = class_counts_from([0, 1, 2] * 10, 3)
    logits = torch.tensor([[10.0, 0.0, 0.0]])
    target = torch.tensor([0])
    plain = build_loss(LossConfig(label_smoothing=0.0), counts)(logits, target)
    smoothed = build_loss(LossConfig(label_smoothing=0.2), counts)(logits, target)
    assert smoothed.item() > plain.item()


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------


def _model():
    return build_model(ModelConfig(backbone="efficientnet_b0", pretrained=False), 3)[0]


def test_norm_and_bias_parameters_are_exempt_from_decay() -> None:
    groups = build_parameter_groups(_model(), OptimizerConfig(weight_decay=0.05))
    names = {group["name"]: group for group in groups}
    assert any(group["weight_decay"] == 0.0 for group in groups)
    assert any(group["weight_decay"] == 0.05 for group in groups)
    assert "backbone_no_decay" in names and "head_decay" in names


def test_the_backbone_gets_its_own_learning_rate() -> None:
    config = OptimizerConfig(lr=1e-3, backbone_lr_mult=0.1)
    groups = build_parameter_groups(_model(), config)
    backbone = [g for g in groups if g["name"].startswith("backbone")]
    head = [g for g in groups if g["name"].startswith("head")]
    assert all(g["lr"] == pytest.approx(1e-4) for g in backbone)
    assert all(g["lr"] == pytest.approx(1e-3) for g in head)


def test_frozen_parameters_are_excluded_entirely() -> None:
    model = build_model(
        ModelConfig(backbone="efficientnet_b0", pretrained=False, freeze_backbone=True), 3
    )[0]
    groups = build_parameter_groups(model, OptimizerConfig())
    assert all(group["name"].startswith("head") for group in groups)


def test_freezing_everything_is_reported_rather_than_silently_accepted() -> None:
    model = _model()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    with pytest.raises(OptimizerError, match="no trainable parameters"):
        build_optimizer(model, OptimizerConfig())


@pytest.mark.parametrize(
    "name", [OptimizerName.ADAMW, OptimizerName.ADAM, OptimizerName.SGD, OptimizerName.RMSPROP]
)
def test_every_optimizer_builds_and_steps(name: OptimizerName) -> None:
    model = _model()
    optimizer = build_optimizer(model, OptimizerConfig(name=name, lr=1e-3))
    model(torch.randn(2, 3, 32, 32)).sum().backward()
    optimizer.step()
    assert len(optimizer.param_groups) >= 1


def test_epsilon_is_raised_under_float16_and_left_alone_otherwise() -> None:
    config = OptimizerConfig(eps=1e-8)
    assert resolve_eps(config, AmpConfig(enabled=True, dtype=AmpDtype.FLOAT16)) == 1e-7
    assert resolve_eps(config, AmpConfig(enabled=True, dtype=AmpDtype.BFLOAT16)) == 1e-8
    assert resolve_eps(config, AmpConfig(enabled=False)) == 1e-8
    assert resolve_eps(OptimizerConfig(eps=1e-6), AmpConfig(enabled=True)) == 1e-6


def test_layer_decay_produces_increasing_rates() -> None:
    groups = build_parameter_groups(_model(), OptimizerConfig(lr=1e-3, layer_decay=0.75))
    scales = sorted({round(float(group.get("lr_scale", 1.0)), 6) for group in groups})
    assert len(scales) > 1, "layer decay must produce more than one rate"
    assert min(scales) > 0.0


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


def _optimizer(lr: float = 1e-3):
    return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=lr)


def test_cosine_decays_towards_the_floor() -> None:
    optimizer = _optimizer()
    bundle = build_scheduler(
        optimizer,
        SchedulerConfig(name=SchedulerName.COSINE, warmup_epochs=0, min_lr=1e-6),
        epochs=10,
        steps_per_epoch=4,
    )
    rates = []
    for _ in range(10):
        rates.append(bundle.last_lr(optimizer)[0])
        bundle.step(ScheduleInterval.EPOCH)

    assert rates[0] == pytest.approx(1e-3)
    assert rates[-1] < rates[0]
    assert all(later <= earlier + 1e-12 for earlier, later in zip(rates, rates[1:]))


def test_warmup_ramps_up_then_hands_over() -> None:
    optimizer = _optimizer()
    bundle = build_scheduler(
        optimizer,
        SchedulerConfig(name=SchedulerName.COSINE, warmup_epochs=3, warmup_start_factor=0.01),
        epochs=10,
        steps_per_epoch=1,
    )
    rates = []
    for _ in range(10):
        rates.append(bundle.last_lr(optimizer)[0])
        bundle.step(ScheduleInterval.EPOCH)

    assert rates[0] == pytest.approx(1e-5, rel=1e-3), "warm-up must start at the configured factor"
    assert rates[3] > rates[0], "the rate must climb during warm-up"
    assert rates[-1] < rates[3], "and decay afterwards"


def test_warmup_preserves_per_group_rates() -> None:
    # A warm-up that reset every group to one rate would silently discard the
    # backbone/head split the optimizer just established.
    optimizer = torch.optim.AdamW(
        [
            {"params": [torch.nn.Parameter(torch.zeros(2))], "lr": 1e-4},
            {"params": [torch.nn.Parameter(torch.zeros(2))], "lr": 1e-3},
        ]
    )
    bundle = build_scheduler(
        optimizer,
        SchedulerConfig(name=SchedulerName.COSINE, warmup_epochs=2),
        epochs=6,
        steps_per_epoch=1,
    )
    bundle.step(ScheduleInterval.EPOCH)
    first, second = bundle.last_lr(optimizer)
    assert second > first, "the two groups must keep their relative rates through warm-up"
    assert second / first == pytest.approx(10.0, rel=1e-6)


def test_a_step_schedule_ignores_epoch_boundaries() -> None:
    optimizer = _optimizer()
    bundle = build_scheduler(
        optimizer,
        SchedulerConfig(name=SchedulerName.COSINE, interval=ScheduleInterval.STEP, warmup_epochs=0),
        epochs=2,
        steps_per_epoch=5,
    )
    before = bundle.last_lr(optimizer)[0]
    bundle.step(ScheduleInterval.EPOCH)
    assert bundle.last_lr(optimizer)[0] == pytest.approx(before)
    bundle.step(ScheduleInterval.STEP)
    assert bundle.last_lr(optimizer)[0] != pytest.approx(before)


def test_the_plateau_schedule_requires_a_metric() -> None:
    optimizer = _optimizer()
    bundle = build_scheduler(
        optimizer,
        SchedulerConfig(name=SchedulerName.PLATEAU, warmup_epochs=0, patience=1),
        epochs=5,
        steps_per_epoch=1,
    )
    assert bundle.monitors_metric
    with pytest.raises(SchedulerError, match="validation metric"):
        bundle.step(ScheduleInterval.EPOCH)

    for _ in range(4):
        bundle.step(ScheduleInterval.EPOCH, metric=0.5)
    assert bundle.last_lr(optimizer)[0] < 1e-3


def test_a_constant_schedule_never_moves() -> None:
    optimizer = _optimizer()
    bundle = build_scheduler(
        optimizer,
        SchedulerConfig(name=SchedulerName.CONSTANT, warmup_epochs=0),
        epochs=4,
        steps_per_epoch=2,
    )
    for _ in range(4):
        bundle.step(ScheduleInterval.EPOCH)
    assert bundle.last_lr(optimizer)[0] == pytest.approx(1e-3)


@pytest.mark.parametrize(
    "name",
    [
        SchedulerName.COSINE,
        SchedulerName.STEP,
        SchedulerName.MULTISTEP,
        SchedulerName.EXPONENTIAL,
        SchedulerName.CONSTANT,
    ],
)
def test_every_epoch_schedule_builds_and_steps(name: SchedulerName) -> None:
    optimizer = _optimizer()
    bundle = build_scheduler(
        optimizer,
        SchedulerConfig(name=name, warmup_epochs=1, milestones=[2, 4]),
        epochs=6,
        steps_per_epoch=2,
    )
    for _ in range(6):
        bundle.step(ScheduleInterval.EPOCH)
    assert bundle.last_lr(optimizer)[0] > 0


def test_schedule_state_round_trips() -> None:
    # Cosine annealing computes each rate from the current one rather than in
    # closed form, so restoring it needs the optimizer state as well as the
    # scheduler state. That is exactly what the checkpoint stores, and this test
    # mirrors that path rather than a scheduler-only restore.
    optimizer = _optimizer()
    config = SchedulerConfig(name=SchedulerName.COSINE, warmup_epochs=0)
    first = build_scheduler(optimizer, config, epochs=8, steps_per_epoch=1)
    for _ in range(3):
        first.step(ScheduleInterval.EPOCH)
    scheduler_state = first.state_dict()
    optimizer_state = optimizer.state_dict()

    other = _optimizer()
    second = build_scheduler(other, config, epochs=8, steps_per_epoch=1)
    other.load_state_dict(optimizer_state)
    second.load_state_dict(scheduler_state)

    assert second.last_lr(other)[0] == pytest.approx(first.last_lr(optimizer)[0])
    second.step(ScheduleInterval.EPOCH)
    first.step(ScheduleInterval.EPOCH)
    assert second.last_lr(other)[0] == pytest.approx(first.last_lr(optimizer)[0])
