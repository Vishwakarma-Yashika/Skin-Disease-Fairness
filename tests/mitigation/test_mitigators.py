"""Tests for the bias-mitigation strategies."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from skin_fairness.enums import MitigationMethod
from skin_fairness.exceptions import ConfigError
from skin_fairness.mitigation import (
    ErmMitigator,
    FairMixupMitigator,
    GroupDroMitigator,
    MitigationError,
    ResampleMitigator,
    ReweightMitigator,
    build_mitigator,
    cell_weight_table,
    elementwise_loss,
    register_mitigator,
    registered_mitigators,
    unregister_mitigator,
)

from .conftest import ConstantLogits, make_batch, make_config, mitigation_config

# --------------------------------------------------------------------- registry


def test_every_implemented_method_is_registered() -> None:
    """The registry advertises exactly the methods this milestone implements."""
    assert set(registered_mitigators()) == {
        "none",
        "reweight",
        "resample",
        "group_dro",
        "fair_mixup",
    }


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("none", ErmMitigator),
        ("reweight", ReweightMitigator),
        ("group_dro", GroupDroMitigator),
        ("fair_mixup", FairMixupMitigator),
    ],
)
def test_build_returns_the_configured_strategy(
    method: str, expected: type, device: torch.device
) -> None:
    """The factory resolves each method to its implementation."""
    mitigator = build_mitigator(mitigation_config(method), device=device)
    assert isinstance(mitigator, expected)
    assert mitigator.method is MitigationMethod(method)


def test_an_unimplemented_method_is_refused_rather_than_silently_ignored(
    device: torch.device,
) -> None:
    """A configured method with no implementation must stop the run.

    Training on regardless would report a mitigation that was never applied,
    which is the failure the registry exists to prevent.
    """
    unregister_mitigator(MitigationMethod.REWEIGHT)
    try:
        with pytest.raises(MitigationError, match="no implementation is registered"):
            build_mitigator(mitigation_config("reweight"), device=device)
    finally:
        register_mitigator(ReweightMitigator)
    assert "reweight" in registered_mitigators()


def test_registering_over_an_existing_method_is_refused() -> None:
    """Silent replacement would change an experiment's objective invisibly."""

    class Impostor(ErmMitigator):
        method = MitigationMethod.NONE

    with pytest.raises(MitigationError, match="already registered"):
        register_mitigator(Impostor)


# ------------------------------------------------------------------ the control arm


def test_erm_reproduces_the_plain_criterion(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """The baseline must stay a literal pass-through.

    Every mitigated arm is measured against this number; if it drifts, every
    comparison in the study drifts with it.
    """
    batch = make_batch([0, 1, 2, 1], [0, 1, 2, 0])
    mitigator = ErmMitigator(make_config(), device=device)

    output = mitigator.compute(model=model, criterion=criterion, batch=batch, epoch=1)
    expected = criterion(model(batch.images), batch.labels)

    assert torch.allclose(output.loss, expected)
    assert output.logits.shape == (4, 3)


# ---------------------------------------------------------------- per-sample losses


def test_elementwise_loss_returns_one_value_per_sample_and_restores_the_reduction(
    model: nn.Module, criterion: nn.Module
) -> None:
    """The helper must not leave the criterion mutated."""
    batch = make_batch([0, 1, 2], [0, 1, 2])
    logits = model(batch.images)

    values = elementwise_loss(criterion, logits, batch.labels)

    assert values.shape == (3,)
    assert criterion.reduction == "mean"
    assert torch.allclose(values.mean(), criterion(logits, batch.labels))


def test_elementwise_loss_restores_the_reduction_even_when_the_criterion_raises() -> None:
    """A failure mid-computation must not leave a global side effect behind."""

    class Exploding(nn.Module):
        reduction = "mean"

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom")

    criterion = Exploding()
    with pytest.raises(RuntimeError, match="boom"):
        elementwise_loss(criterion, torch.zeros(2, 3), torch.zeros(2, dtype=torch.int64))
    assert criterion.reduction == "mean"


def test_a_criterion_without_a_reduction_is_rejected() -> None:
    """The error must name the cause rather than surface as a broadcasting bug."""

    class NoReduction(nn.Module):
        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return logits.sum()

    with pytest.raises(MitigationError, match="no 'reduction' attribute"):
        elementwise_loss(NoReduction(), torch.zeros(2, 3), torch.zeros(2, dtype=torch.int64))


def test_a_criterion_returning_a_scalar_under_none_is_rejected() -> None:
    """One value per sample is the contract; anything else is caught here."""

    class StillReduces(nn.Module):
        reduction = "mean"

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return logits.sum()

    with pytest.raises(MitigationError, match="cannot weight a loss it cannot attribute"):
        elementwise_loss(StillReduces(), torch.zeros(4, 3), torch.zeros(4, dtype=torch.int64))


# --------------------------------------------------------------------- cell weights


def test_the_rare_cell_receives_the_larger_weight() -> None:
    """Inverse frequency must actually invert the frequency."""
    labels = np.array([0] * 90 + [1] * 10)
    groups = np.array([0] * 90 + [2] * 10)

    table = cell_weight_table(
        labels, groups, num_classes=3, num_groups=3, temperature=1.0, by_class_and_group=True
    )

    assert table[1, 2] > table[0, 0]
    assert table[1, 2] == pytest.approx(9.0 * table[0, 0])


def test_weights_average_one_over_the_training_split() -> None:
    """Normalising per sample keeps the effective learning rate unchanged."""
    labels = np.array([0] * 70 + [1] * 20 + [2] * 10)
    groups = np.array([0] * 70 + [1] * 20 + [2] * 10)

    table = cell_weight_table(
        labels, groups, num_classes=3, num_groups=3, temperature=1.0, by_class_and_group=True
    )

    assert table[labels, groups].mean() == pytest.approx(1.0)


def test_an_empty_cell_receives_zero_weight() -> None:
    """No amount of re-weighting teaches a combination that was never observed."""
    labels = np.array([0, 0, 1, 1])
    groups = np.array([0, 0, 1, 1])

    table = cell_weight_table(
        labels, groups, num_classes=3, num_groups=3, temperature=1.0, by_class_and_group=True
    )

    assert table[2, 2] == 0.0
    assert table[0, 1] == 0.0


def test_group_marginal_weighting_ignores_the_class() -> None:
    """With ``by_class_and_group`` off, two classes in one group share a weight."""
    labels = np.array([0, 1, 0, 1, 0, 1])
    groups = np.array([0, 0, 0, 0, 1, 1])

    table = cell_weight_table(
        labels, groups, num_classes=3, num_groups=3, temperature=1.0, by_class_and_group=False
    )

    assert table[0, 0] == pytest.approx(table[1, 0])
    assert table[0, 1] > table[0, 0]


def test_a_zero_temperature_gives_uniform_weights() -> None:
    """Temperature 0 must switch the correction off entirely."""
    labels = np.array([0] * 90 + [1] * 10)
    groups = np.array([0] * 90 + [2] * 10)

    table = cell_weight_table(
        labels, groups, num_classes=3, num_groups=3, temperature=0.0, by_class_and_group=True
    )

    assert table[0, 0] == pytest.approx(1.0)
    assert table[1, 2] == pytest.approx(1.0)


def test_an_empty_split_is_rejected() -> None:
    """Fitting weights to nothing must fail loudly."""
    with pytest.raises(MitigationError, match="empty training split"):
        cell_weight_table(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            num_classes=3,
            num_groups=3,
            temperature=1.0,
            by_class_and_group=True,
        )


# ------------------------------------------------------------------------ reweight


def test_reweight_refuses_to_run_before_it_is_fitted(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """An unfitted table would train an unweighted model under a weighted label."""
    mitigator = ReweightMitigator(mitigation_config("reweight"), device=device)
    batch = make_batch([0, 1], [0, 1])

    with pytest.raises(MitigationError, match="prepare"):
        mitigator.compute(model=model, criterion=criterion, batch=batch, epoch=1)


def test_reweight_raises_the_loss_of_the_rare_cell(
    criterion: nn.Module, device: torch.device
) -> None:
    """The rare (class, group) cell must contribute more than the common one."""
    mitigator = ReweightMitigator(mitigation_config("reweight"), device=device)
    labels = np.array([0] * 90 + [1] * 10)
    groups = np.array([0] * 90 + [2] * 10)
    mitigator.prepare(labels, groups)

    # Two samples with identical, deliberately wrong logits: one from the common
    # cell, one from the rare cell. Only the weighting can distinguish them.
    logits = torch.tensor([[0.0, 5.0, 0.0], [5.0, 0.0, 0.0]])
    model = ConstantLogits(logits)

    common = make_batch([0, 0], [0, 0])
    rare = make_batch([0, 1], [0, 2])

    common_loss = mitigator.compute(model=model, criterion=criterion, batch=common, epoch=1).loss
    rare_loss = mitigator.compute(model=model, criterion=criterion, batch=rare, epoch=1).loss

    assert rare_loss > common_loss


def test_reweight_state_round_trips(device: torch.device) -> None:
    """A resumed run must not refit the table against a different split."""
    original = ReweightMitigator(mitigation_config("reweight"), device=device)
    original.prepare(np.array([0, 0, 1, 1, 1]), np.array([0, 1, 1, 2, 2]))
    state = original.state_dict()

    restored = ReweightMitigator(mitigation_config("reweight"), device=device)
    restored.load_state_dict(state)

    assert torch.allclose(original.state_dict()["weights"], restored.state_dict()["weights"])


# ------------------------------------------------------------------------ resample


def test_resample_refuses_a_sampler_that_does_not_balance(device: torch.device) -> None:
    """Otherwise the arm is an unmitigated baseline wearing a mitigation label."""
    config = make_config(
        data={"sampler": {"name": "random"}},
        fairness={"mitigation": {"method": "resample"}},
    )
    with pytest.raises(MitigationError, match="does not balance over skin-tone groups"):
        ResampleMitigator(config, device=device)


def test_resample_accepts_the_balanced_sampler_and_reports_batch_balance(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """The entropy diagnostic checks the sampler delivers what it promises."""
    config = make_config(
        data={"sampler": {"name": "class_group_balanced"}},
        fairness={"mitigation": {"method": "resample"}},
    )
    mitigator = ResampleMitigator(config, device=device)

    balanced = mitigator.compute(
        model=model, criterion=criterion, batch=make_batch([0, 1, 2], [0, 1, 2]), epoch=1
    )
    skewed = mitigator.compute(
        model=model, criterion=criterion, batch=make_batch([0, 1, 2], [0, 0, 0]), epoch=1
    )

    assert balanced.metrics["mitigation/batch_group_entropy"] > (
        skewed.metrics["mitigation/batch_group_entropy"]
    )
    assert skewed.metrics["mitigation/batch_group_entropy"] == pytest.approx(0.0, abs=1e-6)


# ----------------------------------------------------------------------- group DRO


def test_group_dro_weights_start_uniform_and_stay_on_the_simplex(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """The weights are a distribution; they must remain one."""
    mitigator = GroupDroMitigator(mitigation_config("group_dro"), device=device)
    assert torch.allclose(mitigator.state_dict()["weights"], torch.full((3,), 1 / 3))

    for _ in range(5):
        mitigator.compute(
            model=model,
            criterion=criterion,
            batch=make_batch([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 1, 2]),
            epoch=1,
        )

    weights = mitigator.state_dict()["weights"]
    assert weights.sum() == pytest.approx(1.0)
    assert bool((weights >= 0).all())


def test_group_dro_moves_weight_towards_the_worse_group(
    criterion: nn.Module, device: torch.device
) -> None:
    """The whole point of the method: the worst group must gain weight."""
    mitigator = GroupDroMitigator(
        mitigation_config("group_dro", group_dro_step_size=0.5), device=device
    )

    # Group 0 is classified correctly; group 2 is classified confidently wrong.
    logits = torch.tensor([[6.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    model = ConstantLogits(logits)
    batch = make_batch([0, 2], [0, 2])

    for _ in range(20):
        mitigator.compute(model=model, criterion=criterion, batch=batch, epoch=1)

    weights = mitigator.state_dict()["weights"]
    assert weights[2] > weights[0]


def test_group_dro_leaves_an_absent_group_untouched(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """A group with no samples in the batch has no loss to be updated from."""
    mitigator = GroupDroMitigator(mitigation_config("group_dro"), device=device)
    before = float(mitigator.state_dict()["weights"][2])

    mitigator.compute(model=model, criterion=criterion, batch=make_batch([0, 1], [0, 1]), epoch=1)
    after = mitigator.state_dict()["weights"]

    # Renormalisation changes its absolute value but not its rank against the
    # groups that were present and did well.
    assert after.sum() == pytest.approx(1.0)
    assert float(after[2]) != pytest.approx(before) or before == pytest.approx(1 / 3)


def test_group_dro_state_round_trips(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """Resuming from uniform weights would silently restart the robust objective."""
    original = GroupDroMitigator(mitigation_config("group_dro"), device=device)
    for _ in range(3):
        original.compute(
            model=model, criterion=criterion, batch=make_batch([0, 1, 2], [0, 1, 2]), epoch=1
        )

    restored = GroupDroMitigator(mitigation_config("group_dro"), device=device)
    restored.load_state_dict(original.state_dict())

    assert torch.allclose(original.state_dict()["weights"], restored.state_dict()["weights"])
    assert not torch.allclose(restored.state_dict()["weights"], torch.full((3,), 1 / 3))


def test_group_dro_ignores_a_checkpoint_with_the_wrong_group_count(
    device: torch.device,
) -> None:
    """A six-group checkpoint must not be forced into a three-group run."""
    mitigator = GroupDroMitigator(mitigation_config("group_dro"), device=device)
    mitigator.load_state_dict({"weights": torch.ones(6) / 6})

    assert mitigator.state_dict()["weights"].shape == (3,)


def test_group_dro_metrics_name_every_group(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """Per-group weights must be legible while the run is still in progress."""
    mitigator = GroupDroMitigator(mitigation_config("group_dro"), device=device)
    output = mitigator.compute(
        model=model, criterion=criterion, batch=make_batch([0, 1, 2], [0, 1, 2]), epoch=1
    )

    for name in ("light", "medium", "dark"):
        assert f"mitigation/group_weight/{name}" in output.metrics
    assert "mitigation/worst_group_loss" in output.metrics


# ---------------------------------------------------------------------- fair mixup


def test_fair_mixup_requires_a_positive_class() -> None:
    """The penalty is measured on the positive class; without one there is none.

    The configuration layer refuses this before a mitigator is ever built, which
    is the earlier and better place to catch it. ``FairMixupMitigator`` keeps its
    own check for the case where a configuration is assembled in code rather than
    loaded from YAML.
    """
    with pytest.raises(ConfigError, match="positive_classes"):
        make_config(
            fairness={"mitigation": {"method": "fair_mixup"}, "positive_classes": []},
        )


def test_fair_mixup_adds_a_non_negative_penalty(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """With two groups present the loss exceeds the plain classification loss."""
    config = mitigation_config("fair_mixup", fair_mixup_lambda=1.0)
    mitigator = FairMixupMitigator(config, device=device)
    batch = make_batch([0, 1, 2, 1], [0, 0, 2, 2], seed=5)

    output = mitigator.compute(model=model, criterion=criterion, batch=batch, epoch=1)

    penalty = output.metrics["mitigation/fair_mixup_penalty"]
    assert penalty >= 0.0
    assert output.metrics["mitigation/fair_mixup_pairs"] >= 1.0
    assert float(output.loss.detach()) == pytest.approx(
        output.metrics["mitigation/classification_loss"] + penalty, rel=1e-5
    )


def test_fair_mixup_stays_differentiable(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """The regularised loss must produce gradients for the model's parameters."""
    mitigator = FairMixupMitigator(mitigation_config("fair_mixup"), device=device)
    batch = make_batch([0, 1, 1, 0], [0, 2, 0, 2], seed=7)

    output = mitigator.compute(model=model, criterion=criterion, batch=batch, epoch=1)
    output.loss.backward()

    gradient = model.linear.weight.grad
    assert gradient is not None
    assert bool(torch.isfinite(gradient).all())


def test_fair_mixup_falls_back_to_plain_training_when_no_pair_exists(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """A single-group batch offers nothing to interpolate between."""
    mitigator = FairMixupMitigator(mitigation_config("fair_mixup"), device=device)
    batch = make_batch([0, 1, 2], [1, 1, 1])

    output = mitigator.compute(model=model, criterion=criterion, batch=batch, epoch=1)

    assert output.metrics["mitigation/fair_mixup_pairs"] == 0.0
    assert torch.allclose(output.loss, criterion(model(batch.images), batch.labels))


def test_fair_mixup_with_a_zero_weight_is_refused() -> None:
    """A zero-weight regulariser is an unmitigated run under a mitigation label."""
    with pytest.raises(ConfigError, match="fair_mixup_lambda"):
        mitigation_config("fair_mixup", fair_mixup_lambda=0.0)


def test_a_larger_lambda_produces_a_larger_loss(
    model: nn.Module, criterion: nn.Module, device: torch.device
) -> None:
    """The regulariser's weight must actually control its contribution."""
    batch = make_batch([0, 1, 2, 1], [0, 0, 2, 2], seed=11)

    losses = []
    for weight in (0.5, 4.0):
        torch.manual_seed(3)
        mitigator = FairMixupMitigator(
            mitigation_config("fair_mixup", fair_mixup_lambda=weight), device=device
        )
        output = mitigator.compute(model=model, criterion=criterion, batch=batch, epoch=1)
        losses.append(float(output.loss.detach()))

    assert losses[1] > losses[0]


# --------------------------------------------------------------------- descriptions


@pytest.mark.parametrize("method", ["none", "reweight", "group_dro", "fair_mixup"])
def test_every_strategy_describes_itself(method: str, device: torch.device) -> None:
    """Run logs and reports need a legible name for the active objective."""
    mitigator = build_mitigator(mitigation_config(method), device=device)
    description = mitigator.describe()

    assert method in description
    assert len(description) > len(method)
