"""Optimizer construction and parameter grouping.

Three policies are applied when splitting parameters into groups, and each
exists to avoid a specific, well-documented fine-tuning failure:

* **No weight decay on normalisation and bias parameters.** Decaying a
  batch-norm scale towards zero shrinks activations rather than regularising
  them, and the effect is largest at the small batch sizes a Colab GPU allows.
* **A separate learning rate for the backbone.** A randomly initialised head
  produces large early gradients; without a slower backbone they wash out the
  pretrained features in the first few hundred steps.
* **Optional layer-wise decay** for transformer backbones, where a single
  backbone multiplier is too blunt.

The float16 epsilon adjustment is also handled here rather than left to the
caller - see :func:`resolve_eps`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.optim import Optimizer

from skin_fairness.config.schema import AmpConfig, OptimizerConfig
from skin_fairness.enums import AmpDtype, OptimizerName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "OptimizerError",
    "resolve_eps",
    "build_parameter_groups",
    "build_optimizer",
]

_LOGGER = get_logger(__name__)


class OptimizerError(SkinFairnessError):
    """Raised when an optimizer cannot be constructed."""


#: Smallest epsilon that survives float16. ``1e-8`` underflows to zero in half
#: precision, which turns the Adam denominator into a bare square root and makes
#: the first update after a small gradient explode.
_FLOAT16_MIN_EPS = 1e-7


def resolve_eps(config: OptimizerConfig, amp: AmpConfig) -> float:
    """Return an epsilon that is representable under the configured precision.

    Args:
        config: Optimizer configuration.
        amp: Mixed-precision configuration.

    Returns:
        The configured epsilon, raised to :data:`_FLOAT16_MIN_EPS` when float16
        autocast is active and the configured value would underflow.

    Note:
        This is corrected silently-but-loudly: the value is changed because the
        alternative is a training run that diverges for a reason invisible in the
        configuration, and the change is logged so it appears in the run record.
    """
    if amp.enabled and amp.dtype is AmpDtype.FLOAT16 and config.eps < _FLOAT16_MIN_EPS:
        _LOGGER.warning(
            "optimizer.eps=%g underflows in float16; raising it to %g for this run. Set "
            "training.amp.dtype=bfloat16 to keep the smaller epsilon.",
            config.eps,
            _FLOAT16_MIN_EPS,
        )
        return _FLOAT16_MIN_EPS
    return config.eps


def _is_no_decay(name: str, parameter: nn.Parameter) -> bool:
    """Report whether a parameter should be exempt from weight decay.

    Args:
        name: Fully qualified parameter name.
        parameter: The parameter itself.

    Returns:
        ``True`` for biases, one-dimensional parameters (which are the
        normalisation scales), and the position/class embeddings that
        transformer backbones expose.
    """
    if parameter.ndim <= 1 or name.endswith(".bias"):
        return True
    lowered = name.lower()
    return any(token in lowered for token in ("pos_embed", "cls_token", "dist_token", ".gamma"))


def _layer_decay_groups(
    model: nn.Module,
    weight_decay: float,
    layer_decay: float,
) -> Optional[List[Dict[str, Any]]]:
    """Build layer-wise learning-rate groups for the backbone.

    Args:
        model: The assembled classifier.
        weight_decay: Base weight decay.
        layer_decay: Per-layer decay factor in ``(0, 1]``.

    Returns:
        Parameter groups carrying an ``lr_scale`` per layer, or ``None`` when the
        backbone does not expose the layer structure ``timm`` needs. Returning
        ``None`` rather than raising lets the caller fall back to the simple
        two-group split with a warning, because layer decay is an optimisation
        rather than a correctness requirement.
    """
    backbone = getattr(model, "backbone", None)
    if backbone is None or not hasattr(backbone, "group_matcher"):
        return None
    try:
        from timm.optim import param_groups_layer_decay
    except ImportError:  # pragma: no cover - timm always ships this
        return None

    try:
        groups = param_groups_layer_decay(
            backbone,
            weight_decay=weight_decay,
            layer_decay=layer_decay,
            weight_decay_exclude_1d=True,
        )
    except Exception as error:  # noqa: BLE001 - fall back rather than fail the run
        _LOGGER.warning("Layer-wise decay is unavailable for this backbone (%s)", error)
        return None
    return list(groups)


def build_parameter_groups(
    model: nn.Module,
    config: OptimizerConfig,
) -> List[Dict[str, Any]]:
    """Split a model's parameters into optimizer groups.

    Args:
        model: The assembled classifier, expected to expose ``backbone`` and
            ``head`` attributes.
        config: Optimizer configuration.

    Returns:
        Parameter groups carrying their own ``lr`` and ``weight_decay``. Frozen
        parameters are excluded entirely rather than passed with
        ``requires_grad=False``, so optimizer state is never allocated for them.
    """
    head = getattr(model, "head", None)

    if config.layer_decay is not None:
        groups = _with_layer_decay(model, head, config)
        if groups is not None:
            return groups
        _LOGGER.warning(
            "optimizer.layer_decay is set but this backbone does not support it; falling back "
            "to a backbone/head split with backbone_lr_mult=%.3g",
            config.backbone_lr_mult,
        )

    return _backbone_head_groups(model, head, config)


def _head_groups(head: Optional[nn.Module], config: OptimizerConfig) -> List[Dict[str, Any]]:
    """Build the decay and no-decay groups for the classification head.

    Args:
        head: The head module, or ``None``.
        config: Optimizer configuration.

    Returns:
        Zero, one or two groups, all at the full learning rate.
    """
    if head is None:
        return []

    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, parameter in head.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if _is_no_decay(name, parameter) else decay).append(parameter)

    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append(
            {
                "params": decay,
                "weight_decay": config.weight_decay,
                "lr": config.lr,
                "name": "head_decay",
            }
        )
    if no_decay:
        groups.append(
            {"params": no_decay, "weight_decay": 0.0, "lr": config.lr, "name": "head_no_decay"}
        )
    return groups


def _with_layer_decay(
    model: nn.Module, head: Optional[nn.Module], config: OptimizerConfig
) -> Optional[List[Dict[str, Any]]]:
    """Build layer-decayed backbone groups plus the head groups.

    Args:
        model: The assembled classifier.
        head: The classification head.
        config: Optimizer configuration.

    Returns:
        The combined groups, or ``None`` when the backbone does not expose the
        layer structure layer decay needs.
    """
    assert config.layer_decay is not None
    groups = _layer_decay_groups(model, config.weight_decay, config.layer_decay)
    if groups is None:
        return None

    for group in groups:
        group.setdefault("lr_scale", 1.0)
        group["lr"] = config.lr * float(group["lr_scale"])
    groups.extend(_head_groups(head, config))

    _LOGGER.info(
        "Built %d layer-decayed parameter group(s) (layer_decay=%.3f)",
        len(groups),
        config.layer_decay,
    )
    return groups


def _backbone_head_groups(
    model: nn.Module, head: Optional[nn.Module], config: OptimizerConfig
) -> List[Dict[str, Any]]:
    """Split parameters into backbone and head, each with and without decay.

    Args:
        model: The assembled classifier.
        head: The classification head.
        config: Optimizer configuration.

    Returns:
        Up to four groups, each carrying its own learning rate and decay.
    """
    head_ids = {id(parameter) for parameter in head.parameters()} if head is not None else set()

    buckets: Dict[Tuple[str, bool], List[nn.Parameter]] = {
        ("backbone", True): [],
        ("backbone", False): [],
        ("head", True): [],
        ("head", False): [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        section = "head" if id(parameter) in head_ids else "backbone"
        buckets[(section, _is_no_decay(name, parameter))].append(parameter)

    groups: List[Dict[str, Any]] = []
    for (section, no_decay), parameters in buckets.items():
        if not parameters:
            continue
        multiplier = config.backbone_lr_mult if section == "backbone" else 1.0
        groups.append(
            {
                "params": parameters,
                "lr": config.lr * multiplier,
                "weight_decay": 0.0 if no_decay else config.weight_decay,
                "name": f"{section}_{'no_decay' if no_decay else 'decay'}",
            }
        )

    total = sum(sum(p.numel() for p in group["params"]) for group in groups)
    _LOGGER.info(
        "Parameter groups: %s (%s trainable parameter(s))",
        {group["name"]: f"lr={group['lr']:.2e}, wd={group['weight_decay']:g}" for group in groups},
        f"{total:,}",
    )
    return groups


def build_optimizer(
    model: nn.Module,
    config: OptimizerConfig,
    amp: Optional[AmpConfig] = None,
) -> Optimizer:
    """Construct the configured optimizer.

    Args:
        model: The model whose parameters will be optimised.
        config: Optimizer configuration.
        amp: Mixed-precision configuration, consulted only to keep the epsilon
            representable under float16.

    Returns:
        The constructed optimizer.

    Raises:
        OptimizerError: If no parameter requires gradients, or the optimizer name
            is unsupported.
    """
    groups = build_parameter_groups(model, config)
    if not groups:
        raise OptimizerError(
            "no trainable parameters. Check model.freeze_backbone and model.freeze_until - "
            "freezing everything leaves nothing to optimise."
        )

    eps = resolve_eps(config, amp) if amp is not None else config.eps

    betas: Tuple[float, float] = (float(config.betas[0]), float(config.betas[1]))

    if config.name is OptimizerName.ADAMW:
        optimizer: Optimizer = torch.optim.AdamW(
            groups,
            lr=config.lr,
            betas=betas,
            eps=eps,
            weight_decay=config.weight_decay,
        )
    elif config.name is OptimizerName.ADAM:
        optimizer = torch.optim.Adam(
            groups,
            lr=config.lr,
            betas=betas,
            eps=eps,
            weight_decay=config.weight_decay,
        )
    elif config.name is OptimizerName.SGD:
        optimizer = torch.optim.SGD(
            groups,
            lr=config.lr,
            momentum=config.momentum,
            nesterov=config.nesterov and config.momentum > 0,
            weight_decay=config.weight_decay,
        )
    elif config.name is OptimizerName.RMSPROP:
        optimizer = torch.optim.RMSprop(
            groups,
            lr=config.lr,
            momentum=config.momentum,
            eps=eps,
            weight_decay=config.weight_decay,
        )
    else:  # pragma: no cover - guarded by the enum
        raise OptimizerError(f"unsupported optimizer {config.name!r}")

    _LOGGER.info(
        "Optimizer: %s (lr=%.2e, weight_decay=%g, eps=%g, groups=%d)",
        config.name.value,
        config.lr,
        config.weight_decay,
        eps,
        len(optimizer.param_groups),
    )
    return optimizer


def base_learning_rates(optimizer: Optimizer) -> Sequence[float]:
    """Return each parameter group's configured learning rate.

    Args:
        optimizer: The optimizer to inspect.

    Returns:
        One learning rate per group, in group order. Captured before scheduling
        so a warm-up can be expressed as a multiplier without losing the
        per-group differences the grouping just established.
    """
    return [float(group["lr"]) for group in optimizer.param_groups]
