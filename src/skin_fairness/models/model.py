"""Backbone and classification head construction.

Design
------
Every backbone is created through ``timm`` as a *feature extractor*
(``num_classes=0``) and the classification head is always built by this module.
That single decision is what satisfies the requirement that new backbones can be
added without touching the trainer:

* the trainer only ever sees a :class:`SkinDiseaseClassifier`, whatever the
  backbone;
* head width follows the configured label scheme, so switching between the
  3-class and 9-class task changes no Python;
* head initialisation, dropout and freezing behave identically across
  architectures, instead of inheriting whatever each ``timm`` family happens to
  do;
* :meth:`SkinDiseaseClassifier.forward_features` exposes the shared
  representation, which is the seam a gradient-reversal adversary or a
  per-group head will attach to in Milestone 6 - without changing this class.

Adding a backbone is therefore a YAML edit: ``model.backbone`` accepts any name
``timm`` knows. ``efficientnet_b0``, ``resnet50``, ``efficientnet_b3``,
``convnext_tiny``, ``vit_base_patch16_224`` and ``swin_tiny_patch4_window7_224``
are all exercised by the test suite.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import timm
import torch
from torch import nn

from skin_fairness.config.schema import ModelConfig
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "ModelError",
    "ModelSummary",
    "ClassificationHead",
    "SkinDiseaseClassifier",
    "ModelEma",
    "build_model",
    "available_backbones",
]

_LOGGER = get_logger(__name__)


class ModelError(SkinFairnessError):
    """Raised when a model cannot be constructed or its weights loaded."""


@dataclass(frozen=True)
class ModelSummary:
    """Description of a constructed model, recorded in the run log and W&B.

    Attributes:
        backbone: ``timm`` model name.
        num_classes: Output units.
        num_features: Width of the pooled representation the head consumes.
        total_parameters: All parameters.
        trainable_parameters: Parameters that will receive gradients.
        frozen_parameters: Parameters excluded from optimisation.
        pretrained: Whether pretrained weights were requested.
        pretrained_source: Where the weights came from.
        head_hidden_dim: Width of the optional hidden layer in the head.
        channels_last: Whether the channels-last memory format is in use.
        compiled: Whether ``torch.compile`` was applied.
    """

    backbone: str
    num_classes: int
    num_features: int
    total_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    pretrained: bool
    pretrained_source: str
    head_hidden_dim: Optional[int]
    channels_last: bool
    compiled: bool

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the summary for logging and experiment tracking.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "backbone": self.backbone,
            "num_classes": self.num_classes,
            "num_features": self.num_features,
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "frozen_parameters": self.frozen_parameters,
            "trainable_fraction": round(
                self.trainable_parameters / max(self.total_parameters, 1), 4
            ),
            "pretrained": self.pretrained,
            "pretrained_source": self.pretrained_source,
            "head_hidden_dim": self.head_hidden_dim,
            "channels_last": self.channels_last,
            "compiled": self.compiled,
        }


class ClassificationHead(nn.Module):
    """Linear or two-layer classification head over pooled backbone features.

    Built here rather than delegated to ``timm`` so that dropout placement and
    initialisation are identical for every backbone, which is what makes a
    comparison across architectures a comparison of architectures.
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        *,
        hidden_dim: Optional[int] = None,
        drop_rate: float = 0.0,
        head_dropout: float = 0.0,
    ) -> None:
        """Build the head.

        Args:
            in_features: Width of the pooled backbone representation.
            num_classes: Output units.
            hidden_dim: Width of an optional hidden layer. ``None`` gives a
                single linear layer.
            drop_rate: Dropout applied to the pooled features.
            head_dropout: Dropout applied inside the hidden block.

        Raises:
            ModelError: If the widths are not positive.
        """
        super().__init__()
        if in_features < 1 or num_classes < 1:
            raise ModelError(
                f"invalid head geometry: in_features={in_features}, num_classes={num_classes}"
            )

        layers: List[nn.Module] = []
        if drop_rate > 0.0:
            layers.append(nn.Dropout(drop_rate))
        if hidden_dim:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.GELU())
            if head_dropout > 0.0:
                layers.append(nn.Dropout(head_dropout))
            layers.append(nn.Linear(hidden_dim, num_classes))
        else:
            layers.append(nn.Linear(in_features, num_classes))

        self.layers = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialise the linear layers.

        Note:
            Weights use a truncated normal scaled by fan-in and biases start at
            zero, so the initial logits are near-uniform. A head that starts with
            a strong arbitrary preference would, on a class-imbalanced corpus,
            spend the first epochs unlearning it - and would do so unevenly
            across the rare (class, skin-tone) cells this project cares about.
        """
        for module in self.layers:
            if isinstance(module, nn.Linear):
                std = 1.0 / math.sqrt(module.in_features)
                nn.init.trunc_normal_(module.weight, std=std, a=-2 * std, b=2 * std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map pooled features to class logits.

        Args:
            features: ``(B, in_features)`` tensor.

        Returns:
            ``(B, num_classes)`` logits.
        """
        return self.layers(features)


class SkinDiseaseClassifier(nn.Module):
    """A ``timm`` backbone with this project's classification head.

    Example:
        >>> model = build_model(config.model, num_classes=3)   # doctest: +SKIP
        >>> logits = model(images)                             # doctest: +SKIP
        >>> features = model.forward_features(images)          # doctest: +SKIP
    """

    def __init__(
        self,
        backbone: nn.Module,
        head: ClassificationHead,
        *,
        num_features: int,
        num_classes: int,
        backbone_name: str = "",
        freeze_batchnorm: bool = False,
    ) -> None:
        """Assemble the model.

        Args:
            backbone: Feature extractor producing pooled features.
            head: Classification head.
            num_features: Width of the pooled representation.
            num_classes: Output units.
            backbone_name: ``timm`` name, retained for reporting.
            freeze_batchnorm: Keep normalisation layers in evaluation mode.
        """
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.num_features = num_features
        self.num_classes = num_classes
        self.backbone_name = backbone_name
        self.freeze_batchnorm = freeze_batchnorm

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return the pooled representation the head consumes.

        Args:
            images: ``(B, C, H, W)`` input batch.

        Returns:
            ``(B, num_features)`` pooled features.

        Note:
            This is the attachment point for the Milestone 6 adversary and for
            per-group heads. Exposing it now means those additions need no change
            to this class or to the trainer.
        """
        return self.backbone(images)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute class logits.

        Args:
            images: ``(B, C, H, W)`` input batch.

        Returns:
            ``(B, num_classes)`` logits.
        """
        return self.head(self.forward_features(images))

    def train(self, mode: bool = True) -> "SkinDiseaseClassifier":
        """Set training mode, honouring frozen normalisation layers.

        Args:
            mode: Whether to enable training mode.

        Returns:
            This module.

        Note:
            When ``freeze_batchnorm`` is set, normalisation layers are forced
            back to evaluation mode after the usual recursion. Without this they
            would keep updating their running statistics despite their affine
            parameters being frozen - which is the failure that makes "frozen"
            fine-tuning quietly non-deterministic at the small batch sizes a
            Colab GPU allows.
        """
        super().train(mode)
        if mode and self.freeze_batchnorm:
            for module in self.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self


class ModelEma(nn.Module):
    """Exponential moving average of model weights.

    Kept in this module rather than the trainer so that the averaged weights are
    a property of the model, and so the trainer's checkpoint logic treats them as
    just another state dict.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9998, warmup_steps: int = 0) -> None:
        """Create a frozen copy of the model to hold the average.

        Args:
            model: The live model to track.
            decay: Target decay factor.
            warmup_steps: Steps over which the effective decay ramps up towards
                ``decay``.
        """
        super().__init__()
        import copy

        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.updates = 0

    def _current_decay(self) -> float:
        """Return the decay to apply at the current step.

        Returns:
            The configured decay, ramped up from zero over the warm-up window.

        Note:
            Ramping matters because the average starts as a copy of a randomly
            initialised head. At full decay from step one, that random state
            would dominate the average for thousands of steps and the EMA
            checkpoint would score far worse than the live model.
        """
        if self.warmup_steps <= 0:
            return self.decay
        return self.decay * (1.0 - math.exp(-self.updates / float(self.warmup_steps)))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Fold the live model's weights into the average.

        Args:
            model: The live model.
        """
        self.updates += 1
        decay = self._current_decay()
        for ema_value, live_value in zip(
            self.module.state_dict().values(), model.state_dict().values()
        ):
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(decay).add_(live_value.detach(), alpha=1.0 - decay)
            else:
                ema_value.copy_(live_value)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Run the averaged model.

        Args:
            images: Input batch.

        Returns:
            Logits from the averaged weights.
        """
        return self.module(images)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def available_backbones(filter_text: str = "") -> List[str]:
    """List backbone names ``timm`` can build.

    Args:
        filter_text: Optional wildcard filter, for example ``"efficientnet*"``.

    Returns:
        Matching model names.
    """
    return list(timm.list_models(filter_text or "*", pretrained=False))


def _create_backbone(config: ModelConfig) -> Tuple[nn.Module, int]:
    """Create the ``timm`` feature extractor.

    Args:
        config: Model configuration.

    Returns:
        A ``(backbone, num_features)`` pair, where the backbone returns pooled
        features rather than logits.

    Raises:
        ModelError: If the backbone name is unknown, or pretrained weights were
            requested but could not be downloaded.
    """
    keywords: Dict[str, Any] = {
        "pretrained": config.pretrained and not config.pretrained_path,
        "num_classes": 0,
        "in_chans": config.in_channels,
        "drop_rate": 0.0,
        "drop_path_rate": config.drop_path_rate,
    }
    if config.global_pool:
        keywords["global_pool"] = config.global_pool

    try:
        backbone = timm.create_model(config.backbone, **keywords)
    except TypeError:
        # A handful of architectures do not accept every knob; retry without the
        # optional ones rather than failing on a cosmetic incompatibility.
        keywords.pop("global_pool", None)
        keywords.pop("drop_path_rate", None)
        _LOGGER.warning(
            "%s does not accept global_pool/drop_path_rate; building it without them",
            config.backbone,
        )
        try:
            backbone = timm.create_model(config.backbone, **keywords)
        except Exception as error:  # noqa: BLE001
            raise ModelError(f"could not create backbone {config.backbone!r}: {error}") from error
    except RuntimeError as error:
        raise ModelError(
            f"could not create backbone {config.backbone!r}: {error}. If this is a download "
            "failure, set model.pretrained=false or supply model.pretrained_path."
        ) from error
    except Exception as error:  # noqa: BLE001
        raise ModelError(
            f"unknown backbone {config.backbone!r}: {error}. Any timm model name is valid; "
            "see timm.list_models()."
        ) from error

    num_features = int(getattr(backbone, "num_features", 0))
    if num_features < 1:
        with torch.no_grad():
            probe = backbone(torch.zeros(1, config.in_channels, 224, 224))
        num_features = int(probe.shape[-1])
    return backbone, num_features


def _load_local_weights(model: nn.Module, path: Path, strict: bool) -> None:
    """Load backbone weights from a local checkpoint.

    Args:
        model: The backbone to load into.
        path: Checkpoint file.
        strict: Require an exact key match.

    Raises:
        ModelError: If the file is missing or its contents cannot be applied.
    """
    if not path.is_file():
        raise ModelError(f"model.pretrained_path does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001 - torch raises a variety of types
        raise ModelError(f"could not read pretrained weights from {path}: {error}") from error

    state = payload
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
    if not isinstance(state, dict):
        raise ModelError(f"{path} does not contain a state dictionary")

    cleaned = {name.replace("module.", "", 1): value for name, value in state.items()}
    incompatible = model.load_state_dict(cleaned, strict=strict)
    if getattr(incompatible, "missing_keys", None):
        _LOGGER.warning("Local weights are missing %d key(s)", len(incompatible.missing_keys))
    if getattr(incompatible, "unexpected_keys", None):
        _LOGGER.warning(
            "Local weights have %d unexpected key(s)", len(incompatible.unexpected_keys)
        )
    _LOGGER.info("Loaded pretrained weights from %s", path)


def _apply_freezing(model: SkinDiseaseClassifier, config: ModelConfig) -> None:
    """Freeze backbone parameters according to the configuration.

    Args:
        model: The assembled model.
        config: Model configuration.

    Raises:
        ModelError: If ``freeze_until`` names a module the backbone does not
            have. Silently training everything when the caller asked for partial
            freezing would produce a run that does not match its own config.
    """
    if config.freeze_backbone:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
        _LOGGER.info("Froze the entire backbone; only the head will be trained")
        return

    if not config.freeze_until:
        return

    names = [name for name, _ in model.backbone.named_children()]
    if config.freeze_until not in names:
        raise ModelError(
            f"model.freeze_until={config.freeze_until!r} is not a top-level module of "
            f"{config.backbone}. Available: {names}"
        )

    frozen: List[str] = []
    for name, child in model.backbone.named_children():
        for parameter in child.parameters():
            parameter.requires_grad_(False)
        frozen.append(name)
        if name == config.freeze_until:
            break
    _LOGGER.info("Froze backbone module(s) up to and including %r: %s", config.freeze_until, frozen)


def _freeze_normalisation(model: nn.Module) -> None:
    """Freeze the affine parameters of every normalisation layer.

    Args:
        model: The model to modify.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
            count += 1
    _LOGGER.info("Froze %d batch-normalisation layer(s)", count)


def _count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Count total and trainable parameters.

    Args:
        model: The model to inspect.

    Returns:
        A ``(total, trainable)`` pair.
    """
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return total, trainable


def build_model(
    config: ModelConfig,
    num_classes: int,
    *,
    device: Optional[torch.device] = None,
) -> Tuple[SkinDiseaseClassifier, ModelSummary]:
    """Build the classifier described by a model configuration.

    Args:
        config: Model configuration.
        num_classes: Output units, derived from the label scheme rather than
            configured independently.
        device: Device to move the model to. Left on CPU when omitted.

    Returns:
        A ``(model, summary)`` pair.

    Raises:
        ModelError: If the backbone cannot be created, local weights cannot be
            loaded, or the freezing policy names an unknown module.
    """
    if num_classes < 2:
        raise ModelError(f"num_classes must be at least 2, got {num_classes}")

    backbone, num_features = _create_backbone(config)

    source = "random"
    if config.pretrained_path:
        _load_local_weights(backbone, Path(config.pretrained_path), strict=False)
        source = str(config.pretrained_path)
    elif config.pretrained:
        source = f"timm:{config.backbone}"

    head = ClassificationHead(
        in_features=num_features,
        num_classes=num_classes,
        hidden_dim=config.head_hidden_dim,
        drop_rate=config.drop_rate,
        head_dropout=config.head_dropout,
    )
    model = SkinDiseaseClassifier(
        backbone=backbone,
        head=head,
        num_features=num_features,
        num_classes=num_classes,
        backbone_name=config.backbone,
        freeze_batchnorm=config.freeze_batchnorm,
    )

    _apply_freezing(model, config)
    if config.freeze_batchnorm:
        _freeze_normalisation(model)

    if config.channels_last:
        model.to(memory_format=torch.channels_last)  # type: ignore[call-overload]
    if device is not None:
        model.to(device)

    compiled = False
    if config.torch_compile:
        try:
            model = torch.compile(model)  # type: ignore[assignment]
            compiled = True
        except Exception as error:  # noqa: BLE001 - compilation is an optimisation
            _LOGGER.warning("torch.compile failed (%s); continuing uncompiled", error)

    total, trainable = _count_parameters(model)
    summary = ModelSummary(
        backbone=config.backbone,
        num_classes=num_classes,
        num_features=num_features,
        total_parameters=total,
        trainable_parameters=trainable,
        frozen_parameters=total - trainable,
        pretrained=config.pretrained,
        pretrained_source=source,
        head_hidden_dim=config.head_hidden_dim,
        channels_last=config.channels_last,
        compiled=compiled,
    )

    _LOGGER.info(
        "Built %s: %d class(es), %d feature(s), %s parameters (%s trainable, %.1f%%)",
        config.backbone,
        num_classes,
        num_features,
        f"{total:,}",
        f"{trainable:,}",
        100.0 * trainable / max(total, 1),
    )
    return model, summary


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module behind any wrapper.

    Args:
        model: A model, possibly compiled or EMA-wrapped.

    Returns:
        The plain module, so that state dictionaries are saved with stable keys
        regardless of whether ``torch.compile`` was used.
    """
    for attribute in ("_orig_mod", "module"):
        inner = getattr(model, attribute, None)
        if isinstance(inner, nn.Module):
            return unwrap_model(inner)
    return model


def iter_trainable(model: nn.Module) -> Iterable[Tuple[str, nn.Parameter]]:
    """Iterate over the parameters that will receive gradients.

    Args:
        model: The model to inspect.

    Yields:
        ``(name, parameter)`` pairs for trainable parameters only.
    """
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            yield name, parameter
