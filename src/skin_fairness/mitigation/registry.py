"""Registry of bias-mitigation strategies.

Adding a method means writing one class and decorating it:

.. code-block:: python

    @register_mitigator
    class MyMitigator(Mitigator):
        method = MitigationMethod.MY_METHOD

        def compute(self, *, model, criterion, batch, epoch):
            ...

Nothing else changes. :func:`build_mitigator` reads ``fairness.mitigation.method``
from the configuration and returns the registered class, so a new method becomes
available to the trainer, the checkpointer and every report the moment it is
registered - the same extensibility contract the fairness-metric registry
provides for measurement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Type

import torch

from skin_fairness.enums import MitigationMethod
from skin_fairness.mitigation.base import MitigationError, Mitigator
from skin_fairness.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from skin_fairness.config.schema import ExperimentConfig

__all__ = [
    "register_mitigator",
    "unregister_mitigator",
    "registered_mitigators",
    "build_mitigator",
]

_LOGGER = get_logger(__name__)

_REGISTRY: Dict[MitigationMethod, Type[Mitigator]] = {}


def register_mitigator(cls: Type[Mitigator]) -> Type[Mitigator]:
    """Register a mitigation strategy under the method it declares.

    Args:
        cls: A :class:`~skin_fairness.mitigation.base.Mitigator` subclass with a
            ``method`` class attribute.

    Returns:
        The class unchanged, so this works as a decorator.

    Raises:
        MitigationError: If the class declares no method, or the method is
            already registered. Silent replacement would mean an experiment
            running a different objective than its configuration names.
    """
    method = getattr(cls, "method", None)
    if method is None:
        raise MitigationError(
            f"{cls.__name__} does not declare a 'method' class attribute, so it cannot "
            "be registered."
        )
    if method in _REGISTRY and _REGISTRY[method] is not cls:
        raise MitigationError(
            f"mitigation method {method.value!r} is already registered to "
            f"{_REGISTRY[method].__name__}; refusing to replace it with {cls.__name__}."
        )
    _REGISTRY[method] = cls
    return cls


def unregister_mitigator(method: MitigationMethod) -> None:
    """Remove a strategy from the registry.

    Exists for tests that register a temporary strategy and must not leak it
    into the rest of the suite.

    Args:
        method: The method to remove. Removing an absent method is a no-op.
    """
    _REGISTRY.pop(method, None)


def registered_mitigators() -> List[str]:
    """List the registered method names.

    Returns:
        The method names, sorted.
    """
    return sorted(method.value for method in _REGISTRY)


def build_mitigator(config: "ExperimentConfig", *, device: torch.device) -> Mitigator:
    """Construct the strategy the configuration selects.

    Args:
        config: The validated experiment configuration.
        device: Device tensors owned by the strategy must live on.

    Returns:
        A ready mitigator. :meth:`Mitigator.prepare` has not yet been called.

    Raises:
        MitigationError: If the configured method has no registered
            implementation, which is what a configuration naming a method that
            was planned but never written would otherwise produce - a run that
            trains happily and reports a mitigation it never applied.
    """
    method = config.fairness.mitigation.method
    implementation = _REGISTRY.get(method)
    if implementation is None:
        raise MitigationError(
            f"fairness.mitigation.method is {method.value!r} but no implementation is "
            f"registered for it. Registered methods: {', '.join(registered_mitigators())}. "
            "Refusing to train, because the run would report a mitigation it did not apply."
        )

    mitigator = implementation(config, device=device)
    _LOGGER.info("Bias mitigation: %s", mitigator.describe())
    return mitigator
