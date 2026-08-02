"""Registry of fairness metrics.

Adding a fairness metric means writing one function and decorating it:

.. code-block:: python

    @register_metric(FairnessMetric.MY_METRIC, higher_is_better=False)
    def _my_metric(context: GroupContext) -> FairnessValue:
        ...

Nothing else changes. The evaluator iterates ``fairness.metrics`` from the YAML
and calls the registry, so a new metric is available to every experiment, every
report format and every figure the moment it is registered - which is the
extensibility requirement this module exists to satisfy.

The registry stores the metric's *direction* alongside its function. Without
that, a report cannot tell whether a larger number is better, and "worst group
accuracy 0.61" and "accuracy gap 0.61" would be rendered identically despite
meaning opposite things.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

from skin_fairness.enums import FairnessMetric
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover - import cycle guard for annotations only
    from skin_fairness.fairness.metrics import GroupContext

__all__ = [
    "FairnessMetricError",
    "FairnessValue",
    "MetricKey",
    "register_metric",
    "unregister_metric",
    "compute_metric",
    "registered_metrics",
    "metric_direction",
    "describe_metric",
]

_LOGGER = get_logger(__name__)

#: A metric may be identified by its enum member or by its configuration name.
#: :class:`~skin_fairness.enums.FairnessMetric` subclasses :class:`str`, so the
#: two hash and compare identically and a registry keyed by one is reachable by
#: the other.  Accepting both lets an external package contribute a metric
#: without editing this project's enum, while YAML keeps enum validation.
MetricKey = Union[FairnessMetric, str]


class FairnessMetricError(SkinFairnessError):
    """Raised when a fairness metric is unknown or cannot be computed."""


def _name(metric: MetricKey) -> str:
    """Return the configuration name of a metric key.

    Args:
        metric: An enum member or a plain string.

    Returns:
        The string name.  Used for messages and logs, where reaching for
        ``.value`` on a string key would raise ``AttributeError`` and mask the
        error actually being reported.
    """
    return metric.value if isinstance(metric, FairnessMetric) else str(metric)


@dataclass(frozen=True)
class FairnessValue:
    """One fairness metric computed over one grouping scheme.

    Attributes:
        metric: Which metric this is.
        value: The headline scalar.
        higher_is_better: Direction of improvement. ``False`` for every gap:
            a gap of zero is parity.
        per_group: The underlying per-group quantity the metric summarises,
            when one exists. A gap is meaningless without it - "0.12" says
            nothing about which group is disadvantaged.
        best_group: Group with the most favourable value.
        worst_group: Group with the least favourable value.
        description: One-line explanation for the report.
        details: Extra structured context, such as the ABROCA reference group.
        undefined_groups: Groups excluded from the computation, with the reason.
    """

    metric: MetricKey
    value: float
    higher_is_better: bool = False
    per_group: Dict[str, float] = field(default_factory=dict)
    best_group: Optional[str] = None
    worst_group: Optional[str] = None
    description: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    undefined_groups: Dict[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        """Return the metric's configuration name.

        Returns:
            The enum value, as used in YAML and in metric keys.
        """
        return _name(self.metric)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the value for a JSON report.

        Returns:
            A JSON-serialisable dictionary with ``NaN`` rendered as ``None``.
        """
        import math

        def _clean(number: float) -> Optional[float]:
            return (
                float(number)
                if isinstance(number, (int, float)) and math.isfinite(number)
                else None
            )

        return {
            "metric": self.name,
            "value": _clean(self.value),
            "higher_is_better": self.higher_is_better,
            "per_group": {key: _clean(number) for key, number in self.per_group.items()},
            "best_group": self.best_group,
            "worst_group": self.worst_group,
            "description": self.description,
            "details": dict(self.details),
            "undefined_groups": dict(self.undefined_groups),
        }


#: Metric name to implementation.
_REGISTRY: Dict[MetricKey, Callable[["GroupContext"], FairnessValue]] = {}

#: Metric name to direction of improvement.
_DIRECTION: Dict[MetricKey, bool] = {}

#: Metric name to one-line description.
_DESCRIPTION: Dict[MetricKey, str] = {}


def register_metric(
    metric: MetricKey,
    *,
    higher_is_better: bool = False,
    description: str = "",
) -> Callable[
    [Callable[["GroupContext"], FairnessValue]], Callable[["GroupContext"], FairnessValue]
]:
    """Return a decorator registering a fairness metric implementation.

    Args:
        metric: The metric being implemented, as a
            :class:`~skin_fairness.enums.FairnessMetric` member or a plain
            string.  Use the enum for anything that should be nameable from
            YAML, since that is what the configuration layer validates against.
        higher_is_better: Whether a larger value is more favourable. ``False``
            for gaps and disparities; ``True`` only for measures like worst-group
            accuracy.
        description: One-line explanation shown in reports.

    Returns:
        A decorator that records the function and returns it unchanged.

    Raises:
        FairnessMetricError: If a different implementation is already registered
            for this metric. Re-registering the same function is permitted so
            that a module reload in a notebook is harmless.
    """

    def decorator(
        function: Callable[["GroupContext"], FairnessValue],
    ) -> Callable[["GroupContext"], FairnessValue]:
        existing = _REGISTRY.get(metric)
        if existing is not None and existing is not function:
            raise FairnessMetricError(
                f"fairness metric {_name(metric)!r} is already implemented by "
                f"{existing.__module__}.{existing.__qualname__}"
            )
        _REGISTRY[metric] = function
        _DIRECTION[metric] = higher_is_better
        _DESCRIPTION[metric] = description
        _LOGGER.debug("Registered fairness metric %r", _name(metric))
        return function

    return decorator


def unregister_metric(metric: MetricKey) -> bool:
    """Remove a metric implementation from the registry.

    Args:
        metric: The metric to remove.

    Returns:
        ``True`` when an implementation was removed, ``False`` when the metric
        was not registered.

    Note:
        Provided so that a replacement implementation can be installed
        deliberately - registering over an existing name is rejected precisely
        so it cannot happen by accident.
    """
    removed = _REGISTRY.pop(metric, None) is not None
    _DIRECTION.pop(metric, None)
    _DESCRIPTION.pop(metric, None)
    if removed:
        _LOGGER.debug("Unregistered fairness metric %r", _name(metric))
    return removed


def compute_metric(metric: MetricKey, context: "GroupContext") -> FairnessValue:
    """Compute one registered fairness metric.

    Args:
        metric: The metric to compute.
        context: Per-group statistics and raw arrays for one grouping scheme.

    Returns:
        The computed value.

    Raises:
        FairnessMetricError: If the metric has no implementation. The message
            lists what is registered, because the usual cause is a name in
            ``fairness.metrics`` that no longer exists.
    """
    function = _REGISTRY.get(metric)
    if function is None:
        raise FairnessMetricError(
            f"no implementation registered for fairness metric {_name(metric)!r}. "
            f"Registered: {[_name(item) for item in registered_metrics()]}"
        )
    value = function(context)
    return FairnessValue(
        metric=value.metric,
        value=value.value,
        higher_is_better=_DIRECTION.get(metric, value.higher_is_better),
        per_group=value.per_group,
        best_group=value.best_group,
        worst_group=value.worst_group,
        description=value.description or _DESCRIPTION.get(metric, ""),
        details=value.details,
        undefined_groups=value.undefined_groups,
    )


def registered_metrics() -> List[MetricKey]:
    """List every metric with an implementation.

    Returns:
        Registered metrics, in configuration-name order.
    """
    return sorted(_REGISTRY, key=_name)


def metric_direction(metric: MetricKey) -> bool:
    """Return whether a larger value of a metric is better.

    Args:
        metric: The metric to describe.

    Returns:
        ``True`` when higher is better. Defaults to ``False`` for unregistered
        metrics, since almost every fairness measure is a disparity.
    """
    return _DIRECTION.get(metric, False)


def describe_metric(metric: MetricKey) -> str:
    """Return a metric's one-line description.

    Args:
        metric: The metric to describe.

    Returns:
        The registered description, or an empty string.
    """
    return _DESCRIPTION.get(metric, "")
