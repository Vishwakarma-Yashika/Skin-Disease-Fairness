"""Construction of :class:`~skin_fairness.config.schema.ExperimentConfig` from YAML.

The loader implements four stages, in order:

1. **Composition** - a config file may declare a ``defaults:`` list naming other
   files to merge underneath it.  This gives Hydra-style layering
   (``base`` + ``data/fitzpatrick17k`` + ``model/resnet50``) with no runtime
   dependency beyond PyYAML, which matters on Colab where every extra package
   is another minute of setup.
2. **Overrides** - dotted ``key.path=value`` assignments from the command line
   are applied on top of the merged tree.  Values are parsed as YAML, so
   ``training.epochs=5``, ``model.pretrained=false`` and
   ``fairness.metrics=[accuracy_gap]`` all produce the correct Python types.
3. **Interpolation** - ``${a.b.c}``, ``${env:NAME}``, ``${env:NAME,fallback}``
   and ``${now:%Y%m%d}`` are resolved against the merged tree.
4. **Typed construction** - the tree is coerced into the frozen dataclass
   hierarchy.  Unknown keys are an error rather than a silent no-op, so a typo
   such as ``batchsize`` fails immediately instead of leaving the default in
   place and quietly changing the experiment.

Example:
    >>> config = load_config(                                   # doctest: +SKIP
    ...     "configs/experiment/baseline_resnet50_three_class.yaml",
    ...     overrides=["training.epochs=5", "seed=7"],
    ... )
    >>> config.num_classes                                      # doctest: +SKIP
    3
"""

from __future__ import annotations

import copy
import dataclasses
import datetime as _datetime
import os
import re
from enum import Enum
from functools import lru_cache
from pathlib import Path
from types import UnionType
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

import yaml

from skin_fairness.config.schema import ExperimentConfig
from skin_fairness.exceptions import ConfigError

__all__ = [
    "load_config",
    "load_config_dict",
    "compose_config_dict",
    "build_dataclass",
    "deep_merge",
    "apply_overrides",
    "resolve_interpolations",
    "config_to_dict",
    "flatten_config",
    "save_config",
    "find_configs_root",
]

_YAML_SUFFIXES: Tuple[str, ...] = (".yaml", ".yml")
_DEFAULTS_KEY = "defaults"
_SELF_MARKER = "_self_"
_INTERPOLATION_PATTERN = re.compile(r"\$\{([^{}]+)\}")
_MAX_INTERPOLATION_PASSES = 16


# ---------------------------------------------------------------------------
# YAML input
# ---------------------------------------------------------------------------


def _read_yaml(path: Path) -> Dict[str, Any]:
    """Read a single YAML document into a dictionary.

    Args:
        path: Path to the YAML file.

    Returns:
        The parsed mapping, or an empty dictionary for an empty file.

    Raises:
        ConfigError: If the file is missing, unparseable, or does not contain a
            top-level mapping.
    """
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            document = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ConfigError(f"failed to parse YAML in {path}: {error}") from error
    if document is None:
        return {}
    if not isinstance(document, dict):
        raise ConfigError(
            f"{path}: top-level YAML node must be a mapping, got {type(document).__name__}"
        )
    return document


def find_configs_root(start: Path) -> Path:
    """Locate the ``configs`` directory that ``start`` belongs to.

    Args:
        start: A config file or directory inside the configuration tree.

    Returns:
        The nearest enclosing directory named ``configs``, or the directory
        containing ``start`` when no such ancestor exists.  The fallback keeps
        ad-hoc configs outside the repository working.
    """
    candidate = start if start.is_dir() else start.parent
    for directory in [candidate, *candidate.parents]:
        if directory.name == "configs":
            return directory
    return candidate


def _parse_default_entry(entry: Any, source: Path) -> Tuple[Optional[str], Optional[str]]:
    """Interpret one item of a ``defaults:`` list.

    Args:
        entry: Either ``"base"`` (merge at the root), ``{"data": "fitzpatrick17k"}``
            (merge under the ``data`` key), ``"_self_"``, or ``{"data": None}``
            to disable a group inherited from a parent file.
        source: File the entry came from, used in error messages.

    Returns:
        A ``(group, name)`` pair.  ``group`` is ``None`` for a root-level merge;
        ``name`` is ``None`` when the entry disables a group.

    Raises:
        ConfigError: If the entry is neither a string nor a single-key mapping.
    """
    if isinstance(entry, str):
        return (None, entry)
    if isinstance(entry, Mapping):
        if len(entry) != 1:
            raise ConfigError(
                f"{source}: each mapping in '{_DEFAULTS_KEY}' must have exactly one key, "
                f"got {sorted(entry)}"
            )
        group, name = next(iter(entry.items()))
        if name is None:
            return (str(group), None)
        if not isinstance(name, str):
            raise ConfigError(
                f"{source}: '{_DEFAULTS_KEY}' entry {group!r} must name a file as a string, "
                f"got {type(name).__name__}"
            )
        return (str(group), name)
    raise ConfigError(
        f"{source}: '{_DEFAULTS_KEY}' entries must be strings or single-key mappings, "
        f"got {type(entry).__name__}"
    )


def _resolve_default_path(
    group: Optional[str], name: str, configs_root: Path, current_dir: Path
) -> Path:
    """Resolve a ``defaults:`` entry to a concrete file on disk.

    Args:
        group: Configuration group (sub-directory), or ``None`` for the root.
        name: File stem, optionally including a YAML suffix.
        configs_root: Root of the configuration tree.
        current_dir: Directory of the file declaring the default, searched as a
            fallback so that self-contained config bundles work.

    Returns:
        Path to the referenced configuration file.

    Raises:
        ConfigError: If no candidate path exists.
    """
    stem = Path(name)
    suffixes = ("",) if stem.suffix in _YAML_SUFFIXES else _YAML_SUFFIXES

    bases: List[Path] = []
    for root in (configs_root, current_dir):
        bases.append(root / group if group else root)
    if group:
        # Also allow a group file to live next to the referring file directly.
        bases.append(current_dir)

    candidates: List[Path] = []
    for base in bases:
        for suffix in suffixes:
            candidates.append(base / f"{name}{suffix}")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    label = f"{group}/{name}" if group else name
    tried = "\n  ".join(str(candidate) for candidate in dict.fromkeys(candidates))
    raise ConfigError(f"could not resolve '{_DEFAULTS_KEY}' entry {label!r}; tried:\n  {tried}")


def _compose(path: Path, configs_root: Path, stack: Tuple[Path, ...]) -> Dict[str, Any]:
    """Recursively merge a config file with everything in its ``defaults:`` list.

    Merge order is: each default in declaration order, then the file's own body
    (unless ``_self_`` positions it earlier).  Later merges win, so a file always
    overrides what it inherits.

    Args:
        path: Config file to compose.
        configs_root: Root of the configuration tree.
        stack: Chain of files currently being composed, used to detect cycles.

    Returns:
        The fully merged configuration tree.

    Raises:
        ConfigError: If a cyclic ``defaults:`` chain is detected or a referenced
            file cannot be resolved.
    """
    resolved = path.resolve()
    if resolved in stack:
        chain = " -> ".join(str(item) for item in (*stack, resolved))
        raise ConfigError(f"cyclic '{_DEFAULTS_KEY}' chain detected:\n  {chain}")

    raw = _read_yaml(resolved)
    body = {key: value for key, value in raw.items() if key != _DEFAULTS_KEY}
    defaults = raw.get(_DEFAULTS_KEY, [])

    if not isinstance(defaults, list):
        raise ConfigError(
            f"{resolved}: '{_DEFAULTS_KEY}' must be a list, got {type(defaults).__name__}"
        )

    merged: Dict[str, Any] = {}
    body_merged = False
    next_stack = (*stack, resolved)

    for entry in defaults:
        if entry == _SELF_MARKER:
            merged = deep_merge(merged, body)
            body_merged = True
            continue
        group, name = _parse_default_entry(entry, resolved)
        if name is None:
            merged.pop(str(group), None)
            continue
        target = _resolve_default_path(group, name, configs_root, resolved.parent)
        sub_tree = _compose(target, configs_root, next_stack)
        merged = deep_merge(merged, {group: sub_tree} if group else sub_tree)

    if not body_merged:
        merged = deep_merge(merged, body)
    return merged


# ---------------------------------------------------------------------------
# Merging and overriding
# ---------------------------------------------------------------------------


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge two mappings, with ``override`` taking precedence.

    Nested mappings are merged key by key.  Every other value - including lists -
    is replaced wholesale.  Lists are deliberately *not* concatenated: a config
    that sets ``fairness.metrics`` means "these metrics", not "these in addition
    to the inherited ones".

    Args:
        base: The lower-precedence mapping.
        override: The higher-precedence mapping.

    Returns:
        A new merged dictionary. Neither input is modified.
    """
    result: Dict[str, Any] = dict(copy.deepcopy(dict(base)))
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(existing, value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _parse_override(assignment: str) -> Tuple[str, Any]:
    """Split a single ``key.path=value`` override into its parts.

    Args:
        assignment: The raw override string.

    Returns:
        A ``(dotted_key, parsed_value)`` pair, where the value is parsed as YAML
        so that numbers, booleans, ``null`` and inline lists keep their types.

    Raises:
        ConfigError: If the assignment lacks ``=`` or has an empty key.
    """
    if "=" not in assignment:
        raise ConfigError(f"invalid override {assignment!r}; expected the form 'section.key=value'")
    key, _, raw_value = assignment.partition("=")
    key = key.strip()
    if not key:
        raise ConfigError(f"invalid override {assignment!r}; the key part is empty")
    try:
        value = yaml.safe_load(raw_value) if raw_value.strip() else ""
    except yaml.YAMLError as error:
        raise ConfigError(f"invalid override {assignment!r}: {error}") from error
    return key, value


def apply_overrides(tree: Mapping[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply dotted-path assignments to a configuration tree.

    Args:
        tree: The merged configuration tree.
        overrides: Assignments of the form ``section.key=value``.

    Returns:
        A new tree with the overrides applied. The input is not modified.

    Raises:
        ConfigError: If an assignment is malformed, or if a path traverses a key
            that holds a scalar rather than a mapping.
    """
    result = copy.deepcopy(dict(tree))
    for assignment in overrides:
        key, value = _parse_override(assignment)
        parts = key.split(".")
        cursor: MutableMapping[str, Any] = result
        for depth, part in enumerate(parts[:-1]):
            existing = cursor.get(part)
            if existing is None:
                existing = {}
                cursor[part] = existing
            elif not isinstance(existing, MutableMapping):
                traversed = ".".join(parts[: depth + 1])
                raise ConfigError(
                    f"cannot apply override {assignment!r}: '{traversed}' holds "
                    f"{type(existing).__name__}, not a mapping"
                )
            cursor = existing
        cursor[parts[-1]] = value
    return result


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------


def _lookup(tree: Mapping[str, Any], dotted: str) -> Any:
    """Resolve a dotted path against a configuration tree.

    Args:
        tree: The configuration tree.
        dotted: Dotted key path, for example ``paths.output_root``.

    Returns:
        The referenced value.

    Raises:
        ConfigError: If any path segment is missing or traverses a scalar.
    """
    cursor: Any = tree
    for depth, part in enumerate(dotted.split(".")):
        if not isinstance(cursor, Mapping) or part not in cursor:
            traversed = ".".join(dotted.split(".")[: depth + 1])
            raise ConfigError(f"interpolation '${{{dotted}}}' failed: '{traversed}' does not exist")
        cursor = cursor[part]
    return cursor


def _resolve_expression(expression: str, tree: Mapping[str, Any]) -> Any:
    """Resolve the body of a single ``${...}`` expression.

    Args:
        expression: The text between the braces.
        tree: The configuration tree used for dotted-path lookups.

    Returns:
        The resolved value.

    Raises:
        ConfigError: If an ``env:`` reference has no value and no fallback, or a
            dotted path cannot be resolved.
    """
    body = expression.strip()
    if body.startswith("env:"):
        spec = body[len("env:") :]
        name, separator, fallback = spec.partition(",")
        name = name.strip()
        value = os.environ.get(name)
        if value is not None:
            return yaml.safe_load(value) if value.strip() else value
        if separator:
            return yaml.safe_load(fallback) if fallback.strip() else fallback
        raise ConfigError(
            f"interpolation '${{{body}}}' failed: environment variable {name!r} is not set and "
            "no fallback was given (use ${env:NAME,fallback})"
        )
    if body.startswith("now:"):
        fmt = body[len("now:") :] or "%Y%m%d-%H%M%S"
        return _datetime.datetime.now().strftime(fmt)
    return _lookup(tree, body)


def _interpolate_value(value: Any, tree: Mapping[str, Any]) -> Any:
    """Resolve interpolations inside a single value.

    A string consisting of exactly one interpolation yields the referenced value
    with its type preserved (so ``${data.loader.batch_size}`` stays an integer);
    any other string undergoes textual substitution.

    Args:
        value: The value to resolve.
        tree: The configuration tree used for lookups.

    Returns:
        The value with one level of interpolation resolved.
    """
    if isinstance(value, Mapping):
        return {key: _interpolate_value(item, tree) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate_value(item, tree) for item in value]
    if not isinstance(value, str):
        return value

    whole = _INTERPOLATION_PATTERN.fullmatch(value.strip())
    if whole is not None:
        return _resolve_expression(whole.group(1), tree)

    def _substitute(match: re.Match[str]) -> str:
        return str(_resolve_expression(match.group(1), tree))

    return _INTERPOLATION_PATTERN.sub(_substitute, value)


def _contains_interpolation(value: Any) -> bool:
    """Report whether a value still holds an unresolved interpolation.

    Args:
        value: Any node of the configuration tree.

    Returns:
        ``True`` if a ``${...}`` expression remains anywhere beneath ``value``.
    """
    if isinstance(value, Mapping):
        return any(_contains_interpolation(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_interpolation(item) for item in value)
    return isinstance(value, str) and bool(_INTERPOLATION_PATTERN.search(value))


def resolve_interpolations(tree: Mapping[str, Any]) -> Dict[str, Any]:
    """Resolve every ``${...}`` expression in a configuration tree.

    Interpolations may reference other interpolated values, so resolution is
    iterated until it reaches a fixed point.

    Args:
        tree: The merged configuration tree.

    Returns:
        A new tree with all interpolations resolved.

    Raises:
        ConfigError: If interpolations do not converge, which indicates a
            reference cycle such as ``a: ${b}`` together with ``b: ${a}``.
    """
    current: Dict[str, Any] = copy.deepcopy(dict(tree))
    for _ in range(_MAX_INTERPOLATION_PASSES):
        if not _contains_interpolation(current):
            return current
        resolved = _interpolate_value(current, current)
        if resolved == current:
            break
        current = dict(resolved)
    if _contains_interpolation(current):
        raise ConfigError(
            f"interpolations did not converge after {_MAX_INTERPOLATION_PASSES} passes; "
            "check for a reference cycle such as 'a: ${b}' with 'b: ${a}'"
        )
    return current


# ---------------------------------------------------------------------------
# Typed construction
# ---------------------------------------------------------------------------


@lru_cache(maxsize=None)
def _hints_for(cls: type) -> Dict[str, Any]:
    """Return resolved type hints for a dataclass, cached per class.

    Args:
        cls: The dataclass to introspect.

    Returns:
        A mapping from field name to resolved type annotation.

    Raises:
        ConfigError: If the annotations cannot be resolved.
    """
    try:
        return dict(get_type_hints(cls))
    except Exception as error:  # pragma: no cover - defensive, indicates a code bug
        raise ConfigError(f"cannot resolve type hints for {cls.__name__}: {error}") from error


def _type_name(annotation: Any) -> str:
    """Render a type annotation for use in error messages.

    Args:
        annotation: The annotation to render.

    Returns:
        A short human-readable name.
    """
    return getattr(annotation, "__name__", str(annotation))


def _coerce_enum(annotation: type, value: Any, path: str) -> Enum:
    """Coerce a YAML scalar into an enumeration member.

    Args:
        annotation: The target enumeration class.
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The matching enumeration member.

    Raises:
        ConfigError: If the value does not name a member.
    """
    parse = getattr(annotation, "parse", None)
    try:
        if callable(parse):
            member = parse(value)
        else:
            member = annotation(value)
    except (ValueError, KeyError) as error:
        raise ConfigError(f"{path}: {error}") from error
    return member


def _coerce_bool(value: Any, path: str) -> bool:
    """Coerce a YAML scalar into a boolean.

    Args:
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The boolean value.

    Raises:
        ConfigError: If the value is not already a boolean. ``1`` and ``"yes"``
            are rejected because in a configuration file they are far more often
            a mistake than an intention.
    """
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{path}: expected a boolean (true/false), got {value!r}")


def _coerce_int(value: Any, path: str) -> int:
    """Coerce a YAML scalar into an integer.

    Args:
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The integer value. A float is accepted only when it is exactly integral.

    Raises:
        ConfigError: If the value is a boolean, a non-integral float, or a type
            that cannot represent an integer.
    """
    if isinstance(value, bool):
        raise ConfigError(f"{path}: expected an integer, got boolean {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    raise ConfigError(f"{path}: expected an integer, got {value!r}")


def _coerce_float(value: Any, path: str) -> float:
    """Coerce a YAML scalar into a float.

    Args:
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The float value. Numeric strings are accepted, which keeps
        ``lr=1e-4`` working when a YAML parser reads it as a string.

    Raises:
        ConfigError: If the value is a boolean or cannot be parsed as a number.
    """
    if isinstance(value, bool):
        raise ConfigError(f"{path}: expected a number, got boolean {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as error:
            raise ConfigError(f"{path}: expected a number, got {value!r}") from error
    raise ConfigError(f"{path}: expected a number, got {value!r}")


def _coerce_str(value: Any, path: str) -> str:
    """Coerce a YAML scalar into a string.

    Args:
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The string value.

    Raises:
        ConfigError: If the value is not a string or a date. Numbers are rejected
            so that ``backbone: 50`` fails loudly instead of becoming ``"50"``.

    Note:
        Dates are accepted and rendered in ISO form. YAML parses an unquoted
        ``2026-03-14`` into a :class:`datetime.date` rather than a string, so a
        perfectly reasonable ``download_date: 2026-03-14`` would otherwise be
        rejected for a reason that is invisible in the file.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (_datetime.date, _datetime.datetime)):
        return value.isoformat()
    raise ConfigError(f"{path}: expected a string, got {type(value).__name__} {value!r}")


def _coerce_path(value: Any, path: str) -> Path:
    """Coerce a YAML scalar into a :class:`pathlib.Path`.

    Args:
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The path value.

    Raises:
        ConfigError: If the value is neither a string nor a path.
    """
    if isinstance(value, (str, Path)):
        return Path(value)
    raise ConfigError(f"{path}: expected a path string, got {type(value).__name__}")


#: Dispatch table for scalar field types.
_SCALAR_COERCERS: Dict[Any, Any] = {
    bool: _coerce_bool,
    int: _coerce_int,
    float: _coerce_float,
    str: _coerce_str,
    Path: _coerce_path,
}


def _coerce_scalar(annotation: Any, value: Any, path: str) -> Any:
    """Coerce a YAML scalar into the declared scalar type.

    Args:
        annotation: The target scalar type.
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The coerced value.

    Raises:
        ConfigError: If the value cannot be coerced, or the annotation names a
            type this loader does not support.
    """
    coercer = _SCALAR_COERCERS.get(annotation)
    if coercer is not None:
        return coercer(value, path)
    if annotation is Any or annotation is object:
        return value
    raise ConfigError(f"{path}: unsupported field type {_type_name(annotation)}")


def _coerce_union(annotation: Any, value: Any, path: str) -> Any:
    """Coerce a value against a ``Union`` or ``Optional`` annotation.

    Args:
        annotation: The union annotation.
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The value coerced to the first matching member of the union.

    Raises:
        ConfigError: If the value matches no member, or is null where null is
            not permitted.
    """
    options = get_args(annotation)
    if value is None:
        if type(None) in options:
            return None
        raise ConfigError(f"{path}: null is not allowed for {_type_name(annotation)}")

    failures: List[str] = []
    for option in options:
        if option is type(None):
            continue
        try:
            return _coerce(option, value, path)
        except ConfigError as error:
            failures.append(str(error))

    expected = [_type_name(option) for option in options if option is not type(None)]
    raise ConfigError(
        f"{path}: value {value!r} does not match any of {expected} ({'; '.join(failures)})"
    )


def _coerce_list(annotation: Any, value: Any, path: str) -> List[Any]:
    """Coerce a value against a ``List`` annotation.

    Args:
        annotation: The list annotation.
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        A list whose items are coerced to the declared item type.

    Raises:
        ConfigError: If the value is not a list, or an item cannot be coerced.
    """
    if not isinstance(value, list):
        raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
    args = get_args(annotation)
    item_type = args[0] if args else Any
    return [_coerce(item_type, item, f"{path}[{index}]") for index, item in enumerate(value)]


def _coerce_tuple(annotation: Any, value: Any, path: str) -> tuple:
    """Coerce a value against a ``Tuple`` annotation.

    Both fixed-length forms (``Tuple[float, float]``) and variadic forms
    (``Tuple[int, ...]``) are supported.

    Args:
        annotation: The tuple annotation.
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        A tuple whose items are coerced to the declared item types.

    Raises:
        ConfigError: If the value is not a sequence, its length does not match a
            fixed-length annotation, or an item cannot be coerced.
    """
    if not isinstance(value, (list, tuple)):
        raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")

    items = list(value)
    args = get_args(annotation)
    if not args:
        return tuple(items)
    if len(args) == 2 and args[1] is Ellipsis:
        return tuple(_coerce(args[0], item, f"{path}[{index}]") for index, item in enumerate(items))
    if len(args) != len(items):
        raise ConfigError(f"{path}: expected exactly {len(args)} values, got {len(items)}")
    return tuple(
        _coerce(arg, item, f"{path}[{index}]") for index, (arg, item) in enumerate(zip(args, items))
    )


def _coerce_mapping(annotation: Any, value: Any, path: str) -> Dict[Any, Any]:
    """Coerce a value against a ``Dict`` annotation.

    Args:
        annotation: The mapping annotation.
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        A dictionary whose keys and values are coerced to the declared types.

    Raises:
        ConfigError: If the value is not a mapping, or an entry cannot be
            coerced.
    """
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
    args = get_args(annotation)
    key_type = args[0] if args else Any
    value_type = args[1] if len(args) > 1 else Any
    return {
        _coerce(key_type, key, f"{path}.<key>"): _coerce(value_type, item, f"{path}.{key}")
        for key, item in value.items()
    }


def _coerce_dataclass(annotation: Any, value: Any, path: str) -> Any:
    """Coerce a mapping into a nested dataclass.

    Args:
        annotation: The dataclass type.
        value: The raw value.
        path: Dotted path of the key, used in error messages.

    Returns:
        The constructed dataclass instance.

    Raises:
        ConfigError: If the value is not a mapping, or construction fails.
    """
    if not isinstance(value, Mapping):
        raise ConfigError(
            f"{path}: expected a mapping for {_type_name(annotation)}, got {type(value).__name__}"
        )
    return build_dataclass(annotation, value, path)


def _coerce(annotation: Any, value: Any, path: str) -> Any:
    """Coerce a raw YAML value into the type declared by a dataclass field.

    Args:
        annotation: The declared type annotation.
        value: The raw value from YAML.
        path: Dotted path of the key, used in error messages.

    Returns:
        The coerced value.

    Raises:
        ConfigError: If the value does not fit the annotation.
    """
    if annotation is Any:
        return value

    origin = get_origin(annotation)

    if origin is Union or isinstance(annotation, UnionType):
        return _coerce_union(annotation, value, path)
    if origin in (list, List, Sequence, Iterable):
        return _coerce_list(annotation, value, path)
    if origin in (tuple, Tuple):
        return _coerce_tuple(annotation, value, path)
    if origin in (dict, Dict, Mapping, MutableMapping):
        return _coerce_mapping(annotation, value, path)
    if dataclasses.is_dataclass(annotation):
        return _coerce_dataclass(annotation, value, path)
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return _coerce_enum(annotation, value, path)

    return _coerce_scalar(annotation, value, path)


def _suggest(unknown: str, allowed: Iterable[str]) -> str:
    """Build a "did you mean" hint for an unknown configuration key.

    Args:
        unknown: The key that was not recognised.
        allowed: The legal keys at that level.

    Returns:
        A hint string, empty when nothing is close enough to suggest.
    """
    import difflib

    matches = difflib.get_close_matches(unknown, list(allowed), n=3, cutoff=0.6)
    return f" (did you mean {' or '.join(repr(match) for match in matches)}?)" if matches else ""


def build_dataclass(cls: type, data: Mapping[str, Any], path: str = "") -> Any:
    """Construct a dataclass instance from a mapping, validating strictly.

    Args:
        cls: The target dataclass.
        data: The mapping of field values.
        path: Dotted path of this node, used to build precise error messages.

    Returns:
        An instance of ``cls``.

    Raises:
        ConfigError: If ``data`` contains an unknown key, omits a required field,
            or holds a value that cannot be coerced to the declared type.  Errors
            raised by a dataclass's own ``__post_init__`` propagate unchanged,
            since they already name the offending key.
    """
    if not dataclasses.is_dataclass(cls):
        raise ConfigError(f"{path or '<root>'}: {cls.__name__} is not a dataclass")

    hints = _hints_for(cls)
    fields = {field.name: field for field in dataclasses.fields(cls)}

    unknown_keys = sorted(set(data) - set(fields))
    if unknown_keys:
        location = path or "<root>"
        details = ", ".join(f"{key!r}{_suggest(key, fields)}" for key in unknown_keys)
        raise ConfigError(
            f"{location}: unknown configuration key(s): {details}. "
            f"Valid keys are: {sorted(fields)}"
        )

    kwargs: Dict[str, Any] = {}
    for name, field in fields.items():
        if not field.init:
            continue
        child_path = f"{path}.{name}" if path else name
        if name in data:
            kwargs[name] = _coerce(hints[name], data[name], child_path)
        elif field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            raise ConfigError(
                f"{child_path}: required configuration key is missing "
                f"(type {_type_name(hints[name])})"
            )

    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _to_primitive(value: Any) -> Any:
    """Convert a configuration value into JSON/YAML-serialisable primitives.

    Args:
        value: Any configuration value.

    Returns:
        The value with dataclasses turned into dictionaries, enumerations into
        their string values, and tuples into lists.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _to_primitive(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _to_primitive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_primitive(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def config_to_dict(config: Any) -> Dict[str, Any]:
    """Serialise a configuration into plain Python primitives.

    Args:
        config: Any configuration dataclass - the root
            :class:`~skin_fairness.config.schema.ExperimentConfig` or one of its
            sections, so a single section can be copied between configurations.

    Returns:
        A nested dictionary containing only ``str``, ``int``, ``float``,
        ``bool``, ``None``, ``list`` and ``dict``, suitable for YAML, JSON and
        Weights & Biases.
    """
    return dict(_to_primitive(config))


def flatten_config(config: ExperimentConfig, separator: str = "/") -> Dict[str, Any]:
    """Flatten a configuration into dotted scalar keys.

    Weights & Biases groups run parameters by a separator, so a flattened view
    makes ``data/loader/batch_size`` directly filterable in the run table.

    Args:
        config: The configuration to flatten.
        separator: String joining nested key segments.

    Returns:
        A single-level mapping from joined key path to scalar value. Lists are
        rendered as strings so that every value remains a scalar.
    """
    flat: Dict[str, Any] = {}

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                _walk(value, f"{prefix}{separator}{key}" if prefix else str(key))
        elif isinstance(node, list):
            flat[prefix] = ", ".join(str(item) for item in node)
        else:
            flat[prefix] = node

    _walk(config_to_dict(config), "")
    return flat


def save_config(config: ExperimentConfig, path: Path) -> Path:
    """Write the fully resolved configuration to a YAML file.

    Every run directory receives a copy of this file.  Because the configuration
    is frozen and fully resolved, that copy is a complete and executable record
    of what ran - it can be passed straight back to :func:`load_config`.

    Args:
        config: The configuration to write.
        path: Destination file path. Parent directories are created as needed.

    Returns:
        The path that was written.

    Raises:
        ConfigError: If the file cannot be written.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                config_to_dict(config),
                handle,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )
    except OSError as error:
        raise ConfigError(f"failed to write configuration to {path}: {error}") from error
    return path


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def compose_config_dict(
    config_path: Path | str,
    configs_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Merge a config file with its ``defaults:`` chain, without interpolation.

    Args:
        config_path: Path to the experiment configuration file.
        configs_root: Root of the configuration tree. Inferred from
            ``config_path`` when omitted.

    Returns:
        The merged configuration tree.

    Raises:
        ConfigError: If a file is missing, malformed, or forms a cycle.
    """
    path = Path(config_path).expanduser()
    root = Path(configs_root).expanduser() if configs_root else find_configs_root(path)
    return _compose(path, root.resolve(), stack=())


def load_config_dict(
    config_path: Path | str,
    overrides: Optional[Sequence[str]] = None,
    configs_root: Optional[Path | str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Produce the fully merged, overridden and interpolated configuration tree.

    Args:
        config_path: Path to the experiment configuration file.
        overrides: Command-line assignments of the form ``section.key=value``.
        configs_root: Root of the configuration tree. Inferred when omitted.
        extra: Programmatic overrides merged after the file tree but before the
            command-line overrides, used by notebooks and sweep drivers.

    Returns:
        The resolved configuration tree, still as plain dictionaries.

    Raises:
        ConfigError: If composition, overriding or interpolation fails.
    """
    tree = compose_config_dict(config_path, configs_root)
    if extra:
        tree = deep_merge(tree, extra)
    if overrides:
        tree = apply_overrides(tree, overrides)
    return resolve_interpolations(tree)


def load_config(
    config_path: Path | str,
    overrides: Optional[Sequence[str]] = None,
    configs_root: Optional[Path | str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> ExperimentConfig:
    """Load, resolve and validate an experiment configuration.

    Args:
        config_path: Path to the experiment configuration file.
        overrides: Command-line assignments of the form ``section.key=value``.
        configs_root: Root of the configuration tree. Inferred when omitted.
        extra: Programmatic overrides merged after the file tree but before the
            command-line overrides.

    Returns:
        A validated, immutable :class:`ExperimentConfig`.

    Raises:
        ConfigError: If any stage of loading fails. The message always names the
            offending key by its dotted path.
    """
    tree = load_config_dict(config_path, overrides, configs_root, extra)
    return cast(ExperimentConfig, build_dataclass(ExperimentConfig, tree))
