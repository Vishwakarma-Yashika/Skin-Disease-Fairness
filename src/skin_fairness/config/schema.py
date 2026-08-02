"""Typed configuration schema for every experiment in this project.

Design contract
---------------
* Every experiment is *completely* described by an :class:`ExperimentConfig`.
  Nothing that affects a result may live outside it - no environment variables,
  no notebook cells, no hard-coded constants in training code.
* All configuration objects are **frozen** dataclasses.  Once an experiment
  starts, its configuration cannot be mutated, so the YAML written into the run
  directory is guaranteed to be the configuration that actually ran.
* Values that are *derived* rather than *chosen* (the number of classes, the
  skin-tone group names, the effective evaluation batch size) are exposed as
  read-only properties instead of duplicated fields, which makes contradictory
  configurations unrepresentable.
* Cross-section invariants are enforced in ``__post_init__``.  A configuration
  that constructs successfully is valid; downstream code never re-validates.

The dataclasses here declare *structure and constraints only*.  Construction
from YAML - including composition, interpolation and command-line overrides -
lives in :mod:`skin_fairness.config.loader`.
"""

from __future__ import annotations

import datetime as _date
import math
from dataclasses import dataclass, field, fields
from enum import Enum
from functools import lru_cache
from types import UnionType
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from skin_fairness.constants import (
    DEFAULT_SPLIT_FRACTIONS,
    FITZPATRICK_COLUMN,
    FITZPATRICK_TYPES,
    FITZPATRICK_UNKNOWN,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SKIN_TONE_BIN_DEFINITION,
    class_names_for,
    group_names_for,
    label_column_for,
)
from skin_fairness.enums import (
    AmpDtype,
    CalibrationMethod,
    ChecksumMode,
    ClassWeighting,
    DuplicateAction,
    FairnessMetric,
    ImageHashMethod,
    LabelScheme,
    LogLevel,
    LossName,
    MitigationMethod,
    MonitorMode,
    OptimizerName,
    ReportFormat,
    ResizeMode,
    ResumeMode,
    SamplerName,
    ScheduleInterval,
    SchedulerName,
    SkinToneGranularity,
    SplitStrategy,
    ThresholdStrategy,
    WandbMode,
)
from skin_fairness.exceptions import ConfigError

__all__ = [
    "PathsConfig",
    "LabelConfig",
    "SensitiveAttributeConfig",
    "DatasetSpec",
    "SplitConfig",
    "TransformConfig",
    "AugmentationConfig",
    "SamplerConfig",
    "DataLoaderConfig",
    "ValidationConfig",
    "DuplicateConfig",
    "ProvenanceConfig",
    "DataReportConfig",
    "DataConfig",
    "ModelConfig",
    "EmaConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    "LossConfig",
    "AmpConfig",
    "EarlyStoppingConfig",
    "CheckpointConfig",
    "TrainingConfig",
    "MitigationConfig",
    "FairnessConfig",
    "CalibrationConfig",
    "EvaluationConfig",
    "WandbConfig",
    "LoggingConfig",
    "ExperimentConfig",
]

_TOLERANCE = 1e-6


# ---------------------------------------------------------------------------
# Enum normalisation
#
# The YAML loader coerces strings into enumeration members before construction,
# but configurations are also built directly - in notebooks, sweep drivers and
# tests. Normalising in ``__post_init__`` means ``LoggingConfig(level="DEBUG")``
# behaves identically to the same value arriving from YAML, so there is no
# second-class construction path that silently stores a raw string.
# ---------------------------------------------------------------------------


def _unwrap_enum(annotation: Any) -> Tuple[Optional[type], bool]:
    """Find the enumeration class inside a type annotation.

    Args:
        annotation: A field annotation, possibly wrapped in ``Optional`` or
            ``List``.

    Returns:
        A ``(enum_class, is_sequence)`` pair. ``enum_class`` is ``None`` when
        the annotation holds no enumeration.
    """
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return annotation, False

    origin = get_origin(annotation)
    if origin is Union or isinstance(annotation, UnionType):
        for argument in get_args(annotation):
            if argument is type(None):
                continue
            enum_class, is_sequence = _unwrap_enum(argument)
            if enum_class is not None:
                return enum_class, is_sequence
        return None, False

    if origin in (list, List):
        arguments = get_args(annotation)
        if arguments:
            enum_class, _ = _unwrap_enum(arguments[0])
            if enum_class is not None:
                return enum_class, True
    return None, False


@lru_cache(maxsize=None)
def _enum_fields(cls: type) -> Tuple[Tuple[str, type, bool], ...]:
    """List the enumeration-typed fields of a dataclass, cached per class.

    Args:
        cls: The dataclass to introspect.

    Returns:
        A tuple of ``(field_name, enum_class, is_sequence)`` triples.
    """
    hints = get_type_hints(cls)
    discovered: List[Tuple[str, type, bool]] = []
    for field_info in fields(cls):
        enum_class, is_sequence = _unwrap_enum(hints.get(field_info.name))
        if enum_class is not None:
            discovered.append((field_info.name, enum_class, is_sequence))
    return tuple(discovered)


def _normalise_enums(instance: Any) -> None:
    """Coerce string values in enumeration-typed fields into members, in place.

    Args:
        instance: A frozen dataclass instance under construction.

    Raises:
        ConfigError: If a value does not name a member of its enumeration.
    """
    instance_type: type = type(instance)
    for name, enum_class, is_sequence in _enum_fields(instance_type):
        value = getattr(instance, name)
        if value is None:
            continue
        try:
            if is_sequence:
                if isinstance(value, list) and any(
                    not isinstance(item, enum_class) for item in value
                ):
                    object.__setattr__(
                        instance, name, [enum_class.parse(item) for item in value]  # type: ignore[attr-defined]
                    )
            elif not isinstance(value, enum_class):
                object.__setattr__(instance, name, enum_class.parse(value))  # type: ignore[attr-defined]
        except ValueError as error:
            raise ConfigError(f"{type(instance).__name__}.{name}: {error}") from error


# ---------------------------------------------------------------------------
# Small validation helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, path: str, message: str) -> None:
    """Raise a :class:`ConfigError` naming the offending key unless ``condition`` holds.

    Args:
        condition: The invariant that must hold.
        path: Dotted path of the configuration key being validated.
        message: Human-readable explanation of the requirement.

    Raises:
        ConfigError: If ``condition`` is falsy.
    """
    if not condition:
        raise ConfigError(f"{path}: {message}")


def _require_probability(value: float, path: str) -> None:
    """Validate that ``value`` is a probability in ``[0, 1]``.

    Args:
        value: The value to validate.
        path: Dotted path of the configuration key being validated.

    Raises:
        ConfigError: If ``value`` lies outside ``[0, 1]`` or is not finite.
    """
    _require(
        math.isfinite(value) and 0.0 <= value <= 1.0,
        path,
        f"must be a probability in [0, 1], got {value!r}",
    )


def _require_positive(value: float, path: str) -> None:
    """Validate that ``value`` is finite and strictly positive.

    Args:
        value: The value to validate.
        path: Dotted path of the configuration key being validated.

    Raises:
        ConfigError: If ``value`` is not finite or not strictly positive.
    """
    _require(
        math.isfinite(value) and value > 0.0,
        path,
        f"must be finite and strictly positive, got {value!r}",
    )


def _require_non_negative(value: float, path: str) -> None:
    """Validate that ``value`` is finite and non-negative.

    Args:
        value: The value to validate.
        path: Dotted path of the configuration key being validated.

    Raises:
        ConfigError: If ``value`` is not finite or is negative.
    """
    _require(
        math.isfinite(value) and value >= 0.0,
        path,
        f"must be finite and non-negative, got {value!r}",
    )


def _require_unique(values: Sequence[str], path: str) -> None:
    """Validate that a sequence of strings contains no duplicates.

    Args:
        values: The sequence to validate.
        path: Dotted path of the configuration key being validated.

    Raises:
        ConfigError: If any value occurs more than once.
    """
    duplicates = sorted({value for value in values if list(values).count(value) > 1})
    _require(not duplicates, path, f"contains duplicate entries: {duplicates}")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem roots, expressed portably across Colab, Drive and local disks.

    Roots are stored as *strings* rather than :class:`pathlib.Path` so that they
    round-trip through YAML unchanged.  :class:`skin_fairness.utils.paths.PathResolver`
    turns them into absolute, existing directories at run time, substituting the
    Google Drive location when executing on Colab.

    Attributes:
        project_root: Repository root. ``"."`` resolves to the current working
            directory, which is correct both for a local clone and for a
            repository cloned into ``/content`` on Colab.
        data_root: Directory containing dataset folders, relative to
            ``project_root`` unless absolute.
        output_root: Directory receiving run directories, relative to
            ``project_root`` unless absolute.
        cache_root: Directory for derived artefacts that are expensive to
            recompute but cheap to discard (decoded metadata, ITA estimates).
        drive_root: Google Drive mount point used on Colab.
        drive_subdir: Sub-directory of ``drive_root`` holding this project.
        mount_drive: Whether to mount Google Drive automatically when running on
            Colab.
        use_drive_for_data: Resolve ``data_root`` inside Drive when on Colab.
        use_drive_for_outputs: Resolve ``output_root`` inside Drive when on
            Colab.  Keeping this enabled is what allows a run to survive a
            runtime disconnect and be resumed later.
        run_name_template: Template for the run directory name.  Supported
            placeholders are ``{experiment}``, ``{seed}``, ``{timestamp}``,
            ``{backbone}``, ``{scheme}`` and ``{mitigation}``.
    """

    project_root: str = "."
    data_root: str = "data"
    output_root: str = "outputs"
    cache_root: str = ".cache"
    drive_root: str = "/content/drive/MyDrive"
    drive_subdir: str = "Skin_Disease_Fairness"
    mount_drive: bool = True
    use_drive_for_data: bool = True
    use_drive_for_outputs: bool = True
    run_name_template: str = "{experiment}__seed{seed}__{timestamp}"

    def __post_init__(self) -> None:
        """Validate that no root is empty and the run template is usable.

        Raises:
            ConfigError: If a root is blank or the template has no placeholder.
        """
        _normalise_enums(self)
        for name in ("project_root", "data_root", "output_root", "cache_root", "drive_root"):
            _require(bool(getattr(self, name).strip()), f"paths.{name}", "must not be empty")
        _require(
            "{" in self.run_name_template,
            "paths.run_name_template",
            "must contain at least one placeholder so runs do not overwrite each other",
        )


# ---------------------------------------------------------------------------
# Labels and the sensitive attribute
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LabelConfig:
    """Diagnostic target definition.

    The number of classes is *derived* from :attr:`scheme` (or from an explicit
    :attr:`class_names` override) and is never configured independently, which
    makes it impossible to build a 9-way head for a 3-way task.

    Attributes:
        scheme: ``three_class`` (primary task) or ``nine_class`` (secondary).
        class_names: Optional explicit vocabulary overriding the built-in one.
            Supply this only when using a dataset whose taxonomy differs from
            Fitzpatrick17k; the order defines the integer encoding.
        label_column: Metadata column holding the raw label.  Defaults to the
            Fitzpatrick17k column for :attr:`scheme` when omitted.
        drop_unknown: Drop rows whose label is missing or outside the
            vocabulary. When ``False``, such rows raise an error during dataset
            construction instead of being silently discarded.
    """

    scheme: LabelScheme = LabelScheme.THREE_CLASS
    class_names: Optional[List[str]] = None
    label_column: Optional[str] = None
    drop_unknown: bool = True

    def __post_init__(self) -> None:
        """Validate the explicit class vocabulary when one is supplied.

        Raises:
            ConfigError: If ``class_names`` is empty, contains blanks, or
                contains duplicates.
        """
        _normalise_enums(self)
        if self.class_names is not None:
            _require(
                len(self.class_names) >= 2,
                "data.label.class_names",
                "needs at least 2 classes",
            )
            _require(
                all(bool(name.strip()) for name in self.class_names),
                "data.label.class_names",
                "must not contain empty names",
            )
            _require_unique(self.class_names, "data.label.class_names")

    @property
    def resolved_class_names(self) -> Tuple[str, ...]:
        """Return the effective class vocabulary.

        Returns:
            The explicit ``class_names`` when given, otherwise the built-in
            vocabulary for :attr:`scheme`.
        """
        if self.class_names is not None:
            return tuple(self.class_names)
        return class_names_for(self.scheme)

    @property
    def num_classes(self) -> int:
        """Return the number of output units the classification head needs.

        Returns:
            The size of :attr:`resolved_class_names`.
        """
        return len(self.resolved_class_names)

    @property
    def resolved_label_column(self) -> str:
        """Return the metadata column to read the raw label from.

        Returns:
            The configured ``label_column`` when given, otherwise the default
            column for :attr:`scheme`.
        """
        return self.label_column or label_column_for(self.scheme)

    @property
    def class_to_index(self) -> Dict[str, int]:
        """Return the mapping from class name to integer target.

        Returns:
            A dictionary mapping each class name to its zero-based index.
        """
        return {name: index for index, name in enumerate(self.resolved_class_names)}


@dataclass(frozen=True)
class SensitiveAttributeConfig:
    """Definition of the protected attribute used for all fairness analysis.

    Attributes:
        name: Human-readable attribute name, used in report headings and W&B
            metric prefixes.
        granularity: ``binned`` (light / medium / dark - the project default) or
            ``six`` (Fitzpatrick I-VI).
        column: Metadata column holding the raw Fitzpatrick type.
        bins: Mapping from bin name to the Fitzpatrick types it contains.  Used
            only when :attr:`granularity` is ``binned``.  The insertion order
            defines the group encoding.
        unknown_value: Sentinel marking an unassignable skin type.
        drop_unknown: Drop rows carrying :attr:`unknown_value`.  Keeping this
            enabled is strongly recommended: an "unknown" pseudo-group would
            otherwise contaminate every group-conditional metric.
        min_group_size: Minimum number of samples a group must contribute to a
            split before its metrics are reported as reliable.  Groups below the
            threshold are still evaluated, but flagged in the report.
    """

    name: str = "fitzpatrick_skin_type"
    granularity: SkinToneGranularity = SkinToneGranularity.BINNED
    column: str = FITZPATRICK_COLUMN
    bins: Dict[str, List[int]] = field(
        default_factory=lambda: {
            bin_name: list(members) for bin_name, members in SKIN_TONE_BIN_DEFINITION.items()
        }
    )
    unknown_value: int = FITZPATRICK_UNKNOWN
    drop_unknown: bool = True
    min_group_size: int = 20

    def __post_init__(self) -> None:
        """Validate the bin definition against the Fitzpatrick scale.

        Raises:
            ConfigError: If the bins are empty, overlap, contain out-of-range
                types, or fail to cover the whole scale.
        """
        _normalise_enums(self)
        _require(bool(self.name.strip()), "data.sensitive_attribute.name", "must not be empty")
        _require(bool(self.column.strip()), "data.sensitive_attribute.column", "must not be empty")
        _require(
            self.min_group_size >= 1,
            "data.sensitive_attribute.min_group_size",
            f"must be at least 1, got {self.min_group_size}",
        )
        _require(
            self.unknown_value not in FITZPATRICK_TYPES,
            "data.sensitive_attribute.unknown_value",
            f"must not collide with a valid Fitzpatrick type {FITZPATRICK_TYPES}",
        )

        if self.granularity is not SkinToneGranularity.BINNED:
            return

        _require(len(self.bins) >= 2, "data.sensitive_attribute.bins", "needs at least 2 bins")
        seen: Dict[int, str] = {}
        for bin_name, members in self.bins.items():
            path = f"data.sensitive_attribute.bins.{bin_name}"
            _require(
                bool(bin_name.strip()),
                "data.sensitive_attribute.bins",
                "bin names must not be empty",
            )
            _require(bool(members), path, "must list at least one Fitzpatrick type")
            for member in members:
                _require(
                    member in FITZPATRICK_TYPES,
                    path,
                    f"contains {member!r}, which is not a valid Fitzpatrick type {FITZPATRICK_TYPES}",
                )
                _require(
                    member not in seen,
                    path,
                    f"Fitzpatrick type {member} is already assigned to bin {seen.get(member)!r}; "
                    "bins must be disjoint",
                )
                seen[member] = bin_name
        missing = sorted(set(FITZPATRICK_TYPES) - set(seen))
        _require(
            not missing,
            "data.sensitive_attribute.bins",
            f"does not cover Fitzpatrick type(s) {missing}; every type must belong to exactly one bin",
        )

    @property
    def group_names(self) -> Tuple[str, ...]:
        """Return the ordered skin-tone group vocabulary.

        Returns:
            Bin names in declaration order when binned, otherwise the six
            canonical Fitzpatrick group names.
        """
        if self.granularity is SkinToneGranularity.BINNED:
            return tuple(self.bins.keys())
        return group_names_for(SkinToneGranularity.SIX)

    @property
    def num_groups(self) -> int:
        """Return the number of skin-tone groups.

        Returns:
            The size of :attr:`group_names`.
        """
        return len(self.group_names)

    @property
    def value_to_group_index(self) -> Dict[int, int]:
        """Return the mapping from raw Fitzpatrick type to group index.

        Returns:
            A dictionary mapping each Fitzpatrick type in ``1..6`` to its
            zero-based group index, consistent with :attr:`group_names`.
        """
        if self.granularity is not SkinToneGranularity.BINNED:
            return {
                fitzpatrick_type: fitzpatrick_type - 1 for fitzpatrick_type in FITZPATRICK_TYPES
            }
        mapping: Dict[int, int] = {}
        for index, members in enumerate(self.bins.values()):
            for member in members:
                mapping[member] = index
        return mapping


# ---------------------------------------------------------------------------
# Dataset, splitting, transforms, sampling, loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    """Location and metadata layout of a single dataset on disk.

    Attributes:
        name: Registry key identifying the loader implementation.
        root: Dataset directory, relative to ``paths.data_root`` unless absolute.
        metadata_file: CSV/TSV of per-image metadata, relative to :attr:`root`.
        image_dir: Directory of image files, relative to :attr:`root`.
        image_column: Metadata column holding the image identifier.
        image_extension: Extension appended to :attr:`image_column` when it
            stores a bare identifier.  Set to ``""`` when the column already
            contains a filename.
        url_column: Metadata column holding a source URL, used by the download
            helper for datasets distributed as link lists.
        subject_column: Metadata column identifying the patient or lesion.  When
            present it is used as the grouping key that prevents split leakage
            between multiple images of the same lesion.
        split_column: Metadata column holding a pre-existing split assignment,
            required when ``split.strategy`` is ``predefined``.
        role: ``train`` for the primary dataset, ``external`` for held-out
            evaluation corpora that are never trained on.
        label_mapping: Optional mapping from the dataset's own label vocabulary
            onto the configured class names, allowing an external corpus to be
            scored with a model trained on Fitzpatrick17k.
        version: Release identifier of the copy on disk, for example ``"1.0"`` or
            a DOI. Recorded verbatim in the provenance manifest. When omitted a
            content-derived identifier is used instead, which is reproducible but
            says nothing about which published release this is - so state it
            explicitly for any dataset a result will be published from.
        download_date: ISO date the corpus was obtained, for example
            ``"2026-03-14"``. When omitted the metadata file's modification date
            is recorded as a clearly-labelled proxy.
        source_url: Where the corpus was obtained from, recorded for citation
            and re-download.
    """

    name: str
    root: str
    metadata_file: str
    image_dir: str
    image_column: str
    image_extension: str = ".jpg"
    url_column: Optional[str] = None
    subject_column: Optional[str] = None
    split_column: Optional[str] = None
    role: str = "train"
    label_mapping: Optional[Dict[str, str]] = None
    version: Optional[str] = None
    download_date: Optional[str] = None
    source_url: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate required identifiers and the dataset role.

        Raises:
            ConfigError: If a required field is blank or ``role`` is unknown.
        """
        _normalise_enums(self)
        for attribute in ("name", "root", "metadata_file", "image_dir", "image_column"):
            _require(
                bool(getattr(self, attribute).strip()),
                f"dataset.{attribute}",
                "must not be empty",
            )
        _require(
            self.role in ("train", "external"),
            "dataset.role",
            f"must be 'train' or 'external', got {self.role!r}",
        )
        if self.download_date is not None:
            try:
                _date.date.fromisoformat(self.download_date.strip())
            except ValueError as error:
                raise ConfigError(
                    f"dataset.download_date: {self.download_date!r} is not an ISO date "
                    f"(YYYY-MM-DD): {error}"
                ) from error


@dataclass(frozen=True)
class SplitConfig:
    """Train / validation / test partitioning policy.

    Attributes:
        strategy: Partitioning strategy. ``stratified_group`` is the default
            because dermatology datasets routinely contain several images of the
            same lesion, and splitting them apart inflates validation accuracy.
        train_fraction: Proportion assigned to training.
        val_fraction: Proportion assigned to validation.
        test_fraction: Proportion assigned to the internal test split.
        stratify_columns: Derived columns used for stratification.  ``label`` and
            ``group`` are the encoded target and skin-tone group, so the default
            preserves the joint class-by-skin-tone distribution in every split -
            without which per-group test metrics become unstable.
        group_column: Column whose values must not be split across partitions.
            Defaults to the dataset's ``subject_column`` when omitted.
        split_file: Path to a serialised split, relative to ``paths.cache_root``
            unless absolute.  Written after every split computation and read back
            when ``strategy`` is ``predefined``.
        seed: Seed for the split.  Kept separate from the global experiment seed
            so that multi-seed training runs share one fixed data partition,
            isolating model variance from partition variance.
    """

    strategy: SplitStrategy = SplitStrategy.STRATIFIED_GROUP
    train_fraction: float = DEFAULT_SPLIT_FRACTIONS[0]
    val_fraction: float = DEFAULT_SPLIT_FRACTIONS[1]
    test_fraction: float = DEFAULT_SPLIT_FRACTIONS[2]
    stratify_columns: List[str] = field(default_factory=lambda: ["label", "group"])
    group_column: Optional[str] = None
    split_file: Optional[str] = None
    seed: int = 42

    def __post_init__(self) -> None:
        """Validate the fractions and the strategy-specific requirements.

        Raises:
            ConfigError: If the fractions are invalid or a required field for
                the chosen strategy is missing.
        """
        _normalise_enums(self)
        for name in ("train_fraction", "val_fraction", "test_fraction"):
            _require_probability(getattr(self, name), f"data.split.{name}")
        total = self.train_fraction + self.val_fraction + self.test_fraction
        _require(
            abs(total - 1.0) < _TOLERANCE,
            "data.split",
            f"train/val/test fractions must sum to 1.0, got {total:.6f}",
        )
        _require_positive(self.train_fraction, "data.split.train_fraction")
        _require_positive(self.val_fraction, "data.split.val_fraction")

        if self.strategy is SplitStrategy.STRATIFIED:
            _require(
                bool(self.stratify_columns),
                "data.split.stratify_columns",
                "must not be empty when strategy is 'stratified'",
            )
        if self.strategy is SplitStrategy.STRATIFIED_GROUP:
            _require(
                bool(self.stratify_columns),
                "data.split.stratify_columns",
                "must not be empty when strategy is 'stratified_group'",
            )
        if self.strategy is SplitStrategy.PREDEFINED:
            _require(
                bool(self.split_file),
                "data.split.split_file",
                "must be set when strategy is 'predefined'",
            )
        _require_unique(self.stratify_columns, "data.split.stratify_columns")

    @property
    def fractions(self) -> Tuple[float, float, float]:
        """Return the split fractions as an ordered tuple.

        Returns:
            ``(train_fraction, val_fraction, test_fraction)``.
        """
        return (self.train_fraction, self.val_fraction, self.test_fraction)


@dataclass(frozen=True)
class TransformConfig:
    """Deterministic geometry and normalisation applied to every image.

    Attributes:
        image_size: Side length in pixels of the square network input.
        resize_mode: Geometry used to reach :attr:`image_size` during training.
        eval_resize_mode: Geometry used during validation and test.  Kept
            separate so evaluation stays deterministic even when training uses
            random resized cropping.
        crop_ratio: Ratio between the intermediate resize and the final crop for
            the crop-based modes; ``0.875`` reproduces the standard ImageNet
            256 -> 224 protocol.
        scale_min: Lower bound of the random resized crop area fraction.
        scale_max: Upper bound of the random resized crop area fraction.
        mean: Per-channel normalisation means (RGB).
        std: Per-channel normalisation standard deviations (RGB).
        interpolation: OpenCV interpolation name used by Albumentations.
    """

    image_size: int = 224
    resize_mode: ResizeMode = ResizeMode.RANDOM_RESIZED_CROP
    eval_resize_mode: ResizeMode = ResizeMode.RESIZE_CROP
    crop_ratio: float = 0.875
    scale_min: float = 0.7
    scale_max: float = 1.0
    mean: List[float] = field(default_factory=lambda: list(IMAGENET_MEAN))
    std: List[float] = field(default_factory=lambda: list(IMAGENET_STD))
    interpolation: str = "bilinear"

    def __post_init__(self) -> None:
        """Validate resolution, crop scales and normalisation statistics.

        Raises:
            ConfigError: If any value is out of range or the statistics do not
                have exactly three channels.
        """
        _normalise_enums(self)
        _require(
            self.image_size >= 32,
            "data.transforms.image_size",
            f"must be at least 32 pixels, got {self.image_size}",
        )
        _require_probability(self.crop_ratio, "data.transforms.crop_ratio")
        _require_positive(self.crop_ratio, "data.transforms.crop_ratio")
        _require_probability(self.scale_min, "data.transforms.scale_min")
        _require_probability(self.scale_max, "data.transforms.scale_max")
        _require_positive(self.scale_min, "data.transforms.scale_min")
        _require(
            self.scale_min <= self.scale_max,
            "data.transforms",
            f"scale_min ({self.scale_min}) must not exceed scale_max ({self.scale_max})",
        )
        for name in ("mean", "std"):
            values = getattr(self, name)
            _require(
                len(values) == 3,
                f"data.transforms.{name}",
                f"must have exactly 3 channel values, got {len(values)}",
            )
        for value in self.std:
            _require_positive(value, "data.transforms.std")
        _require(
            self.interpolation in ("nearest", "linear", "bilinear", "bicubic", "area", "lanczos"),
            "data.transforms.interpolation",
            f"unsupported interpolation {self.interpolation!r}",
        )

    @property
    def resize_size(self) -> int:
        """Return the intermediate resize resolution used before cropping.

        Returns:
            ``image_size / crop_ratio`` rounded to the nearest integer.
        """
        return int(round(self.image_size / self.crop_ratio))


@dataclass(frozen=True)
class AugmentationConfig:
    """Stochastic training-time augmentation strengths.

    Every probability defaults to a value that is safe for dermatological
    imagery: lesions have no canonical orientation, so full dihedral flipping is
    appropriate, whereas aggressive photometric jitter is not.

    Note:
        :attr:`preserve_skin_tone` exists because hue and saturation jitter
        directly perturb the very attribute this project measures fairness
        across.  Enabling it disables the HSV, RGB-shift and colour-jitter
        transforms so that skin tone is left intact; brightness and contrast are
        retained since they model illumination rather than pigmentation.  Any
        experiment that reports per-skin-tone metrics while training with hue
        jitter should state that fact explicitly, which this flag makes easy.

    Attributes:
        horizontal_flip: Probability of a horizontal flip.
        vertical_flip: Probability of a vertical flip.
        rotate_prob: Probability of applying a random rotation.
        rotate_limit: Maximum absolute rotation in degrees.
        shift_scale_rotate_prob: Probability of the affine shift/scale transform.
        shift_limit: Maximum translation as a fraction of image size.
        scale_limit: Maximum relative scale change.
        brightness_contrast_prob: Probability of brightness/contrast jitter.
        brightness_limit: Maximum relative brightness change.
        contrast_limit: Maximum relative contrast change.
        hsv_prob: Probability of hue/saturation/value jitter.
        hue_shift_limit: Maximum hue shift.
        saturation_shift_limit: Maximum saturation shift.
        value_shift_limit: Maximum value shift.
        rgb_shift_prob: Probability of per-channel RGB shifting.
        rgb_shift_limit: Maximum per-channel RGB shift.
        blur_prob: Probability of Gaussian blur.
        blur_limit: Maximum Gaussian blur kernel size (odd).
        noise_prob: Probability of additive Gaussian noise.
        noise_std_limit: Maximum noise standard deviation, in normalised units.
        coarse_dropout_prob: Probability of coarse (cutout-style) dropout.
        coarse_dropout_holes: Maximum number of dropout holes.
        coarse_dropout_size: Maximum hole side length as a fraction of the image.
        elastic_prob: Probability of elastic deformation.
        grid_distortion_prob: Probability of grid distortion.
        mixup_alpha: Beta distribution parameter for mixup; ``0`` disables it.
        cutmix_alpha: Beta distribution parameter for CutMix; ``0`` disables it.
        mix_prob: Probability of applying mixup or CutMix to a batch.
        preserve_skin_tone: Disable all chromatic augmentation, leaving skin
            pigmentation unmodified.
    """

    horizontal_flip: float = 0.5
    vertical_flip: float = 0.5
    rotate_prob: float = 0.5
    rotate_limit: int = 30
    shift_scale_rotate_prob: float = 0.5
    shift_limit: float = 0.0625
    scale_limit: float = 0.1
    brightness_contrast_prob: float = 0.5
    brightness_limit: float = 0.2
    contrast_limit: float = 0.2
    hsv_prob: float = 0.3
    hue_shift_limit: int = 10
    saturation_shift_limit: int = 20
    value_shift_limit: int = 10
    rgb_shift_prob: float = 0.0
    rgb_shift_limit: int = 10
    blur_prob: float = 0.1
    blur_limit: int = 5
    noise_prob: float = 0.1
    noise_std_limit: float = 0.05
    coarse_dropout_prob: float = 0.2
    coarse_dropout_holes: int = 8
    coarse_dropout_size: float = 0.05
    elastic_prob: float = 0.0
    grid_distortion_prob: float = 0.0
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    mix_prob: float = 0.0
    preserve_skin_tone: bool = False

    def __post_init__(self) -> None:
        """Validate probabilities, limits and kernel sizes.

        Raises:
            ConfigError: If any probability is outside ``[0, 1]``, a limit is
                negative, or the blur kernel is even.
        """
        _normalise_enums(self)
        probability_fields = (
            "horizontal_flip",
            "vertical_flip",
            "rotate_prob",
            "shift_scale_rotate_prob",
            "brightness_contrast_prob",
            "hsv_prob",
            "rgb_shift_prob",
            "blur_prob",
            "noise_prob",
            "coarse_dropout_prob",
            "elastic_prob",
            "grid_distortion_prob",
            "mix_prob",
            "shift_limit",
            "scale_limit",
            "brightness_limit",
            "contrast_limit",
            "noise_std_limit",
            "coarse_dropout_size",
        )
        for name in probability_fields:
            _require_probability(float(getattr(self, name)), f"data.augmentation.{name}")

        _require(
            0 <= self.rotate_limit <= 180,
            "data.augmentation.rotate_limit",
            f"must be within [0, 180] degrees, got {self.rotate_limit}",
        )
        _require(
            self.blur_limit >= 3 and self.blur_limit % 2 == 1,
            "data.augmentation.blur_limit",
            f"must be an odd integer >= 3, got {self.blur_limit}",
        )
        _require(
            self.coarse_dropout_holes >= 1,
            "data.augmentation.coarse_dropout_holes",
            f"must be at least 1, got {self.coarse_dropout_holes}",
        )
        shift_limit_fields = (
            "hue_shift_limit",
            "saturation_shift_limit",
            "value_shift_limit",
            "rgb_shift_limit",
        )
        for name in shift_limit_fields:
            _require_non_negative(float(getattr(self, name)), f"data.augmentation.{name}")
        for name in ("mixup_alpha", "cutmix_alpha"):
            _require_non_negative(float(getattr(self, name)), f"data.augmentation.{name}")

        if self.mix_prob > 0.0:
            _require(
                self.mixup_alpha > 0.0 or self.cutmix_alpha > 0.0,
                "data.augmentation.mix_prob",
                "is positive but both mixup_alpha and cutmix_alpha are 0, so no mixing would occur",
            )

    @property
    def chromatic_enabled(self) -> bool:
        """Return whether any skin-tone-altering augmentation is active.

        Returns:
            ``False`` when :attr:`preserve_skin_tone` is set or every chromatic
            probability is zero.
        """
        if self.preserve_skin_tone:
            return False
        return self.hsv_prob > 0.0 or self.rgb_shift_prob > 0.0


@dataclass(frozen=True)
class SamplerConfig:
    """Training-set sampling policy.

    Attributes:
        name: Sampling strategy.
        replacement: Draw with replacement.  Required for weighted sampling.
        num_samples: Number of samples drawn per epoch.  Defaults to the dataset
            size when omitted.
        alpha: Tempering exponent applied to the inverse-frequency weights.
            ``1.0`` yields full balancing; ``0.0`` reduces to uniform sampling;
            intermediate values interpolate, which is often more stable than
            full balancing on severely skewed skin-tone distributions.
    """

    name: SamplerName = SamplerName.RANDOM
    replacement: bool = True
    num_samples: Optional[int] = None
    alpha: float = 1.0

    def __post_init__(self) -> None:
        """Validate the tempering exponent and sample count.

        Raises:
            ConfigError: If ``alpha`` is outside ``[0, 1]``, ``num_samples`` is
                not positive, or weighted sampling is requested without
                replacement.
        """
        _normalise_enums(self)
        _require_probability(self.alpha, "data.sampler.alpha")
        if self.num_samples is not None:
            _require(
                self.num_samples > 0,
                "data.sampler.num_samples",
                f"must be strictly positive, got {self.num_samples}",
            )
        if self.name is not SamplerName.RANDOM:
            _require(
                self.replacement,
                "data.sampler.replacement",
                f"must be true for sampler {self.name.value!r}; weighted sampling without "
                "replacement cannot realise the requested distribution",
            )


@dataclass(frozen=True)
class DataLoaderConfig:
    """PyTorch ``DataLoader`` settings.

    Attributes:
        batch_size: Training batch size.
        eval_batch_size: Batch size for validation and test.  Defaults to twice
            the training batch size when omitted, since evaluation stores no
            activations.
        num_workers: Worker processes. ``2`` is the practical maximum on a
            standard Colab runtime.
        pin_memory: Page-lock host batches for faster host-to-device copies.
        drop_last: Drop the final incomplete training batch, which keeps batch
            statistics stable for group-conditional losses.
        persistent_workers: Keep workers alive between epochs.
        prefetch_factor: Batches prefetched per worker.
        timeout: Seconds to wait for a worker batch; ``0`` waits indefinitely.
    """

    batch_size: int = 32
    eval_batch_size: Optional[int] = None
    num_workers: int = 2
    pin_memory: bool = True
    drop_last: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    timeout: int = 0

    def __post_init__(self) -> None:
        """Validate batch sizes, worker count and prefetch settings.

        Raises:
            ConfigError: If any value is non-positive where it must be positive.
        """
        _normalise_enums(self)
        _require(
            self.batch_size > 0, "data.loader.batch_size", f"must be > 0, got {self.batch_size}"
        )
        if self.eval_batch_size is not None:
            _require(
                self.eval_batch_size > 0,
                "data.loader.eval_batch_size",
                f"must be > 0, got {self.eval_batch_size}",
            )
        _require_non_negative(float(self.num_workers), "data.loader.num_workers")
        _require(
            self.prefetch_factor >= 1,
            "data.loader.prefetch_factor",
            f"must be at least 1, got {self.prefetch_factor}",
        )
        _require_non_negative(float(self.timeout), "data.loader.timeout")

    @property
    def resolved_eval_batch_size(self) -> int:
        """Return the batch size used for validation and test.

        Returns:
            The explicit ``eval_batch_size`` when set, otherwise twice
            :attr:`batch_size`.
        """
        return self.eval_batch_size if self.eval_batch_size is not None else self.batch_size * 2

    @property
    def effective_persistent_workers(self) -> bool:
        """Return whether persistent workers can actually be used.

        Returns:
            ``True`` only when persistent workers are requested *and* at least
            one worker process exists; PyTorch rejects the combination
            ``num_workers=0, persistent_workers=True``.
        """
        return self.persistent_workers and self.num_workers > 0

    @property
    def effective_prefetch_factor(self) -> Optional[int]:
        """Return the prefetch factor accepted by ``DataLoader``.

        Returns:
            :attr:`prefetch_factor` when workers are used, otherwise ``None``,
            which is the only value PyTorch accepts for single-process loading.
        """
        return self.prefetch_factor if self.num_workers > 0 else None


@dataclass(frozen=True)
class ValidationConfig:
    """Data-quality checks run before a single batch is loaded.

    Each ``fail_on_*`` flag decides whether the corresponding finding aborts the
    run or is merely recorded in the validation report.  The defaults are chosen
    so that problems which would *silently corrupt a fairness result* are fatal,
    while problems which merely shrink the usable dataset are warnings.

    Attributes:
        verify_images_decodable: Open and verify every referenced image.  Costs
            a full pass over the corpus, so it is off by default; enable it once
            per dataset download.  When duplicate detection is enabled this
            check is effectively free, because hashing already decodes each
            image and reports its failures.
        decode_workers: Threads used for the decode and existence passes.  Image
            checking is I/O bound, so threads rather than processes are correct
            here and avoid the Windows spawn overhead.
        max_missing_image_fraction: Fraction of rows whose image file may be
            absent before the run aborts.
        max_corrupted_image_fraction: Fraction of rows whose image file may fail
            to decode before the run aborts.
        fail_on_duplicate_image_ids: Abort when the image identifier column is
            not unique.  Fatal by default: a duplicated identifier means two
            metadata rows point at one file, so labels and skin tones silently
            disagree.
        fail_on_empty_labels: Abort when a row has a missing or blank diagnosis.
        fail_on_unknown_labels: Abort when a raw diagnosis cannot be mapped onto
            the configured class vocabulary.  A warning by default, because the
            three-class task legitimately maps only a subset of a 114-condition
            taxonomy; set it to ``True`` when adopting a new corpus so that an
            incomplete ``label_mapping`` cannot pass unnoticed.
        fail_on_unknown_skin_tone: Abort when a row's Fitzpatrick type is
            missing or outside ``1..6``.
        min_samples_per_class: Smallest acceptable number of usable samples in
            any class.  Below two, a class cannot appear in both a training and
            an evaluation split.
        min_samples_per_group: Smallest acceptable number of usable samples in
            any skin-tone group.
        min_samples_per_cell: Smallest acceptable number of usable samples in
            any (class, skin-tone group) cell.  Cells below the threshold are
            reported as low-support rather than fatal, because on
            Fitzpatrick17k several genuinely are - and hiding that would hide
            the finding.
        fail_on_missing_split_coverage: Abort when a class or skin-tone group is
            entirely absent from one of the resulting splits.  Fatal by default:
            a class missing from the training split cannot be learned, and a
            group missing from an evaluation split makes every fairness metric
            for it undefined while still producing a confident-looking number
            for the others.  Disable it only for deliberately tiny debug runs,
            where a 20-image corpus cannot populate every split.
        max_report_examples: Number of offending identifiers recorded per issue.
    """

    verify_images_decodable: bool = False
    decode_workers: int = 8
    max_missing_image_fraction: float = 0.0
    max_corrupted_image_fraction: float = 0.0
    fail_on_duplicate_image_ids: bool = True
    fail_on_empty_labels: bool = True
    fail_on_unknown_labels: bool = False
    fail_on_unknown_skin_tone: bool = False
    min_samples_per_class: int = 2
    min_samples_per_group: int = 2
    min_samples_per_cell: int = 1
    fail_on_missing_split_coverage: bool = True
    max_report_examples: int = 20

    def __post_init__(self) -> None:
        """Validate the tolerance fractions and minimum counts.

        Raises:
            ConfigError: If a fraction lies outside ``[0, 1]`` or a count is
                negative.
        """
        _normalise_enums(self)
        _require_non_negative(float(self.decode_workers), "data.validation.decode_workers")
        _require_probability(
            self.max_missing_image_fraction, "data.validation.max_missing_image_fraction"
        )
        _require_probability(
            self.max_corrupted_image_fraction, "data.validation.max_corrupted_image_fraction"
        )
        for name in ("min_samples_per_class", "min_samples_per_group", "min_samples_per_cell"):
            _require(
                getattr(self, name) >= 0,
                f"data.validation.{name}",
                f"must be non-negative, got {getattr(self, name)}",
            )
        _require(
            self.max_report_examples >= 1,
            "data.validation.max_report_examples",
            f"must be at least 1, got {self.max_report_examples}",
        )


@dataclass(frozen=True)
class DuplicateConfig:
    """Near-duplicate image detection.

    Dermatology corpora assembled from public atlases contain the same lesion
    republished at different resolutions and crops.  Left in place, those copies
    straddle the train/test boundary and inflate every reported metric - and
    they do so unevenly across skin tones, so they distort the disparity being
    measured, not just its level.

    Attributes:
        enabled: Run duplicate detection.
        method: Fingerprinting algorithm.
        hash_size: Side length of the reduced image the hash is computed from,
            giving a ``hash_size ** 2``-bit fingerprint.  Ignored for ``md5``.
        max_distance: Largest Hamming distance still counted as a duplicate.
            Must be ``0`` for ``md5``.
        action: What to do with each detected cluster.
        workers: Threads used to compute hashes.
        cache: Cache computed hashes under ``paths.cache_root`` so that repeated
            runs skip the decode pass.
        report_filename: Name of the duplicate table written into the dataset
            report directory.
    """

    enabled: bool = True
    method: ImageHashMethod = ImageHashMethod.PHASH
    hash_size: int = 8
    max_distance: int = 5
    action: DuplicateAction = DuplicateAction.KEEP_FIRST
    workers: int = 8
    cache: bool = True
    report_filename: str = "duplicates.csv"

    def __post_init__(self) -> None:
        """Validate the hash geometry and distance threshold.

        Raises:
            ConfigError: If the hash size is too small, the distance exceeds the
                number of bits available, or a non-zero distance is combined
                with exact ``md5`` matching.
        """
        _normalise_enums(self)
        _require(
            self.hash_size >= 4,
            "data.duplicates.hash_size",
            f"must be at least 4, got {self.hash_size}",
        )
        _require_non_negative(float(self.max_distance), "data.duplicates.max_distance")
        _require_non_negative(float(self.workers), "data.duplicates.workers")
        _require(
            bool(self.report_filename.strip()),
            "data.duplicates.report_filename",
            "must not be empty",
        )
        if self.method is ImageHashMethod.MD5:
            _require(
                self.max_distance == 0,
                "data.duplicates.max_distance",
                "must be 0 for method 'md5', which compares raw bytes and has no notion of "
                "Hamming distance; use 'phash' for near-duplicate detection",
            )
        else:
            _require(
                self.max_distance <= self.hash_size**2,
                "data.duplicates.max_distance",
                f"cannot exceed the {self.hash_size ** 2} bits produced by hash_size="
                f"{self.hash_size}, got {self.max_distance}",
            )

    @property
    def num_bits(self) -> int:
        """Return the width of the fingerprint in bits.

        Returns:
            ``128`` for ``md5``, otherwise ``hash_size ** 2``.
        """
        return 128 if self.method is ImageHashMethod.MD5 else self.hash_size**2


@dataclass(frozen=True)
class ProvenanceConfig:
    """Dataset provenance recording, for reproducibility.

    A fairness result is only reproducible if the corpus it was computed on can
    be identified exactly. Recording the name, version, download date, image
    count and content checksums makes it possible to prove months later that a
    re-download is - or is not - the same data.

    Attributes:
        enabled: Record provenance for every prepared dataset.
        checksum_mode: How the dataset-level checksum is computed.
        workers: Threads used to digest image files.
        manifest_filename: Name of the shared manifest written beneath
            ``data.reports.dirname``. One file records every dataset, so a single
            artefact describes the whole experiment's inputs.
        verify_against_manifest: Compare the freshly computed provenance with any
            previously recorded entry and report differences.
        fail_on_mismatch: Abort when the recorded and observed provenance differ.
            Off by default, because the first legitimate re-download would
            otherwise block the run; turn it on when reproducing published
            results, where a silent change to the inputs is exactly the failure
            worth stopping for.
        cache_checksums: Cache per-file digests against size and modification
            time, so recomputing a full checksum costs a stat per file rather
            than a re-read of the corpus.
    """

    enabled: bool = True
    checksum_mode: ChecksumMode = ChecksumMode.FULL
    workers: int = 8
    manifest_filename: str = "version.json"
    verify_against_manifest: bool = True
    fail_on_mismatch: bool = False
    cache_checksums: bool = True

    def __post_init__(self) -> None:
        """Validate the manifest destination and worker count.

        Raises:
            ConfigError: If the filename is blank, has no ``.json`` suffix, or
                the worker count is negative.
        """
        _normalise_enums(self)
        _require(
            bool(self.manifest_filename.strip()),
            "data.provenance.manifest_filename",
            "must not be empty",
        )
        _require(
            self.manifest_filename.endswith(".json"),
            "data.provenance.manifest_filename",
            f"must end in '.json', got {self.manifest_filename!r}",
        )
        _require_non_negative(float(self.workers), "data.provenance.workers")


@dataclass(frozen=True)
class DataReportConfig:
    """Dataset report and figure generation.

    Attributes:
        enabled: Write dataset reports at all.
        dirname: Directory beneath ``paths.output_root`` receiving the reports.
        formats: Serialisation formats to emit.
        figures: Render the distribution charts and sample grids.
        figure_dpi: Resolution of the saved figures.  ``300`` is the usual
            minimum for a print submission.
        figure_format: File extension for figures.
        samples_per_class: Images shown per class in the sample grid.
        sample_grid_by_group: Also render a class-by-skin-tone sample grid,
            which is the single most informative qualitative figure for this
            project - it shows at a glance which cells are nearly empty.
        max_categories_in_figures: Largest number of categories drawn on a bar
            chart before the tail is aggregated into "other".
    """

    enabled: bool = True
    dirname: str = "dataset_reports"
    formats: List[ReportFormat] = field(
        default_factory=lambda: [ReportFormat.CSV, ReportFormat.JSON, ReportFormat.MARKDOWN]
    )
    figures: bool = True
    figure_dpi: int = 300
    figure_format: str = "png"
    samples_per_class: int = 6
    sample_grid_by_group: bool = True
    max_categories_in_figures: int = 30

    def __post_init__(self) -> None:
        """Validate the report destination and figure parameters.

        Raises:
            ConfigError: If the directory name is blank, the format list is
                empty or duplicated, or a figure parameter is out of range.
        """
        _normalise_enums(self)
        _require(bool(self.dirname.strip()), "data.reports.dirname", "must not be empty")
        _require(bool(self.formats), "data.reports.formats", "must not be empty")
        _require_unique([item.value for item in self.formats], "data.reports.formats")
        _require(
            self.figure_dpi >= 72,
            "data.reports.figure_dpi",
            f"must be at least 72, got {self.figure_dpi}",
        )
        _require(
            self.figure_format.lower() in ("png", "pdf", "svg", "jpg", "jpeg"),
            "data.reports.figure_format",
            f"unsupported figure format {self.figure_format!r}",
        )
        _require(
            self.samples_per_class >= 1,
            "data.reports.samples_per_class",
            f"must be at least 1, got {self.samples_per_class}",
        )
        _require(
            self.max_categories_in_figures >= 2,
            "data.reports.max_categories_in_figures",
            f"must be at least 2, got {self.max_categories_in_figures}",
        )


@dataclass(frozen=True)
class DataConfig:
    """Complete data pipeline definition.

    Attributes:
        dataset: Primary dataset location and metadata layout.
        label: Diagnostic target definition.
        sensitive_attribute: Protected attribute definition.
        split: Train/val/test partitioning policy.
        transforms: Deterministic geometry and normalisation.
        augmentation: Stochastic training-time augmentation.
        sampler: Training-set sampling policy.
        loader: ``DataLoader`` settings.
        validation: Data-quality checks run before training starts.
        duplicates: Near-duplicate image detection.
        provenance: Dataset identity and checksum recording.
        reports: Dataset report and figure generation.
        cache_metadata: Cache the parsed and filtered metadata table so repeated
            runs skip CSV parsing and label harmonisation.
        verify_images_exist: Check that every referenced image file is present
            when the dataset is constructed.  Costs one stat call per row and
            turns a mid-epoch ``FileNotFoundError`` into an immediate, actionable
            startup error.
    """

    dataset: DatasetSpec
    label: LabelConfig = field(default_factory=LabelConfig)
    sensitive_attribute: SensitiveAttributeConfig = field(default_factory=SensitiveAttributeConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    transforms: TransformConfig = field(default_factory=TransformConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    loader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    duplicates: DuplicateConfig = field(default_factory=DuplicateConfig)
    provenance: ProvenanceConfig = field(default_factory=ProvenanceConfig)
    reports: DataReportConfig = field(default_factory=DataReportConfig)
    cache_metadata: bool = True
    verify_images_exist: bool = True

    def __post_init__(self) -> None:
        """Validate consistency between splitting and the dataset layout.

        Raises:
            ConfigError: If a predefined split is requested without a split
                column, or grouped splitting has no usable grouping key.
        """
        _normalise_enums(self)
        if self.split.strategy is SplitStrategy.STRATIFIED_GROUP:
            has_group_key = bool(self.split.group_column) or bool(self.dataset.subject_column)
            _require(
                has_group_key,
                "data.split.group_column",
                "strategy 'stratified_group' needs a grouping key: set data.split.group_column "
                "or data.dataset.subject_column, or use strategy 'stratified' instead",
            )

    @property
    def num_classes(self) -> int:
        """Return the number of diagnostic classes.

        Returns:
            The class count derived from :attr:`label`.
        """
        return self.label.num_classes

    @property
    def num_groups(self) -> int:
        """Return the number of skin-tone groups.

        Returns:
            The group count derived from :attr:`sensitive_attribute`.
        """
        return self.sensitive_attribute.num_groups


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmaConfig:
    """Exponential moving average of model weights.

    Attributes:
        enabled: Maintain an EMA copy of the weights alongside the live model.
        decay: EMA decay factor.
        warmup_steps: Steps over which the decay ramps up from ``0`` to
            :attr:`decay`, preventing the average from being dominated by the
            randomly initialised head.
        evaluate_ema: Use the EMA weights for validation and checkpoint
            selection.
    """

    enabled: bool = False
    decay: float = 0.9998
    warmup_steps: int = 1000
    evaluate_ema: bool = True

    def __post_init__(self) -> None:
        """Validate the decay factor and warm-up length.

        Raises:
            ConfigError: If ``decay`` is outside ``(0, 1)`` or ``warmup_steps``
                is negative.
        """
        _normalise_enums(self)
        _require(
            0.0 < self.decay < 1.0,
            "model.ema.decay",
            f"must lie strictly inside (0, 1), got {self.decay}",
        )
        _require_non_negative(float(self.warmup_steps), "model.ema.warmup_steps")


@dataclass(frozen=True)
class ModelConfig:
    """Backbone and classification head definition.

    Attributes:
        backbone: ``timm`` model name, for example ``resnet50``,
            ``convnext_tiny`` or ``vit_base_patch16_224``.
        pretrained: Load ImageNet-pretrained weights from ``timm``.
        pretrained_path: Local checkpoint to load instead of downloading, which
            is how a Colab session without network access still starts from
            pretrained weights.
        num_classes: Output units.  Leave unset - it is derived from
            ``data.label``.  When set explicitly it must agree, and the mismatch
            is reported at configuration time.
        in_channels: Input channels.
        drop_rate: Classifier dropout rate.
        drop_path_rate: Stochastic depth rate.
        global_pool: ``timm`` pooling mode for the feature map.
        head_hidden_dim: Width of an optional hidden layer inserted before the
            logits; ``None`` uses a single linear layer.
        head_dropout: Dropout applied inside the custom head.
        freeze_backbone: Train the head only.
        freeze_until: Name of the last backbone module to freeze; everything up
            to and including it is frozen and the remainder is trained.
        freeze_batchnorm: Keep batch-norm layers in evaluation mode and freeze
            their affine parameters, which stabilises fine-tuning at the small
            batch sizes a Colab GPU permits.
        channels_last: Use the channels-last memory format, which measurably
            speeds up mixed-precision convolutions on tensor-core GPUs.
        torch_compile: Compile the model with ``torch.compile``.
        ema: Weight-averaging settings.
    """

    backbone: str = "resnet50"
    pretrained: bool = True
    pretrained_path: Optional[str] = None
    num_classes: Optional[int] = None
    in_channels: int = 3
    drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    global_pool: str = "avg"
    head_hidden_dim: Optional[int] = None
    head_dropout: float = 0.0
    freeze_backbone: bool = False
    freeze_until: Optional[str] = None
    freeze_batchnorm: bool = False
    channels_last: bool = False
    torch_compile: bool = False
    ema: EmaConfig = field(default_factory=EmaConfig)

    def __post_init__(self) -> None:
        """Validate the backbone name, dropout rates and freezing policy.

        Raises:
            ConfigError: If a rate is outside ``[0, 1]``, the backbone name is
                blank, or contradictory freezing options are combined.
        """
        _normalise_enums(self)
        _require(bool(self.backbone.strip()), "model.backbone", "must not be empty")
        _require_probability(self.drop_rate, "model.drop_rate")
        _require_probability(self.drop_path_rate, "model.drop_path_rate")
        _require_probability(self.head_dropout, "model.head_dropout")
        _require(
            self.in_channels >= 1,
            "model.in_channels",
            f"must be at least 1, got {self.in_channels}",
        )
        if self.num_classes is not None:
            _require(
                self.num_classes >= 2,
                "model.num_classes",
                f"must be at least 2, got {self.num_classes}",
            )
        if self.head_hidden_dim is not None:
            _require(
                self.head_hidden_dim >= 1,
                "model.head_hidden_dim",
                f"must be at least 1, got {self.head_hidden_dim}",
            )
        _require(
            not (self.freeze_backbone and self.freeze_until),
            "model.freeze_until",
            "cannot be combined with freeze_backbone=true; choose one freezing policy",
        )
        _require(
            not (self.pretrained_path and not self.pretrained),
            "model.pretrained_path",
            "is set but pretrained=false; set pretrained=true to load the local weights",
        )


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OptimizerConfig:
    """Optimizer selection and parameter-group policy.

    Attributes:
        name: Optimizer implementation.
        lr: Base learning rate, applied to the classification head.
        weight_decay: Decoupled weight decay.
        momentum: Momentum for SGD and RMSprop.
        nesterov: Use Nesterov momentum with SGD.
        betas: Adam/AdamW exponential decay rates.
        eps: Numerical stability term.  ``1e-8`` underflows in float16, so the
            training engine raises this automatically when AMP is enabled with
            float16.
        backbone_lr_mult: Multiplier applied to :attr:`lr` for backbone
            parameters, giving the standard discriminative fine-tuning schedule
            of a slow backbone and a fast head.
        layer_decay: Per-layer learning-rate decay for transformer backbones;
            ``None`` disables it.
        no_weight_decay_on_norm_and_bias: Exclude normalisation and bias
            parameters from weight decay, which is standard practice and matters
            more at the small batch sizes used here.
    """

    name: OptimizerName = OptimizerName.ADAMW
    lr: float = 3e-4
    weight_decay: float = 1e-4
    momentum: float = 0.9
    nesterov: bool = True
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    backbone_lr_mult: float = 1.0
    layer_decay: Optional[float] = None
    no_weight_decay_on_norm_and_bias: bool = True

    def __post_init__(self) -> None:
        """Validate learning rates, decay terms and momentum coefficients.

        Raises:
            ConfigError: If any coefficient is out of its admissible range.
        """
        _normalise_enums(self)
        _require_positive(self.lr, "optimizer.lr")
        _require_non_negative(self.weight_decay, "optimizer.weight_decay")
        _require_probability(self.momentum, "optimizer.momentum")
        _require_positive(self.eps, "optimizer.eps")
        _require_positive(self.backbone_lr_mult, "optimizer.backbone_lr_mult")
        _require(
            len(self.betas) == 2,
            "optimizer.betas",
            f"must contain exactly 2 values, got {len(self.betas)}",
        )
        for index, beta in enumerate(self.betas):
            _require(
                0.0 <= beta < 1.0,
                f"optimizer.betas[{index}]",
                f"must lie in [0, 1), got {beta}",
            )
        if self.layer_decay is not None:
            _require(
                0.0 < self.layer_decay <= 1.0,
                "optimizer.layer_decay",
                f"must lie in (0, 1], got {self.layer_decay}",
            )
        if self.nesterov and self.name is OptimizerName.SGD:
            _require_positive(self.momentum, "optimizer.momentum")


@dataclass(frozen=True)
class SchedulerConfig:
    """Learning-rate schedule.

    Attributes:
        name: Schedule shape.
        interval: Whether the schedule advances per epoch or per optimizer step.
        warmup_epochs: Linear warm-up length in epochs.
        warmup_start_factor: Fraction of the base learning rate at step zero.
        min_lr: Learning-rate floor for cosine and plateau schedules.
        step_size: Epochs between decays for the ``step`` schedule.
        milestones: Epochs at which the ``multistep`` schedule decays.
        gamma: Multiplicative decay factor for step-like schedules.
        patience: Epochs without improvement before the ``plateau`` schedule
            decays.
        factor: Decay factor for the ``plateau`` schedule.
        monitor: Metric name the ``plateau`` schedule tracks.
        max_lr: Peak learning rate for the ``onecycle`` schedule; defaults to
            ``optimizer.lr`` when omitted.
        pct_start: Fraction of the cycle spent increasing the learning rate in
            the ``onecycle`` schedule.
    """

    name: SchedulerName = SchedulerName.COSINE
    interval: ScheduleInterval = ScheduleInterval.EPOCH
    warmup_epochs: int = 3
    warmup_start_factor: float = 0.01
    min_lr: float = 1e-6
    step_size: int = 10
    milestones: List[int] = field(default_factory=lambda: [30, 60, 80])
    gamma: float = 0.1
    patience: int = 5
    factor: float = 0.1
    monitor: str = "val/balanced_accuracy"
    max_lr: Optional[float] = None
    pct_start: float = 0.3

    def __post_init__(self) -> None:
        """Validate schedule-specific parameters.

        Raises:
            ConfigError: If a parameter required by the chosen schedule is
                invalid or the milestone list is unusable.
        """
        _normalise_enums(self)
        _require_non_negative(float(self.warmup_epochs), "scheduler.warmup_epochs")
        _require_probability(self.warmup_start_factor, "scheduler.warmup_start_factor")
        _require_positive(self.warmup_start_factor, "scheduler.warmup_start_factor")
        _require_non_negative(self.min_lr, "scheduler.min_lr")
        _require_probability(self.pct_start, "scheduler.pct_start")

        if self.name is SchedulerName.STEP:
            _require(
                self.step_size >= 1,
                "scheduler.step_size",
                f"must be at least 1, got {self.step_size}",
            )
        if self.name is SchedulerName.MULTISTEP:
            _require(bool(self.milestones), "scheduler.milestones", "must not be empty")
            _require(
                all(milestone >= 1 for milestone in self.milestones),
                "scheduler.milestones",
                f"must contain epochs >= 1, got {self.milestones}",
            )
            _require(
                list(self.milestones) == sorted(self.milestones),
                "scheduler.milestones",
                f"must be sorted in increasing order, got {self.milestones}",
            )
            _require_unique([str(m) for m in self.milestones], "scheduler.milestones")
        if self.name in (SchedulerName.STEP, SchedulerName.MULTISTEP, SchedulerName.EXPONENTIAL):
            _require(
                0.0 < self.gamma <= 1.0,
                "scheduler.gamma",
                f"must lie in (0, 1], got {self.gamma}",
            )
        if self.name is SchedulerName.PLATEAU:
            _require(
                self.patience >= 1,
                "scheduler.patience",
                f"must be at least 1, got {self.patience}",
            )
            _require(
                0.0 < self.factor < 1.0,
                "scheduler.factor",
                f"must lie in (0, 1), got {self.factor}",
            )
            _require(bool(self.monitor.strip()), "scheduler.monitor", "must not be empty")
            _require(
                self.interval is ScheduleInterval.EPOCH,
                "scheduler.interval",
                "must be 'epoch' for the plateau schedule, which reacts to validation metrics",
            )
        if self.name is SchedulerName.ONECYCLE:
            _require(
                self.interval is ScheduleInterval.STEP,
                "scheduler.interval",
                "must be 'step' for the onecycle schedule",
            )
            if self.max_lr is not None:
                _require_positive(self.max_lr, "scheduler.max_lr")


@dataclass(frozen=True)
class LossConfig:
    """Classification objective and class-imbalance handling.

    Attributes:
        name: Loss function.
        label_smoothing: Label smoothing applied to cross-entropy.
        class_weighting: How per-class weights are derived from the training
            label distribution.
        manual_class_weights: Explicit per-class weights, required when
            :attr:`class_weighting` is ``manual``.
        weight_normalisation: Rescale derived class weights to mean ``1.0`` so
            that changing the weighting scheme does not implicitly change the
            effective learning rate.
        focal_gamma: Focusing parameter for focal loss.
        focal_alpha: Optional per-class alpha for focal loss.
        effective_number_beta: ``beta`` in the effective-number reweighting.
        ldam_max_margin: Maximum margin for LDAM.
        ldam_scale: Logit scale for LDAM.
    """

    name: LossName = LossName.CROSS_ENTROPY
    label_smoothing: float = 0.0
    class_weighting: ClassWeighting = ClassWeighting.NONE
    manual_class_weights: Optional[List[float]] = None
    weight_normalisation: bool = True
    focal_gamma: float = 2.0
    focal_alpha: Optional[List[float]] = None
    effective_number_beta: float = 0.9999
    ldam_max_margin: float = 0.5
    ldam_scale: float = 30.0

    def __post_init__(self) -> None:
        """Validate loss hyper-parameters and weighting consistency.

        Raises:
            ConfigError: If manual weighting is selected without weights, if any
                weight is negative, or a hyper-parameter is out of range.
        """
        _normalise_enums(self)
        _require_probability(self.label_smoothing, "loss.label_smoothing")
        _require_non_negative(self.focal_gamma, "loss.focal_gamma")
        _require(
            0.0 < self.effective_number_beta < 1.0,
            "loss.effective_number_beta",
            f"must lie strictly inside (0, 1), got {self.effective_number_beta}",
        )
        _require_positive(self.ldam_max_margin, "loss.ldam_max_margin")
        _require_positive(self.ldam_scale, "loss.ldam_scale")

        if self.class_weighting is ClassWeighting.MANUAL:
            _require(
                bool(self.manual_class_weights),
                "loss.manual_class_weights",
                "must be provided when class_weighting is 'manual'",
            )
        if self.manual_class_weights is not None:
            for index, weight in enumerate(self.manual_class_weights):
                _require_non_negative(weight, f"loss.manual_class_weights[{index}]")
            _require(
                sum(self.manual_class_weights) > 0.0,
                "loss.manual_class_weights",
                "must not be all zeros",
            )
        if self.focal_alpha is not None:
            for index, alpha in enumerate(self.focal_alpha):
                _require_non_negative(alpha, f"loss.focal_alpha[{index}]")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AmpConfig:
    """Automatic mixed-precision settings.

    Attributes:
        enabled: Enable autocast for the forward pass and loss computation.
        dtype: Reduced-precision dtype.  ``bfloat16`` needs no gradient scaler
            and is preferred on Ampere-class hardware and newer; ``float16``
            remains correct on older GPUs such as the Colab T4.
        init_scale: Initial gradient-scaler scale (``float16`` only).
        growth_interval: Steps between gradient-scaler growth attempts.
        allow_tf32: Permit TF32 matrix multiplications, which speed up training
            noticeably but perturb bit-exact reproducibility.
    """

    enabled: bool = True
    dtype: AmpDtype = AmpDtype.FLOAT16
    init_scale: float = 65536.0
    growth_interval: int = 2000
    allow_tf32: bool = False

    def __post_init__(self) -> None:
        """Validate scaler parameters.

        Raises:
            ConfigError: If the initial scale or growth interval is not positive.
        """
        _normalise_enums(self)
        _require_positive(self.init_scale, "training.amp.init_scale")
        _require(
            self.growth_interval >= 1,
            "training.amp.growth_interval",
            f"must be at least 1, got {self.growth_interval}",
        )

    @property
    def needs_grad_scaler(self) -> bool:
        """Return whether a gradient scaler must be instantiated.

        Returns:
            ``True`` only for enabled ``float16`` autocast; ``bfloat16`` has the
            dynamic range to train without loss scaling.
        """
        return self.enabled and self.dtype is AmpDtype.FLOAT16


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Early-stopping policy.

    Attributes:
        enabled: Stop training once the monitored metric stops improving.
        monitor: Metric key to monitor.
        mode: Direction of improvement.
        patience: Validation rounds without improvement before stopping.
        min_delta: Smallest change counted as an improvement.
        baseline: Optional value the metric must reach before patience applies.
    """

    enabled: bool = True
    monitor: str = "val/balanced_accuracy"
    mode: MonitorMode = MonitorMode.MAX
    patience: int = 10
    min_delta: float = 1e-4
    baseline: Optional[float] = None

    def __post_init__(self) -> None:
        """Validate monitoring parameters.

        Raises:
            ConfigError: If the monitored key is blank or patience is invalid.
        """
        _normalise_enums(self)
        _require(bool(self.monitor.strip()), "training.early_stopping.monitor", "must not be empty")
        _require(
            self.patience >= 1,
            "training.early_stopping.patience",
            f"must be at least 1, got {self.patience}",
        )
        _require_non_negative(self.min_delta, "training.early_stopping.min_delta")


@dataclass(frozen=True)
class CheckpointConfig:
    """Checkpoint writing, selection and resumption policy.

    Attributes:
        enabled: Write checkpoints at all.
        dirname: Sub-directory of the run directory holding checkpoints.
        monitor: Metric used to rank checkpoints.
        mode: Direction of improvement for :attr:`monitor`.
        save_top_k: Number of best checkpoints to retain; ``-1`` keeps all.
        save_last: Always maintain ``last.ckpt``, which is what makes ``auto``
            resumption work after a Colab disconnect.
        save_every_n_epochs: Additionally write a checkpoint on this cadence;
            ``0`` disables periodic writes.
        filename_template: Template for best-checkpoint filenames.  Supported
            placeholders are ``{epoch}``, ``{step}``, ``{monitor}`` and
            ``{value}``.
        resume_mode: How to select a checkpoint to resume from.
        resume_path: Explicit checkpoint path, required when
            :attr:`resume_mode` is ``path``.
        strict_load: Require an exact ``state_dict`` key match when restoring.
        save_optimizer_state: Persist optimizer, scheduler and scaler state.
            Required for an exact resume; disable only to shrink archived
            checkpoints once training has finished.
        save_rng_state: Persist Python, NumPy and Torch RNG states so that a
            resumed run continues the *same* stochastic trajectory rather than a
            statistically similar one.
    """

    enabled: bool = True
    dirname: str = "checkpoints"
    monitor: str = "val/balanced_accuracy"
    mode: MonitorMode = MonitorMode.MAX
    save_top_k: int = 1
    save_last: bool = True
    save_every_n_epochs: int = 0
    filename_template: str = "epoch{epoch:03d}-{monitor}{value:.4f}.ckpt"
    resume_mode: ResumeMode = ResumeMode.AUTO
    resume_path: Optional[str] = None
    strict_load: bool = True
    save_optimizer_state: bool = True
    save_rng_state: bool = True

    def __post_init__(self) -> None:
        """Validate checkpoint retention and resumption settings.

        Raises:
            ConfigError: If retention counts are invalid, the filename template
                lacks a disambiguating placeholder, or ``path`` resumption is
                requested without a path.
        """
        _normalise_enums(self)
        _require(bool(self.dirname.strip()), "training.checkpoint.dirname", "must not be empty")
        _require(bool(self.monitor.strip()), "training.checkpoint.monitor", "must not be empty")
        _require(
            self.save_top_k >= -1,
            "training.checkpoint.save_top_k",
            f"must be -1 (keep all) or >= 0, got {self.save_top_k}",
        )
        _require_non_negative(
            float(self.save_every_n_epochs), "training.checkpoint.save_every_n_epochs"
        )
        _require(
            "{epoch" in self.filename_template or "{step" in self.filename_template,
            "training.checkpoint.filename_template",
            "must contain '{epoch}' or '{step}' so checkpoints do not overwrite one another",
        )
        if self.resume_mode is ResumeMode.PATH:
            _require(
                bool(self.resume_path),
                "training.checkpoint.resume_path",
                "must be set when resume_mode is 'path'",
            )
        if self.resume_mode is ResumeMode.AUTO:
            _require(
                self.save_last,
                "training.checkpoint.save_last",
                "must be true when resume_mode is 'auto', which resumes from last.ckpt",
            )


@dataclass(frozen=True)
class TrainingConfig:
    """Training-loop control.

    Attributes:
        epochs: Maximum number of epochs.
        max_steps: Hard cap on optimizer steps; ``None`` means unbounded.
        grad_accum_steps: Micro-batches accumulated per optimizer step, which is
            how an effective batch size larger than GPU memory is reached.
        grad_clip_norm: Global gradient-norm clipping threshold; ``None``
            disables clipping.
        amp: Mixed-precision settings.
        early_stopping: Early-stopping policy.
        checkpoint: Checkpoint policy.
        validate_every_n_epochs: Validation cadence in epochs.
        log_every_n_steps: Metric logging cadence in optimizer steps.
        sanity_check_steps: Validation batches run before the first training
            epoch, which surfaces a broken evaluation path in seconds instead of
            after the first full epoch.
        evaluate_test_at_end: Score the internal test split once training ends.
        evaluate_external_at_end: Score the configured external datasets once
            training ends.
        progress_bar: Display a tqdm progress bar.
        empty_cache_every_n_epochs: Call ``torch.cuda.empty_cache()`` on this
            cadence; ``0`` disables it.
    """

    epochs: int = 50
    max_steps: Optional[int] = None
    grad_accum_steps: int = 1
    grad_clip_norm: Optional[float] = 1.0
    amp: AmpConfig = field(default_factory=AmpConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    validate_every_n_epochs: int = 1
    log_every_n_steps: int = 50
    sanity_check_steps: int = 2
    evaluate_test_at_end: bool = True
    evaluate_external_at_end: bool = True
    progress_bar: bool = True
    empty_cache_every_n_epochs: int = 0

    def __post_init__(self) -> None:
        """Validate loop cadences and accumulation settings.

        Raises:
            ConfigError: If any cadence or count is non-positive where it must
                be positive.
        """
        _normalise_enums(self)
        _require(self.epochs >= 1, "training.epochs", f"must be at least 1, got {self.epochs}")
        if self.max_steps is not None:
            _require(
                self.max_steps >= 1,
                "training.max_steps",
                f"must be at least 1, got {self.max_steps}",
            )
        _require(
            self.grad_accum_steps >= 1,
            "training.grad_accum_steps",
            f"must be at least 1, got {self.grad_accum_steps}",
        )
        if self.grad_clip_norm is not None:
            _require_positive(self.grad_clip_norm, "training.grad_clip_norm")
        _require(
            self.validate_every_n_epochs >= 1,
            "training.validate_every_n_epochs",
            f"must be at least 1, got {self.validate_every_n_epochs}",
        )
        _require(
            self.log_every_n_steps >= 1,
            "training.log_every_n_steps",
            f"must be at least 1, got {self.log_every_n_steps}",
        )
        _require_non_negative(float(self.sanity_check_steps), "training.sanity_check_steps")
        _require_non_negative(
            float(self.empty_cache_every_n_epochs), "training.empty_cache_every_n_epochs"
        )


# ---------------------------------------------------------------------------
# Fairness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MitigationConfig:
    """Bias-mitigation strategy and its hyper-parameters.

    Only the parameters belonging to the selected :attr:`method` are consulted;
    the remainder are inert.  Keeping them in one flat object means a sweep over
    mitigation methods needs no structural change to the configuration.

    Attributes:
        method: Mitigation strategy.
        reweight_temperature: Tempering exponent for group re-weighting; ``1.0``
            fully inverts group frequency and ``0.0`` disables re-weighting.
        reweight_by_class_and_group: Derive weights from the joint
            (class, group) cell rather than the group marginal.
        group_dro_step_size: Exponentiated-gradient step size on the group
            weights in Group-DRO.
        group_dro_normalise_loss: Normalise per-group losses by group size.
        adversary_lambda: Strength of the gradient-reversal signal.
        adversary_warmup_epochs: Epochs before the adversary is activated,
            allowing the representation to become informative before it is asked
            to become group-invariant.
        adversary_hidden_dims: Widths of the adversary's hidden layers.
        adversary_dropout: Dropout inside the adversary.
        adversary_steps_per_batch: Adversary updates per classifier update.
        domain_independent_inference: How per-group heads are combined at test
            time - ``sum`` averages logits over heads (used when the group is
            unknown at inference), ``max`` takes the strongest head, and
            ``group`` routes to the head of the observed group.
        fair_mixup_alpha: Beta parameter for the cross-group mixup path.
        fair_mixup_lambda: Weight of the fair-mixup regulariser.
    """

    method: MitigationMethod = MitigationMethod.NONE
    reweight_temperature: float = 1.0
    reweight_by_class_and_group: bool = True
    group_dro_step_size: float = 0.01
    group_dro_normalise_loss: bool = True
    adversary_lambda: float = 1.0
    adversary_warmup_epochs: int = 5
    adversary_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    adversary_dropout: float = 0.2
    adversary_steps_per_batch: int = 1
    domain_independent_inference: str = "sum"
    fair_mixup_alpha: float = 1.0
    fair_mixup_lambda: float = 1.0

    def __post_init__(self) -> None:
        """Validate the hyper-parameters of the selected method.

        Raises:
            ConfigError: If a hyper-parameter required by :attr:`method` is out
                of range or structurally invalid.
        """
        _normalise_enums(self)
        _require_probability(self.reweight_temperature, "fairness.mitigation.reweight_temperature")
        _require_positive(self.group_dro_step_size, "fairness.mitigation.group_dro_step_size")
        _require_non_negative(self.adversary_lambda, "fairness.mitigation.adversary_lambda")
        _require_non_negative(
            float(self.adversary_warmup_epochs), "fairness.mitigation.adversary_warmup_epochs"
        )
        _require_probability(self.adversary_dropout, "fairness.mitigation.adversary_dropout")
        _require(
            self.adversary_steps_per_batch >= 1,
            "fairness.mitigation.adversary_steps_per_batch",
            f"must be at least 1, got {self.adversary_steps_per_batch}",
        )
        _require(
            all(width >= 1 for width in self.adversary_hidden_dims),
            "fairness.mitigation.adversary_hidden_dims",
            f"must contain positive widths, got {self.adversary_hidden_dims}",
        )
        _require(
            self.domain_independent_inference in ("sum", "max", "group"),
            "fairness.mitigation.domain_independent_inference",
            f"must be 'sum', 'max' or 'group', got {self.domain_independent_inference!r}",
        )
        _require_positive(self.fair_mixup_alpha, "fairness.mitigation.fair_mixup_alpha")
        _require_non_negative(self.fair_mixup_lambda, "fairness.mitigation.fair_mixup_lambda")

        if self.method is MitigationMethod.ADVERSARIAL:
            _require(
                self.adversary_lambda > 0.0,
                "fairness.mitigation.adversary_lambda",
                "must be > 0 when method is 'adversarial', otherwise the adversary has no effect",
            )
            _require(
                bool(self.adversary_hidden_dims),
                "fairness.mitigation.adversary_hidden_dims",
                "must not be empty when method is 'adversarial'",
            )
        if self.method is MitigationMethod.REWEIGHT:
            _require(
                self.reweight_temperature > 0.0,
                "fairness.mitigation.reweight_temperature",
                "must be > 0 when method is 'reweight', otherwise weights are uniform",
            )
        if self.method is MitigationMethod.FAIR_MIXUP:
            _require(
                self.fair_mixup_lambda > 0.0,
                "fairness.mitigation.fair_mixup_lambda",
                "must be > 0 when method is 'fair_mixup', otherwise the regulariser has no effect",
            )

    @property
    def requires_group_labels_at_train_time(self) -> bool:
        """Return whether the method needs the skin-tone label during training.

        Returns:
            ``False`` only for the unmitigated baseline.
        """
        return self.method is not MitigationMethod.NONE

    @property
    def requires_group_labels_at_inference(self) -> bool:
        """Return whether the method needs the skin-tone label at inference.

        Returns:
            ``True`` only for domain-independent training routed by group, which
            is the one configuration whose deployment requires an observed skin
            type - a limitation that must be reported alongside its results.
        """
        return (
            self.method is MitigationMethod.DOMAIN_INDEPENDENT
            and self.domain_independent_inference == "group"
        )


@dataclass(frozen=True)
class FairnessConfig:
    """Fairness measurement and mitigation settings.

    Attributes:
        metrics: Fairness metrics computed after every validation round and at
            test time.
        primary_metric: Metric used to rank experiments in reports.  This is a
            *fairness* criterion and is intentionally distinct from the
            checkpoint-selection metric, so that model selection and fairness
            reporting cannot be conflated.
        reference_group: Group against which pairwise disparities are reported;
            ``None`` reports max-min gaps across all groups instead of choosing
            a privileged reference.
        positive_classes: Classes treated jointly as "positive" for the
            binary-style rates that equal opportunity, equalised odds and
            demographic parity are defined over.  A multi-class task has no
            intrinsic positive class, so it must be named: the default
            ``["malignant"]`` suits the three-class task, where a false negative
            is the clinically costly error.  Under the nine-class scheme this
            becomes the set of malignant partitions, and the rates are computed
            against their union.
        report_per_class: Break every group metric down per diagnostic class.
        bootstrap_samples: Bootstrap resamples used for confidence intervals;
            ``0`` disables interval estimation.
        bootstrap_confidence: Confidence level of the reported intervals.
        mitigation: Bias-mitigation strategy applied during training.
        log_group_metrics_during_training: Log per-group validation metrics
            every validation round rather than only at the end, which makes a
            fairness collapse visible while it happens.
    """

    metrics: List[FairnessMetric] = field(
        default_factory=lambda: [
            FairnessMetric.ACCURACY_GAP,
            FairnessMetric.WORST_GROUP_ACCURACY,
            FairnessMetric.EQUALIZED_ODDS_DIFFERENCE,
            FairnessMetric.EQUAL_OPPORTUNITY_DIFFERENCE,
            FairnessMetric.DEMOGRAPHIC_PARITY_DIFFERENCE,
            FairnessMetric.TPR_GAP,
            FairnessMetric.FPR_GAP,
            FairnessMetric.AUC_GAP,
            FairnessMetric.ABROCA,
            FairnessMetric.F1_GAP,
            FairnessMetric.CALIBRATION_GAP,
        ]
    )
    primary_metric: FairnessMetric = FairnessMetric.WORST_GROUP_ACCURACY
    reference_group: Optional[str] = None
    positive_classes: List[str] = field(default_factory=lambda: ["malignant"])
    report_per_class: bool = True
    bootstrap_samples: int = 1000
    bootstrap_confidence: float = 0.95
    mitigation: MitigationConfig = field(default_factory=MitigationConfig)
    log_group_metrics_during_training: bool = True

    def __post_init__(self) -> None:
        """Validate the metric list and bootstrap settings.

        Raises:
            ConfigError: If the metric list is empty or duplicated, the primary
                metric is absent from it, or the confidence level is invalid.
        """
        _normalise_enums(self)
        _require(bool(self.metrics), "fairness.metrics", "must not be empty")
        _require_unique([metric.value for metric in self.metrics], "fairness.metrics")
        _require(
            self.primary_metric in self.metrics,
            "fairness.primary_metric",
            f"{self.primary_metric.value!r} must also appear in fairness.metrics",
        )
        _require_non_negative(float(self.bootstrap_samples), "fairness.bootstrap_samples")
        _require(
            0.0 < self.bootstrap_confidence < 1.0,
            "fairness.bootstrap_confidence",
            f"must lie strictly inside (0, 1), got {self.bootstrap_confidence}",
        )
        _require(bool(self.positive_classes), "fairness.positive_classes", "must not be empty")
        _require(
            all(bool(name.strip()) for name in self.positive_classes),
            "fairness.positive_classes",
            "must not contain empty names",
        )
        _require_unique(self.positive_classes, "fairness.positive_classes")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationConfig:
    """Post-hoc probability calibration settings.

    Attributes:
        method: Calibration strategy.
        fit_split: Split used to fit the calibrator.  Must not be the test
            split, since fitting on test data invalidates the reported metrics.
        max_iterations: Optimiser iterations for temperature fitting.
        learning_rate: Learning rate for temperature fitting.
        num_ece_bins: Bins used for expected-calibration-error estimation.
    """

    method: CalibrationMethod = CalibrationMethod.NONE
    fit_split: str = "val"
    max_iterations: int = 200
    learning_rate: float = 0.01
    num_ece_bins: int = 15

    def __post_init__(self) -> None:
        """Validate the calibration fitting protocol.

        Raises:
            ConfigError: If fitting is requested on the test split or a numeric
                parameter is non-positive.
        """
        _normalise_enums(self)
        _require(
            self.fit_split in ("train", "val"),
            "evaluation.calibration.fit_split",
            f"must be 'train' or 'val', got {self.fit_split!r}; fitting a calibrator on the test "
            "split would invalidate every reported test metric",
        )
        _require(
            self.max_iterations >= 1,
            "evaluation.calibration.max_iterations",
            f"must be at least 1, got {self.max_iterations}",
        )
        _require_positive(self.learning_rate, "evaluation.calibration.learning_rate")
        _require(
            self.num_ece_bins >= 2,
            "evaluation.calibration.num_ece_bins",
            f"must be at least 2, got {self.num_ece_bins}",
        )


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation protocol, including external validation.

    Attributes:
        external_datasets: Names of dataset YAML files under ``configs/data``
            that are scored but never trained on.  DDI, PASSION and DermaCon-IN
            are the external corpora for this project.
        batch_size: Evaluation batch size; defaults to the loader's evaluation
            batch size when omitted.
        tta_enabled: Apply test-time augmentation.
        tta_transforms: Number of augmented views averaged per image.
        threshold_strategy: How decision thresholds are chosen.
        threshold_objective: Metric maximised when tuning thresholds.
        calibration: Post-hoc calibration settings.
        save_predictions: Write per-sample predictions, targets, group labels and
            probabilities to disk, which is what makes every reported number
            re-derivable without re-running the model.
        save_confusion_matrices: Write per-group confusion matrices.
        save_reliability_diagrams: Write per-group reliability diagrams.
    """

    external_datasets: List[str] = field(default_factory=lambda: ["ddi", "passion", "dermacon_in"])
    batch_size: Optional[int] = None
    tta_enabled: bool = False
    tta_transforms: int = 4
    threshold_strategy: ThresholdStrategy = ThresholdStrategy.ARGMAX
    threshold_objective: str = "balanced_accuracy"
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    save_predictions: bool = True
    save_confusion_matrices: bool = True
    save_reliability_diagrams: bool = True

    def __post_init__(self) -> None:
        """Validate the evaluation protocol.

        Raises:
            ConfigError: If dataset names are duplicated or a numeric parameter
                is out of range.
        """
        _normalise_enums(self)
        _require_unique(self.external_datasets, "evaluation.external_datasets")
        if self.batch_size is not None:
            _require(
                self.batch_size > 0,
                "evaluation.batch_size",
                f"must be > 0, got {self.batch_size}",
            )
        if self.tta_enabled:
            _require(
                self.tta_transforms >= 2,
                "evaluation.tta_transforms",
                f"must be at least 2 when TTA is enabled, got {self.tta_transforms}",
            )
        _require(
            bool(self.threshold_objective.strip()),
            "evaluation.threshold_objective",
            "must not be empty",
        )


# ---------------------------------------------------------------------------
# Tracking and logging
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WandbConfig:
    """Weights & Biases experiment-tracking settings.

    Attributes:
        enabled: Enable W&B logging.  When ``False`` the logger becomes a no-op
            and training runs unchanged, so the codebase never depends on
            network access.
        project: W&B project name.
        entity: W&B team or user; ``None`` uses the account default.
        mode: ``online``, ``offline`` or ``disabled``.  ``offline`` writes a
            local run that can be synced afterwards, which is the reliable
            choice on an unstable Colab connection.
        run_name: Explicit run name; defaults to the resolved run directory name.
        group: Group name used to bracket related runs, typically the
            mitigation method under comparison.
        job_type: Job type, for example ``train`` or ``evaluate``.
        tags: Free-form tags attached to the run.
        notes: Free-form description.
        dir: Directory for W&B state; defaults to the run directory.
        log_frequency: Step interval for scalar logging.
        watch_model: Log parameter and gradient histograms.
        watch_log_frequency: Step interval for histogram logging.
        log_code: Upload a snapshot of the source tree with the run, which is
            what makes an old run reproducible after the repository has moved on.
        log_checkpoints: Upload checkpoints as W&B artifacts.
        log_predictions: Upload the per-sample prediction table.
        resume_id: Existing run identifier to attach to when resuming, so a
            restarted Colab session continues one run instead of creating a
            second, disconnected one.
    """

    enabled: bool = True
    project: str = "skin-disease-fairness"
    entity: Optional[str] = None
    mode: WandbMode = WandbMode.ONLINE
    run_name: Optional[str] = None
    group: Optional[str] = None
    job_type: str = "train"
    tags: List[str] = field(default_factory=list)
    notes: Optional[str] = None
    dir: Optional[str] = None
    log_frequency: int = 50
    watch_model: bool = False
    watch_log_frequency: int = 500
    log_code: bool = True
    log_checkpoints: bool = False
    log_predictions: bool = True
    resume_id: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate project identity and logging cadences.

        Raises:
            ConfigError: If the project name is blank or a cadence is invalid.
        """
        _normalise_enums(self)
        _require(bool(self.project.strip()), "wandb.project", "must not be empty")
        _require(bool(self.job_type.strip()), "wandb.job_type", "must not be empty")
        _require(
            self.log_frequency >= 1,
            "wandb.log_frequency",
            f"must be at least 1, got {self.log_frequency}",
        )
        _require(
            self.watch_log_frequency >= 1,
            "wandb.watch_log_frequency",
            f"must be at least 1, got {self.watch_log_frequency}",
        )
        _require_unique(self.tags, "wandb.tags")

    @property
    def effective_mode(self) -> WandbMode:
        """Return the mode actually passed to ``wandb.init``.

        Returns:
            :attr:`WandbMode.DISABLED` when :attr:`enabled` is ``False``,
            otherwise :attr:`mode`.
        """
        return self.mode if self.enabled else WandbMode.DISABLED


@dataclass(frozen=True)
class LoggingConfig:
    """Console and file logging settings.

    Attributes:
        level: Console log level.
        file_level: File log level.  Kept at ``DEBUG`` by default so that the
            run directory retains a complete trace even when the console is
            quiet.
        log_to_file: Write a log file inside the run directory.
        filename: Log file name within the run's ``logs`` directory.
        rotate_max_bytes: Size at which the log file rotates.
        rotate_backup_count: Number of rotated files retained.
        capture_warnings: Route :mod:`warnings` through the logging system so
            deprecation notices land in the run log instead of scrolling past.
        propagate: Propagate records to the root logger.
    """

    level: LogLevel = LogLevel.INFO
    file_level: LogLevel = LogLevel.DEBUG
    log_to_file: bool = True
    filename: str = "run.log"
    rotate_max_bytes: int = 10 * 1024 * 1024
    rotate_backup_count: int = 3
    capture_warnings: bool = True
    propagate: bool = False

    def __post_init__(self) -> None:
        """Validate the log file name and rotation policy.

        Raises:
            ConfigError: If the filename is blank or rotation limits are invalid.
        """
        _normalise_enums(self)
        _require(bool(self.filename.strip()), "logging.filename", "must not be empty")
        _require(
            self.rotate_max_bytes >= 1024,
            "logging.rotate_max_bytes",
            f"must be at least 1024, got {self.rotate_max_bytes}",
        )
        _require_non_negative(float(self.rotate_backup_count), "logging.rotate_backup_count")


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentConfig:
    """Root configuration object fully describing a single experiment.

    Attributes:
        name: Experiment identifier, used in run directory and W&B run names.
        project: Project identifier grouping related experiments.
        description: Free-form description recorded with the run.
        tags: Free-form tags recorded with the run.
        seed: Global seed for model initialisation, augmentation and sampling.
        deterministic: Request deterministic algorithms from cuDNN and PyTorch.
        cudnn_benchmark: Let cuDNN autotune convolution algorithms.  Mutually
            exclusive with :attr:`deterministic`, because autotuning selects
            different kernels between runs.
        device: ``auto``, ``cpu``, ``cuda`` or an explicit ``cuda:N``.
        paths: Filesystem roots.
        data: Data pipeline definition.
        model: Backbone and head definition.
        optimizer: Optimizer settings.
        scheduler: Learning-rate schedule.
        loss: Classification objective.
        training: Training-loop control.
        fairness: Fairness measurement and mitigation.
        evaluation: Evaluation protocol.
        wandb: Experiment tracking.
        logging: Console and file logging.
    """

    name: str
    data: DataConfig
    project: str = "skin-disease-fairness"
    description: str = ""
    tags: List[str] = field(default_factory=list)
    seed: int = 42
    deterministic: bool = True
    cudnn_benchmark: bool = False
    device: str = "auto"
    paths: PathsConfig = field(default_factory=PathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fairness: FairnessConfig = field(default_factory=FairnessConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        """Enforce every cross-section invariant.

        These are the checks no individual section can make on its own: they
        relate the label scheme to the model head, the sensitive attribute to
        the fairness settings, and the determinism flags to each other.

        Raises:
            ConfigError: If any cross-section invariant is violated.
        """
        _normalise_enums(self)
        _require(bool(self.name.strip()), "name", "must not be empty")
        _require(bool(self.project.strip()), "project", "must not be empty")
        _require(self.seed >= 0, "seed", f"must be non-negative, got {self.seed}")
        _require_unique(self.tags, "tags")

        _require(
            not (self.deterministic and self.cudnn_benchmark),
            "cudnn_benchmark",
            "cannot be true while deterministic is true; cuDNN autotuning selects different "
            "kernels between runs, which breaks bit-exact reproducibility",
        )

        device = self.device.strip().lower()
        _require(
            device in ("auto", "cpu", "cuda") or device.startswith("cuda:"),
            "device",
            f"must be 'auto', 'cpu', 'cuda' or 'cuda:N', got {self.device!r}",
        )

        # Head width must match the label scheme.
        if self.model.num_classes is not None:
            _require(
                self.model.num_classes == self.data.label.num_classes,
                "model.num_classes",
                f"is {self.model.num_classes} but data.label.scheme "
                f"'{self.data.label.scheme.value}' defines {self.data.label.num_classes} classes; "
                "omit model.num_classes and let it be derived",
            )

        # Every positive class must exist in the label vocabulary, and they
        # cannot be the whole vocabulary - a "positive" set covering all classes
        # makes every binary-style rate identically 1.
        class_names = self.data.label.resolved_class_names
        unknown_positives = [
            name for name in self.fairness.positive_classes if name not in class_names
        ]
        _require(
            not unknown_positives,
            "fairness.positive_classes",
            f"{unknown_positives} are not among the configured classes {list(class_names)}; "
            f"under label scheme '{self.data.label.scheme.value}' the positive set must be "
            "named explicitly",
        )
        _require(
            len(self.fairness.positive_classes) < len(class_names),
            "fairness.positive_classes",
            f"cannot contain every one of the {len(class_names)} configured classes; "
            "at least one class must remain negative",
        )

        # A reference group, when named, must exist in the group vocabulary.
        group_names = self.data.sensitive_attribute.group_names
        if self.fairness.reference_group is not None:
            _require(
                self.fairness.reference_group in group_names,
                "fairness.reference_group",
                f"{self.fairness.reference_group!r} is not one of the configured groups "
                f"{list(group_names)}",
            )

        # Group-conditional mitigation needs at least two groups to compare.
        if self.fairness.mitigation.requires_group_labels_at_train_time:
            _require(
                len(group_names) >= 2,
                "data.sensitive_attribute",
                f"mitigation method '{self.fairness.mitigation.method.value}' needs at least 2 "
                f"skin-tone groups, found {len(group_names)}",
            )

        # Group-balanced sampling and loss re-weighting both correct the same
        # imbalance; applying both double-corrects it.
        double_correction = (
            self.fairness.mitigation.method is MitigationMethod.REWEIGHT
            and self.data.sampler.name
            in (SamplerName.GROUP_BALANCED, SamplerName.CLASS_GROUP_BALANCED)
        )
        _require(
            not double_correction,
            "fairness.mitigation.method",
            "'reweight' combined with a group-balanced sampler applies the same correction twice; "
            "use mitigation 'resample' with a group-balanced sampler, or 'reweight' with "
            "data.sampler.name='random'",
        )

        # Manual class weights must have one entry per class.
        if self.loss.manual_class_weights is not None:
            _require(
                len(self.loss.manual_class_weights) == self.data.label.num_classes,
                "loss.manual_class_weights",
                f"has {len(self.loss.manual_class_weights)} entries but there are "
                f"{self.data.label.num_classes} classes",
            )
        if self.loss.focal_alpha is not None:
            _require(
                len(self.loss.focal_alpha) == self.data.label.num_classes,
                "loss.focal_alpha",
                f"has {len(self.loss.focal_alpha)} entries but there are "
                f"{self.data.label.num_classes} classes",
            )

        # Scheduler milestones must fall inside the training horizon.
        if self.scheduler.name is SchedulerName.MULTISTEP:
            beyond = [m for m in self.scheduler.milestones if m > self.training.epochs]
            _require(
                not beyond,
                "scheduler.milestones",
                f"contains epoch(s) {beyond} beyond training.epochs={self.training.epochs}",
            )
        _require(
            self.scheduler.warmup_epochs < self.training.epochs,
            "scheduler.warmup_epochs",
            f"({self.scheduler.warmup_epochs}) must be shorter than training.epochs "
            f"({self.training.epochs})",
        )

        # Checkpoint selection must be possible before early stopping fires.
        if self.training.early_stopping.enabled:
            _require(
                self.training.early_stopping.patience * self.training.validate_every_n_epochs
                <= self.training.epochs,
                "training.early_stopping.patience",
                f"({self.training.early_stopping.patience} validation rounds) exceeds the "
                f"training horizon of {self.training.epochs} epochs at a validation cadence of "
                f"{self.training.validate_every_n_epochs}, so early stopping can never trigger",
            )

        # An external evaluation request needs external datasets configured.
        if self.training.evaluate_external_at_end:
            _require(
                bool(self.evaluation.external_datasets),
                "evaluation.external_datasets",
                "must not be empty when training.evaluate_external_at_end is true",
            )

        # Calibration must not be fitted on a split that is not produced.
        if self.evaluation.calibration.method is not CalibrationMethod.NONE:
            _require(
                self.data.split.val_fraction > 0.0,
                "data.split.val_fraction",
                "must be > 0 when post-hoc calibration is enabled, since the calibrator is fitted "
                "on the validation split",
            )

    # -- Derived accessors --------------------------------------------------

    @property
    def num_classes(self) -> int:
        """Return the number of diagnostic classes for this experiment.

        Returns:
            The class count derived from the label scheme.
        """
        return self.data.label.num_classes

    @property
    def num_groups(self) -> int:
        """Return the number of skin-tone groups for this experiment.

        Returns:
            The group count derived from the sensitive attribute.
        """
        return self.data.sensitive_attribute.num_groups

    @property
    def class_names(self) -> Tuple[str, ...]:
        """Return the ordered diagnostic class vocabulary.

        Returns:
            Class names in the order defining their integer encoding.
        """
        return self.data.label.resolved_class_names

    @property
    def group_names(self) -> Tuple[str, ...]:
        """Return the ordered skin-tone group vocabulary.

        Returns:
            Group names in the order defining their integer encoding.
        """
        return self.data.sensitive_attribute.group_names

    @property
    def positive_class_indices(self) -> Tuple[int, ...]:
        """Return the integer targets treated as positive by fairness metrics.

        Returns:
            Indices into :attr:`class_names`, in vocabulary order, for every
            class named in ``fairness.positive_classes``.
        """
        index_of = self.data.label.class_to_index
        return tuple(sorted(index_of[name] for name in self.fairness.positive_classes))

    @property
    def effective_batch_size(self) -> int:
        """Return the batch size seen by a single optimizer step.

        Returns:
            ``loader.batch_size * training.grad_accum_steps``.
        """
        return self.data.loader.batch_size * self.training.grad_accum_steps
