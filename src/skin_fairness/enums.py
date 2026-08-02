"""Enumerations shared across configuration, data, training and evaluation.

Using string-valued enumerations rather than free-form strings gives three
concrete benefits for a research codebase:

1. YAML values are validated the moment a configuration is loaded, so a typo
   such as ``scheduler.name: cosinne`` fails immediately with the list of legal
   values rather than silently falling through to a default.
2. ``mypy`` can exhaustively check dispatch tables keyed on these enums.
3. Because every member subclasses :class:`str`, an enum can be logged,
   serialised to JSON, or used as a dictionary key without conversion.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, List, TypeVar

__all__ = [
    "StrEnum",
    "LabelScheme",
    "SkinToneGranularity",
    "SplitName",
    "SplitStrategy",
    "ResizeMode",
    "SamplerName",
    "OptimizerName",
    "SchedulerName",
    "ScheduleInterval",
    "LossName",
    "ClassWeighting",
    "AmpDtype",
    "MonitorMode",
    "ResumeMode",
    "MitigationMethod",
    "FairnessMetric",
    "CalibrationMethod",
    "ThresholdStrategy",
    "WandbMode",
    "LogLevel",
    "ImageHashMethod",
    "DuplicateAction",
    "ReportFormat",
    "IssueSeverity",
    "ChecksumMode",
]

_E = TypeVar("_E", bound="StrEnum")


class StrEnum(str, Enum):
    """String enumeration with case-insensitive, hyphen-tolerant parsing.

    ``Enum`` subclasses in the standard library only accept an exact value
    match.  Configuration files written by humans mix ``"group_dro"``,
    ``"group-dro"`` and ``"GroupDRO"``; :meth:`parse` accepts all three while
    still rejecting genuinely unknown values.
    """

    def __str__(self) -> str:
        """Return the raw string value.

        Returns:
            The member value, so that f-strings render ``cosine`` rather than
            ``SchedulerName.COSINE``.
        """
        return str(self.value)

    @classmethod
    def values(cls) -> List[str]:
        """Return every legal value, in declaration order.

        Returns:
            The list of string values accepted by :meth:`parse`.
        """
        return [member.value for member in cls]

    @classmethod
    def parse(cls: type[_E], value: Any) -> _E:
        """Coerce ``value`` into a member of this enumeration.

        Args:
            value: An existing member, or a string to normalise and match.
                Matching ignores case, surrounding whitespace, and the
                difference between ``-`` and ``_``.

        Returns:
            The matching enumeration member.

        Raises:
            ValueError: If ``value`` is not a string or does not name a member.
        """
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError(
                f"expected one of {cls.values()} for {cls.__name__}, got {type(value).__name__}"
            )
        normalised = value.strip().lower().replace("-", "_")
        for member in cls:
            if member.value.lower().replace("-", "_") == normalised:
                return member
        raise ValueError(f"{value!r} is not a valid {cls.__name__}; expected one of {cls.values()}")


class LabelScheme(StrEnum):
    """Diagnostic label granularity used as the classification target.

    Attributes:
        THREE_CLASS: Benign / malignant / non-neoplastic. Primary task.
        NINE_CLASS: Nine-partition dermatological grouping. Secondary task.
    """

    THREE_CLASS = "three_class"
    NINE_CLASS = "nine_class"


class SkinToneGranularity(StrEnum):
    """Granularity at which the Fitzpatrick skin type is treated as a group.

    Attributes:
        SIX: Six groups, one per Fitzpatrick type I-VI.
        BINNED: Three groups - light (I-II), medium (III-IV), dark (V-VI).
            This is the project default for fairness evaluation because the
            per-group sample sizes support tighter confidence intervals.
    """

    SIX = "six"
    BINNED = "binned"


class SplitName(StrEnum):
    """Canonical dataset partition names."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class SplitStrategy(StrEnum):
    """Strategy used to partition a dataset into train/val/test.

    Attributes:
        RANDOM: Uniform random assignment.
        STRATIFIED: Random assignment stratified by the configured columns.
        STRATIFIED_GROUP: Stratified assignment that additionally keeps all
            rows sharing a grouping key (patient or lesion identifier) inside a
            single split, preventing near-duplicate leakage.
        PREDEFINED: Read a previously serialised split from disk, which is how
            published results are reproduced exactly.
    """

    RANDOM = "random"
    STRATIFIED = "stratified"
    STRATIFIED_GROUP = "stratified_group"
    PREDEFINED = "predefined"


class ResizeMode(StrEnum):
    """How a source image is brought to the network input resolution."""

    RESIZE = "resize"
    RESIZE_CROP = "resize_crop"
    RANDOM_RESIZED_CROP = "random_resized_crop"
    CENTER_CROP = "center_crop"


class SamplerName(StrEnum):
    """Training-set sampling strategy.

    Attributes:
        RANDOM: Standard shuffled sampling.
        WEIGHTED_CLASS: Inverse-frequency weighting over diagnostic classes.
        GROUP_BALANCED: Inverse-frequency weighting over skin-tone groups.
        CLASS_GROUP_BALANCED: Inverse-frequency weighting over the joint
            (class, skin-tone group) cell, which is the sampling counterpart of
            the fairness objectives implemented in Milestone 6.
    """

    RANDOM = "random"
    WEIGHTED_CLASS = "weighted_class"
    GROUP_BALANCED = "group_balanced"
    CLASS_GROUP_BALANCED = "class_group_balanced"


class OptimizerName(StrEnum):
    """Supported optimizers."""

    SGD = "sgd"
    ADAM = "adam"
    ADAMW = "adamw"
    RMSPROP = "rmsprop"


class SchedulerName(StrEnum):
    """Supported learning-rate schedules."""

    CONSTANT = "constant"
    COSINE = "cosine"
    STEP = "step"
    MULTISTEP = "multistep"
    EXPONENTIAL = "exponential"
    PLATEAU = "plateau"
    ONECYCLE = "onecycle"


class ScheduleInterval(StrEnum):
    """Whether a scheduler advances once per epoch or once per optimizer step."""

    EPOCH = "epoch"
    STEP = "step"


class LossName(StrEnum):
    """Supported classification objectives.

    Attributes:
        CROSS_ENTROPY: Standard (optionally label-smoothed) cross entropy.
        FOCAL: Focal loss, down-weighting easy examples.
        LDAM: Label-Distribution-Aware Margin loss for long-tailed targets.
        CLASS_BALANCED: Effective-number class-balanced re-weighting.
    """

    CROSS_ENTROPY = "cross_entropy"
    FOCAL = "focal"
    LDAM = "ldam"
    CLASS_BALANCED = "class_balanced"


class ClassWeighting(StrEnum):
    """How per-class loss weights are derived.

    Attributes:
        NONE: All classes weighted equally.
        INVERSE: Weight proportional to the inverse class frequency.
        INVERSE_SQRT: Weight proportional to the inverse square-root frequency.
        EFFECTIVE_NUMBER: Cui et al. effective-number weighting.
        MANUAL: Weights supplied explicitly in the configuration.
    """

    NONE = "none"
    INVERSE = "inverse"
    INVERSE_SQRT = "inverse_sqrt"
    EFFECTIVE_NUMBER = "effective_number"
    MANUAL = "manual"


class AmpDtype(StrEnum):
    """Reduced-precision dtype used by automatic mixed precision."""

    FLOAT16 = "float16"
    BFLOAT16 = "bfloat16"


class MonitorMode(StrEnum):
    """Direction of improvement for a monitored metric."""

    MIN = "min"
    MAX = "max"


class ResumeMode(StrEnum):
    """How training decides which checkpoint to resume from.

    Attributes:
        NONE: Always start from scratch.
        AUTO: Resume from ``last.ckpt`` in the run directory when present, and
            start from scratch otherwise. This is the setting that survives a
            Colab runtime disconnect without manual intervention.
        PATH: Resume from an explicitly configured checkpoint path.
    """

    NONE = "none"
    AUTO = "auto"
    PATH = "path"


class MitigationMethod(StrEnum):
    """Bias-mitigation strategy applied during training.

    Attributes:
        NONE: Empirical risk minimisation baseline.
        REWEIGHT: Static per-sample loss weights derived from group frequency.
        RESAMPLE: Group-balanced sampling instead of loss re-weighting.
        GROUP_DRO: Distributionally robust optimisation over skin-tone groups.
        ADVERSARIAL: Gradient-reversal adversary predicting the skin-tone group
            from the shared representation.
        DOMAIN_INDEPENDENT: One classification head per skin-tone group with a
            shared backbone.
        FAIR_MIXUP: Mixup applied across skin-tone groups as a path regulariser.
    """

    NONE = "none"
    REWEIGHT = "reweight"
    RESAMPLE = "resample"
    GROUP_DRO = "group_dro"
    ADVERSARIAL = "adversarial"
    DOMAIN_INDEPENDENT = "domain_independent"
    FAIR_MIXUP = "fair_mixup"


class FairnessMetric(StrEnum):
    """Group-fairness measurements reported by the evaluation module.

    Attributes:
        ACCURACY_GAP: Max-min accuracy difference across skin-tone groups.
        WORST_GROUP_ACCURACY: Accuracy of the worst-performing group.
        DEMOGRAPHIC_PARITY_DIFFERENCE: Max-min positive-prediction rate.
        EQUALIZED_ODDS_DIFFERENCE: Max over TPR and FPR max-min gaps.
        EQUAL_OPPORTUNITY_DIFFERENCE: Max-min true-positive-rate gap.
        TPR_GAP: True-positive-rate max-min gap.
        FPR_GAP: False-positive-rate max-min gap.
        AUC_GAP: Max-min ROC-AUC gap.
        F1_GAP: Max-min macro-F1 gap.
        CALIBRATION_GAP: Max-min expected-calibration-error gap.
        PREDICTIVE_PARITY_DIFFERENCE: Max-min precision gap.
        MCC_GAP: Max-min Matthews-correlation gap.
        ABROCA: Absolute Between-ROC Area (Gardner et al., 2019) - the area
            between a reference group's ROC curve and another group's. Unlike a
            gap between two scalar summaries, it is threshold-independent and
            non-zero even when two groups share the same AUC but rank cases
            differently, which is exactly the failure a single AUC gap hides.
    """

    ACCURACY_GAP = "accuracy_gap"
    WORST_GROUP_ACCURACY = "worst_group_accuracy"
    DEMOGRAPHIC_PARITY_DIFFERENCE = "demographic_parity_difference"
    EQUALIZED_ODDS_DIFFERENCE = "equalized_odds_difference"
    EQUAL_OPPORTUNITY_DIFFERENCE = "equal_opportunity_difference"
    TPR_GAP = "tpr_gap"
    FPR_GAP = "fpr_gap"
    AUC_GAP = "auc_gap"
    F1_GAP = "f1_gap"
    CALIBRATION_GAP = "calibration_gap"
    PREDICTIVE_PARITY_DIFFERENCE = "predictive_parity_difference"
    MCC_GAP = "mcc_gap"
    ABROCA = "abroca"


class CalibrationMethod(StrEnum):
    """Post-hoc probability calibration strategy.

    Attributes:
        NONE: Use raw softmax outputs.
        TEMPERATURE: A single temperature fitted on the validation split.
        GROUP_TEMPERATURE: One temperature per skin-tone group, which corrects
            the systematic over-confidence observed on under-represented tones.
        VECTOR_SCALING: Per-class affine rescaling of the logits.
    """

    NONE = "none"
    TEMPERATURE = "temperature"
    GROUP_TEMPERATURE = "group_temperature"
    VECTOR_SCALING = "vector_scaling"


class ThresholdStrategy(StrEnum):
    """How decision thresholds are chosen at evaluation time.

    Attributes:
        ARGMAX: Plain arg-max over class probabilities.
        GLOBAL: One tuned threshold shared by every group.
        PER_GROUP: One threshold per skin-tone group, tuned on validation data
            to equalise a chosen fairness criterion.
    """

    ARGMAX = "argmax"
    GLOBAL = "global"
    PER_GROUP = "per_group"


class WandbMode(StrEnum):
    """Weights & Biases run mode."""

    ONLINE = "online"
    OFFLINE = "offline"
    DISABLED = "disabled"


class ImageHashMethod(StrEnum):
    """Algorithm used to fingerprint an image for duplicate detection.

    Attributes:
        MD5: Cryptographic digest of the raw file bytes. Detects byte-identical
            files only, and cannot tolerate re-encoding or resizing.
        AHASH: Average hash. Cheapest perceptual hash; sensitive to global
            brightness shifts, which clinical photographs have in abundance.
        DHASH: Difference hash over horizontal gradients. Robust to brightness
            and mild scaling.
        PHASH: Perceptual hash from the low-frequency DCT coefficients. The most
            robust of the three to resizing, compression and mild colour
            adjustment, and the default for dermatology corpora where the same
            lesion is often republished at a different resolution.
    """

    MD5 = "md5"
    AHASH = "ahash"
    DHASH = "dhash"
    PHASH = "phash"

    @property
    def is_perceptual(self) -> bool:
        """Report whether this method tolerates non-identical bytes.

        Returns:
            ``False`` only for :attr:`MD5`, which requires an exact byte match.
        """
        return self is not ImageHashMethod.MD5


class DuplicateAction(StrEnum):
    """What to do with a detected group of duplicate images.

    Attributes:
        REPORT_ONLY: Record the duplicates but keep every row. Use when the
            duplicates must be inspected before any data is discarded.
        KEEP_FIRST: Keep one representative per duplicate cluster and drop the
            rest. This is the default, because leaving near-duplicates in place
            lets the same lesion appear in two splits and inflates validation
            accuracy.
        DROP_ALL: Drop every member of a duplicate cluster. The most
            conservative option: it also removes the representative, which is
            appropriate when a duplicate signals an unresolved provenance
            problem rather than a benign re-upload.
    """

    REPORT_ONLY = "report_only"
    KEEP_FIRST = "keep_first"
    DROP_ALL = "drop_all"


class ReportFormat(StrEnum):
    """Serialisation format for a dataset report.

    Attributes:
        CSV: One table per file, for spreadsheet inspection and plotting.
        JSON: Complete nested structure, for programmatic consumption.
        MARKDOWN: Human-readable summary, suitable for pasting into a thesis
            appendix or a pull request.
    """

    CSV = "csv"
    JSON = "json"
    MARKDOWN = "markdown"


class ChecksumMode(StrEnum):
    """How the dataset-level SHA256 checksum is computed.

    Attributes:
        FULL: Digest the bytes of every image. The only mode that actually
            detects a silently modified or re-encoded image, and therefore the
            default: a provenance record that cannot detect content change does
            not establish provenance. Per-file digests are cached against size
            and modification time, so repeated runs are cheap.
        FAST: Digest each image's relative path, byte size and modification
            time instead of its contents. Detects additions, removals and
            resizes, but not an in-place edit that preserves both. Appropriate
            only for a very large corpus on slow storage.
        NONE: Skip the dataset checksum. The metadata checksum is still
            recorded. Reproducibility claims are correspondingly weaker and the
            report says so.
    """

    FULL = "full"
    FAST = "fast"
    NONE = "none"


class IssueSeverity(StrEnum):
    """Severity of a dataset validation finding.

    Attributes:
        WARNING: Recorded in the report; execution continues.
        ERROR: Recorded in the report and aborts the run. Whether a given check
            produces a warning or an error is controlled by
            :class:`~skin_fairness.config.schema.ValidationConfig`, so a project
            can decide for itself which data-quality problems are fatal.
    """

    WARNING = "warning"
    ERROR = "error"


class LogLevel(StrEnum):
    """Python logging levels expressible in YAML."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

    @property
    def numeric(self) -> int:
        """Return the corresponding :mod:`logging` integer level.

        Returns:
            The integer level accepted by :meth:`logging.Logger.setLevel`.
        """
        import logging

        return int(getattr(logging, self.value))
