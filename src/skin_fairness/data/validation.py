"""Data-quality validation, run before a single batch is loaded.

The checks here exist because of a specific failure mode: a fairness study can
report a confident, precise, *wrong* disparity if its metadata is quietly
broken.  A duplicated image identifier silently overwrites a skin-tone label; a
class present in only one split makes a per-group recall undefined; an unmapped
diagnosis shrinks the dark-skin cell far more than the light-skin one.  None of
these produce an exception at training time - they produce a plausible number.

Every finding is therefore recorded with a count and worked examples, and
:class:`ValidationConfig` decides which findings are fatal.  Nothing is dropped
without being counted first.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from skin_fairness.config.schema import (
    LabelConfig,
    SensitiveAttributeConfig,
    ValidationConfig,
)
from skin_fairness.data.columns import (
    GROUP,
    GROUP_NAME,
    IMAGE_ID,
    IMAGE_PATH,
    LABEL,
    LABEL_NAME,
    RAW_LABEL,
    RAW_SKIN_TONE,
    SPLIT,
)
from skin_fairness.data.imageio import verify_image
from skin_fairness.enums import IssueSeverity, SplitName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = [
    "DatasetValidationError",
    "ValidationIssue",
    "ValidationReport",
    "DatasetValidator",
]

_LOGGER = get_logger(__name__)

#: Split whose coverage gaps are always fatal - a class or skin-tone group the
#: model never sees during training cannot be learned at all.
SPLIT_TRAIN = SplitName.TRAIN.value


class DatasetValidationError(SkinFairnessError):
    """Raised when validation finds a problem configured to be fatal."""


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding.

    Attributes:
        code: Stable machine-readable identifier, for example
            ``duplicate_image_ids``. Reports key on this, so a downstream script
            can react to a specific finding without parsing prose.
        severity: Whether the finding aborts the run.
        message: Human-readable explanation, including what to do about it.
        count: Number of affected rows, or of affected categories where a row
            count is not meaningful.
        examples: A bounded sample of offending identifiers or values.
        details: Additional structured data, such as per-class counts.
    """

    code: str
    severity: IssueSeverity
    message: str
    count: int = 0
    examples: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_error(self) -> bool:
        """Report whether this finding aborts the run.

        Returns:
            ``True`` for :attr:`~skin_fairness.enums.IssueSeverity.ERROR`.
        """
        return self.severity is IssueSeverity.ERROR

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the finding for a JSON report.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "count": self.count,
            "examples": list(self.examples),
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class ValidationReport:
    """Complete outcome of validating one dataset.

    Attributes:
        dataset: Registry name of the corpus.
        total_rows: Rows examined.
        usable_rows: Rows with both a mapped class and a mapped skin-tone group.
        issues: Every finding, in the order the checks ran.
    """

    dataset: str
    total_rows: int
    usable_rows: int
    issues: List[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> List[ValidationIssue]:
        """List the fatal findings.

        Returns:
            Findings whose severity is ``error``.
        """
        return [issue for issue in self.issues if issue.is_error]

    @property
    def warnings(self) -> List[ValidationIssue]:
        """List the non-fatal findings.

        Returns:
            Findings whose severity is ``warning``.
        """
        return [issue for issue in self.issues if not issue.is_error]

    @property
    def is_ok(self) -> bool:
        """Report whether validation passed.

        Returns:
            ``True`` when no fatal finding was recorded. Warnings do not affect
            this.
        """
        return not self.errors

    def raise_for_errors(self) -> None:
        """Abort when any fatal finding was recorded.

        Raises:
            DatasetValidationError: If :attr:`errors` is non-empty. The message
                lists every error with its count and examples, so one run
                surfaces all the problems rather than one per attempt.
        """
        if not self.errors:
            return
        lines = [
            f"dataset {self.dataset!r} failed validation with "
            f"{len(self.errors)} error(s) and {len(self.warnings)} warning(s):"
        ]
        for issue in self.errors:
            lines.append(f"  [{issue.code}] {issue.message}")
            if issue.examples:
                lines.append(f"      examples: {issue.examples}")
        lines.append(
            "Fix the dataset or metadata, or relax the corresponding flag under "
            "data.validation if the finding is acceptable for this experiment."
        )
        raise DatasetValidationError("\n".join(lines))

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the report for JSON output.

        Returns:
            A JSON-serialisable summary.
        """
        return {
            "dataset": self.dataset,
            "total_rows": self.total_rows,
            "usable_rows": self.usable_rows,
            "passed": self.is_ok,
            "num_errors": len(self.errors),
            "num_warnings": len(self.warnings),
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def to_frame(self) -> pd.DataFrame:
        """Render the findings as a table for CSV export.

        Returns:
            One row per finding. Empty with the correct columns when validation
            found nothing.
        """
        columns = ["code", "severity", "count", "message", "examples"]
        if not self.issues:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame.from_records(
            [
                {
                    "code": issue.code,
                    "severity": issue.severity.value,
                    "count": issue.count,
                    "message": issue.message,
                    "examples": "; ".join(issue.examples),
                }
                for issue in self.issues
            ],
            columns=columns,
        )


class DatasetValidator:
    """Runs every data-quality check against a canonical metadata table.

    Example:
        >>> validator = DatasetValidator(              # doctest: +SKIP
        ...     config.data.validation, config.data.label, config.data.sensitive_attribute
        ... )
        >>> report = validator.validate(frame, dataset="fitzpatrick17k")
        >>> report.raise_for_errors()                  # doctest: +SKIP
    """

    def __init__(
        self,
        config: ValidationConfig,
        label_config: LabelConfig,
        sensitive_config: SensitiveAttributeConfig,
        *,
        verify_images_exist: bool = True,
    ) -> None:
        """Configure the validator.

        Args:
            config: Which checks run and which are fatal.
            label_config: Class vocabulary, used to name invalid classes.
            sensitive_config: Skin-tone vocabulary and unknown sentinel.
            verify_images_exist: Whether to stat every referenced image file.
                Comes from ``data.verify_images_exist``.
        """
        self.config = config
        self.label_config = label_config
        self.sensitive_config = sensitive_config
        self.verify_images_exist = verify_images_exist

    # -- Entry point --------------------------------------------------------

    def validate(
        self,
        frame: pd.DataFrame,
        dataset: str = "",
        *,
        known_unhashable: Optional[Dict[int, str]] = None,
        known_readable: Optional[Set[int]] = None,
    ) -> ValidationReport:
        """Run every check and collect the findings.

        Args:
            frame: The canonical metadata table.
            dataset: Registry name of the corpus, recorded in the report.
            known_unhashable: Row index mapped to a failure reason, supplied by
                duplicate detection. Images that failed to hash have already been
                proven undecodable, so passing them here lets the corrupted-image
                check reuse that work instead of decoding the corpus twice.
            known_readable: Rows that duplicate detection decoded successfully.
                Because hashing and validation now share one decoder, these are
                already proven loadable and are skipped, which halves the I/O of
                a full-verification run on a 17k-image corpus.

        Returns:
            The validation report. Nothing is raised here; call
            :meth:`ValidationReport.raise_for_errors` to abort.
        """
        issues: List[ValidationIssue] = []

        if frame.empty:
            issues.append(
                ValidationIssue(
                    code="empty_dataset",
                    severity=IssueSeverity.ERROR,
                    message="the dataset contains no rows after harmonisation",
                )
            )
            return ValidationReport(dataset=dataset, total_rows=0, usable_rows=0, issues=issues)

        issues.extend(self._check_duplicate_ids(frame))
        issues.extend(self._check_labels(frame))
        issues.extend(self._check_skin_tones(frame))
        issues.extend(self._check_images(frame, known_unhashable or {}, known_readable or set()))

        usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)]
        issues.extend(self._check_support(usable))

        report = ValidationReport(
            dataset=dataset,
            total_rows=len(frame),
            usable_rows=len(usable),
            issues=issues,
        )
        self._log(report)
        return report

    # -- Individual checks --------------------------------------------------

    def _examples(self, values: Sequence[Any]) -> List[str]:
        """Truncate a list of offending values for inclusion in a finding.

        Args:
            values: The offending values.

        Returns:
            At most ``config.max_report_examples`` values rendered as strings.
        """
        return [str(value) for value in list(values)[: self.config.max_report_examples]]

    def _check_duplicate_ids(self, frame: pd.DataFrame) -> List[ValidationIssue]:
        """Check that the image identifier is unique.

        Args:
            frame: The canonical table.

        Returns:
            One finding when identifiers repeat, otherwise an empty list.
        """
        duplicated = frame[IMAGE_ID].duplicated(keep=False)
        if not bool(duplicated.any()):
            return []
        offending = sorted(frame.loc[duplicated, IMAGE_ID].unique().tolist())
        return [
            ValidationIssue(
                code="duplicate_image_ids",
                severity=(
                    IssueSeverity.ERROR
                    if self.config.fail_on_duplicate_image_ids
                    else IssueSeverity.WARNING
                ),
                message=(
                    f"{int(duplicated.sum())} row(s) share {len(offending)} repeated image "
                    "identifier(s). Two metadata rows point at one image file, so their labels "
                    "and skin tones contradict each other and one silently wins. De-duplicate "
                    "the metadata, or point data.dataset.image_column at a genuinely unique "
                    "column."
                ),
                count=int(duplicated.sum()),
                examples=self._examples(offending),
            )
        ]

    def _check_labels(self, frame: pd.DataFrame) -> List[ValidationIssue]:
        """Check for missing and unmappable diagnoses.

        Args:
            frame: The canonical table.

        Returns:
            Findings for blank labels and for diagnoses outside the configured
            class vocabulary.
        """
        issues: List[ValidationIssue] = []

        blank = frame[RAW_LABEL].isna()
        if bool(blank.any()):
            issues.append(
                ValidationIssue(
                    code="empty_labels",
                    severity=(
                        IssueSeverity.ERROR
                        if self.config.fail_on_empty_labels
                        else IssueSeverity.WARNING
                    ),
                    message=(
                        f"{int(blank.sum())} row(s) have no diagnosis in column "
                        f"{self.label_config.resolved_label_column!r}."
                    ),
                    count=int(blank.sum()),
                    examples=self._examples(frame.loc[blank, IMAGE_ID].tolist()),
                )
            )

        unmapped = (frame[LABEL] < 0) & frame[RAW_LABEL].notna()
        if bool(unmapped.any()):
            counts = frame.loc[unmapped, RAW_LABEL].astype(str).value_counts()
            issues.append(
                ValidationIssue(
                    code="unknown_labels",
                    severity=(
                        IssueSeverity.ERROR
                        if self.config.fail_on_unknown_labels
                        else IssueSeverity.WARNING
                    ),
                    message=(
                        f"{int(unmapped.sum())} row(s) carry a diagnosis that maps to none of the "
                        f"configured classes {list(self.label_config.resolved_class_names)}. "
                        f"{len(counts)} distinct raw value(s) are affected. Extend "
                        "data.dataset.label_mapping to cover them, or accept the reduced sample "
                        "size - these rows are dropped, never guessed."
                    ),
                    count=int(unmapped.sum()),
                    examples=self._examples(counts.index.tolist()),
                    details={str(k): int(v) for k, v in list(counts.items())[:50]},
                )
            )

        mapped_names = {str(name) for name in frame[LABEL_NAME].dropna().unique()}
        invalid = sorted(mapped_names - set(self.label_config.resolved_class_names))
        if invalid:
            issues.append(
                ValidationIssue(
                    code="invalid_class_names",
                    severity=IssueSeverity.ERROR,
                    message=(
                        f"class name(s) {invalid} appear in the harmonised table but are not in "
                        f"the configured vocabulary {list(self.label_config.resolved_class_names)}. "
                        "This is an internal inconsistency in the dataset source."
                    ),
                    count=len(invalid),
                    examples=self._examples(invalid),
                )
            )

        return issues

    def _check_skin_tones(self, frame: pd.DataFrame) -> List[ValidationIssue]:
        """Check for missing and unrecognised skin-tone values.

        Args:
            frame: The canonical table.

        Returns:
            Findings for rows whose Fitzpatrick type could not be determined,
            and for group names outside the configured vocabulary.
        """
        issues: List[ValidationIssue] = []

        unknown = frame[GROUP] < 0
        if bool(unknown.any()):
            counts = frame.loc[unknown, RAW_SKIN_TONE].astype(str).value_counts()
            issues.append(
                ValidationIssue(
                    code="unknown_skin_tone",
                    severity=(
                        IssueSeverity.ERROR
                        if self.config.fail_on_unknown_skin_tone
                        else IssueSeverity.WARNING
                    ),
                    message=(
                        f"{int(unknown.sum())} row(s) have no usable Fitzpatrick type in column "
                        f"{self.sensitive_config.column!r}. They are excluded from every "
                        "group-conditional metric, so the effective sample size of the fairness "
                        "analysis is smaller than the dataset size - state this when reporting."
                    ),
                    count=int(unknown.sum()),
                    examples=self._examples(counts.index.tolist()),
                    details={str(k): int(v) for k, v in list(counts.items())[:50]},
                )
            )

        mapped_groups = {str(name) for name in frame[GROUP_NAME].dropna().unique()}
        invalid = sorted(mapped_groups - set(self.sensitive_config.group_names))
        if invalid:
            issues.append(
                ValidationIssue(
                    code="invalid_group_names",
                    severity=IssueSeverity.ERROR,
                    message=(
                        f"skin-tone group name(s) {invalid} are not in the configured vocabulary "
                        f"{list(self.sensitive_config.group_names)}."
                    ),
                    count=len(invalid),
                    examples=self._examples(invalid),
                )
            )

        return issues

    def _check_images(
        self,
        frame: pd.DataFrame,
        known_unhashable: Dict[int, str],
        known_readable: Set[int],
    ) -> List[ValidationIssue]:
        """Check that image files exist and can be decoded.

        Args:
            frame: The canonical table.
            known_unhashable: Rows already proven undecodable by hashing.

        Returns:
            Findings for absent files and for files that fail to decode, each
            compared against its own tolerance fraction.

        Note:
            The two categories are kept strictly disjoint. Hashing reports a
            missing file as a failure just as it reports a truncated one, so a
            row whose file is simply absent is reclassified as missing before the
            corruption census is taken. Counting it twice would make the two
            tolerances interact and would report an incomplete download as data
            corruption - a different problem with a different remedy.
        """
        issues: List[ValidationIssue] = []
        total = len(frame)
        paths = [Path(str(value)) for value in frame[IMAGE_PATH].tolist()]

        missing: set[int] = set()
        if self.verify_images_exist:
            missing.update(self._scan(paths, self._is_absent))

        # A row that could not be hashed because its file is absent belongs to
        # the missing census, not the corrupted one - even when the full
        # existence scan was skipped.
        candidates_for_reclassification = [
            position for position in known_unhashable if position not in missing
        ]
        for position in candidates_for_reclassification:
            if 0 <= position < total and self._is_absent(paths[position]):
                missing.add(position)

        if missing:
            fraction = len(missing) / total
            issues.append(
                ValidationIssue(
                    code="missing_images",
                    severity=(
                        IssueSeverity.ERROR
                        if fraction > self.config.max_missing_image_fraction
                        else IssueSeverity.WARNING
                    ),
                    message=(
                        f"{len(missing)} of {total} image file(s) ({fraction:.2%}) referenced by "
                        f"the metadata do not exist. The configured tolerance is "
                        f"{self.config.max_missing_image_fraction:.2%} "
                        "(data.validation.max_missing_image_fraction). Check that the download "
                        "completed and that data.dataset.image_extension matches the files on "
                        "disk."
                    ),
                    count=len(missing),
                    examples=self._examples([str(paths[position]) for position in sorted(missing)]),
                )
            )

        corrupted: Dict[int, str] = {
            position: reason
            for position, reason in known_unhashable.items()
            if position not in missing and 0 <= position < total
        }
        if self.config.verify_images_decodable:
            skip = missing | set(corrupted) | known_readable
            candidates = [position for position in range(total) if position not in skip]
            if known_readable:
                _LOGGER.debug(
                    "Skipping %d image(s) already decoded during fingerprinting; "
                    "verifying the remaining %d",
                    len(known_readable),
                    len(candidates),
                )
            for position, reason in self._decode_scan(paths, candidates):
                corrupted[position] = reason

        if corrupted:
            fraction = len(corrupted) / total
            issues.append(
                ValidationIssue(
                    code="corrupted_images",
                    severity=(
                        IssueSeverity.ERROR
                        if fraction > self.config.max_corrupted_image_fraction
                        else IssueSeverity.WARNING
                    ),
                    message=(
                        f"{len(corrupted)} of {total} image file(s) ({fraction:.2%}) exist but "
                        f"could not be decoded. The configured tolerance is "
                        f"{self.config.max_corrupted_image_fraction:.2%} "
                        "(data.validation.max_corrupted_image_fraction). These rows would fail at "
                        "training time; remove or re-download them."
                    ),
                    count=len(corrupted),
                    examples=self._examples([reason for _, reason in sorted(corrupted.items())]),
                )
            )

        return issues

    def _scan(self, paths: Sequence[Path], predicate: Any) -> List[int]:
        """Apply a boolean predicate to every path, in parallel.

        Args:
            paths: Image paths.
            predicate: Callable returning ``True`` for an offending path.

        Returns:
            Sorted positions where the predicate held.
        """
        workers = self.config.decode_workers
        if workers and workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                flags = list(pool.map(predicate, paths))
        else:
            flags = [predicate(path) for path in paths]
        return [position for position, flag in enumerate(flags) if flag]

    @staticmethod
    def _is_absent(path: Path) -> bool:
        """Report whether a path does not point at a readable file.

        Args:
            path: The path to test.

        Returns:
            ``True`` when the file is missing or is not a regular file.
        """
        try:
            return not path.is_file()
        except OSError:
            return True

    def _decode_scan(
        self, paths: Sequence[Path], candidates: Sequence[int]
    ) -> List[Tuple[int, str]]:
        """Attempt to decode a subset of images.

        Args:
            paths: All image paths.
            candidates: Positions to test.

        Returns:
            ``(position, reason)`` pairs for images that failed to decode.

        Note:
            Verification uses the same decoder the ``Dataset`` uses, so passing
            this check is a guarantee that the image loads during training - not
            merely that its header parses.
        """

        def _verify(position: int) -> Optional[Tuple[int, str]]:
            reason = verify_image(paths[position])
            return None if reason is None else (position, reason)

        workers = self.config.decode_workers
        if workers and workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(_verify, candidates))
        else:
            outcomes = [_verify(position) for position in candidates]
        return [item for item in outcomes if item is not None]

    def _check_support(self, usable: pd.DataFrame) -> List[ValidationIssue]:
        """Check that every class, group and joint cell has enough samples.

        Args:
            usable: Rows with both a mapped class and a mapped skin-tone group.

        Returns:
            Findings for under-supported classes, groups and (class, group)
            cells. Class and group shortfalls are fatal by default because they
            make a metric undefined; cell shortfalls are always warnings, because
            on Fitzpatrick17k several genuinely are sparse and that sparsity is
            part of the result rather than a defect.
        """
        issues: List[ValidationIssue] = []

        if usable.empty:
            return [
                ValidationIssue(
                    code="no_usable_rows",
                    severity=IssueSeverity.ERROR,
                    message=(
                        "no row has both a mapped diagnosis and a mapped skin-tone group. Check "
                        "data.dataset.label_mapping and data.sensitive_attribute.column."
                    ),
                )
            ]

        class_names = self.label_config.resolved_class_names
        counts = usable[LABEL].value_counts()
        thin_classes = {
            class_names[int(index)]: int(counts.get(index, 0))
            for index in range(len(class_names))
            if int(counts.get(index, 0)) < self.config.min_samples_per_class
        }
        if thin_classes:
            issues.append(
                ValidationIssue(
                    code="insufficient_class_support",
                    severity=IssueSeverity.ERROR,
                    message=(
                        f"class(es) {sorted(thin_classes)} have fewer than "
                        f"{self.config.min_samples_per_class} usable sample(s): {thin_classes}. "
                        "A class this rare cannot appear in both a training and an evaluation "
                        "split, so its metrics would be undefined."
                    ),
                    count=len(thin_classes),
                    examples=self._examples(sorted(thin_classes)),
                    details=thin_classes,
                )
            )

        group_names = self.sensitive_config.group_names
        group_counts = usable[GROUP].value_counts()
        thin_groups = {
            group_names[int(index)]: int(group_counts.get(index, 0))
            for index in range(len(group_names))
            if int(group_counts.get(index, 0)) < self.config.min_samples_per_group
        }
        if thin_groups:
            issues.append(
                ValidationIssue(
                    code="insufficient_group_support",
                    severity=IssueSeverity.ERROR,
                    message=(
                        f"skin-tone group(s) {sorted(thin_groups)} have fewer than "
                        f"{self.config.min_samples_per_group} usable sample(s): {thin_groups}. "
                        "Every group-conditional fairness metric would be undefined for them."
                    ),
                    count=len(thin_groups),
                    examples=self._examples(sorted(thin_groups)),
                    details=thin_groups,
                )
            )

        cells = usable.groupby([LABEL, GROUP]).size()
        sparse: Dict[str, int] = {}
        for label_index in range(len(class_names)):
            for group_index in range(len(group_names)):
                size = int(cells.get((label_index, group_index), 0))
                if size < max(self.config.min_samples_per_cell, 1):
                    sparse[f"{class_names[label_index]} | {group_names[group_index]}"] = size
        if sparse:
            issues.append(
                ValidationIssue(
                    code="low_support_cells",
                    severity=IssueSeverity.WARNING,
                    message=(
                        f"{len(sparse)} (class, skin-tone) cell(s) have fewer than "
                        f"{max(self.config.min_samples_per_cell, 1)} usable sample(s). "
                        "Per-cell metrics for these are unstable and must be reported with their "
                        "sample size, not as point estimates."
                    ),
                    count=len(sparse),
                    examples=self._examples(sorted(sparse)),
                    details=sparse,
                )
            )

        below_reliable = {
            f"{class_names[label_index]} | {group_names[group_index]}": int(
                cells.get((label_index, group_index), 0)
            )
            for label_index in range(len(class_names))
            for group_index in range(len(group_names))
            if 0
            < int(cells.get((label_index, group_index), 0))
            < self.sensitive_config.min_group_size
        }
        if below_reliable:
            issues.append(
                ValidationIssue(
                    code="cells_below_reliability_threshold",
                    severity=IssueSeverity.WARNING,
                    message=(
                        f"{len(below_reliable)} (class, skin-tone) cell(s) fall below the "
                        f"reliability threshold of {self.sensitive_config.min_group_size} "
                        "(data.sensitive_attribute.min_group_size). Their metrics are reported "
                        "with a low-support flag rather than treated as comparable."
                    ),
                    count=len(below_reliable),
                    examples=self._examples(sorted(below_reliable)),
                    details=below_reliable,
                )
            )

        return issues

    def validate_splits(self, frame: pd.DataFrame, dataset: str = "") -> ValidationReport:
        """Check that every split can actually support group-conditional metrics.

        This runs *after* splitting and asks a question the pre-split checks
        cannot: a (class, skin-tone) cell may hold 40 samples overall and still
        leave only two in the test split. Every per-group metric conditioned on
        that cell would then be computed from two images, and reported to three
        decimal places as though it meant something.

        Args:
            frame: The usable table, carrying a ``split`` column.
            dataset: Registry name of the corpus, recorded in the report.

        Returns:
            A report covering split occupancy. Findings are warnings rather than
            errors: sparse cells are a genuine property of Fitzpatrick17k, and
            the correct response is to report them alongside their sample size,
            not to refuse to run.
        """
        issues: List[ValidationIssue] = []
        if SPLIT not in frame.columns or frame.empty:
            return ValidationReport(
                dataset=dataset, total_rows=len(frame), usable_rows=len(frame), issues=issues
            )

        class_names = self.label_config.resolved_class_names
        group_names = self.sensitive_config.group_names
        splits = [str(value) for value in frame[SPLIT].dropna().unique()]

        empty_splits = [name for name in splits if int((frame[SPLIT] == name).sum()) == 0]
        if empty_splits:
            issues.append(
                ValidationIssue(
                    code="empty_split",
                    severity=IssueSeverity.ERROR,
                    message=f"split(s) {empty_splits} contain no rows",
                    count=len(empty_splits),
                    examples=empty_splits,
                )
            )

        missing_class: Dict[str, List[str]] = {}
        missing_group: Dict[str, List[str]] = {}
        thin_cells: Dict[str, int] = {}

        for name in sorted(splits):
            subset = frame[frame[SPLIT] == name]
            present_classes = set(subset[LABEL].unique().tolist())
            present_groups = set(subset[GROUP].unique().tolist())

            absent_classes = [
                class_names[index]
                for index in range(len(class_names))
                if index not in present_classes
            ]
            if absent_classes:
                missing_class[name] = absent_classes

            absent_groups = [
                group_names[index]
                for index in range(len(group_names))
                if index not in present_groups
            ]
            if absent_groups:
                missing_group[name] = absent_groups

            cells = subset.groupby([LABEL, GROUP]).size()
            for label_index in range(len(class_names)):
                for group_index in range(len(group_names)):
                    size = int(cells.get((label_index, group_index), 0))
                    if size < self.sensitive_config.min_group_size:
                        key = (
                            f"{name} | {class_names[label_index]} | " f"{group_names[group_index]}"
                        )
                        thin_cells[key] = size

        # Absence from the *training* split is always fatal - the model cannot
        # learn a class or group it never sees. Absence from an evaluation split
        # is fatal by default but can be relaxed for deliberately tiny debug
        # corpora, where no split can hold everything.
        training_gap = SPLIT_TRAIN in missing_class or SPLIT_TRAIN in missing_group
        coverage_severity = (
            IssueSeverity.ERROR
            if (self.config.fail_on_missing_split_coverage or training_gap)
            else IssueSeverity.WARNING
        )

        if missing_class:
            issues.append(
                ValidationIssue(
                    code="class_absent_from_split",
                    severity=(
                        coverage_severity
                        if SPLIT_TRAIN not in missing_class
                        else IssueSeverity.ERROR
                    ),
                    message=(
                        f"class(es) are entirely absent from {len(missing_class)} split(s): "
                        f"{missing_class}. A class missing from the training split cannot be "
                        "learned; a class missing from an evaluation split makes its recall "
                        "undefined."
                    ),
                    count=sum(len(values) for values in missing_class.values()),
                    examples=self._examples(sorted(missing_class)),
                    details={key: ", ".join(value) for key, value in missing_class.items()},
                )
            )

        if missing_group:
            issues.append(
                ValidationIssue(
                    code="group_absent_from_split",
                    severity=(
                        coverage_severity
                        if SPLIT_TRAIN not in missing_group
                        else IssueSeverity.ERROR
                    ),
                    message=(
                        f"skin-tone group(s) are entirely absent from {len(missing_group)} "
                        f"split(s): {missing_group}. Every fairness metric for those groups "
                        "would be undefined on the affected split."
                    ),
                    count=sum(len(values) for values in missing_group.values()),
                    examples=self._examples(sorted(missing_group)),
                    details={key: ", ".join(value) for key, value in missing_group.items()},
                )
            )

        if thin_cells:
            evaluation_cells = {
                key: size for key, size in thin_cells.items() if not key.startswith("train |")
            }
            issues.append(
                ValidationIssue(
                    code="split_cells_below_reliability_threshold",
                    severity=IssueSeverity.WARNING,
                    message=(
                        f"{len(thin_cells)} (split, class, skin-tone) cell(s) hold fewer than "
                        f"{self.sensitive_config.min_group_size} sample(s), of which "
                        f"{len(evaluation_cells)} are in an evaluation split. Metrics for these "
                        "must be reported with their sample size and a confidence interval, "
                        "never as bare point estimates."
                    ),
                    count=len(thin_cells),
                    examples=self._examples(
                        [f"{key} (n={size})" for key, size in sorted(evaluation_cells.items())]
                        or [f"{key} (n={size})" for key, size in sorted(thin_cells.items())]
                    ),
                    details=thin_cells,
                )
            )

        report = ValidationReport(
            dataset=dataset,
            total_rows=len(frame),
            usable_rows=len(frame),
            issues=issues,
        )
        self._log(report)
        return report

    @staticmethod
    def _log(report: ValidationReport) -> None:
        """Write the validation outcome to the run log.

        Args:
            report: The completed report.
        """
        _LOGGER.info(
            "Validated %s: %d row(s), %d usable, %d error(s), %d warning(s)",
            report.dataset or "dataset",
            report.total_rows,
            report.usable_rows,
            len(report.errors),
            len(report.warnings),
        )
        for issue in report.issues:
            log = _LOGGER.error if issue.is_error else _LOGGER.warning
            log("[%s] %s", issue.code, issue.message)
