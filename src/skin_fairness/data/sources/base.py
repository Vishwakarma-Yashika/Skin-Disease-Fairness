"""The common dataset interface every corpus is reduced to.

A :class:`DatasetSource` answers exactly one question: *how does this corpus's
metadata become the canonical table defined in
:mod:`skin_fairness.data.columns`?*  Everything downstream - validation,
duplicate detection, splitting, statistics, reporting, the PyTorch ``Dataset`` -
consumes only that canonical table and therefore needs no knowledge of any
individual corpus.

:class:`TabularDatasetSource` implements the case where a corpus ships one CSV
whose columns can be named directly in YAML, which covers Fitzpatrick17k,
PASSION and DermaCon-IN.  A corpus whose native encoding needs genuine
translation - DDI's boolean malignancy flag and pre-binned skin tone - overrides
the two harmonisation hooks and nothing else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import pandas as pd

from skin_fairness.config.schema import DataConfig
from skin_fairness.data.columns import (
    CANONICAL_COLUMNS,
    GROUP,
    GROUP_NAME,
    IMAGE_ID,
    IMAGE_PATH,
    LABEL,
    LABEL_NAME,
    RAW_LABEL,
    RAW_SKIN_TONE,
    SKIN_TONE,
    SOURCE_INDEX,
    SUBJECT_ID,
)
from skin_fairness.data.imageio import IMAGE_SUFFIXES
from skin_fairness.data.mapping import LabelMapper, MappingOutcome, SkinToneMapper
from skin_fairness.data.metadata import MetadataError, MetadataReader
from skin_fairness.enums import SkinToneGranularity
from skin_fairness.utils.logging import get_logger

__all__ = ["HarmonisationReport", "DatasetSource", "TabularDatasetSource"]

_LOGGER = get_logger(__name__)


@dataclass(frozen=True)
class HarmonisationReport:
    """Record of what happened while reducing a corpus to the canonical table.

    Attributes:
        dataset: Registry name of the corpus.
        metadata_path: Metadata file that was read.
        source_columns: Columns present in the source file.
        total_rows: Rows in the source file.
        missing_values: Missing-cell count per source column.
        unmapped_labels: Raw diagnoses that no configured class covers, with
            their row counts.
        missing_labels: Rows whose diagnosis cell was blank.
        unmapped_skin_tones: Raw skin-tone values outside Fitzpatrick 1-6, with
            their row counts.
        missing_skin_tones: Rows whose skin-tone cell was blank.
        has_subject_ids: Whether a patient or lesion identifier was available,
            which determines whether leakage-safe grouped splitting is possible.
        notes: Free-form remarks recorded by a source, such as a corpus
            contributing no samples to one of the configured classes.
    """

    dataset: str
    metadata_path: str
    source_columns: List[str]
    total_rows: int
    missing_values: Dict[str, int] = field(default_factory=dict)
    unmapped_labels: Dict[str, int] = field(default_factory=dict)
    missing_labels: int = 0
    unmapped_skin_tones: Dict[str, int] = field(default_factory=dict)
    missing_skin_tones: int = 0
    has_subject_ids: bool = False
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the record for a JSON report.

        Returns:
            A JSON-serialisable dictionary.
        """
        return {
            "dataset": self.dataset,
            "metadata_path": self.metadata_path,
            "source_columns": list(self.source_columns),
            "total_rows": self.total_rows,
            "missing_values": dict(self.missing_values),
            "unmapped_labels": dict(self.unmapped_labels),
            "missing_labels": self.missing_labels,
            "unmapped_skin_tones": dict(self.unmapped_skin_tones),
            "missing_skin_tones": self.missing_skin_tones,
            "has_subject_ids": self.has_subject_ids,
            "notes": list(self.notes),
        }


class DatasetSource(ABC):
    """Abstract base class for a corpus loader.

    Subclasses are registered with
    :func:`~skin_fairness.data.registry.register_source` and selected purely by
    the ``data.dataset.name`` value in YAML.
    """

    #: Name under which the class is registered. Set by the decorator.
    registry_name: ClassVar[str] = ""

    #: Human-readable description used in reports.
    description: ClassVar[str] = ""

    #: Finest grouping the corpus's own skin-tone annotation can support.
    #:
    #: Most corpora record an individual Fitzpatrick type, so the default is
    #: :attr:`~skin_fairness.enums.SkinToneGranularity.SIX`.  A corpus that
    #: records only pre-binned bands must declare ``BINNED``: its rows are
    #: mapped onto a representative type so that one grouping code path serves
    #: every corpus, and without this declaration a downstream report could
    #: present that representative as a measured Fitzpatrick type - naming a
    #: precision the annotation never had.  Read via
    #: :func:`~skin_fairness.data.registry.get_source_class`, so a caller can
    #: ask what a corpus supports without instantiating it or touching disk.
    tone_resolution: ClassVar[SkinToneGranularity] = SkinToneGranularity.SIX

    def __init__(self, config: DataConfig, root: Path) -> None:
        """Bind a source to a configuration and a resolved dataset directory.

        Args:
            config: The data configuration section.
            root: Absolute directory containing this dataset, already resolved
                for the current host by
                :class:`~skin_fairness.utils.paths.PathResolver`.
        """
        self.config = config
        self.spec = config.dataset
        self.root = Path(root)

    # -- Required overrides -------------------------------------------------

    @abstractmethod
    def harmonise_labels(self, frame: pd.DataFrame) -> Tuple[pd.Series, MappingOutcome]:
        """Reduce the source diagnosis column to canonical class indices.

        Args:
            frame: The raw metadata table.

        Returns:
            A ``(raw_labels, outcome)`` pair, where ``raw_labels`` is the source
            value retained for reporting and ``outcome`` carries the canonical
            codes and names.
        """

    @abstractmethod
    def harmonise_skin_tone(
        self, frame: pd.DataFrame
    ) -> Tuple[pd.Series, pd.Series, MappingOutcome]:
        """Reduce the source skin-tone column to Fitzpatrick types and groups.

        Args:
            frame: The raw metadata table.

        Returns:
            A ``(raw_values, skin_tone, outcome)`` triple, where ``skin_tone``
            holds harmonised Fitzpatrick types in ``1..6`` and ``outcome``
            carries the group codes and names.
        """

    # -- Overridable hooks --------------------------------------------------

    @property
    def required_columns(self) -> Tuple[str, ...]:
        """List the source columns this loader cannot work without.

        Returns:
            Column names checked by :class:`~skin_fairness.data.metadata.MetadataReader`
            immediately after reading, so a renamed column in a new dataset
            release fails at startup with a precise message.
        """
        columns = [
            self.spec.image_column,
            self.config.label.resolved_label_column,
            self.config.sensitive_attribute.column,
        ]
        return tuple(dict.fromkeys(column for column in columns if column))

    @property
    def optional_columns(self) -> Tuple[str, ...]:
        """List source columns used when present and ignored when absent.

        Returns:
            Column names that enrich the canonical table but are not required.
        """
        columns = [self.spec.subject_column, self.spec.split_column, self.spec.url_column]
        return tuple(dict.fromkeys(column for column in columns if column))

    @property
    def skin_tone_aliases(self) -> Mapping[str, int]:
        """Source-specific spellings mapped onto a Fitzpatrick type.

        Returns:
            An empty mapping by default. Sources whose native encoding is a band
            rather than a type override this.
        """
        return {}

    def notes(self, frame: pd.DataFrame) -> List[str]:
        """Record corpus-specific caveats for the report.

        Args:
            frame: The canonical table produced for this corpus.

        Returns:
            Human-readable remarks. Empty by default.
        """
        del frame
        return []

    # -- Shared implementation ----------------------------------------------

    @property
    def metadata_path(self) -> Path:
        """Return the absolute path of the metadata file.

        Returns:
            ``root / spec.metadata_file``, or the configured value when it is
            already absolute.
        """
        candidate = Path(self.spec.metadata_file)
        return candidate if candidate.is_absolute() else self.root / candidate

    @property
    def image_dir(self) -> Path:
        """Return the absolute path of the image directory.

        Returns:
            ``root / spec.image_dir``, or the configured value when it is
            already absolute.
        """
        candidate = Path(self.spec.image_dir)
        return candidate if candidate.is_absolute() else self.root / candidate

    def read_metadata(self) -> pd.DataFrame:
        """Read and structurally validate the source metadata file.

        Returns:
            The raw metadata table.

        Raises:
            MetadataError: If the file is absent or a required column is missing.
        """
        return MetadataReader(
            path=self.metadata_path,
            required_columns=self.required_columns,
            optional_columns=self.optional_columns,
        ).read()

    def build_image_ids(self, frame: pd.DataFrame) -> pd.Series:
        """Derive the per-row image identifier.

        Args:
            frame: The raw metadata table.

        Returns:
            String identifiers taken from ``spec.image_column``, with any
            directory component and file extension removed so that the
            identifier is stable whether the column stores a bare hash or a
            relative filename.

        Raises:
            MetadataError: If any identifier is missing, which would make the
                row impossible to trace or de-duplicate.
        """
        raw = frame[self.spec.image_column]
        if bool(raw.isna().any()):
            offending = frame.index[raw.isna()].tolist()[:10]
            raise MetadataError(
                f"{self.metadata_path}: column {self.spec.image_column!r} has "
                f"{int(raw.isna().sum())} missing value(s); first offending row index/indices: "
                f"{offending}. Every row must identify its image."
            )
        return raw.astype(str).map(lambda value: Path(value.strip()).stem)

    def build_image_paths(self, frame: pd.DataFrame) -> pd.Series:
        """Derive the absolute image path for each row.

        Args:
            frame: The raw metadata table.

        Returns:
            Absolute paths built from ``spec.image_column`` and
            ``spec.image_extension``. An extension is appended only when the
            column value does not already end in a recognised *image* extension,
            so both the Fitzpatrick17k convention (bare hash plus ``.jpg``) and
            the DDI convention (full filename, empty extension) work from
            configuration alone.

        Note:
            The test is against :data:`~skin_fairness.data.imageio.IMAGE_SUFFIXES`
            rather than "has any suffix". An identifier that merely contains a
            dot - ``lesion.2019.04`` - has a ``Path.suffix`` of ``.04``, and
            treating that as an existing extension would silently produce a path
            that does not exist for every such row.
        """
        directory = self.image_dir
        extension = self.spec.image_extension or ""

        def _to_path(value: object) -> str:
            name = str(value).strip()
            if extension and Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                name = f"{name}{extension}"
            candidate = Path(name)
            return str(candidate if candidate.is_absolute() else directory / candidate)

        return frame[self.spec.image_column].map(_to_path)

    def build_subject_ids(self, frame: pd.DataFrame) -> pd.Series:
        """Derive the patient or lesion identifier used for grouped splitting.

        Args:
            frame: The raw metadata table.

        Returns:
            String identifiers when ``spec.subject_column`` is configured and
            present, otherwise an all-missing column. A corpus without subject
            identifiers cannot be split without leakage risk, and recording that
            explicitly is what lets the splitter refuse a grouped strategy with a
            precise message instead of failing obscurely.
        """
        column = self.spec.subject_column
        if not column or column not in frame.columns:
            return pd.Series([pd.NA] * len(frame), index=frame.index, dtype="object")
        return frame[column].map(lambda value: pd.NA if pd.isna(value) else str(value).strip())

    def load(self) -> Tuple[pd.DataFrame, HarmonisationReport]:
        """Read the corpus and reduce it to the canonical table.

        No rows are dropped here, and no fatal judgement is made.  Rows whose
        diagnosis or skin tone could not be mapped are retained carrying the
        unknown sentinels, so that
        :class:`~skin_fairness.data.validation.DatasetValidator` can count and
        report them before anything is discarded.

        Returns:
            A ``(frame, report)`` pair. ``frame`` has exactly the columns listed
            in :data:`~skin_fairness.data.columns.CANONICAL_COLUMNS`.

        Raises:
            MetadataError: If the metadata file is absent or structurally wrong.
        """
        raw = self.read_metadata()
        reader = MetadataReader(self.metadata_path, self.required_columns)

        raw_labels, label_outcome = self.harmonise_labels(raw)
        raw_tones, skin_tone, group_outcome = self.harmonise_skin_tone(raw)

        frame = pd.DataFrame(
            {
                IMAGE_ID: self.build_image_ids(raw).to_numpy(),
                IMAGE_PATH: self.build_image_paths(raw).to_numpy(),
                SOURCE_INDEX: range(len(raw)),
                RAW_LABEL: raw_labels.to_numpy(),
                LABEL_NAME: label_outcome.names.to_numpy(),
                LABEL: label_outcome.codes.to_numpy(),
                RAW_SKIN_TONE: raw_tones.to_numpy(),
                SKIN_TONE: skin_tone.to_numpy(),
                GROUP_NAME: group_outcome.names.to_numpy(),
                GROUP: group_outcome.codes.to_numpy(),
                SUBJECT_ID: self.build_subject_ids(raw).to_numpy(),
            },
            index=pd.RangeIndex(len(raw)),
        )
        frame = frame[list(CANONICAL_COLUMNS)]

        report = HarmonisationReport(
            dataset=self.spec.name,
            metadata_path=str(self.metadata_path),
            source_columns=[str(column) for column in raw.columns],
            total_rows=len(raw),
            missing_values=reader.describe_missing_values(raw),
            unmapped_labels=label_outcome.unmapped_counts,
            missing_labels=label_outcome.missing_count,
            unmapped_skin_tones=group_outcome.unmapped_counts,
            missing_skin_tones=group_outcome.missing_count,
            has_subject_ids=bool(frame[SUBJECT_ID].notna().any()),
            notes=self.notes(frame),
        )

        _LOGGER.info(
            "Harmonised %s: %d row(s), %d mapped label(s), %d mapped skin tone(s), "
            "subject ids %s",
            self.spec.name,
            len(frame),
            label_outcome.mapped_count,
            group_outcome.mapped_count,
            "available" if report.has_subject_ids else "absent",
        )
        return frame, report


class TabularDatasetSource(DatasetSource):
    """Generic loader for a corpus whose columns can be named directly in YAML.

    Both harmonisation steps are pure configuration: the diagnosis column is
    resolved through ``data.dataset.label_mapping`` and the configured class
    names, and the skin-tone column is parsed as a Fitzpatrick type.  A corpus
    that fits this shape needs no Python at all beyond a registration.
    """

    def __init__(self, config: DataConfig, root: Path) -> None:
        """Build the label and skin-tone mappers from configuration.

        Args:
            config: The data configuration section.
            root: Absolute dataset directory.
        """
        super().__init__(config, root)
        self.label_mapper = LabelMapper(config.label, config.dataset.label_mapping)
        self.skin_tone_mapper = SkinToneMapper(config.sensitive_attribute, self.skin_tone_aliases)

    def harmonise_labels(self, frame: pd.DataFrame) -> Tuple[pd.Series, MappingOutcome]:
        """Map the configured diagnosis column onto class indices.

        Args:
            frame: The raw metadata table.

        Returns:
            A ``(raw_labels, outcome)`` pair.
        """
        column = self.config.label.resolved_label_column
        raw = frame[column]
        return raw, self.label_mapper.map_series(raw)

    def harmonise_skin_tone(
        self, frame: pd.DataFrame
    ) -> Tuple[pd.Series, pd.Series, MappingOutcome]:
        """Map the configured skin-tone column onto Fitzpatrick types and groups.

        Args:
            frame: The raw metadata table.

        Returns:
            A ``(raw_values, skin_tone, outcome)`` triple.
        """
        column = self.config.sensitive_attribute.column
        raw = frame[column]
        outcome, skin_tone = self.skin_tone_mapper.map_series(raw)
        return raw, skin_tone, outcome
