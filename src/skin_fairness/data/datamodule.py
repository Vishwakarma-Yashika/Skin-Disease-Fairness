"""End-to-end orchestration of the data layer.

:class:`SkinDataModule` runs the whole pipeline in a fixed, auditable order:

1. **Harmonise** - the registered source reduces its corpus to the canonical
   table. Nothing is dropped yet.
2. **De-duplicate** - near-duplicate images are detected and, by default, all
   but one representative removed.
3. **Validate** - every data-quality check runs against what remains, and fatal
   findings abort before any GPU time is spent.
4. **Filter** - rows with an unmappable diagnosis or an unusable skin tone are
   removed, having first been counted.
5. **Split** - the table is partitioned reproducibly and the split is written to
   disk.
6. **Report** - statistics, reports and figures are generated.
7. **Build** - datasets and loaders are constructed on demand.

The order matters. De-duplication precedes validation so that duplicate-induced
corruption findings are not double-counted, and validation precedes filtering so
that the report describes the corpus as it was received rather than as it was
left.

For an external evaluation corpus (``dataset.role == "external"``) steps 2 and 5
are skipped: it is scored whole, never trained on, and de-duplicating it would
change what is being measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from torch.utils.data import DataLoader

from skin_fairness.config.schema import DataConfig, ExperimentConfig
from skin_fairness.data.columns import GROUP, LABEL, SPLIT
from skin_fairness.data.contamination import ContaminationDetector, ContaminationReport
from skin_fairness.data.dataset import SkinDiseaseDataset
from skin_fairness.data.duplicates import DuplicateDetector, DuplicateReport
from skin_fairness.data.hashing import load_hash_cache, save_hash_cache
from skin_fairness.data.loaders import build_dataloader
from skin_fairness.data.provenance import (
    DatasetProvenance,
    ProvenanceError,
    build_provenance,
    compare_provenance,
    read_checksum_cache,
    read_manifest,
    write_checksum_cache,
    write_manifest,
)
from skin_fairness.data.registry import get_source_class
from skin_fairness.data.reports import DatasetReport, write_reports
from skin_fairness.data.sources.base import DatasetSource, HarmonisationReport
from skin_fairness.data.splitting import DatasetSplitter, SplitResult
from skin_fairness.data.statistics import DatasetStatistics, compute_statistics
from skin_fairness.data.transforms import (
    albumentations_version,
    build_transforms,
    describe_transform,
)
from skin_fairness.data.validation import DatasetValidator, ValidationReport
from skin_fairness.data.visualization import render_figures
from skin_fairness.enums import SplitName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger, log_section
from skin_fairness.utils.paths import PathResolver

__all__ = ["DataModuleError", "PreparedDataset", "SkinDataModule"]

_LOGGER = get_logger(__name__)


class DataModuleError(SkinFairnessError):
    """Raised when the data pipeline cannot be prepared."""


@dataclass
class PreparedDataset:
    """Everything produced by preparing one corpus.

    Attributes:
        name: Registry name of the corpus.
        frame: Usable rows, carrying a ``split`` column for a training corpus.
        harmonisation: Record of how the source metadata was reduced.
        validation: Data-quality findings.
        duplicates: Duplicate-detection outcome.
        split: Split outcome, ``None`` for an external evaluation corpus.
        statistics: Computed statistics.
        provenance: Dataset identity and content checksums, ``None`` when
            provenance recording is disabled.
        dropped_unmapped_label: Rows removed for an unmappable diagnosis.
        dropped_unknown_group: Rows removed for an unusable skin tone.
    """

    name: str
    frame: pd.DataFrame
    harmonisation: HarmonisationReport
    validation: ValidationReport
    duplicates: DuplicateReport
    split: Optional[SplitResult]
    statistics: DatasetStatistics
    provenance: Optional[DatasetProvenance] = None
    dropped_unmapped_label: int = 0
    dropped_unknown_group: int = 0

    def subset(self, split: SplitName) -> pd.DataFrame:
        """Return the rows belonging to one split.

        Args:
            split: The split to extract.

        Returns:
            The matching rows with a fresh index. The whole table is returned
            when no split column exists, which is the external-corpus case.
        """
        if SPLIT not in self.frame.columns:
            return self.frame.reset_index(drop=True)
        return self.frame[self.frame[SPLIT] == split.value].reset_index(drop=True)


class SkinDataModule:
    """Prepares data and builds datasets and loaders for one experiment.

    Example:
        >>> module = SkinDataModule(config)                    # doctest: +SKIP
        >>> module.prepare()                                    # doctest: +SKIP
        >>> loader = module.dataloader(SplitName.TRAIN)         # doctest: +SKIP
        >>> for batch in loader:                                # doctest: +SKIP
        ...     batch.images.shape, batch.groups.shape
    """

    def __init__(
        self,
        config: ExperimentConfig,
        resolver: Optional[PathResolver] = None,
    ) -> None:
        """Bind the module to an experiment configuration.

        Args:
            config: The validated experiment configuration.
            resolver: Path resolver. One is constructed from ``config.paths``
                when omitted, which mounts Google Drive on Colab if configured.
        """
        self.config = config
        self.resolver = resolver or PathResolver(config.paths)
        # Seeding the pipelines is what makes augmentation reproducible under
        # Albumentations 2.x, whose transforms do not draw from the global RNGs.
        self.transforms = build_transforms(
            config.data.transforms, config.data.augmentation, seed=config.seed
        )

        self._prepared: Optional[PreparedDataset] = None
        self._datasets: Dict[SplitName, SkinDiseaseDataset] = {}
        self._report_paths: List[Path] = []
        self._contamination: Dict[str, ContaminationReport] = {}
        self._contamination_cache: Optional[Dict[str, str]] = None
        self._provenance: Dict[str, DatasetProvenance] = {}
        self._provenance_drift: Dict[str, List[str]] = {}

    # -- Introspection ------------------------------------------------------

    @property
    def prepared(self) -> PreparedDataset:
        """Return the prepared primary dataset.

        Returns:
            The preparation result.

        Raises:
            DataModuleError: If :meth:`prepare` has not been called.
        """
        if self._prepared is None:
            raise DataModuleError("call prepare() before accessing the prepared dataset")
        return self._prepared

    @property
    def report_paths(self) -> List[Path]:
        """Return the files written by the most recent preparation.

        Returns:
            Report and figure paths, in the order they were written.
        """
        return list(self._report_paths)

    def report_dir(self, dataset_name: str) -> Path:
        """Return the report directory for a corpus.

        Args:
            dataset_name: Registry name of the corpus.

        Returns:
            ``<output_root>/<data.reports.dirname>/<dataset_name>``.
        """
        return self.resolver.output_root / self.config.data.reports.dirname / dataset_name

    # -- Preparation --------------------------------------------------------

    def build_source(self, dataset_config: Optional[DataConfig] = None) -> DatasetSource:
        """Instantiate the registered source for a dataset configuration.

        Args:
            dataset_config: A ``DataConfig`` to build from. Defaults to the
                experiment's own ``config.data``.

        Returns:
            The constructed source.

        Raises:
            ConfigError: If no implementation is registered for the name.
        """
        data_config = dataset_config if dataset_config is not None else self.config.data
        source_class = get_source_class(data_config.dataset.name)
        root = self.resolver.dataset_dir(data_config.dataset.root)
        _LOGGER.info(
            "Using source %s for dataset %r at %s",
            source_class.__name__,
            data_config.dataset.name,
            root,
        )
        source: DatasetSource = source_class(data_config, root)
        return source

    def prepare(
        self,
        *,
        dataset_config: Optional[DataConfig] = None,
        write_reports_to_disk: bool = True,
        raise_on_validation_error: bool = True,
    ) -> PreparedDataset:
        """Run the full preparation pipeline for one corpus.

        Args:
            dataset_config: A ``DataConfig`` to prepare. Defaults to the
                experiment's own ``config.data``. Pass an external corpus's
                configuration to prepare it for evaluation.
            write_reports_to_disk: Write reports and figures.
            raise_on_validation_error: Abort when validation records a fatal
                finding. Set to ``False`` only to inspect a broken corpus.

        Returns:
            The preparation result.

        Raises:
            DatasetValidationError: If validation fails and
                ``raise_on_validation_error`` is set.
            DataModuleError: If no usable rows remain after filtering.
        """
        data_config = dataset_config if dataset_config is not None else self.config.data
        name = data_config.dataset.name
        is_primary = data_config.dataset.role == "train"

        log_section(_LOGGER, f"preparing dataset: {name}")

        # 1. Harmonise.
        source = self.build_source(data_config)
        frame, harmonisation = source.load()
        raw_rows = len(frame)

        # 2. De-duplicate (primary corpus only).
        duplicates = DuplicateDetector(
            data_config.duplicates,
            cache_path=self.resolver.cache_file(
                "hashes", f"{name}_{data_config.duplicates.method.value}.json"
            ),
        )
        duplicate_frame: Optional[pd.DataFrame] = None
        if is_primary:
            duplicate_report = duplicates.detect(frame, dataset=name)
            # Rendered here, while the cluster member indices still address this
            # frame; applying the action re-indexes everything below it.
            duplicate_frame = duplicate_report.to_frame(frame)
            frame, duplicate_report = duplicates.apply(frame, duplicate_report)
        else:
            duplicate_report = DuplicateReport(
                dataset=name,
                enabled=False,
                method=data_config.duplicates.method.value,
                max_distance=data_config.duplicates.max_distance,
                action=data_config.duplicates.action.value,
                total_images=raw_rows,
                hashed_images=0,
            )
            _LOGGER.info(
                "Skipping duplicate detection for external corpus %r: it is scored whole and "
                "removing rows would change what is being measured",
                name,
            )

        # Rows that produced a fingerprint were decoded with the same decoder the
        # Dataset uses, so they are already proven loadable and the validator can
        # skip re-decoding them.
        #
        # This is gated on the detection having actually run. A disabled detector
        # reports an empty failure set, and treating that as "nothing failed"
        # would mark every row readable and silently switch off corruption
        # detection for the whole corpus.
        readable_rows: Set[int] = (
            {
                position
                for position in range(len(frame))
                if position not in duplicate_report.unhashable
            }
            if duplicate_report.enabled and duplicate_report.hashed_images > 0
            else set()
        )

        # 3. Validate.
        validator = DatasetValidator(
            data_config.validation,
            data_config.label,
            data_config.sensitive_attribute,
            verify_images_exist=data_config.verify_images_exist,
        )
        validation = validator.validate(
            frame,
            dataset=name,
            known_unhashable=duplicate_report.unhashable,
            known_readable=readable_rows,
        )
        if raise_on_validation_error:
            validation.raise_for_errors()

        # 4. Filter, having counted first.
        unmapped_label = int((frame[LABEL] < 0).sum())
        unknown_group = int((frame[GROUP] < 0).sum())
        usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)].reset_index(drop=True)
        if usable.empty:
            raise DataModuleError(
                f"dataset {name!r} has no usable rows after harmonisation: {unmapped_label} row(s) "
                f"had an unmappable diagnosis and {unknown_group} had an unusable skin tone. "
                "Check data.dataset.label_mapping and data.sensitive_attribute.column."
            )
        _LOGGER.info(
            "Retained %d of %d row(s) (%.1f%%); dropped %d unmapped diagnosis and "
            "%d unusable skin tone",
            len(usable),
            raw_rows,
            100.0 * len(usable) / max(raw_rows, 1),
            unmapped_label,
            unknown_group,
        )

        # 5. Split (primary corpus only), then re-validate what the split
        #    produced. Adequate support overall does not imply adequate support
        #    per split, and it is the per-split occupancy that decides whether a
        #    group-conditional metric can be computed at all.
        split_result: Optional[SplitResult] = None
        split_frame: Optional[pd.DataFrame] = None
        split_validation: Optional[ValidationReport] = None
        if is_primary:
            split_path = self._split_path(data_config)
            splitter = DatasetSplitter(data_config.split, split_path)
            split_result = splitter.split(usable)
            usable[SPLIT] = split_result.assignments.to_numpy()
            split_frame = DatasetSplitter.to_frame(usable, split_result)
            if split_path is not None:
                DatasetSplitter.save(usable, split_result, split_path)

            split_validation = validator.validate_splits(usable, dataset=name)
            if raise_on_validation_error:
                split_validation.raise_for_errors()
            validation = ValidationReport(
                dataset=validation.dataset,
                total_rows=validation.total_rows,
                usable_rows=validation.usable_rows,
                issues=[*validation.issues, *split_validation.issues],
            )

        # 6. Provenance. Recorded from the harmonised table before filtering, so
        #    the checksum covers the corpus as distributed rather than the subset
        #    this particular label scheme happened to keep.
        provenance = self._record_provenance(data_config, source, harmonisation)

        # 7. Statistics and reports.
        statistics = compute_statistics(
            usable,
            class_names=data_config.label.resolved_class_names,
            group_names=data_config.sensitive_attribute.group_names,
            dataset=name,
            num_rows_raw=harmonisation.total_rows,
            num_dropped_unmapped_label=unmapped_label,
            num_dropped_unknown_group=unknown_group,
            num_dropped_duplicate=duplicate_report.num_dropped,
            missing_values=harmonisation.missing_values,
        )

        prepared = PreparedDataset(
            name=name,
            frame=usable,
            harmonisation=harmonisation,
            validation=validation,
            duplicates=duplicate_report,
            split=split_result,
            statistics=statistics,
            provenance=provenance,
            dropped_unmapped_label=unmapped_label,
            dropped_unknown_group=unknown_group,
        )

        if write_reports_to_disk:
            self._report_paths = self._write_reports(
                prepared, data_config, split_frame, duplicate_frame
            )

        if dataset_config is None or is_primary:
            self._prepared = prepared
            self._datasets = {}
        return prepared

    @property
    def manifest_path(self) -> Path:
        """Return the shared provenance manifest path.

        Returns:
            ``<output_root>/<data.reports.dirname>/<manifest_filename>`` - one
            file describing every dataset the experiment consumed.
        """
        return (
            self.resolver.output_root
            / self.config.data.reports.dirname
            / self.config.data.provenance.manifest_filename
        )

    def _record_provenance(
        self,
        data_config: DataConfig,
        source: DatasetSource,
        harmonisation: HarmonisationReport,
    ) -> Optional[DatasetProvenance]:
        """Compute, verify and record the provenance of a corpus.

        Args:
            data_config: The data configuration being prepared.
            source: The loaded dataset source, supplying the resolved paths.
            harmonisation: Record of the metadata that was read.

        Returns:
            The provenance record, or ``None`` when recording is disabled.

        Raises:
            ProvenanceError: If the manifest cannot be read or written, or if the
                dataset differs from its recorded provenance while
                ``fail_on_mismatch`` is set.
        """
        settings = data_config.provenance
        if not settings.enabled:
            return None

        spec = data_config.dataset
        cache_path = self.resolver.cache_file(
            "checksums", f"{spec.name}_{settings.checksum_mode.value}.json"
        )
        cache = read_checksum_cache(cache_path) if settings.cache_checksums else None

        image_paths = [
            Path(str(value)) for value in source.build_image_paths(source.read_metadata()).tolist()
        ]
        record = build_provenance(
            dataset=spec.name,
            metadata_path=source.metadata_path,
            image_paths=image_paths,
            root=source.root,
            mode=settings.checksum_mode,
            workers=settings.workers,
            metadata_rows=harmonisation.total_rows,
            declared_version=spec.version,
            declared_download_date=spec.download_date,
            source_url=spec.source_url,
            cache=cache,
        )
        if settings.cache_checksums and cache is not None:
            write_checksum_cache(cache_path, cache)

        manifest = self.manifest_path
        if settings.verify_against_manifest:
            recorded = read_manifest(manifest).get("datasets", {}).get(spec.name)
            differences = compare_provenance(recorded, record)
            if differences and settings.fail_on_mismatch:
                raise ProvenanceError(
                    f"dataset {spec.name!r} no longer matches its recorded provenance in "
                    f"{manifest}:\n  " + "\n  ".join(differences) + "\n"
                    "Results computed on this copy are not comparable with the earlier run. "
                    "Restore the original data, or clear the manifest entry deliberately and "
                    "state the change."
                )
            self._provenance_drift[spec.name] = differences

        write_manifest(manifest, record)
        self._provenance[spec.name] = record
        return record

    @property
    def provenance(self) -> Dict[str, DatasetProvenance]:
        """Return the provenance recorded for every prepared corpus.

        Returns:
            A mapping from dataset name to its record.
        """
        return dict(self._provenance)

    @property
    def provenance_drift(self) -> Dict[str, List[str]]:
        """Return provenance differences found against the manifest.

        Returns:
            A mapping from dataset name to the identity fields that changed
            since the manifest was written. Empty lists mean the dataset is
            unchanged.
        """
        return {name: list(values) for name, values in self._provenance_drift.items()}

    def _split_path(self, data_config: DataConfig) -> Optional[Path]:
        """Resolve where the split file is read from and written to.

        Args:
            data_config: The data configuration being prepared.

        Returns:
            The absolute split-file path, or ``None`` when none is configured.
        """
        configured = data_config.split.split_file
        if not configured:
            return None
        candidate = Path(configured)
        if candidate.is_absolute():
            candidate.parent.mkdir(parents=True, exist_ok=True)
            return candidate
        return self.resolver.cache_file(*candidate.parts)

    def _write_reports(
        self,
        prepared: PreparedDataset,
        data_config: DataConfig,
        split_frame: Optional[pd.DataFrame],
        duplicate_frame: Optional[pd.DataFrame],
    ) -> List[Path]:
        """Write reports and figures for a prepared corpus.

        Args:
            prepared: The preparation result.
            data_config: The data configuration used.
            split_frame: Per-image split assignments, if any.
            duplicate_frame: Per-image duplicate clusters, rendered before
                removal so its row references are meaningful.

        Returns:
            Paths written.
        """
        output_dir = self.report_dir(prepared.name)

        report = DatasetReport(
            dataset=prepared.name,
            statistics=prepared.statistics,
            validation=prepared.validation,
            duplicates=prepared.duplicates,
            harmonisation=prepared.harmonisation,
            split=prepared.split,
            provenance=prepared.provenance,
            provenance_drift=self._provenance_drift.get(prepared.name, []),
            split_frame=split_frame,
            duplicate_frame=duplicate_frame,
            extra={
                "experiment": self.config.name,
                "label_scheme": data_config.label.scheme.value,
                "skin_tone_granularity": data_config.sensitive_attribute.granularity.value,
                "image_size": data_config.transforms.image_size,
                "chromatic_augmentation": data_config.augmentation.chromatic_enabled,
                "albumentations_version": albumentations_version(),
                "split_seed": data_config.split.seed,
                "data_root": str(self.resolver.data_root),
                "train_pipeline": " -> ".join(describe_transform(self.transforms[SplitName.TRAIN])),
                "eval_pipeline": " -> ".join(describe_transform(self.transforms[SplitName.VAL])),
            },
        )

        written = write_reports(report, data_config.reports, output_dir)
        written.extend(
            render_figures(
                prepared.statistics,
                prepared.frame,
                data_config.reports,
                output_dir,
                seed=self.config.seed,
            )
        )
        return written

    # -- Datasets and loaders -----------------------------------------------

    def check_contamination(
        self,
        external: PreparedDataset,
        *,
        data_config: Optional[DataConfig] = None,
    ) -> ContaminationReport:
        """Check an external corpus for images shared with the training corpus.

        This is the leakage check that within-corpus de-duplication cannot
        perform. Fitzpatrick17k is built from public atlases, and an image
        republished in an external evaluation set would make that evaluation
        partly a training-set score - invalidating the central claim any
        external result is used to support.

        Args:
            external: A prepared external corpus.
            data_config: Configuration supplying the fingerprint settings.
                Defaults to the experiment's own.

        Returns:
            The contamination report. Overlaps are reported, never silently
            removed: dropping them changes what the external metric measures,
            which is a disclosure decision rather than a loader's.

        Raises:
            DataModuleError: If the primary corpus has not been prepared.
        """
        config = data_config if data_config is not None else self.config.data
        primary = self.prepared
        # Share one on-disk fingerprint cache across every comparison. Without
        # it the training corpus - the larger of the two by far - would be
        # re-hashed once per external dataset.
        detector = ContaminationDetector(config.duplicates, cache=self._hash_cache(config))
        report = detector.compare(
            train_frame=primary.frame,
            external_frame=external.frame,
            train_dataset=primary.name,
            external_dataset=external.name,
        )
        self._contamination[external.name] = report
        if config.duplicates.cache:
            save_hash_cache(
                self._contamination_cache_path(config),
                config.duplicates.method,
                config.duplicates.hash_size,
                detector.cache,
            )
        return report

    def _contamination_cache_path(self, data_config: DataConfig) -> Path:
        """Return the shared fingerprint cache file used by contamination checks.

        Args:
            data_config: Configuration supplying the hashing parameters.

        Returns:
            A path under ``paths.cache_root``. One file is shared by every
            corpus, which is safe because
            :func:`~skin_fairness.data.hashing.cache_key` includes the full image
            path, and necessary because the point of the cache is to avoid
            re-fingerprinting the training corpus for each external dataset.
        """
        settings = data_config.duplicates
        return self.resolver.cache_file(
            "hashes", f"contamination_{settings.method.value}_{settings.hash_size}.json"
        )

    def _hash_cache(self, data_config: DataConfig) -> Dict[str, str]:
        """Load the shared fingerprint cache used across contamination checks.

        Args:
            data_config: Configuration supplying the hashing parameters.

        Returns:
            A mapping from :func:`~skin_fairness.data.hashing.cache_key` to hex
            digest, accumulated across calls so each corpus is fingerprinted at
            most once per session and reused across sessions.
        """
        settings = data_config.duplicates
        if self._contamination_cache is None:
            self._contamination_cache = load_hash_cache(
                self._contamination_cache_path(data_config), settings.method, settings.hash_size
            )
        return self._contamination_cache

    @property
    def contamination(self) -> Dict[str, ContaminationReport]:
        """Return every contamination report produced so far.

        Returns:
            A mapping from external dataset name to its report.
        """
        return dict(self._contamination)

    def dataset(self, split: SplitName) -> SkinDiseaseDataset:
        """Build or return the dataset for one split.

        Args:
            split: The split to serve.

        Returns:
            The dataset, constructed once and cached.

        Raises:
            DataModuleError: If preparation has not run, or the split is empty.
        """
        if split in self._datasets:
            return self._datasets[split]

        prepared = self.prepared
        subset = prepared.subset(split)
        if subset.empty:
            raise DataModuleError(
                f"the {split.value!r} split contains no rows. Check data.split fractions and the "
                f"validation report at {self.report_dir(prepared.name)}."
            )

        dataset = SkinDiseaseDataset(
            frame=subset,
            transform=self.transforms[split],
            class_names=self.config.class_names,
            group_names=self.config.group_names,
            split=split.value,
        )
        self._datasets[split] = dataset
        return dataset

    def dataloader(self, split: SplitName) -> DataLoader:
        """Build the DataLoader for one split.

        Args:
            split: The split to serve.

        Returns:
            The loader, with sampling applied for the training split only.
        """
        return build_dataloader(
            self.dataset(split),
            self.config.data.loader,
            split,
            sampler_config=self.config.data.sampler if split is SplitName.TRAIN else None,
            seed=self.config.seed,
        )

    def dataloaders(self) -> Dict[SplitName, DataLoader]:
        """Build loaders for every split that has rows.

        Returns:
            A mapping from split to loader. Splits with no rows are omitted
            rather than raising, so a configuration with an empty test fraction
            still yields a usable training setup.
        """
        loaders: Dict[SplitName, DataLoader] = {}
        for split in SplitName:
            try:
                loaders[split] = self.dataloader(split)
            except DataModuleError as error:
                _LOGGER.warning("Skipping the %s loader: %s", split.value, error)
        return loaders

    def summary(self) -> Dict[str, Any]:
        """Summarise the prepared data for the run log and experiment tracker.

        Returns:
            A JSON-serialisable summary of sizes, distributions and the pipeline
            configuration.

        Raises:
            DataModuleError: If preparation has not run.
        """
        prepared = self.prepared
        statistics = prepared.statistics
        return {
            "dataset": prepared.name,
            "rows_raw": statistics.num_rows_raw,
            "rows_usable": statistics.num_rows_usable,
            "retention_rate": round(statistics.retention_rate, 4),
            "split_counts": dict(statistics.split_counts),
            "class_counts": dict(statistics.class_distribution.counts),
            "group_counts": dict(statistics.group_distribution.counts),
            "class_imbalance_ratio": round(statistics.class_distribution.imbalance_ratio, 3),
            "group_imbalance_ratio": round(statistics.group_distribution.imbalance_ratio, 3),
            "empty_cells": statistics.empty_cells,
            "duplicate_clusters": prepared.duplicates.num_clusters,
            "duplicates_dropped": prepared.duplicates.num_dropped,
            "validation_errors": len(prepared.validation.errors),
            "validation_warnings": len(prepared.validation.warnings),
            "image_size": self.config.data.transforms.image_size,
            "chromatic_augmentation": self.config.data.augmentation.chromatic_enabled,
            "albumentations_version": albumentations_version(),
        }
