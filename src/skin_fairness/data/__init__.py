"""The data layer: harmonisation, validation, splitting, loading and reporting.

Importing this package registers every dataset source, so
:class:`SkinDataModule` can resolve any configured ``data.dataset.name`` without
the caller importing anything corpus-specific.

Typical use::

    from skin_fairness import load_config
    from skin_fairness.data import SkinDataModule
    from skin_fairness.enums import SplitName

    config = load_config("configs/experiment/baseline_resnet50_three_class.yaml")
    module = SkinDataModule(config)
    module.prepare()

    for batch in module.dataloader(SplitName.TRAIN):
        batch.images, batch.labels, batch.groups
"""

from __future__ import annotations

from skin_fairness.data import columns
from skin_fairness.data.collate import Batch, CollateError, collate_samples
from skin_fairness.data.contamination import (
    ContaminationDetector,
    ContaminationMatch,
    ContaminationReport,
    summarise_contamination,
)
from skin_fairness.data.datamodule import DataModuleError, PreparedDataset, SkinDataModule
from skin_fairness.data.dataset import Sample, SkinDiseaseDataset, load_rgb_image
from skin_fairness.data.duplicates import DuplicateCluster, DuplicateDetector, DuplicateReport
from skin_fairness.data.hashing import HashingError, HashResult, compute_hashes, compute_image_hash
from skin_fairness.data.imageio import ImageLoadError, decode_image, verify_image
from skin_fairness.data.loaders import LoaderError, build_dataloader
from skin_fairness.data.mapping import LabelMapper, MappingOutcome, SkinToneMapper
from skin_fairness.data.metadata import MetadataError, MetadataReader, read_metadata
from skin_fairness.data.provenance import (
    DatasetProvenance,
    ProvenanceError,
    build_provenance,
    compare_provenance,
    compute_dataset_checksum,
    read_manifest,
    sha256_file,
    write_manifest,
)
from skin_fairness.data.registry import (
    available_sources,
    get_source_class,
    is_registered,
    register_source,
)
from skin_fairness.data.reports import DatasetReport, ReportError, write_reports
from skin_fairness.data.samplers import SamplerError, build_sampler, compute_sample_weights
from skin_fairness.data.sources import (
    DatasetSource,
    DDISource,
    DermaConINSource,
    Fitzpatrick17kSource,
    HarmonisationReport,
    PassionSource,
    TabularDatasetSource,
)
from skin_fairness.data.splitting import DatasetSplitter, SplitError, SplitResult
from skin_fairness.data.statistics import (
    DatasetStatistics,
    ImbalanceSummary,
    compute_statistics,
)
from skin_fairness.data.transforms import (
    TransformError,
    albumentations_version,
    build_transform,
    build_transforms,
    describe_transform,
)
from skin_fairness.data.validation import (
    DatasetValidationError,
    DatasetValidator,
    ValidationIssue,
    ValidationReport,
)
from skin_fairness.data.visualization import render_figures

__all__ = [
    # Orchestration
    "SkinDataModule",
    "PreparedDataset",
    "DataModuleError",
    # Registry and sources
    "register_source",
    "get_source_class",
    "available_sources",
    "is_registered",
    "DatasetSource",
    "TabularDatasetSource",
    "HarmonisationReport",
    "Fitzpatrick17kSource",
    "DDISource",
    "PassionSource",
    "DermaConINSource",
    # Metadata and mapping
    "MetadataReader",
    "MetadataError",
    "read_metadata",
    "LabelMapper",
    "SkinToneMapper",
    "MappingOutcome",
    # Validation
    "DatasetValidator",
    "ValidationReport",
    "ValidationIssue",
    "DatasetValidationError",
    # Duplicates
    "DuplicateDetector",
    "DuplicateReport",
    "DuplicateCluster",
    "HashResult",
    "HashingError",
    "compute_image_hash",
    "compute_hashes",
    # Provenance
    "DatasetProvenance",
    "ProvenanceError",
    "build_provenance",
    "compute_dataset_checksum",
    "compare_provenance",
    "read_manifest",
    "write_manifest",
    "sha256_file",
    # Cross-corpus leakage
    "ContaminationDetector",
    "ContaminationReport",
    "ContaminationMatch",
    "summarise_contamination",
    # Image decoding
    "decode_image",
    "verify_image",
    # Splitting
    "DatasetSplitter",
    "SplitResult",
    "SplitError",
    # Transforms
    "build_transform",
    "build_transforms",
    "describe_transform",
    "albumentations_version",
    "TransformError",
    # Torch integration
    "SkinDiseaseDataset",
    "Sample",
    "load_rgb_image",
    "ImageLoadError",
    "Batch",
    "collate_samples",
    "CollateError",
    "build_sampler",
    "compute_sample_weights",
    "SamplerError",
    "build_dataloader",
    "LoaderError",
    # Statistics and reporting
    "compute_statistics",
    "DatasetStatistics",
    "ImbalanceSummary",
    "DatasetReport",
    "write_reports",
    "ReportError",
    "render_figures",
    # Column vocabulary
    "columns",
]
