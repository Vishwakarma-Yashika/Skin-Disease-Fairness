"""Fixtures building synthetic dermatology corpora on disk.

Real corpora cannot be committed, so the data-layer tests run against generated
ones.  The generator deliberately supports injecting the defects the pipeline
exists to catch - duplicates, missing files, corrupted files, unmapped labels,
unknown skin tones - so each failure path is exercised against a real filesystem
rather than a mock.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skin_fairness.config import build_dataclass
from skin_fairness.config.schema import DataConfig, ExperimentConfig

CLASS_NAMES = ("benign", "malignant", "non-neoplastic")
NINE_CLASS_SAMPLE = "inflammatory"


@dataclass
class Corpus:
    """A generated dataset on disk.

    Attributes:
        root: Dataset directory.
        metadata_path: Metadata CSV.
        image_dir: Image directory.
        frame: The metadata that was written.
        image_ids: Identifiers in write order.
    """

    root: Path
    metadata_path: Path
    image_dir: Path
    frame: pd.DataFrame
    image_ids: List[str] = field(default_factory=list)

    @property
    def num_rows(self) -> int:
        """Return the number of metadata rows.

        Returns:
            The row count.
        """
        return len(self.frame)


def _write_image(path: Path, seed: int, size: int = 40, solid: Optional[int] = None) -> None:
    """Write a small deterministic JPEG.

    Args:
        path: Destination file.
        seed: Seed controlling the pixel content.
        size: Side length in pixels.
        solid: When given, write a uniform image of this grey level instead of
            noise. Used to make images that a perceptual hash considers similar.
    """
    if solid is not None:
        array = np.full((size, size, 3), solid, dtype=np.uint8)
    else:
        array = np.random.default_rng(seed).integers(0, 255, (size, size, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, quality=95)


def build_corpus(
    root: Path,
    *,
    num_rows: int = 60,
    name: str = "fitzpatrick17k",
    tone_weights: Sequence[float] = (0.3, 0.25, 0.18, 0.12, 0.09, 0.06),
    exact_duplicates: int = 0,
    near_duplicates: int = 0,
    missing_images: int = 0,
    corrupted_images: int = 0,
    unmapped_labels: int = 0,
    unknown_tones: int = 0,
    duplicate_ids: int = 0,
    blank_labels: int = 0,
    subject_ids: bool = False,
    seed: int = 0,
) -> Corpus:
    """Generate a synthetic corpus with optional injected defects.

    Args:
        root: Directory to build the corpus in.
        num_rows: Number of clean rows.
        name: Dataset directory name.
        tone_weights: Sampling weights for Fitzpatrick types 1 through 6.
        exact_duplicates: Byte-identical copies to add.
        near_duplicates: Visually near-identical copies to add.
        missing_images: Rows referencing a file that is never written.
        corrupted_images: Rows referencing a file containing non-image bytes.
        unmapped_labels: Rows whose diagnosis is outside the class vocabulary.
        unknown_tones: Rows whose Fitzpatrick value is the unknown sentinel.
        duplicate_ids: Extra rows reusing an existing image identifier.
        blank_labels: Rows whose diagnosis cell is empty.
        subject_ids: Emit a ``patient_id`` column, giving several rows per
            patient so grouped splitting can be exercised.
        seed: Seed for the generated content.

    Returns:
        The generated corpus.
    """
    dataset_root = root / name
    image_dir = dataset_root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    ids: List[str] = []

    def _append(
        image_id: str,
        label: Any,
        tone: Any,
        subject: Optional[str] = None,
    ) -> None:
        record: Dict[str, Any] = {
            "md5hash": image_id,
            "three_partition_label": label,
            "nine_partition_label": NINE_CLASS_SAMPLE,
            "fitzpatrick_scale": tone,
            "url": f"http://example.invalid/{image_id}.jpg",
        }
        if subject_ids:
            record["patient_id"] = subject if subject is not None else f"p{len(rows):04d}"
        rows.append(record)

    for index in range(num_rows):
        image_id = f"img{index:04d}"
        tone = int(rng.choice([1, 2, 3, 4, 5, 6], p=np.asarray(tone_weights) / sum(tone_weights)))
        _write_image(image_dir / f"{image_id}.jpg", seed=seed * 1000 + index)
        subject = f"patient{index // 3:03d}" if subject_ids else None
        _append(image_id, CLASS_NAMES[index % len(CLASS_NAMES)], tone, subject)
        ids.append(image_id)

    for index in range(exact_duplicates):
        source = image_dir / f"{ids[index]}.jpg"
        image_id = f"exactdup{index:03d}"
        shutil.copy(source, image_dir / f"{image_id}.jpg")
        _append(image_id, CLASS_NAMES[index % len(CLASS_NAMES)], 1)
        ids.append(image_id)

    for index in range(near_duplicates):
        # A textured image plus a re-encoded, re-scaled copy of it. The two are
        # byte-different but perceptually identical, which is exactly the
        # republished-atlas-image case duplicate detection exists to catch.
        # Each pair uses distinct content so the pairs do not merge with each
        # other under transitive closure.
        base_id = f"neardup{index:03d}a"
        variant_id = f"neardup{index:03d}b"
        base_path = image_dir / f"{base_id}.jpg"
        _write_image(base_path, seed=4000 + index * 37, size=96)

        with Image.open(base_path) as handle:
            handle.convert("RGB").resize((72, 72), Image.Resampling.LANCZOS).save(
                image_dir / f"{variant_id}.jpg", quality=70
            )

        for image_id in (base_id, variant_id):
            _append(image_id, CLASS_NAMES[0], 2)
            ids.append(image_id)

    for index in range(missing_images):
        image_id = f"ghost{index:03d}"
        _append(image_id, CLASS_NAMES[0], 3)
        ids.append(image_id)

    for index in range(corrupted_images):
        image_id = f"broken{index:03d}"
        (image_dir / f"{image_id}.jpg").write_bytes(b"this is definitely not a JPEG")
        _append(image_id, CLASS_NAMES[1], 4)
        ids.append(image_id)

    for index in range(unmapped_labels):
        image_id = f"unmapped{index:03d}"
        _write_image(image_dir / f"{image_id}.jpg", seed=9000 + index)
        _append(image_id, "psoriasis", 3)
        ids.append(image_id)

    for index in range(unknown_tones):
        image_id = f"notone{index:03d}"
        _write_image(image_dir / f"{image_id}.jpg", seed=8000 + index)
        _append(image_id, CLASS_NAMES[2], -1)
        ids.append(image_id)

    for index in range(blank_labels):
        image_id = f"nolabel{index:03d}"
        _write_image(image_dir / f"{image_id}.jpg", seed=7000 + index)
        _append(image_id, None, 2)
        ids.append(image_id)

    for index in range(duplicate_ids):
        _append(ids[index], CLASS_NAMES[0], 5)

    frame = pd.DataFrame(rows)
    metadata_path = dataset_root / "metadata.csv"
    frame.to_csv(metadata_path, index=False)

    return Corpus(
        root=dataset_root,
        metadata_path=metadata_path,
        image_dir=image_dir,
        frame=frame,
        image_ids=ids,
    )


def data_tree(
    corpus: Corpus,
    **overrides: Any,
) -> Dict[str, Any]:
    """Build the ``data`` section of a configuration for a corpus.

    Args:
        corpus: The generated corpus.
        **overrides: Sections merged over the defaults.

    Returns:
        A configuration tree fragment.
    """
    tree: Dict[str, Any] = {
        "dataset": {
            "name": "fitzpatrick17k",
            "root": corpus.root.name,
            "metadata_file": corpus.metadata_path.name,
            "image_dir": "images",
            "image_column": "md5hash",
        },
        "split": {"strategy": "stratified", "split_file": "splits/test.json"},
        "transforms": {"image_size": 32},
        "loader": {
            "batch_size": 4,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "drop_last": False,
        },
        "duplicates": {"enabled": False, "workers": 0},
        "validation": {
            "decode_workers": 0,
            "max_missing_image_fraction": 1.0,
            # The fixtures are deliberately tiny for speed, so a 15% test split
            # cannot hold every (class, skin-tone) combination. Split-coverage
            # gaps are therefore downgraded here; they remain fatal by default
            # and are asserted explicitly in the split-coverage tests.
            "fail_on_missing_split_coverage": False,
        },
        "reports": {"enabled": False, "figures": False},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(tree.get(key), dict):
            tree[key] = {**tree[key], **value}
        else:
            tree[key] = value
    return tree


def make_config(project_root: Path, corpus: Corpus, **data_overrides: Any) -> ExperimentConfig:
    """Build a complete experiment configuration for a corpus.

    Args:
        project_root: Directory acting as the project root, so outputs and
            caches stay inside the test's temporary directory.
        corpus: The generated corpus.
        **data_overrides: Sections merged over the default ``data`` section.

    Returns:
        The validated configuration.
    """
    tree = {
        "name": "test_experiment",
        "seed": 7,
        "paths": {
            "project_root": str(project_root),
            "data_root": str(corpus.root.parent),
            "mount_drive": False,
            "use_drive_for_data": False,
            "use_drive_for_outputs": False,
        },
        "data": data_tree(corpus, **data_overrides),
        "training": {"epochs": 4, "early_stopping": {"patience": 2}},
        "scheduler": {"warmup_epochs": 1},
        "wandb": {"enabled": False},
        "logging": {"log_to_file": False},
    }
    return build_dataclass(ExperimentConfig, tree)  # type: ignore[no-any-return]


def make_data_config(corpus: Corpus, **overrides: Any) -> DataConfig:
    """Build only the ``data`` section for a corpus.

    Args:
        corpus: The generated corpus.
        **overrides: Sections merged over the defaults.

    Returns:
        The validated data configuration.
    """
    return build_dataclass(DataConfig, data_tree(corpus, **overrides))  # type: ignore[no-any-return]


@pytest.fixture
def corpus_factory(tmp_path: Path):
    """Return a factory building corpora inside the test's temporary directory.

    Each call gets its own directory unless an explicit ``name`` is given. That
    matters: without it, a test that builds two corpora would have the second
    silently overwrite the first, and any comparison between them - a
    contamination check above all - would compare a corpus with itself and
    report a spurious 100% overlap.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        A callable accepting the keyword arguments of :func:`build_corpus`.
    """
    counter = {"value": 0}

    def _factory(**kwargs: Any) -> Corpus:
        if "name" not in kwargs:
            index = counter["value"]
            kwargs["name"] = "fitzpatrick17k" if index == 0 else f"fitzpatrick17k_{index}"
        counter["value"] += 1
        return build_corpus(tmp_path / "data", **kwargs)

    return _factory


@pytest.fixture
def corpus(corpus_factory) -> Corpus:
    """Return a clean 60-row corpus.

    Args:
        corpus_factory: The corpus factory fixture.

    Returns:
        The generated corpus.
    """
    return corpus_factory()


@pytest.fixture
def config(tmp_path: Path, corpus: Corpus) -> ExperimentConfig:
    """Return a configuration bound to the clean corpus.

    Args:
        tmp_path: pytest's per-test temporary directory.
        corpus: The generated corpus.

    Returns:
        The validated configuration.
    """
    return make_config(tmp_path / "project", corpus)


@pytest.fixture
def prepared_frame(config: ExperimentConfig):
    """Return the harmonised, split table for the clean corpus.

    Args:
        config: The experiment configuration.

    Returns:
        The prepared dataset result.
    """
    from skin_fairness.data import SkinDataModule

    module = SkinDataModule(config)
    return module.prepare(write_reports_to_disk=False)
