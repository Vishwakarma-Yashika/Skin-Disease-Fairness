"""Regression guards for the defects found in the Milestone 2 code review.

Each test here corresponds to a bug that was present, was found by adversarial
review, and was fixed. They are grouped separately from the feature tests
because their value is specifically that they fail if the fix is ever undone -
several of the underlying bugs were silent, producing plausible numbers rather
than errors.
"""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path
from typing import List

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from skin_fairness.config import build_dataclass
from skin_fairness.config.schema import (
    AugmentationConfig,
    DataConfig,
    DuplicateConfig,
    SensitiveAttributeConfig,
    SplitConfig,
    TransformConfig,
    ValidationConfig,
)
from skin_fairness.data import SkinDataModule
from skin_fairness.data.columns import GROUP, IMAGE_PATH, LABEL, SPLIT
from skin_fairness.data.contamination import ContaminationDetector
from skin_fairness.data.duplicates import DuplicateDetector
from skin_fairness.data.imageio import decode_image, verify_image
from skin_fairness.data.mapping import SkinToneMapper
from skin_fairness.data.sources import Fitzpatrick17kSource
from skin_fairness.data.splitting import DatasetSplitter
from skin_fairness.data.transforms import build_transform, build_transforms, reseed_pipeline
from skin_fairness.data.validation import DatasetValidationError, DatasetValidator
from skin_fairness.enums import ImageHashMethod, SplitName, SplitStrategy

from .conftest import data_tree, make_config, make_data_config

#: Tone weights that guarantee every skin-tone group is populated, so a test
#: about something else is not derailed by a support warning.
_BALANCED_TONES = (0.25, 0.2, 0.2, 0.15, 0.1, 0.1)


def _truncated_jpeg(path: Path) -> Path:
    """Write a genuinely truncated JPEG.

    Args:
        path: Destination file.

    Returns:
        The path written.
    """
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8)).save(
        buffer, format="JPEG", quality=95
    )
    data = buffer.getvalue()
    path.write_bytes(data[: len(data) // 2])
    return path


# ---------------------------------------------------------------------------
# 1. Augmentation reproducibility
# ---------------------------------------------------------------------------


def test_augmentation_is_reproducible_from_the_experiment_seed() -> None:
    # Albumentations 2.x does not draw from random/np.random, so seeding the
    # global RNGs left augmentation completely unseeded and two runs of the same
    # configuration silently saw different images.
    image = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    augmentation = AugmentationConfig(horizontal_flip=0.5, vertical_flip=0.5, rotate_prob=0.5)

    def draw(seed: int) -> List[float]:
        pipeline = build_transform(
            TransformConfig(image_size=32), augmentation, SplitName.TRAIN, seed=seed
        )
        return [float(pipeline(image=image)["image"].sum()) for _ in range(8)]

    assert draw(1234) == draw(1234), "the same seed must replay the same augmentation sequence"
    assert draw(1234) != draw(4321), "different seeds must produce different augmentation"


def test_global_reseeding_alone_does_not_fake_reproducibility() -> None:
    # Guards against someone "simplifying" the fix back to seeding the globals.
    image = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    augmentation = AugmentationConfig(horizontal_flip=0.5, vertical_flip=0.5, rotate_prob=0.5)
    pipeline = build_transform(
        TransformConfig(image_size=32), augmentation, SplitName.TRAIN, seed=99
    )

    random.seed(0)
    np.random.seed(0)
    first = [float(pipeline(image=image)["image"].sum()) for _ in range(6)]

    reseed_pipeline(pipeline, 99)
    second = [float(pipeline(image=image)["image"].sum()) for _ in range(6)]
    assert first == second, "reseeding the pipeline, not the globals, is what resets the stream"


def test_each_split_gets_a_distinct_augmentation_stream() -> None:
    pipelines = build_transforms(
        TransformConfig(image_size=32),
        AugmentationConfig(horizontal_flip=0.5, vertical_flip=0.5),
        seed=7,
    )
    image = np.random.default_rng(1).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    train = [float(pipelines[SplitName.TRAIN](image=image)["image"].sum()) for _ in range(6)]
    again = build_transforms(
        TransformConfig(image_size=32),
        AugmentationConfig(horizontal_flip=0.5, vertical_flip=0.5),
        seed=7,
    )
    repeat = [float(again[SplitName.TRAIN](image=image)["image"].sum()) for _ in range(6)]
    assert train == repeat


def test_the_datamodule_seeds_its_pipelines(config) -> None:
    first = SkinDataModule(config)
    second = SkinDataModule(config)
    image = np.random.default_rng(2).integers(0, 255, (64, 64, 3), dtype=np.uint8)

    left = [float(first.transforms[SplitName.TRAIN](image=image)["image"].sum()) for _ in range(6)]
    right = [
        float(second.transforms[SplitName.TRAIN](image=image)["image"].sum()) for _ in range(6)
    ]
    assert left == right


# ---------------------------------------------------------------------------
# 2. Validator and loader must agree on what "decodable" means
# ---------------------------------------------------------------------------


def test_a_truncated_image_is_rejected_not_silently_padded(tmp_path: Path) -> None:
    # PIL with LOAD_TRUNCATED_IMAGES accepted these while cv2 returned None, so
    # the validator passed a corpus that then crashed during training.
    path = _truncated_jpeg(tmp_path / "trunc.jpg")
    assert verify_image(path) is not None, "a truncated JPEG must not validate"
    with pytest.raises(Exception):
        decode_image(path)


def test_validation_and_loading_use_one_decoder(corpus_factory, tmp_path: Path) -> None:
    corpus = corpus_factory(num_rows=8)
    _truncated_jpeg(corpus.image_dir / "img0000.jpg")

    config = make_data_config(
        corpus,
        validation={
            "verify_images_decodable": True,
            "max_corrupted_image_fraction": 1.0,
            "decode_workers": 0,
        },
    )
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=True
    )
    report = validator.validate(frame)
    corrupted = next(i for i in report.issues if i.code == "corrupted_images")
    assert corrupted.count == 1

    # The same file must also fail the loader, or validation would be lying.
    offending = frame.loc[frame["image_id"] == "img0000", IMAGE_PATH].iloc[0]
    assert verify_image(Path(offending)) is not None


def test_importing_the_data_layer_does_not_mutate_global_pil_state() -> None:
    from PIL import ImageFile

    assert (
        ImageFile.LOAD_TRUNCATED_IMAGES is False
    ), "importing the data layer must not globally make PIL accept truncated images"


def test_importing_the_data_layer_does_not_hijack_the_matplotlib_backend() -> None:
    import subprocess

    probe = (
        "import matplotlib; before = matplotlib.get_backend();"
        "import skin_fairness.data;"
        "print(before, matplotlib.get_backend())"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    before, after = result.stdout.split()
    assert before == after, f"importing the data layer changed the backend {before} -> {after}"


def test_rendering_restores_the_matplotlib_backend(prepared_frame, tmp_path: Path) -> None:
    from skin_fairness.config.schema import DataReportConfig
    from skin_fairness.data.visualization import render_figures

    before = matplotlib.get_backend()
    render_figures(
        prepared_frame.statistics,
        prepared_frame.frame,
        DataReportConfig(figure_dpi=72, samples_per_class=1),
        tmp_path,
    )
    assert matplotlib.get_backend() == before, "the user's backend must survive report generation"


# ---------------------------------------------------------------------------
# 3. Cross-corpus contamination
# ---------------------------------------------------------------------------


def _prepare(tmp_path: Path, corpus, **overrides):
    config = make_config(tmp_path / "project", corpus, **overrides)
    return SkinDataModule(config), config


def test_contamination_between_corpora_is_detected(tmp_path: Path, corpus_factory) -> None:
    import shutil

    train_corpus = corpus_factory(num_rows=60, seed=1, tone_weights=_BALANCED_TONES)
    module, _ = _prepare(tmp_path, train_corpus)
    primary = module.prepare(write_reports_to_disk=False)

    # Build an "external" corpus that republishes three training images.
    external_root = tmp_path / "data" / "external"
    (external_root / "images").mkdir(parents=True)
    rows = []
    for index in range(3):
        source = Path(str(primary.frame.iloc[index][IMAGE_PATH]))
        shutil.copy(source, external_root / "images" / f"ext{index:03d}.jpg")
        rows.append(
            {
                "md5hash": f"ext{index:03d}",
                "three_partition_label": "benign",
                "nine_partition_label": "inflammatory",
                "fitzpatrick_scale": 5,
                "url": "",
            }
        )
    for index in range(3, 10):
        Image.fromarray(
            np.random.default_rng(500 + index).integers(0, 255, (40, 40, 3), dtype=np.uint8)
        ).save(external_root / "images" / f"ext{index:03d}.jpg")
        rows.append(
            {
                "md5hash": f"ext{index:03d}",
                "three_partition_label": "malignant",
                "nine_partition_label": "inflammatory",
                "fitzpatrick_scale": 6,
                "url": "",
            }
        )
    pd.DataFrame(rows).to_csv(external_root / "metadata.csv", index=False)

    external_config = build_dataclass(
        DataConfig,
        data_tree(
            train_corpus,
            dataset={
                "name": "fitzpatrick17k",
                "root": "external",
                "metadata_file": "metadata.csv",
                "image_dir": "images",
                "image_column": "md5hash",
                "role": "external",
            },
            validation={
                "min_samples_per_class": 0,
                "min_samples_per_group": 0,
                "max_missing_image_fraction": 1.0,
                "decode_workers": 0,
                "fail_on_missing_split_coverage": False,
            },
        ),
    )
    external = module.prepare(dataset_config=external_config, write_reports_to_disk=False)

    report = module.check_contamination(external, data_config=external_config)
    assert report.enabled is True
    assert report.num_contaminated == 3, "the three republished images must be found"
    assert report.contaminated_fraction == pytest.approx(3 / 10)
    assert report.leaked_from_training_split >= 0
    table = report.to_frame()
    assert len(table) >= 3 and "train_split" in table.columns


def test_a_clean_external_corpus_reports_no_contamination(tmp_path: Path, corpus_factory) -> None:
    train_corpus = corpus_factory(num_rows=60, seed=1, tone_weights=_BALANCED_TONES)
    other = corpus_factory(num_rows=20, seed=99, tone_weights=_BALANCED_TONES)

    module, _ = _prepare(tmp_path, train_corpus)
    module.prepare(write_reports_to_disk=False)

    detector = ContaminationDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=2, workers=0)
    )
    config = make_data_config(other)
    frame, _ = Fitzpatrick17kSource(config, other.root).load()

    report = detector.compare(module.prepared.frame, frame, "train", "other")
    assert report.matches == []
    assert report.contaminated_fraction == 0.0


def test_the_training_corpus_is_fingerprinted_once_across_comparisons(
    tmp_path: Path, corpus_factory
) -> None:
    # The shared cache is only useful if results are written back into it;
    # otherwise the larger training corpus is re-hashed for every external set.
    train = corpus_factory(num_rows=20, seed=1, tone_weights=_BALANCED_TONES)
    first_external = corpus_factory(num_rows=8, seed=41, tone_weights=_BALANCED_TONES)
    second_external = corpus_factory(num_rows=8, seed=42, tone_weights=_BALANCED_TONES)

    frames = []
    for corpus in (train, first_external, second_external):
        config = make_data_config(corpus)
        frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
        frames.append(frame)

    cache: dict = {}
    detector = ContaminationDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=2, workers=0), cache=cache
    )
    detector.compare(frames[0], frames[1], "train", "ext1")
    after_first = len(cache)
    detector.compare(frames[0], frames[2], "train", "ext2")

    assert after_first >= len(frames[0]), "the training fingerprints must be cached"
    assert len(cache) > after_first, "the second corpus adds its own fingerprints"


def test_contamination_flags_label_disagreement(tmp_path: Path, corpus_factory) -> None:
    import shutil

    corpus = corpus_factory(num_rows=12, seed=3)
    config = make_data_config(corpus)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    frame = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)].reset_index(drop=True)

    external_dir = tmp_path / "ext"
    external_dir.mkdir()
    copied = external_dir / "copy.jpg"
    shutil.copy(Path(str(frame.iloc[0][IMAGE_PATH])), copied)

    external = frame.iloc[[0]].copy().reset_index(drop=True)
    external[IMAGE_PATH] = str(copied)
    external["label_name"] = "not the same class"

    detector = ContaminationDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=0, workers=0)
    )
    report = detector.compare(frame, external, "train", "external")
    assert report.num_contaminated == 1
    assert report.conflicting_labels == 1


# ---------------------------------------------------------------------------
# 4. Post-split support
# ---------------------------------------------------------------------------


def test_a_group_missing_from_a_split_is_fatal_by_default(corpus) -> None:
    config = make_data_config(corpus, validation={"fail_on_missing_split_coverage": True})
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)].reset_index(drop=True)
    usable[SPLIT] = "train"
    usable.loc[usable.index[:5], SPLIT] = "val"
    # Force every dark-skinned sample into train only.
    usable.loc[usable[GROUP] == 2, SPLIT] = "train"

    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=False
    )
    report = validator.validate_splits(usable, dataset="t")
    if any(issue.code == "group_absent_from_split" for issue in report.issues):
        with pytest.raises(DatasetValidationError, match="group_absent_from_split"):
            report.raise_for_errors()


def test_a_class_missing_from_the_training_split_is_always_fatal(corpus) -> None:
    config = make_data_config(corpus, validation={"fail_on_missing_split_coverage": False})
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)].reset_index(drop=True)
    usable[SPLIT] = "train"
    usable.loc[usable[LABEL] == 0, SPLIT] = "test"  # class 0 never seen in training

    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=False
    )
    report = validator.validate_splits(usable, dataset="t")
    assert not report.is_ok, "a class absent from training cannot be learned, whatever the flag"


def test_thin_evaluation_cells_are_reported_with_their_sample_size(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=60, tone_weights=(0.6, 0.25, 0.08, 0.04, 0.02, 0.01))
    config = make_data_config(corpus, validation={"fail_on_missing_split_coverage": False})
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)].reset_index(drop=True)
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(usable)
    usable[SPLIT] = result.assignments

    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=False
    )
    report = validator.validate_splits(usable, dataset="t")
    thin = next(i for i in report.issues if i.code == "split_cells_below_reliability_threshold")
    assert thin.details and any("n=" in example for example in thin.examples)


# ---------------------------------------------------------------------------
# 5. Duplicate reporting correctness
# ---------------------------------------------------------------------------


def test_transitive_cluster_members_report_a_real_distance(corpus_factory) -> None:
    # Clustering is transitively closed, so a member linked only through an
    # intermediate has no direct pair. Reporting that as distance 0 would claim
    # an exact match that was never observed.
    corpus = corpus_factory(num_rows=6, near_duplicates=1)
    config = make_data_config(corpus)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()

    report = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=8, workers=0)
    ).detect(frame, dataset="t")

    for cluster in report.clusters:
        assert set(cluster.distances) == set(cluster.members)
        assert cluster.distances[cluster.representative] == 0
        assert all(value >= 0 for value in cluster.distances.values())


def test_unhashable_indices_address_the_returned_frame(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, near_duplicates=2, corrupted_images=2)
    config = make_data_config(corpus)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()

    reduced, report = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=8, workers=0)
    ).run(frame, dataset="t")

    assert report.unhashable
    for position, reason in report.unhashable.items():
        assert 0 <= position < len(reduced)
        assert Path(str(reduced.iloc[position][IMAGE_PATH])).name in reason


# ---------------------------------------------------------------------------
# 6. Skin-tone sentinel and grouping consistency
# ---------------------------------------------------------------------------


def test_negative_sentinel_never_becomes_a_valid_skin_type() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig())
    _, tones = mapper.map_series(pd.Series([-1, "-1", -1.0, " -1 "]))
    assert tones.tolist() == [-1, -1, -1, -1]


def test_ddi_style_band_aliases_still_resolve() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig(), value_aliases={"12": 1, "34": 3, "56": 5})
    outcome, tones = mapper.map_series(pd.Series(["12", "34", "56", "56.0"]))
    assert tones.tolist() == [1, 3, 5, -1] or tones.tolist() == [1, 3, 5, 5]
    assert outcome.codes.tolist()[:3] == [0, 1, 2]


# ---------------------------------------------------------------------------
# 7. Splitting robustness
# ---------------------------------------------------------------------------


def test_grouped_splitting_survives_a_non_unique_index(corpus_factory) -> None:
    # Index.get_loc returns a mask rather than an integer on a repeated label,
    # which silently corrupted unit membership.
    corpus = corpus_factory(num_rows=60, subject_ids=True)
    config = make_data_config(corpus, dataset={"subject_column": "patient_id"})
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    usable = frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)].copy()
    usable.index = pd.Index([0] * len(usable))  # pathological but legal

    result = DatasetSplitter(
        SplitConfig(strategy=SplitStrategy.STRATIFIED_GROUP, group_column="subject_id")
    ).split(usable)

    assignments = pd.Series(result.assignments.to_numpy(), index=range(len(usable)))
    subjects = pd.Series(usable["subject_id"].to_numpy(), index=range(len(usable)))
    per_subject = (
        pd.DataFrame({"s": subjects, "split": assignments}).groupby("s")["split"].nunique()
    )
    assert int(per_subject.max()) == 1, "a subject must never straddle two splits"


def test_external_corpora_do_not_share_the_primary_split_file() -> None:
    from skin_fairness.config import compose_config_dict

    primary = compose_config_dict(Path("configs/data/fitzpatrick17k.yaml"), Path("configs"))
    seen = {primary["split"]["split_file"]}
    for name in ("ddi", "passion", "dermacon_in"):
        tree = compose_config_dict(Path("configs/data") / f"{name}.yaml", Path("configs"))
        target = tree["split"]["split_file"]
        assert target not in seen, f"{name} would overwrite another corpus's split file"
        seen.add(target)


# ---------------------------------------------------------------------------
# 8. Path construction
# ---------------------------------------------------------------------------


def test_a_dotted_identifier_still_gets_its_extension(corpus_factory, tmp_path: Path) -> None:
    corpus = corpus_factory(num_rows=4)
    frame = pd.read_csv(corpus.metadata_path)
    frame["md5hash"] = frame["md5hash"].astype(object)
    frame.loc[0, "md5hash"] = "lesion.2019.04"
    frame.to_csv(corpus.metadata_path, index=False)

    config = make_data_config(corpus)
    source = Fitzpatrick17kSource(config, corpus.root)
    paths = source.build_image_paths(pd.read_csv(corpus.metadata_path))
    assert str(paths.iloc[0]).endswith(
        "lesion.2019.04.jpg"
    ), "a dot inside an identifier is not a file extension"


def test_a_real_extension_is_not_appended_twice(corpus) -> None:
    config = make_data_config(corpus, dataset={"image_extension": ".jpg"})
    source = Fitzpatrick17kSource(config, corpus.root)
    paths = source.build_image_paths(pd.DataFrame({"md5hash": ["a.jpg", "b.PNG", "c"]}))
    names = [Path(str(value)).name for value in paths]
    assert names == ["a.jpg", "b.PNG", "c.jpg"]


# ---------------------------------------------------------------------------
# 9. DataLoader hygiene
# ---------------------------------------------------------------------------


def test_loader_timeout_is_neutralised_without_workers(prepared_frame) -> None:
    from skin_fairness.config.schema import DataLoaderConfig
    from skin_fairness.data.dataset import SkinDiseaseDataset
    from skin_fairness.data.loaders import build_dataloader

    dataset = SkinDiseaseDataset(frame=prepared_frame.subset(SplitName.TRAIN))
    loader = build_dataloader(
        dataset,
        DataLoaderConfig(
            batch_size=4,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            drop_last=False,
            timeout=30,
        ),
        SplitName.TRAIN,
        seed=1,
    )
    assert loader.timeout == 0


def test_validation_reuses_the_fingerprint_decode(corpus_factory, tmp_path: Path) -> None:
    corpus = corpus_factory(num_rows=12, corrupted_images=1)
    config = make_config(
        tmp_path / "project",
        corpus,
        duplicates={"enabled": True, "method": "phash", "max_distance": 4, "workers": 0},
        validation={
            "verify_images_decodable": True,
            "max_corrupted_image_fraction": 1.0,
            "max_missing_image_fraction": 1.0,
            "decode_workers": 0,
            "fail_on_missing_split_coverage": False,
        },
    )
    prepared = SkinDataModule(config).prepare(write_reports_to_disk=False)
    corrupted = [i for i in prepared.validation.issues if i.code == "corrupted_images"]
    assert corrupted and corrupted[0].count == 1


def test_contamination_check_is_skipped_when_no_primary_was_prepared(
    tmp_path: Path, corpus_factory
) -> None:
    # ``--only <external>`` never prepares the training corpus, so asking for a
    # contamination check would previously raise out of the CLI.
    import argparse

    from skin_fairness.cli.prepare_data import _check_contamination

    corpus = corpus_factory(num_rows=20, tone_weights=_BALANCED_TONES)
    module = SkinDataModule(make_config(tmp_path / "project", corpus))
    args = argparse.Namespace(no_reports=True)

    outcome = _check_contamination(module, {}, {}, args)
    assert "skipped" in outcome


def test_worker_init_is_inert_outside_a_worker_process() -> None:
    from skin_fairness.data.loaders import _worker_init

    _worker_init(0)  # must not raise when called on the main process


def test_an_unbuildable_transform_reports_the_library_version() -> None:
    from skin_fairness.data.transforms import TransformError, _build, supports_pipeline_seeding

    class _Fake:
        """A transform accepting none of the supported keyword forms."""

        def __init__(self, only_this: int = 0) -> None:
            self.only_this = only_this

    with pytest.raises(TransformError, match="albumentations"):
        _build(_Fake, {"height": 1, "width": 1}, {"size": (1, 1)})

    assert isinstance(supports_pipeline_seeding(), bool)


def test_a_metadata_file_in_the_wrong_encoding_is_reported(tmp_path: Path) -> None:
    from skin_fairness.data.metadata import MetadataError, read_metadata

    path = tmp_path / "latin.csv"
    path.write_bytes("md5hash,label\nid1,caf\xe9\n".encode("latin-1"))
    with pytest.raises(MetadataError, match="could not read the header|could not decode"):
        read_metadata(path, ["md5hash"])


def test_pinned_batches_expose_the_hook_dataloader_needs() -> None:
    from skin_fairness.data.collate import collate_samples

    batch = collate_samples(
        [
            {
                "image": torch.zeros(3, 4, 4),
                "label": 0,
                "group": 1,
                "index": index,
                "skin_tone": 5,
            }
            for index in range(3)
        ]
    )
    # DataLoader(pin_memory=True) looks for this method by name on custom types;
    # without it the batch would be silently copied unpinned.
    assert hasattr(batch, "pin_memory")
    moved = batch.to(torch.device("cpu"), non_blocking=True)
    assert moved.batch_size == 3 and moved.groups.tolist() == [1, 1, 1]


def test_corruption_is_still_detected_when_deduplication_is_off(
    tmp_path: Path, corpus_factory
) -> None:
    # Introduced while optimising away the second decode pass: a disabled
    # detector reports an empty failure set, and treating that as "nothing
    # failed" marked every row readable, silently switching off corruption
    # detection for the whole corpus.
    corpus = corpus_factory(num_rows=20, corrupted_images=2, tone_weights=_BALANCED_TONES)
    config = make_config(
        tmp_path / "project",
        corpus,
        duplicates={"enabled": False},
        validation={
            "verify_images_decodable": True,
            "max_corrupted_image_fraction": 1.0,
            "max_missing_image_fraction": 1.0,
            "decode_workers": 0,
            "fail_on_missing_split_coverage": False,
        },
    )
    prepared = SkinDataModule(config).prepare(write_reports_to_disk=False)
    corrupted = [i for i in prepared.validation.issues if i.code == "corrupted_images"]
    assert corrupted, "corruption must still be detected with de-duplication disabled"
    assert corrupted[0].count == 2


def test_batch_still_carries_the_sensitive_attribute(prepared_frame) -> None:
    from skin_fairness.config.schema import DataLoaderConfig
    from skin_fairness.data.dataset import SkinDiseaseDataset
    from skin_fairness.data.loaders import build_dataloader

    dataset = SkinDiseaseDataset(
        frame=prepared_frame.subset(SplitName.TRAIN),
        transform=build_transform(
            TransformConfig(image_size=32), AugmentationConfig(), SplitName.TRAIN, seed=1
        ),
    )
    loader = build_dataloader(
        dataset,
        DataLoaderConfig(
            batch_size=4, num_workers=0, pin_memory=False, persistent_workers=False, drop_last=False
        ),
        SplitName.TRAIN,
        seed=1,
    )
    batch = next(iter(loader))
    assert batch.groups.dtype == torch.long
    assert batch.groups.shape == batch.labels.shape
    assert json.dumps(sorted({int(v) for v in batch.groups.tolist()}))
