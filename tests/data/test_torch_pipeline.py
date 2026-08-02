"""Tests for transforms, the Dataset, collation, samplers and DataLoaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from skin_fairness.config.schema import (
    AugmentationConfig,
    DataLoaderConfig,
    SamplerConfig,
    TransformConfig,
)
from skin_fairness.data.collate import Batch, CollateError, collate_samples
from skin_fairness.data.dataset import ImageLoadError, SkinDiseaseDataset, load_rgb_image
from skin_fairness.data.loaders import LoaderError, build_dataloader
from skin_fairness.data.samplers import (
    SamplerError,
    build_sampler,
    compute_sample_weights,
    describe_weights,
)
from skin_fairness.data.transforms import (
    albumentations_version,
    build_transform,
    build_transforms,
    describe_transform,
)
from skin_fairness.enums import ResizeMode, SamplerName, SplitName

# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------


def _rgb(size: int = 96) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (size, size + 20, 3), dtype=np.uint8)


def test_every_split_produces_the_configured_resolution() -> None:
    transforms = TransformConfig(image_size=48)
    for split in SplitName:
        pipeline = build_transform(transforms, AugmentationConfig(), split)
        tensor = pipeline(image=_rgb())["image"]
        assert tensor.shape == (3, 48, 48)
        assert tensor.dtype == torch.float32


@pytest.mark.parametrize(
    "mode",
    [
        ResizeMode.RESIZE,
        ResizeMode.RESIZE_CROP,
        ResizeMode.RANDOM_RESIZED_CROP,
        ResizeMode.CENTER_CROP,
    ],
)
def test_every_resize_mode_builds_and_produces_the_right_shape(mode: ResizeMode) -> None:
    transforms = TransformConfig(image_size=32, resize_mode=mode, eval_resize_mode=mode)
    tensor = build_transform(transforms, AugmentationConfig(), SplitName.TRAIN)(image=_rgb())[
        "image"
    ]
    assert tensor.shape == (3, 32, 32)


def test_evaluation_pipelines_are_deterministic() -> None:
    pipeline = build_transform(TransformConfig(image_size=32), AugmentationConfig(), SplitName.VAL)
    image = _rgb()
    assert torch.allclose(pipeline(image=image)["image"], pipeline(image=image)["image"])


def test_training_pipeline_is_stochastic() -> None:
    augmentation = AugmentationConfig(horizontal_flip=0.5, vertical_flip=0.5, rotate_prob=0.5)
    pipeline = build_transform(TransformConfig(image_size=32), augmentation, SplitName.TRAIN)
    image = _rgb()
    outputs = [pipeline(image=image)["image"] for _ in range(12)]
    assert any(not torch.allclose(outputs[0], other) for other in outputs[1:])


def test_normalisation_uses_the_configured_statistics() -> None:
    transforms = TransformConfig(image_size=32, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    tensor = build_transform(transforms, AugmentationConfig(), SplitName.VAL)(
        image=np.full((64, 64, 3), 255, dtype=np.uint8)
    )["image"]
    assert torch.allclose(tensor, torch.ones_like(tensor), atol=1e-5)


def test_preserve_skin_tone_removes_every_chromatic_stage() -> None:
    augmentation = AugmentationConfig(hsv_prob=1.0, rgb_shift_prob=1.0, preserve_skin_tone=True)
    stages = describe_transform(
        build_transform(TransformConfig(image_size=32), augmentation, SplitName.TRAIN)
    )
    joined = " ".join(stages)
    assert "HueSaturationValue" not in joined
    assert "RGBShift" not in joined
    assert augmentation.chromatic_enabled is False


def test_chromatic_stages_are_present_when_not_suppressed() -> None:
    augmentation = AugmentationConfig(hsv_prob=1.0, rgb_shift_prob=1.0)
    stages = " ".join(
        describe_transform(
            build_transform(TransformConfig(image_size=32), augmentation, SplitName.TRAIN)
        )
    )
    assert "HueSaturationValue" in stages and "RGBShift" in stages


def test_all_augmentations_enabled_still_builds_and_runs() -> None:
    augmentation = AugmentationConfig(
        horizontal_flip=1.0,
        vertical_flip=1.0,
        rotate_prob=1.0,
        shift_scale_rotate_prob=1.0,
        brightness_contrast_prob=1.0,
        hsv_prob=1.0,
        rgb_shift_prob=1.0,
        blur_prob=1.0,
        noise_prob=1.0,
        coarse_dropout_prob=1.0,
        elastic_prob=1.0,
        grid_distortion_prob=1.0,
    )
    pipeline = build_transform(TransformConfig(image_size=32), augmentation, SplitName.TRAIN)
    assert pipeline(image=_rgb())["image"].shape == (3, 32, 32)


def test_all_augmentations_disabled_leaves_geometry_only() -> None:
    augmentation = AugmentationConfig(
        horizontal_flip=0.0,
        vertical_flip=0.0,
        rotate_prob=0.0,
        shift_scale_rotate_prob=0.0,
        brightness_contrast_prob=0.0,
        hsv_prob=0.0,
        rgb_shift_prob=0.0,
        blur_prob=0.0,
        noise_prob=0.0,
        coarse_dropout_prob=0.0,
    )
    stages = describe_transform(
        build_transform(TransformConfig(image_size=32), augmentation, SplitName.TRAIN)
    )
    assert len(stages) <= 4


def test_build_transforms_covers_every_split() -> None:
    pipelines = build_transforms(TransformConfig(image_size=32), AugmentationConfig())
    assert set(pipelines) == set(SplitName)


def test_the_albumentations_version_is_reported() -> None:
    assert albumentations_version() and albumentations_version() != "unknown"


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------


def test_loading_returns_rgb_in_the_right_order(tmp_path: Path) -> None:
    path = tmp_path / "red.png"
    array = np.zeros((8, 8, 3), dtype=np.uint8)
    array[..., 0] = 255
    Image.fromarray(array).save(path)

    loaded = load_rgb_image(path)
    assert loaded.shape == (8, 8, 3)
    assert loaded[0, 0].tolist() == [255, 0, 0], "channels must be RGB, not OpenCV's BGR"


def test_grayscale_and_rgba_sources_are_converted(tmp_path: Path) -> None:
    grey = tmp_path / "grey.png"
    Image.fromarray(np.full((8, 8), 100, dtype=np.uint8), mode="L").save(grey)
    assert load_rgb_image(grey).shape == (8, 8, 3)

    rgba = tmp_path / "rgba.png"
    Image.fromarray(np.full((8, 8, 4), 120, dtype=np.uint8), mode="RGBA").save(rgba)
    assert load_rgb_image(rgba).shape == (8, 8, 3)


def test_missing_and_corrupted_files_raise(tmp_path: Path) -> None:
    with pytest.raises(ImageLoadError, match="could not read image"):
        load_rgb_image(tmp_path / "absent.png")

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ImageLoadError, match="empty or missing"):
        load_rgb_image(empty)

    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image at all")
    with pytest.raises(ImageLoadError, match="could not decode"):
        load_rgb_image(broken)


def test_non_ascii_paths_are_readable(tmp_path: Path) -> None:
    path = tmp_path / "café_øre_日本.png"
    Image.fromarray(np.full((8, 8, 3), 60, dtype=np.uint8)).save(path)
    assert load_rgb_image(path).shape == (8, 8, 3)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _dataset(prepared, split: SplitName = SplitName.TRAIN, **kwargs) -> SkinDiseaseDataset:
    return SkinDiseaseDataset(
        frame=prepared.subset(split),
        transform=build_transform(TransformConfig(image_size=32), AugmentationConfig(), split),
        class_names=("benign", "malignant", "non-neoplastic"),
        group_names=("light", "medium", "dark"),
        split=split.value,
        **kwargs,
    )


def test_items_carry_the_sensitive_attribute(prepared_frame) -> None:
    dataset = _dataset(prepared_frame)
    item = dataset[0]
    assert set(item) == {"image", "label", "group", "index", "skin_tone"}
    assert item["image"].shape == (3, 32, 32)
    assert 0 <= item["group"] < 3
    assert 1 <= item["skin_tone"] <= 6


def test_negative_indices_wrap(prepared_frame) -> None:
    dataset = _dataset(prepared_frame)
    assert dataset[-1]["index"] == len(dataset) - 1


def test_out_of_range_index_raises(prepared_frame) -> None:
    dataset = _dataset(prepared_frame)
    with pytest.raises(IndexError, match="out of range"):
        _ = dataset[len(dataset)]


def test_counts_include_empty_categories(prepared_frame) -> None:
    dataset = _dataset(prepared_frame)
    assert set(dataset.class_counts()) == {"benign", "malignant", "non-neoplastic"}
    assert set(dataset.group_counts()) == {"light", "medium", "dark"}
    assert sum(dataset.class_counts().values()) == len(dataset)


def test_label_and_group_arrays_align_with_the_items(prepared_frame) -> None:
    dataset = _dataset(prepared_frame)
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        assert dataset[index]["label"] == int(dataset.labels[index])
        assert dataset[index]["group"] == int(dataset.groups[index])


def test_a_dataset_without_a_transform_returns_the_raw_array(prepared_frame) -> None:
    dataset = SkinDiseaseDataset(frame=prepared_frame.subset(SplitName.TRAIN), transform=None)
    assert isinstance(dataset[0]["image"], np.ndarray)


def test_unusable_rows_are_refused(prepared_frame) -> None:
    frame = prepared_frame.subset(SplitName.TRAIN).copy()
    frame.loc[0, "label"] = -1
    with pytest.raises(ValueError, match="unmapped diagnosis"):
        SkinDiseaseDataset(frame=frame)

    frame = prepared_frame.subset(SplitName.TRAIN).copy()
    frame.loc[0, "group"] = -1
    with pytest.raises(ValueError, match="unmapped skin-tone group"):
        SkinDiseaseDataset(frame=frame)


def test_a_table_missing_a_canonical_column_is_refused(prepared_frame) -> None:
    frame = prepared_frame.subset(SplitName.TRAIN).drop(columns=["group"])
    with pytest.raises(ValueError, match="missing required column"):
        SkinDiseaseDataset(frame=frame)


def test_a_broken_image_raises_with_actionable_context(prepared_frame, tmp_path: Path) -> None:
    frame = prepared_frame.subset(SplitName.TRAIN).copy()
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"nope")
    frame.loc[0, "image_path"] = str(broken)

    dataset = SkinDiseaseDataset(frame=frame, split="train")
    with pytest.raises(ImageLoadError, match="verify_images_decodable"):
        _ = dataset[0]


def test_non_strict_mode_substitutes_a_blank_image(prepared_frame, tmp_path: Path) -> None:
    frame = prepared_frame.subset(SplitName.TRAIN).copy()
    frame.loc[0, "image_path"] = str(tmp_path / "absent.jpg")
    dataset = SkinDiseaseDataset(frame=frame, strict=False)
    assert dataset[0]["image"].shape == (8, 8, 3)


def test_typed_sample_requires_a_transform(prepared_frame) -> None:
    with_transform = _dataset(prepared_frame)
    sample = with_transform.sample(0)
    assert isinstance(sample.image, torch.Tensor) and sample.index == 0

    without = SkinDiseaseDataset(frame=prepared_frame.subset(SplitName.TRAIN))
    with pytest.raises(TypeError, match="requires a transform"):
        without.sample(0)


def test_image_id_is_recoverable_from_a_position(prepared_frame) -> None:
    dataset = _dataset(prepared_frame)
    assert dataset.image_id(0) == dataset.frame.iloc[0]["image_id"]


# ---------------------------------------------------------------------------
# Collation
# ---------------------------------------------------------------------------


def _samples(count: int = 4, shape=(3, 8, 8)):
    return [
        {
            "image": torch.zeros(shape),
            "label": index % 3,
            "group": index % 2,
            "index": index,
            "skin_tone": index % 6 + 1,
        }
        for index in range(count)
    ]


def test_collation_stacks_every_field() -> None:
    batch = collate_samples(_samples(5))
    assert isinstance(batch, Batch)
    assert batch.batch_size == 5
    assert batch.images.shape == (5, 3, 8, 8)
    assert batch.labels.dtype == torch.long
    assert batch.groups.tolist() == [0, 1, 0, 1, 0]
    assert batch.skin_tones.tolist() == [1, 2, 3, 4, 5]


def test_batch_behaves_as_a_mapping() -> None:
    batch = collate_samples(_samples(2))
    assert set(batch) == {"images", "labels", "groups", "indices", "skin_tones"}
    assert torch.equal(batch["labels"], batch.labels)
    assert len(batch) == 5
    assert set(batch.as_dict()) == set(batch)


def test_unknown_batch_field_raises() -> None:
    with pytest.raises(KeyError, match="not a batch field"):
        _ = collate_samples(_samples(2))["nope"]


def test_batch_moves_between_devices() -> None:
    batch = collate_samples(_samples(2)).to(torch.device("cpu"))
    assert batch.images.device.type == "cpu"


def test_empty_batch_is_rejected() -> None:
    with pytest.raises(CollateError, match="empty list"):
        collate_samples([])


def test_missing_sample_key_is_rejected() -> None:
    with pytest.raises(CollateError, match="missing key"):
        collate_samples([{"image": torch.zeros(3, 4, 4), "label": 0}])


def test_non_tensor_image_is_rejected() -> None:
    samples = _samples(2)
    samples[0]["image"] = np.zeros((3, 8, 8))
    with pytest.raises(CollateError, match="not a tensor"):
        collate_samples(samples)


def test_inconsistent_image_shapes_are_rejected() -> None:
    samples = _samples(2)
    samples[1]["image"] = torch.zeros(3, 16, 16)
    with pytest.raises(CollateError, match="differing shapes"):
        collate_samples(samples)


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------


def _skewed(n_light: int = 90, n_dark: int = 10):
    labels = np.array([0] * n_light + [1] * n_dark, dtype=np.int64)
    groups = np.array([0] * n_light + [2] * n_dark, dtype=np.int64)
    return labels, groups


def test_random_sampling_returns_no_sampler() -> None:
    labels, groups = _skewed()
    assert build_sampler(labels, groups, SamplerConfig(name=SamplerName.RANDOM)) is None


@pytest.mark.parametrize(
    "name",
    [SamplerName.WEIGHTED_CLASS, SamplerName.GROUP_BALANCED, SamplerName.CLASS_GROUP_BALANCED],
)
def test_balancing_up_weights_the_rare_cell(name: SamplerName) -> None:
    labels, groups = _skewed()
    weights = compute_sample_weights(labels, groups, SamplerConfig(name=name))
    assert weights[-1] > weights[0], "the rarer cell must receive the larger weight"
    assert abs(float(weights.mean()) - 1.0) < 1e-9


def test_alpha_zero_reduces_to_uniform_weights() -> None:
    labels, groups = _skewed()
    weights = compute_sample_weights(
        labels, groups, SamplerConfig(name=SamplerName.GROUP_BALANCED, alpha=0.0)
    )
    assert np.allclose(weights, 1.0)


def test_alpha_one_equalises_the_expected_group_share() -> None:
    labels, groups = _skewed()
    config = SamplerConfig(name=SamplerName.GROUP_BALANCED, alpha=1.0)
    weights = compute_sample_weights(labels, groups, config)
    light = float(weights[groups == 0].sum())
    dark = float(weights[groups == 2].sum())
    assert abs(light - dark) < 1e-6


def test_intermediate_alpha_partially_corrects() -> None:
    labels, groups = _skewed()
    half = compute_sample_weights(
        labels, groups, SamplerConfig(name=SamplerName.GROUP_BALANCED, alpha=0.5)
    )
    full = compute_sample_weights(
        labels, groups, SamplerConfig(name=SamplerName.GROUP_BALANCED, alpha=1.0)
    )
    assert 1.0 < half.max() < full.max()


def test_sampler_is_reproducible_for_a_fixed_seed() -> None:
    from skin_fairness.utils.seed import make_generator

    labels, groups = _skewed()
    config = SamplerConfig(name=SamplerName.CLASS_GROUP_BALANCED)
    first = list(build_sampler(labels, groups, config, make_generator(5)))  # type: ignore[arg-type]
    second = list(build_sampler(labels, groups, config, make_generator(5)))  # type: ignore[arg-type]
    assert first == second


def test_mismatched_or_empty_inputs_are_rejected() -> None:
    with pytest.raises(SamplerError, match="same length"):
        compute_sample_weights(
            np.zeros(3, dtype=np.int64),
            np.zeros(2, dtype=np.int64),
            SamplerConfig(name=SamplerName.GROUP_BALANCED),
        )
    with pytest.raises(SamplerError, match="empty dataset"):
        compute_sample_weights(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            SamplerConfig(name=SamplerName.GROUP_BALANCED),
        )


def test_describe_weights_sums_to_one() -> None:
    labels, groups = _skewed()
    weights = compute_sample_weights(
        labels, groups, SamplerConfig(name=SamplerName.CLASS_GROUP_BALANCED)
    )
    shares = describe_weights(
        labels, groups, weights, ("benign", "malignant"), ("light", "medium", "dark")
    )
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    assert shares["benign | medium"] == 0.0


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------


_LOADER = DataLoaderConfig(
    batch_size=4,
    eval_batch_size=8,
    num_workers=0,
    pin_memory=False,
    persistent_workers=False,
    drop_last=False,
)


def test_loaders_produce_batches_for_every_split(prepared_frame) -> None:
    for split in SplitName:
        loader = build_dataloader(_dataset(prepared_frame, split), _LOADER, split, seed=1)
        batch = next(iter(loader))
        assert batch.images.ndim == 4
        assert batch.labels.shape == batch.groups.shape == batch.indices.shape


def test_evaluation_uses_the_evaluation_batch_size(prepared_frame) -> None:
    loader = build_dataloader(
        _dataset(prepared_frame, SplitName.VAL), _LOADER, SplitName.VAL, seed=1
    )
    assert next(iter(loader)).batch_size == 8


def test_evaluation_never_drops_the_incomplete_tail(prepared_frame) -> None:
    config = DataLoaderConfig(
        batch_size=4, num_workers=0, pin_memory=False, persistent_workers=False, drop_last=True
    )
    dataset = _dataset(prepared_frame, SplitName.TEST)
    loader = build_dataloader(dataset, config, SplitName.TEST, seed=1)
    assert sum(batch.batch_size for batch in loader) == len(dataset)


def test_training_honours_drop_last(prepared_frame) -> None:
    config = DataLoaderConfig(
        batch_size=4, num_workers=0, pin_memory=False, persistent_workers=False, drop_last=True
    )
    dataset = _dataset(prepared_frame, SplitName.TRAIN)
    loader = build_dataloader(dataset, config, SplitName.TRAIN, seed=1)
    assert all(batch.batch_size == 4 for batch in loader)


def test_worker_settings_are_neutralised_without_workers(prepared_frame) -> None:
    config = DataLoaderConfig(
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=False,
    )
    loader = build_dataloader(
        _dataset(prepared_frame, SplitName.TRAIN), config, SplitName.TRAIN, seed=1
    )
    assert loader.persistent_workers is False
    assert loader.prefetch_factor is None


def test_the_configured_sampler_is_attached_for_training(prepared_frame) -> None:
    loader = build_dataloader(
        _dataset(prepared_frame, SplitName.TRAIN),
        _LOADER,
        SplitName.TRAIN,
        sampler_config=SamplerConfig(name=SamplerName.CLASS_GROUP_BALANCED),
        seed=1,
    )
    assert type(loader.sampler).__name__ == "WeightedRandomSampler"


def test_training_order_is_reproducible(prepared_frame) -> None:
    def order() -> list:
        loader = build_dataloader(
            _dataset(prepared_frame, SplitName.TRAIN), _LOADER, SplitName.TRAIN, seed=13
        )
        return [i for batch in loader for i in batch.indices.tolist()]

    assert order() == order()


def test_an_empty_split_is_rejected(prepared_frame) -> None:
    empty = SkinDiseaseDataset(frame=prepared_frame.subset(SplitName.TRAIN).iloc[:0])
    with pytest.raises(LoaderError, match="contains no samples"):
        build_dataloader(empty, _LOADER, SplitName.TRAIN, seed=1)


def test_a_batch_size_larger_than_the_split_with_drop_last_is_rejected(prepared_frame) -> None:
    config = DataLoaderConfig(
        batch_size=10_000,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        drop_last=True,
    )
    with pytest.raises(LoaderError, match="no batch would ever be produced"):
        build_dataloader(_dataset(prepared_frame, SplitName.TRAIN), config, SplitName.TRAIN, seed=1)
