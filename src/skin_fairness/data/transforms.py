"""Albumentations pipelines for training, validation and test.

Three separate pipelines are built, all driven from YAML:

* **train** - stochastic augmentation on top of the configured geometry.
* **val** and **test** - deterministic geometry and normalisation only, so that
  a metric never moves because of augmentation noise.

Version compatibility
---------------------
Albumentations changed several transform signatures between 1.x and 2.x
(``RandomResizedCrop``, ``CoarseDropout``, ``GaussNoise``, ``ElasticTransform``).
Colab and a local environment routinely disagree on which is installed, and a
silent ``TypeError`` deep inside a DataLoader worker is an unpleasant way to
discover that.  :func:`_build` therefore inspects each transform's actual
signature and supplies whichever keyword form it accepts, so one configuration
works on both major versions.

Reproducibility
---------------
Albumentations 2.x does **not** draw from :mod:`random` or :mod:`numpy.random`.
Each ``Compose`` owns private generators, so seeding the global RNGs - which is
what :func:`~skin_fairness.utils.seed.seed_worker` does - leaves augmentation
completely unseeded, and two runs of the same configuration silently see
different augmented images.

:func:`build_transform` therefore passes an explicit ``seed`` to ``Compose``
where the installed version supports it, and :func:`reseed_pipeline` lets the
DataLoader give each worker its own stream. Under 1.x, which has no ``seed``
argument and does draw from the global RNGs, seeding the globals remains
sufficient and both paths are exercised.

Fairness note
-------------
Hue and saturation jitter perturb skin pigmentation - the very attribute this
project measures fairness across. Setting
``data.augmentation.preserve_skin_tone: true`` disables every chromatic
transform while retaining brightness and contrast, which model illumination
rather than pigmentation.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Mapping, Optional

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

from skin_fairness.config.schema import AugmentationConfig, TransformConfig
from skin_fairness.enums import ResizeMode, SplitName
from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger
from skin_fairness.utils.seed import derive_seed

__all__ = [
    "TransformError",
    "supports_pipeline_seeding",
    "reseed_pipeline",
    "build_transform",
    "build_transforms",
    "describe_transform",
    "albumentations_version",
]

_LOGGER = get_logger(__name__)

#: Interpolation names accepted in YAML, mapped to OpenCV flags.
_INTERPOLATION: Mapping[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "bilinear": cv2.INTER_LINEAR,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
    "lanczos": cv2.INTER_LANCZOS4,
}


class TransformError(SkinFairnessError):
    """Raised when an augmentation pipeline cannot be constructed."""


def albumentations_version() -> str:
    """Return the installed Albumentations version.

    Returns:
        The version string, recorded in every dataset report so a pipeline can
        be reproduced against the library that produced it.
    """
    return str(getattr(A, "__version__", "unknown"))


def _accepts(transform: type, *names: str) -> bool:
    """Report whether a transform's constructor accepts all named keywords.

    Args:
        transform: The Albumentations transform class.
        *names: Keyword names to test.

    Returns:
        ``True`` when every name appears in the constructor signature.
    """
    try:
        parameters = inspect.signature(transform).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return False
    return all(name in parameters for name in names)


def _build(transform: type, *candidates: Dict[str, Any]) -> A.BasicTransform:
    """Instantiate a transform using the first keyword form it accepts.

    Args:
        transform: The Albumentations transform class.
        *candidates: Keyword dictionaries in preference order.

    Returns:
        The constructed transform.

    Raises:
        TransformError: If no candidate matches the installed signature, which
            means Albumentations changed the API again and this module needs a
            new candidate rather than the caller needing a different config.
    """
    for keywords in candidates:
        if _accepts(transform, *[name for name in keywords if name != "p"]):
            built: A.BasicTransform = transform(**keywords)
            return built
    raise TransformError(
        f"{transform.__name__} in albumentations {albumentations_version()} accepts none of the "
        f"supported keyword forms {[sorted(item) for item in candidates]}. "
        "Pin albumentations>=1.4,<3 or extend skin_fairness.data.transforms."
    )


def _interpolation(name: str) -> int:
    """Resolve an interpolation name to an OpenCV flag.

    Args:
        name: Interpolation name from ``data.transforms.interpolation``.

    Returns:
        The corresponding OpenCV constant.

    Raises:
        TransformError: If the name is unknown.
    """
    try:
        return _INTERPOLATION[name.lower()]
    except KeyError as error:
        raise TransformError(
            f"unsupported interpolation {name!r}; expected one of {sorted(_INTERPOLATION)}"
        ) from error


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def _geometry(config: TransformConfig, mode: ResizeMode, training: bool) -> list[A.BasicTransform]:
    """Build the deterministic geometry stage.

    Args:
        config: Geometry and normalisation settings.
        mode: Resize strategy to apply.
        training: Whether this is the training pipeline. Random resized cropping
            is only meaningful during training and is replaced by its
            deterministic equivalent otherwise.

    Returns:
        The ordered geometry transforms.
    """
    size = config.image_size
    interpolation = _interpolation(config.interpolation)

    if mode is ResizeMode.RANDOM_RESIZED_CROP and training:
        return [
            _build(
                A.RandomResizedCrop,
                {
                    "size": (size, size),
                    "scale": (config.scale_min, config.scale_max),
                    "interpolation": interpolation,
                    "p": 1.0,
                },
                {
                    "height": size,
                    "width": size,
                    "scale": (config.scale_min, config.scale_max),
                    "interpolation": interpolation,
                    "p": 1.0,
                },
            )
        ]

    if mode in (ResizeMode.RESIZE_CROP, ResizeMode.RANDOM_RESIZED_CROP):
        return [
            _build(
                A.SmallestMaxSize,
                {"max_size": config.resize_size, "interpolation": interpolation, "p": 1.0},
            ),
            _build(A.CenterCrop, {"height": size, "width": size, "p": 1.0}),
        ]

    if mode is ResizeMode.CENTER_CROP:
        return [_build(A.CenterCrop, {"height": size, "width": size, "p": 1.0})]

    return [_build(A.Resize, {"height": size, "width": size, "interpolation": interpolation})]


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------


def _spatial(augmentation: AugmentationConfig) -> list[A.BasicTransform]:
    """Build the orientation and affine augmentations.

    Args:
        augmentation: Augmentation strengths.

    Returns:
        The enabled spatial transforms. Full dihedral flipping is appropriate
        here because a skin lesion has no canonical orientation.
    """
    stages: list[A.BasicTransform] = []
    if augmentation.horizontal_flip > 0:
        stages.append(A.HorizontalFlip(p=augmentation.horizontal_flip))
    if augmentation.vertical_flip > 0:
        stages.append(A.VerticalFlip(p=augmentation.vertical_flip))
    if augmentation.rotate_prob > 0 and augmentation.rotate_limit > 0:
        stages.append(
            _build(
                A.Rotate,
                {
                    "limit": augmentation.rotate_limit,
                    "border_mode": cv2.BORDER_REFLECT_101,
                    "p": augmentation.rotate_prob,
                },
            )
        )
    if augmentation.shift_scale_rotate_prob > 0:
        stages.append(
            _build(
                A.Affine,
                {
                    "translate_percent": (-augmentation.shift_limit, augmentation.shift_limit),
                    "scale": (1.0 - augmentation.scale_limit, 1.0 + augmentation.scale_limit),
                    "rotate": (0.0, 0.0),
                    "border_mode": cv2.BORDER_REFLECT_101,
                    "p": augmentation.shift_scale_rotate_prob,
                },
                {
                    "translate_percent": (-augmentation.shift_limit, augmentation.shift_limit),
                    "scale": (1.0 - augmentation.scale_limit, 1.0 + augmentation.scale_limit),
                    "rotate": (0.0, 0.0),
                    "mode": cv2.BORDER_REFLECT_101,
                    "p": augmentation.shift_scale_rotate_prob,
                },
            )
        )
    if augmentation.elastic_prob > 0:
        stages.append(A.ElasticTransform(p=augmentation.elastic_prob))
    if augmentation.grid_distortion_prob > 0:
        stages.append(A.GridDistortion(p=augmentation.grid_distortion_prob))
    return stages


def _photometric(augmentation: AugmentationConfig) -> list[A.BasicTransform]:
    """Build the photometric augmentations.

    Args:
        augmentation: Augmentation strengths.

    Returns:
        The enabled photometric transforms. Chromatic transforms - which shift
        skin pigmentation itself - are omitted entirely when
        ``preserve_skin_tone`` is set.
    """
    stages: list[A.BasicTransform] = []

    if augmentation.brightness_contrast_prob > 0:
        stages.append(
            A.RandomBrightnessContrast(
                brightness_limit=augmentation.brightness_limit,
                contrast_limit=augmentation.contrast_limit,
                p=augmentation.brightness_contrast_prob,
            )
        )

    if not augmentation.preserve_skin_tone:
        if augmentation.hsv_prob > 0:
            stages.append(
                A.HueSaturationValue(
                    hue_shift_limit=augmentation.hue_shift_limit,
                    sat_shift_limit=augmentation.saturation_shift_limit,
                    val_shift_limit=augmentation.value_shift_limit,
                    p=augmentation.hsv_prob,
                )
            )
        if augmentation.rgb_shift_prob > 0:
            stages.append(
                A.RGBShift(
                    r_shift_limit=augmentation.rgb_shift_limit,
                    g_shift_limit=augmentation.rgb_shift_limit,
                    b_shift_limit=augmentation.rgb_shift_limit,
                    p=augmentation.rgb_shift_prob,
                )
            )
    elif augmentation.hsv_prob > 0 or augmentation.rgb_shift_prob > 0:
        _LOGGER.info(
            "preserve_skin_tone is enabled: hue/saturation and RGB-shift augmentation are "
            "disabled so that skin pigmentation is left unmodified"
        )

    if augmentation.blur_prob > 0:
        stages.append(
            _build(
                A.GaussianBlur,
                {"blur_limit": (3, augmentation.blur_limit), "p": augmentation.blur_prob},
            )
        )

    if augmentation.noise_prob > 0:
        limit = float(augmentation.noise_std_limit)
        stages.append(
            _build(
                A.GaussNoise,
                {"std_range": (limit / 2.0, max(limit, 1e-3)), "p": augmentation.noise_prob},
                {
                    "var_limit": ((limit * 255.0) ** 2 / 4.0, (limit * 255.0) ** 2),
                    "p": augmentation.noise_prob,
                },
            )
        )

    return stages


def _occlusion(augmentation: AugmentationConfig, image_size: int) -> list[A.BasicTransform]:
    """Build the coarse-dropout occlusion augmentation.

    Args:
        augmentation: Augmentation strengths.
        image_size: Network input resolution, used to convert the fractional
            hole size into pixels for the 1.x signature.

    Returns:
        The occlusion transform, or an empty list when it is disabled.
    """
    if augmentation.coarse_dropout_prob <= 0:
        return []

    holes = augmentation.coarse_dropout_holes
    fraction = augmentation.coarse_dropout_size
    pixels = max(1, int(round(fraction * image_size)))

    return [
        _build(
            A.CoarseDropout,
            {
                "num_holes_range": (1, holes),
                "hole_height_range": (fraction / 2.0, fraction),
                "hole_width_range": (fraction / 2.0, fraction),
                "p": augmentation.coarse_dropout_prob,
            },
            {
                "max_holes": holes,
                "max_height": pixels,
                "max_width": pixels,
                "p": augmentation.coarse_dropout_prob,
            },
        )
    ]


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------


def supports_pipeline_seeding() -> bool:
    """Report whether the installed Albumentations accepts an explicit seed.

    Returns:
        ``True`` for 2.x, where ``Compose`` owns private generators that must be
        seeded directly. ``False`` for 1.x, where transforms draw from the global
        :mod:`random` and :mod:`numpy.random` streams that
        :func:`~skin_fairness.utils.seed.seed_worker` already seeds.
    """
    return "seed" in inspect.signature(A.Compose.__init__).parameters


def reseed_pipeline(pipeline: Optional[A.Compose], seed: int) -> None:
    """Reseed a pipeline's private random state in place.

    Called from the DataLoader's worker initialiser so that each worker draws an
    independent but reproducible augmentation stream. Without it, every worker
    would replay the same sequence and the effective augmentation diversity
    would silently drop by a factor of ``num_workers``.

    Args:
        pipeline: The pipeline to reseed. ``None`` is ignored.
        seed: Non-negative seed.
    """
    if pipeline is None:
        return
    setter = getattr(pipeline, "set_random_seed", None)
    if callable(setter):
        setter(int(seed) % (2**31 - 1))


def build_transform(
    transforms: TransformConfig,
    augmentation: AugmentationConfig,
    split: SplitName,
    *,
    seed: Optional[int] = None,
) -> A.Compose:
    """Build the Albumentations pipeline for one split.

    Args:
        transforms: Geometry and normalisation settings.
        augmentation: Augmentation strengths, applied only for the training
            split.
        split: Which pipeline to build.
        seed: Seed for the pipeline's private random state. Supplying it is what
            makes augmentation reproducible under Albumentations 2.x; omitting
            it leaves the library to choose its own seed and the run becomes
            irreproducible.

    Returns:
        A composed pipeline that accepts ``image=<HxWx3 uint8 RGB array>`` and
        returns a normalised ``CHW`` float tensor.

    Raises:
        TransformError: If a transform cannot be constructed against the
            installed Albumentations version.
    """
    training = split is SplitName.TRAIN
    mode = transforms.resize_mode if training else transforms.eval_resize_mode

    stages: List[A.BasicTransform] = list(_geometry(transforms, mode, training))
    if training:
        stages.extend(_spatial(augmentation))
        stages.extend(_photometric(augmentation))
        stages.extend(_occlusion(augmentation, transforms.image_size))

    stages.append(
        A.Normalize(
            mean=tuple(transforms.mean),
            std=tuple(transforms.std),
            max_pixel_value=255.0,
        )
    )
    stages.append(ToTensorV2())

    keywords: Dict[str, Any] = {}
    if seed is not None and supports_pipeline_seeding():
        keywords["seed"] = int(seed) % (2**31 - 1)

    _LOGGER.debug(
        "Built %s pipeline with %d stage(s) at %dpx (albumentations %s, seeded=%s)",
        split.value,
        len(stages),
        transforms.image_size,
        albumentations_version(),
        bool(keywords),
    )
    return A.Compose(stages, **keywords)


def build_transforms(
    transforms: TransformConfig,
    augmentation: AugmentationConfig,
    *,
    seed: Optional[int] = None,
) -> Dict[SplitName, A.Compose]:
    """Build the pipelines for all three splits.

    Args:
        transforms: Geometry and normalisation settings.
        augmentation: Augmentation strengths.
        seed: Base seed. Each split receives its own derived sub-seed, so the
            training stream cannot accidentally mirror the evaluation one.

    Returns:
        A mapping from split to pipeline. Validation and test share identical
        settings but are built separately, so that test-time augmentation can
        later be enabled for one without disturbing the other.
    """
    return {
        split: build_transform(
            transforms,
            augmentation,
            split,
            seed=None if seed is None else derive_seed(seed, "transform", split.value),
        )
        for split in SplitName
    }


def describe_transform(pipeline: A.Compose) -> list[str]:
    """Summarise a pipeline as readable lines.

    Args:
        pipeline: A pipeline built by :func:`build_transform`.

    Returns:
        One line per stage, naming the transform and its probability, for the
        dataset report and the run log.
    """
    lines: list[str] = []
    for stage in pipeline.transforms:
        probability = getattr(stage, "p", None)
        suffix = f" (p={probability})" if probability is not None else ""
        lines.append(f"{type(stage).__name__}{suffix}")
    return lines


def apply_transform(pipeline: Optional[A.Compose], image: np.ndarray) -> Any:
    """Apply a pipeline to a single image.

    Args:
        pipeline: The pipeline, or ``None`` to return the image unchanged.
        image: An ``HxWx3`` uint8 RGB array.

    Returns:
        The transformed image: a ``CHW`` float tensor when a pipeline is given,
        otherwise the input array.
    """
    if pipeline is None:
        return image
    return pipeline(image=image)["image"]


#: Callable signature a dataset expects from a transform.
TransformCallable = Callable[[np.ndarray], Any]
