"""Error-path tests for the image decoder and the contamination detector.

These cover the branches that only fire on malformed input or degenerate
corpora - exactly the paths that are never exercised by a happy-path run and
are therefore where silent misbehaviour survives longest.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from skin_fairness.config.schema import DuplicateConfig
from skin_fairness.data.columns import GROUP_NAME, IMAGE_ID, IMAGE_PATH, LABEL_NAME
from skin_fairness.data.contamination import (
    ContaminationDetector,
    ContaminationMatch,
    ContaminationReport,
    summarise_contamination,
)
from skin_fairness.data.imageio import (
    IMAGE_SUFFIXES,
    ImageLoadError,
    decode_image,
    image_fingerprint_key,
    read_grayscale,
    verify_image,
)
from skin_fairness.enums import ImageHashMethod

# ---------------------------------------------------------------------------
# imageio
# ---------------------------------------------------------------------------


def _write(path: Path, array: np.ndarray) -> Path:
    """Encode an array to disk with OpenCV.

    Args:
        path: Destination file.
        array: Image array in OpenCV channel order.

    Returns:
        The path written.
    """
    ok, buffer = cv2.imencode(path.suffix or ".png", array)
    assert ok
    path.write_bytes(buffer.tobytes())
    return path


def test_single_channel_images_are_expanded_to_rgb(tmp_path: Path) -> None:
    path = _write(tmp_path / "grey.png", np.full((8, 8), 90, dtype=np.uint8))
    decoded = decode_image(path)
    assert decoded.shape == (8, 8, 3)
    assert decoded[0, 0].tolist() == [90, 90, 90]


def test_bgra_images_drop_their_alpha_channel(tmp_path: Path) -> None:
    array = np.zeros((8, 8, 4), dtype=np.uint8)
    array[..., 2] = 255  # red in BGR(A) order
    array[..., 3] = 128
    decoded = decode_image(_write(tmp_path / "rgba.png", array))
    assert decoded.shape == (8, 8, 3)
    assert decoded[0, 0].tolist() == [255, 0, 0]


def test_sixteen_bit_images_decode(tmp_path: Path) -> None:
    array = np.full((8, 8, 3), 4000, dtype=np.uint16)
    decoded = decode_image(_write(tmp_path / "deep.png", array))
    assert decoded.shape == (8, 8, 3)


def test_an_unreadable_path_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ImageLoadError, match="could not read image"):
        decode_image(tmp_path / "missing" / "nested" / "absent.png")


def test_an_empty_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(ImageLoadError, match="empty or missing"):
        decode_image(path)


def test_verify_returns_the_reason_rather_than_raising(tmp_path: Path) -> None:
    path = tmp_path / "junk.png"
    path.write_bytes(b"definitely not an image")
    reason = verify_image(path)
    assert reason is not None and "decode" in reason
    assert verify_image(_write(tmp_path / "ok.png", np.zeros((4, 4, 3), np.uint8))) is None


def test_grayscale_reduction_produces_the_requested_size(tmp_path: Path) -> None:
    path = _write(tmp_path / "big.png", np.zeros((64, 48, 3), np.uint8))
    reduced = read_grayscale(path, 8)
    assert reduced.shape == (8, 8)
    assert reduced.dtype == np.float64


def test_the_fingerprint_key_tracks_file_content(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.png", np.zeros((8, 8, 3), np.uint8))
    first = image_fingerprint_key(path)
    _write(path, np.full((16, 16, 3), 200, np.uint8))
    assert first is not None and image_fingerprint_key(path) != first


def test_the_fingerprint_key_is_none_for_a_missing_file(tmp_path: Path) -> None:
    assert image_fingerprint_key(tmp_path / "absent.png") is None


def test_the_recognised_suffix_list_is_lowercase() -> None:
    assert all(suffix == suffix.lower() and suffix.startswith(".") for suffix in IMAGE_SUFFIXES)


def test_an_unsupported_channel_count_is_rejected(tmp_path: Path, monkeypatch) -> None:
    # OpenCV will not produce a 2-channel image from a normal file, so the guard
    # is exercised by forcing the decoder to return one.
    path = _write(tmp_path / "a.png", np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(
        "skin_fairness.data.imageio.cv2.imdecode",
        lambda *args, **kwargs: np.zeros((4, 4, 2), dtype=np.uint8),
    )
    with pytest.raises(ImageLoadError, match="unsupported channel count"):
        decode_image(path)


def test_an_unexpected_array_rank_is_rejected(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path / "a.png", np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(
        "skin_fairness.data.imageio.cv2.imdecode",
        lambda *args, **kwargs: np.zeros((2, 2, 2, 2), dtype=np.uint8),
    )
    with pytest.raises(ImageLoadError, match="unexpected array rank"):
        decode_image(path)


def test_a_trailing_singleton_channel_is_expanded(tmp_path: Path, monkeypatch) -> None:
    path = _write(tmp_path / "a.png", np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(
        "skin_fairness.data.imageio.cv2.imdecode",
        lambda *args, **kwargs: np.full((4, 4, 1), 77, dtype=np.uint8),
    )
    decoded = decode_image(path)
    assert decoded.shape == (4, 4, 3) and decoded[0, 0].tolist() == [77, 77, 77]


# ---------------------------------------------------------------------------
# contamination edge cases
# ---------------------------------------------------------------------------


def _frame(image_ids, paths) -> pd.DataFrame:
    """Build a minimal frame the detector can consume.

    Args:
        image_ids: Identifiers.
        paths: Image paths.

    Returns:
        A frame with the columns the detector reads.
    """
    return pd.DataFrame(
        {
            IMAGE_ID: list(image_ids),
            IMAGE_PATH: [str(path) for path in paths],
            LABEL_NAME: ["benign"] * len(image_ids),
            GROUP_NAME: ["light"] * len(image_ids),
        }
    )


def _detector() -> ContaminationDetector:
    return ContaminationDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=2, workers=0)
    )


def test_an_empty_corpus_yields_a_disabled_report() -> None:
    empty = _frame([], [])
    report = _detector().compare(empty, empty, "train", "external")
    assert report.enabled is False
    assert report.num_contaminated == 0
    assert report.contaminated_fraction == 0.0
    assert report.to_frame().empty


def test_an_entirely_unreadable_corpus_is_reported_not_crashed(tmp_path: Path) -> None:
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    frame = _frame(["a"], [broken])

    report = _detector().compare(frame, frame, "train", "external")
    assert report.enabled is True
    assert report.matches == []
    assert report.train_images == 0 and report.external_images == 0


def test_contaminated_fraction_handles_a_zero_denominator() -> None:
    report = ContaminationReport(
        train_dataset="t", external_dataset="e", enabled=True, method="phash", max_distance=2
    )
    assert report.contaminated_fraction == 0.0
    assert report.leaked_from_training_split == 0
    assert report.conflicting_labels == 0
    assert report.to_dict()["num_matches"] == 0


def test_the_summary_identifies_the_worst_corpus() -> None:
    def _report(name: str, matches: int, total: int) -> ContaminationReport:
        return ContaminationReport(
            train_dataset="train",
            external_dataset=name,
            enabled=True,
            method="phash",
            max_distance=2,
            train_images=100,
            external_images=total,
            matches=[
                ContaminationMatch(
                    external_index=index,
                    external_image_id=f"{name}{index}",
                    train_index=index,
                    train_image_id=f"t{index}",
                    train_split="train",
                    distance=0,
                )
                for index in range(matches)
            ],
        )

    summary = summarise_contamination(
        [_report("ddi", 1, 100), _report("passion", 20, 100), _report("dermacon_in", 0, 50)]
    )
    assert summary["worst_dataset"] == "passion"
    assert summary["worst_contaminated_fraction"] == pytest.approx(0.2)
    assert summary["any_contamination"] is True
    assert set(summary["per_dataset"]) == {"ddi", "passion", "dermacon_in"}


def test_the_summary_reports_a_clean_result() -> None:
    clean = ContaminationReport(
        train_dataset="train",
        external_dataset="ddi",
        enabled=True,
        method="phash",
        max_distance=2,
        train_images=10,
        external_images=10,
    )
    summary = summarise_contamination([clean])
    assert summary["any_contamination"] is False
    assert summary["worst_contaminated_fraction"] == 0.0


def test_a_match_without_a_split_column_still_records_a_split(tmp_path: Path) -> None:
    import shutil

    source = _write(
        tmp_path / "a.png", np.random.default_rng(0).integers(0, 255, (48, 48, 3), dtype=np.uint8)
    )
    copy = tmp_path / "b.png"
    shutil.copy(source, copy)

    train = _frame(["a"], [source])
    external = _frame(["b"], [copy])
    report = _detector().compare(train, external, "train", "external")

    assert report.num_contaminated == 1
    assert report.matches[0].train_split == "unknown"
    assert report.matches[0].label_agrees is True
