"""Tests for dataset provenance recording and the shared version manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from skin_fairness.data import SkinDataModule
from skin_fairness.data.provenance import (
    IDENTITY_FIELDS,
    DatasetProvenance,
    ProvenanceError,
    build_provenance,
    compare_provenance,
    compute_dataset_checksum,
    read_checksum_cache,
    read_manifest,
    sha256_file,
    write_checksum_cache,
    write_manifest,
)
from skin_fairness.enums import ChecksumMode

from .conftest import make_config

#: The six fields the manifest is required to carry for every dataset.
REQUIRED_FIELDS = (
    "dataset",
    "version",
    "download_date",
    "sha256",
    "image_count",
    "metadata_sha256",
)

_BALANCED_TONES = (0.25, 0.2, 0.2, 0.15, 0.1, 0.1)


def _image(path: Path, level: int, size: int = 16) -> Path:
    """Write a small solid-colour image.

    Args:
        path: Destination file.
        level: Grey level.
        size: Side length.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size, size, 3), level, dtype=np.uint8)).save(path)
    return path


# ---------------------------------------------------------------------------
# File and corpus checksums
# ---------------------------------------------------------------------------


def test_file_digest_matches_hashlib(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "a.bin"
    payload = b"some bytes"
    path.write_bytes(payload)
    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_digesting_a_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ProvenanceError, match="could not read"):
        sha256_file(tmp_path / "absent.bin")


def test_the_corpus_checksum_is_order_independent(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"{index}.png", 10 * index) for index in range(5)]
    forward, count, size, missing = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FULL)
    backward, *_ = compute_dataset_checksum(list(reversed(paths)), tmp_path, ChecksumMode.FULL)

    assert forward == backward, "the digest must not depend on metadata row order"
    assert count == 5 and missing == 0 and size > 0


def test_duplicate_paths_are_counted_once(tmp_path: Path) -> None:
    path = _image(tmp_path / "a.png", 40)
    single, count, _, _ = compute_dataset_checksum([path], tmp_path, ChecksumMode.FULL)
    repeated, repeated_count, _, _ = compute_dataset_checksum(
        [path, path, path], tmp_path, ChecksumMode.FULL
    )
    assert single == repeated and count == repeated_count == 1


def test_editing_one_image_changes_the_corpus_checksum(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"{index}.png", 20 * index) for index in range(4)]
    before, *_ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FULL)
    _image(paths[1], 250)
    after, *_ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FULL)
    assert before != after


def test_adding_an_image_changes_the_corpus_checksum(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"{index}.png", 20 * index) for index in range(3)]
    before, *_ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FULL)
    paths.append(_image(tmp_path / "extra.png", 99))
    after, count, _, _ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FULL)
    assert before != after and count == 4


def test_missing_files_are_counted_not_fatal(tmp_path: Path) -> None:
    present = [_image(tmp_path / f"{index}.png", 30 * index) for index in range(2)]
    digest, count, _, missing = compute_dataset_checksum(
        [*present, tmp_path / "ghost.png"], tmp_path, ChecksumMode.FULL
    )
    assert digest and count == 2 and missing == 1


def test_fast_mode_avoids_reading_contents_but_still_tracks_size(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"{index}.png", 20 * index) for index in range(3)]
    before, *_ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FAST)
    assert before

    # A different-sized file changes the fast digest.
    _image(paths[0], 5, size=64)
    after, *_ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FAST)
    assert before != after


def test_none_mode_skips_the_digest_but_still_counts(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"{index}.png", 20 * index) for index in range(3)]
    digest, count, size, missing = compute_dataset_checksum(paths, tmp_path, ChecksumMode.NONE)
    assert digest == "" and count == 3 and size > 0 and missing == 0


def test_the_checksum_cache_avoids_rereading_and_survives_round_trip(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"{index}.png", 20 * index) for index in range(4)]
    cache: dict = {}
    first, *_ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FULL, cache=cache)
    assert len(cache) == 4

    cache_file = tmp_path / "cache.json"
    write_checksum_cache(cache_file, cache)
    restored = read_checksum_cache(cache_file)
    assert restored == cache

    second, *_ = compute_dataset_checksum(paths, tmp_path, ChecksumMode.FULL, cache=restored)
    assert first == second


def test_an_unreadable_cache_file_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    assert read_checksum_cache(path) == {}
    assert read_checksum_cache(tmp_path / "absent.json") == {}


def test_the_cache_key_tracks_file_content(tmp_path: Path) -> None:
    path = _image(tmp_path / "a.png", 10)
    cache: dict = {}
    compute_dataset_checksum([path], tmp_path, ChecksumMode.FULL, cache=cache)
    original_key = next(iter(cache))

    _image(path, 200, size=32)
    compute_dataset_checksum([path], tmp_path, ChecksumMode.FULL, cache=cache)
    assert len(cache) == 2, "a changed file must miss its cached digest"
    assert original_key in cache


# ---------------------------------------------------------------------------
# Record construction
# ---------------------------------------------------------------------------


def _corpus(tmp_path: Path, rows: int = 4):
    """Build a tiny corpus and return its parts.

    Args:
        tmp_path: Temporary directory.
        rows: Number of images.

    Returns:
        A ``(root, metadata_path, image_paths)`` triple.
    """
    root = tmp_path / "corpus"
    images = [_image(root / "images" / f"{index}.png", 20 * index) for index in range(rows)]
    metadata = root / "m.csv"
    metadata.write_text("id\n" + "\n".join(str(index) for index in range(rows)), encoding="utf-8")
    return root, metadata, images


def test_a_record_carries_every_required_field(tmp_path: Path) -> None:
    root, metadata, images = _corpus(tmp_path)
    record = build_provenance("demo", metadata, images, root, metadata_rows=4)
    payload = record.to_dict()
    assert set(REQUIRED_FIELDS) <= set(payload)
    assert payload["dataset"] == "demo"
    assert payload["image_count"] == 4
    assert len(payload["sha256"]) == 64 and len(payload["metadata_sha256"]) == 64


def test_a_declared_version_and_date_are_used_verbatim(tmp_path: Path) -> None:
    root, metadata, images = _corpus(tmp_path)
    record = build_provenance(
        "demo",
        metadata,
        images,
        root,
        declared_version="2021-cvprw",
        declared_download_date="2026-03-14",
        source_url="https://example.invalid",
    )
    assert record.version == "2021-cvprw" and record.version_declared is True
    assert record.download_date == "2026-03-14" and record.download_date_declared is True
    assert record.source_url == "https://example.invalid"


def test_an_undeclared_version_is_derived_and_flagged(tmp_path: Path) -> None:
    root, metadata, images = _corpus(tmp_path)
    record = build_provenance("demo", metadata, images, root)
    assert record.version.startswith("auto-")
    assert record.version.endswith(record.metadata_sha256[:12])
    assert record.version_declared is False
    assert record.download_date_declared is False
    assert any("derived from content" in line for line in record.summary_lines())


def test_the_derived_version_is_stable_for_identical_metadata(tmp_path: Path) -> None:
    root, metadata, images = _corpus(tmp_path)
    first = build_provenance("demo", metadata, images, root)
    second = build_provenance("demo", metadata, images, root)
    assert first.version == second.version and first.sha256 == second.sha256


def test_content_verification_is_only_claimed_for_full_mode(tmp_path: Path) -> None:
    root, metadata, images = _corpus(tmp_path)
    full = build_provenance("demo", metadata, images, root, mode=ChecksumMode.FULL)
    fast = build_provenance("demo", metadata, images, root, mode=ChecksumMode.FAST)
    none = build_provenance("demo", metadata, images, root, mode=ChecksumMode.NONE)

    assert full.is_content_verified is True
    assert fast.is_content_verified is False
    assert none.is_content_verified is False and none.sha256 == ""
    assert any("not pinned by a full checksum" in line for line in fast.summary_lines())


def test_a_missing_metadata_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ProvenanceError):
        build_provenance("demo", tmp_path / "absent.csv", [], tmp_path)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _record(name: str, **overrides) -> DatasetProvenance:
    payload = {
        "dataset": name,
        "version": "1.0",
        "download_date": "2026-01-01",
        "sha256": "a" * 64,
        "image_count": 10,
        "metadata_sha256": "b" * 64,
    }
    payload.update(overrides)
    return DatasetProvenance(**payload)


def test_a_missing_manifest_reads_as_an_empty_skeleton(tmp_path: Path) -> None:
    payload = read_manifest(tmp_path / "version.json")
    assert payload["datasets"] == {}


def test_the_manifest_accumulates_datasets(tmp_path: Path) -> None:
    path = tmp_path / "version.json"
    write_manifest(path, _record("fitzpatrick17k"))
    write_manifest(path, _record("ddi", image_count=656))

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload["datasets"]) == {"fitzpatrick17k", "ddi"}
    assert payload["datasets"]["ddi"]["image_count"] == 656
    assert "updated_at" in payload and payload["schema"] == 1


def test_rewriting_one_dataset_preserves_the_others(tmp_path: Path) -> None:
    path = tmp_path / "version.json"
    write_manifest(path, _record("fitzpatrick17k"))
    write_manifest(path, _record("ddi"))
    write_manifest(path, _record("fitzpatrick17k", version="2.0"))

    datasets = json.loads(path.read_text(encoding="utf-8"))["datasets"]
    assert datasets["fitzpatrick17k"]["version"] == "2.0"
    assert "ddi" in datasets


def test_a_corrupt_manifest_is_not_silently_replaced(tmp_path: Path) -> None:
    path = tmp_path / "version.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="could not read the provenance manifest"):
        read_manifest(path)
    with pytest.raises(ProvenanceError):
        write_manifest(path, _record("fitzpatrick17k"))


def test_a_manifest_without_a_datasets_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "version.json"
    path.write_text(json.dumps({"schema": 1}), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="malformed"):
        read_manifest(path)


def test_records_round_trip_through_the_manifest(tmp_path: Path) -> None:
    path = tmp_path / "version.json"
    original = _record("demo", image_bytes=1234, missing_images=2)
    write_manifest(path, original)
    restored = DatasetProvenance.from_dict(
        json.loads(path.read_text(encoding="utf-8"))["datasets"]["demo"]
    )
    assert restored.to_dict() == original.to_dict()


def test_an_incomplete_manifest_entry_is_rejected() -> None:
    with pytest.raises(ProvenanceError, match="missing required field"):
        DatasetProvenance.from_dict({"dataset": "demo", "version": "1.0"})


# ---------------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------------


def test_an_unchanged_dataset_reports_no_drift() -> None:
    record = _record("demo")
    assert compare_provenance(record.to_dict(), record) == []


def test_no_prior_record_reports_no_drift() -> None:
    assert compare_provenance(None, _record("demo")) == []
    assert compare_provenance({}, _record("demo")) == []


@pytest.mark.parametrize("field_name", IDENTITY_FIELDS)
def test_each_identity_field_is_compared(field_name: str) -> None:
    recorded = _record("demo").to_dict()
    changed = {"image_count": 99, "version": "9.9", "sha256": "c" * 64, "metadata_sha256": "d" * 64}
    observed = _record("demo", **{field_name: changed[field_name]})

    differences = compare_provenance(recorded, observed)
    assert len(differences) == 1 and differences[0].startswith(field_name)


def test_a_new_timestamp_alone_is_not_drift() -> None:
    recorded = _record("demo", computed_at="2026-01-01T00:00:00+00:00").to_dict()
    observed = _record("demo", computed_at="2026-09-09T00:00:00+00:00")
    assert compare_provenance(recorded, observed) == []


def test_checksum_differences_are_abbreviated() -> None:
    recorded = _record("demo").to_dict()
    observed = _record("demo", sha256="c" * 64)
    message = compare_provenance(recorded, observed)[0]
    assert "..." in message and len(message) < 120


# ---------------------------------------------------------------------------
# Integration with the data module
# ---------------------------------------------------------------------------


def test_preparation_writes_the_manifest_where_required(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=24, tone_weights=_BALANCED_TONES)
    config = make_config(
        tmp_path / "project",
        corpus,
        reports={"enabled": True, "figures": False},
        provenance={"checksum_mode": "full", "workers": 0},
    )
    module = SkinDataModule(config)
    prepared = module.prepare()

    manifest = module.manifest_path
    assert manifest.name == "version.json"
    assert manifest.parent.name == "dataset_reports"
    assert manifest.is_file()

    entry = json.loads(manifest.read_text(encoding="utf-8"))["datasets"]["fitzpatrick17k"]
    assert set(REQUIRED_FIELDS) <= set(entry)
    assert entry["image_count"] == prepared.provenance.image_count
    assert entry["sha256"] == prepared.provenance.sha256


def test_the_dataset_report_embeds_the_provenance(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=24, tone_weights=_BALANCED_TONES)
    config = make_config(
        tmp_path / "project",
        corpus,
        reports={"enabled": True, "figures": False},
        provenance={"checksum_mode": "full", "workers": 0},
    )
    module = SkinDataModule(config)
    module.prepare()
    directory = module.report_dir("fitzpatrick17k")

    text = (directory / "report.md").read_text(encoding="utf-8")
    assert "## 0. Provenance" in text
    for label in (
        "**Version**",
        "**Download date**",
        "**SHA256 (images)**",
        "**Image count**",
        "**Metadata SHA256**",
    ):
        assert label in text

    payload = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    assert set(REQUIRED_FIELDS) <= set(payload["provenance"])
    assert (directory / "provenance.csv").is_file()


def test_an_edited_image_is_detected_on_the_next_run(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=24, tone_weights=_BALANCED_TONES)
    overrides = dict(
        reports={"enabled": False, "figures": False},
        provenance={"checksum_mode": "full", "workers": 0},
    )
    config = make_config(tmp_path / "project", corpus, **overrides)

    first = SkinDataModule(config).prepare(write_reports_to_disk=False)
    _image(corpus.image_dir / "img0000.jpg", 250, size=40)

    second_module = SkinDataModule(config)
    second = second_module.prepare(write_reports_to_disk=False)

    assert second.provenance.sha256 != first.provenance.sha256
    drift = second_module.provenance_drift["fitzpatrick17k"]
    assert any(item.startswith("sha256") for item in drift)


def test_a_mismatch_can_be_made_fatal(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=24, tone_weights=_BALANCED_TONES)
    overrides = dict(
        reports={"enabled": False, "figures": False},
        provenance={"checksum_mode": "full", "workers": 0, "fail_on_mismatch": True},
    )
    config = make_config(tmp_path / "project", corpus, **overrides)

    SkinDataModule(config).prepare(write_reports_to_disk=False)
    _image(corpus.image_dir / "img0001.jpg", 5, size=40)

    with pytest.raises(ProvenanceError, match="no longer matches its recorded provenance"):
        SkinDataModule(config).prepare(write_reports_to_disk=False)


def test_provenance_can_be_disabled(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=20, tone_weights=_BALANCED_TONES)
    config = make_config(
        tmp_path / "project",
        corpus,
        reports={"enabled": True, "figures": False},
        provenance={"enabled": False},
    )
    module = SkinDataModule(config)
    prepared = module.prepare()

    assert prepared.provenance is None
    assert not module.manifest_path.is_file()
    text = (module.report_dir("fitzpatrick17k") / "report.md").read_text(encoding="utf-8")
    assert "Provenance recording is disabled" in text


def test_declared_version_flows_from_yaml_to_the_manifest(tmp_path: Path, corpus_factory) -> None:
    corpus = corpus_factory(num_rows=20, tone_weights=_BALANCED_TONES)
    config = make_config(
        tmp_path / "project",
        corpus,
        dataset={"version": "2021-cvprw", "download_date": "2026-03-14"},
        reports={"enabled": True, "figures": False},
        provenance={"checksum_mode": "full", "workers": 0},
    )
    module = SkinDataModule(config)
    module.prepare()

    entry = json.loads(module.manifest_path.read_text(encoding="utf-8"))["datasets"][
        "fitzpatrick17k"
    ]
    assert entry["version"] == "2021-cvprw"
    assert entry["download_date"] == "2026-03-14"
    assert entry["version_declared"] is True
