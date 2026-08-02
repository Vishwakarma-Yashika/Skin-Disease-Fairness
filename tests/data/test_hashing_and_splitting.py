"""Tests for image fingerprinting, duplicate detection and dataset splitting."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skin_fairness.config.schema import DuplicateConfig, SplitConfig
from skin_fairness.data.columns import GROUP, IMAGE_ID, LABEL, SPLIT, SUBJECT_ID
from skin_fairness.data.duplicates import DuplicateDetector
from skin_fairness.data.hashing import (
    HashingError,
    cache_key,
    cluster_pairs,
    compute_hashes,
    compute_image_hash,
    find_duplicate_pairs,
    hamming_distances,
    pack_hashes,
)
from skin_fairness.data.sources import Fitzpatrick17kSource
from skin_fairness.data.splitting import DatasetSplitter, SplitError
from skin_fairness.enums import DuplicateAction, ImageHashMethod, SplitStrategy

from .conftest import make_data_config

# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def _image(path: Path, level: int = 128, size: int = 64, noise: bool = False) -> Path:
    if noise:
        array = np.random.default_rng(level).integers(0, 255, (size, size, 3), dtype=np.uint8)
    else:
        array = np.full((size, size, 3), level, dtype=np.uint8)
        array[: size // 2] = min(255, level + 60)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    return path


@pytest.mark.parametrize(
    "method,expected_bytes",
    [
        (ImageHashMethod.MD5, 16),
        (ImageHashMethod.AHASH, 8),
        (ImageHashMethod.DHASH, 8),
        (ImageHashMethod.PHASH, 8),
    ],
)
def test_each_method_produces_a_fingerprint_of_the_expected_width(
    tmp_path: Path, method: ImageHashMethod, expected_bytes: int
) -> None:
    digest = compute_image_hash(_image(tmp_path / "a.png"), method, hash_size=8)
    assert len(digest) == expected_bytes


def test_hashing_is_deterministic(tmp_path: Path) -> None:
    path = _image(tmp_path / "a.png")
    assert compute_image_hash(path, ImageHashMethod.PHASH) == compute_image_hash(
        path, ImageHashMethod.PHASH
    )


def test_hash_size_controls_the_fingerprint_width(tmp_path: Path) -> None:
    path = _image(tmp_path / "a.png")
    assert len(compute_image_hash(path, ImageHashMethod.AHASH, hash_size=16)) == 32


def test_tiny_hash_size_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hash_size must be at least 2"):
        compute_image_hash(_image(tmp_path / "a.png"), ImageHashMethod.PHASH, hash_size=1)


def test_a_corrupted_file_raises(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(HashingError):
        compute_image_hash(path, ImageHashMethod.PHASH)


def test_md5_detects_byte_identical_copies_only(tmp_path: Path) -> None:
    first = _image(tmp_path / "a.png", level=100)
    second = tmp_path / "b.png"
    shutil.copy(first, second)
    third = _image(tmp_path / "c.png", level=101)

    digest = lambda p: compute_image_hash(p, ImageHashMethod.MD5)  # noqa: E731
    assert digest(first) == digest(second)
    assert digest(first) != digest(third)


def test_perceptual_hash_tolerates_a_resize(tmp_path: Path) -> None:
    original = _image(tmp_path / "a.png", level=90, size=128)
    with Image.open(original) as handle:
        handle.resize((64, 64)).save(tmp_path / "small.png")

    left = compute_image_hash(original, ImageHashMethod.PHASH)
    right = compute_image_hash(tmp_path / "small.png", ImageHashMethod.PHASH)
    distance = int(hamming_distances(pack_hashes([left]), pack_hashes([right]))[0, 0])
    assert distance <= 4


def test_batch_hashing_separates_successes_from_failures(tmp_path: Path) -> None:
    good = [_image(tmp_path / f"g{i}.png", level=50 + i * 30) for i in range(3)]
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"broken")

    result = compute_hashes([*good, bad], ImageHashMethod.PHASH, workers=2)
    assert result.num_hashed == 3
    assert result.num_failed == 1 and 3 in result.failures
    assert result.indices.tolist() == [0, 1, 2]
    assert all(len(item) == 16 for item in result.hex_digests())


def test_batch_hashing_reuses_the_cache(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"g{i}.png", level=40 + i * 40) for i in range(3)]
    first = compute_hashes(paths, ImageHashMethod.PHASH, workers=0)
    cache = {cache_key(p): d for p, d in zip(paths, first.hex_digests())}

    second = compute_hashes(paths, ImageHashMethod.PHASH, workers=0, cached=cache)
    assert second.num_hashed == 3 and second.num_failed == 0
    assert second.hex_digests() == first.hex_digests()


def test_a_changed_file_invalidates_its_cache_entry(tmp_path: Path) -> None:
    # Keying the cache on the path alone would reuse a stale fingerprint after a
    # corpus is re-downloaded, so a corrected image would keep matching its old
    # duplicates for ever.
    path = _image(tmp_path / "a.png", level=60)
    original = compute_hashes([path], ImageHashMethod.PHASH, workers=0)
    original_key = cache_key(path)
    cache = {original_key: original.hex_digests()[0]}

    # Same path, perceptually different content. A brightness change alone would
    # not do: a perceptual hash is deliberately invariant to it.
    _image(path, level=7, noise=True)

    assert cache_key(path) != original_key, "the cache key must track the file contents"
    refreshed = compute_hashes([path], ImageHashMethod.PHASH, workers=0, cached=cache)
    assert refreshed.num_hashed == 1
    assert refreshed.hex_digests() != original.hex_digests(), "a changed file must miss the cache"


def test_a_cache_entry_of_the_wrong_width_is_ignored(tmp_path: Path) -> None:
    path = _image(tmp_path / "a.png")
    result = compute_hashes(
        [path], ImageHashMethod.PHASH, cached={cache_key(path): "abcd"}, workers=0
    )
    assert result.num_hashed == 1


def test_sequential_and_threaded_hashing_agree(tmp_path: Path) -> None:
    paths = [_image(tmp_path / f"g{i}.png", level=30 + i * 20) for i in range(5)]
    assert (
        compute_hashes(paths, workers=0).hex_digests()
        == compute_hashes(paths, workers=4).hex_digests()
    )


def test_pack_hashes_rejects_mixed_widths() -> None:
    with pytest.raises(ValueError, match="same width"):
        pack_hashes([b"1234", b"12345678"])


def test_pack_hashes_handles_the_empty_case() -> None:
    assert pack_hashes([]).shape == (0, 0)


# ---------------------------------------------------------------------------
# Pairwise search
# ---------------------------------------------------------------------------


def test_pairwise_search_finds_exactly_the_pairs_within_the_threshold() -> None:
    digests = np.array([[0b0000_0000], [0b0000_0001], [0b0000_0111], [0b1111_1111]], dtype=np.uint8)
    assert find_duplicate_pairs(digests, 0) == []
    assert find_duplicate_pairs(digests, 1) == [(0, 1, 1)]
    assert sorted(find_duplicate_pairs(digests, 3)) == [(0, 1, 1), (0, 2, 3), (1, 2, 2)]


def test_pairwise_search_emits_each_pair_once_across_chunks() -> None:
    digests = np.zeros((9, 1), dtype=np.uint8)
    pairs = find_duplicate_pairs(digests, 0, chunk_size=2)
    assert len(pairs) == 9 * 8 // 2
    assert all(left < right for left, right, _ in pairs)
    assert len(set((left, right) for left, right, _ in pairs)) == len(pairs)


def test_chunking_does_not_change_the_result() -> None:
    rng = np.random.default_rng(3)
    digests = rng.integers(0, 255, (40, 8), dtype=np.uint8)
    assert find_duplicate_pairs(digests, 20, chunk_size=7) == find_duplicate_pairs(
        digests, 20, chunk_size=64
    )


def test_pairwise_search_validates_its_arguments() -> None:
    digests = np.zeros((3, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="max_distance"):
        find_duplicate_pairs(digests, -1)
    with pytest.raises(ValueError, match="chunk_size"):
        find_duplicate_pairs(digests, 0, chunk_size=0)


def test_pairwise_search_handles_degenerate_inputs() -> None:
    assert find_duplicate_pairs(np.zeros((0, 1), dtype=np.uint8), 0) == []
    assert find_duplicate_pairs(np.zeros((1, 1), dtype=np.uint8), 0) == []


def test_clustering_is_transitively_closed() -> None:
    assert cluster_pairs([(0, 1, 1), (1, 2, 1)], size=4) == [[0, 1, 2]]


def test_clustering_keeps_disjoint_groups_apart() -> None:
    assert cluster_pairs([(0, 1, 0), (2, 3, 0)], size=5) == [[0, 1], [2, 3]]


def test_clustering_omits_isolated_items() -> None:
    assert cluster_pairs([], size=5) == []


# ---------------------------------------------------------------------------
# DuplicateDetector
# ---------------------------------------------------------------------------


def _frame_for(corpus) -> pd.DataFrame:
    config = make_data_config(corpus)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    return frame


def test_detection_is_skipped_when_disabled(corpus) -> None:
    report = DuplicateDetector(DuplicateConfig(enabled=False)).detect(_frame_for(corpus))
    assert report.enabled is False and report.num_clusters == 0


def test_exact_duplicates_are_found_by_md5(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, exact_duplicates=2)
    config = DuplicateConfig(method=ImageHashMethod.MD5, max_distance=0, workers=0)
    report = DuplicateDetector(config).detect(_frame_for(corpus), dataset="t")
    assert report.num_clusters == 2 and report.num_duplicate_images == 4


def test_near_duplicates_are_found_by_perceptual_hash(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=8, near_duplicates=2)
    frame = _frame_for(corpus)

    perceptual = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=6, workers=0)
    ).detect(frame, dataset="t")
    assert perceptual.num_clusters == 2
    assert perceptual.num_duplicate_images == 4

    # The same pairs are byte-different, so exact matching must miss them -
    # which is the whole reason the default is a perceptual hash.
    exact = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.MD5, max_distance=0, workers=0)
    ).detect(frame, dataset="t")
    assert exact.num_clusters == 0


def test_keep_first_retains_one_representative_per_cluster(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, exact_duplicates=3)
    detector = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.MD5, max_distance=0, workers=0)
    )
    frame = _frame_for(corpus)
    reduced, report = detector.run(frame, dataset="t")
    assert len(reduced) == len(frame) - 3
    assert report.num_dropped == 3


def test_drop_all_removes_every_member(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, exact_duplicates=2)
    detector = DuplicateDetector(
        DuplicateConfig(
            method=ImageHashMethod.MD5,
            max_distance=0,
            action=DuplicateAction.DROP_ALL,
            workers=0,
        )
    )
    frame = _frame_for(corpus)
    reduced, report = detector.run(frame, dataset="t")
    assert report.num_dropped == 4 and len(reduced) == len(frame) - 4


def test_report_only_keeps_every_row(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, exact_duplicates=2)
    detector = DuplicateDetector(
        DuplicateConfig(
            method=ImageHashMethod.MD5,
            max_distance=0,
            action=DuplicateAction.REPORT_ONLY,
            workers=0,
        )
    )
    frame = _frame_for(corpus)
    reduced, report = detector.run(frame, dataset="t")
    assert len(reduced) == len(frame) and report.num_clusters == 2


def test_unhashable_indices_are_remapped_onto_the_reduced_frame(corpus_factory) -> None:
    # A perceptual hash decodes the image, so a corrupted file fails to hash.
    # MD5 would digest the same bytes happily, which is why it is unsuitable as
    # a corruption probe.
    corpus = corpus_factory(num_rows=12, near_duplicates=3, corrupted_images=2)
    frame = _frame_for(corpus)
    reduced, report = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=6, workers=0)
    ).run(frame, dataset="t")

    assert report.unhashable, "the corrupted images should have failed to hash"
    assert report.num_dropped > 0
    assert all(0 <= position < len(reduced) for position in report.unhashable)
    # Every retained index must still address the row it originally described.
    for position, reason in report.unhashable.items():
        assert Path(str(reduced.iloc[position]["image_path"])).name in reason


def test_conflicting_clusters_are_flagged(corpus_factory, tmp_path: Path) -> None:
    corpus = corpus_factory(num_rows=6, exact_duplicates=1)
    frame = _frame_for(corpus)
    # Force the duplicate to disagree with its source on the skin-tone group.
    frame.loc[frame.index[-1], GROUP] = 2
    frame.loc[frame.index[-1], "group_name"] = "dark"
    detector = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.MD5, max_distance=0, workers=0)
    )
    report = detector.detect(frame, dataset="t")
    assert report.conflicting_clusters
    assert report.conflicting_clusters[0].spans_multiple_groups


def test_duplicate_table_has_one_row_per_member(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=8, exact_duplicates=2)
    frame = _frame_for(corpus)
    report = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.MD5, max_distance=0, workers=0)
    ).detect(frame, dataset="t")
    table = report.to_frame(frame)
    assert len(table) == report.num_duplicate_images
    assert set(table["role"]) == {"representative", "duplicate"}


def test_duplicate_table_is_empty_but_typed_when_nothing_is_found(corpus) -> None:
    frame = _frame_for(corpus)
    report = DuplicateDetector(DuplicateConfig(enabled=False)).detect(frame)
    assert report.to_frame(frame).empty
    assert "cluster_id" in report.to_frame(frame).columns


def test_hash_cache_is_written_and_reused(corpus_factory, tmp_path: Path) -> None:
    corpus = corpus_factory(num_rows=6)
    cache = tmp_path / "cache" / "hashes.json"
    config = DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=0, workers=0, cache=True)
    frame = _frame_for(corpus)

    first = DuplicateDetector(config, cache_path=cache).detect(frame, dataset="t")
    assert cache.is_file()
    assert first.hashed_images == len(frame)

    second = DuplicateDetector(config, cache_path=cache).detect(frame, dataset="t")
    assert second.hashed_images == len(frame), "the cache should have avoided every decode"
    assert second.num_clusters == first.num_clusters


def test_a_cache_from_different_settings_is_ignored(corpus_factory, tmp_path: Path) -> None:
    corpus = corpus_factory(num_rows=4)
    cache = tmp_path / "cache" / "hashes.json"
    frame = _frame_for(corpus)
    DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=0, workers=0),
        cache_path=cache,
    ).detect(frame)

    other = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.AHASH, max_distance=0, workers=0),
        cache_path=cache,
    ).detect(frame)
    assert other.hashed_images == len(frame)


def test_an_unreadable_cache_is_ignored(corpus_factory, tmp_path: Path) -> None:
    corpus = corpus_factory(num_rows=3)
    cache = tmp_path / "cache" / "hashes.json"
    cache.parent.mkdir(parents=True)
    cache.write_text("{not json", encoding="utf-8")
    report = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.PHASH, max_distance=0, workers=0),
        cache_path=cache,
    ).detect(_frame_for(corpus))
    assert report.hashed_images == 3


def test_duplicate_report_serialises(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=6, exact_duplicates=1)
    report = DuplicateDetector(
        DuplicateConfig(method=ImageHashMethod.MD5, max_distance=0, workers=0)
    ).detect(_frame_for(corpus), dataset="t")
    payload = report.to_dict()
    assert payload["num_clusters"] == report.num_clusters
    assert len(payload["clusters"]) == report.num_clusters


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def _usable(corpus, **overrides) -> pd.DataFrame:
    config = make_data_config(corpus, **overrides)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    return frame[(frame[LABEL] >= 0) & (frame[GROUP] >= 0)].reset_index(drop=True)


def test_split_proportions_match_the_configuration(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=200))
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    total = sum(result.counts.values())
    assert total == len(frame)
    assert abs(result.counts["train"] / total - 0.70) < 0.03
    assert abs(result.counts["val"] / total - 0.15) < 0.03


def test_stratification_preserves_the_class_distribution(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=300))
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    frame[SPLIT] = result.assignments

    overall = frame[LABEL].value_counts(normalize=True)
    for split in ("train", "val", "test"):
        subset = frame[frame[SPLIT] == split][LABEL].value_counts(normalize=True)
        for label, share in overall.items():
            assert abs(subset.get(label, 0.0) - share) < 0.06


def test_stratification_preserves_the_skin_tone_distribution(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=300))
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    frame[SPLIT] = result.assignments

    overall = frame[GROUP].value_counts(normalize=True)
    for split in ("train", "val", "test"):
        subset = frame[frame[SPLIT] == split][GROUP].value_counts(normalize=True)
        for group, share in overall.items():
            assert abs(subset.get(group, 0.0) - share) < 0.08


def test_splitting_is_reproducible_for_a_fixed_seed(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=120))
    config = SplitConfig(strategy=SplitStrategy.STRATIFIED, seed=11)
    first = DatasetSplitter(config).split(frame)
    second = DatasetSplitter(config).split(frame)
    assert first.assignments.tolist() == second.assignments.tolist()


def test_a_different_seed_produces_a_different_split(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=120))
    first = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED, seed=1)).split(frame)
    second = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED, seed=2)).split(frame)
    assert first.assignments.tolist() != second.assignments.tolist()


def test_random_strategy_uses_a_single_stratum(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=60))
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.RANDOM)).split(frame)
    assert result.num_strata == 1
    assert sum(result.counts.values()) == len(frame)


def test_grouped_splitting_keeps_a_subject_in_one_split(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=120, subject_ids=True)
    frame = _usable(corpus, dataset={"subject_column": "patient_id"})
    result = DatasetSplitter(
        SplitConfig(strategy=SplitStrategy.STRATIFIED_GROUP, group_column=SUBJECT_ID)
    ).split(frame)
    frame[SPLIT] = result.assignments

    per_subject = frame.groupby(SUBJECT_ID)[SPLIT].nunique()
    assert int(per_subject.max()) == 1, "a subject must never straddle two splits"
    assert result.group_column == SUBJECT_ID


def test_grouped_splitting_without_a_populated_key_is_rejected(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=30))  # no subject column
    with pytest.raises(SplitError, match="ships no patient or lesion identifier"):
        DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED_GROUP)).split(frame)


def test_grouped_splitting_with_an_absent_column_is_rejected(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=30))
    with pytest.raises(SplitError, match="does not contain"):
        DatasetSplitter(
            SplitConfig(strategy=SplitStrategy.STRATIFIED_GROUP, group_column="nope")
        ).split(frame)


def test_unknown_stratify_column_is_rejected(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=30))
    with pytest.raises(SplitError, match="stratify_columns"):
        DatasetSplitter(
            SplitConfig(strategy=SplitStrategy.STRATIFIED, stratify_columns=["nope"])
        ).split(frame)


def test_empty_dataset_is_rejected() -> None:
    with pytest.raises(SplitError, match="empty dataset"):
        DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(pd.DataFrame())


def test_singleton_strata_are_assigned_and_reported(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=6, tone_weights=(1, 0, 0, 0, 0, 0)))
    frame.loc[0, GROUP] = 2  # a stratum of exactly one row
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    assert result.assignments.notna().all()
    assert result.singleton_strata


def test_split_round_trips_through_disk(corpus_factory, tmp_path: Path) -> None:
    frame = _usable(corpus_factory(num_rows=80))
    path = tmp_path / "splits" / "split.json"
    original = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    DatasetSplitter.save(frame, original, path)

    restored = DatasetSplitter(
        SplitConfig(strategy=SplitStrategy.PREDEFINED, split_file=str(path)), path
    ).split(frame)
    assert restored.assignments.tolist() == original.assignments.tolist()
    assert restored.strategy is SplitStrategy.PREDEFINED


def test_predefined_split_requires_full_coverage(corpus_factory, tmp_path: Path) -> None:
    frame = _usable(corpus_factory(num_rows=40))
    path = tmp_path / "split.json"
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    DatasetSplitter.save(
        frame.iloc[:20],
        result.assignments.iloc[:20]
        .to_frame()
        .assign(**{IMAGE_ID: frame[IMAGE_ID].iloc[:20]})
        .pipe(lambda _: result),
        path,
    )

    # Rewrite with only half the identifiers so coverage genuinely fails.
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["assignments"] = dict(list(payload["assignments"].items())[:20])
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SplitError, match="does not cover"):
        DatasetSplitter(
            SplitConfig(strategy=SplitStrategy.PREDEFINED, split_file=str(path)), path
        ).split(frame)


def test_predefined_split_rejects_unknown_split_names(corpus_factory, tmp_path: Path) -> None:
    import json

    frame = _usable(corpus_factory(num_rows=20))
    path = tmp_path / "split.json"
    path.write_text(
        json.dumps({"assignments": {str(i): "holdout" for i in frame[IMAGE_ID]}}),
        encoding="utf-8",
    )
    with pytest.raises(SplitError, match="unknown split name"):
        DatasetSplitter(
            SplitConfig(strategy=SplitStrategy.PREDEFINED, split_file=str(path)), path
        ).split(frame)


def test_predefined_split_without_a_file_is_rejected(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=10))
    with pytest.raises(SplitError, match="split_file"):
        DatasetSplitter(
            SplitConfig(strategy=SplitStrategy.PREDEFINED, split_file="x.json"), None
        ).split(frame)


def test_missing_split_file_is_reported_clearly(tmp_path: Path) -> None:
    with pytest.raises(SplitError, match="predefined split file not found"):
        DatasetSplitter.load(tmp_path / "absent.json")


def test_malformed_split_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SplitError, match="malformed"):
        DatasetSplitter.load(path)


def test_split_table_carries_the_audit_columns(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=40))
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    table = DatasetSplitter.to_frame(frame, result)
    assert list(table.columns) == [IMAGE_ID, SPLIT, LABEL, GROUP, SUBJECT_ID]
    assert len(table) == len(frame)


def test_split_result_serialises(corpus_factory) -> None:
    frame = _usable(corpus_factory(num_rows=40))
    result = DatasetSplitter(SplitConfig(strategy=SplitStrategy.STRATIFIED)).split(frame)
    payload = result.to_dict()
    assert payload["strategy"] == "stratified"
    assert payload["counts"] == result.counts
