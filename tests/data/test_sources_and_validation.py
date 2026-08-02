"""Tests for the dataset sources and the data-quality validator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from skin_fairness.config import build_dataclass
from skin_fairness.config.schema import DataConfig
from skin_fairness.data.columns import (
    CANONICAL_COLUMNS,
    GROUP,
    IMAGE_PATH,
    LABEL,
    SUBJECT_ID,
)
from skin_fairness.data.metadata import MetadataError
from skin_fairness.data.sources import DDISource, Fitzpatrick17kSource
from skin_fairness.data.validation import DatasetValidationError, DatasetValidator
from skin_fairness.enums import IssueSeverity, SkinToneGranularity
from skin_fairness.exceptions import ConfigError

from .conftest import build_corpus, make_data_config

# ---------------------------------------------------------------------------
# TabularDatasetSource via Fitzpatrick17k
# ---------------------------------------------------------------------------


def _source(corpus, **overrides) -> Fitzpatrick17kSource:
    return Fitzpatrick17kSource(make_data_config(corpus, **overrides), corpus.root)


def test_harmonisation_produces_exactly_the_canonical_columns(corpus) -> None:
    frame, _ = _source(corpus).load()
    assert list(frame.columns) == list(CANONICAL_COLUMNS)
    assert len(frame) == corpus.num_rows


def test_image_paths_are_absolute_and_resolve(corpus) -> None:
    frame, _ = _source(corpus).load()
    for path in frame[IMAGE_PATH].head(5):
        assert Path(path).is_absolute() and Path(path).is_file()


def test_image_extension_is_not_appended_twice(corpus) -> None:
    frame, _ = _source(corpus, dataset={"image_extension": ".jpg"}).load()
    assert not any(str(path).endswith(".jpg.jpg") for path in frame[IMAGE_PATH])


def test_harmonisation_report_records_the_source_shape(corpus) -> None:
    _, report = _source(corpus).load()
    assert report.total_rows == corpus.num_rows
    assert "fitzpatrick_scale" in report.source_columns
    assert report.has_subject_ids is False
    assert set(report.missing_values) == set(corpus.frame.columns)


def test_unmapped_and_unknown_values_are_reported_not_dropped(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=20, unmapped_labels=3, unknown_tones=2)
    frame, report = _source(corpus).load()
    assert len(frame) == corpus.num_rows
    assert report.unmapped_labels == {"psoriasis": 3}
    assert int((frame[LABEL] < 0).sum()) == 3
    assert int((frame[GROUP] < 0).sum()) == 2


def test_blank_image_identifier_is_rejected(tmp_path: Path) -> None:
    corpus = build_corpus(tmp_path / "data", num_rows=4)
    frame = pd.read_csv(corpus.metadata_path)
    frame.loc[0, "md5hash"] = None
    frame.to_csv(corpus.metadata_path, index=False)
    with pytest.raises(MetadataError, match="Every row must identify its image"):
        _source(corpus).load()


def test_subject_identifiers_are_carried_through_when_present(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=12, subject_ids=True)
    frame, report = _source(corpus, dataset={"subject_column": "patient_id"}).load()
    assert report.has_subject_ids is True
    assert frame[SUBJECT_ID].notna().all()
    assert frame[SUBJECT_ID].nunique() == 4


def test_missing_subject_column_yields_an_empty_column(corpus) -> None:
    frame, _ = _source(corpus, dataset={"subject_column": "not_a_column"}).load()
    assert frame[SUBJECT_ID].isna().all()


def test_fitzpatrick_notes_record_the_absent_subject_ids(corpus) -> None:
    _, report = _source(corpus).load()
    joined = " ".join(report.notes)
    assert "grouped splitting is impossible" in joined
    assert "imbalance" in joined.lower()


def test_missing_required_column_names_the_yaml_fix(corpus) -> None:
    with pytest.raises(MetadataError, match="configs/data/"):
        _source(corpus, sensitive_attribute={"column": "not_present"}).load()


# ---------------------------------------------------------------------------
# DDI
# ---------------------------------------------------------------------------


def _ddi_corpus(tmp_path: Path, *, malignant_values=("True", "False")) -> Path:
    root = tmp_path / "data" / "ddi"
    (root / "images").mkdir(parents=True)
    rows = []
    for index in range(12):
        name = f"{index:06d}.png"
        import numpy as np
        from PIL import Image

        Image.fromarray(
            np.random.default_rng(index).integers(0, 255, (32, 32, 3), dtype=np.uint8)
        ).save(root / "images" / name)
        rows.append(
            {
                "DDI_file": name,
                "skin_tone": [12, 34, 56][index % 3],
                "malignant": malignant_values[index % len(malignant_values)],
                "disease": "melanoma",
            }
        )
    pd.DataFrame(rows).to_csv(root / "ddi_metadata.csv", index=False)
    return root


def _ddi_config(root: Path, **overrides) -> DataConfig:
    tree = {
        "dataset": {
            "name": "ddi",
            "root": root.name,
            "metadata_file": "ddi_metadata.csv",
            "image_dir": "images",
            "image_column": "DDI_file",
            "image_extension": "",
            "role": "external",
        },
        "label": {"label_column": "malignant"},
        "sensitive_attribute": {"column": "skin_tone"},
        "split": {"strategy": "stratified"},
        "duplicates": {"enabled": False},
    }
    for key, value in overrides.items():
        tree[key] = {**tree.get(key, {}), **value} if isinstance(value, dict) else value
    return build_dataclass(DataConfig, tree)


def test_ddi_derives_classes_from_the_boolean_column(tmp_path: Path) -> None:
    root = _ddi_corpus(tmp_path)
    frame, _ = DDISource(_ddi_config(root), root).load()
    assert set(frame["label_name"].dropna()) == {"benign", "malignant"}


def test_ddi_accepts_the_boolean_spellings_real_exports_use(tmp_path: Path) -> None:
    root = _ddi_corpus(tmp_path, malignant_values=("TRUE", "false", "1", "0"))
    frame, _ = DDISource(_ddi_config(root), root).load()
    assert int((frame[LABEL] < 0).sum()) == 0


def test_ddi_bands_map_onto_the_light_medium_dark_bins(tmp_path: Path) -> None:
    root = _ddi_corpus(tmp_path)
    frame, _ = DDISource(_ddi_config(root), root).load()
    assert set(frame["group_name"].dropna()) == {"light", "medium", "dark"}


def test_ddi_rejects_six_group_granularity(tmp_path: Path) -> None:
    root = _ddi_corpus(tmp_path)
    config = _ddi_config(root, sensitive_attribute={"granularity": "six", "column": "skin_tone"})
    with pytest.raises(ConfigError, match="pre-binned bands"):
        DDISource(config, root)


def test_ddi_rejects_bins_that_split_a_band(tmp_path: Path) -> None:
    root = _ddi_corpus(tmp_path)
    config = _ddi_config(
        root,
        sensitive_attribute={
            "column": "skin_tone",
            "bins": {"a": [1], "b": [2, 3], "c": [4, 5, 6]},
        },
    )
    with pytest.raises(ConfigError, match="split across"):
        DDISource(config, root)


def test_ddi_notes_state_the_missing_class_and_binned_limitation(tmp_path: Path) -> None:
    root = _ddi_corpus(tmp_path)
    _, report = DDISource(_ddi_config(root), root).load()
    joined = " ".join(report.notes)
    assert "binned skin-tone reporting only" in joined
    assert "non-neoplastic" in joined


def test_ddi_leaves_an_unparseable_boolean_unmapped(tmp_path: Path) -> None:
    root = _ddi_corpus(tmp_path)
    frame = pd.read_csv(root / "ddi_metadata.csv")
    frame["malignant"] = frame["malignant"].astype(object)
    frame.loc[0, "malignant"] = "probably"
    frame.to_csv(root / "ddi_metadata.csv", index=False)
    result, _ = DDISource(_ddi_config(root), root).load()
    assert int(result.loc[0, LABEL]) == -1


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate(corpus, **overrides):
    config = make_data_config(corpus, **overrides)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    validator = DatasetValidator(
        config.validation,
        config.label,
        config.sensitive_attribute,
        verify_images_exist=config.verify_images_exist,
    )
    return frame, validator.validate(frame, dataset="test")


def _codes(report) -> set:
    return {issue.code for issue in report.issues}


def test_a_clean_corpus_passes(corpus) -> None:
    _, report = _validate(corpus)
    assert report.is_ok
    assert report.usable_rows == corpus.num_rows
    assert not report.errors


def test_duplicate_image_ids_are_fatal(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, duplicate_ids=2)
    _, report = _validate(corpus)
    assert "duplicate_image_ids" in _codes(report)
    with pytest.raises(DatasetValidationError, match="duplicate_image_ids"):
        report.raise_for_errors()


def test_duplicate_ids_can_be_downgraded_to_a_warning(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, duplicate_ids=2)
    _, report = _validate(corpus, validation={"fail_on_duplicate_image_ids": False})
    assert report.is_ok


def test_blank_labels_are_fatal_by_default(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, blank_labels=2)
    _, report = _validate(corpus)
    assert "empty_labels" in _codes(report)
    assert not report.is_ok


def test_unmapped_labels_warn_by_default_and_can_be_made_fatal(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=12, unmapped_labels=2)
    _, warned = _validate(corpus)
    assert warned.is_ok and "unknown_labels" in _codes(warned)

    _, failed = _validate(corpus, validation={"fail_on_unknown_labels": True})
    assert not failed.is_ok


def test_unknown_skin_tone_warns_and_can_be_made_fatal(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=12, unknown_tones=2)
    _, warned = _validate(corpus)
    assert warned.is_ok and "unknown_skin_tone" in _codes(warned)

    _, failed = _validate(corpus, validation={"fail_on_unknown_skin_tone": True})
    assert not failed.is_ok


def test_missing_images_are_reported_against_the_tolerance(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, missing_images=2)
    _, tolerated = _validate(corpus, validation={"max_missing_image_fraction": 0.5})
    assert "missing_images" in _codes(tolerated) and tolerated.is_ok

    _, exceeded = _validate(corpus, validation={"max_missing_image_fraction": 0.01})
    assert not exceeded.is_ok


def test_corrupted_images_are_detected_only_when_decoding_is_enabled(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, corrupted_images=2)
    _, skipped = _validate(corpus, validation={"verify_images_decodable": False})
    assert "corrupted_images" not in _codes(skipped)

    _, detected = _validate(
        corpus,
        validation={
            "verify_images_decodable": True,
            "max_corrupted_image_fraction": 0.5,
            "decode_workers": 2,
        },
    )
    issue = next(i for i in detected.issues if i.code == "corrupted_images")
    assert issue.count == 2


def test_a_missing_file_is_never_counted_as_corrupted(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, missing_images=3)
    _, report = _validate(
        corpus,
        validation={
            "verify_images_decodable": True,
            "max_missing_image_fraction": 1.0,
            "max_corrupted_image_fraction": 0.0,
        },
    )
    codes = _codes(report)
    assert "missing_images" in codes
    assert "corrupted_images" not in codes, "an absent file is a download problem, not corruption"


def test_hashing_failures_are_reused_and_classified(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=8, corrupted_images=1)
    config = make_data_config(corpus, validation={"max_corrupted_image_fraction": 0.5})
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=True
    )
    broken = int(frame.index[frame["image_id"] == "broken000"][0])
    report = validator.validate(frame, known_unhashable={broken: "OSError: truncated"})
    issue = next(i for i in report.issues if i.code == "corrupted_images")
    assert issue.count == 1 and "truncated" in issue.examples[0]


def test_a_class_with_too_few_samples_is_fatal(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=4)
    _, report = _validate(corpus, validation={"min_samples_per_class": 50})
    assert "insufficient_class_support" in _codes(report)
    assert not report.is_ok


def test_a_group_with_too_few_samples_is_fatal(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=6)
    _, report = _validate(corpus, validation={"min_samples_per_group": 100})
    assert "insufficient_group_support" in _codes(report)


def test_sparse_cells_are_warnings_not_errors(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=30, tone_weights=(0.9, 0.05, 0.02, 0.01, 0.01, 0.01))
    _, report = _validate(
        corpus, validation={"min_samples_per_group": 1, "min_samples_per_class": 1}
    )
    sparse = [
        i
        for i in report.issues
        if i.code in ("low_support_cells", "cells_below_reliability_threshold")
    ]
    assert sparse and all(i.severity is IssueSeverity.WARNING for i in sparse)


def test_an_empty_table_is_fatal(corpus) -> None:
    config = make_data_config(corpus)
    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=False
    )
    report = validator.validate(pd.DataFrame(), dataset="empty")
    assert "empty_dataset" in _codes(report)


def test_a_table_with_no_usable_rows_is_fatal(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=0, unmapped_labels=4)
    _, report = _validate(corpus, validation={"min_samples_per_class": 0})
    assert "no_usable_rows" in _codes(report)


def test_report_serialisation_round_trips(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, unmapped_labels=1)
    _, report = _validate(corpus)
    payload = report.to_dict()
    assert payload["dataset"] == "test"
    assert payload["num_warnings"] == len(report.warnings)
    assert set(report.to_frame().columns) == {
        "code",
        "severity",
        "count",
        "message",
        "examples",
    }


def test_examples_are_bounded_by_the_configured_limit(corpus_factory) -> None:
    corpus = corpus_factory(num_rows=10, missing_images=8)
    _, report = _validate(
        corpus,
        validation={"max_report_examples": 3, "max_missing_image_fraction": 1.0},
    )
    issue = next(i for i in report.issues if i.code == "missing_images")
    assert len(issue.examples) == 3 and issue.count == 8


def test_invalid_class_names_in_the_table_are_fatal(corpus) -> None:
    config = make_data_config(corpus)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    frame.loc[0, "label_name"] = "not_a_class"
    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=False
    )
    report = validator.validate(frame)
    assert "invalid_class_names" in _codes(report)


def test_invalid_group_names_in_the_table_are_fatal(corpus) -> None:
    config = make_data_config(corpus)
    frame, _ = Fitzpatrick17kSource(config, corpus.root).load()
    frame.loc[0, "group_name"] = "purple"
    validator = DatasetValidator(
        config.validation, config.label, config.sensitive_attribute, verify_images_exist=False
    )
    report = validator.validate(frame)
    assert "invalid_group_names" in _codes(report)


def test_six_group_granularity_flows_through_harmonisation(corpus) -> None:
    frame, _ = _source(corpus, sensitive_attribute={"granularity": "six"}).load()
    assert frame[GROUP].max() <= 5
    assert set(frame["group_name"].dropna()) <= {
        "fitzpatrick_i",
        "fitzpatrick_ii",
        "fitzpatrick_iii",
        "fitzpatrick_iv",
        "fitzpatrick_v",
        "fitzpatrick_vi",
    }
    assert SkinToneGranularity.SIX is SkinToneGranularity("six")
