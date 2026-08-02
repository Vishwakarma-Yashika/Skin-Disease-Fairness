"""Tests for metadata reading, registry lookup and value mapping."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from skin_fairness.config.schema import LabelConfig, SensitiveAttributeConfig
from skin_fairness.data.columns import UNKNOWN_GROUP, UNKNOWN_LABEL
from skin_fairness.data.mapping import LabelMapper, SkinToneMapper
from skin_fairness.data.metadata import MetadataError, MetadataReader, read_metadata
from skin_fairness.data.registry import (
    available_sources,
    get_source_class,
    is_registered,
    register_source,
)
from skin_fairness.enums import LabelScheme, SkinToneGranularity
from skin_fairness.exceptions import ConfigError

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_every_supported_corpus_is_registered() -> None:
    assert set(available_sources()) >= {"fitzpatrick17k", "ddi", "passion", "dermacon_in"}


def test_registry_lookup_is_case_and_separator_insensitive() -> None:
    assert get_source_class("DermaCon-IN") is get_source_class("dermacon_in")
    assert is_registered("  FITZPATRICK17K ")


def test_unknown_dataset_name_reports_the_registered_ones() -> None:
    with pytest.raises(ConfigError, match="Registered sources"):
        get_source_class("nonexistent_corpus")


def test_close_dataset_name_gets_a_suggestion() -> None:
    with pytest.raises(ConfigError, match="Did you mean"):
        get_source_class("fitzpatrick17")


def test_registering_a_conflicting_name_is_rejected() -> None:
    @register_source("temp_corpus_for_test")
    class _First:
        """First implementation."""

    with pytest.raises(ConfigError, match="already registered"):

        @register_source("temp_corpus_for_test")
        class _Second:
            """Second implementation."""

    assert get_source_class("temp_corpus_for_test") is _First


def test_registering_the_same_class_twice_is_harmless() -> None:
    @register_source("idempotent_corpus")
    class _Source:
        """A source."""

    register_source("idempotent_corpus")(_Source)
    assert get_source_class("idempotent_corpus") is _Source


# ---------------------------------------------------------------------------
# MetadataReader
# ---------------------------------------------------------------------------


def test_reader_returns_the_expected_shape(corpus) -> None:
    frame = read_metadata(corpus.metadata_path, ["md5hash", "fitzpatrick_scale"])
    assert len(frame) == corpus.num_rows
    assert "three_partition_label" in frame.columns


def test_missing_file_names_the_configuration_keys(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="metadata file not found"):
        read_metadata(tmp_path / "absent.csv", ["a"])


def test_directory_instead_of_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="not a file"):
        read_metadata(tmp_path, ["a"])


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")
    with pytest.raises(MetadataError, match="is empty"):
        read_metadata(path, ["a"])


def test_header_without_rows_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "header.csv"
    path.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="no data rows"):
        read_metadata(path, ["a"])


def test_missing_required_column_lists_the_present_ones(corpus) -> None:
    with pytest.raises(MetadataError) as info:
        read_metadata(corpus.metadata_path, ["fitzpatrick"])
    message = str(info.value)
    assert "missing required column" in message
    assert "fitzpatrick_scale" in message  # suggested as the closest present name
    assert "configs/data/" in message


def test_duplicate_column_names_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup.csv"
    path.write_text("a,a,b\n1,2,3\n", encoding="utf-8")
    with pytest.raises(MetadataError, match="duplicate column name"):
        read_metadata(path, ["a"])


def test_column_names_and_values_are_stripped(tmp_path: Path) -> None:
    path = tmp_path / "spaced.csv"
    path.write_text(" a , b \n x , y \n", encoding="utf-8")
    frame = read_metadata(path, ["a"])
    assert list(frame.columns) == ["a", "b"]
    assert frame.loc[0, "a"] == "x"


def test_whitespace_only_values_become_missing(tmp_path: Path) -> None:
    path = tmp_path / "blank.csv"
    path.write_text('a,b\n1,"   "\n', encoding="utf-8")
    frame = read_metadata(path, ["a"])
    assert pd.isna(frame.loc[0, "b"])


def test_byte_order_mark_does_not_corrupt_the_first_column(tmp_path: Path) -> None:
    path = tmp_path / "bom.csv"
    path.write_bytes("md5hash,x\nid1,1\n".encode("utf-8-sig"))
    frame = read_metadata(path, ["md5hash"])
    assert list(frame.columns) == ["md5hash", "x"]


def test_tsv_separator_is_inferred(tmp_path: Path) -> None:
    path = tmp_path / "table.tsv"
    path.write_text("a\tb\n1\t2\n", encoding="utf-8")
    assert list(read_metadata(path, ["a"]).columns) == ["a", "b"]


def test_unparseable_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text('a,b\n"unterminated,1\n2,3,4,5\n', encoding="utf-8")
    with pytest.raises(MetadataError):
        read_metadata(path, ["a"])


def test_missing_value_census_covers_every_column(corpus) -> None:
    reader = MetadataReader(corpus.metadata_path, ["md5hash"])
    frame = reader.read()
    census = reader.describe_missing_values(frame)
    assert set(census) == set(frame.columns)
    assert all(value == 0 for value in census.values())


# ---------------------------------------------------------------------------
# LabelMapper
# ---------------------------------------------------------------------------


def test_canonical_class_names_map_without_a_mapping() -> None:
    mapper = LabelMapper(LabelConfig())
    outcome = mapper.map_series(pd.Series(["benign", "malignant", "non-neoplastic"]))
    assert outcome.codes.tolist() == [0, 1, 2]
    assert not outcome.unmapped_counts


def test_mapping_is_case_and_separator_insensitive() -> None:
    mapper = LabelMapper(LabelConfig())
    outcome = mapper.map_series(pd.Series(["BENIGN", " Non Neoplastic ", "non_neoplastic"]))
    assert outcome.codes.tolist() == [0, 2, 2]


def test_label_mapping_translates_a_foreign_vocabulary() -> None:
    mapper = LabelMapper(LabelConfig(), {"melanoma": "malignant", "nevus": "benign"})
    outcome = mapper.map_series(pd.Series(["melanoma", "nevus"]))
    assert outcome.names.tolist() == ["malignant", "benign"]


def test_unmapped_values_are_counted_not_dropped() -> None:
    mapper = LabelMapper(LabelConfig())
    outcome = mapper.map_series(pd.Series(["benign", "psoriasis", "psoriasis"]))
    assert outcome.codes.tolist() == [0, UNKNOWN_LABEL, UNKNOWN_LABEL]
    assert outcome.unmapped_counts == {"psoriasis": 2}
    assert outcome.mapped_count == 1


def test_missing_values_are_counted_separately_from_unmapped() -> None:
    mapper = LabelMapper(LabelConfig())
    outcome = mapper.map_series(pd.Series(["benign", None, "psoriasis"]))
    assert outcome.missing_count == 1
    assert outcome.unmapped_count == 1


def test_label_mapping_to_an_unknown_class_is_rejected() -> None:
    with pytest.raises(ConfigError, match="not one of the configured classes"):
        LabelMapper(LabelConfig(), {"melanoma": "cancer"})


def test_blank_label_mapping_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="must not be empty"):
        LabelMapper(LabelConfig(), {"  ": "benign"})


def test_nine_class_vocabulary_is_honoured() -> None:
    mapper = LabelMapper(LabelConfig(scheme=LabelScheme.NINE_CLASS))
    outcome = mapper.map_series(pd.Series(["malignant melanoma", "inflammatory"]))
    assert outcome.codes.tolist() == [8, 4]


# ---------------------------------------------------------------------------
# SkinToneMapper
# ---------------------------------------------------------------------------


def test_fitzpatrick_types_map_to_the_configured_bins() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig())
    outcome, tones = mapper.map_series(pd.Series([1, 2, 3, 4, 5, 6]))
    assert outcome.codes.tolist() == [0, 0, 1, 1, 2, 2]
    assert tones.tolist() == [1, 2, 3, 4, 5, 6]
    assert outcome.names.tolist() == ["light", "light", "medium", "medium", "dark", "dark"]


def test_six_group_granularity_maps_one_to_one() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig(granularity=SkinToneGranularity.SIX))
    outcome, _ = mapper.map_series(pd.Series([1, 4, 6]))
    assert outcome.codes.tolist() == [0, 3, 5]


def test_roman_numerals_are_accepted() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig())
    outcome, tones = mapper.map_series(pd.Series(["I", "type iv", "VI"]))
    assert tones.tolist() == [1, 4, 6]
    assert outcome.codes.tolist() == [0, 1, 2]


def test_string_and_float_encodings_are_accepted() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig())
    _, tones = mapper.map_series(pd.Series(["3", 3.0, " 5 "]))
    assert tones.tolist() == [3, 3, 5]


def test_unknown_sentinel_is_never_read_as_fitzpatrick_type_one() -> None:
    # Regression guard. Normalising "-1" the way class names are normalised
    # turns it into "1", which would silently reclassify every unassignable
    # image as the lightest skin type and corrupt every fairness metric.
    mapper = SkinToneMapper(SensitiveAttributeConfig())
    outcome, tones = mapper.map_series(pd.Series([-1, "-1", -1.0]))
    assert tones.tolist() == [-1, -1, -1]
    assert outcome.codes.tolist() == [UNKNOWN_GROUP] * 3


def test_the_sentinel_counts_as_missing_not_as_unrecognised() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig())
    outcome, tones = mapper.map_series(pd.Series([-1, 9, None, "purple"]))

    assert outcome.codes.tolist() == [UNKNOWN_GROUP] * 4
    assert tones.tolist() == [-1, -1, -1, -1]
    assert outcome.missing_count == 2, "the sentinel and the blank are both 'not recorded'"
    assert set(outcome.unmapped_counts) == {"9", "purple"}


def test_a_custom_sentinel_is_honoured() -> None:
    config = SensitiveAttributeConfig(unknown_value=99)
    outcome, tones = SkinToneMapper(config).map_series(pd.Series([99, 3]))
    assert tones.tolist() == [99, 3]
    assert outcome.missing_count == 1
    assert not outcome.unmapped_counts


def test_source_aliases_extend_the_accepted_encodings() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig(), value_aliases={"12": 1, "56": 5})
    outcome, tones = mapper.map_series(pd.Series(["12", "56"]))
    assert tones.tolist() == [1, 5]
    assert outcome.codes.tolist() == [0, 2]


def test_bins_covering_reports_the_groups_a_band_spans() -> None:
    mapper = SkinToneMapper(SensitiveAttributeConfig())
    assert mapper.bins_covering([1, 2]) == [0]
    assert mapper.bins_covering([2, 3]) == [0, 1]


def test_custom_bins_change_the_group_encoding() -> None:
    config = SensitiveAttributeConfig(bins={"pale": [1, 2, 3], "deep": [4, 5, 6]})
    mapper = SkinToneMapper(config)
    outcome, _ = mapper.map_series(pd.Series([1, 3, 4, 6]))
    assert outcome.codes.tolist() == [0, 0, 1, 1]
    assert mapper.group_names == ("pale", "deep")
