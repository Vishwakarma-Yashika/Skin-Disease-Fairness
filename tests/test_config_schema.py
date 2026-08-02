"""Tests for the configuration invariants enforced by the schema."""

from __future__ import annotations

from typing import Any, Dict

import pytest

from skin_fairness.config import ExperimentConfig, build_dataclass
from skin_fairness.constants import (
    NINE_CLASS_NAMES,
    SKIN_TONE_BIN_NAMES,
    THREE_CLASS_NAMES,
    fitzpatrick_to_bin,
    fitzpatrick_to_group_index,
    group_index_map,
)
from skin_fairness.enums import LabelScheme, SkinToneGranularity, StrEnum
from skin_fairness.exceptions import ConfigError


def _build(tree: Dict[str, Any]) -> ExperimentConfig:
    return build_dataclass(ExperimentConfig, tree)


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------


def test_class_count_is_derived_from_the_label_scheme(minimal_tree: Dict[str, Any]) -> None:
    assert _build(minimal_tree).num_classes == len(THREE_CLASS_NAMES) == 3

    minimal_tree["data"]["label"] = {"scheme": "nine_class"}
    minimal_tree["fairness"] = {"positive_classes": ["malignant melanoma"]}
    assert _build(minimal_tree).num_classes == len(NINE_CLASS_NAMES) == 9


def test_default_granularity_is_the_three_skin_tone_bins(minimal_tree: Dict[str, Any]) -> None:
    config = _build(minimal_tree)
    assert config.data.sensitive_attribute.granularity is SkinToneGranularity.BINNED
    assert config.group_names == SKIN_TONE_BIN_NAMES == ("light", "medium", "dark")


def test_six_group_granularity_maps_types_one_to_one(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["sensitive_attribute"] = {"granularity": "six"}
    config = _build(minimal_tree)
    assert config.num_groups == 6
    assert config.data.sensitive_attribute.value_to_group_index == {
        1: 0,
        2: 1,
        3: 2,
        4: 3,
        5: 4,
        6: 5,
    }


def test_label_column_is_derived_from_the_scheme(minimal_tree: Dict[str, Any]) -> None:
    assert _build(minimal_tree).data.label.resolved_label_column == "three_partition_label"
    minimal_tree["data"]["label"] = {"scheme": "nine_class"}
    minimal_tree["fairness"] = {"positive_classes": ["malignant melanoma"]}
    assert _build(minimal_tree).data.label.resolved_label_column == "nine_partition_label"


def test_effective_batch_size_accounts_for_accumulation(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["loader"] = {"batch_size": 16}
    minimal_tree["training"] = {"grad_accum_steps": 4}
    assert _build(minimal_tree).effective_batch_size == 64


def test_eval_batch_size_defaults_to_double_the_training_batch(
    minimal_tree: Dict[str, Any],
) -> None:
    minimal_tree["data"]["loader"] = {"batch_size": 24}
    assert _build(minimal_tree).data.loader.resolved_eval_batch_size == 48


def test_persistent_workers_are_disabled_without_worker_processes(
    minimal_tree: Dict[str, Any],
) -> None:
    minimal_tree["data"]["loader"] = {"num_workers": 0, "persistent_workers": True}
    loader = _build(minimal_tree).data.loader
    assert loader.effective_persistent_workers is False
    assert loader.effective_prefetch_factor is None


def test_grad_scaler_is_only_needed_for_float16(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {"amp": {"enabled": True, "dtype": "bfloat16"}}
    assert _build(minimal_tree).training.amp.needs_grad_scaler is False

    minimal_tree["training"] = {"amp": {"enabled": True, "dtype": "float16"}}
    assert _build(minimal_tree).training.amp.needs_grad_scaler is True


# ---------------------------------------------------------------------------
# Cross-section invariants
# ---------------------------------------------------------------------------


def test_head_width_contradicting_the_label_scheme_is_rejected(
    minimal_tree: Dict[str, Any],
) -> None:
    minimal_tree["model"] = {"num_classes": 9}
    with pytest.raises(ConfigError, match="model.num_classes"):
        _build(minimal_tree)


def test_matching_explicit_head_width_is_accepted(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["model"] = {"num_classes": 3}
    assert _build(minimal_tree).model.num_classes == 3


def test_determinism_and_cudnn_benchmark_cannot_both_be_enabled(
    minimal_tree: Dict[str, Any],
) -> None:
    minimal_tree["deterministic"] = True
    minimal_tree["cudnn_benchmark"] = True
    with pytest.raises(ConfigError, match="cudnn_benchmark"):
        _build(minimal_tree)


def test_positive_classes_must_exist_in_the_label_vocabulary(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["fairness"] = {"positive_classes": ["melanoma"]}
    with pytest.raises(ConfigError, match="fairness.positive_classes"):
        _build(minimal_tree)


def test_positive_classes_cannot_cover_every_class(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["fairness"] = {
        "positive_classes": ["benign", "malignant", "non-neoplastic"],
    }
    with pytest.raises(ConfigError, match="at least one class must remain negative"):
        _build(minimal_tree)


def test_positive_class_indices_follow_the_vocabulary_order(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["label"] = {"scheme": "nine_class"}
    minimal_tree["fairness"] = {
        "positive_classes": ["malignant melanoma", "malignant dermal"],
    }
    config = _build(minimal_tree)
    assert config.positive_class_indices == (6, 8)
    assert [config.class_names[index] for index in config.positive_class_indices] == [
        "malignant dermal",
        "malignant melanoma",
    ]


def test_nine_class_scheme_rejects_the_three_class_positive_default(
    minimal_tree: Dict[str, Any],
) -> None:
    minimal_tree["data"]["label"] = {"scheme": "nine_class"}
    with pytest.raises(ConfigError, match="must be named explicitly"):
        _build(minimal_tree)


def test_reference_group_must_exist_in_the_group_vocabulary(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["fairness"] = {"reference_group": "pale"}
    with pytest.raises(ConfigError, match="fairness.reference_group"):
        _build(minimal_tree)


def test_primary_fairness_metric_must_be_reported(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["fairness"] = {
        "metrics": ["accuracy_gap"],
        "primary_metric": "worst_group_accuracy",
    }
    with pytest.raises(ConfigError, match="fairness.primary_metric"):
        _build(minimal_tree)


def test_reweighting_combined_with_a_balanced_sampler_is_rejected(
    minimal_tree: Dict[str, Any],
) -> None:
    minimal_tree["fairness"] = {"mitigation": {"method": "reweight"}}
    minimal_tree["data"]["sampler"] = {"name": "class_group_balanced"}
    with pytest.raises(ConfigError, match="applies the same correction twice"):
        _build(minimal_tree)


def test_resampling_combined_with_a_balanced_sampler_is_accepted(
    minimal_tree: Dict[str, Any],
) -> None:
    minimal_tree["fairness"] = {"mitigation": {"method": "resample"}}
    minimal_tree["data"]["sampler"] = {"name": "class_group_balanced"}
    assert _build(minimal_tree).data.sampler.name.value == "class_group_balanced"


def test_manual_class_weights_must_match_the_class_count(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["loss"] = {"class_weighting": "manual", "manual_class_weights": [1.0, 2.0]}
    with pytest.raises(ConfigError, match="loss.manual_class_weights"):
        _build(minimal_tree)


def test_manual_weighting_without_weights_is_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["loss"] = {"class_weighting": "manual"}
    with pytest.raises(ConfigError, match="must be provided"):
        _build(minimal_tree)


def test_warmup_longer_than_training_is_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {"epochs": 3}
    minimal_tree["scheduler"] = {"warmup_epochs": 5}
    with pytest.raises(ConfigError, match="scheduler.warmup_epochs"):
        _build(minimal_tree)


def test_unreachable_early_stopping_patience_is_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {
        "epochs": 5,
        "early_stopping": {"enabled": True, "patience": 10},
    }
    minimal_tree["scheduler"] = {"warmup_epochs": 0}
    with pytest.raises(ConfigError, match="early_stopping.patience"):
        _build(minimal_tree)


def test_milestones_beyond_the_training_horizon_are_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {"epochs": 20}
    minimal_tree["scheduler"] = {"name": "multistep", "milestones": [5, 50]}
    with pytest.raises(ConfigError, match="beyond training.epochs"):
        _build(minimal_tree)


def test_auto_resume_requires_the_last_checkpoint(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {"checkpoint": {"resume_mode": "auto", "save_last": False}}
    with pytest.raises(ConfigError, match="save_last"):
        _build(minimal_tree)


def test_path_resume_requires_a_path(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {"checkpoint": {"resume_mode": "path"}}
    with pytest.raises(ConfigError, match="resume_path"):
        _build(minimal_tree)


def test_grouped_splitting_without_a_grouping_key_is_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["split"] = {"strategy": "stratified_group"}
    with pytest.raises(ConfigError, match="group_column"):
        _build(minimal_tree)


def test_grouped_splitting_accepts_a_subject_column(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["dataset"]["subject_column"] = "patient_id"
    minimal_tree["data"]["split"] = {"strategy": "stratified_group"}
    assert _build(minimal_tree).data.split.strategy.value == "stratified_group"


def test_split_fractions_must_sum_to_one(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["split"] = {
        "strategy": "stratified",
        "train_fraction": 0.8,
        "val_fraction": 0.15,
        "test_fraction": 0.15,
    }
    with pytest.raises(ConfigError, match="must sum to 1.0"):
        _build(minimal_tree)


def test_predefined_split_requires_a_split_file(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["split"] = {"strategy": "predefined"}
    with pytest.raises(ConfigError, match="split_file"):
        _build(minimal_tree)


def test_calibration_requires_a_validation_split(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["evaluation"] = {"calibration": {"method": "group_temperature"}}
    minimal_tree["data"]["split"] = {
        "strategy": "stratified",
        "train_fraction": 0.8,
        "val_fraction": 0.0,
        "test_fraction": 0.2,
    }
    with pytest.raises(ConfigError, match="val_fraction"):
        _build(minimal_tree)


def test_calibration_cannot_be_fitted_on_the_test_split(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["evaluation"] = {"calibration": {"method": "temperature", "fit_split": "test"}}
    with pytest.raises(ConfigError, match="fit_split"):
        _build(minimal_tree)


def test_external_evaluation_requires_external_datasets(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {"evaluate_external_at_end": True}
    minimal_tree["evaluation"] = {"external_datasets": []}
    with pytest.raises(ConfigError, match="external_datasets"):
        _build(minimal_tree)


# ---------------------------------------------------------------------------
# Sensitive attribute bins
# ---------------------------------------------------------------------------


def test_overlapping_bins_are_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["sensitive_attribute"] = {
        "bins": {"light": [1, 2, 3], "medium": [3, 4], "dark": [5, 6]}
    }
    with pytest.raises(ConfigError, match="must be disjoint"):
        _build(minimal_tree)


def test_incomplete_bins_are_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["sensitive_attribute"] = {"bins": {"light": [1, 2], "dark": [5, 6]}}
    with pytest.raises(ConfigError, match="does not cover"):
        _build(minimal_tree)


def test_bins_with_an_out_of_range_type_are_rejected(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["sensitive_attribute"] = {
        "bins": {"light": [0, 1, 2], "medium": [3, 4], "dark": [5, 6]}
    }
    with pytest.raises(ConfigError, match="not a valid Fitzpatrick type"):
        _build(minimal_tree)


def test_unknown_sentinel_cannot_collide_with_a_real_type(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["sensitive_attribute"] = {"unknown_value": 3}
    with pytest.raises(ConfigError, match="unknown_value"):
        _build(minimal_tree)


def test_custom_bins_define_the_group_order(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["sensitive_attribute"] = {
        "bins": {"i_ii_iii": [1, 2, 3], "iv_v_vi": [4, 5, 6]}
    }
    config = _build(minimal_tree)
    assert config.group_names == ("i_ii_iii", "iv_v_vi")
    assert config.data.sensitive_attribute.value_to_group_index == {
        1: 0,
        2: 0,
        3: 0,
        4: 1,
        5: 1,
        6: 1,
    }


# ---------------------------------------------------------------------------
# Domain constants
# ---------------------------------------------------------------------------


def test_fitzpatrick_binning_matches_the_agreed_definition() -> None:
    assert [fitzpatrick_to_bin(value) for value in (1, 2)] == ["light", "light"]
    assert [fitzpatrick_to_bin(value) for value in (3, 4)] == ["medium", "medium"]
    assert [fitzpatrick_to_bin(value) for value in (5, 6)] == ["dark", "dark"]


def test_binning_an_unknown_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside the valid range"):
        fitzpatrick_to_bin(-1)


def test_group_index_map_is_consistent_across_granularities() -> None:
    binned = group_index_map(SkinToneGranularity.BINNED)
    assert binned == {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}
    assert fitzpatrick_to_group_index(6, SkinToneGranularity.SIX) == 5


def test_class_vocabularies_are_ordered_and_unique() -> None:
    assert len(set(THREE_CLASS_NAMES)) == 3
    assert len(set(NINE_CLASS_NAMES)) == 9
    assert list(NINE_CLASS_NAMES) == sorted(NINE_CLASS_NAMES)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


def test_enum_parsing_normalises_case_and_separators() -> None:
    assert LabelScheme.parse("THREE-CLASS") is LabelScheme.THREE_CLASS
    assert LabelScheme.parse("  three_class  ") is LabelScheme.THREE_CLASS
    assert LabelScheme.parse(LabelScheme.NINE_CLASS) is LabelScheme.NINE_CLASS


def test_enum_parsing_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="is not a valid LabelScheme"):
        LabelScheme.parse("four_class")


def test_enum_renders_as_its_value() -> None:
    assert f"{LabelScheme.THREE_CLASS}" == "three_class"
    assert issubclass(LabelScheme, StrEnum)
