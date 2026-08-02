"""Tests for YAML composition, overrides, interpolation and typed construction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

from skin_fairness.config import (
    ExperimentConfig,
    apply_overrides,
    build_dataclass,
    compose_config_dict,
    config_to_dict,
    deep_merge,
    find_configs_root,
    flatten_config,
    load_config,
    load_config_dict,
    resolve_interpolations,
    save_config,
)
from skin_fairness.enums import LabelScheme, SkinToneGranularity
from skin_fairness.exceptions import ConfigError

# ---------------------------------------------------------------------------
# deep_merge
# ---------------------------------------------------------------------------


def test_deep_merge_recurses_into_nested_mappings() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    override = {"a": {"c": 20, "e": 30}}
    assert deep_merge(base, override) == {"a": {"b": 1, "c": 20, "e": 30}, "d": 3}


def test_deep_merge_replaces_lists_wholesale() -> None:
    merged = deep_merge({"metrics": ["a", "b", "c"]}, {"metrics": ["z"]})
    assert merged["metrics"] == ["z"]


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1}}
    override = {"a": {"b": 2}}
    deep_merge(base, override)
    assert base == {"a": {"b": 1}}
    assert override == {"a": {"b": 2}}


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def test_defaults_compose_at_root_and_under_a_group(write_yaml, tmp_path: Path) -> None:
    write_yaml("configs/base.yaml", {"seed": 1, "training": {"epochs": 10}})
    write_yaml("configs/model/resnet50.yaml", {"backbone": "resnet50", "drop_rate": 0.2})
    write_yaml(
        "configs/experiment/run.yaml",
        {"defaults": ["base", {"model": "resnet50"}], "name": "run", "seed": 7},
    )

    tree = compose_config_dict(tmp_path / "configs/experiment/run.yaml")

    assert tree["seed"] == 7, "the file's own body must win over its defaults"
    assert tree["training"]["epochs"] == 10
    assert tree["model"] == {"backbone": "resnet50", "drop_rate": 0.2}
    assert "defaults" not in tree


def test_later_defaults_override_earlier_ones(write_yaml, tmp_path: Path) -> None:
    write_yaml("configs/base.yaml", {"training": {"epochs": 50, "log_every_n_steps": 50}})
    write_yaml("configs/recipe/fast.yaml", {"training": {"epochs": 2}})
    write_yaml("configs/experiment/run.yaml", {"defaults": ["base", "recipe/fast"], "name": "run"})

    tree = compose_config_dict(tmp_path / "configs/experiment/run.yaml")

    assert tree["training"] == {"epochs": 2, "log_every_n_steps": 50}


def test_self_marker_positions_the_body_earlier(write_yaml, tmp_path: Path) -> None:
    write_yaml("configs/base.yaml", {"seed": 1})
    write_yaml("configs/recipe/fast.yaml", {"seed": 99})
    write_yaml(
        "configs/experiment/run.yaml",
        {"defaults": ["base", "_self_", "recipe/fast"], "name": "run", "seed": 7},
    )

    tree = compose_config_dict(tmp_path / "configs/experiment/run.yaml")

    assert tree["seed"] == 99, "_self_ places the body before the later default"


def test_nested_defaults_are_resolved_relative_to_the_referring_file(
    write_yaml, tmp_path: Path
) -> None:
    write_yaml("configs/data/primary.yaml", {"dataset": {"name": "primary"}, "cache": True})
    write_yaml("configs/data/external.yaml", {"defaults": ["primary"], "dataset": {"name": "ext"}})
    write_yaml("configs/experiment/run.yaml", {"defaults": [{"data": "external"}], "name": "run"})

    tree = compose_config_dict(tmp_path / "configs/experiment/run.yaml")

    assert tree["data"] == {"dataset": {"name": "ext"}, "cache": True}


def test_null_default_entry_removes_an_inherited_group(write_yaml, tmp_path: Path) -> None:
    write_yaml("configs/base.yaml", {"wandb": {"enabled": True}})
    write_yaml("configs/experiment/run.yaml", {"defaults": ["base", {"wandb": None}], "name": "r"})

    tree = compose_config_dict(tmp_path / "configs/experiment/run.yaml")

    assert "wandb" not in tree


def test_cyclic_defaults_are_rejected(write_yaml, tmp_path: Path) -> None:
    write_yaml("configs/a.yaml", {"defaults": ["b"]})
    write_yaml("configs/b.yaml", {"defaults": ["a"]})

    with pytest.raises(ConfigError, match="cyclic"):
        compose_config_dict(tmp_path / "configs/a.yaml")


def test_missing_default_reports_the_paths_it_tried(write_yaml, tmp_path: Path) -> None:
    write_yaml("configs/experiment/run.yaml", {"defaults": [{"model": "nonexistent"}]})

    with pytest.raises(ConfigError, match="could not resolve"):
        compose_config_dict(tmp_path / "configs/experiment/run.yaml")


def test_missing_file_is_reported_clearly(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="configuration file not found"):
        compose_config_dict(tmp_path / "absent.yaml")


def test_non_mapping_document_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="must be a mapping"):
        compose_config_dict(path)


def test_find_configs_root_locates_the_enclosing_configs_directory(tmp_path: Path) -> None:
    target = tmp_path / "configs" / "experiment" / "run.yaml"
    target.parent.mkdir(parents=True)
    target.touch()
    assert find_configs_root(target) == tmp_path / "configs"


def test_find_configs_root_falls_back_to_the_containing_directory(tmp_path: Path) -> None:
    target = tmp_path / "run.yaml"
    target.touch()
    assert find_configs_root(target) == tmp_path


# ---------------------------------------------------------------------------
# Overrides
# ---------------------------------------------------------------------------


def test_overrides_parse_values_as_yaml() -> None:
    tree = apply_overrides(
        {"training": {"epochs": 50}},
        [
            "training.epochs=5",
            "model.pretrained=false",
            "seed=7",
            "fairness.metrics=[accuracy_gap, tpr_gap]",
            "model.pretrained_path=null",
        ],
    )

    assert tree["training"]["epochs"] == 5 and isinstance(tree["training"]["epochs"], int)
    assert tree["model"]["pretrained"] is False
    assert tree["seed"] == 7
    assert tree["fairness"]["metrics"] == ["accuracy_gap", "tpr_gap"]
    assert tree["model"]["pretrained_path"] is None


def test_override_creates_missing_intermediate_mappings() -> None:
    tree = apply_overrides({}, ["a.b.c=1"])
    assert tree == {"a": {"b": {"c": 1}}}


def test_override_value_may_contain_an_equals_sign() -> None:
    tree = apply_overrides({}, ["description=a=b"])
    assert tree["description"] == "a=b"


def test_malformed_override_is_rejected() -> None:
    with pytest.raises(ConfigError, match="expected the form"):
        apply_overrides({}, ["training.epochs"])


def test_override_through_a_scalar_is_rejected() -> None:
    with pytest.raises(ConfigError, match="not a mapping"):
        apply_overrides({"training": 3}, ["training.epochs=5"])


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------


def test_whole_string_interpolation_preserves_the_referenced_type() -> None:
    tree = resolve_interpolations({"a": {"b": 32}, "c": "${a.b}"})
    assert tree["c"] == 32 and isinstance(tree["c"], int)


def test_embedded_interpolation_substitutes_textually() -> None:
    tree = resolve_interpolations({"project": "skin", "run": "${project}-v1"})
    assert tree["run"] == "skin-v1"


def test_chained_interpolations_resolve() -> None:
    tree = resolve_interpolations({"a": "root", "b": "${a}/x", "c": "${b}/y"})
    assert tree["c"] == "root/x/y"


def test_environment_interpolation_uses_a_fallback(monkeypatch) -> None:
    monkeypatch.delenv("SKIN_FAIRNESS_TEST_VAR", raising=False)
    tree = resolve_interpolations({"entity": "${env:SKIN_FAIRNESS_TEST_VAR,default_team}"})
    assert tree["entity"] == "default_team"


def test_environment_interpolation_reads_the_variable(monkeypatch) -> None:
    monkeypatch.setenv("SKIN_FAIRNESS_TEST_VAR", "my_team")
    tree = resolve_interpolations({"entity": "${env:SKIN_FAIRNESS_TEST_VAR}"})
    assert tree["entity"] == "my_team"


def test_missing_environment_variable_without_fallback_is_rejected(monkeypatch) -> None:
    monkeypatch.delenv("SKIN_FAIRNESS_TEST_VAR", raising=False)
    with pytest.raises(ConfigError, match="is not set"):
        resolve_interpolations({"entity": "${env:SKIN_FAIRNESS_TEST_VAR}"})


def test_now_interpolation_formats_a_timestamp() -> None:
    tree = resolve_interpolations({"stamp": "${now:%Y}"})
    assert len(tree["stamp"]) == 4 and tree["stamp"].isdigit()


def test_unresolvable_reference_is_rejected() -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        resolve_interpolations({"a": "${missing.key}"})


def test_interpolation_cycle_is_rejected() -> None:
    with pytest.raises(ConfigError, match="does not exist|did not converge"):
        resolve_interpolations({"a": "${b}", "b": "${a}"})


# ---------------------------------------------------------------------------
# Typed construction
# ---------------------------------------------------------------------------


def test_build_dataclass_coerces_enums_case_insensitively(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["label"] = {"scheme": "NINE-CLASS"}
    minimal_tree["fairness"] = {"positive_classes": ["malignant melanoma"]}
    config = build_dataclass(ExperimentConfig, minimal_tree)
    assert config.data.label.scheme is LabelScheme.NINE_CLASS
    assert config.num_classes == 9


def test_unknown_key_is_rejected_with_a_suggestion(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["loader"] = {"batchsize": 8}
    with pytest.raises(ConfigError, match="unknown configuration key"):
        build_dataclass(ExperimentConfig, minimal_tree)


def test_missing_required_key_is_reported_by_dotted_path() -> None:
    with pytest.raises(ConfigError, match="data.dataset.root"):
        build_dataclass(
            ExperimentConfig,
            {
                "name": "x",
                "data": {
                    "dataset": {
                        "name": "d",
                        "metadata_file": "m.csv",
                        "image_dir": "images",
                        "image_column": "id",
                    }
                },
            },
        )


def test_integer_field_rejects_a_boolean(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["training"] = {"epochs": True}
    with pytest.raises(ConfigError, match="expected an integer"):
        build_dataclass(ExperimentConfig, minimal_tree)


def test_string_field_rejects_a_number(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["model"] = {"backbone": 50}
    with pytest.raises(ConfigError, match="expected a string"):
        build_dataclass(ExperimentConfig, minimal_tree)


def test_optional_field_accepts_null(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["model"] = {"num_classes": None, "head_hidden_dim": None}
    config = build_dataclass(ExperimentConfig, minimal_tree)
    assert config.model.num_classes is None


def test_tuple_field_is_built_from_a_list(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["optimizer"] = {"betas": [0.95, 0.98]}
    config = build_dataclass(ExperimentConfig, minimal_tree)
    assert config.optimizer.betas == (0.95, 0.98)


def test_dict_field_is_built_from_a_mapping(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["data"]["sensitive_attribute"] = {
        "granularity": "binned",
        "bins": {"pale": [1, 2, 3], "deep": [4, 5, 6]},
    }
    config = build_dataclass(ExperimentConfig, minimal_tree)
    assert config.group_names == ("pale", "deep")
    assert config.data.sensitive_attribute.value_to_group_index[5] == 1


def test_invalid_enum_value_lists_the_legal_values(minimal_tree: Dict[str, Any]) -> None:
    minimal_tree["scheduler"] = {"name": "cosinne"}
    with pytest.raises(ConfigError, match="not a valid SchedulerName"):
        build_dataclass(ExperimentConfig, minimal_tree)


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------


def test_config_survives_a_save_and_reload_round_trip(
    minimal_config: ExperimentConfig, tmp_path: Path
) -> None:
    path = save_config(minimal_config, tmp_path / "resolved.yaml")
    reloaded = load_config(path)
    assert config_to_dict(reloaded) == config_to_dict(minimal_config)


def test_config_to_dict_contains_only_primitives(minimal_config: ExperimentConfig) -> None:
    import json

    payload = config_to_dict(minimal_config)
    json.dumps(payload)  # raises TypeError if a non-primitive survived
    assert payload["data"]["label"]["scheme"] == "three_class"


def test_flatten_config_produces_scalar_leaves(minimal_config: ExperimentConfig) -> None:
    flat = flatten_config(minimal_config)
    assert flat["data/loader/batch_size"] == 32
    assert flat["name"] == "unit_test"
    assert isinstance(flat["fairness/metrics"], str)


def test_load_config_applies_overrides_and_extra(write_yaml, tmp_path: Path) -> None:
    write_yaml(
        "configs/experiment/run.yaml",
        {
            "name": "run",
            "data": {
                "dataset": {
                    "name": "fitzpatrick17k",
                    "root": "fitzpatrick17k",
                    "metadata_file": "fitzpatrick17k.csv",
                    "image_dir": "images",
                    "image_column": "md5hash",
                },
                "split": {"strategy": "stratified"},
            },
        },
    )

    config = load_config(
        tmp_path / "configs/experiment/run.yaml",
        overrides=["training.epochs=30", "seed=11"],
        extra={"description": "from extra"},
    )

    assert config.training.epochs == 30
    assert config.seed == 11
    assert config.description == "from extra"


def test_load_config_dict_returns_plain_dictionaries(write_yaml, tmp_path: Path) -> None:
    write_yaml("configs/experiment/run.yaml", {"name": "run", "seed": 3})
    tree = load_config_dict(tmp_path / "configs/experiment/run.yaml")
    assert tree == {"name": "run", "seed": 3}


# ---------------------------------------------------------------------------
# Shipped configurations
# ---------------------------------------------------------------------------


def _experiment_files(configs_root: Path) -> list[Path]:
    return sorted((configs_root / "experiment").glob("*.yaml"))


def test_every_shipped_experiment_config_loads(configs_root: Path) -> None:
    files = _experiment_files(configs_root)
    assert files, "no experiment configurations were found"
    for path in files:
        config = load_config(path, configs_root=configs_root)
        assert config.name
        assert config.num_classes >= 2
        assert config.num_groups >= 2


def test_primary_baseline_matches_the_agreed_architecture(configs_root: Path) -> None:
    config = load_config(
        configs_root / "experiment" / "baseline_resnet50_three_class.yaml",
        configs_root=configs_root,
    )

    assert config.data.dataset.name == "fitzpatrick17k"
    assert config.data.label.scheme is LabelScheme.THREE_CLASS
    assert config.class_names == ("benign", "malignant", "non-neoplastic")
    assert config.data.sensitive_attribute.granularity is SkinToneGranularity.BINNED
    assert config.group_names == ("light", "medium", "dark")
    assert config.evaluation.external_datasets == ["ddi", "passion", "dermacon_in"]
    assert config.wandb.project == config.project, "the ${project} interpolation must resolve"


def test_nine_class_experiment_derives_a_nine_way_head(configs_root: Path) -> None:
    config = load_config(
        configs_root / "experiment" / "baseline_resnet50_nine_class.yaml",
        configs_root=configs_root,
    )
    assert config.num_classes == 9
    assert config.model.num_classes is None, "head width must stay derived, never duplicated"


def test_six_group_granularity_is_reachable_by_override(configs_root: Path) -> None:
    config = load_config(
        configs_root / "experiment" / "baseline_resnet50_three_class.yaml",
        overrides=["data.sensitive_attribute.granularity=six"],
        configs_root=configs_root,
    )
    assert config.num_groups == 6
    assert config.group_names[0] == "fitzpatrick_i"


def test_every_shipped_dataset_config_loads_as_the_primary_dataset(configs_root: Path) -> None:
    for path in sorted((configs_root / "data").glob("*.yaml")):
        tree = load_config_dict(
            configs_root / "experiment" / "baseline_resnet50_three_class.yaml",
            overrides=[],
            configs_root=configs_root,
        )
        tree["data"] = compose_config_dict(path, configs_root)
        tree["name"] = path.stem
        config = build_dataclass(ExperimentConfig, tree)
        assert config.data.dataset.name == path.stem
