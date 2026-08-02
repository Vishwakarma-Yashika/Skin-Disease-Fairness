"""Tests for the evaluation protocol and the inference engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

import pandas as pd
import pytest
import torch

from skin_fairness.config import ExperimentConfig
from skin_fairness.crossdataset.inference import InferenceEngine
from skin_fairness.crossdataset.protocol import (
    CrossDatasetError,
    build_external_data_config,
    build_plans,
    label_space,
    tone_coverage,
    tone_resolution_of,
)
from skin_fairness.enums import SkinToneGranularity


class TestToneResolution:
    """Which corpora may be reported at per-Fitzpatrick-type granularity."""

    def test_ddi_is_band_resolved_only(self) -> None:
        """DDI records bands, so it cannot support a six-way table.

        This is the misreporting the declaration exists to prevent: DDI's rows
        are mapped onto a band's lowest type, so a six-way report would print
        "Fitzpatrick I" for a row known only to be I or II.
        """
        assert tone_resolution_of("ddi") is SkinToneGranularity.BINNED

    @pytest.mark.parametrize("name", ["fitzpatrick17k", "passion", "dermacon_in"])
    def test_per_type_corpora_support_six_way(self, name: str) -> None:
        """A corpus recording an individual type supports both views."""
        assert tone_resolution_of(name) is SkinToneGranularity.SIX

    def test_unknown_corpus_defaults_to_six(self) -> None:
        """An unregistered name does not crash the capability probe."""
        assert tone_resolution_of("not_a_dataset") is SkinToneGranularity.SIX


class TestPlans:
    """The per-corpus evaluation plan."""

    def test_reference_comes_first(self, cross_dataset_setup: Dict[str, Any]) -> None:
        """The training corpus leads, because every drop is measured from it."""
        plans = build_plans(
            cross_dataset_setup["config"], configs_root=cross_dataset_setup["configs_root"]
        )
        assert plans[0].is_reference
        assert plans[0].name == "fitzpatrick17k"
        assert [item.name for item in plans[1:]] == ["passion", "dermacon_in"]

    def test_per_type_corpus_reports_both_schemes(
        self, cross_dataset_setup: Dict[str, Any]
    ) -> None:
        """A corpus with true type annotation reports six-way and binned."""
        plans = build_plans(
            cross_dataset_setup["config"], configs_root=cross_dataset_setup["configs_root"]
        )
        assert plans[0].schemes == ("fitzpatrick_six", "fitzpatrick_binned")
        assert plans[0].suppressed_schemes == {}

    def test_band_resolved_corpus_suppresses_the_six_way_view(
        self,
        experiment_config_factory: Callable[..., ExperimentConfig],
        make_corpus: Callable[..., Any],
        write_dataset_config: Callable[..., Path],
        configs_root: Path,
    ) -> None:
        """DDI is planned for the binned view only, with the reason recorded."""
        primary = make_corpus("fitzpatrick17k", num_rows=40)
        ddi = make_corpus("ddi", num_rows=30)
        write_dataset_config("ddi", ddi)
        config = experiment_config_factory(primary, external=["ddi"])

        plans = build_plans(config, configs_root=configs_root)
        ddi_plan = plans[1]
        assert ddi_plan.schemes == ("fitzpatrick_binned",)
        assert "fitzpatrick_six" in ddi_plan.suppressed_schemes
        assert "precision" in ddi_plan.suppressed_schemes["fitzpatrick_six"]

    def test_unknown_corpus_is_a_clear_error(self, cross_dataset_setup: Dict[str, Any]) -> None:
        """A dataset with no YAML fails with its name, not a stack trace."""
        with pytest.raises(CrossDatasetError, match="absent_corpus"):
            build_plans(
                cross_dataset_setup["config"],
                configs_root=cross_dataset_setup["configs_root"],
                datasets=["absent_corpus"],
            )

    def test_training_corpus_is_not_evaluated_twice(
        self, cross_dataset_setup: Dict[str, Any]
    ) -> None:
        """Naming the training corpus as external does not duplicate it."""
        plans = build_plans(
            cross_dataset_setup["config"],
            configs_root=cross_dataset_setup["configs_root"],
            datasets=["fitzpatrick17k"],
        )
        assert [item.name for item in plans] == ["fitzpatrick17k"]


class TestExternalConfigInheritance:
    """What the protocol holds constant across corpora - requirement 2."""

    def test_transforms_are_inherited_from_the_experiment(
        self, cross_dataset_setup: Dict[str, Any]
    ) -> None:
        """A corpus is evaluated at the training resolution, not its own.

        A model scored at a different input size is a different experiment, so
        this inheritance is what makes the numbers comparable at all.
        """
        config = cross_dataset_setup["config"]
        external = build_external_data_config(
            config, "passion", cross_dataset_setup["configs_root"]
        )
        assert external.transforms.image_size == config.data.transforms.image_size

    def test_grouping_definition_is_inherited_whole(
        self, cross_dataset_setup: Dict[str, Any]
    ) -> None:
        """Bin definitions come from the experiment, never from the corpus.

        Inheriting only the granularity would let "dark" mean V-VI on one
        corpus and IV-VI on another while both appeared in the same table.
        """
        config = cross_dataset_setup["config"]
        external = build_external_data_config(
            config, "dermacon_in", cross_dataset_setup["configs_root"]
        )
        assert external.sensitive_attribute.bins == config.data.sensitive_attribute.bins
        assert (
            external.sensitive_attribute.granularity == config.data.sensitive_attribute.granularity
        )

    def test_label_scheme_is_inherited(self, cross_dataset_setup: Dict[str, Any]) -> None:
        """A 3-class model cannot be scored against a 9-class target."""
        config = cross_dataset_setup["config"]
        external = build_external_data_config(
            config, "passion", cross_dataset_setup["configs_root"]
        )
        assert external.label.scheme == config.data.label.scheme


class TestCoverageHelpers:
    """Label-space and tone-coverage reporting."""

    def test_label_space_lists_only_present_classes(self) -> None:
        """A corpus covering two of three classes reports two."""
        frame = pd.DataFrame({"label": [0, 0, 1, 1]})
        assert label_space(frame, ("benign", "malignant", "non-neoplastic")) == (
            "benign",
            "malignant",
        )

    def test_label_space_of_an_empty_frame_is_empty(self) -> None:
        """No rows means no covered classes, not all of them."""
        assert label_space(pd.DataFrame({"label": []}), ("a", "b")) == ()

    def test_tone_coverage_counts_unknowns_separately(self) -> None:
        """Unusable annotations are counted, never folded into a real group."""
        frame = pd.DataFrame({"skin_tone": [1, 1, 3, 6, -1, 0, 99]})
        counts = tone_coverage(frame)
        assert counts["fitzpatrick_1"] == 2
        assert counts["fitzpatrick_3"] == 1
        assert counts["fitzpatrick_6"] == 1
        assert counts["unknown"] == 3


class TestInferenceEngine:
    """Loading one checkpoint and applying it."""

    def test_missing_checkpoint_names_the_fix(
        self, cross_dataset_setup: Dict[str, Any], tmp_path: Path
    ) -> None:
        """A missing checkpoint tells the user to train first."""
        with pytest.raises(CrossDatasetError, match="Train a model first"):
            InferenceEngine(cross_dataset_setup["config"], tmp_path / "absent.ckpt")

    def test_checkpoint_identity_is_recorded(self, cross_dataset_setup: Dict[str, Any]) -> None:
        """The digest and epoch are captured so a number can be traced."""
        engine = InferenceEngine(cross_dataset_setup["config"], cross_dataset_setup["checkpoint"])
        assert len(engine.checkpoint.sha256) == 64
        assert engine.checkpoint.epoch == 3
        assert engine.checkpoint.monitor == "val/macro_f1"

    def test_auxiliary_head_is_tolerated_and_reported(
        self,
        cross_dataset_setup: Dict[str, Any],
        checkpoint_factory: Callable[..., Path],
    ) -> None:
        """A checkpoint with extra parameters loads - requirement 13.

        A future mitigation method adds an adversary head. Its checkpoint must
        evaluate through this pipeline unchanged, with the unused parameters
        reported rather than causing a load failure.
        """
        path = checkpoint_factory(
            cross_dataset_setup["config"], name="with_adversary.ckpt", extra_keys=True
        )
        engine = InferenceEngine(cross_dataset_setup["config"], path)
        assert "adversary.weight" in engine.checkpoint.unexpected_keys
        assert engine.checkpoint.missing_keys == ()

    def test_checkpoint_for_another_architecture_is_rejected(
        self, cross_dataset_setup: Dict[str, Any], tmp_path: Path
    ) -> None:
        """Missing parameters are an error, not a silently random model.

        Loading a partial state dict would score an unspecified mixture of
        trained and freshly-initialised weights and report it as a result.
        """
        path = tmp_path / "wrong.ckpt"
        torch.save({"model": {"head.fc.weight": torch.zeros(3, 4)}}, path)
        with pytest.raises(CrossDatasetError, match="missing"):
            InferenceEngine(cross_dataset_setup["config"], path)

    def test_checkpoint_without_weights_is_rejected(
        self, cross_dataset_setup: Dict[str, Any], tmp_path: Path
    ) -> None:
        """An empty state dictionary fails with what the payload did contain.

        ``CheckpointManager.load`` only checks that a ``model`` key exists, so a
        payload carrying an empty one reaches the engine and must be rejected
        there rather than silently scoring randomly-initialised weights.
        """
        from skin_fairness.training.checkpoint import CHECKPOINT_FORMAT

        path = tmp_path / "empty.ckpt"
        torch.save({"format": CHECKPOINT_FORMAT, "model": {}, "state": {"epoch": 1}}, path)
        with pytest.raises(CrossDatasetError, match="no model weights"):
            InferenceEngine(cross_dataset_setup["config"], path)

    def test_corrupt_checkpoint_names_the_file(
        self, cross_dataset_setup: Dict[str, Any], tmp_path: Path
    ) -> None:
        """A file that is not a checkpoint fails with its path, not a traceback."""
        path = tmp_path / "garbage.ckpt"
        path.write_bytes(b"not a checkpoint")
        with pytest.raises(CrossDatasetError, match="garbage.ckpt"):
            InferenceEngine(cross_dataset_setup["config"], path)

    def test_ema_weights_are_preferred(
        self, cross_dataset_setup: Dict[str, Any], tmp_path: Path
    ) -> None:
        """When a run kept EMA weights, those are the evaluated ones.

        They are the weights the run's own validation metrics describe, so
        scoring the raw ones would report a different model than the checkpoint
        was selected on.
        """
        from skin_fairness.models.model import build_model

        config = cross_dataset_setup["config"]
        model, _ = build_model(config.model, config.num_classes)
        raw = model.state_dict()
        ema = {name: torch.zeros_like(value) for name, value in raw.items()}

        path = tmp_path / "ema.ckpt"
        torch.save({"model": raw, "ema": ema, "state": {"epoch": 2}}, path)

        engine = InferenceEngine(config, path)
        loaded = engine.model.state_dict()
        weight_key = next(key for key in ema if loaded[key].numel() > 1)
        assert torch.count_nonzero(loaded[weight_key]) == 0
