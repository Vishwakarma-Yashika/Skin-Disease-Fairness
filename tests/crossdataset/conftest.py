"""Fixtures for the cross-dataset tests.

These tests build **real** corpora on disk and a **real** checkpoint, then drive
the whole pipeline. Mocking the model or the loaders here would leave the part
most likely to break - the join between a corpus's prepared frame, the loader's
batch and the exported prediction row - completely untested.

External corpora need a configuration tree, because the protocol composes each
one from ``configs/data/<name>.yaml``. The fixtures write a miniature tree so
the composition path is exercised exactly as it is in production.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest
import torch
import yaml

from skin_fairness.config import ExperimentConfig, build_dataclass
from skin_fairness.enums import SplitName
from skin_fairness.models.model import build_model

# The data fixtures already know how to synthesise a corpus; reuse them rather
# than maintaining a second generator that could drift from the first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.conftest import Corpus, build_corpus  # noqa: E402


def _data_section(corpus: Corpus, name: str) -> Dict[str, Any]:
    """Build the ``data`` section for one corpus.

    Args:
        corpus: The generated corpus.
        name: Registry name the corpus is loaded under.

    Returns:
        A configuration tree fragment.
    """
    return {
        "dataset": {
            "name": name,
            "root": corpus.root.name,
            "metadata_file": corpus.metadata_path.name,
            "image_dir": "images",
            "image_column": "md5hash",
            "role": "train" if name == "fitzpatrick17k" else "external",
        },
        "split": {"strategy": "stratified", "split_file": f"splits/{name}.json"},
        "transforms": {"image_size": 32},
        "loader": {
            "batch_size": 8,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "drop_last": False,
        },
        "duplicates": {"enabled": False, "workers": 0},
        "validation": {
            "decode_workers": 0,
            "max_missing_image_fraction": 1.0,
            "fail_on_missing_split_coverage": False,
        },
        "reports": {"enabled": False, "figures": False, "figure_dpi": 72},
        "provenance": {"enabled": False},
    }


@pytest.fixture
def corpus_root(tmp_path: Path) -> Path:
    """Return the directory every corpus is generated under.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        The data root.
    """
    return tmp_path / "data"


@pytest.fixture
def make_corpus(corpus_root: Path) -> Callable[..., Corpus]:
    """Return a factory building a named corpus on disk.

    Args:
        corpus_root: Directory to build corpora in.

    Returns:
        A callable ``(name, **kwargs) -> Corpus``.
    """

    def _factory(name: str, **kwargs: Any) -> Corpus:
        return build_corpus(corpus_root, name=name, **kwargs)

    return _factory


@pytest.fixture
def configs_root(tmp_path: Path) -> Path:
    """Return the root of a miniature configuration tree.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        The configuration root, with a ``data`` directory ready for corpus
        files.
    """
    root = tmp_path / "configs"
    (root / "data").mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def write_dataset_config(configs_root: Path) -> Callable[[str, Corpus], Path]:
    """Return a helper writing a corpus's YAML into the configuration tree.

    Args:
        configs_root: Root of the miniature configuration tree.

    Returns:
        A callable ``(name, corpus) -> Path``.
    """

    def _write(name: str, corpus: Corpus) -> Path:
        path = configs_root / "data" / f"{name}.yaml"
        path.write_text(
            yaml.safe_dump(_data_section(corpus, name), sort_keys=False), encoding="utf-8"
        )
        return path

    return _write


@pytest.fixture
def experiment_config_factory(tmp_path: Path, corpus_root: Path) -> Callable[..., ExperimentConfig]:
    """Return a factory building the experiment configuration.

    Args:
        tmp_path: pytest's per-test temporary directory.
        corpus_root: Directory the corpora live in.

    Returns:
        A callable accepting the primary corpus and optional overrides.
    """

    def _build(
        corpus: Corpus,
        *,
        external: Optional[List[str]] = None,
        **overrides: Any,
    ) -> ExperimentConfig:
        tree: Dict[str, Any] = {
            "name": "cross_dataset_test",
            "seed": 13,
            "paths": {
                "project_root": str(tmp_path / "project"),
                "data_root": str(corpus_root),
                "mount_drive": False,
                "use_drive_for_data": False,
                "use_drive_for_outputs": False,
            },
            "data": _data_section(corpus, "fitzpatrick17k"),
            "model": {"backbone": "resnet18", "pretrained": False},
            "training": {
                "epochs": 1,
                "amp": {"enabled": False},
                "early_stopping": {"patience": 1},
            },
            "scheduler": {"warmup_epochs": 0},
            "evaluation": {"external_datasets": list(external or [])},
            "fairness": {"bootstrap_samples": 0},
            "wandb": {"enabled": False},
            "logging": {"log_to_file": False},
        }
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(tree.get(key), dict):
                tree[key] = {**tree[key], **value}
            else:
                tree[key] = value
        return build_dataclass(ExperimentConfig, tree)

    return _build


@pytest.fixture
def checkpoint_factory(tmp_path: Path) -> Callable[..., Path]:
    """Return a factory writing a real checkpoint for a configuration.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        A callable ``(config, **kwargs) -> Path``.
    """

    def _write(
        config: ExperimentConfig,
        *,
        name: str = "best.ckpt",
        extra_keys: bool = False,
        epoch: int = 3,
    ) -> Path:
        model, _ = build_model(config.model, config.num_classes)
        state = model.state_dict()
        if extra_keys:
            # Stand in for the auxiliary head a future mitigation method adds.
            state = dict(state)
            state["adversary.weight"] = torch.zeros(2, 4)

        payload = {
            "format": 1,
            "state": {"epoch": epoch, "global_step": epoch * 10},
            "model": state,
            "metric": 0.75,
            "monitor": "val/macro_f1",
            "mode": "max",
        }
        directory = tmp_path / "run" / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        torch.save(payload, path)
        return path

    return _write


@pytest.fixture
def cross_dataset_setup(
    make_corpus: Callable[..., Corpus],
    write_dataset_config: Callable[[str, Corpus], Path],
    experiment_config_factory: Callable[..., ExperimentConfig],
    checkpoint_factory: Callable[..., Path],
    configs_root: Path,
) -> Dict[str, Any]:
    """Build a complete, runnable cross-dataset setup.

    Returns:
        A mapping with the ``config``, ``checkpoint``, ``configs_root`` and the
        generated corpora - one training corpus and two external ones whose
        tone distributions differ, so a disparity has somewhere to appear.
    """
    primary = make_corpus("fitzpatrick17k", num_rows=90, seed=0)
    light = make_corpus(
        "passion", num_rows=48, tone_weights=(0.02, 0.03, 0.05, 0.1, 0.4, 0.4), seed=1
    )
    mixed = make_corpus(
        "dermacon_in", num_rows=48, tone_weights=(0.05, 0.1, 0.3, 0.3, 0.15, 0.1), seed=2
    )

    for name, corpus in (("passion", light), ("dermacon_in", mixed)):
        write_dataset_config(name, corpus)

    config = experiment_config_factory(primary, external=["passion", "dermacon_in"])
    checkpoint = checkpoint_factory(config)

    return {
        "config": config,
        "checkpoint": checkpoint,
        "configs_root": configs_root,
        "corpora": {"fitzpatrick17k": primary, "passion": light, "dermacon_in": mixed},
        "split": SplitName.TEST,
    }
