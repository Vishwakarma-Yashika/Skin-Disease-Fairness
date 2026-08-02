"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from skin_fairness.config import ExperimentConfig, build_dataclass
from skin_fairness.utils.logging import teardown_logging

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root directory.

    Returns:
        Absolute path to the repository root.
    """
    return REPO_ROOT


@pytest.fixture(scope="session")
def configs_root() -> Path:
    """Return the root of the shipped configuration tree.

    Returns:
        Absolute path to ``configs/``.
    """
    return REPO_ROOT / "configs"


@pytest.fixture
def minimal_tree() -> Dict[str, Any]:
    """Return the smallest configuration tree that constructs successfully.

    Returns:
        A nested dictionary supplying only the required keys, so that tests can
        add exactly the section under examination and nothing else.
    """
    return {
        "name": "unit_test",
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
    }


@pytest.fixture
def minimal_config(minimal_tree: Dict[str, Any]) -> ExperimentConfig:
    """Return a validated configuration built from :func:`minimal_tree`.

    Args:
        minimal_tree: The minimal configuration tree.

    Returns:
        The constructed configuration.
    """
    return build_dataclass(ExperimentConfig, minimal_tree)


@pytest.fixture
def write_yaml(tmp_path: Path):
    """Return a helper that writes a YAML file beneath ``tmp_path``.

    Args:
        tmp_path: pytest's per-test temporary directory.

    Returns:
        A callable ``(relative_path, mapping) -> Path``.
    """

    def _write(relative_path: str, content: Dict[str, Any]) -> Path:
        target = tmp_path / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(content, handle, sort_keys=False)
        return target

    return _write


@pytest.fixture(autouse=True)
def _release_log_handlers():
    """Close log file handles after each test.

    Windows refuses to delete a file that is still open, so pytest's temporary
    directory cleanup fails unless the rotating file handler is released.

    Yields:
        Control to the test.
    """
    yield
    teardown_logging()
