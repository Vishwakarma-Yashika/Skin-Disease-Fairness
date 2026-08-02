"""Tests for the ``skin_fairness.cli.evaluate`` command.

The command is the path a user actually takes, so these tests drive it exactly
as the shell does - by argument list - rather than calling the evaluator behind
it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import pytest
import yaml

from skin_fairness.cli.evaluate import build_parser, main


@pytest.fixture
def experiment_yaml(tmp_path: Path, predictions: pd.DataFrame) -> Dict[str, Any]:
    """Write a runnable experiment config and a predictions file.

    Args:
        tmp_path: pytest's per-test temporary directory.
        predictions: The shared predictions fixture.

    Returns:
        A mapping with the ``config``, ``run`` and ``predictions`` paths.
    """
    run = tmp_path / "run"
    prediction_dir = run / "predictions"
    prediction_dir.mkdir(parents=True)

    for split in ("val", "test"):
        frame = predictions.copy()
        frame["split"] = split
        frame.to_csv(prediction_dir / f"predictions_{split}.csv", index=False)

    config = {
        "name": "cli_fairness_test",
        "seed": 3,
        "paths": {
            "project_root": str(tmp_path),
            "mount_drive": False,
            "use_drive_for_data": False,
            "use_drive_for_outputs": False,
        },
        "data": {
            "dataset": {
                "name": "fitzpatrick17k",
                "root": "fitzpatrick17k",
                "metadata_file": "meta.csv",
                "image_dir": "images",
                "image_column": "md5hash",
            },
            "split": {"strategy": "stratified"},
            "reports": {"figure_dpi": 72},
        },
        "fairness": {"bootstrap_samples": 0},
        "wandb": {"enabled": False},
        "logging": {"log_to_file": False},
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return {"config": path, "run": run, "predictions": prediction_dir}


class TestEvaluateCli:
    """End-to-end behaviour of the fairness command."""

    def test_parser_exposes_the_documented_flags(self) -> None:
        """The flags the module docstring advertises exist."""
        args = build_parser().parse_args(
            ["cfg.yaml", "--run", "r", "--split", "test", "--no-figures", "--no-mount"]
        )
        assert args.split == ["test"]
        assert args.no_figures is True

    def test_evaluates_a_run_and_writes_every_artefact(
        self, experiment_yaml: Dict[str, Any], tmp_path: Path
    ) -> None:
        """Requirement 5 through the command: CSV, JSON, Markdown and PNG."""
        output = tmp_path / "fairness"
        code = main(
            [
                str(experiment_yaml["config"]),
                "--run",
                str(experiment_yaml["run"]),
                "--split",
                "test",
                "--output",
                str(output),
            ]
        )
        assert code == 0

        names = {path.name for path in output.iterdir()}
        assert "fairness_test.json" in names
        assert "fairness_test.md" in names
        assert "fairness_metrics_test.csv" in names
        assert "fairness_group_metrics_test.csv" in names
        assert (output / "figures").is_dir()
        assert list((output / "figures").glob("*.png"))

    def test_both_splits_are_evaluated_by_default(
        self, experiment_yaml: Dict[str, Any], tmp_path: Path
    ) -> None:
        """With no ``--split`` the command covers validation and test."""
        output = tmp_path / "both"
        code = main(
            [
                str(experiment_yaml["config"]),
                "--run",
                str(experiment_yaml["run"]),
                "--output",
                str(output),
                "--no-figures",
            ]
        )
        assert code == 0
        assert (output / "fairness_val.json").is_file()
        assert (output / "fairness_test.json").is_file()

    def test_predictions_file_can_be_evaluated_directly(
        self, experiment_yaml: Dict[str, Any], tmp_path: Path
    ) -> None:
        """``--predictions`` bypasses run discovery entirely."""
        output = tmp_path / "direct"
        code = main(
            [
                str(experiment_yaml["config"]),
                "--predictions",
                str(experiment_yaml["predictions"] / "predictions_test.csv"),
                "--output",
                str(output),
                "--no-figures",
            ]
        )
        assert code == 0
        assert (output / "fairness_test.json").is_file()

    def test_overrides_reach_the_evaluation(
        self, experiment_yaml: Dict[str, Any], tmp_path: Path
    ) -> None:
        """A dotted-path override changes the metrics without touching YAML."""
        output = tmp_path / "override"
        code = main(
            [
                str(experiment_yaml["config"]),
                "--run",
                str(experiment_yaml["run"]),
                "--split",
                "test",
                "--output",
                str(output),
                "--no-figures",
                "-o",
                "fairness.metrics=[accuracy_gap,worst_group_accuracy]",
                "-o",
                "fairness.primary_metric=accuracy_gap",
            ]
        )
        assert code == 0
        payload = json.loads((output / "fairness_test.json").read_text(encoding="utf-8"))
        assert set(payload["schemes"][0]["metrics"]) == {
            "accuracy_gap",
            "worst_group_accuracy",
        }

    def test_report_records_its_provenance(
        self, experiment_yaml: Dict[str, Any], tmp_path: Path
    ) -> None:
        """The report names the run it came from, so a number can be traced."""
        output = tmp_path / "context"
        main(
            [
                str(experiment_yaml["config"]),
                "--run",
                str(experiment_yaml["run"]),
                "--split",
                "test",
                "--output",
                str(output),
                "--no-figures",
            ]
        )
        payload = json.loads((output / "fairness_test.json").read_text(encoding="utf-8"))
        assert payload["context"]["experiment"] == "cli_fairness_test"
        assert "predictions_test.csv" in payload["context"]["predictions"]

    def test_missing_run_directory_fails_cleanly(
        self, experiment_yaml: Dict[str, Any], tmp_path: Path
    ) -> None:
        """A bad ``--run`` returns a non-zero code instead of a traceback."""
        assert (
            main(
                [
                    str(experiment_yaml["config"]),
                    "--run",
                    str(tmp_path / "no_such_run"),
                ]
            )
            == 1
        )

    def test_run_without_predictions_returns_failure(
        self, experiment_yaml: Dict[str, Any], tmp_path: Path
    ) -> None:
        """An empty run directory yields no report and a non-zero exit code."""
        empty = tmp_path / "empty_run"
        (empty / "predictions").mkdir(parents=True)
        assert main([str(experiment_yaml["config"]), "--run", str(empty)]) == 1
