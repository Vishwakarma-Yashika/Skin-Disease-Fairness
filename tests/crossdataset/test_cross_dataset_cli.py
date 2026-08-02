"""Tests for the ``skin_fairness.cli.cross_dataset`` command."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

from skin_fairness.cli.cross_dataset import DEFAULT_OUTPUT, build_parser, main
from skin_fairness.config import config_to_dict


@pytest.fixture
def experiment_file(cross_dataset_setup: Dict[str, Any], tmp_path: Path) -> Path:
    """Write the experiment configuration to a YAML file.

    Args:
        cross_dataset_setup: The prepared setup.
        tmp_path: pytest's per-test temporary directory.

    Returns:
        Path to the written experiment file.

    Note:
        The file is written into the same configuration tree the external
        corpora live in, so ``--configs-root`` resolution is exercised exactly
        as it is in production.
    """
    root = cross_dataset_setup["configs_root"]
    (root / "experiment").mkdir(parents=True, exist_ok=True)
    path = root / "experiment" / "cross_dataset_test.yaml"
    path.write_text(
        yaml.safe_dump(config_to_dict(cross_dataset_setup["config"]), sort_keys=False),
        encoding="utf-8",
    )
    return path


class TestCrossDatasetCli:
    """End-to-end behaviour of the command."""

    def test_parser_exposes_the_documented_flags(self) -> None:
        """The flags the module docstring advertises exist."""
        args = build_parser().parse_args(
            ["cfg.yaml", "--dataset", "ddi", "--bootstrap", "0", "--no-figures"]
        )
        assert args.dataset == ["ddi"]
        assert args.bootstrap == 0
        assert args.no_figures is True

    def test_default_output_is_the_specified_directory(self) -> None:
        """Requirement 12 fixes where the baseline is written."""
        assert DEFAULT_OUTPUT == Path("results") / "baseline_cross_dataset"

    def test_runs_end_to_end_and_writes_every_artefact(
        self,
        cross_dataset_setup: Dict[str, Any],
        experiment_file: Path,
        tmp_path: Path,
    ) -> None:
        """The command produces the full baseline from one invocation."""
        output = tmp_path / "baseline"
        code = main(
            [
                str(experiment_file),
                "--configs-root",
                str(cross_dataset_setup["configs_root"]),
                "--checkpoint",
                str(cross_dataset_setup["checkpoint"]),
                "--output",
                str(output),
                "--bootstrap",
                "0",
                "--no-contamination-check",
            ]
        )
        assert code == 0

        names = {path.name for path in output.iterdir()}
        assert "master_comparison.csv" in names
        assert "cross_dataset_results.json" in names
        assert "cross_dataset_report.md" in names
        assert "experiment_summary.md" in names
        assert (output / "figures").is_dir()
        assert (output / "figures" / "cross_dataset_figures.pdf").is_file()
        assert list((output / "figures").glob("*.png"))

    def test_dataset_selection_is_honoured(
        self,
        cross_dataset_setup: Dict[str, Any],
        experiment_file: Path,
        tmp_path: Path,
    ) -> None:
        """``--dataset`` restricts the protocol to the named corpora."""
        output = tmp_path / "one"
        code = main(
            [
                str(experiment_file),
                "--configs-root",
                str(cross_dataset_setup["configs_root"]),
                "--checkpoint",
                str(cross_dataset_setup["checkpoint"]),
                "--output",
                str(output),
                "--dataset",
                "passion",
                "--bootstrap",
                "0",
                "--no-figures",
                "--no-contamination-check",
            ]
        )
        assert code == 0
        payload = json.loads((output / "cross_dataset_results.json").read_text(encoding="utf-8"))
        assert [item["dataset"] for item in payload["result"]["datasets"]] == [
            "fitzpatrick17k",
            "passion",
        ]

    def test_missing_checkpoint_fails_cleanly(
        self,
        cross_dataset_setup: Dict[str, Any],
        experiment_file: Path,
        tmp_path: Path,
    ) -> None:
        """A bad checkpoint returns a non-zero code, not a traceback."""
        assert (
            main(
                [
                    str(experiment_file),
                    "--configs-root",
                    str(cross_dataset_setup["configs_root"]),
                    "--checkpoint",
                    str(tmp_path / "absent.ckpt"),
                    "--output",
                    str(tmp_path / "out"),
                    "--no-figures",
                ]
            )
            == 1
        )

    def test_overrides_reach_the_evaluation(
        self,
        cross_dataset_setup: Dict[str, Any],
        experiment_file: Path,
        tmp_path: Path,
    ) -> None:
        """A dotted-path override changes behaviour without editing YAML."""
        output = tmp_path / "override"
        code = main(
            [
                str(experiment_file),
                "--configs-root",
                str(cross_dataset_setup["configs_root"]),
                "--checkpoint",
                str(cross_dataset_setup["checkpoint"]),
                "--output",
                str(output),
                "--bootstrap",
                "0",
                "--no-figures",
                "--no-contamination-check",
                "-o",
                "evaluation.external_datasets=[dermacon_in]",
            ]
        )
        assert code == 0
        payload = json.loads((output / "cross_dataset_results.json").read_text(encoding="utf-8"))
        assert [item["dataset"] for item in payload["result"]["datasets"]] == [
            "fitzpatrick17k",
            "dermacon_in",
        ]

    def test_report_records_the_checkpoint_that_produced_it(
        self,
        cross_dataset_setup: Dict[str, Any],
        experiment_file: Path,
        tmp_path: Path,
    ) -> None:
        """Provenance is written, so a quoted number can be traced to weights."""
        output = tmp_path / "provenance"
        main(
            [
                str(experiment_file),
                "--configs-root",
                str(cross_dataset_setup["configs_root"]),
                "--checkpoint",
                str(cross_dataset_setup["checkpoint"]),
                "--output",
                str(output),
                "--bootstrap",
                "0",
                "--no-figures",
                "--no-contamination-check",
            ]
        )
        payload = json.loads((output / "cross_dataset_results.json").read_text(encoding="utf-8"))
        checkpoint = payload["result"]["checkpoint"]
        assert checkpoint["sha256"]
        assert checkpoint["path"].endswith("best.ckpt")
        assert payload["result"]["context"]["reference_split"] == "test"
