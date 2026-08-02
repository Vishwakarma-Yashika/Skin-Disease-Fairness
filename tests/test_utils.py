"""Tests for reproducibility, path resolution, logging and device helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest
import torch

from skin_fairness.config import ExperimentConfig, LoggingConfig, PathsConfig
from skin_fairness.enums import AmpDtype
from skin_fairness.exceptions import PathResolutionError
from skin_fairness.utils.device import (
    DeviceInfo,
    get_device_info,
    memory_summary,
    resolve_amp_dtype,
    resolve_device,
)
from skin_fairness.utils.logging import get_logger, log_key_values, setup_logging, teardown_logging
from skin_fairness.utils.paths import PathResolver, RunPaths, describe_environment
from skin_fairness.utils.seed import (
    capture_rng_state,
    derive_seed,
    enable_determinism,
    make_generator,
    restore_rng_state,
    seed_everything,
    seed_worker,
)

# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


def test_seeding_makes_every_generator_reproducible() -> None:
    import random

    seed_everything(1234)
    first = (random.random(), np.random.rand(3).tolist(), torch.randn(3).tolist())

    seed_everything(1234)
    second = (random.random(), np.random.rand(3).tolist(), torch.randn(3).tolist())

    assert first == second


def test_different_seeds_produce_different_draws() -> None:
    seed_everything(1)
    first = torch.randn(8).tolist()
    seed_everything(2)
    assert torch.randn(8).tolist() != first


def test_negative_seed_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-1)


def test_derive_seed_is_deterministic_and_well_separated() -> None:
    assert derive_seed(42, "train") == derive_seed(42, "train")
    assert derive_seed(42, "train") != derive_seed(42, "val")
    assert derive_seed(42, "train") != derive_seed(43, "train")
    assert derive_seed(42, "fold", 3) != derive_seed(42, "fold", 4)


def test_derived_seeds_are_within_the_legal_range() -> None:
    for index in range(64):
        value = derive_seed(7, "split", index)
        assert 0 <= value < 2**31 - 1


def test_rng_state_round_trip_reproduces_the_exact_sequence() -> None:
    seed_everything(99)
    torch.randn(5)  # advance the generators away from their seeded start

    snapshot = capture_rng_state()
    expected = (torch.randn(4).tolist(), np.random.rand(4).tolist())

    restore_rng_state(snapshot)
    assert (torch.randn(4).tolist(), np.random.rand(4).tolist()) == expected


def test_rng_state_round_trips_through_its_dictionary_form() -> None:
    seed_everything(5)
    snapshot = capture_rng_state()
    expected = torch.randn(3).tolist()

    restore_rng_state(snapshot.to_dict())
    assert torch.randn(3).tolist() == expected


def test_make_generator_is_reproducible() -> None:
    first = torch.randperm(16, generator=make_generator(3)).tolist()
    second = torch.randperm(16, generator=make_generator(3)).tolist()
    assert first == second


def test_seed_worker_seeds_numpy_and_random() -> None:
    import random

    torch.manual_seed(11)
    seed_worker(0)
    expected = (np.random.rand(3).tolist(), random.random())

    torch.manual_seed(11)
    seed_worker(0)
    assert (np.random.rand(3).tolist(), random.random()) == expected


def test_enable_determinism_toggles_backend_flags() -> None:
    enable_determinism(True)
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False

    enable_determinism(False, cudnn_benchmark=True)
    assert torch.backends.cudnn.benchmark is True

    enable_determinism(True)  # restore for the rest of the session


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def test_relative_roots_resolve_against_the_project_root(tmp_path: Path) -> None:
    resolver = PathResolver(
        PathsConfig(project_root=str(tmp_path), data_root="data", output_root="outputs"),
        mount=False,
    )
    assert resolver.data_root == tmp_path / "data"
    assert resolver.output_root == tmp_path / "outputs"


def test_absolute_roots_are_honoured_verbatim(tmp_path: Path) -> None:
    external = tmp_path / "elsewhere" / "datasets"
    resolver = PathResolver(
        PathsConfig(project_root=str(tmp_path), data_root=str(external)),
        mount=False,
    )
    assert resolver.data_root == external


def test_dataset_directory_resolves_beneath_the_data_root(tmp_path: Path) -> None:
    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    assert resolver.dataset_dir("fitzpatrick17k") == tmp_path / "data" / "fitzpatrick17k"


def test_cache_file_creates_its_parent_directory(tmp_path: Path) -> None:
    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    target = resolver.cache_file("splits", "fitzpatrick17k.json")
    assert target.parent.is_dir()
    assert target.parent == tmp_path / ".cache" / "splits"


def test_run_name_template_renders_every_placeholder(
    minimal_config: ExperimentConfig, tmp_path: Path
) -> None:
    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    name = resolver.format_run_name(minimal_config, timestamp="20260101-120000")
    assert name == "unit_test__seed42__20260101-120000"

    with_mitigation = PathResolver(
        PathsConfig(
            project_root=str(tmp_path),
            run_name_template="{experiment}__{backbone}__{scheme}__{mitigation}__{granularity}",
        ),
        mount=False,
    )
    assert (
        with_mitigation.format_run_name(minimal_config)
        == "unit_test__resnet50__three_class__none__binned"
    )


def test_unknown_placeholder_in_the_template_is_rejected(
    minimal_config: ExperimentConfig, tmp_path: Path
) -> None:
    resolver = PathResolver(
        PathsConfig(project_root=str(tmp_path), run_name_template="{nope}"), mount=False
    )
    with pytest.raises(PathResolutionError, match="unknown placeholder"):
        resolver.format_run_name(minimal_config)


def test_create_run_builds_the_full_directory_layout(
    minimal_config: ExperimentConfig, tmp_path: Path
) -> None:
    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    paths = resolver.create_run(minimal_config, run_name="run_a")

    for directory in (
        paths.root,
        paths.checkpoints,
        paths.logs,
        paths.predictions,
        paths.figures,
        paths.reports,
    ):
        assert directory.is_dir()

    assert paths.root == tmp_path / "outputs" / "skin-disease-fairness" / "run_a"
    assert paths.last_checkpoint.name == "last.ckpt"
    assert set(paths.to_dict()) >= {"root", "checkpoints", "logs", "reports"}


def test_create_run_refuses_to_reuse_a_directory_when_asked(
    minimal_config: ExperimentConfig, tmp_path: Path
) -> None:
    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    resolver.create_run(minimal_config, run_name="run_a")
    with pytest.raises(PathResolutionError, match="already exists"):
        resolver.create_run(minimal_config, run_name="run_a", exist_ok=False)


def test_find_latest_run_returns_the_most_recent_directory(
    minimal_config: ExperimentConfig, tmp_path: Path
) -> None:
    import os
    import time

    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    older = resolver.create_run(minimal_config, run_name="unit_test__a")
    newer = resolver.create_run(minimal_config, run_name="unit_test__b")

    # Make the ordering unambiguous regardless of filesystem timestamp resolution.
    now = time.time()
    os.utime(older.root, (now - 100, now - 100))
    os.utime(newer.root, (now, now))

    found = resolver.find_latest_run(minimal_config)
    assert found is not None and found.root == newer.root


def test_find_latest_run_returns_none_before_any_run_exists(
    minimal_config: ExperimentConfig, tmp_path: Path
) -> None:
    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    assert resolver.find_latest_run(minimal_config) is None


def test_run_paths_write_environment_produces_valid_json(tmp_path: Path) -> None:
    import json

    paths = RunPaths.build(tmp_path / "run").create()
    written = paths.write_environment()
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert "python" in payload and "packages" in payload and "cuda" in payload


def test_describe_environment_reports_the_interpreter_and_libraries() -> None:
    payload = describe_environment()
    assert payload["python"].startswith("3.")
    assert "torch" in payload["packages"]
    assert isinstance(payload["cuda"]["available"], bool)


def test_resolver_summary_is_serialisable(tmp_path: Path) -> None:
    import json

    resolver = PathResolver(PathsConfig(project_root=str(tmp_path)), mount=False)
    json.dumps(resolver.to_dict())
    assert resolver.drive_mounted is False


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def test_logging_writes_to_the_run_log_file(tmp_path: Path) -> None:
    logger = setup_logging(LoggingConfig(level="DEBUG"), log_dir=tmp_path / "logs")
    logger.info("hello from the test")
    teardown_logging()

    content = (tmp_path / "logs" / "run.log").read_text(encoding="utf-8")
    assert "hello from the test" in content


def test_repeated_setup_does_not_duplicate_handlers(tmp_path: Path) -> None:
    setup_logging(LoggingConfig(), log_dir=tmp_path / "logs")
    setup_logging(LoggingConfig(), log_dir=tmp_path / "logs")
    logger = logging.getLogger("skin_fairness")
    assert len(logger.handlers) == 2  # one console, one file


def test_non_primary_ranks_emit_nothing(tmp_path: Path) -> None:
    logger = setup_logging(LoggingConfig(), log_dir=tmp_path / "logs", rank=1)
    logger.error("this must not appear")
    teardown_logging()
    assert (tmp_path / "logs" / "run.log").read_text(encoding="utf-8") == ""


def test_get_logger_namespaces_under_the_package() -> None:
    assert get_logger("data.datasets").name == "skin_fairness.data.datasets"
    assert get_logger("skin_fairness.models").name == "skin_fairness.models"


def test_log_key_values_aligns_and_emits_every_row(tmp_path: Path) -> None:
    logger = setup_logging(LoggingConfig(level="INFO"), log_dir=tmp_path / "logs")
    log_key_values(logger, {"a": 1, "longer_key": 2}, title="Summary")
    teardown_logging()

    content = (tmp_path / "logs" / "run.log").read_text(encoding="utf-8")
    assert "SUMMARY" in content and "longer_key : 2" in content


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------


def test_device_specifications_resolve() -> None:
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")


def test_cuda_request_without_cuda_falls_back_to_cpu() -> None:
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA, so the fallback path cannot be exercised")
    assert resolve_device("cuda").type == "cpu"


def test_unrecognised_device_specification_is_rejected() -> None:
    with pytest.raises(ValueError, match="unrecognised device specification"):
        resolve_device("tpu")


def test_cpu_device_info_reports_no_mixed_precision_support() -> None:
    info = get_device_info(torch.device("cpu"))
    assert info.is_cuda is False
    assert info.supports_bfloat16 is False
    assert info.to_dict()["device"] == "cpu"


def test_amp_is_disabled_on_cpu() -> None:
    info = get_device_info(torch.device("cpu"))
    assert resolve_amp_dtype(AmpDtype.FLOAT16, info, enabled=True) is None
    assert resolve_amp_dtype(AmpDtype.BFLOAT16, info, enabled=True) is None


def test_amp_is_disabled_when_switched_off() -> None:
    info = get_device_info(torch.device("cpu"))
    assert resolve_amp_dtype(AmpDtype.FLOAT16, info, enabled=False) is None


def test_bfloat16_downgrades_to_float16_on_unsupported_hardware() -> None:
    info = DeviceInfo(
        device=torch.device("cuda:0"),
        name="Tesla T4",
        is_cuda=True,
        capability=(7, 5),
        total_memory_gb=15.0,
        supports_bfloat16=False,
        supports_tf32=False,
    )
    assert resolve_amp_dtype(AmpDtype.BFLOAT16, info, enabled=True) is torch.float16


def test_bfloat16_is_kept_on_supported_hardware() -> None:
    info = DeviceInfo(
        device=torch.device("cuda:0"),
        name="A100",
        is_cuda=True,
        capability=(8, 0),
        total_memory_gb=40.0,
        supports_bfloat16=True,
        supports_tf32=True,
    )
    assert resolve_amp_dtype(AmpDtype.BFLOAT16, info, enabled=True) is torch.bfloat16


def test_memory_summary_is_empty_on_cpu() -> None:
    assert memory_summary(torch.device("cpu")) == {}
