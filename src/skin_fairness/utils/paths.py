"""Portable filesystem layout for Colab, Google Drive and local workstations.

The same experiment must run unchanged in three places: a Colab notebook backed
by Google Drive, a local Windows or Linux clone, and a CI container.  Rather
than branching on the environment throughout the codebase, all of that logic is
concentrated in :class:`PathResolver`, which turns the string roots declared in
:class:`~skin_fairness.config.schema.PathsConfig` into absolute directories.

Run layout produced by :meth:`PathResolver.create_run` is::

    <output_root>/<project>/<run_name>/
        config.yaml         fully resolved configuration that produced this run
        environment.json    versions, hardware and git commit at launch time
        checkpoints/        model checkpoints, including last.ckpt
        logs/               run.log and any rotated predecessors
        predictions/        per-sample predictions for every evaluated split
        figures/            confusion matrices, reliability diagrams, plots
        reports/            fairness metric tables in JSON and CSV
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from skin_fairness.config.schema import ExperimentConfig, PathsConfig
from skin_fairness.exceptions import PathResolutionError

__all__ = [
    "RunPaths",
    "PathResolver",
    "is_colab",
    "is_kaggle",
    "describe_environment",
]

_LOGGER = logging.getLogger(__name__)

_DRIVE_MOUNT_POINT = Path("/content/drive")
_CHECKPOINT_DIRNAME = "checkpoints"
_LOG_DIRNAME = "logs"
_PREDICTION_DIRNAME = "predictions"
_FIGURE_DIRNAME = "figures"
_REPORT_DIRNAME = "reports"
_CONFIG_FILENAME = "config.yaml"
_ENVIRONMENT_FILENAME = "environment.json"


# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------


def is_colab() -> bool:
    """Report whether the current process is running inside Google Colab.

    Returns:
        ``True`` when the ``google.colab`` module is importable.
    """
    return "google.colab" in sys.modules or _module_available("google.colab")


def is_kaggle() -> bool:
    """Report whether the current process is running inside a Kaggle kernel.

    Returns:
        ``True`` when Kaggle's environment marker is present.
    """
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def _module_available(name: str) -> bool:
    """Report whether a module can be imported without importing it.

    Args:
        name: Fully qualified module name.

    Returns:
        ``True`` if an import of ``name`` would succeed.
    """
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _git_commit(repository_root: Path) -> Optional[str]:
    """Return the current git commit hash, when the project is a git checkout.

    Args:
        repository_root: Directory to query.

    Returns:
        The 40-character commit hash, or ``None`` when git is unavailable or the
        directory is not a repository.
    """
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repository_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def _git_is_dirty(repository_root: Path) -> Optional[bool]:
    """Report whether the git working tree has uncommitted changes.

    Args:
        repository_root: Directory to query.

    Returns:
        ``True`` or ``False`` when git is available, otherwise ``None``.
    """
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repository_root),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return bool(completed.stdout.strip())


def describe_environment(repository_root: Optional[Path] = None) -> Dict[str, Any]:
    """Collect the environment facts needed to reproduce a run later.

    Args:
        repository_root: Directory used for the git queries. Defaults to the
            current working directory.

    Returns:
        A JSON-serialisable dictionary describing the interpreter, key library
        versions, hardware, platform and git state.
    """
    root = repository_root or Path.cwd()
    environment: Dict[str, Any] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "hostname": platform.node(),
        "is_colab": is_colab(),
        "is_kaggle": is_kaggle(),
        "git_commit": _git_commit(root),
        "git_dirty": _git_is_dirty(root),
        "packages": {},
        "cuda": {"available": False},
    }

    for package in ("torch", "torchvision", "timm", "albumentations", "numpy", "pandas", "wandb"):
        try:
            module = __import__(package)
        except ImportError:
            continue
        environment["packages"][package] = getattr(module, "__version__", "unknown")

    try:
        import torch
    except ImportError:
        return environment

    cuda: Dict[str, Any] = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        cuda.update(
            {
                "version": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
                "device_count": torch.cuda.device_count(),
                "devices": [
                    {
                        "name": torch.cuda.get_device_name(index),
                        "capability": ".".join(
                            str(value) for value in torch.cuda.get_device_capability(index)
                        ),
                        "total_memory_gb": round(
                            torch.cuda.get_device_properties(index).total_memory / 1024**3, 2
                        ),
                    }
                    for index in range(torch.cuda.device_count())
                ],
            }
        )
    environment["cuda"] = cuda
    return environment


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunPaths:
    """Absolute paths belonging to one experiment run.

    Attributes:
        root: The run directory itself.
        checkpoints: Directory holding model checkpoints.
        logs: Directory holding log files.
        predictions: Directory holding per-sample prediction tables.
        figures: Directory holding generated figures.
        reports: Directory holding metric tables.
        config_file: Path of the resolved configuration copy.
        environment_file: Path of the environment description.
    """

    root: Path
    checkpoints: Path
    logs: Path
    predictions: Path
    figures: Path
    reports: Path
    config_file: Path
    environment_file: Path

    @classmethod
    def build(cls, root: Path, checkpoint_dirname: str = _CHECKPOINT_DIRNAME) -> "RunPaths":
        """Derive the standard sub-directory layout beneath a run root.

        Args:
            root: The run directory.
            checkpoint_dirname: Name of the checkpoint sub-directory, taken from
                the checkpoint configuration.

        Returns:
            The populated path set. No directories are created.
        """
        return cls(
            root=root,
            checkpoints=root / checkpoint_dirname,
            logs=root / _LOG_DIRNAME,
            predictions=root / _PREDICTION_DIRNAME,
            figures=root / _FIGURE_DIRNAME,
            reports=root / _REPORT_DIRNAME,
            config_file=root / _CONFIG_FILENAME,
            environment_file=root / _ENVIRONMENT_FILENAME,
        )

    def create(self) -> "RunPaths":
        """Create every directory in this layout.

        Returns:
            This instance, to allow chaining.

        Raises:
            PathResolutionError: If a directory cannot be created.
        """
        for directory in (
            self.root,
            self.checkpoints,
            self.logs,
            self.predictions,
            self.figures,
            self.reports,
        ):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as error:
                raise PathResolutionError(
                    f"could not create directory {directory}: {error}"
                ) from error
        return self

    @property
    def last_checkpoint(self) -> Path:
        """Return the path of the rolling "most recent" checkpoint.

        Returns:
            ``<checkpoints>/last.ckpt``, the file consulted by automatic
            resumption.
        """
        return self.checkpoints / "last.ckpt"

    @property
    def best_checkpoint(self) -> Path:
        """Return the path of the symlink-style copy of the best checkpoint.

        Returns:
            ``<checkpoints>/best.ckpt``.
        """
        return self.checkpoints / "best.ckpt"

    def write_environment(self, repository_root: Optional[Path] = None) -> Path:
        """Write the environment description into the run directory.

        Args:
            repository_root: Directory used for git queries.

        Returns:
            The path that was written.

        Raises:
            PathResolutionError: If the file cannot be written.
        """
        try:
            self.environment_file.parent.mkdir(parents=True, exist_ok=True)
            with self.environment_file.open("w", encoding="utf-8") as handle:
                json.dump(describe_environment(repository_root), handle, indent=2, sort_keys=True)
        except OSError as error:
            raise PathResolutionError(
                f"could not write environment description to {self.environment_file}: {error}"
            ) from error
        return self.environment_file

    def to_dict(self) -> Dict[str, str]:
        """Serialise the layout as plain strings.

        Returns:
            A mapping from attribute name to absolute path string.
        """
        return {
            "root": str(self.root),
            "checkpoints": str(self.checkpoints),
            "logs": str(self.logs),
            "predictions": str(self.predictions),
            "figures": str(self.figures),
            "reports": str(self.reports),
            "config_file": str(self.config_file),
            "environment_file": str(self.environment_file),
        }


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


class PathResolver:
    """Resolves configured roots into absolute directories for the current host.

    On Colab, ``data_root`` and ``output_root`` are relocated inside Google Drive
    when the corresponding flags are set, so that datasets are not re-downloaded
    and checkpoints survive a runtime disconnect.  Everywhere else the roots are
    interpreted relative to ``project_root``.  Absolute roots are always honoured
    verbatim, whatever the host.

    Example:
        >>> resolver = PathResolver(config.paths)          # doctest: +SKIP
        >>> resolver.data_root                             # doctest: +SKIP
        PosixPath('/content/drive/MyDrive/Skin_Disease_Fairness/data')
    """

    def __init__(self, config: PathsConfig, *, mount: Optional[bool] = None) -> None:
        """Resolve every root for the current host.

        Args:
            config: The configured filesystem roots.
            mount: Override for ``config.mount_drive``. Set to ``False`` in
                tests and CI so that no mount is ever attempted.

        Raises:
            PathResolutionError: If ``project_root`` cannot be resolved.
        """
        self._config = config
        self._on_colab = is_colab()
        self._drive_mounted = False

        try:
            self._project_root = Path(config.project_root).expanduser().resolve()
        except OSError as error:
            raise PathResolutionError(
                f"could not resolve paths.project_root={config.project_root!r}: {error}"
            ) from error

        should_mount = config.mount_drive if mount is None else mount
        if self._on_colab and should_mount:
            self._drive_mounted = self._mount_drive()

        drive_base = Path(config.drive_root) / config.drive_subdir
        use_drive = self._drive_mounted

        self._data_root = self._resolve_root(
            config.data_root,
            drive_base if (use_drive and config.use_drive_for_data) else self._project_root,
        )
        self._output_root = self._resolve_root(
            config.output_root,
            drive_base if (use_drive and config.use_drive_for_outputs) else self._project_root,
        )
        self._cache_root = self._resolve_root(config.cache_root, self._project_root)

    # -- Construction helpers ----------------------------------------------

    def _mount_drive(self) -> bool:
        """Mount Google Drive, tolerating an existing mount.

        Returns:
            ``True`` when Drive is available afterwards, ``False`` when mounting
            failed. A failure is logged and downgraded to local storage rather
            than raised, so that a Colab session without Drive access can still
            train - it simply loses persistence across disconnects.
        """
        if (_DRIVE_MOUNT_POINT / "MyDrive").is_dir():
            _LOGGER.info("Google Drive already mounted at %s", _DRIVE_MOUNT_POINT)
            return True
        try:
            from google.colab import drive

            drive.mount(str(_DRIVE_MOUNT_POINT), force_remount=False)
        except Exception as error:  # noqa: BLE001 - any failure downgrades to local storage
            _LOGGER.warning(
                "Could not mount Google Drive (%s); falling back to local storage. "
                "Checkpoints will NOT survive a runtime disconnect.",
                error,
            )
            return False
        _LOGGER.info("Mounted Google Drive at %s", _DRIVE_MOUNT_POINT)
        return True

    def _resolve_root(self, value: str, base: Path) -> Path:
        """Resolve one configured root against a base directory.

        Args:
            value: The configured root, absolute or relative.
            base: Directory that relative roots are resolved against.

        Returns:
            An absolute, normalised path. The directory is not created.
        """
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = base / candidate
        return Path(os.path.normpath(str(candidate)))

    # -- Resolved roots -----------------------------------------------------

    @property
    def project_root(self) -> Path:
        """Return the absolute repository root.

        Returns:
            The resolved ``paths.project_root``.
        """
        return self._project_root

    @property
    def data_root(self) -> Path:
        """Return the absolute dataset root.

        Returns:
            The resolved ``paths.data_root``, relocated into Drive on Colab when
            configured.
        """
        return self._data_root

    @property
    def output_root(self) -> Path:
        """Return the absolute output root.

        Returns:
            The resolved ``paths.output_root``, relocated into Drive on Colab
            when configured.
        """
        return self._output_root

    @property
    def cache_root(self) -> Path:
        """Return the absolute cache root.

        Returns:
            The resolved ``paths.cache_root``. Always local, because cached
            artefacts are cheap to rebuild and expensive to sync.
        """
        return self._cache_root

    @property
    def on_colab(self) -> bool:
        """Report whether the resolver detected a Colab runtime.

        Returns:
            ``True`` when running inside Google Colab.
        """
        return self._on_colab

    @property
    def drive_mounted(self) -> bool:
        """Report whether Google Drive is mounted and in use.

        Returns:
            ``True`` when Drive was mounted successfully.
        """
        return self._drive_mounted

    # -- Derived paths ------------------------------------------------------

    def dataset_dir(self, root: str) -> Path:
        """Resolve a dataset directory declared in a dataset configuration.

        Args:
            root: The dataset's ``root``, absolute or relative to
                :attr:`data_root`.

        Returns:
            The absolute dataset directory. Existence is not checked here, so
            that a configuration can be inspected on a machine without the data.
        """
        return self._resolve_root(root, self._data_root)

    def cache_file(self, *parts: str) -> Path:
        """Build a path inside the cache root, creating parent directories.

        Args:
            *parts: Path segments beneath :attr:`cache_root`.

        Returns:
            The absolute cache file path.

        Raises:
            PathResolutionError: If the parent directory cannot be created.
        """
        target = self._cache_root.joinpath(*parts)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise PathResolutionError(
                f"could not create cache directory {target.parent}: {error}"
            ) from error
        return target

    def format_run_name(self, config: ExperimentConfig, timestamp: Optional[str] = None) -> str:
        """Render the run directory name from the configured template.

        The template comes from the :class:`PathsConfig` this resolver was built
        from, not from ``config.paths`` - the two are normally the same object,
        and using the resolver's own copy keeps behaviour predictable when they
        are not.

        Args:
            config: The experiment configuration supplying the placeholders.
            timestamp: Timestamp to embed. Generated as ``YYYYmmdd-HHMMSS`` when
                omitted.

        Returns:
            A filesystem-safe run name.

        Raises:
            PathResolutionError: If the template references an unknown
                placeholder.
        """
        stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
        fields = {
            "experiment": config.name,
            "project": config.project,
            "seed": config.seed,
            "timestamp": stamp,
            "backbone": config.model.backbone,
            "scheme": config.data.label.scheme.value,
            "granularity": config.data.sensitive_attribute.granularity.value,
            "mitigation": config.fairness.mitigation.method.value,
            "dataset": config.data.dataset.name,
        }
        try:
            rendered = self._config.run_name_template.format(**fields)
        except KeyError as error:
            raise PathResolutionError(
                f"paths.run_name_template references unknown placeholder {error}; "
                f"available placeholders are {sorted(fields)}"
            ) from error
        return _sanitise(rendered)

    def run_root(self, config: ExperimentConfig, run_name: str) -> Path:
        """Return the run directory for a given run name.

        Args:
            config: The experiment configuration, supplying the project name.
            run_name: The rendered run name.

        Returns:
            ``<output_root>/<project>/<run_name>``.
        """
        return self._output_root / _sanitise(config.project) / run_name

    def create_run(
        self,
        config: ExperimentConfig,
        *,
        run_name: Optional[str] = None,
        timestamp: Optional[str] = None,
        exist_ok: bool = True,
    ) -> RunPaths:
        """Create and return the directory layout for a new run.

        Args:
            config: The experiment configuration.
            run_name: Explicit run name. Rendered from the template when
                omitted. Pass the name of an existing run to resume into it.
            timestamp: Timestamp used by the template.
            exist_ok: Allow the run directory to exist already, which is what
                makes resumption into the same directory possible.

        Returns:
            The created directory layout.

        Raises:
            PathResolutionError: If the directory exists while ``exist_ok`` is
                ``False``, or if creation fails.
        """
        name = run_name or self.format_run_name(config, timestamp)
        root = self.run_root(config, name)
        if root.exists() and not exist_ok:
            raise PathResolutionError(
                f"run directory {root} already exists; pass a different run_name or set exist_ok"
            )
        paths = RunPaths.build(root, config.training.checkpoint.dirname).create()
        _LOGGER.info("Run directory: %s", paths.root)
        return paths

    def find_latest_run(self, config: ExperimentConfig) -> Optional[RunPaths]:
        """Locate the most recently modified run directory for this experiment.

        This is what lets a reconnected Colab session pick up the run it was
        working on without the user pasting a path.

        Args:
            config: The experiment configuration.

        Returns:
            The layout of the most recent matching run, or ``None`` when no run
            directory exists yet.
        """
        project_dir = self._output_root / _sanitise(config.project)
        if not project_dir.is_dir():
            return None
        prefix = _sanitise(config.name)
        candidates = [
            entry
            for entry in project_dir.iterdir()
            if entry.is_dir() and entry.name.startswith(prefix)
        ]
        if not candidates:
            return None
        latest = max(candidates, key=lambda entry: entry.stat().st_mtime)
        return RunPaths.build(latest, config.training.checkpoint.dirname)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the resolved roots and host detection results.

        Returns:
            A JSON-serialisable summary, suitable for logging at start-up.
        """
        return {
            "project_root": str(self._project_root),
            "data_root": str(self._data_root),
            "output_root": str(self._output_root),
            "cache_root": str(self._cache_root),
            "on_colab": self._on_colab,
            "drive_mounted": self._drive_mounted,
        }


def _sanitise(name: str) -> str:
    r"""Make a string safe to use as a single filesystem path component.

    Windows forbids ``<>:"/\|?*`` in file names, and Drive syncs badly with
    trailing spaces or dots, so those are normalised away too.

    Args:
        name: The raw name.

    Returns:
        A sanitised name, never empty.
    """
    forbidden = '<>:"/\\|?*'
    cleaned = "".join("_" if character in forbidden else character for character in name)
    cleaned = cleaned.strip().rstrip(".")
    return cleaned or "run"
