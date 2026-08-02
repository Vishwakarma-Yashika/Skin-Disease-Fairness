"""Weights & Biases integration behind a fail-safe facade.

Experiment tracking must never be able to stop an experiment.  A Colab session
can lose its network connection, ``wandb`` may not be installed, and an API key
may be absent in CI - none of which should terminate a training run that has
already consumed GPU hours.

:class:`WandbLogger` therefore guarantees three things:

* Every method is safe to call whether or not tracking is active. When disabled
  it becomes a no-op and training proceeds unchanged.
* Any exception raised by ``wandb`` is caught, logged once, and downgraded to
  the disabled state; it never propagates into the training loop.
* The same call sites work in ``online``, ``offline`` and ``disabled`` modes, so
  switching to offline logging on an unstable connection is a config change
  rather than a code change.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import TracebackType
from typing import Any, Dict, Mapping, Optional, Sequence

from skin_fairness.config.loader import config_to_dict
from skin_fairness.config.schema import ExperimentConfig
from skin_fairness.enums import WandbMode

__all__ = ["WandbLogger"]

_LOGGER = logging.getLogger(__name__)


class WandbLogger:
    """Fail-safe wrapper around a Weights & Biases run.

    Example:
        >>> logger = WandbLogger(config)                       # doctest: +SKIP
        >>> logger.start(run_name="baseline", run_dir=paths.root)   # doctest: +SKIP
        >>> logger.log({"train/loss": 0.42}, step=100)         # doctest: +SKIP
        >>> logger.finish()                                    # doctest: +SKIP
    """

    def __init__(self, config: ExperimentConfig) -> None:
        """Prepare a logger without contacting Weights & Biases.

        No network call is made here, so constructing a logger is always safe.
        The run is created by :meth:`start`.

        Args:
            config: The experiment configuration, whose ``wandb`` section drives
                every setting and whose full contents are recorded with the run.
        """
        self._config = config
        self._settings = config.wandb
        self._run: Any = None
        self._module: Any = None
        self._active = False
        self._failed = False

    # -- Lifecycle ----------------------------------------------------------

    @property
    def active(self) -> bool:
        """Report whether a run is currently being tracked.

        Returns:
            ``True`` only when a live W&B run exists.
        """
        return self._active

    @property
    def run_id(self) -> Optional[str]:
        """Return the identifier of the live run.

        Returns:
            The W&B run id, or ``None`` when tracking is inactive. Persisting
            this id in a checkpoint is what allows a resumed run to reattach to
            the original W&B run instead of creating a second one.
        """
        if not self._active or self._run is None:
            return None
        return str(getattr(self._run, "id", "")) or None

    @property
    def run_url(self) -> Optional[str]:
        """Return the browser URL of the live run.

        Returns:
            The run URL, or ``None`` when tracking is inactive or offline.
        """
        if not self._active or self._run is None:
            return None
        url = getattr(self._run, "url", None)
        return str(url) if url else None

    def start(
        self,
        *,
        run_name: Optional[str] = None,
        run_dir: Optional[Path] = None,
        resume_id: Optional[str] = None,
        extra_config: Optional[Mapping[str, Any]] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> Optional[str]:
        """Create or resume the Weights & Biases run.

        Args:
            run_name: Display name for the run. Falls back to the configured
                ``wandb.run_name``, then to the experiment name.
            run_dir: Directory for W&B state. Placing it inside the run
                directory keeps offline runs beside the checkpoints they belong
                to, so both survive together on Google Drive.
            resume_id: Identifier of an existing run to reattach to. Overrides
                ``wandb.resume_id``.
            extra_config: Additional key/value pairs recorded alongside the
                configuration, typically resolved paths and device information.
            tags: Additional tags merged with ``wandb.tags``.

        Returns:
            The run identifier, or ``None`` when tracking is disabled or failed.
        """
        if self._settings.effective_mode is WandbMode.DISABLED:
            _LOGGER.info("Weights & Biases logging is disabled by configuration")
            return None
        if self._active:
            _LOGGER.debug("Weights & Biases run already started; ignoring duplicate start()")
            return self.run_id

        module = self._import_wandb()
        if module is None:
            return None

        payload: Dict[str, Any] = config_to_dict(self._config)
        if extra_config:
            payload["runtime"] = dict(extra_config)

        merged_tags = list(dict.fromkeys([*self._settings.tags, *(tags or [])]))
        identifier = resume_id or self._settings.resume_id

        try:
            self._run = module.init(
                project=self._settings.project,
                entity=self._settings.entity,
                name=run_name or self._settings.run_name or self._config.name,
                group=self._settings.group,
                job_type=self._settings.job_type,
                tags=merged_tags or None,
                notes=self._settings.notes or self._config.description or None,
                dir=str(run_dir) if run_dir is not None else self._settings.dir,
                mode=self._settings.effective_mode.value,
                config=payload,
                id=identifier,
                resume="allow" if identifier else None,
                reinit=True,
            )
        except Exception as error:  # noqa: BLE001 - tracking must never break training
            self._disable(f"could not start Weights & Biases run: {error}")
            return None

        self._active = True
        _LOGGER.info(
            "Weights & Biases run started: project=%s id=%s mode=%s url=%s",
            self._settings.project,
            self.run_id,
            self._settings.effective_mode.value,
            self.run_url or "n/a",
        )

        if self._settings.log_code:
            self.log_code()
        return self.run_id

    def finish(self, exit_code: int = 0) -> None:
        """Close the run, flushing any buffered records.

        Args:
            exit_code: Process exit code recorded with the run. A non-zero value
                marks the run as crashed in the W&B interface, which keeps
                failed runs from being mistaken for completed ones.
        """
        if not self._active or self._module is None:
            return
        try:
            self._module.finish(exit_code=exit_code)
        except Exception as error:  # noqa: BLE001
            _LOGGER.warning("Failed to close the Weights & Biases run cleanly: %s", error)
        finally:
            self._active = False
            self._run = None
            _LOGGER.info("Weights & Biases run closed (exit_code=%d)", exit_code)

    def __enter__(self) -> "WandbLogger":
        """Start the run on entry to a ``with`` block.

        Returns:
            This logger.
        """
        self.start()
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        """Close the run on exit, recording whether the block raised.

        Args:
            exc_type: Exception type raised inside the block, if any.
            exc_value: Exception instance raised inside the block, if any.
            traceback: Traceback of the exception, if any.
        """
        self.finish(exit_code=0 if exc_type is None else 1)

    # -- Logging ------------------------------------------------------------

    def log(
        self,
        metrics: Mapping[str, Any],
        step: Optional[int] = None,
        *,
        commit: bool = True,
    ) -> None:
        """Log a batch of scalar or media metrics.

        Args:
            metrics: Mapping from metric name to value. Use ``/`` to namespace
                keys (``val/accuracy``, ``val/group/dark/accuracy``) so that the
                W&B interface groups them.
            step: Global step the metrics belong to.
            commit: Whether to commit the step. Pass ``False`` to accumulate
                several ``log`` calls into a single step.
        """
        if not self._active or self._run is None or not metrics:
            return
        try:
            self._run.log(dict(metrics), step=step, commit=commit)
        except Exception as error:  # noqa: BLE001
            self._disable(f"metric logging failed: {error}")

    def log_table(
        self,
        key: str,
        frame: Any,
        *,
        step: Optional[int] = None,
    ) -> None:
        """Log a pandas DataFrame as a Weights & Biases table.

        Args:
            key: Name the table appears under.
            frame: The DataFrame to log.
            step: Global step the table belongs to.

        Note:
            A table is logged in addition to, never instead of, the scalar
            metrics.  Scalars are what a cross-run comparison sorts on; the
            table is what makes a single run's numbers inspectable without
            downloading the CSV.  An empty frame is skipped rather than logged
            as an empty table.
        """
        if not self._active or self._run is None or frame is None:
            return
        if getattr(frame, "empty", False):
            return
        try:
            wandb = self._import_wandb()
            if wandb is None:
                return
            table = wandb.Table(dataframe=frame)
            self._run.log({key: table}, step=step, commit=False)
        except Exception as error:  # noqa: BLE001
            self._disable(f"table logging failed: {error}")

    def log_image(
        self,
        key: str,
        path: Path,
        *,
        caption: Optional[str] = None,
        step: Optional[int] = None,
    ) -> None:
        """Log a rendered figure.

        Args:
            key: Name the image appears under.
            path: Path to the image file.
            caption: Caption shown beneath the image.
            step: Global step the image belongs to.

        Note:
            The figure is logged from the file already written to the run
            directory rather than from a live matplotlib object, so what appears
            in the experiment tracker is byte-for-byte the artefact on disk.
        """
        if not self._active or self._run is None:
            return
        target = Path(path)
        if not target.is_file():
            _LOGGER.debug("Skipping image %s: no file at %s", key, target)
            return
        try:
            wandb = self._import_wandb()
            if wandb is None:
                return
            image = wandb.Image(str(target), caption=caption)
            self._run.log({key: image}, step=step, commit=False)
        except Exception as error:  # noqa: BLE001
            self._disable(f"image logging failed: {error}")

    def update_summary(self, values: Mapping[str, Any]) -> None:
        """Write final summary values shown in the run table.

        Args:
            values: Mapping from summary key to value. These are the numbers a
                cross-run comparison table is built from, so final test and
                fairness metrics belong here as well as in the step history.
        """
        if not self._active or self._run is None or not values:
            return
        try:
            for key, value in values.items():
                self._run.summary[key] = value
        except Exception as error:  # noqa: BLE001
            self._disable(f"summary update failed: {error}")

    def watch(self, model: Any) -> None:
        """Track parameter and gradient histograms for a model.

        Args:
            model: The module to watch.

        Note:
            Histogram logging is bandwidth-intensive and is skipped unless
            ``wandb.watch_model`` is enabled.
        """
        if not self._active or self._module is None or not self._settings.watch_model:
            return
        try:
            self._module.watch(
                model,
                log="all",
                log_freq=self._settings.watch_log_frequency,
                log_graph=False,
            )
        except Exception as error:  # noqa: BLE001
            _LOGGER.warning("Could not attach Weights & Biases model watcher: %s", error)

    def log_code(self, root: Optional[Path] = None) -> None:
        """Upload a snapshot of the source tree with the run.

        Args:
            root: Directory to snapshot. Defaults to the package source root,
                so the uploaded snapshot is the code that actually ran rather
                than the whole working directory.
        """
        if not self._active or self._run is None:
            return
        source_root = root or Path(__file__).resolve().parents[2]
        try:
            self._run.log_code(
                root=str(source_root),
                include_fn=lambda path: path.endswith((".py", ".yaml", ".yml")),
            )
        except Exception as error:  # noqa: BLE001
            _LOGGER.warning("Could not upload the code snapshot: %s", error)

    def log_artifact(
        self,
        path: Path,
        *,
        name: str,
        artifact_type: str,
        metadata: Optional[Mapping[str, Any]] = None,
        aliases: Optional[Sequence[str]] = None,
    ) -> None:
        """Upload a file or directory as a versioned W&B artifact.

        Args:
            path: File or directory to upload.
            name: Artifact name.
            artifact_type: Artifact type, for example ``model`` or
                ``predictions``.
            metadata: Additional metadata stored with the artifact.
            aliases: Aliases to attach, for example ``["best"]``.
        """
        if not self._active or self._module is None:
            return
        if not path.exists():
            _LOGGER.warning("Cannot upload artifact %s: %s does not exist", name, path)
            return
        try:
            artifact = self._module.Artifact(
                name=name, type=artifact_type, metadata=dict(metadata or {})
            )
            if path.is_dir():
                artifact.add_dir(str(path))
            else:
                artifact.add_file(str(path))
            self._run.log_artifact(artifact, aliases=list(aliases) if aliases else None)
            _LOGGER.info("Uploaded artifact %s (%s) from %s", name, artifact_type, path)
        except Exception as error:  # noqa: BLE001
            _LOGGER.warning("Could not upload artifact %s: %s", name, error)

    def define_metric(self, name: str, *, step_metric: str, summary: Optional[str] = None) -> None:
        """Declare how a metric relates to a step axis and how to summarise it.

        Declaring ``summary="max"`` for a fairness metric makes the run table
        show the best value achieved rather than the last one logged, which is
        what a comparison across mitigation methods needs.

        Args:
            name: Metric name or glob, for example ``val/*``.
            step_metric: Metric acting as the x-axis, for example ``epoch``.
            summary: Aggregation for the run summary - ``min``, ``max``,
                ``mean`` or ``last``.
        """
        if not self._active or self._module is None:
            return
        try:
            self._module.define_metric(name, step_metric=step_metric, summary=summary)
        except Exception as error:  # noqa: BLE001
            _LOGGER.debug("Could not define metric %s: %s", name, error)

    # -- Internals ----------------------------------------------------------

    def _import_wandb(self) -> Any:
        """Import ``wandb`` lazily, honouring offline mode.

        Returns:
            The imported module, or ``None`` when it is unavailable.
        """
        if self._module is not None:
            return self._module
        if self._failed:
            return None
        if self._settings.effective_mode is WandbMode.OFFLINE:
            os.environ.setdefault("WANDB_MODE", "offline")
        try:
            import wandb  # noqa: PLC0415 - imported lazily so the package stays optional
        except ImportError:
            self._disable(
                "the 'wandb' package is not installed; install it with 'pip install wandb' "
                "or set wandb.enabled=false"
            )
            return None
        self._module = wandb
        return wandb

    def _disable(self, reason: str) -> None:
        """Permanently disable tracking after a failure, logging the reason once.

        Args:
            reason: Explanation recorded in the log.
        """
        if not self._failed:
            _LOGGER.warning("Weights & Biases logging disabled: %s", reason)
        self._failed = True
        self._active = False
        self._run = None
