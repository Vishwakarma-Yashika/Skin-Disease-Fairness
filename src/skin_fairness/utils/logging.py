"""Console and file logging configured once per process.

The run log is a first-class research artefact: it records the resolved
configuration, the per-group sample counts, every metric, and any warning about
a group falling below the reliability threshold.  Because a Colab cell only
retains the tail of its output, the file handler is what makes that record
durable.

Two handlers are installed on the package's root logger:

* a console handler at the configured level, kept terse;
* a rotating file handler in the run's ``logs`` directory, kept at ``DEBUG`` so
  the full trace survives even when the console is quiet.

Configuration is idempotent - calling :func:`setup_logging` twice replaces the
handlers rather than duplicating every line, which matters in notebooks where
cells are re-executed freely.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional

from skin_fairness.config.schema import LoggingConfig
from skin_fairness.constants import PACKAGE_NAME
from skin_fairness.exceptions import PathResolutionError

__all__ = [
    "setup_logging",
    "get_logger",
    "log_section",
    "log_key_values",
    "teardown_logging",
]

_CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_SECTION_WIDTH = 88


class _RankFilter(logging.Filter):
    """Suppresses records from non-primary processes.

    Attributes:
        rank: Index of the current process.
    """

    def __init__(self, rank: int) -> None:
        """Store the process rank.

        Args:
            rank: Index of the current process; only rank ``0`` emits records.
        """
        super().__init__()
        self.rank = rank

    def filter(self, record: logging.LogRecord) -> bool:
        """Decide whether a record should be emitted.

        Args:
            record: The record under consideration.

        Returns:
            ``True`` only on rank ``0``.
        """
        return self.rank == 0


def setup_logging(
    config: Optional[LoggingConfig] = None,
    log_dir: Optional[Path] = None,
    *,
    rank: int = 0,
) -> logging.Logger:
    """Configure logging for the whole package.

    Args:
        config: Logging settings. A default :class:`LoggingConfig` is used when
            omitted, which is convenient for scripts that run before a
            configuration has been loaded.
        log_dir: Directory receiving the log file. File logging is skipped when
            omitted, even if ``config.log_to_file`` is set, because there is
            nowhere to write yet.
        rank: Process rank. Non-zero ranks log nothing, keeping multi-process
            output readable.

    Returns:
        The configured package logger.

    Raises:
        PathResolutionError: If ``log_dir`` cannot be created.
    """
    settings = config or LoggingConfig()
    logger = logging.getLogger(PACKAGE_NAME)

    teardown_logging()
    logger.setLevel(logging.DEBUG)
    logger.propagate = settings.propagate

    rank_filter = _RankFilter(rank)

    console = logging.StreamHandler(stream=sys.stdout)
    console.setLevel(settings.level.numeric)
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT, datefmt=_DATE_FORMAT))
    console.addFilter(rank_filter)
    logger.addHandler(console)

    if settings.log_to_file and log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise PathResolutionError(
                f"could not create log directory {log_dir}: {error}"
            ) from error
        file_handler = logging.handlers.RotatingFileHandler(
            filename=str(log_dir / settings.filename),
            maxBytes=settings.rotate_max_bytes,
            backupCount=settings.rotate_backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(settings.file_level.numeric)
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT, datefmt=_DATE_FORMAT))
        file_handler.addFilter(rank_filter)
        logger.addHandler(file_handler)
        logger.debug("Logging to file %s", log_dir / settings.filename)

    if settings.capture_warnings:
        logging.captureWarnings(True)
        warnings_logger = logging.getLogger("py.warnings")
        warnings_logger.handlers = list(logger.handlers)
        warnings_logger.setLevel(logging.WARNING)

    return logger


def teardown_logging() -> None:
    """Remove and close every handler installed on the package logger.

    Called automatically by :func:`setup_logging`. Call it directly at the end
    of a test or notebook session to release the log file handle, which Windows
    requires before the file can be deleted or moved.
    """
    logger = logging.getLogger(PACKAGE_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except OSError:  # pragma: no cover - handler already closed
            pass


def get_logger(name: str) -> logging.Logger:
    """Return a logger namespaced under the package logger.

    Args:
        name: Usually ``__name__`` of the calling module. A name that already
            begins with the package prefix is used unchanged; anything else is
            nested beneath the package logger so it inherits the handlers.

    Returns:
        The namespaced logger.
    """
    if name == PACKAGE_NAME or name.startswith(f"{PACKAGE_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_NAME}.{name}")


def log_section(logger: logging.Logger, title: str, level: int = logging.INFO) -> None:
    """Emit a visually delimited section header.

    Args:
        logger: The logger to write to.
        title: Section title.
        level: Logging level for the header.
    """
    logger.log(level, "=" * _SECTION_WIDTH)
    logger.log(level, title.upper())
    logger.log(level, "=" * _SECTION_WIDTH)


def log_key_values(
    logger: logging.Logger,
    values: dict[str, object],
    *,
    title: Optional[str] = None,
    level: int = logging.INFO,
) -> None:
    """Emit a mapping as an aligned key/value block.

    Args:
        logger: The logger to write to.
        values: The mapping to render. Keys are printed in insertion order so a
            deliberately ordered summary stays ordered.
        title: Optional section header emitted first.
        level: Logging level for the block.
    """
    if title is not None:
        log_section(logger, title, level=level)
    if not values:
        return
    width = max(len(str(key)) for key in values)
    for key, value in values.items():
        logger.log(level, "  %-*s : %s", width, key, value)
