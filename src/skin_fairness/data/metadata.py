"""Reading and structurally validating dataset metadata files.

This module is deliberately strict.  A dermatology metadata file that is missing
its skin-tone column, or that silently parses a Fitzpatrick type as a float
because one row is blank, produces a fairness result that is wrong in a way no
downstream check can detect.  Every problem is therefore raised immediately,
with the offending column named and the columns that *are* present listed, so
the fix is obvious from the error alone.
"""

from __future__ import annotations

import csv
import difflib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from skin_fairness.exceptions import SkinFairnessError
from skin_fairness.utils.logging import get_logger

__all__ = ["MetadataError", "MetadataReader", "read_metadata"]

_LOGGER = get_logger(__name__)

#: Extensions recognised without an explicit separator, mapped to that separator.
_SEPARATOR_BY_SUFFIX: Mapping[str, str] = {
    ".csv": ",",
    ".tsv": "\t",
    ".tab": "\t",
    ".txt": "\t",
}

#: Strings treated as missing in addition to the pandas defaults.  ``"unknown"``
#: and ``"n/a"`` appear verbatim in several public dermatology metadata files.
_EXTRA_NA_VALUES: Sequence[str] = (
    "",
    "na",
    "n/a",
    "N/A",
    "none",
    "None",
    "NONE",
    "null",
    "NULL",
    "unknown",
    "Unknown",
    "UNKNOWN",
    "-",
    "--",
)


class MetadataError(SkinFairnessError):
    """Raised when a metadata file is missing, unreadable or structurally wrong."""


class MetadataReader:
    """Reads a dataset metadata table and enforces its required columns.

    Example:
        >>> reader = MetadataReader(                              # doctest: +SKIP
        ...     path=Path("data/fitzpatrick17k/fitzpatrick17k.csv"),
        ...     required_columns=("md5hash", "fitzpatrick_scale"),
        ... )
        >>> frame = reader.read()                                 # doctest: +SKIP
    """

    def __init__(
        self,
        path: Path,
        required_columns: Sequence[str],
        *,
        optional_columns: Sequence[str] = (),
        separator: Optional[str] = None,
        encoding: str = "utf-8-sig",
        strip_column_names: bool = True,
        strip_string_values: bool = True,
    ) -> None:
        """Configure the reader.

        Args:
            path: Path to the metadata file.
            required_columns: Columns that must exist. Missing ones raise.
            optional_columns: Columns that are used when present and ignored
                when absent.
            separator: Field separator. Inferred from the file extension when
                omitted, defaulting to a comma for unrecognised extensions.
            encoding: Text encoding. The default strips a UTF-8 byte-order mark,
                which Excel writes and which otherwise corrupts the first column
                name into ``"\\ufeffmd5hash"``.
            strip_column_names: Remove surrounding whitespace from column names.
            strip_string_values: Remove surrounding whitespace from string cells.
        """
        self.path = Path(path)
        self.required_columns = tuple(required_columns)
        self.optional_columns = tuple(optional_columns)
        self.separator = separator
        self.encoding = encoding
        self.strip_column_names = strip_column_names
        self.strip_string_values = strip_string_values

    # -- Public API ---------------------------------------------------------

    def read(self) -> pd.DataFrame:
        """Read the metadata file and validate its structure.

        Returns:
            The parsed table. Every column is read as ``object`` dtype so that a
            Fitzpatrick column containing one blank cell is not silently widened
            to ``float64``; numeric conversion happens later, explicitly, where
            failures can be attributed to a row.

        Raises:
            MetadataError: If the file is absent, empty, unparseable, has
                duplicated column names, or lacks a required column.
        """
        self._check_file_usable()
        self._check_duplicate_columns()
        frame = self._load()
        frame = self._normalise_columns(frame)
        self._check_required_columns(frame)
        if self.strip_string_values:
            frame = self._strip_values(frame)

        _LOGGER.info(
            "Read %d row(s) and %d column(s) from %s",
            len(frame),
            frame.shape[1],
            self.path,
        )
        return frame

    def describe_missing_values(self, frame: pd.DataFrame) -> Dict[str, int]:
        """Count missing values per column.

        Args:
            frame: A table returned by :meth:`read`.

        Returns:
            A mapping from column name to the number of missing cells, including
            columns with none, so a report can show the full picture.
        """
        return {str(column): int(frame[column].isna().sum()) for column in frame.columns}

    # -- Internals ----------------------------------------------------------

    def _resolve_separator(self) -> str:
        """Determine the field separator to use.

        Returns:
            The configured separator, or one inferred from the file extension.
        """
        if self.separator is not None:
            return self.separator
        return _SEPARATOR_BY_SUFFIX.get(self.path.suffix.lower(), ",")

    def _check_file_usable(self) -> None:
        """Verify the metadata file exists and is not empty.

        Runs before anything else so that an absent dataset produces the
        actionable "not downloaded" message rather than a parser error.

        Raises:
            MetadataError: If the path is missing, is not a regular file, or the
                file has zero length.
        """
        if not self.path.exists():
            raise MetadataError(
                f"metadata file not found: {self.path}\n"
                "Check data.dataset.root and data.dataset.metadata_file, and confirm the "
                "dataset has been downloaded to the resolved data root."
            )
        if not self.path.is_file():
            raise MetadataError(f"metadata path is not a file: {self.path}")
        if self.path.stat().st_size == 0:
            raise MetadataError(f"metadata file is empty: {self.path}")

    def _load(self) -> pd.DataFrame:
        """Read the file into a DataFrame without interpreting its contents.

        Returns:
            The raw table with every column typed as ``object``.

        Raises:
            MetadataError: If the file is unparseable or holds no data rows.
        """
        read_options: Dict[str, Any] = {
            "sep": self._resolve_separator(),
            "encoding": self.encoding,
            "dtype": object,
            "keep_default_na": True,
            "na_values": list(_EXTRA_NA_VALUES),
            "skipinitialspace": True,
        }
        try:
            frame = pd.read_csv(self.path, **read_options)
        except UnicodeDecodeError as error:
            raise MetadataError(
                f"could not decode {self.path} as {self.encoding!r}: {error}. "
                "Pass an explicit encoding to MetadataReader if the file is not UTF-8."
            ) from error
        except pd.errors.EmptyDataError as error:
            raise MetadataError(f"metadata file contains no columns: {self.path}") from error
        except pd.errors.ParserError as error:
            raise MetadataError(f"failed to parse metadata file {self.path}: {error}") from error

        if frame.empty:
            raise MetadataError(
                f"metadata file {self.path} contains a header but no data rows; "
                "the download is probably incomplete"
            )
        return frame

    def _normalise_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespace from column names.

        Args:
            frame: The raw table.

        Returns:
            The table with cleaned column names.
        """
        if not self.strip_column_names:
            return frame
        renamed = {column: str(column).strip() for column in frame.columns}
        changed = {old: new for old, new in renamed.items() if old != new}
        if changed:
            _LOGGER.debug("Stripped whitespace from column name(s): %s", sorted(changed))
        return frame.rename(columns=renamed)

    def _check_duplicate_columns(self) -> None:
        """Reject a file whose header repeats a column name.

        The raw header line is parsed directly rather than inspecting the loaded
        DataFrame, because ``pandas.read_csv`` silently de-duplicates a repeated
        header into ``a`` and ``a.1``. By the time the frame exists the problem
        is invisible, and the second column - which may hold the real skin tone
        or the real diagnosis - has been quietly renamed out of reach.

        Raises:
            MetadataError: If any column name occurs more than once, or the
                header cannot be read.
        """
        try:
            with self.path.open("r", encoding=self.encoding, newline="") as handle:
                header = next(csv.reader(handle, delimiter=self._resolve_separator()), [])
        except (OSError, UnicodeDecodeError, csv.Error) as error:
            raise MetadataError(f"could not read the header of {self.path}: {error}") from error

        names = [str(name).strip() if self.strip_column_names else str(name) for name in header]
        counts = Counter(names)
        duplicated = sorted(name for name, count in counts.items() if count > 1)
        if duplicated:
            raise MetadataError(
                f"{self.path}: duplicate column name(s) {duplicated}. Rename them in the "
                "metadata file; a repeated header cannot be addressed unambiguously, and "
                "pandas would silently rename the second occurrence."
            )

    def _check_required_columns(self, frame: pd.DataFrame) -> None:
        """Verify that every required column is present.

        Args:
            frame: The table to check.

        Raises:
            MetadataError: If a required column is absent. The message lists the
                columns that are present and suggests near matches, because the
                usual cause is a differently named column in a new release.
        """
        present = [str(column) for column in frame.columns]
        missing = [column for column in self.required_columns if column not in present]
        if not missing:
            return

        details: List[str] = []
        for column in missing:
            close = difflib.get_close_matches(column, present, n=3, cutoff=0.6)
            hint = f" (closest present: {', '.join(repr(item) for item in close)})" if close else ""
            details.append(f"  - {column!r}{hint}")

        raise MetadataError(
            f"{self.path} is missing required column(s):\n"
            + "\n".join(details)
            + f"\nColumns present in the file: {present}\n"
            "Correct the column names in the dataset's YAML file under configs/data/ - "
            "no Python change is needed."
        )

    def _strip_values(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Trim surrounding whitespace from every string cell.

        Args:
            frame: The table to clean.

        Returns:
            The cleaned table. Values that become empty are converted to missing,
            so that ``" "`` in a label column is treated as absent rather than as
            a class named ``" "``.
        """
        cleaned = frame.copy()
        for column in cleaned.columns:
            series = cleaned[column]
            if series.dtype != object:
                continue
            stripped = series.map(lambda value: value.strip() if isinstance(value, str) else value)
            cleaned[column] = stripped.replace("", pd.NA)
        return cleaned


def read_metadata(
    path: Path,
    required_columns: Sequence[str],
    **kwargs: Any,
) -> pd.DataFrame:
    """Read and validate a metadata file in one call.

    Args:
        path: Path to the metadata file.
        required_columns: Columns that must exist.
        **kwargs: Additional keyword arguments forwarded to
            :class:`MetadataReader`.

    Returns:
        The parsed and validated table.

    Raises:
        MetadataError: If the file is missing or structurally invalid.
    """
    return MetadataReader(path, required_columns, **kwargs).read()
