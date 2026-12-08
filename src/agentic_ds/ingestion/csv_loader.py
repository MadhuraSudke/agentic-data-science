"""Safe CSV/TSV ingestion: size, shape, encoding, delimiter and parse validation."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from agentic_ds.config import Settings
from agentic_ds.domain.exceptions import DatasetValidationError

ALLOWED_EXTENSIONS = frozenset({".csv", ".tsv"})
_SNIFF_CHARS = 65_536


@dataclass(frozen=True)
class UploadMeta:
    """Metadata about an accepted upload (never contains file contents)."""

    display_name: str
    content_sha256: str
    file_size_bytes: int
    warnings: tuple[str, ...] = field(default_factory=tuple)


def sanitise_filename(name: str) -> str:
    """Return a safe display name. Never use it as a filesystem path."""
    base = Path(name.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    return cleaned[:100] or "upload.csv"


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "The file is not valid UTF-8 text. Re-export it as UTF-8 CSV and try again."
        ) from exc


def _detect_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        return ","


def _read_header(text: str, sep: str) -> list[str]:
    try:
        return next(csv.reader(io.StringIO(text), delimiter=sep))
    except (StopIteration, csv.Error) as exc:
        raise DatasetValidationError("The header row could not be read.") from exc


def _check_header(header: list[str], settings: Settings) -> None:
    names = [h.strip() for h in header]
    if any(not n for n in names):
        positions = [str(i + 1) for i, n in enumerate(names) if not n]
        raise DatasetValidationError(f"Empty column names at position(s): {', '.join(positions)}.")
    dupes = sorted(n for n, c in Counter(names).items() if c > 1)
    if dupes:
        raise DatasetValidationError(f"Duplicate column names: {', '.join(dupes)}.")
    if len(names) > settings.max_columns:
        raise DatasetValidationError(
            f"The file has {len(names)} columns; the limit is {settings.max_columns}."
        )


def load_csv(data: bytes, filename: str, settings: Settings) -> tuple[pd.DataFrame, UploadMeta]:
    """Validate and parse an uploaded file into a DataFrame.

    Raises:
        DatasetValidationError: with an actionable message for any invalid input.
    """
    display_name = sanitise_filename(filename)
    if len(data) == 0:
        raise DatasetValidationError("The file is empty (0 bytes).")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise DatasetValidationError(f"The file exceeds the {settings.max_upload_mb} MB limit.")
    if Path(display_name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError("Unsupported file type. Upload a .csv or .tsv file.")

    text = _decode(data)
    if not text.strip():
        raise DatasetValidationError("The file contains no data.")
    sep = _detect_delimiter(text[:_SNIFF_CHARS])
    _check_header(_read_header(text, sep), settings)

    try:
        df = pd.read_csv(
            io.StringIO(text), sep=sep, nrows=settings.max_rows + 1, on_bad_lines="error"
        )
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The file contains no data.") from exc
    except (pd.errors.ParserError, ValueError) as exc:
        raise DatasetValidationError(f"The file could not be parsed as a table: {exc}") from exc

    if len(df) > settings.max_rows:
        raise DatasetValidationError(f"The file has more than {settings.max_rows} rows (limit).")

    warnings: list[str] = []
    empty_rows = df.isna().all(axis=1)
    if empty_rows.any():
        warnings.append(f"Dropped {int(empty_rows.sum())} completely empty row(s).")
        df = df.loc[~empty_rows].reset_index(drop=True)
    if df.empty:
        raise DatasetValidationError("The file has a header but no data rows.")

    meta = UploadMeta(
        display_name=display_name,
        content_sha256=hashlib.sha256(data).hexdigest(),
        file_size_bytes=len(data),
        warnings=tuple(warnings),
    )
    return df, meta