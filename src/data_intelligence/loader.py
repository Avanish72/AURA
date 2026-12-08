"""Safe dataset loading. The raw upload is preserved byte-for-byte and never modified."""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import settings


class DatasetLoadError(ValueError):
    """Raised when an uploaded file is invalid or cannot be parsed."""


@dataclass(frozen=True)
class LoadedDataset:
    df: pd.DataFrame
    filename: str
    fingerprint: str  # SHA-256 of the raw bytes: identifies the exact dataset version
    size_bytes: int
    raw_path: Path | None


def validate_upload(filename: str, size_bytes: int) -> None:
    """Check extension and size before anything is parsed."""
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise DatasetLoadError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(settings.allowed_extensions)}"
        )
    if size_bytes == 0:
        raise DatasetLoadError("The uploaded file is empty.")
    if size_bytes > settings.max_upload_bytes:
        raise DatasetLoadError(f"File exceeds the {settings.max_upload_mb} MB limit.")


def _read_csv(content: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            # sep=None lets pandas sniff comma / semicolon / tab delimiters
            return pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise DatasetLoadError(f"Could not decode CSV: {last_error}")


def load_dataset(content: bytes, filename: str, save_raw: bool = True) -> LoadedDataset:
    """Validate and parse an uploaded CSV/XLSX file.

    The original bytes are stored in data/raw/ (named by fingerprint) so the
    raw data is always preserved. All later cleaning happens on in-memory copies.
    """
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
    validate_upload(safe_name, len(content))
    ext = Path(safe_name).suffix.lower()

    try:
        df = _read_csv(content) if ext == ".csv" else pd.read_excel(io.BytesIO(content), engine="openpyxl")
    except DatasetLoadError:
        raise
    except Exception as exc:
        raise DatasetLoadError(f"Could not parse '{safe_name}': {exc}") from exc

    if df.shape[0] == 0 or df.shape[1] == 0:
        raise DatasetLoadError("The dataset has no rows or no columns.")

    df.columns = [str(c) for c in df.columns]
    if df.columns.duplicated().any():
        dupes = df.columns[df.columns.duplicated()].tolist()
        raise DatasetLoadError(f"Duplicate column names found: {dupes}")

    fingerprint = hashlib.sha256(content).hexdigest()
    raw_path: Path | None = None
    if save_raw:
        settings.raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = settings.raw_dir / f"{fingerprint[:12]}_{safe_name}"
        if not raw_path.exists():
            raw_path.write_bytes(content)

    return LoadedDataset(df, safe_name, fingerprint, len(content), raw_path)
