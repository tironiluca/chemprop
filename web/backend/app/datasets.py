"""CSV intake: validation, preview, and a cheap column profile for the UI."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pandas as pd

PREVIEW_ROWS = 20
MAX_COLUMNS = 500


class DatasetError(ValueError):
    """A problem with an uploaded file that the user can fix."""


def inspect_csv(path: Path) -> tuple[list[str], int]:
    """Return (columns, n_rows). Raises DatasetError for files chemprop could not read."""
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            sample = f.read(64 * 1024)
            if not sample.strip():
                raise DatasetError("The file is empty")
            f.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            except csv.Error:
                dialect = csv.excel  # a single-column file sniffs as unknown; comma is fine
            if dialect.delimiter != ",":
                raise DatasetError(
                    f"Expected a comma-separated file, but the delimiter looks like "
                    f"'{dialect.delimiter}'. Chemprop reads CSV only."
                )
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                raise DatasetError("The file has no header row")
            n_rows = sum(1 for _ in reader)
    except UnicodeDecodeError as e:
        raise DatasetError("The file is not UTF-8 text; export it as a UTF-8 CSV") from e

    columns = [c.strip() for c in header]
    if any(not c for c in columns):
        raise DatasetError("The header row has a blank column name")
    if len(columns) != len(set(columns)):
        raise DatasetError("The header row has duplicate column names")
    if len(columns) > MAX_COLUMNS:
        raise DatasetError(f"Too many columns ({len(columns)}); the limit is {MAX_COLUMNS}")
    if n_rows == 0:
        raise DatasetError("The file has a header but no data rows")
    return columns, n_rows


def preview(path: Path, n: int = PREVIEW_ROWS) -> dict[str, Any]:
    df = pd.read_csv(path, nrows=n, encoding="utf-8-sig")
    return {
        "columns": [str(c) for c in df.columns],
        "rows": df.astype(object).where(pd.notna(df), None).values.tolist(),
    }


def profile_columns(path: Path, sample_rows: int = 2000) -> list[dict[str, Any]]:
    """Per-column hints so the UI can suggest SMILES and target columns.

    ``kind`` is one of 'numeric', 'binary', 'text'. The SMILES guess is intentionally crude - RDKit
    parsing happens in chemprop itself, and we do not want a slow upload.
    """
    df = pd.read_csv(path, nrows=sample_rows, encoding="utf-8-sig")
    out: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        numeric = pd.to_numeric(non_null, errors="coerce")
        n_numeric = int(numeric.notna().sum())
        is_numeric = len(non_null) > 0 and n_numeric == len(non_null)
        uniques = non_null.unique()
        if is_numeric:
            kind = "binary" if set(numeric.dropna().unique()) <= {0.0, 1.0} else "numeric"
        else:
            kind = "text"
        looks_like_smiles = bool(
            kind == "text"
            and len(non_null)
            and non_null.astype(str).str.contains(r"[CcNnOoSsFlBrI\[\]()=#@+-]").mean() > 0.8
        )
        out.append(
            {
                "name": str(col),
                "kind": kind,
                "n_missing": int(s.isna().sum()),
                "n_unique": int(len(uniques)),
                "looks_like_smiles": looks_like_smiles,
                "example": None if not len(non_null) else str(non_null.iloc[0])[:120],
            }
        )
    return out
