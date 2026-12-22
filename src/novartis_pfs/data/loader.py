"""Deterministic CSV loader preserving exact string tokens."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_table(path: str | Path) -> pd.DataFrame:
    """Load a competition CSV as exact UTF-8 strings.

    Missing cells remain empty strings, leading zeros are preserved, and no
    rows are dropped, reordered, deduplicated, or imputed.
    """

    table_path = Path(path)
    if not table_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {table_path.name}")
    frame = pd.read_csv(
        table_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    frame.columns = [str(column) for column in frame.columns]
    return frame
