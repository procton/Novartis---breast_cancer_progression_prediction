"""Shared aggregate-statistics helpers for M2 audits (no patient-level output)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table


def load_split_table(data_root: str | Path, relative_path: str) -> pd.DataFrame:
    return load_table(Path(data_root) / relative_path)


def rate(part: int, total: int) -> float | None:
    if total <= 0:
        return None
    return round(float(part) / float(total), 6)


def numeric_issues(series: pd.Series) -> tuple[dict[str, int], pd.Series]:
    """Count blank/non-numeric/non-finite tokens and return finite numeric values."""

    stripped = series.str.strip()
    nonblank = stripped.ne("")
    blank = int((~nonblank).sum())
    parsed = pd.to_numeric(stripped.where(nonblank, ""), errors="coerce")
    nonblank_parsed = parsed[nonblank]
    non_numeric = int(nonblank_parsed.isna().sum())
    candidate = nonblank_parsed.dropna().astype(float)
    finite_mask = np.isfinite(candidate.to_numpy())
    non_finite = int((~finite_mask).sum())
    finite = candidate[finite_mask]
    counts = {
        "nonblank": int(nonblank.sum()),
        "blank": blank,
        "non_numeric": non_numeric,
        "non_finite": non_finite,
        "valid_numeric": int(len(finite)),
    }
    return counts, finite


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return round(numeric, 6)


def quantile_stats(values: pd.Series) -> dict[str, Any]:
    """Aggregate finite numeric distribution summary."""

    if len(values) == 0:
        return {
            "count": 0,
            "min": None,
            "p01": None,
            "p05": None,
            "p25": None,
            "median": None,
            "mean": None,
            "std": None,
            "p75": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    clean = values.dropna().astype(float)
    return {
        "count": int(len(clean)),
        "min": _as_float(clean.min()),
        "p01": _as_float(clean.quantile(0.01)),
        "p05": _as_float(clean.quantile(0.05)),
        "p25": _as_float(clean.quantile(0.25)),
        "median": _as_float(clean.median()),
        "mean": _as_float(clean.mean()),
        "std": _as_float(clean.std(ddof=1)) if len(clean) > 1 else None,
        "p75": _as_float(clean.quantile(0.75)),
        "p95": _as_float(clean.quantile(0.95)),
        "p99": _as_float(clean.quantile(0.99)),
        "max": _as_float(clean.max()),
    }


def count_stats(values: pd.Series) -> dict[str, Any]:
    clean = values.dropna().astype(float)
    if len(clean) == 0:
        return quantile_stats(clean)
    return {
        "count": int(len(clean)),
        "min": _as_float(clean.min()),
        "p25": _as_float(clean.quantile(0.25)),
        "median": _as_float(clean.median()),
        "mean": _as_float(clean.mean()),
        "p75": _as_float(clean.quantile(0.75)),
        "p95": _as_float(clean.quantile(0.95)),
        "max": _as_float(clean.max()),
    }


def value_counts_dict(series: pd.Series, *, blank_label: str = "<blank>") -> dict[str, int]:
    stripped = series.str.strip().replace("", blank_label)
    counts = stripped.value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def nonblank_mask(series: pd.Series) -> pd.Series:
    return series.str.strip().ne("")


def nonzero_mask(series: pd.Series) -> pd.Series:
    stripped = series.str.strip()
    return stripped.ne("") & stripped.ne("0")


def to_builtin(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars to JSON-safe builtins."""

    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA:
        return None
    return value
