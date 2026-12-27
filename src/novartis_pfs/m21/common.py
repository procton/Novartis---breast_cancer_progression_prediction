"""Shared numerical helpers for M21 representation families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .categorical import MISSING_CATEGORY


class M21RepresentationError(RuntimeError):
    """Invalid or numerically failed M21 representation operation."""


def canonical_row_order(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Deterministic lexicographic row order from categorical string content."""
    if len(frame) == 0:
        return np.zeros(0, dtype=int)
    cols = list(columns)
    keys = [frame[c].astype(str).to_numpy() for c in reversed(cols)]
    return np.asarray(np.lexsort(keys), dtype=int)


def stable_json_state(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Convert numpy containers to JSON-safe primitives recursively."""
    if isinstance(payload, Mapping):
        return {str(k): stable_json_state(v) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [stable_json_state(v) for v in payload]
    if isinstance(payload, np.ndarray):
        return stable_json_state(payload.tolist())
    if isinstance(payload, (np.integer,)):
        return int(payload)
    if isinstance(payload, (np.floating,)):
        value = float(payload)
        if not np.isfinite(value):
            raise M21RepresentationError("Non-finite numeric value in state serialization")
        return value
    if isinstance(payload, (np.bool_,)):
        return bool(payload)
    return payload


@dataclass
class StandardizedAppendedBlock:
    """Training-only numerical scaling for appended representation coordinates.

    Follows accepted M5 standardization convention: training mean and population
    standard deviation (ddof=0), zero-variance columns dropped explicitly.
    No centering/scaling statistic from validation is used.
    """

    feature_names_: tuple[str, ...] | None = None
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    dropped_zero_variance_: tuple[str, ...] | None = None
    input_columns_: tuple[str, ...] | None = None
    fitted_: bool = False

    def fit(self, frame: pd.DataFrame) -> "StandardizedAppendedBlock":
        if self.fitted_:
            raise M21RepresentationError("StandardizedAppendedBlock already fitted")
        if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
            raise M21RepresentationError("Appended representation frame must be non-empty")
        cols = tuple(str(c) for c in frame.columns)
        matrix = frame.to_numpy(dtype=float)
        if not bool(np.isfinite(matrix).all()):
            raise M21RepresentationError("Appended representation training matrix non-finite")
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=0)
        keep = [i for i in range(matrix.shape[1]) if np.isfinite(stds[i]) and stds[i] > 1e-12]
        if not keep:
            raise M21RepresentationError("All appended representation features are zero-variance")
        self.input_columns_ = cols
        self.feature_names_ = tuple(cols[i] for i in keep)
        self.mean_ = np.asarray(means[keep], dtype=float)
        self.scale_ = np.asarray(stds[keep], dtype=float)
        self.dropped_zero_variance_ = tuple(cols[i] for i in range(matrix.shape[1]) if i not in keep)
        self.fitted_ = True
        return self

    def _check(self) -> None:
        if not self.fitted_ or self.mean_ is None or self.scale_ is None or self.input_columns_ is None:
            raise M21RepresentationError("StandardizedAppendedBlock is not fitted")

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        self._check()
        if tuple(str(c) for c in frame.columns) != tuple(self.input_columns_):
            raise M21RepresentationError("Appended representation transform columns/order mismatch")
        matrix = frame.to_numpy(dtype=float)
        if not bool(np.isfinite(matrix).all()):
            raise M21RepresentationError("Appended representation transform matrix non-finite")
        out = pd.DataFrame(
            {name: (matrix[:, self.input_columns_.index(name)] - self.mean_[j]) / self.scale_[j]
             for j, name in enumerate(self.feature_names_)}
        )
        if not bool(np.isfinite(out.to_numpy(dtype=float)).all()):
            raise M21RepresentationError("Appended representation standardization produced non-finite values")
        return out.reset_index(drop=True)

    def invert(self, scaled: pd.DataFrame) -> pd.DataFrame:
        self._check()
        if tuple(str(c) for c in scaled.columns) != tuple(self.feature_names_):
            raise M21RepresentationError("Inverse scaling columns mismatch")
        matrix = scaled.to_numpy(dtype=float)
        out = pd.DataFrame(
            {name: matrix[:, j] * self.scale_[j] + self.mean_[j] for j, name in enumerate(self.feature_names_)}
        )
        return out.reset_index(drop=True)

    def diagnostics(self) -> dict[str, Any]:
        self._check()
        return {
            "input_feature_count": len(self.input_columns_),
            "retained_feature_count": len(self.feature_names_),
            "dropped_zero_variance_count": len(self.dropped_zero_variance_),
            "dropped_zero_variance_names": list(self.dropped_zero_variance_),
            "training_mean_min": float(np.min(self.mean_)),
            "training_mean_max": float(np.max(self.mean_)),
            "training_scale_min": float(np.min(self.scale_)),
            "training_scale_max": float(np.max(self.scale_)),
            "scaler": "training_mean_and_population_std_ddof0",
        }

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return {
            "feature_names": list(self.feature_names_),
            "input_columns": list(self.input_columns_),
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "dropped_zero_variance": list(self.dropped_zero_variance_ or ()),
            "fitted": True,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "StandardizedAppendedBlock":
        return cls(
            feature_names_=tuple(state["feature_names"]),
            mean_=np.asarray(state["mean"], dtype=float),
            scale_=np.asarray(state["scale"], dtype=float),
            dropped_zero_variance_=tuple(state.get("dropped_zero_variance", [])),
            input_columns_=tuple(state["input_columns"]),
            fitted_=True,
        )

    def release(self) -> None:
        self.feature_names_ = None
        self.mean_ = None
        self.scale_ = None
        self.dropped_zero_variance_ = None
        self.input_columns_ = None
        self.fitted_ = False


def simple_feature_frame(array: np.ndarray, prefix: str) -> pd.DataFrame:
    arr = np.asarray(array, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or not bool(np.isfinite(arr).all()):
        raise M21RepresentationError("Representation output array must be finite 2-D")
    return pd.DataFrame({f"{prefix}_{j:02d}": arr[:, j] for j in range(arr.shape[1])})
