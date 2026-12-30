"""Fold-local preprocessing for M32B CatBoost numeric/categorical and public kernels.

Pure NumPy/pandas only so the same module can be imported in the isolated M8B
CatBoost worker and the main environment without lifelines/sklearn/xgboost.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtri

MISSING_CATEGORY = "__MISSING__"


class M32BPreprocessingError(RuntimeError):
    """Invalid M32B preprocessing state or input."""


def category_strings(values: np.ndarray) -> np.ndarray:
    """Deterministic documented-category string conversion for numeric-coded attachment fields."""
    arr = np.asarray(values)
    out = np.empty(len(arr), dtype=object)
    for i, v in enumerate(arr):
        try:
            f = float(v)
        except (TypeError, ValueError):
            out[i] = MISSING_CATEGORY if str(v).strip() == "" else str(v)
            continue
        if not np.isfinite(f):
            out[i] = MISSING_CATEGORY
        elif float(f).is_integer():
            out[i] = str(int(f))
        else:
            out[i] = f"{f:.12g}"
    return out


class MatchedTabularPreprocessor:
    """Matched numeric versus native-categorical preprocessing, fit on training rows only."""

    def __init__(self, columns: Sequence[str], nominal_columns: Sequence[str]) -> None:
        self.columns = [str(c) for c in columns]
        self.nominal_columns = [str(c) for c in nominal_columns if str(c) in set(self.columns)]
        self.numeric_columns = [c for c in self.columns if c not in set(self.nominal_columns)]
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.category_vocab: dict[str, list[str]] = {}
        self.fitted = False

    @staticmethod
    def _sha_json(obj: Any) -> str:
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def fit(self, raw_train: np.ndarray) -> "MatchedTabularPreprocessor":
        arr = np.asarray(raw_train, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(self.columns) or arr.shape[0] == 0:
            raise M32BPreprocessingError(f"Invalid training matrix shape {arr.shape}; expected width {len(self.columns)}")
        if bool(np.isinf(arr).any()):
            raise M32BPreprocessingError("Infinite values in training matrix")
        for j, c in enumerate(self.columns):
            vals = arr[:, j].astype(float)
            if c in self.nominal_columns:
                strings = category_strings(vals)
                self.category_vocab[c] = sorted(set(str(v) for v in strings))
                # kept numeric median as unused placeholder for uniform describe
                finite = vals[np.isfinite(vals)]
                self.medians[c] = float(np.median(finite)) if len(finite) else 0.0
                self.means[c] = 0.0
                self.stds[c] = 1.0
            else:
                finite = vals[np.isfinite(vals)]
                med = float(np.median(finite)) if len(finite) else 0.0
                filled = np.where(np.isfinite(vals), vals, med)
                mean = float(np.mean(filled))
                sd = float(np.std(filled, ddof=0))
                if not np.isfinite(mean) or not np.isfinite(sd):
                    raise M32BPreprocessingError(f"Non-finite numeric training statistics for {c}")
                self.medians[c] = med
                self.means[c] = mean
                self.stds[c] = sd if sd >= 1e-8 else 1.0
        self.fitted = True
        return self

    def _numeric_columns_transform(self, raw: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for j, c in enumerate(self.columns):
            if c in self.nominal_columns:
                continue
            vals = raw[:, j].astype(float)
            filled = np.where(np.isfinite(vals), vals, self.medians[c])
            out[c] = (filled - self.means[c]) / self.stds[c]
        return out

    def transform_numeric_control(self, raw: np.ndarray) -> pd.DataFrame:
        if not self.fitted:
            raise M32BPreprocessingError("Preprocessor not fitted")
        arr = np.asarray(raw, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(self.columns) or bool(np.isinf(arr).any()):
            raise M32BPreprocessingError("Invalid numeric control transform input")
        data: dict[str, np.ndarray] = self._numeric_columns_transform(arr)
        for j, c in enumerate(self.columns):
            if c not in self.nominal_columns:
                continue
            strings = category_strings(arr[:, j])
            vocab = set(self.category_vocab[c])
            for cat in self.category_vocab[c]:
                data[f"onehot__{c}__{cat}"] = (strings == cat).astype(float)
        return pd.DataFrame(data).reset_index(drop=True)

    def transform_native_categorical(self, raw: np.ndarray) -> tuple[pd.DataFrame, list[str]]:
        if not self.fitted:
            raise M32BPreprocessingError("Preprocessor not fitted")
        arr = np.asarray(raw, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != len(self.columns) or bool(np.isinf(arr).any()):
            raise M32BPreprocessingError("Invalid categorical transform input")
        data: dict[str, Any] = {}
        numeric = self._numeric_columns_transform(arr)
        for j, c in enumerate(self.columns):
            if c in self.nominal_columns:
                data[c] = category_strings(arr[:, j]).astype(str)
            else:
                data[c] = numeric[c]
        frame = pd.DataFrame(data).reset_index(drop=True)
        # Ensure categorical columns are explicit strings; preserve column order.
        for c in self.nominal_columns:
            frame[c] = frame[c].astype(str)
        return frame, list(self.nominal_columns)

    def describe(self) -> dict[str, Any]:
        body = {
            "columns": self.columns,
            "nominal_columns": self.nominal_columns,
            "numeric_columns": self.numeric_columns,
            "medians": self.medians,
            "means": self.means,
            "stds": self.stds,
            "category_vocab": self.category_vocab,
            "category_cardinalities": {c: len(v) for c, v in self.category_vocab.items()},
        }
        body["fingerprint"] = self._sha_json(body)
        return body


class KernelPreprocessor:
    """Public-style / M16-style rank-Gaussian fold-local preprocessing for F4 kernels."""

    def __init__(self, style: str = "public", clip: float | None = 4.0, eps: float | None = None,
                 distinct_min: int = 10, mode: str = "midrank_public") -> None:
        if style not in ("public", "m16"):
            raise M32BPreprocessingError(f"Unknown preprocessing style: {style}")
        self.style = style
        self.clip = clip
        self.eps = eps if eps is not None else (1e-3 if style == "public" else 1e-6)
        self.distinct_min = int(distinct_min)
        self.mode = mode if style == "public" else "midrank_m16"
        self.columns: list[str] = []
        self.medians: np.ndarray | None = None
        self.reference_sorted: dict[int, np.ndarray] = {}
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.fitted = False

    def _raw(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if list(X.columns) != self.columns and self.columns:
                raise M32BPreprocessingError("Kernel preprocessing column mismatch")
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or len(arr) == 0 or arr.shape[1] != len(self.columns):
            raise M32BPreprocessingError(f"Invalid kernel preprocessing shape {arr.shape}")
        if bool(np.isinf(arr).any()):
            raise M32BPreprocessingError("Infinite value in kernel preprocessing input")
        return arr

    def _rank_transform(self, filled: np.ndarray) -> np.ndarray:
        out = filled.copy()
        for j in range(filled.shape[1]):
            if j not in self.reference_sorted:
                continue
            ref = self.reference_sorted[j]
            vals = filled[:, j]
            left = np.searchsorted(ref, vals, side="left").astype(float)
            right = np.searchsorted(ref, vals, side="right").astype(float)
            if self.mode == "midrank_public":
                r = 0.5 * (left + right)
                probs = (r + 0.5) / (float(len(ref)) + 1.0)
            else:
                probs = (left + 0.5 * (right - left)) / float(len(ref))
            clipped = np.clip(probs, self.eps, 1.0 - self.eps)
            out[:, j] = ndtri(clipped)
        return out

    def fit(self, X: pd.DataFrame | np.ndarray) -> "KernelPreprocessor":
        if isinstance(X, pd.DataFrame):
            self.columns = [str(c) for c in X.columns]
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            self.columns = [f"f{j}" for j in range(arr.shape[1])]
        if arr.ndim != 2 or len(arr) == 0 or bool(np.isinf(arr).any()):
            raise M32BPreprocessingError("Invalid kernel preprocessing fit input")
        meds = []
        for j in range(arr.shape[1]):
            finite = arr[:, j][np.isfinite(arr[:, j])]
            meds.append(float(np.median(finite)) if len(finite) else 0.0)
        self.medians = np.asarray(meds, dtype=float)
        filled = np.where(np.isfinite(arr), arr, self.medians[None, :])
        self.reference_sorted = {}
        for j in range(filled.shape[1]):
            uniq = np.unique(filled[:, j])
            if len(uniq) > self.distinct_min:
                self.reference_sorted[j] = np.sort(filled[:, j].copy())
        transformed = self._rank_transform(filled)
        self.mu = np.mean(transformed, axis=0)
        sd = np.std(transformed, axis=0, ddof=0)
        if self.style == "public":
            # Reproduce public Prep(sdmin=0): near-constant columns become 0.
            self.sd = np.where(sd < 1e-6, np.inf, sd)
        else:
            self.sd = np.where(sd < 1e-8, 1.0, sd)
        self.fitted = True
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise M32BPreprocessingError("Kernel preprocessor not fitted")
        arr = self._raw(X)
        filled = np.where(np.isfinite(arr), arr, self.medians[None, :])
        transformed = self._rank_transform(filled)
        scaled = (transformed - self.mu[None, :]) / self.sd[None, :]
        if self.clip is not None:
            scaled = np.clip(scaled, -float(self.clip), float(self.clip))
        if not bool(np.isfinite(scaled).all()):
            raise M32BPreprocessingError("Non-finite kernel-preprocessed values")
        return scaled.astype(float)

    def describe(self) -> dict[str, Any]:
        body = {
            "style": self.style,
            "eps": float(self.eps),
            "clip": self.clip,
            "distinct_min": self.distinct_min,
            "rank_mode": self.mode,
            "n_columns": len(self.columns),
            "n_rank_gaussian_columns": len(self.reference_sorted),
            "fit_rows": None,
            "medians_sha256": hashlib.sha256(np.ascontiguousarray(self.medians, dtype="<f8").tobytes()).hexdigest() if self.medians is not None else None,
        }
        return body
