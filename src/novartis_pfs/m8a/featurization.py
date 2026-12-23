"""Leakage-safe M8A feature-representation transformations fitted on train only."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


class M8AFeatureError(RuntimeError):
    """Invalid feature representation or fold-local fitting contract."""


@dataclass
class TrainingNumericStandardizer:
    columns: tuple[str, ...]
    medians_: np.ndarray
    means_: np.ndarray
    stds_: np.ndarray

    @classmethod
    def fit(cls, frame: pd.DataFrame, columns: Sequence[str]) -> "TrainingNumericStandardizer":
        cols = tuple(str(c) for c in columns)
        if not cols or len(set(cols)) != len(cols):
            raise M8AFeatureError("Selected raw columns must be non-empty and unique")
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise M8AFeatureError(f"Selected raw columns missing from frame: {missing}")
        arr = frame.loc[:, list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if arr.shape[0] == 0:
            raise M8AFeatureError("Cannot fit standardizer on empty training frame")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            medians = np.nanmedian(arr, axis=0)
        if not bool(np.isfinite(medians).all()):
            raise M8AFeatureError("A selected column has no finite training values for median imputation")
        filled = np.where(np.isnan(arr), medians[None, :], arr)
        means = np.mean(filled, axis=0)
        stds = np.std(filled, axis=0)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        return cls(columns=cols, medians_=medians, means_=means, stds_=safe_stds)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        arr = frame.loc[:, list(self.columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        filled = np.where(np.isnan(arr), self.medians_[None, :], arr)
        out = ((filled - self.means_[None, :]) / self.stds_[None, :]).astype(np.float32)
        if not bool(np.isfinite(out).all()):
            raise M8AFeatureError("Non-finite values after training-only standardization")
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "transform": "training_only_median_impute_and_standardize",
            "columns": list(self.columns),
            "median": self.medians_.astype(float).tolist(),
            "mean": self.means_.astype(float).tolist(),
            "std_used": self.stds_.astype(float).tolist(),
            "fitted_on_training_only": True,
        }


@dataclass
class TrainingPCA:
    n_components: int
    input_feature_count: int
    output_feature_count: int
    mean_: np.ndarray
    components_: np.ndarray
    explained_variance_: np.ndarray
    explained_variance_ratio_: np.ndarray

    @classmethod
    def fit(cls, matrix: np.ndarray, n_components: int) -> "TrainingPCA":
        arr = np.asarray(matrix, dtype=float)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
            raise M8AFeatureError("PCA requires a non-trivial two-dimensional training matrix")
        if not bool(np.isfinite(arr).all()):
            raise M8AFeatureError("PCA training matrix contains non-finite values")
        k = int(n_components)
        max_k = min(arr.shape[0] - 1, arr.shape[1])
        if k < 1 or k > max_k:
            raise M8AFeatureError(f"Invalid PCA n_components={k}; maximum is {max_k}")
        mean = np.mean(arr, axis=0)
        centered = arr - mean[None, :]
        # Deterministic full SVD based on numpy.linalg.svd on centered train matrix.
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        components = vt[:k].copy()
        # Canonicalize component signs: largest absolute loading positive.
        for row in range(k):
            idx = int(np.argmax(np.abs(components[row])))
            if components[row, idx] < 0.0:
                components[row] *= -1.0
        variance = (singular_values[:k] ** 2) / float(arr.shape[0] - 1)
        total_variance = float(np.sum(singular_values ** 2) / float(arr.shape[0] - 1))
        ratio = variance / total_variance if total_variance > 0 else np.zeros(k)
        return cls(
            n_components=k,
            input_feature_count=int(arr.shape[1]),
            output_feature_count=k,
            mean_=mean,
            components_=components,
            explained_variance_=variance,
            explained_variance_ratio_=ratio,
        )

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.input_feature_count:
            raise M8AFeatureError(
                f"PCA transform dimension mismatch: expected {self.input_feature_count} columns, got {arr.shape}"
            )
        if not bool(np.isfinite(arr).all()):
            raise M8AFeatureError("PCA transform received non-finite values")
        out = ((arr - self.mean_[None, :]) @ self.components_.T).astype(np.float32)
        if not bool(np.isfinite(out).all()):
            raise M8AFeatureError("PCA transform produced non-finite values")
        return out

    def metadata(self) -> dict[str, Any]:
        return {
            "transform": "training_only_centered_svd_pca",
            "n_components": self.n_components,
            "input_feature_count": self.input_feature_count,
            "output_feature_count": self.output_feature_count,
            "canonical_sign_convention": "largest_absolute_loading_positive_per_component",
            "fitted_on_training_only": True,
            "explained_variance": self.explained_variance_.astype(float).tolist(),
            "explained_variance_ratio": self.explained_variance_ratio_.astype(float).tolist(),
            "explained_variance_ratio_sum": float(np.sum(self.explained_variance_ratio_)),
        }


def validate_feature_representation_config(rep: Mapping[str, Any]) -> dict[str, Any]:
    kind = str(rep.get("kind"))
    if kind not in {
        "m5_encoded",
        "selected_raw_numeric_standardized",
        "training_pca",
    }:
        raise M8AFeatureError(f"Unsupported feature representation kind: {kind}")
    return dict(rep)
