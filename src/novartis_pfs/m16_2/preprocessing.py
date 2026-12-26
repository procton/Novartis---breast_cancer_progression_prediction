"""Fold-local standard and rank-Gaussian preprocessing policies for M16.2."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import ndtri

from novartis_pfs.m14b.k03 import build_clean_preprocessor
from novartis_pfs.m16_2.config import (
    DISTINCT_CONTINUOUS_MIN,
    RANK_GAUSSIAN_EPS,
    canonical_json,
    compact_canonical_json,
)


class PreprocessingError(RuntimeError):
    """Invalid M16.2 preprocessing input or state."""


class StandardPolicyPreprocessor:
    policy = "standard"

    def __init__(self, feature_columns: Sequence[str], feature_blocks: Mapping[str, str]) -> None:
        self.feature_columns = list(feature_columns)
        self.base = build_clean_preprocessor(
            self.feature_columns, feature_blocks=feature_blocks, extra_aux_feature=False
        )
        self._fitted = False

    def fit(self, raw_train: pd.DataFrame) -> "StandardPolicyPreprocessor":
        if isinstance(raw_train, pd.DataFrame) and list(raw_train.columns) != self.feature_columns:
            raise PreprocessingError("Training raw columns mismatch")
        self.base.fit(raw_train)
        self._fitted = True
        return self

    def transform(self, raw: pd.DataFrame, *, ablate_s03: bool = False) -> pd.DataFrame:
        if not self._fitted:
            raise PreprocessingError("Preprocessor not fitted")
        X = self.base.transform(raw)
        if ablate_s03:
            X = self.base.ablate_acquisition_inputs(X)
        if not bool(np.isfinite(X.to_numpy(dtype=float)).all()):
            raise PreprocessingError("Non-finite standard-encoded values")
        return X.reset_index(drop=True)

    def describe(self) -> dict[str, Any]:
        d = self.base.describe()
        d["m16_2_policy"] = self.policy
        return d

    def state_fingerprint(self) -> str:
        payload = {
            "policy": self.policy,
            "describe": self.describe(),
            "encoded_feature_names": list(self.base.encoded_feature_names),
        }
        return hashlib.sha256(compact_canonical_json(payload).encode("utf-8")).hexdigest()


class RankGaussianPolicyPreprocessor:
    policy = "rank_gaussian"

    def __init__(self, feature_columns: Sequence[str], feature_blocks: Mapping[str, str]) -> None:
        self.feature_columns = list(feature_columns)
        self.base = build_clean_preprocessor(
            self.feature_columns, feature_blocks=feature_blocks, extra_aux_feature=False
        )
        self._fitted = False
        self.continuous_columns: list[str] = []
        self.reference_values: dict[str, np.ndarray] = {}
        self.post_means: dict[str, float] = {}
        self.post_stds: dict[str, float] = {}
        self.reference_quantiles: dict[str, list[float]] = {}

    @staticmethod
    def _empirical_midrank(values: np.ndarray, reference_sorted: np.ndarray) -> np.ndarray:
        n_ref = len(reference_sorted)
        if n_ref <= 0:
            raise PreprocessingError("Empty rank-Gaussian training reference")
        left = np.searchsorted(reference_sorted, values, side="left")
        right = np.searchsorted(reference_sorted, values, side="right")
        n_equal = right - left
        probs = (left.astype(np.float64) + 0.5 * n_equal.astype(np.float64)) / float(n_ref)
        return np.clip(probs, RANK_GAUSSIAN_EPS, 1.0 - RANK_GAUSSIAN_EPS)

    def fit(self, raw_train: pd.DataFrame) -> "RankGaussianPolicyPreprocessor":
        if isinstance(raw_train, pd.DataFrame) and list(raw_train.columns) != self.feature_columns:
            raise PreprocessingError("Training raw columns mismatch")
        self.base.fit(raw_train)
        X_train = self.base.transform(raw_train).reset_index(drop=True)
        encoded_columns = list(X_train.columns)
        encoded_kind = getattr(self.base, "_encoded_kind", {})
        continuous: list[str] = []
        for col in encoded_columns:
            if str(encoded_kind.get(col, "")) != "numeric":
                continue
            vals = X_train[col].to_numpy(dtype=float)
            if not bool(np.isfinite(vals).all()):
                raise PreprocessingError(f"Non-finite training encoded values for {col}")
            if int(np.unique(vals).size) > DISTINCT_CONTINUOUS_MIN:
                continuous.append(str(col))
        # Deterministically transform training columns and store training-only references.
        out = X_train.copy(deep=True)
        self.continuous_columns = continuous
        self.reference_values = {}
        self.post_means = {}
        self.post_stds = {}
        self.reference_quantiles = {}
        for col in continuous:
            vals = X_train[col].to_numpy(dtype=float)
            ref = np.sort(vals.copy())
            self.reference_values[col] = ref
            probs = self._empirical_midrank(vals, ref)
            gaussian = ndtri(probs)
            mean = float(np.mean(gaussian))
            std = float(np.std(gaussian, ddof=0))
            if not np.isfinite(mean) or not np.isfinite(std):
                raise PreprocessingError(f"Non-finite rank-Gaussian scaling for {col}")
            if std < 1e-8:
                std = 1.0
            self.post_means[col] = mean
            self.post_stds[col] = std
            out[col] = (gaussian - mean) / std
            self.reference_quantiles[col] = [
                float(v) for v in np.quantile(ref, [0.0, 0.25, 0.5, 0.75, 1.0])
            ]
        self._fitted = True
        return self

    def transform(self, raw: pd.DataFrame, *, ablate_s03: bool = False) -> pd.DataFrame:
        if not self._fitted:
            raise PreprocessingError("Preprocessor not fitted")
        X = self.base.transform(raw)
        if ablate_s03:
            X = self.base.ablate_acquisition_inputs(X)
        X = X.reset_index(drop=True)
        if not self.continuous_columns:
            return X
        out = X.copy(deep=True)
        for col in self.continuous_columns:
            vals = X[col].to_numpy(dtype=float)
            if not bool(np.isfinite(vals).all()):
                raise PreprocessingError(f"Non-finite encoded values for {col}")
            ref = self.reference_values[col]
            probs = self._empirical_midrank(vals, ref)
            gaussian = ndtri(probs)
            out[col] = (gaussian - self.post_means[col]) / self.post_stds[col]
        return out

    def describe(self) -> dict[str, Any]:
        d = self.base.describe()
        d.update({
            "m16_2_policy": self.policy,
            "rank_gaussian_continuous_columns": list(self.continuous_columns),
            "rank_gaussian_continuous_column_count": len(self.continuous_columns),
            "rank_gaussian_min_distinct_training_values_exclusive": DISTINCT_CONTINUOUS_MIN,
            "rank_gaussian_probability_floor": RANK_GAUSSIAN_EPS,
            "rank_gaussian_probability_ceiling": 1.0 - RANK_GAUSSIAN_EPS,
            "rank_gaussian_reference_n_per_column": {
                c: int(len(self.reference_values[c])) for c in self.continuous_columns
            },
            "rank_gaussian_reference_quantiles": dict(self.reference_quantiles),
            "rank_gaussian_post_scale_means": dict(self.post_means),
            "rank_gaussian_post_scale_stds": dict(self.post_stds),
            "rank_gaussian_preserved_non_continuous_columns": [
                c for c in self.base.encoded_feature_names if c not in self.continuous_columns
            ],
            "rank_gaussian_validation_reference_forbidden": True,
        })
        return d

    def state_fingerprint(self) -> str:
        parts = [compact_canonical_json(self.describe())]
        for col in self.continuous_columns:
            parts.append(col)
            parts.append(hashlib.sha256(self.reference_values[col].tobytes()).hexdigest())
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def build_policy_preprocessor(
    policy: str,
    feature_columns: Sequence[str],
    feature_blocks: Mapping[str, str],
) -> StandardPolicyPreprocessor | RankGaussianPolicyPreprocessor:
    if policy == "standard":
        return StandardPolicyPreprocessor(feature_columns, feature_blocks)
    if policy == "rank_gaussian":
        return RankGaussianPolicyPreprocessor(feature_columns, feature_blocks)
    raise PreprocessingError(f"Unknown M16.2 preprocessing policy: {policy}")


def build_fold_encoded_matrices(
    *,
    policy: str,
    feature_columns: Sequence[str],
    feature_blocks: Mapping[str, str],
    train_raw: pd.DataFrame,
    raw_by_label: Mapping[str, pd.DataFrame],
    ablation_label: str = "S03_input_ablation",
) -> tuple[Any, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Fit a preprocessing policy on outer-training rows only and transform all labels.

    Returns (fitted_preprocessor, encoded_train, encoded_by_label). S03 input ablation
    is applied to the clean encoded validation matrix before optional rank-Gaussian
    post-transform only for the S03 label.
    """

    pre = build_policy_preprocessor(policy, feature_columns, feature_blocks)
    pre.fit(train_raw)
    X_train = pre.transform(train_raw)
    encoded: dict[str, pd.DataFrame] = {}
    for label, raw in raw_by_label.items():
        if list(raw.columns) != list(feature_columns):
            raise PreprocessingError(f"Raw columns mismatch for label {label}")
        ablate = label == ablation_label
        if ablate and policy == "rank_gaussian":
            # Apply accepted S03 encoded ablation to clean encoded values first, then rank transform
            # only continuous columns (ablation targets are categorical/unseen-level columns, so
            # both orders are equivalent; this preserves standard encoded ablation semantics).
            base_enc = pre.base.transform(raw)
            base_enc = pre.base.ablate_acquisition_inputs(base_enc).reset_index(drop=True)
            # Construct a temporary raw-equivalent transform by delegating rank logic on continuous cols.
            out = base_enc.copy(deep=True)
            for col in pre.continuous_columns:
                vals = base_enc[col].to_numpy(dtype=float)
                probs = pre._empirical_midrank(vals, pre.reference_values[col])
                gaussian = ndtri(probs)
                out[col] = (gaussian - pre.post_means[col]) / pre.post_stds[col]
            encoded[label] = out
        else:
            X = pre.transform(raw, ablate_s03=ablate)
            encoded[label] = X
    return pre, X_train, encoded
