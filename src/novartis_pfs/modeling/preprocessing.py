"""Fold-local clinical preprocessing with train-only imputation/encoding/scaling."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.modeling.types import FoldPartition
from novartis_pfs.validation.isolation import (
    FoldIsolationGuard,
    FoldSafeTransformer,
    LeakageError,
    assert_no_forbidden_feature_columns,
)

PREPROCESSING_VERSION = "m4-preprocessing-v1"


class PreprocessingError(ValueError):
    """Invalid preprocessing input or transform contract violation."""


def _normalize_categorical(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    missing = obj.isna()
    text = obj.where(~missing, "").astype(str).str.strip()
    return text.mask(text.eq(""), pd.NA)


@dataclass(frozen=True)
class PreprocessingConfig:
    min_raw_support: int = 5
    min_encoded_support: int = 5
    constant_tolerance: float = 1e-12
    scale: bool = True
    version: str = PREPROCESSING_VERSION

    def __post_init__(self) -> None:
        if self.min_raw_support < 1 or self.min_encoded_support < 1:
            raise PreprocessingError("Support thresholds must be >= 1")
        if self.constant_tolerance <= 0:
            raise PreprocessingError("constant_tolerance must be > 0")


class ClinicalPreprocessor:
    """Train-only median/mode-free imputation, categorical encoding and scaling.

    Numeric missing values are imputed with the fold-local training median plus a
    training-observed missing indicator; categorical levels are one-hot encoded with
    the lexicographically first training level as reference and an explicit missing
    indicator when training has missing values. Unseen/missing transform categories
    map deterministically to the missing indicator (or reference when no training
    missing indicator exists). Constant, low-support and duplicate encoded columns
    are filtered using training data only, and retained numeric columns are scaled
    with training mean/std.
    """

    def __init__(
        self,
        feature_kinds: Mapping[str, str],
        feature_order: Sequence[str],
        *,
        config: PreprocessingConfig | None = None,
    ) -> None:
        order = [str(name) for name in feature_order]
        if not order or len(set(order)) != len(order):
            raise PreprocessingError("feature_order must be non-empty and unique")
        if set(order) != set(feature_kinds):
            raise PreprocessingError("feature_kinds must match feature_order")
        invalid = {str(kind) for kind in feature_kinds.values()} - {"numeric", "categorical"}
        if invalid:
            raise PreprocessingError(f"Unsupported feature kinds: {sorted(invalid)}")
        assert_no_forbidden_feature_columns(order)
        self.feature_order = tuple(order)
        self.feature_kinds = {name: str(feature_kinds[name]) for name in order}
        self.config = config or PreprocessingConfig()
        self._fitted = False
        self._reset_state()

    def _reset_state(self) -> None:
        self._numeric_medians: dict[str, float] = {}
        self._categorical_levels: dict[str, list[str]] = {}
        self._dummy_level_by_col: dict[str, tuple[str, str]] = {}
        self._missing_indicator_by_feature: dict[str, str | None] = {}
        self._output_columns: list[str] = []
        self._means: pd.Series = pd.Series(dtype=float)
        self._scales: pd.Series = pd.Series(dtype=float)
        self._raw_dropped: dict[str, str] = {}
        self._encoded_dropped: dict[str, str] = {}
        self._encoded_kind: dict[str, str] = {}
        self._encoded_feature_order: list[str] = []

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def encoded_feature_names(self) -> tuple[str, ...]:
        return tuple(self._output_columns)

    def _validate_frame(self, frame: pd.DataFrame, role: str) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise PreprocessingError(f"{role} X must be a pandas DataFrame")
        columns = [str(column) for column in frame.columns]
        if len(set(columns)) != len(columns):
            raise PreprocessingError(f"{role} X contains duplicate columns")
        assert_no_forbidden_feature_columns(columns)
        expected = set(self.feature_order)
        actual = set(columns)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            raise PreprocessingError(
                f"{role} X feature columns mismatch: missing={len(missing)}, unexpected={len(extra)}"
            )
        if len(frame) == 0:
            raise PreprocessingError(f"{role} X must be non-empty")
        return frame.loc[:, list(self.feature_order)].copy(deep=True)

    def fit(self, X_train: pd.DataFrame) -> "ClinicalPreprocessor":
        if self._fitted:
            raise PreprocessingError("ClinicalPreprocessor is already fitted; use a fresh instance")
        frame = self._validate_frame(X_train, "training")
        self._reset_state()
        n_train = len(frame)
        candidates: dict[str, pd.Series] = {}
        candidate_kinds: dict[str, str] = {}
        raw_output_order: dict[str, list[str]] = {}

        for name in self.feature_order:
            kind = self.feature_kinds[name]
            series = frame[name]
            output_cols_for_raw: list[str] = []
            if kind == "numeric":
                obj = series.astype(object)
                nonmissing_mask = obj.notna() & obj.astype(str).str.strip().ne("")
                text = obj.where(nonmissing_mask, "").astype(str).str.strip()
                parsed = pd.to_numeric(text.where(nonmissing_mask, None), errors="coerce")
                if bool((nonmissing_mask & parsed.isna()).any()):
                    raise PreprocessingError(f"Numeric feature {name} contains non-numeric values")
                parsed = parsed.astype(float)
                if bool((~np.isfinite(parsed) & nonmissing_mask).any()):
                    raise PreprocessingError(f"Numeric feature {name} contains non-finite values")
                n_nonmissing = int(nonmissing_mask.sum())
                n_unique = int(parsed[nonmissing_mask].nunique())
                if n_nonmissing < self.config.min_raw_support:
                    self._raw_dropped[name] = (
                        f"raw_support_below_{self.config.min_raw_support} (n={n_nonmissing})"
                    )
                    continue
                if n_unique < 2:
                    self._raw_dropped[name] = "constant_or_single_value_in_training"
                    continue
                median = float(parsed[nonmissing_mask].median())
                self._numeric_medians[name] = median
                n_missing = int((~nonmissing_mask).sum())
                imputed = parsed.fillna(median).astype(float)
                candidates[name] = imputed.reset_index(drop=True)
                candidate_kinds[name] = "numeric"
                output_cols_for_raw.append(name)
                missing_col = None
                if n_missing > 0:
                    missing_col = f"{name}__missing"
                    candidates[missing_col] = (
                        (~nonmissing_mask).astype(float).reset_index(drop=True)
                    )
                    candidate_kinds[missing_col] = "indicator"
                    output_cols_for_raw.append(missing_col)
                self._missing_indicator_by_feature[name] = missing_col
                raw_output_order[name] = output_cols_for_raw
            else:
                values = _normalize_categorical(series)
                nonmissing = values.dropna()
                n_nonmissing = int(len(nonmissing))
                levels = sorted(str(value) for value in nonmissing.unique())
                if n_nonmissing < self.config.min_raw_support:
                    self._raw_dropped[name] = (
                        f"raw_support_below_{self.config.min_raw_support} (n={n_nonmissing})"
                    )
                    continue
                if len(levels) < 2:
                    self._raw_dropped[name] = "constant_or_single_category_in_training"
                    continue
                self._categorical_levels[name] = levels
                n_missing = int(values.isna().sum())
                # Sorted first level is the deterministic reference.
                for level in levels[1:]:
                    dummy_name = f"{name}__cat_{level}"
                    candidates[dummy_name] = (
                        values.eq(level).fillna(False).astype(float).reset_index(drop=True)
                    )
                    candidate_kinds[dummy_name] = "dummy"
                    self._dummy_level_by_col[dummy_name] = (name, level)
                    output_cols_for_raw.append(dummy_name)
                missing_col = None
                if n_missing > 0:
                    missing_col = f"{name}__missing"
                    candidates[missing_col] = (
                        values.isna().astype(float).reset_index(drop=True)
                    )
                    candidate_kinds[missing_col] = "indicator"
                    output_cols_for_raw.append(missing_col)
                self._missing_indicator_by_feature[name] = missing_col
                raw_output_order[name] = output_cols_for_raw

        if not candidates:
            raise PreprocessingError("No encodable features remain after training support filtering")

        # Deterministic encoded-column filtering using only training values.
        encoded_frame = pd.DataFrame(
            {col: candidates[col] for col in self._ordered_candidate_columns(raw_output_order)}
        )
        kept: dict[str, np.ndarray] = {}
        seen_value_keys: set[bytes] = set()
        for col in encoded_frame.columns:
            values = encoded_frame[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise PreprocessingError(f"Encoded column {col} contains non-finite values")
            if np.unique(values).size < 2 or float(np.std(values)) <= self.config.constant_tolerance:
                self._encoded_dropped[col] = "constant_or_zero_variance_in_training"
                continue
            if candidate_kinds[col] in {"dummy", "indicator"} and float(values.sum()) < self.config.min_encoded_support:
                self._encoded_dropped[col] = (
                    f"low_encoded_support_below_{self.config.min_encoded_support}"
                )
                continue
            key = values.astype(np.float64).tobytes()
            if key in seen_value_keys:
                self._encoded_dropped[col] = "duplicate_encoded_column_in_training"
                continue
            seen_value_keys.add(key)
            kept[col] = values
        if not kept:
            raise PreprocessingError("No encoded columns remain after constant/low-support filtering")

        kept_names = list(kept.keys())
        matrix = pd.DataFrame({col: kept[col] for col in kept_names})
        # Remove exact linear dependencies if any remain after duplicate/variance filtering.
        # Process in deterministic encoded-column order and retain earlier names; never use validation data.
        rank_kept = self._linearly_independent_columns(matrix)
        for col in kept_names:
            if col not in rank_kept:
                self._encoded_dropped[col] = "linearly_dependent_in_training"
        kept_names = rank_kept
        matrix = matrix.loc[:, kept_names]

        self._output_columns = kept_names
        self._encoded_kind = {name: candidate_kinds[name] for name in kept_names}
        # Recompute per-feature output ordering after filtering.
        kept_set = set(kept_names)
        self._encoded_feature_order = [
            col
            for raw in self.feature_order
            for col in raw_output_order.get(raw, [])
            if col in kept_set
        ]
        if self._encoded_feature_order != self._output_columns:
            # Preserve final fitted column order consistently.
            self._output_columns = self._encoded_feature_order
            matrix = matrix.loc[:, self._output_columns]
        self._means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=0)
        if bool((stds <= self.config.constant_tolerance).any()):
            raise PreprocessingError("Scaling encountered zero-variance columns")
        self._scales = stds
        self._fitted = True
        return self

    @staticmethod
    def _ordered_candidate_columns(
        raw_output_order: Mapping[str, list[str]]
    ) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for columns in raw_output_order.values():
            for col in columns:
                if col not in seen:
                    ordered.append(col)
                    seen.add(col)
        return ordered

    def _linearly_independent_columns(self, matrix: pd.DataFrame) -> list[str]:
        """Greedy deterministic Gram-Schmidt column selection on training matrix."""

        columns = list(matrix.columns)
        data = matrix.to_numpy(dtype=float)
        if data.shape[1] <= 1:
            return columns
        # Fast path: full column rank.
        rank = int(np.linalg.matrix_rank(data))
        if rank == data.shape[1]:
            return columns
        selected: list[str] = []
        basis: list[np.ndarray] = []
        tol = 1e-10
        for idx, col in enumerate(columns):
            vector = data[:, idx].astype(float).copy()
            for base in basis:
                vector -= np.dot(vector, base) * base
            norm = float(np.linalg.norm(vector))
            if norm > tol:
                basis.append(vector / norm)
                selected.append(col)
            if len(selected) == rank:
                break
        return selected

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise PreprocessingError("ClinicalPreprocessor must be fitted before transform")
        frame = self._validate_frame(X, "transform")
        if len(frame) == 0:
            return pd.DataFrame(columns=self._output_columns, dtype=float)
        n = len(frame)
        encoded: dict[str, np.ndarray] = {}
        for name in self.feature_order:
            kind = self.feature_kinds[name]
            if name in self._raw_dropped:
                continue
            series = frame[name]
            if kind == "numeric":
                obj = series.astype(object)
                nonmissing = obj.notna() & obj.astype(str).str.strip().ne("")
                text = obj.where(nonmissing, "").astype(str).str.strip()
                parsed = pd.to_numeric(text.where(nonmissing, None), errors="coerce")
                if bool((nonmissing & parsed.isna()).any()):
                    raise PreprocessingError(f"Numeric feature {name} contains non-numeric values")
                parsed = parsed.astype(float)
                if bool((~np.isfinite(parsed) & nonmissing).any()):
                    raise PreprocessingError(f"Numeric feature {name} contains non-finite values")
                if name in self._numeric_medians:
                    values = parsed.where(nonmissing, self._numeric_medians[name]).astype(float)
                    encoded[name] = values.to_numpy()
                    missing_col = self._missing_indicator_by_feature.get(name)
                    if missing_col and missing_col in self._output_columns:
                        encoded[missing_col] = (~nonmissing).astype(float).to_numpy()
            else:
                if name not in self._categorical_levels:
                    continue
                values = _normalize_categorical(series)
                levels = self._categorical_levels[name]
                missing = values.isna().to_numpy()
                str_values = values.astype(str).to_numpy()
                known_mask = (~missing) & np.isin(str_values, levels)
                for dummy_col, (raw_name, level) in self._dummy_level_by_col.items():
                    if raw_name != name or dummy_col not in self._output_columns:
                        continue
                    encoded[dummy_col] = ((str_values == level) & ~missing).astype(float)
                missing_col = self._missing_indicator_by_feature.get(name)
                if missing_col and missing_col in self._output_columns:
                    # Missing and unseen categories both map deterministically to the
                    # missing indicator; dummies stay zero (reference when no indicator).
                    encoded[missing_col] = (~known_mask).astype(float)
        if set(encoded) != set(self._output_columns):
            missing_cols = sorted(set(self._output_columns) - set(encoded))
            raise PreprocessingError(
                f"Transform could not reconstruct {len(missing_cols)} fitted encoded columns"
            )
        matrix = pd.DataFrame({col: encoded[col] for col in self._output_columns})
        if len(matrix) != n:
            raise PreprocessingError("Transform output row count mismatch")
        scaled = (matrix - self._means) / self._scales
        if not bool(np.isfinite(scaled.to_numpy(dtype=float)).all()):
            raise PreprocessingError("Preprocessing produced non-finite transformed values")
        return scaled.reset_index(drop=True)

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)

    def describe(self) -> dict[str, Any]:
        if not self._fitted:
            raise PreprocessingError("Cannot describe an unfitted preprocessor")
        names = list(self._output_columns)
        return {
            "preprocessing_version": self.config.version,
            "raw_feature_count": len(self.feature_order),
            "encoded_feature_count": len(names),
            "encoded_feature_names": names,
            "encoded_feature_names_sha256": hashlib.sha256(
                ("\n".join(names) + "\n").encode("utf-8")
            ).hexdigest(),
            "raw_features_dropped": dict(sorted(self._raw_dropped.items())),
            "encoded_columns_dropped": dict(sorted(self._encoded_dropped.items())),
            "missing_indicator_by_raw_feature": {
                key: value
                for key, value in sorted(self._missing_indicator_by_feature.items())
                if value is not None and value in names
            },
            "numeric_median_imputed_raw_features": sorted(self._numeric_medians),
            "categorical_raw_features_encoded": sorted(self._categorical_levels),
            "scaling": "training mean/std (ddof=0)",
            "fit_uses_validation_or_test": False,
            "contains_patient_ids_or_targets": False,
        }


class GuardedClinicalPreprocessor:
    """Fold-isolated wrapper using FoldIsolationGuard and FoldSafeTransformer."""

    def __init__(
        self,
        preprocessor: ClinicalPreprocessor,
        guard: FoldIsolationGuard,
        *,
        id_column: str = "USUBJID",
    ) -> None:
        self._preprocessor = preprocessor
        self._guard = guard
        self._id_column = id_column
        self._transformer = FoldSafeTransformer(
            feature_columns=preprocessor.feature_order,
            fit_fn=lambda features: preprocessor.fit(features),
            transform_fn=lambda state, features: state.transform(features),
            guard=guard,
            id_column=id_column,
            fit_uses_target=False,
        )

    @property
    def fitted(self) -> bool:
        return self._transformer.fitted

    def fit(self, train_partition: FoldPartition) -> "GuardedClinicalPreprocessor":
        if not isinstance(train_partition, FoldPartition):
            raise PreprocessingError("GuardedClinicalPreprocessor.fit requires a FoldPartition")
        if train_partition.role != "train":
            raise LeakageError("GuardedClinicalPreprocessor.fit received non-training partition")
        if len(train_partition.X) != len(train_partition.alignment):
            raise PreprocessingError("Training X/alignment length mismatch")
        restricted = train_partition.X.copy(deep=True)
        restricted.insert(0, self._id_column, list(train_partition.alignment.patient_ids))
        try:
            self._transformer.fit(restricted)
        except LeakageError:
            raise
        if not self._preprocessor.fitted:
            raise PreprocessingError("Underlying preprocessor was not fitted")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise LeakageError("GuardedClinicalPreprocessor must be fitted before transform")
        return self._transformer.transform(X)

    def describe(self) -> dict[str, Any]:
        return self._preprocessor.describe()
