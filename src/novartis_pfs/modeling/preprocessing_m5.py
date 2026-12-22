"""M5 versioned missingness policies and fold-local preprocessing.

Policies:
- m4_compatible: exact legacy M4 encoding (numeric/categorical missing indicators for
  all raw features, training median imputation, fold-local categorical encoding,
  constant/low-support/duplicate/linearly-dependent filtering, train mean/std scaling).
- clinical_value_focused: no generic longitudinal missingness indicators. Numeric
  missing indicators are created only for baseline clinical blocks (clinical_baseline,
  clinical_enhancements). Non-baseline numeric longitudinal/prior features are imputed
  with fold-local training medians only; categorical non-baseline missing/unseen values
  are represented by an explicit fold-local categorical level (documented separately
  from generic missingness indicators). No acquisition-derived aggregate columns.
- acquisition_aware: explicitly identified acquisition encoding. All raw missing
  indicators are created (M4-style) and additional aggregate acquisition columns
  (raw missing count/fraction and non-baseline missing count) are emitted and tagged
  acquisition-sensitive. This policy is never implicit and is recorded in every manifest.

All imputation, encoding, winsorization and scaling parameters are fitted on the
training partition only; validation/confirmation data never influence fit parameters.
"""

from __future__ import annotations

import hashlib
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

M5_PREPROCESSING_VERSION = "m5-preprocessing-v1"

POLICY_M4_COMPATIBLE = "m4_compatible"
POLICY_CLINICAL_VALUE = "clinical_value_focused"
POLICY_ACQUISITION_AWARE = "acquisition_aware"
M5_MISSINGNESS_POLICIES = (
    POLICY_M4_COMPATIBLE,
    POLICY_CLINICAL_VALUE,
    POLICY_ACQUISITION_AWARE,
)
BASELINE_BLOCKS = frozenset({"clinical_baseline", "clinical_enhancements"})

MISSINGNESS_POLICY_SPECS: dict[str, dict[str, Any]] = {
    POLICY_M4_COMPATIBLE: {
        "description": "Exact M4-compatible encoding unchanged for reproducibility of M4 B01/B02.",
        "numeric_missing_indicators": "all_raw_features_when_training_missing",
        "categorical_missing_representation": "M4-style __missing indicator created when training missing; unseen/missing map to indicator else reference.",
        "categorical_missing_level_columns": False,
        "derived_acquisition_columns": False,
        "winsorization": "not_allowed_for_exact_m4_compatibility",
        "restricted_space_rule": "Legacy reference only; no explicit acquisition raw features; exact M4 behavior.",
        "version": M5_PREPROCESSING_VERSION,
    },
    POLICY_CLINICAL_VALUE: {
        "description": "Clinical-value-focused encoding without generic longitudinal missingness indicators.",
        "numeric_missing_indicators": "baseline_blocks_only (clinical_baseline, clinical_enhancements)",
        "categorical_missing_representation": "Baseline categoricals use M4-style __missing indicator when training missing; non-baseline categoricals represent missing/unseen as a distinct fold-local categorical level __cat_MISSING_UNSEEN when developed in training.",
        "categorical_missing_level_columns": True,
        "derived_acquisition_columns": False,
        "winsorization": "configurable_fold_local_training_quantile_clipping",
        "restricted_space_rule": "No raw acquisition-sensitive features, no non-baseline generic missingness indicators, no derived acquisition aggregates.",
        "version": M5_PREPROCESSING_VERSION,
    },
    POLICY_ACQUISITION_AWARE: {
        "description": "Explicit acquisition-aware encoding, separately identified from clinical-value policy.",
        "numeric_missing_indicators": "all_raw_features_when_training_missing",
        "categorical_missing_representation": "M4-style __missing indicator created when training missing; unseen/missing map to indicator else reference.",
        "categorical_missing_level_columns": False,
        "derived_acquisition_columns": True,
        "derived_acquisition_column_names": [
            "acq_derived_raw_missing_count",
            "acq_derived_raw_missing_fraction",
            "acq_derived_nonbaseline_raw_missing_count",
        ],
        "winsorization": "configurable_fold_local_training_quantile_clipping",
        "restricted_space_rule": "Explicit policy; derived acquisition columns and missing indicators are tagged and reported separately for S03 input-ablation diagnostics.",
        "version": M5_PREPROCESSING_VERSION,
    },
}


class M5PreprocessingError(ValueError):
    """Invalid M5 preprocessing input, policy or contract violation."""


@dataclass(frozen=True)
class M5PreprocessingConfig:
    policy: str = POLICY_CLINICAL_VALUE
    min_raw_support: int = 5
    min_encoded_support: int = 5
    constant_tolerance: float = 1e-12
    scale: bool = True
    winsorize_quantiles: tuple[float, float] | None = None
    version: str = M5_PREPROCESSING_VERSION

    def __post_init__(self) -> None:
        if self.policy not in M5_MISSINGNESS_POLICIES:
            raise M5PreprocessingError(f"Unknown missingness policy: {self.policy}")
        if self.min_raw_support < 1 or self.min_encoded_support < 1:
            raise M5PreprocessingError("Support thresholds must be >= 1")
        if self.constant_tolerance <= 0:
            raise M5PreprocessingError("constant_tolerance must be > 0")
        if self.winsorize_quantiles is not None:
            if len(self.winsorize_quantiles) != 2:
                raise M5PreprocessingError("winsorize_quantiles must have two values")
            lo, hi = float(self.winsorize_quantiles[0]), float(self.winsorize_quantiles[1])
            if not (0.0 <= lo < hi <= 1.0):
                raise M5PreprocessingError("winsorize_quantiles must satisfy 0 <= low < high <= 1")
            if self.policy == POLICY_M4_COMPATIBLE:
                raise M5PreprocessingError(
                    "winsorization is not allowed under m4_compatible policy (must preserve exact M4 encoding)"
                )


def _normalize_categorical(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    missing = obj.isna()
    text = obj.where(~missing, "").astype(str).str.strip()
    return text.mask(text.eq(""), pd.NA)


def _numeric_missing_mask(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return (parsed float series with NaN for missing, boolean nonmissing mask)."""

    if pd.api.types.is_bool_dtype(series):
        raise M5PreprocessingError("Boolean raw numeric feature is not allowed")
    if pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_complex_dtype(series):
            raise M5PreprocessingError("Complex raw numeric feature is not allowed")
        # Fast path for already-numeric feature factory columns.
        parsed = series.astype(float)
        nonmissing = series.notna()
        return parsed, nonmissing
    obj = series.astype(object)
    missing = obj.isna()
    if bool(missing.all()):
        return pd.Series([np.nan] * len(series), index=series.index, dtype=float), pd.Series(
            [False] * len(series), index=series.index, dtype=bool
        )
    nonmissing_arr = np.array(
        [
            (not pd.isna(v)) and str(v).strip() != ""
            for v in obj.tolist()
        ],
        dtype=bool,
    )
    nonmissing = pd.Series(nonmissing_arr, index=series.index, dtype=bool)
    values = [
        str(v).strip() if keep else None
        for v, keep in zip(obj.tolist(), nonmissing_arr)
    ]
    parsed = pd.to_numeric(pd.Series(values, index=series.index, dtype=object), errors="coerce")
    parsed = parsed.astype(float)
    return parsed, nonmissing


class M5ClinicalPreprocessor:
    """Policy-aware train-only imputation, encoding, filtering and scaling."""

    def __init__(
        self,
        feature_kinds: Mapping[str, str],
        feature_order: Sequence[str],
        *,
        config: M5PreprocessingConfig | None = None,
        feature_blocks: Mapping[str, str] | None = None,
        acquisition_sensitive_raw_features: Sequence[str] = (),
        acquisition_restricted: bool = False,
        baseline_blocks: Sequence[str] = tuple(sorted(BASELINE_BLOCKS)),
    ) -> None:
        self.config = config or M5PreprocessingConfig()
        order = [str(name) for name in feature_order]
        if not order or len(set(order)) != len(order):
            raise M5PreprocessingError("feature_order must be non-empty and unique")
        if set(order) != set(feature_kinds):
            raise M5PreprocessingError("feature_kinds must match feature_order")
        invalid = {str(kind) for kind in feature_kinds.values()} - {"numeric", "categorical"}
        if invalid:
            raise M5PreprocessingError(f"Unsupported feature kinds: {sorted(invalid)}")
        assert_no_forbidden_feature_columns(order)
        self.feature_order = tuple(order)
        self.feature_kinds = {name: str(feature_kinds[name]) for name in order}
        self.feature_blocks = (
            {name: str(feature_blocks[name]) for name in order}
            if feature_blocks is not None
            else {name: "clinical_baseline" for name in order}
        )
        if set(self.feature_blocks) != set(order):
            raise M5PreprocessingError("feature_blocks must match feature_order")
        self.acquisition_restricted = bool(acquisition_restricted)
        self.baseline_blocks = frozenset(str(b) for b in baseline_blocks)
        self.acquisition_sensitive_raw_features = tuple(
            sorted(str(name) for name in acquisition_sensitive_raw_features)
        )
        unknown_acq = set(self.acquisition_sensitive_raw_features) - set(order)
        if unknown_acq:
            raise M5PreprocessingError(
                "acquisition_sensitive_raw_features references unknown features"
            )
        if self.acquisition_restricted and self.acquisition_sensitive_raw_features:
            raise M5PreprocessingError(
                "Acquisition-sensitive raw features cannot enter a restricted feature space under any policy"
            )
        if (
            self.config.policy == POLICY_CLINICAL_VALUE
            and self.acquisition_restricted
            and self.acquisition_sensitive_raw_features
        ):
            raise M5PreprocessingError("Restricted clinical-value space acquired raw proxy features")
        self._fitted = False
        self._reset_state()

    def _reset_state(self) -> None:
        self._numeric_medians: dict[str, float] = {}
        self._numeric_bounds: dict[str, tuple[float, float]] = {}
        self._categorical_levels: dict[str, list[str]] = {}
        self._dummy_level_by_col: dict[str, tuple[str, str]] = {}
        self._missing_indicator_by_feature: dict[str, str | None] = {}
        self._categorical_missing_level_by_feature: dict[str, str | None] = {}
        self._missing_indicator_allowed: dict[str, bool] = {}
        self._categorical_missing_level_allowed: dict[str, bool] = {}
        self._output_columns: list[str] = []
        self._means: pd.Series = pd.Series(dtype=float)
        self._scales: pd.Series = pd.Series(dtype=float)
        self._raw_dropped: dict[str, str] = {}
        self._encoded_dropped: dict[str, str] = {}
        self._encoded_kind: dict[str, str] = {}
        self._encoded_origin_raw: dict[str, str] = {}
        self._derived_acquisition_columns: list[str] = []
        self._encoded_acquisition_sensitive: dict[str, bool] = {}
        self._encoded_categorical_missing_level: dict[str, bool] = {}
        self._winsorized_raw_features: list[str] = []

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def encoded_feature_names(self) -> tuple[str, ...]:
        return tuple(self._output_columns)

    def _is_baseline_block(self, raw_name: str) -> bool:
        return self.feature_blocks.get(raw_name, "clinical_baseline") in self.baseline_blocks

    def _indicator_allowed(self, raw_name: str) -> bool:
        if self.config.policy == POLICY_M4_COMPATIBLE:
            return True
        if self.config.policy == POLICY_ACQUISITION_AWARE:
            return True
        # clinical_value_focused
        return self._is_baseline_block(raw_name)

    def _categorical_missing_indicator_allowed(self, raw_name: str) -> bool:
        # Under m4_compatible/acquisition_aware and baseline clinical_value use M4 __missing.
        # Under clinical_value non-baseline use explicit categorical missing/unseen level.
        if self.config.policy == POLICY_CLINICAL_VALUE:
            return self._is_baseline_block(raw_name)
        return True

    def _cat_missing_level_allowed(self, raw_name: str) -> bool:
        return (
            self.config.policy == POLICY_CLINICAL_VALUE
            and not self._is_baseline_block(raw_name)
        )

    def _validate_frame(self, frame: pd.DataFrame, role: str) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise M5PreprocessingError(f"{role} X must be a pandas DataFrame")
        columns = [str(column) for column in frame.columns]
        if len(set(columns)) != len(columns):
            raise M5PreprocessingError(f"{role} X contains duplicate columns")
        assert_no_forbidden_feature_columns(columns)
        expected = set(self.feature_order)
        actual = set(columns)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            raise M5PreprocessingError(
                f"{role} X feature columns mismatch: missing={len(missing)}, unexpected={len(extra)}"
            )
        if len(frame) == 0:
            raise M5PreprocessingError(f"{role} X must be non-empty")
        return frame.loc[:, list(self.feature_order)].copy(deep=True)

    def _raw_missing_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing: dict[str, np.ndarray] = {}
        for name in self.feature_order:
            kind = self.feature_kinds[name]
            series = frame[name]
            if kind == "numeric":
                if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
                    arr = series.to_numpy(dtype=float, na_value=np.nan)
                    missing[name] = ~np.isfinite(arr)
                else:
                    _, nonmissing = _numeric_missing_mask(series)
                    missing[name] = (~nonmissing).to_numpy(dtype=bool)
            else:
                values = _normalize_categorical(series)
                missing[name] = values.isna().to_numpy(dtype=bool)
        return pd.DataFrame(missing, index=frame.index)

    def _derived_acquisition_frame(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        if self.config.policy != POLICY_ACQUISITION_AWARE:
            return {}
        missing_df = self._raw_missing_frame(frame)
        values = missing_df.to_numpy(dtype=float)
        counts = values.sum(axis=1)
        nonbaseline_cols = [
            name for name in self.feature_order if not self._is_baseline_block(name)
        ]
        nb_counts = missing_df[nonbaseline_cols].to_numpy(dtype=float).sum(axis=1) if nonbaseline_cols else np.zeros(len(frame))
        return {
            "acq_derived_raw_missing_count": counts.astype(float),
            "acq_derived_raw_missing_fraction": counts.astype(float) / float(len(self.feature_order)),
            "acq_derived_nonbaseline_raw_missing_count": nb_counts.astype(float),
        }

    def fit(self, X_train: pd.DataFrame) -> "M5ClinicalPreprocessor":
        if self._fitted:
            raise M5PreprocessingError(
                "M5ClinicalPreprocessor is already fitted; use a fresh instance"
            )
        frame = self._validate_frame(X_train, "training")
        self._reset_state()
        candidates: dict[str, pd.Series] = {}
        candidate_kinds: dict[str, str] = {}
        candidate_origin_raw: dict[str, str] = {}
        candidate_is_derived_acq: dict[str, bool] = {}
        candidate_is_cat_missing_level: dict[str, bool] = {}
        raw_output_order: dict[str, list[str]] = {}

        for name in self.feature_order:
            kind = self.feature_kinds[name]
            series = frame[name]
            output_cols_for_raw: list[str] = []
            indicator_allowed = self._indicator_allowed(name)
            self._missing_indicator_allowed[name] = indicator_allowed
            cat_missing_ind_allowed = self._categorical_missing_indicator_allowed(name)
            cat_missing_level_allowed = self._cat_missing_level_allowed(name)
            self._categorical_missing_level_allowed[name] = cat_missing_level_allowed

            if kind == "numeric":
                parsed, nonmissing_mask = _numeric_missing_mask(series)
                if bool((nonmissing_mask & parsed.isna()).any()):
                    raise M5PreprocessingError(f"Numeric feature {name} contains non-numeric values")
                if bool((~np.isfinite(parsed) & nonmissing_mask).any()):
                    raise M5PreprocessingError(f"Numeric feature {name} contains non-finite values")
                n_nonmissing = int(nonmissing_mask.sum())
                if n_nonmissing < self.config.min_raw_support:
                    self._raw_dropped[name] = (
                        f"raw_support_below_{self.config.min_raw_support} (n={n_nonmissing})"
                    )
                    continue
                # Optional fold-local winsorization fitted on training nonmissing values only.
                if self.config.winsorize_quantiles is not None:
                    lo_q, hi_q = self.config.winsorize_quantiles
                    vals = parsed[nonmissing_mask].to_numpy(dtype=float)
                    lo = float(np.quantile(vals, lo_q))
                    hi = float(np.quantile(vals, hi_q))
                    if lo > hi:
                        lo, hi = hi, lo
                    if lo < hi:
                        self._numeric_bounds[name] = (lo, hi)
                        parsed = parsed.clip(lower=lo, upper=hi)
                        parsed = parsed.where(nonmissing_mask, np.nan)
                        self._winsorized_raw_features.append(name)
                n_unique = int(parsed[nonmissing_mask].nunique())
                if n_unique < 2:
                    self._raw_dropped[name] = "constant_or_single_value_in_training"
                    continue
                median = float(parsed[nonmissing_mask].median())
                self._numeric_medians[name] = median
                n_missing = int((~nonmissing_mask).sum())
                imputed = parsed.fillna(median).astype(float)
                candidates[name] = imputed.reset_index(drop=True)
                candidate_kinds[name] = "numeric"
                candidate_origin_raw[name] = name
                candidate_is_derived_acq[name] = False
                candidate_is_cat_missing_level[name] = False
                output_cols_for_raw.append(name)
                missing_col: str | None = None
                if n_missing > 0 and indicator_allowed:
                    missing_col = f"{name}__missing"
                    candidates[missing_col] = (
                        (~nonmissing_mask).astype(float).reset_index(drop=True)
                    )
                    candidate_kinds[missing_col] = "indicator"
                    candidate_origin_raw[missing_col] = name
                    candidate_is_derived_acq[missing_col] = False
                    candidate_is_cat_missing_level[missing_col] = False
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
                # Sorted first observed training level is deterministic reference.
                for level in levels[1:]:
                    dummy_name = f"{name}__cat_{level}"
                    candidates[dummy_name] = (
                        values.eq(level).fillna(False).astype(float).reset_index(drop=True)
                    )
                    candidate_kinds[dummy_name] = "dummy"
                    candidate_origin_raw[dummy_name] = name
                    candidate_is_derived_acq[dummy_name] = False
                    candidate_is_cat_missing_level[dummy_name] = False
                    self._dummy_level_by_col[dummy_name] = (name, level)
                    output_cols_for_raw.append(dummy_name)
                missing_col = None
                if n_missing > 0 and cat_missing_ind_allowed:
                    missing_col = f"{name}__missing"
                    candidates[missing_col] = (
                        values.isna().astype(float).reset_index(drop=True)
                    )
                    candidate_kinds[missing_col] = "indicator"
                    candidate_origin_raw[missing_col] = name
                    candidate_is_derived_acq[missing_col] = False
                    candidate_is_cat_missing_level[missing_col] = False
                    output_cols_for_raw.append(missing_col)
                elif n_missing > 0 and cat_missing_level_allowed:
                    missing_col = f"{name}__cat_MISSING_UNSEEN"
                    # Explicit categorical level for missing/unseen; training missing rows = 1.
                    candidates[missing_col] = (
                        values.isna().astype(float).reset_index(drop=True)
                    )
                    candidate_kinds[missing_col] = "indicator"
                    candidate_origin_raw[missing_col] = name
                    candidate_is_derived_acq[missing_col] = False
                    candidate_is_cat_missing_level[missing_col] = True
                    output_cols_for_raw.append(missing_col)
                self._missing_indicator_by_feature[name] = missing_col
                self._categorical_missing_level_by_feature[name] = (
                    missing_col if cat_missing_level_allowed else None
                )
                raw_output_order[name] = output_cols_for_raw

        if not candidates:
            raise M5PreprocessingError(
                "No encodable features remain after training support filtering"
            )

        # Explicit acquisition-aware derived columns (policy-specific, tagged).
        if self.config.policy == POLICY_ACQUISITION_AWARE:
            derived = self._derived_acquisition_frame(frame)
            for col_name in MISSINGNESS_POLICY_SPECS[POLICY_ACQUISITION_AWARE][
                "derived_acquisition_column_names"
            ]:
                series = pd.Series(derived[col_name], dtype=float).reset_index(drop=True)
                # Validate finite.
                if not bool(np.isfinite(series.to_numpy(dtype=float)).all()):
                    raise M5PreprocessingError(f"Derived acquisition column {col_name} non-finite")
                candidates[col_name] = series
                candidate_kinds[col_name] = "numeric"
                candidate_origin_raw[col_name] = "__ACQUISITION_DERIVED__"
                candidate_is_derived_acq[col_name] = True
                candidate_is_cat_missing_level[col_name] = False
                self._derived_acquisition_columns.append(col_name)

        candidate_order = self._ordered_candidate_columns(raw_output_order)
        if self.config.policy == POLICY_ACQUISITION_AWARE:
            for col_name in self._derived_acquisition_columns:
                if col_name not in candidate_order:
                    candidate_order.append(col_name)
        encoded_frame = pd.DataFrame({col: candidates[col] for col in candidate_order})
        kept: dict[str, np.ndarray] = {}
        seen_value_keys: set[bytes] = set()
        for col in encoded_frame.columns:
            values = encoded_frame[col].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise M5PreprocessingError(f"Encoded column {col} contains non-finite values")
            if np.unique(values).size < 2 or float(np.std(values)) <= self.config.constant_tolerance:
                self._encoded_dropped[col] = "constant_or_zero_variance_in_training"
                continue
            if (
                candidate_kinds[col] in {"dummy", "indicator"}
                and float(values.sum()) < self.config.min_encoded_support
            ):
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
            raise M5PreprocessingError(
                "No encoded columns remain after constant/low-support filtering"
            )
        kept_names = list(kept.keys())
        matrix = pd.DataFrame({col: kept[col] for col in kept_names})
        rank_kept = self._linearly_independent_columns(matrix)
        for col in kept_names:
            if col not in rank_kept:
                self._encoded_dropped[col] = "linearly_dependent_in_training"
        kept_names = rank_kept
        matrix = matrix.loc[:, kept_names]
        # Preserve candidate order deterministically.
        order_index = {col: i for i, col in enumerate(candidate_order)}
        kept_names = sorted(kept_names, key=lambda c: order_index[c])
        matrix = matrix.loc[:, kept_names]
        self._output_columns = kept_names
        self._encoded_kind = {name: candidate_kinds[name] for name in kept_names}
        self._encoded_origin_raw = {name: candidate_origin_raw[name] for name in kept_names}
        self._encoded_acquisition_sensitive = {}
        self._encoded_categorical_missing_level = {}
        for col in kept_names:
            raw_name = candidate_origin_raw[col]
            is_derived_acq = bool(candidate_is_derived_acq[col])
            is_cat_missing_level = bool(candidate_is_cat_missing_level[col])
            origin_is_acq_raw = raw_name in set(self.acquisition_sensitive_raw_features)
            nonbaseline_missing_indicator = (
                candidate_kinds[col] == "indicator"
                and not is_cat_missing_level
                and not is_derived_acq
                and raw_name != "__ACQUISITION_DERIVED__"
                and not self._is_baseline_block(raw_name)
            )
            self._encoded_acquisition_sensitive[col] = bool(
                is_derived_acq or origin_is_acq_raw or nonbaseline_missing_indicator
            )
            self._encoded_categorical_missing_level[col] = is_cat_missing_level
        # Policy invariant check for restricted clinical-value space.
        if (
            self.config.policy == POLICY_CLINICAL_VALUE
            and self.acquisition_restricted
            and any(self._encoded_acquisition_sensitive.values())
        ):
            offending = sorted(
                c for c, flag in self._encoded_acquisition_sensitive.items() if flag
            )
            raise M5PreprocessingError(
                "Acquisition-sensitive encoded indicators entered restricted clinical-value space: "
                + ", ".join(offending[:10])
            )
        self._means = matrix.mean(axis=0)
        stds = matrix.std(axis=0, ddof=0)
        if bool((stds <= self.config.constant_tolerance).any()):
            raise M5PreprocessingError("Scaling encountered zero-variance columns")
        self._scales = stds
        self._fitted = True
        return self

    @staticmethod
    def _ordered_candidate_columns(raw_output_order: Mapping[str, list[str]]) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for columns in raw_output_order.values():
            for col in columns:
                if col not in seen:
                    ordered.append(col)
                    seen.add(col)
        return ordered

    def _linearly_independent_columns(self, matrix: pd.DataFrame) -> list[str]:
        columns = list(matrix.columns)
        data = matrix.to_numpy(dtype=float)
        if data.shape[1] <= 1:
            return columns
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
            raise M5PreprocessingError("M5ClinicalPreprocessor must be fitted before transform")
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
                parsed, nonmissing = _numeric_missing_mask(series)
                if bool((nonmissing & parsed.isna()).any()):
                    raise M5PreprocessingError(f"Numeric feature {name} contains non-numeric values")
                if bool((~np.isfinite(parsed) & nonmissing).any()):
                    raise M5PreprocessingError(f"Numeric feature {name} contains non-finite values")
                if name in self._numeric_bounds:
                    lo, hi = self._numeric_bounds[name]
                    parsed = parsed.clip(lower=lo, upper=hi)
                    parsed = parsed.where(nonmissing, np.nan)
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
                    if self._categorical_missing_level_by_feature.get(name) == missing_col:
                        # Skipped raw support drop path; handle via explicit flag below.
                        pass
                    if candidate_cat_level := self._encoded_categorical_missing_level.get(
                        missing_col, False
                    ):
                        encoded[missing_col] = (~known_mask).astype(float)
                    else:
                        encoded[missing_col] = (~known_mask).astype(float)
        if self.config.policy == POLICY_ACQUISITION_AWARE:
            derived = self._derived_acquisition_frame(frame)
            for col_name in self._derived_acquisition_columns:
                if col_name in self._output_columns:
                    encoded[col_name] = np.asarray(derived[col_name], dtype=float)
        missing_cols = sorted(set(self._output_columns) - set(encoded))
        if missing_cols:
            raise M5PreprocessingError(
                f"Transform could not reconstruct {len(missing_cols)} fitted encoded columns"
            )
        matrix = pd.DataFrame({col: encoded[col] for col in self._output_columns})
        if len(matrix) != n:
            raise M5PreprocessingError("Transform output row count mismatch")
        scaled = (matrix - self._means) / self._scales
        if not bool(np.isfinite(scaled.to_numpy(dtype=float)).all()):
            raise M5PreprocessingError("Preprocessing produced non-finite transformed values")
        return scaled.reset_index(drop=True)

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)

    @property
    def acquisition_sensitive_encoded_columns(self) -> tuple[str, ...]:
        if not self._fitted:
            raise M5PreprocessingError("Cannot query acquisition columns before fit")
        return tuple(
            col
            for col in self._output_columns
            if self._encoded_acquisition_sensitive.get(col, False)
        )

    @property
    def categorical_missing_level_encoded_columns(self) -> tuple[str, ...]:
        if not self._fitted:
            raise M5PreprocessingError("Cannot query categorical missing-level columns before fit")
        return tuple(
            col
            for col in self._output_columns
            if self._encoded_categorical_missing_level.get(col, False)
        )

    def ablate_acquisition_inputs(self, X_scaled: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of scaled features with availability/acquisition columns set to training mean (0 scaled)."""

        if not self._fitted:
            raise M5PreprocessingError("Cannot ablate before fit")
        if list(X_scaled.columns) != self._output_columns:
            raise M5PreprocessingError("Scaled feature columns do not match fitted columns")
        cols = set(self.acquisition_sensitive_encoded_columns) | set(
            self.categorical_missing_level_encoded_columns
        )
        out = X_scaled.copy(deep=True)
        for col in cols:
            out[col] = 0.0
        return out

    def describe(self) -> dict[str, Any]:
        if not self._fitted:
            raise M5PreprocessingError("Cannot describe an unfitted preprocessor")
        names = list(self._output_columns)
        acq_cols = sorted(self.acquisition_sensitive_encoded_columns)
        cat_missing_cols = sorted(self.categorical_missing_level_encoded_columns)
        return {
            "preprocessing_version": self.config.version,
            "missingness_policy": self.config.policy,
            "policy_spec": MISSINGNESS_POLICY_SPECS[self.config.policy],
            "acquisition_restricted": self.acquisition_restricted,
            "winsorize_quantiles": (
                list(self.config.winsorize_quantiles)
                if self.config.winsorize_quantiles is not None
                else None
            ),
            "winsorized_numeric_raw_features": sorted(self._winsorized_raw_features),
            "raw_feature_count": len(self.feature_order),
            "encoded_feature_count": len(names),
            "baseline_raw_feature_count": sum(
                1 for name in self.feature_order if self._is_baseline_block(name)
            ),
            "nonbaseline_raw_feature_count": sum(
                1 for name in self.feature_order if not self._is_baseline_block(name)
            ),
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
            "missing_indicator_creation_rules": {
                "m4_compatible": "numeric/categorical missing indicators for all raw features when training missing",
                "clinical_value_focused": "numeric missing indicators only for baseline clinical blocks; categorical non-baseline missing/unseen represented by explicit categorical level",
                "acquisition_aware": "missing indicators for all raw features when training missing plus derived acquisition aggregate columns",
            },
            "categorical_missing_level_by_raw_feature": {
                key: value
                for key, value in sorted(self._categorical_missing_level_by_feature.items())
                if value is not None and value in names
            },
            "categorical_missing_unseen_level_columns": cat_missing_cols,
            "numeric_median_imputed_raw_features": sorted(self._numeric_medians),
            "categorical_raw_features_encoded": sorted(self._categorical_levels),
            "scaling": "training mean/std (ddof=0) on retained encoded columns",
            "acquisition_sensitive_raw_features": list(self.acquisition_sensitive_raw_features),
            "derived_acquisition_columns_requested": list(
                MISSINGNESS_POLICY_SPECS[self.config.policy].get(
                    "derived_acquisition_column_names", []
                )
            ),
            "derived_acquisition_columns_retained": sorted(
                c for c in self._derived_acquisition_columns if c in names
            ),
            "acquisition_sensitive_encoded_columns": acq_cols,
            "categorical_missing_unseen_availability_sensitive_columns": cat_missing_cols,
            "s03_input_ablation_target_columns": sorted(set(acq_cols) | set(cat_missing_cols)),
            "acquisition_indicators_absent_from_restricted_space": (
                len(acq_cols) == 0 if self.acquisition_restricted else None
            ),
            "nonbaseline_numeric_missing_indicator_count": sum(
                1
                for c in acq_cols
                if c.endswith("__missing")
                and c.replace("__missing", "") in self._missing_indicator_by_feature
                and not self._is_baseline_block(c.replace("__missing", ""))
            ),
            "fit_uses_validation_or_test": False,
            "contains_patient_ids_or_targets": False,
        }


class GuardedM5Preprocessor:
    """Fold-isolated wrapper using FoldIsolationGuard and FoldSafeTransformer."""

    def __init__(
        self,
        preprocessor: M5ClinicalPreprocessor,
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

    def fit(self, train_partition: FoldPartition) -> "GuardedM5Preprocessor":
        if not isinstance(train_partition, FoldPartition):
            raise M5PreprocessingError("GuardedM5Preprocessor.fit requires a FoldPartition")
        if train_partition.role != "train":
            raise LeakageError("GuardedM5Preprocessor.fit received non-training partition")
        if len(train_partition.X) != len(train_partition.alignment):
            raise M5PreprocessingError("Training X/alignment length mismatch")
        restricted = train_partition.X.copy(deep=True)
        restricted.insert(0, self._id_column, list(train_partition.alignment.patient_ids))
        self._transformer.fit(restricted)
        if not self._preprocessor.fitted:
            raise M5PreprocessingError("Underlying preprocessor was not fitted")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise LeakageError("GuardedM5Preprocessor must be fitted before transform")
        return self._transformer.transform(X)

    def describe(self) -> dict[str, Any]:
        return self._preprocessor.describe()

    @property
    def raw(self) -> M5ClinicalPreprocessor:
        return self._preprocessor
