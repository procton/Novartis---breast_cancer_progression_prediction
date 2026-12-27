"""M22 exposure-independent conditional documented-burden Ridge model.

Targets are log1p(documented family total) for CTC and SAE separately, predicted
from exactly the 24 accepted compact baseline clinical covariates (no
longitudinal/visit/frequency/response/toxicity-detail/survival predictors).
Inner-fold cross-fitting produces outer-training residuals; a clean outer fit
produces validation residuals. Missing documented totals remain missing
residuals. No survival outcome ever enters these auxiliary models.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import BASELINE_CONDITIONAL_COVARIATES, compact_canonical_json, sha256_text
from .toxicity import ToxicityRawTable, _stat_summary


class M22ConditionalBurdenError(RuntimeError):
    """Invalid conditional-burden Ridge fit, residual or isolation state."""


def _numeric_covariates(frame: pd.DataFrame, columns: Sequence[str], context: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise M22ConditionalBurdenError(f"{context} requires a DataFrame")
    out = {}
    for c in columns:
        if c not in frame.columns:
            raise M22ConditionalBurdenError(f"{context} missing covariate {c}")
        s = frame[c]
        if pd.api.types.is_bool_dtype(s):
            raise M22ConditionalBurdenError(f"{context} boolean covariate not allowed: {c}")
        vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        if np.isinf(vals).any():
            raise M22ConditionalBurdenError(f"{context} infinite covariate: {c}")
        # non-numeric nonblank values become NaN via to_numeric; ensure not silently string garbage
        raw = s.astype(object)
        nonblank = raw.notna() & raw.astype(str).str.strip().ne("")
        parsed = pd.to_numeric(raw.where(nonblank), errors="coerce")
        if bool((nonblank & parsed.isna()).any()):
            raise M22ConditionalBurdenError(f"{context} non-numeric covariate value: {c}")
        out[c] = vals
    return pd.DataFrame(out, columns=list(columns)).reset_index(drop=True)


@dataclass
class ConditionalBurdenRidge:
    """Closed-form Ridge with unpenalized intercept, L2=1.0, training-only scaling."""

    covariate_columns: tuple[str, ...] = tuple(BASELINE_CONDITIONAL_COVARIATES)
    l2: float = 1.0

    def __post_init__(self) -> None:
        self.fitted: bool = False
        self.kept_columns: tuple[str, ...] = ()
        self.dropped_columns: dict[str, str] = {}
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.scales: dict[str, float] = {}
        self.coefficients: np.ndarray = np.zeros(0, dtype=float)
        self.intercept: float = 0.0
        self.n_rows_input: int = 0
        self.n_rows_observed_target: int = 0
        self.target_mean: float = 0.0

    def fit(self, X: pd.DataFrame, y: Sequence[float] | np.ndarray) -> "ConditionalBurdenRidge":
        if self.fitted:
            raise M22ConditionalBurdenError("ConditionalBurdenRidge already fitted")
        frame = _numeric_covariates(X, self.covariate_columns, "conditional_ridge.fit")
        yy = np.asarray(y, dtype=float).reshape(-1)
        if len(yy) != len(frame):
            raise M22ConditionalBurdenError("ConditionalBurdenRidge X/y length mismatch")
        if np.isinf(yy).any():
            raise M22ConditionalBurdenError("ConditionalBurdenRidge infinite target")
        observed = np.isfinite(yy)
        self.n_rows_input = int(len(frame))
        self.n_rows_observed_target = int(observed.sum())
        if self.n_rows_observed_target < 2:
            raise M22ConditionalBurdenError(
                f"ConditionalBurdenRidge requires >=2 observed targets; got {self.n_rows_observed_target}"
            )
        X_obs = frame.loc[observed].reset_index(drop=True)
        y_obs = yy[observed]
        self.target_mean = float(np.mean(y_obs))
        kept: list[str] = []
        dropped: dict[str, str] = {}
        medians: dict[str, float] = {}
        means: dict[str, float] = {}
        scales: dict[str, float] = {}
        cols_filled: list[np.ndarray] = []
        for c in self.covariate_columns:
            arr = X_obs[c].to_numpy(dtype=float)
            finite = np.isfinite(arr)
            if not finite.any():
                dropped[c] = "no_finite_training_values"
                continue
            med = float(np.median(arr[finite]))
            filled = np.where(finite, arr, med)
            std = float(np.std(filled, ddof=0))
            if not np.isfinite(std) or std <= 1e-12:
                dropped[c] = "zero_variance_after_training_median_imputation"
                continue
            kept.append(c)
            medians[c] = med
            means[c] = float(np.mean(filled))
            scales[c] = std
            cols_filled.append(filled)
        if kept:
            Z = np.column_stack([(cols_filled[j] - means[c]) / scales[c] for j, c in enumerate(kept)])
            y_c = y_obs - self.target_mean
            A = Z.T @ Z + float(self.l2) * np.eye(Z.shape[1], dtype=float)
            try:
                coef = np.linalg.solve(A, Z.T @ y_c)
            except np.linalg.LinAlgError as exc:
                raise M22ConditionalBurdenError("ConditionalBurdenRidge solve failed") from exc
            if not np.isfinite(coef).all():
                raise M22ConditionalBurdenError("ConditionalBurdenRidge non-finite coefficients")
            self.coefficients = np.asarray(coef, dtype=float)
        else:
            self.coefficients = np.zeros(0, dtype=float)
        self.kept_columns = tuple(kept)
        self.dropped_columns = dropped
        self.medians = medians
        self.means = means
        self.scales = scales
        self.intercept = float(self.target_mean)
        self.fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise M22ConditionalBurdenError("ConditionalBurdenRidge not fitted")
        frame = _numeric_covariates(X, self.covariate_columns, "conditional_ridge.predict")
        n = len(frame)
        if not self.kept_columns:
            return np.full(n, self.intercept, dtype=float)
        Z = np.empty((n, len(self.kept_columns)), dtype=float)
        for j, c in enumerate(self.kept_columns):
            arr = frame[c].to_numpy(dtype=float)
            filled = np.where(np.isfinite(arr), arr, self.medians[c])
            Z[:, j] = (filled - self.means[c]) / self.scales[c]
        pred = self.intercept + Z @ self.coefficients
        if not np.isfinite(pred).all():
            raise M22ConditionalBurdenError("ConditionalBurdenRidge produced non-finite predictions")
        return np.asarray(pred, dtype=float)

    def state_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise M22ConditionalBurdenError("Cannot serialize unfitted ConditionalBurdenRidge")
        return {
            "covariate_columns": list(self.covariate_columns),
            "l2": float(self.l2),
            "kept_columns": list(self.kept_columns),
            "dropped_columns": dict(self.dropped_columns),
            "medians": {k: float(v) for k, v in self.medians.items()},
            "means": {k: float(v) for k, v in self.means.items()},
            "scales": {k: float(v) for k, v in self.scales.items()},
            "coefficients": [float(v) for v in self.coefficients],
            "intercept": float(self.intercept),
            "n_rows_input": int(self.n_rows_input),
            "n_rows_observed_target": int(self.n_rows_observed_target),
            "target_mean": float(self.target_mean),
        }

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> "ConditionalBurdenRidge":
        if list(payload["covariate_columns"]) != list(BASELINE_CONDITIONAL_COVARIATES):
            raise M22ConditionalBurdenError("Serialized conditional covariates mismatch")
        obj = cls(covariate_columns=tuple(payload["covariate_columns"]), l2=float(payload["l2"]))
        obj.kept_columns = tuple(payload["kept_columns"])
        obj.dropped_columns = dict(payload["dropped_columns"])
        obj.medians = {str(k): float(v) for k, v in payload["medians"].items()}
        obj.means = {str(k): float(v) for k, v in payload["means"].items()}
        obj.scales = {str(k): float(v) for k, v in payload["scales"].items()}
        obj.coefficients = np.asarray(payload["coefficients"], dtype=float)
        obj.intercept = float(payload["intercept"])
        obj.n_rows_input = int(payload["n_rows_input"])
        obj.n_rows_observed_target = int(payload["n_rows_observed_target"])
        obj.target_mean = float(payload["target_mean"])
        obj.fitted = True
        return obj

    def fingerprint(self) -> str:
        return sha256_text(compact_canonical_json(self.state_dict()))

    def metadata(self) -> dict[str, Any]:
        if not self.fitted:
            raise M22ConditionalBurdenError("Cannot describe unfitted ConditionalBurdenRidge")
        return {
            "model_kind": "ordinary_ridge_unpenalized_intercept_l2_1.0",
            "l2": float(self.l2),
            "covariate_count_requested": len(self.covariate_columns),
            "covariate_count_retained": len(self.kept_columns),
            "retained_columns": list(self.kept_columns),
            "dropped_columns": dict(sorted(self.dropped_columns.items())),
            "n_rows_input": int(self.n_rows_input),
            "n_rows_observed_target": int(self.n_rows_observed_target),
            "target_mean": float(self.target_mean),
            "intercept": float(self.intercept),
            "coefficient_l2_norm": float(np.linalg.norm(self.coefficients)) if len(self.coefficients) else 0.0,
            "coefficient_abs_max": float(np.max(np.abs(self.coefficients))) if len(self.coefficients) else 0.0,
            "standardization": "training observed-target rows only; median imputation for missing covariates then mean/std ddof=0",
            "state_fingerprint": self.fingerprint(),
            "survival_outcomes_used": False,
            "toxicity_detail_predictors_used": False,
            "longitudinal_or_visit_predictors_used": False,
        }


def fit_fold_conditional_burden(
    *,
    outer_train_ids: Sequence[str],
    inner_folds: Sequence[Mapping[str, Any]],
    baseline_train: pd.DataFrame,
    baseline_val_by_sid: Mapping[str, pd.DataFrame],
    table_train: ToxicityRawTable,
    table_val_by_sid: Mapping[str, ToxicityRawTable],
) -> dict[str, Any]:
    """Fit cross-fitted outer-training residuals and clean validation residuals."""
    train_ids = [str(x) for x in outer_train_ids]
    if len(train_ids) != len(baseline_train) or tuple(table_train.patient_ids) != tuple(train_ids):
        raise M22ConditionalBurdenError("Conditional-burden outer training alignment mismatch")
    if len(inner_folds) != 3:
        raise M22ConditionalBurdenError("Exactly three accepted inner folds required")
    idx_of = {pid: i for i, pid in enumerate(train_ids)}
    assignment = {}
    fold_specs = []
    for f in sorted(inner_folds, key=lambda x: int(x["inner_fold"])):
        lab = int(f["inner_fold"])
        tr = [str(x) for x in f["train_ids"]]
        va = [str(x) for x in f["val_ids"]]
        if set(tr) & set(va):
            raise M22ConditionalBurdenError("Inner train/validation overlap")
        if not (set(tr) | set(va)).issubset(set(train_ids)):
            raise M22ConditionalBurdenError("Inner fold escapes outer training partition")
        for pid in va:
            if pid in assignment:
                raise M22ConditionalBurdenError("Outer-training patient assigned to multiple inner validation folds")
            assignment[pid] = lab
        fold_specs.append((lab, tr, va))
    if set(assignment) != set(train_ids) or len(assignment) != len(train_ids):
        raise M22ConditionalBurdenError("Incomplete inner-fold validation coverage")

    resid_train = {}
    resid_val: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in baseline_val_by_sid}
    diagnostics: dict[str, Any] = {"families": {}, "inner_fit_count": 0, "survival_outcomes_used": False}
    expected_val_by_fam: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in baseline_val_by_sid}

    for fam, key in (("CTC", "ctc"), ("SAE", "sae")):
        col = f"m22_tox_{key}_conditional_residual"
        totals_train = table_train.totals[fam]
        observed_train = np.isfinite(totals_train)
        if bool((observed_train & (totals_train < 0)).any()):
            raise M22ConditionalBurdenError("Negative documented total in conditional target")
        y_train = np.where(observed_train, np.log1p(np.where(observed_train, totals_train, 0.0)), np.nan)
        outer_model = ConditionalBurdenRidge().fit(baseline_train, y_train)
        cf_expected = np.full(len(train_ids), np.nan, dtype=float)
        inner_records = []
        for lab, tr, va in fold_specs:
            idx_tr = [idx_of[p] for p in tr]
            idx_va = [idx_of[p] for p in va]
            inner_model = ConditionalBurdenRidge().fit(
                baseline_train.iloc[idx_tr].reset_index(drop=True),
                y_train[idx_tr],
            )
            pred_va = inner_model.predict(baseline_train.iloc[idx_va].reset_index(drop=True))
            if not np.isfinite(pred_va).all():
                raise M22ConditionalBurdenError("Non-finite inner conditional prediction")
            cf_expected[idx_va] = pred_va
            diagnostics["inner_fit_count"] += 1
            inner_records.append({
                "inner_fold": lab,
                "n_train": len(tr),
                "n_validation": len(va),
                "n_observed_targets_inner_train": int(np.isfinite(y_train[idx_tr]).sum()),
                "model": inner_model.metadata(),
            })
        if not np.isfinite(cf_expected).all():
            raise M22ConditionalBurdenError(f"Incomplete cross-fitted conditional expectations for {fam}")
        residual_train = np.where(observed_train, y_train - cf_expected, np.nan)
        if not np.isfinite(residual_train[observed_train]).all():
            raise M22ConditionalBurdenError(f"Non-finite training conditional residual for {fam}")
        resid_train[col] = residual_train
        # Validation predictions and residuals for every clean/stressed scenario.
        for sid, base_val in baseline_val_by_sid.items():
            tab_val = table_val_by_sid[sid]
            if len(base_val) != tab_val.n:
                raise M22ConditionalBurdenError(f"Validation conditional row mismatch: {sid}:{fam}")
            exp_val = outer_model.predict(base_val)
            if not np.isfinite(exp_val).all():
                raise M22ConditionalBurdenError(f"Non-finite validation expectation: {sid}:{fam}")
            tot_val = tab_val.totals[fam]
            obs_val = np.isfinite(tot_val)
            y_val = np.where(obs_val, np.log1p(np.where(obs_val, tot_val, 0.0)), np.nan)
            r_val = np.where(obs_val, y_val - exp_val, np.nan)
            if not np.isfinite(r_val[obs_val]).all():
                raise M22ConditionalBurdenError(f"Non-finite validation residual: {sid}:{fam}")
            resid_val[sid][col] = r_val
            expected_val_by_fam[sid][fam] = exp_val
            if sid == "clean":
                diagnostics["families"].setdefault(fam, {})["clean_validation_residual"] = _stat_summary(r_val)
                diagnostics["families"][fam]["clean_validation_expected"] = _stat_summary(exp_val)
                diagnostics["families"][fam]["clean_validation_observed_target"] = _stat_summary(y_val)
        diagnostics["families"].setdefault(fam, {}).update({
            "target": f"log1p({fam}COUNT)",
            "outer_model": outer_model.metadata(),
            "inner_fold_models": inner_records,
            "n_training_rows": int(len(train_ids)),
            "n_observed_totals": int(observed_train.sum()),
            "n_missing_totals": int((~observed_train).sum()),
            "cross_fitted_expected": _stat_summary(cf_expected),
            "cross_fitted_training_residual": _stat_summary(residual_train),
            "validation_residual_by_scenario": {
                sid: _stat_summary(resid_val[sid][col]) for sid in valid_clean_and_key(sid for sid in resid_val)
            },
        })
    train_df = pd.DataFrame(resid_train)
    val_dfs = {
        sid: pd.DataFrame({c: resid_val[sid][c] for c in ("m22_tox_ctc_conditional_residual", "m22_tox_sae_conditional_residual")})
        for sid in baseline_val_by_sid
    }
    return {
        "train": train_df,
        "val_by_scenario": val_dfs,
        "diagnostics": diagnostics,
        "crossfit_expected_fingerprint": sha256_text(compact_canonical_json({
            fam: [float(x) for x in expected_val_by_fam["clean"][fam]] for fam in ("CTC", "SAE")
        })) if "clean" in expected_val_by_fam else None,
        "outer_model_fingerprints": {
            fam: diagnostics["families"][fam]["outer_model"]["state_fingerprint"] for fam in ("CTC", "SAE")
        },
    }


def valid_clean_and_key(iterable: Any) -> list[str]:
    """Limit per-scenario residual stats to clean plus the two complete-absence stresses."""
    keep = ["clean", "M12C_S_TOXICITY_ABSENT", "M12C_S_TOX_DETAIL_UNAVAILABLE"]
    s = set(iterable)
    return [x for x in keep if x in s]
