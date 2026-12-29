"""M29 treatment-conditional estimators, neutral preprocessing and diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import solve as _scipy_solve
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.m14b.k03 import fit_component_a, fit_component_b
from novartis_pfs.m19.features import make_transfer_preprocessor
from novartis_pfs.m21.categorical import RareCategoricalEncoder
from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.m21_1.math_core import build_projection_transform
from novartis_pfs.m22.config import B02
from novartis_pfs.m22.features import make_m22_preprocessor
from novartis_pfs.m22.toxicity import ToxicityRepresentationFactory, parse_toxicity_raw_main
from novartis_pfs.modeling.cox_numpy import (
    _DEFAULT_MAX_STEPS, _DEFAULT_PRECISION, _DEFAULT_R_PRECISION,
    _DEFAULT_STEP_SIZE, _StepSizer, _efron_values_batch,
)
from novartis_pfs.modeling.m6_models import build_comparable_pairs, fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.preprocessing_m5 import M5ClinicalPreprocessor, M5PreprocessingConfig
from novartis_pfs.modeling.types import SurvivalTargets

from .config import (
    CATEGORICAL_FAMILY_T, INCOMPLETE_REGIME, T01_REMOVED_TRANSFER,
    T02_REMOVED_TRANSFER, TREATMENT_INDICATORS, sha256_text,
)


class M29ModelError(RuntimeError):
    """M29 model fitting, preprocessing or numerical failure."""


def _prep_config() -> M5PreprocessingConfig:
    return M5PreprocessingConfig(
        policy="clinical_value_focused", min_raw_support=5, min_encoded_support=5,
        constant_tolerance=1e-12, scale=True, winsorize_quantiles=None,
    )


def make_neutral_compact_preprocessor(compact_columns: Sequence[str], compact_blocks: Mapping[str, str]) -> M5ClinicalPreprocessor:
    specs = m5_feature_specs()
    cols = [str(c) for c in compact_columns]
    return M5ClinicalPreprocessor(
        {c: str(specs[c].raw_kind) for c in cols}, cols,
        config=_prep_config(),
        feature_blocks={c: str(compact_blocks[c]) for c in cols},
        acquisition_sensitive_raw_features=[], acquisition_restricted=True,
    )


def make_neutral_transfer_preprocessor(columns: Sequence[str], blocks: Mapping[str, str]) -> M5ClinicalPreprocessor:
    cols = [str(c) for c in columns]
    missing = [c for c in cols if c not in blocks]
    if missing:
        raise M29ModelError(f"Missing transfer block metadata: {missing[:5]}")
    return make_transfer_preprocessor(cols, {c: str(blocks[c]) for c in cols})


def fit_reference_ecdf(raw_scores: np.ndarray, label: str) -> dict[str, Any]:
    arr = np.asarray(raw_scores, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        raise M29ModelError(f"Invalid ECDF reference scores: {label}")
    ref = TrainingReferenceECDF.fit(arr)
    norm = np.asarray(ref.transform(arr), dtype=float).reshape(-1)
    return {
        "ecdf": ref, "reference_size": int(ref.reference_size),
        "reference_sorted_fingerprint": hashlib.sha256(np.ascontiguousarray(np.sort(ref.reference_sorted), dtype="<f8").tobytes()).hexdigest(),
        "normalized_training_stats": {
            "min": float(norm.min()), "max": float(norm.max()),
            "mean": float(norm.mean()), "sd_ddof0": float(norm.std(ddof=0)),
            "unique_count": int(len(np.unique(norm))),
        },
    }


def apply_ecdf(ref_info: Mapping[str, Any], raw_scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_scores, dtype=float).reshape(-1)
    if not bool(np.isfinite(arr).all()):
        raise M29ModelError("Non-finite raw score before ECDF transform")
    out = np.asarray(ref_info["ecdf"].transform(arr), dtype=float).reshape(-1)
    if len(out) != len(arr) or not bool(np.isfinite(out).all()) or bool((out < 0.0).any()) or bool((out > 1.0).any()):
        raise M29ModelError("Invalid ECDF output")
    return out


@dataclass
class FittedNeutralAB:
    pre_compact: Any
    model_a: Any
    norm_a: Any
    train_a_raw: np.ndarray
    tox_factory: ToxicityRepresentationFactory
    pre_b2: Any
    model_b2: Any
    norm_b2: Any
    train_b2_raw: np.ndarray
    compact_columns: tuple[str, ...]
    metadata: dict[str, Any]


def fit_neutral_ab(
    context: Any,
    train_ids: Sequence[str],
    compact_train: pd.DataFrame,
    targets: SurvivalTargets,
    pre_compact: Any | None = None,
    *,
    raw_main_train: pd.DataFrame | None = None,
    prefix: str = "M29_NEUTRAL",
) -> FittedNeutralAB:
    ids = [str(p) for p in train_ids]
    if len(ids) != len(compact_train):
        raise M29ModelError("Neutral A/B training length mismatch")
    pre = pre_compact if pre_compact is not None else make_neutral_compact_preprocessor(list(compact_train.columns), context.compact_blocks)
    if pre_compact is None:
        pre.fit(compact_train)
    X_tr = pre.transform(compact_train).reset_index(drop=True)
    model_a = fit_component_a(X_tr, targets, prefix=prefix + "_A")
    train_a_raw = np.asarray(model_a.predict(X_tr), dtype=float).reshape(-1)
    norm_a = TrainingReferenceECDF.fit(train_a_raw)
    raw_main = raw_main_train if raw_main_train is not None else context.raw_main_clean.iloc[
        [context.dev_ids.index(p) for p in ids]
    ].reset_index(drop=True)
    table_train = parse_toxicity_raw_main(raw_main, ids)
    tox_factory = ToxicityRepresentationFactory.fit(table_train, min_positive_support=10, alpha=2.0, svd_rank=2)
    blocks_train = tox_factory.compute_blocks(table_train)
    burden = blocks_train["burden"].reset_index(drop=True)
    raw_b2_train = pd.concat([compact_train.reset_index(drop=True), burden], axis=1)
    pre_b2 = make_m22_preprocessor(B02, list(raw_b2_train.columns), context.compact_blocks)
    pre_b2.fit(raw_b2_train)
    X_b2_tr = pre_b2.transform(raw_b2_train).reset_index(drop=True)
    model_b2 = fit_component_b(X_b2_tr, targets, prefix=prefix + "_B2")
    train_b2_raw = np.asarray(model_b2.predict(X_b2_tr), dtype=float).reshape(-1)
    norm_b2 = TrainingReferenceECDF.fit(train_b2_raw)
    meta = {
        "compact_preprocessor_fingerprint": sha256_text(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":"))),
        "b2_preprocessor_fingerprint": sha256_text(json.dumps(pre_b2.describe(), sort_keys=True, separators=(",", ":"))),
        "toxicity_factory_state_sha256": sha256_text(json.dumps(tox_factory._state, sort_keys=True, separators=(",", ":"))),
        "component_a_model_fingerprint": hashlib.sha256(bytes(model_a.booster.save_raw(raw_format="json"))).hexdigest(),
        "component_b2_model_fingerprint": hashlib.sha256(bytes(model_b2.booster.save_raw(raw_format="json"))).hexdigest(),
        "a_encoded_count": int(X_tr.shape[1]), "b2_encoded_count": int(X_b2_tr.shape[1]),
        "a_preprocessor_description": pre.describe(), "b2_preprocessor_description": pre_b2.describe(),
    }
    return FittedNeutralAB(
        pre_compact=pre, model_a=model_a, norm_a=norm_a, train_a_raw=train_a_raw,
        tox_factory=tox_factory, pre_b2=pre_b2, model_b2=model_b2, norm_b2=norm_b2,
        train_b2_raw=train_b2_raw, compact_columns=tuple(str(c) for c in compact_train.columns),
        metadata=meta,
    )


@dataclass
class FittedNeutralC7:
    variant: str
    transfer_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    pre_transfer: Any
    rare_encoder: RareCategoricalEncoder
    scaler: StandardizedAppendedBlock
    projection_B: np.ndarray
    coef: np.ndarray
    design_names: tuple[str, ...]
    train_raw: np.ndarray
    train_design: np.ndarray
    diagnostics: dict[str, Any]


def fit_neutral_c7(
    context: Any,
    train_ids: Sequence[str],
    *,
    variant: str,
    prefix: str = "M29_NEUTRAL_C7",
) -> FittedNeutralC7:
    ids = [str(p) for p in train_ids]
    idx = [context.dev_ids.index(p) for p in ids]
    fr = context.frames["clean"]
    if variant == "T01":
        transfer_cols = list(context.transfer_t01_columns)
        cat_cols = list(context.categorical_columns)
        removed_transfer = list(T01_REMOVED_TRANSFER)
    elif variant == "T02":
        transfer_cols = list(context.transfer_t02_columns)
        cat_cols = list(context.categorical_t02_columns)
        removed_transfer = list(T02_REMOVED_TRANSFER)
    else:
        raise M29ModelError(f"Unknown neutral C7 variant: {variant}")
    transfer = fr["transfer_p3"].reset_index(drop=True).iloc[idx].loc[:, transfer_cols].reset_index(drop=True)
    categorical = fr["categorical"].reset_index(drop=True).iloc[idx].loc[:, cat_cols].reset_index(drop=True)
    pre = make_neutral_transfer_preprocessor(transfer_cols, context.transfer_blocks_p3)
    pre.fit(transfer)
    X_tr = pre.transform(transfer).reset_index(drop=True)
    X_arr = X_tr.to_numpy(dtype=np.float64)
    rare = RareCategoricalEncoder(support_min=20, field_names=tuple(cat_cols)).fit(categorical)
    rare_tr = rare.transform(categorical)
    scaler = StandardizedAppendedBlock().fit(rare_tr)
    Z_tr = scaler.transform(rare_tr).reset_index(drop=True).to_numpy(dtype=np.float64)
    projection, proj_stats = build_projection_transform(
        X_arr, Z_tr, rank_abs_tol=1e-10, rank_rel_tol=1e-10,
        near_thresholds=(0.95, 0.999, 0.9999),
    )
    B = np.asarray(projection.B, dtype=np.float64)
    design_names = [str(c) for c in X_tr.columns] + [f"x_projected_geometry_{j:02d}" for j in range(B.shape[1])]
    D_tr = np.concatenate([X_arr, X_arr @ B], axis=1)
    targets = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in ids], dtype=float),
    )
    model = fit_pairwise_ranking_linear(
        pd.DataFrame(D_tr, columns=design_names), targets,
        model_id=f"{prefix}_{variant}", config_id=f"{prefix}_{variant}_fixed",
        l2=1.0, max_iter=400,
    )
    if model.diagnostics.get("convergence_status") != "converged":
        raise M29ModelError(f"Neutral C7 {variant} did not converge")
    coef = np.asarray(model.coef_.to_numpy(), dtype=float).reshape(-1)
    train_raw = D_tr @ coef
    diag = {
        "variant": variant, "removed_transfer_columns": removed_transfer,
        "removed_categorical_columns": list(CATEGORICAL_FAMILY_T) if variant == "T02" else [],
        "transfer_raw_count": len(transfer_cols), "categorical_field_count": len(cat_cols),
        "encoded_transfer_count": int(X_tr.shape[1]), "projected_geometry_columns": int(B.shape[1]),
        "design_feature_count": int(D_tr.shape[1]),
        "preprocessor_fingerprint": sha256_text(json.dumps(pre.describe(), sort_keys=True, separators=(",", ":"))),
        "rare_encoder_categories": rare.categories_by_field,
        "scaler_state_sha256": sha256_text(json.dumps(scaler.state_dict(), sort_keys=True, separators=(",", ":"))),
        "projection_B_shape": [int(B.shape[0]), int(B.shape[1])],
        "projection_B_sha256": hashlib.sha256(np.ascontiguousarray(B, dtype="<f8").tobytes()).hexdigest(),
        "projection_stats_subset": {k: proj_stats[k] for k in (
            "rank_x", "rank_z", "rank_w", "rank_z_parallel", "rank_z_residual",
            "B_shape", "B_max_abs_entry", "B_condition_number_retained",
            "parallel_energy_fraction", "residual_energy_fraction",
        ) if k in proj_stats},
        "coef_sha256": hashlib.sha256(np.ascontiguousarray(coef, dtype="<f8").tobytes()).hexdigest(),
        "rank_model_diagnostics": dict(model.diagnostics),
    }
    return FittedNeutralC7(
        variant=variant, transfer_columns=tuple(transfer_cols), categorical_columns=tuple(cat_cols),
        pre_transfer=pre, rare_encoder=rare, scaler=scaler, projection_B=B,
        coef=coef, design_names=tuple(design_names), train_raw=train_raw,
        train_design=D_tr, diagnostics=diag,
    )


@dataclass
class FittedWithinRegimeRanker:
    model_id: str
    feature_columns: tuple[str, ...]
    coef_: np.ndarray
    diagnostics: dict[str, Any]

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if tuple(str(c) for c in X.columns) != self.feature_columns:
                raise M29ModelError("Within-regime ranker feature columns/order mismatch")
            M = X.to_numpy(dtype=float)
        else:
            M = np.asarray(X, dtype=float)
        if M.ndim != 2 or M.shape[1] != len(self.coef_) or not bool(np.isfinite(M).all()):
            raise M29ModelError("Within-regime ranker prediction input invalid")
        out = M @ self.coef_
        if not bool(np.isfinite(out).all()):
            raise M29ModelError("Within-regime ranker produced non-finite score")
        return np.asarray(out, dtype=float).reshape(-1)



def within_regime_objective_gradient(M: np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray, l2: float, w: np.ndarray) -> tuple[float, np.ndarray]:
    w = np.asarray(w, dtype=float).reshape(-1)
    scores = M @ w
    margins = scores[b_idx] - scores[a_idx]
    loss = float(np.mean(np.logaddexp(0.0, margins))) + 0.5 * float(l2) * float(w @ w)
    probs = expit(margins) / float(len(a_idx))
    accum_b = np.bincount(b_idx, weights=probs, minlength=M.shape[0])
    accum_a = np.bincount(a_idx, weights=probs, minlength=M.shape[0])
    grad = M.T @ (accum_b - accum_a) + float(l2) * w
    return loss, np.asarray(grad, dtype=float)

def fit_within_regime_ranking(
    X: pd.DataFrame | np.ndarray,
    targets: SurvivalTargets,
    regimes: Sequence[str],
    *,
    model_id: str = "M29_T04_WITHIN_TREATMENT_RANKING",
    l2: float = 1.0,
    max_iter: int = 400,
    ftol: float = 1e-13,
    gtol: float = 1e-8,
    maxls: int = 50,
) -> FittedWithinRegimeRanker:
    if isinstance(X, pd.DataFrame):
        feature_columns = tuple(str(c) for c in X.columns)
        M = X.to_numpy(dtype=float)
    else:
        feature_columns = tuple(f"f{j}" for j in range(np.asarray(X).shape[1]))
        M = np.asarray(X, dtype=float)
    ev = np.asarray(targets.event, dtype=int).reshape(-1)
    ti = np.asarray(targets.time, dtype=float).reshape(-1)
    reg = np.asarray([str(r) for r in regimes], dtype=object).reshape(-1)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0 or not bool(np.isfinite(M).all()):
        raise M29ModelError("Within-regime ranking feature matrix invalid")
    if len(ev) != M.shape[0] or len(ti) != M.shape[0] or len(reg) != M.shape[0]:
        raise M29ModelError("Within-regime ranking target length mismatch")
    a_all, b_all = build_comparable_pairs(ev, ti)
    eligible = (reg[a_all] == reg[b_all]) & (reg[a_all] != INCOMPLETE_REGIME) & (reg[b_all] != INCOMPLETE_REGIME)
    a_idx = a_all[eligible].astype(np.int64)
    b_idx = b_all[eligible].astype(np.int64)
    if len(a_idx) == 0:
        raise M29ModelError("Within-regime ranking has zero eligible training pairs")
    if not np.isfinite(l2) or l2 < 0.0:
        raise M29ModelError("Invalid l2")

    def obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        loss, grad = within_regime_objective_gradient(M, a_idx, b_idx, float(l2), w)
        if not math.isfinite(loss) or not bool(np.isfinite(grad).all()):
            raise M29ModelError("Non-finite within-regime objective/gradient")
        return loss, grad

    result = minimize(
        obj_grad, np.zeros(M.shape[1], dtype=float), jac=True, method="L-BFGS-B",
        options={"maxiter": int(max_iter), "ftol": float(ftol), "gtol": float(gtol), "maxls": int(maxls)},
    )
    if not bool(result.success) or not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise M29ModelError(f"Within-regime ranking did not converge: {result.message}")
    coef = np.asarray(result.x, dtype=float)
    obj_final, grad_final = obj_grad(coef)
    grad_norm = float(np.linalg.norm(grad_final))
    if not np.isfinite(obj_final) or not np.isfinite(grad_norm):
        raise M29ModelError("Within-regime final objective invalid")
    diag = {
        "library": "m29_numpy_scipy_within_regime_pairwise_ranking",
        "objective": "mean softplus(r_j-r_i) over eligible same-complete-regime exact comparable pairs + 0.5*l2*||w||^2; normalized by total eligible training-pair count",
        "model_id": model_id, "feature_columns": list(feature_columns),
        "n_rows": int(M.shape[0]), "n_features": int(M.shape[1]),
        "all_comparable_training_pairs": int(len(a_all)),
        "eligible_within_complete_regime_training_pairs": int(len(a_idx)),
        "eligible_pair_fraction": float(len(a_idx) / max(1, len(a_all))),
        "l2": float(l2), "iterations": int(getattr(result, "nit", 0)),
        "optimizer_success": bool(result.success), "optimizer_message": str(result.message)[:200],
        "objective_value": float(obj_final), "gradient_l2_norm": grad_norm,
        "convergence_status": "converged",
        "coefficient_sha256": hashlib.sha256(np.ascontiguousarray(coef, dtype="<f8").tobytes()).hexdigest(),
        "prediction_scale": "linear risk score; higher = greater progression risk; no regime input at prediction",
    }
    return FittedWithinRegimeRanker(
        model_id=model_id, feature_columns=feature_columns, coef_=coef, diagnostics=diag,
    )


@dataclass
class FittedStratifiedEfronCox:
    feature_columns: tuple[str, ...]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    beta_std: np.ndarray
    penalizer: float
    strata: tuple[str, ...]
    diagnostics: dict[str, Any]

    @property
    def beta_raw(self) -> np.ndarray:
        return self.beta_std / self.feature_std

    def predict_linear(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise M29ModelError("Stratified Cox prediction requires DataFrame")
        if tuple(str(c) for c in X.columns) != self.feature_columns:
            raise M29ModelError("Stratified Cox prediction feature columns/order mismatch")
        vals = X.to_numpy(dtype=float)
        if vals.shape[1] != len(self.feature_columns) or not bool(np.isfinite(vals).all()):
            raise M29ModelError("Stratified Cox prediction features invalid")
        out = vals @ self.beta_raw
        if not bool(np.isfinite(out).all()):
            raise M29ModelError("Stratified Cox prediction non-finite")
        return np.asarray(out, dtype=float).reshape(-1)

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature_columns": list(self.feature_columns),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_std": [float(v) for v in self.feature_std],
            "beta_standardized": [float(v) for v in self.beta_std],
            "beta_raw_scale": [float(v) for v in self.beta_raw],
            "penalizer": float(self.penalizer), "strata": list(self.strata),
            "diagnostics": dict(self.diagnostics),
        }


def fit_stratified_efron_cox_generic(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    strata: Sequence[str],
    penalizer: float = 0.1,
    model_id: str = "M29_T03_TREATMENT_STRATIFIED_COX",
) -> FittedStratifiedEfronCox:
    if not isinstance(X_train, pd.DataFrame):
        raise M29ModelError("Stratified Cox X_train must be DataFrame")
    columns = tuple(str(c) for c in X_train.columns)
    X_raw = X_train.to_numpy(dtype=float)
    time = np.asarray(targets.time, dtype=float).reshape(-1)
    event = np.asarray(targets.event, dtype=int).reshape(-1)
    strata_arr = np.asarray([str(s) for s in strata], dtype=object).reshape(-1)
    n, d = X_raw.shape
    if len(time) != n or len(event) != n or len(strata_arr) != n or n == 0 or d == 0:
        raise M29ModelError("Stratified Cox input length mismatch")
    if not bool(np.isfinite(X_raw).all()) or not bool(np.isfinite(time).all()):
        raise M29ModelError("Stratified Cox input non-finite")
    if not bool(np.isin(event, [0, 1]).all()):
        raise M29ModelError("Stratified Cox event invalid")
    if not np.isfinite(penalizer) or penalizer < 0.0:
        raise M29ModelError("Stratified Cox penalizer invalid")
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0, ddof=1)
    if bool((~np.isfinite(std)).any()) or bool((std <= 0.0).any()):
        raise M29ModelError("Stratified Cox has zero/non-finite variance feature")
    X_std = (X_raw - mean) / std
    unique_strata = sorted(pd.unique(strata_arr).tolist())
    strata_counts: dict[str, dict[str, Any]] = {}
    active_strata = []
    inactive_strata = []
    for s in unique_strata:
        idx = np.where(strata_arr == s)[0]
        ev = int(event[idx].sum())
        rec = {"n": int(len(idx)), "events": ev, "censored": int(len(idx) - ev)}
        strata_counts[s] = rec
        if ev > 0:
            active_strata.append(s)
        else:
            inactive_strata.append(s)
    if not active_strata:
        raise M29ModelError("Stratified Cox has no active stratum with events")
    beta = np.zeros(d, dtype=float)
    step_sizer = _StepSizer(_DEFAULT_STEP_SIZE)
    current_step = step_sizer.next()
    delta = np.zeros(d, dtype=float)
    prev_ll = 0.0
    success = False
    iterations = 0
    norm_delta = float("inf")
    ll_ = 0.0
    hessian_final = np.zeros((d, d), dtype=float)
    gradient_final = np.zeros(d, dtype=float)
    while True:
        beta = beta + current_step * delta
        iterations += 1
        hessian = np.zeros((d, d), dtype=float)
        gradient = np.zeros(d, dtype=float)
        ll_ = 0.0
        for s in active_strata:
            idx = np.where(strata_arr == s)[0]
            order = np.lexsort((event[idx].astype(int), time[idx]))
            h, g, ll = _efron_values_batch(X_std[idx][order], time[idx][order], event[idx][order], beta)
            hessian += h
            gradient += g
            ll_ += float(ll)
        if penalizer > 0.0:
            ll_ -= float(n) * float(penalizer) * 0.5 * float(beta @ beta)
            gradient -= float(n) * float(penalizer) * beta
            hessian[np.diag_indices(d)] -= float(n) * float(penalizer)
        if not np.isfinite(ll_) or not bool(np.isfinite(gradient).all()) or not bool(np.isfinite(hessian).all()):
            raise M29ModelError("Stratified Cox non-finite likelihood/gradient/Hessian")
        hessian_final = hessian
        gradient_final = gradient
        try:
            inv_h_dot_g = _scipy_solve(-hessian, gradient, assume_a="pos", check_finite=False)
        except Exception as exc:
            raise M29ModelError(f"Stratified Cox Hessian solve failed: {type(exc).__name__}") from exc
        delta = np.asarray(inv_h_dot_g, dtype=float)
        if bool(np.isnan(delta).any()):
            raise M29ModelError("Stratified Cox Newton step NaN")
        norm_delta = float(np.linalg.norm(delta))
        newton_decrement = float(gradient @ inv_h_dot_g) / 2.0
        if norm_delta < _DEFAULT_PRECISION:
            success = True; break
        if prev_ll != 0.0 and abs(ll_ - prev_ll) / max(abs(prev_ll), 1e-300) < _DEFAULT_R_PRECISION:
            success = True; break
        if newton_decrement < _DEFAULT_PRECISION:
            success = True; break
        if iterations >= _DEFAULT_MAX_STEPS:
            break
        if current_step <= 1e-5:
            break
        if abs(ll_) < 1e-4 and norm_delta > 1.0:
            raise M29ModelError("Suspected complete separation in stratified Cox")
        prev_ll = ll_
        current_step = step_sizer.update(norm_delta).next()
    if not success or not bool(np.isfinite(beta).all()):
        raise M29ModelError(f"Stratified Cox did not converge within {iterations} iterations")
    try:
        cov_std = np.linalg.inv(-hessian_final)
        se_std = np.sqrt(np.maximum(np.diag(cov_std), 0.0))
    except Exception:
        cov_std = np.full((d, d), np.nan)
        se_std = np.full(d, np.nan)
    beta_raw = beta / std
    se_raw = se_std / std
    diagnostics = {
        "model_id": model_id, "solver": "m29_numpy_scipy_stratified_efron_cox_v1",
        "objective": "sum over strata of Efron partial log-likelihood + 0.5*n*penalizer*||beta_std||^2",
        "convergence_status": "converged", "iterations": int(iterations),
        "log_likelihood_penalized": float(ll_),
        "gradient_max_abs_final": float(np.max(np.abs(gradient_final))) if len(gradient_final) else 0.0,
        "penalizer": float(penalizer), "n_rows": int(n), "n_events": int(event.sum()),
        "n_strata_total": len(unique_strata), "n_strata_active": len(active_strata),
        "active_strata": active_strata, "empty_event_strata_skipped": inactive_strata,
        "stratum_counts": strata_counts,
        "standardization": "outer-training feature mean/std ddof=1; penalty on standardized beta scaled by n",
        "prediction_semantics": "risk = X_raw @ beta_raw; higher = earlier progression risk; no stratum baseline hazard or intercept added at prediction",
        "coefficient_standard_error_raw": [float(v) for v in se_raw],
        "coefficient_standard_error_standardized": [float(v) for v in se_std],
        "feature_columns": list(columns),
        "feature_mean": [float(v) for v in mean], "feature_std": [float(v) for v in std],
        "beta_standardized": [float(v) for v in beta], "beta_raw_scale": [float(v) for v in beta_raw],
    }
    return FittedStratifiedEfronCox(
        feature_columns=columns, feature_mean=mean, feature_std=std,
        beta_std=beta, penalizer=float(penalizer),
        strata=tuple(unique_strata), diagnostics=diagnostics,
    )


@dataclass
class FittedTreatmentOnlyCox:
    model: Any
    feature_columns: tuple[str, ...]
    train_medians: dict[str, float]
    diagnostics: dict[str, Any]

    def predict_log_hazard(self, X: pd.DataFrame) -> np.ndarray:
        if tuple(str(c) for c in X.columns) != self.feature_columns:
            raise M29ModelError("Treatment-only Cox feature columns mismatch")
        filled = X.copy(deep=True)
        for c in self.feature_columns:
            filled[c] = pd.to_numeric(filled[c], errors="coerce").fillna(self.train_medians[c]).astype(float)
        out = self.model.estimator.predict_log_partial_hazard(filled).to_numpy(dtype=float)
        if not bool(np.isfinite(out).all()):
            raise M29ModelError("Treatment-only Cox non-finite prediction")
        return out


def fit_treatment_only_cox(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    penalizer: float = 0.1,
) -> FittedTreatmentOnlyCox:
    cols = tuple(str(c) for c in X_train.columns)
    if cols != TREATMENT_INDICATORS:
        raise M29ModelError("Treatment-only diagnostic requires exact four THERAPY1-4 indicators")
    filled = X_train.copy(deep=True)
    medians = {}
    for c in cols:
        vals = pd.to_numeric(filled[c], errors="coerce").astype(float)
        med = float(vals.median())
        if not np.isfinite(med):
            med = 0.0
        medians[c] = med
        filled[c] = vals.fillna(med)
    model = fit_ridge_cox_numpy(
        filled, targets, model_id="M29_TREATMENT_ONLY_DIAGNOSTIC",
        config_id="M29_TREATMENT_ONLY_DIAGNOSTIC_FIXED", penalizer=float(penalizer),
    )
    return FittedTreatmentOnlyCox(
        model=model, feature_columns=cols, train_medians=medians,
        diagnostics={"selectable": False, "features": list(cols), "penalizer": float(penalizer),
                      "model_diagnostics": dict(model.diagnostics), "train_medians": medians},
    )


def fit_regime_only_shrinkage(
    context: Any,
    train_ids: Sequence[str],
    targets: SurvivalTargets,
    *,
    penalizer: float = 0.1,
) -> tuple[FittedStratifiedEfronCox, tuple[str, ...]]:
    ids = [str(p) for p in train_ids]
    codes = [context.regime_codes[context.dev_ids.index(p)] for p in ids]
    regimes_present = sorted({c for c in codes if c != INCOMPLETE_REGIME})
    if not regimes_present:
        raise M29ModelError("Regime-only diagnostic has no complete regimes")
    cols = [f"regime_{r}" for r in regimes_present]
    X = pd.DataFrame({col: [1.0 if c == r else 0.0 for c in codes] for col, r in zip(cols, regimes_present)})
    has_incomplete = any(c == INCOMPLETE_REGIME for c in codes)
    if has_incomplete:
        cols.append("regime_INCOMPLETE")
        X["regime_INCOMPLETE"] = [1.0 if c == INCOMPLETE_REGIME else 0.0 for c in codes]
    keep = [c for c in X.columns if float(X[c].std(ddof=1)) > 1e-12]
    if not keep:
        raise M29ModelError("Regime-only diagnostic all indicator columns constant")
    X = X.loc[:, keep]
    model = fit_stratified_efron_cox_generic(
        X, targets, strata=["ALL"] * len(ids), penalizer=penalizer,
        model_id="M29_REGIME_ONLY_SHRINKAGE_DIAGNOSTIC",
    )
    return model, tuple(keep)


def predict_neutral_ab(
    fitted: FittedNeutralAB,
    context: Any,
    *,
    compact: pd.DataFrame,
    raw_main: pd.DataFrame,
    ids: Sequence[str],
    scenario_tag: str = "clean",
) -> dict[str, np.ndarray]:
    qids = [str(p) for p in ids]
    X_compact = fitted.pre_compact.transform(compact.reset_index(drop=True)).reset_index(drop=True)
    if scenario_tag == "S03_input_ablation":
        X_compact = fitted.pre_compact.ablate_acquisition_inputs(X_compact).reset_index(drop=True)
    raw_a = np.asarray(fitted.model_a.predict(X_compact), dtype=float).reshape(-1)
    a_norm = np.asarray(fitted.norm_a.transform(raw_a), dtype=float).reshape(-1)
    table = parse_toxicity_raw_main(raw_main.reset_index(drop=True), qids)
    blocks = fitted.tox_factory.compute_blocks(table)
    burden = blocks["burden"].reset_index(drop=True)
    raw_b2 = pd.concat([compact.reset_index(drop=True), burden], axis=1)
    X_b2 = fitted.pre_b2.transform(raw_b2).reset_index(drop=True)
    if scenario_tag == "S03_input_ablation":
        X_b2 = fitted.pre_b2.ablate_acquisition_inputs(X_b2).reset_index(drop=True)
    b2_raw = np.asarray(fitted.model_b2.predict(X_b2), dtype=float).reshape(-1)
    b2_norm = np.asarray(fitted.norm_b2.transform(b2_raw), dtype=float).reshape(-1)
    if len(a_norm) != len(qids) or len(b2_norm) != len(qids) or not bool(np.isfinite(a_norm).all()) or not bool(np.isfinite(b2_norm).all()):
        raise M29ModelError("Neutral A/B prediction invalid")
    return {"A0_raw": raw_a, "A0_norm": a_norm, "B2_raw": b2_raw, "B2_norm": b2_norm}


def predict_neutral_c7(
    fitted: FittedNeutralC7,
    context: Any,
    *,
    transfer: pd.DataFrame,
    ids: Sequence[str],
    scenario_tag: str = "clean",
) -> tuple[np.ndarray, np.ndarray]:
    cols = list(fitted.transfer_columns)
    frame = transfer.reset_index(drop=True).loc[:, cols].reset_index(drop=True)
    X = fitted.pre_transfer.transform(frame).reset_index(drop=True)
    if scenario_tag == "S03_input_ablation":
        X = fitted.pre_transfer.ablate_acquisition_inputs(X).reset_index(drop=True)
    X_arr = X.to_numpy(dtype=np.float64)
    D = np.concatenate([X_arr, X_arr @ fitted.projection_B], axis=1)
    raw = D @ fitted.coef
    if len(raw) != len(ids) or not bool(np.isfinite(raw).all()):
        raise M29ModelError("Neutral C7 prediction invalid")
    return raw, D
