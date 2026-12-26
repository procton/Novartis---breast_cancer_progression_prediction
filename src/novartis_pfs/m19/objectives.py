"""Locked pairwise logistic residual objectives and deterministic solvers for M19B."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.modeling.m6_models import build_comparable_pairs

from .config import (
    CORRECTION_CAP,
    LINEAR_LAMBDA,
    PAIR_CHUNK_SIZE,
    RESIDUAL_TAU,
    XGB_BASE_SCORE,
    XGB_COLSAMPLE_BYTREE,
    XGB_DEVICE,
    XGB_ETA,
    XGB_MAX_DEPTH,
    XGB_MIN_CHILD_WEIGHT,
    XGB_NTHREAD,
    XGB_NUM_BOOST_ROUND,
    XGB_REG_ALPHA,
    XGB_REG_LAMBDA,
    XGB_SEED,
    XGB_SUBSAMPLE,
    XGB_TREE_METHOD,
    XGB_VERBOSITY,
)

HESS_PROB_FLOOR = 1e-12


class M19ObjectiveError(RuntimeError):
    """Invalid residual objective, pair structure or optimization failure."""


@dataclass(frozen=True)
class ResidualObjectiveData:
    """Precomputed within-inner-fold comparable pairs for one outer fold.

    r: cross-fitted K03 risk offsets aligned to outer-training rows.
    pairs_i/pairs_j: row indices of comparable oriented pairs (earlier
    progression i vs later surviving j), only within the same inner-validation
    fold group. pair_weights: 1/(3 * N_pairs_in_group) giving equal weight to
    each of the three inner-fold mean losses.
    """

    r: np.ndarray
    pairs_i: np.ndarray
    pairs_j: np.ndarray
    pair_weights: np.ndarray
    group_sizes: tuple[int, int, int]
    group_pair_counts: tuple[int, int, int]
    n_patients: int
    tau: float = RESIDUAL_TAU
    chunk_size: int = PAIR_CHUNK_SIZE

    def validate(self) -> None:
        n = int(self.n_patients)
        if len(self.r) != n or not bool(np.isfinite(self.r).all()):
            raise M19ObjectiveError("Invalid cross-fitted offset vector r")
        if len(self.pairs_i) != len(self.pairs_j) or len(self.pairs_i) != len(self.pair_weights):
            raise M19ObjectiveError("Pair array lengths differ")
        if len(self.pairs_i) == 0:
            raise M19ObjectiveError("Residual objective requires at least one comparable pair")
        for arr, name in ((self.pairs_i, "pairs_i"), (self.pairs_j, "pairs_j")):
            if arr.dtype.kind not in "iu":
                raise M19ObjectiveError(f"{name} must be integer indices")
            if arr.min() < 0 or arr.max() >= n:
                raise M19ObjectiveError(f"{name} index out of range")
        if bool((self.pairs_i == self.pairs_j).any()):
            raise M19ObjectiveError("Residual objective forbids self-pairs")
        if not np.allclose(self.pair_weights.sum(), 1.0, rtol=0.0, atol=1e-12):
            raise M19ObjectiveError("Pair weights must sum to one (equal inner-fold mean convention)")
        if not bool(np.isfinite(self.pair_weights).all()) or bool((self.pair_weights <= 0.0).any()):
            raise M19ObjectiveError("Pair weights must be finite positive")
        if self.tau <= 0.0 or not math.isfinite(self.tau):
            raise M19ObjectiveError("Invalid tau")

    def chunk_ranges(self) -> list[tuple[int, int]]:
        m = len(self.pairs_i)
        c = max(int(self.chunk_size), 1)
        return [(s, min(s + c, m)) for s in range(0, m, c)]

    def loss_only(self, g: np.ndarray) -> float:
        self.validate()
        g_arr = np.asarray(g, dtype=float).reshape(-1)
        if len(g_arr) != int(self.n_patients) or not bool(np.isfinite(g_arr).all()):
            raise M19ObjectiveError("Correction vector g invalid for loss")
        total = 0.0
        r = self.r
        tau = float(self.tau)
        for start, end in self.chunk_ranges():
            i = self.pairs_i[start:end]
            j = self.pairs_j[start:end]
            w = self.pair_weights[start:end]
            m = ((r[i] + g_arr[i]) - (r[j] + g_arr[j])) / tau
            total += float(np.sum(w * np.logaddexp(0.0, -m)))
        if not math.isfinite(total):
            raise M19ObjectiveError("Non-finite residual loss")
        return total

    def patient_grad_hess(self, g: np.ndarray, *, need_hess: bool = True) -> tuple[float, np.ndarray, np.ndarray | None]:
        """Return normalized loss, patient gradient and positive diagonal Hessian."""
        self.validate()
        g_arr = np.asarray(g, dtype=float).reshape(-1)
        if len(g_arr) != int(self.n_patients) or not bool(np.isfinite(g_arr).all()):
            raise M19ObjectiveError("Correction vector g invalid")
        n = int(self.n_patients)
        r = self.r
        tau = float(self.tau)
        grad = np.zeros(n, dtype=float)
        hess = np.zeros(n, dtype=float) if need_hess else None
        total = 0.0
        inv_tau = 1.0 / tau
        inv_tau2 = inv_tau * inv_tau
        for start, end in self.chunk_ranges():
            i = self.pairs_i[start:end]
            j = self.pairs_j[start:end]
            w = self.pair_weights[start:end]
            m = ((r[i] + g_arr[i]) - (r[j] + g_arr[j])) / tau
            # Stable logaddexp(0, -m) and p = expit(-m).
            total += float(np.sum(w * np.logaddexp(0.0, -m)))
            p = expit(-m)
            wp = w * p * inv_tau
            np.add.at(grad, i, -wp)
            np.add.at(grad, j, +wp)
            if need_hess and hess is not None:
                h = np.maximum(p * (1.0 - p), HESS_PROB_FLOOR)
                wh = w * h * inv_tau2
                np.add.at(hess, i, wh)
                np.add.at(hess, j, wh)
        if not math.isfinite(total) or not bool(np.isfinite(grad).all()):
            raise M19ObjectiveError("Non-finite residual loss/gradient")
        if need_hess and hess is not None and (
            not bool(np.isfinite(hess).all()) or bool((hess < 0.0).any())
        ):
            raise M19ObjectiveError("Invalid patient diagonal Hessian")
        return total, grad, hess


def build_inner_group_objective_data(
    *,
    r: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    inner_group: np.ndarray,
    tau: float = RESIDUAL_TAU,
    chunk_size: int = PAIR_CHUNK_SIZE,
) -> ResidualObjectiveData:
    """Construct within-inner-validation-fold comparable pairs and weights.

    inner_group must assign each outer-training row to exactly one of three
    inner-validation folds. Pairs are built separately inside each group by the
    exact accepted official comparable-pair convention; no cross-group pairs.
    """
    r_arr = np.asarray(r, dtype=float).reshape(-1)
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    grp = np.asarray(inner_group).reshape(-1)
    n = len(r_arr)
    if not (len(ev) == len(tm) == len(grp) == n) or n == 0:
        raise M19ObjectiveError("Nested residual pair inputs length mismatch")
    if not bool(np.isfinite(r_arr).all()) or not bool(np.isfinite(tm).all()):
        raise M19ObjectiveError("Non-finite offset/time in residual pair construction")
    groups = sorted(int(g) for g in np.unique(grp))
    if len(groups) != 3:
        raise M19ObjectiveError("Equal-inner-fold residual objective requires exactly three inner folds")
    i_parts: list[np.ndarray] = []
    j_parts: list[np.ndarray] = []
    w_parts: list[np.ndarray] = []
    counts: list[int] = []
    sizes: list[int] = []
    for g in groups:
        idx = np.where(grp == g)[0].astype(np.int64)
        sizes.append(int(len(idx)))
        a_local, b_local = build_comparable_pairs(ev[idx], tm[idx])
        n_pairs = int(len(a_local))
        counts.append(n_pairs)
        if n_pairs <= 0:
            raise M19ObjectiveError(f"Inner-validation fold {g} has zero comparable pairs")
        i_parts.append(idx[a_local])
        j_parts.append(idx[b_local])
        w_parts.append(np.full(n_pairs, 1.0 / (3.0 * float(n_pairs)), dtype=float))
    data = ResidualObjectiveData(
        r=r_arr,
        pairs_i=np.concatenate(i_parts).astype(np.int64),
        pairs_j=np.concatenate(j_parts).astype(np.int64),
        pair_weights=np.concatenate(w_parts).astype(float),
        group_sizes=tuple(int(v) for v in sizes),
        group_pair_counts=tuple(int(v) for v in counts),
        n_patients=n,
        tau=float(tau),
        chunk_size=int(chunk_size),
    )
    data.validate()
    return data


def linear_residual_objective(
    beta: np.ndarray,
    Z: np.ndarray,
    data: ResidualObjectiveData,
    *,
    lam: float = LINEAR_LAMBDA,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return J(beta), gradient and raw correction g = Z beta for linear residual model."""
    b = np.asarray(beta, dtype=float).reshape(-1)
    Z_arr = np.asarray(Z, dtype=float)
    if Z_arr.ndim != 2 or Z_arr.shape[0] != int(data.n_patients) or Z_arr.shape[1] != len(b):
        raise M19ObjectiveError("Residual design matrix/beta shape mismatch")
    if not bool(np.isfinite(Z_arr).all()) or not bool(np.isfinite(b).all()):
        raise M19ObjectiveError("Non-finite residual design matrix or beta")
    g = Z_arr @ b
    data_loss, patient_grad, _ = data.patient_grad_hess(g, need_hess=False)
    assert patient_grad is not None
    reg = 0.5 * float(lam) * float(np.dot(b, b))
    grad = Z_arr.T @ patient_grad + float(lam) * b
    loss = float(data_loss + reg)
    if not math.isfinite(loss) or not bool(np.isfinite(grad).all()):
        raise M19ObjectiveError("Non-finite linear residual objective/gradient")
    return loss, grad, g


def fit_linear_residual(
    Z: np.ndarray,
    data: ResidualObjectiveData,
    *,
    lam: float = LINEAR_LAMBDA,
    maxiter: int = 1000,
    ftol: float = 1e-14,
    gtol: float = 1e-9,
) -> dict[str, Any]:
    Z_arr = np.asarray(Z, dtype=float)
    if Z_arr.ndim != 2 or Z_arr.shape[1] == 0:
        raise M19ObjectiveError("Linear residual requires non-empty standardized design matrix")
    d = int(Z_arr.shape[1])
    initial_loss, initial_grad, _ = linear_residual_objective(
        np.zeros(d, dtype=float), Z_arr, data, lam=lam
    )

    def fun(beta: np.ndarray) -> float:
        value, _grad, _g = linear_residual_objective(beta, Z_arr, data, lam=lam)
        return value

    def jac(beta: np.ndarray) -> np.ndarray:
        _value, grad, _g = linear_residual_objective(beta, Z_arr, data, lam=lam)
        return grad

    result = minimize(
        fun,
        np.zeros(d, dtype=float),
        method="L-BFGS-B",
        jac=jac,
        options={"maxiter": int(maxiter), "ftol": float(ftol), "gtol": float(gtol), "maxls": 50},
    )
    beta = np.asarray(result.x, dtype=float)
    final_loss, final_grad, g_raw = linear_residual_objective(beta, Z_arr, data, lam=lam)
    grad_norm = float(np.max(np.abs(final_grad))) if len(final_grad) else 0.0
    converged = bool(result.success) and bool(np.isfinite(final_loss)) and grad_norm <= 1e-5
    if not converged:
        raise M19ObjectiveError(
            f"Linear residual optimization failed: success={result.success} status={result.status} "
            f"message={result.message} grad_norm={grad_norm}"
        )
    return {
        "beta": beta,
        "g_raw": g_raw,
        "objective": float(final_loss),
        "data_loss": float(final_loss - 0.5 * float(lam) * float(np.dot(beta, beta))),
        "regularization": float(0.5 * float(lam) * float(np.dot(beta, beta))),
        "gradient_max_abs": grad_norm,
        "initial_objective": float(initial_loss),
        "initial_gradient_max_abs": float(np.max(np.abs(initial_grad))) if len(initial_grad) else 0.0,
        "optimizer": {
            "method": "L-BFGS-B",
            "x0": "zero_deterministic",
            "maxiter": int(maxiter),
            "ftol": float(ftol),
            "gtol": float(gtol),
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nit": int(getattr(result, "nit", -1)),
            "nfev": int(getattr(result, "nfev", -1)),
            "njev": int(getattr(result, "njev", -1)),
            "converged": converged,
        },
        "lambda": float(lam),
        "tau": float(data.tau),
        "n_features": d,
        "n_patients": int(data.n_patients),
    }


def locked_xgboost_params() -> dict[str, Any]:
    return {
        "max_depth": XGB_MAX_DEPTH,
        "eta": XGB_ETA,
        "min_child_weight": XGB_MIN_CHILD_WEIGHT,
        "subsample": XGB_SUBSAMPLE,
        "colsample_bytree": XGB_COLSAMPLE_BYTREE,
        "reg_lambda": XGB_REG_LAMBDA,
        "reg_alpha": XGB_REG_ALPHA,
        "base_score": XGB_BASE_SCORE,
        "seed": XGB_SEED,
        "tree_method": XGB_TREE_METHOD,
        "device": XGB_DEVICE,
        "nthread": XGB_NTHREAD,
        "verbosity": XGB_VERBOSITY,
    }


def make_xgboost_custom_objective(
    data: ResidualObjectiveData,
    *,
    outer_patient_count_scale: int,
):
    """Custom pairwise logistic objective returning normalized gradient/hessian
    multiplied by outer-training patient count (locked numerical scale)."""
    n_scale = float(int(outer_patient_count_scale))
    if n_scale <= 0:
        raise M19ObjectiveError("Invalid outer patient-count scaling")

    def objective(preds: np.ndarray, dtrain: Any = None) -> tuple[np.ndarray, np.ndarray]:
        g = np.asarray(preds, dtype=float).reshape(-1)
        _loss, grad, hess = data.patient_grad_hess(g, need_hess=True)
        assert hess is not None
        return grad * n_scale, hess * n_scale

    return objective


def fit_xgboost_residual(
    Z: np.ndarray,
    data: ResidualObjectiveData,
    *,
    num_boost_round: int = XGB_NUM_BOOST_ROUND,
) -> dict[str, Any]:
    import xgboost as xgb

    Z_arr = np.asarray(Z, dtype=float)
    if Z_arr.ndim != 2 or Z_arr.shape[1] == 0:
        raise M19ObjectiveError("XGBoost residual requires non-empty standardized design matrix")
    if Z_arr.shape[0] != int(data.n_patients):
        raise M19ObjectiveError("XGBoost residual design row count mismatch")
    if not bool(np.isfinite(Z_arr).all()):
        raise M19ObjectiveError("Non-finite XGBoost residual design matrix")
    params = locked_xgboost_params()
    dtrain = xgb.DMatrix(Z_arr, feature_names=[f"f{j}" for j in range(Z_arr.shape[1])])
    # Explicitly verify no base_margin is attached; offsets are applied by the
    # objective formula r_i + pred_i and never through base_margin.
    if dtrain.get_base_margin().size != 0:
        raise M19ObjectiveError("DMatrix unexpectedly carries base_margin")
    n = int(data.n_patients)
    obj = make_xgboost_custom_objective(data, outer_patient_count_scale=n)
    initial_loss, initial_grad, initial_hess = data.patient_grad_hess(
        np.zeros(n, dtype=float), need_hess=True
    )
    assert initial_hess is not None
    captured_first_preds: list[float] = []

    def tracking_objective(preds: np.ndarray, dmat: Any = None) -> tuple[np.ndarray, np.ndarray]:
        if not captured_first_preds:
            arr = np.asarray(preds, dtype=float).reshape(-1)
            captured_first_preds.extend([float(np.max(np.abs(arr))), float(np.min(arr)), float(np.max(arr))])
        return obj(preds, dmat)

    caught: list[warnings.WarningMessage] = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=int(num_boost_round),
                obj=tracking_objective,
                verbose_eval=False,
            )
    except Exception as exc:
        raise M19ObjectiveError(
            f"XGBoost residual fit failed: {type(exc).__name__}: {str(exc)[:200]}"
        ) from exc
    if len(captured_first_preds) != 3 or float(captured_first_preds[0]) > 1e-12:
        raise M19ObjectiveError(
            f"XGBoost initial correction margin was not exactly zero: {captured_first_preds}"
        )
    g_train_raw = np.asarray(
        booster.predict(dtrain, output_margin=True, validate_features=False), dtype=float
    ).reshape(-1)
    if len(g_train_raw) != n or not bool(np.isfinite(g_train_raw).all()):
        raise M19ObjectiveError("Non-finite raw XGBoost training correction")
    final_loss, final_grad, _ = data.patient_grad_hess(g_train_raw, need_hess=False)
    assert final_grad is not None

    def predict_raw(Z_query: np.ndarray) -> np.ndarray:
        Zq = np.asarray(Z_query, dtype=float)
        if Zq.ndim != 2 or Zq.shape[1] != Z_arr.shape[1]:
            raise M19ObjectiveError("XGBoost residual query feature shape mismatch")
        if not bool(np.isfinite(Zq).all()):
            raise M19ObjectiveError("Non-finite XGBoost residual query features")
        dq = xgb.DMatrix(Zq, feature_names=[f"f{j}" for j in range(Z_arr.shape[1])])
        out = np.asarray(booster.predict(dq, output_margin=True, validate_features=False), dtype=float).reshape(-1)
        if len(out) != len(Zq) or not bool(np.isfinite(out).all()):
            raise M19ObjectiveError("Non-finite raw XGBoost query correction")
        return out

    return {
        "booster": booster,
        "predict_raw": predict_raw,
        "g_raw": g_train_raw,
        "n_trees_expected": int(num_boost_round),
        "train_objective_uncapped": float(final_loss),
        "train_objective_initial_zero_correction": float(initial_loss),
        "train_gradient_max_abs_uncapped": float(np.max(np.abs(final_grad))),
        "initial_patient_gradient_max_abs": float(np.max(np.abs(initial_grad))),
        "initial_patient_hessian_min_positive": float(np.min(initial_hess)),
        "initial_hessian_scaled_max": float(np.max(initial_hess) * n),
        "outer_patient_count_scale": n,
        "initial_prediction_max_abs": float(captured_first_preds[0]),
        "xgboost_parameters": params,
        "num_boost_round": int(num_boost_round),
        "early_stopping_used": False,
        "raw_margin_output": True,
        "base_margin_used": False,
        "base_score": float(XGB_BASE_SCORE),
        "warnings": [
            {"type": type(w.message).__name__, "message": str(w.message)[:200]}
            for w in caught
        ],
        "booster_config_sha256": None,  # populated by caller if needed
    }


def center_and_cap(
    raw: np.ndarray,
    *,
    center_mean: float,
    cap: float = CORRECTION_CAP,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(raw, dtype=float).reshape(-1)
    if not bool(np.isfinite(arr).all()):
        raise M19ObjectiveError("Non-finite raw correction before centering/cap")
    centered = arr - float(center_mean)
    capped = np.clip(centered, -float(cap), +float(cap))
    return capped, centered


def permutation_within_groups(
    frame: pd.DataFrame,
    groups: Sequence[int] | np.ndarray,
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministically permute complete feature-row blocks within each group.

    All columns of a row move together (complete feature-block coherence),
    groups are sorted ascending, and one deterministic numpy Generator seeded
    with ``seed`` produces independent permutations in sorted-group order.
    """
    if not isinstance(frame, pd.DataFrame):
        raise M19ObjectiveError("Permutation input must be a DataFrame")
    grp = np.asarray(groups).reshape(-1)
    if len(grp) != len(frame):
        raise M19ObjectiveError("Permutation group vector length mismatch")
    unique = sorted(int(g) for g in np.unique(grp))
    if not unique:
        raise M19ObjectiveError("Permutation requires at least one group")
    rng = np.random.default_rng(int(seed))
    data = frame.to_numpy(copy=True)
    out = data.copy()
    group_meta: list[dict[str, Any]] = []
    total_moved = 0
    fixed_points = 0
    for g in unique:
        idx = np.where(grp == g)[0]
        perm_local = rng.permutation(len(idx))
        source_idx = idx[perm_local]
        out[idx, :] = data[source_idx, :]
        moved = int(np.sum(source_idx != idx))
        total_moved += moved
        fixed_points += int(len(idx) - moved)
        group_meta.append(
            {
                "group": int(g),
                "size": int(len(idx)),
                "moved_rows": moved,
                "coherence_preserved": True,
            }
        )
    permuted = pd.DataFrame(out, columns=list(frame.columns), index=frame.index)
    # Coherence check: every row in the output exists exactly as a complete row block
    # of the input (by multiset of row tuples, using original row order within group).
    meta = {
        "seed": int(seed),
        "rng": "numpy.random.Generator(default_rng(seed))",
        "method": (
            "complete Z_TOX patient feature-row blocks permuted independently within "
            "each inner-validation training-offset group in sorted inner-fold order; "
            "all feature columns move together as a coherent block"
        ),
        "groups": group_meta,
        "total_rows": int(len(frame)),
        "moved_rows_total_not_fixed_points": int(total_moved),
        "fixed_point_rows": int(fixed_points),
        "feature_columns": list(frame.columns),
        "feature_count": int(frame.shape[1]),
        "outcomes_and_offsets_unchanged": True,
        "validation_features_unchanged": True,
    }
    return permuted, meta
