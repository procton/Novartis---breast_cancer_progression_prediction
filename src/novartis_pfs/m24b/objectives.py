"""M24B robust pairwise survival objectives: H6-A, H6-B, H7, combined and H8.

All implementations preserve the accepted linear pairwise ranking conventions:
exact comparable pairs from build_comparable_pairs, mean softplus risk-margin loss
`mean(log(1+exp(-(s_i-s_j)))) = mean(logaddexp(0, s_j-s_i))`, accepted l2=1.0
penalty `0.5*l2*||w||^2`, and L-BFGS-B options matching accepted M6/M21.1 fits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.modeling.m6_models import build_comparable_pairs

from .config import (
    H6_ALPHA,
    H6_LAMBDA_DISPERSION,
    H6_TAU,
    H7_LAMBDA_CONSISTENCY,
    L2_LOCKED,
    SOLVER_OPTIONS,
)


class M24BObjectiveError(RuntimeError):
    """Invalid robust objective input, gradient, convergence or numerical state."""


@dataclass(frozen=True)
class GroupPairSpec:
    group_id: str
    a_idx: np.ndarray
    b_idx: np.ndarray
    n_patients: int
    events: int
    censored: int

    @property
    def n_pairs(self) -> int:
        return int(len(self.a_idx))


def pair_loss_grad(
    X: np.ndarray,
    w: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    *,
    pair_weights: np.ndarray | None = None,
    loss_scale: float = 1.0,
) -> tuple[float, np.ndarray]:
    M = np.asarray(X, dtype=np.float64)
    beta = np.asarray(w, dtype=np.float64).reshape(-1)
    a = np.asarray(a_idx, dtype=np.int64).reshape(-1)
    b = np.asarray(b_idx, dtype=np.int64).reshape(-1)
    if M.ndim != 2 or M.shape[1] != len(beta):
        raise M24BObjectiveError("Pairwise design/coefficient dimension mismatch")
    if len(a) == 0 or len(a) != len(b):
        raise M24BObjectiveError("Empty/invalid comparable pair index")
    scores = M @ beta
    margins = scores[b] - scores[a]
    pair_loss = np.logaddexp(0.0, margins)
    n = len(a)
    if pair_weights is None:
        loss = float(np.mean(pair_loss)) * float(loss_scale)
        probs = expit(margins) * (float(loss_scale) / float(n))
    else:
        pw = np.asarray(pair_weights, dtype=np.float64).reshape(-1)
        if len(pw) != n or not bool(np.isfinite(pw).all()) or bool((pw < 0.0).any()):
            raise M24BObjectiveError("Invalid pair weights")
        loss = float(np.dot(pw, pair_loss)) / float(n) * float(loss_scale)
        probs = expit(margins) * (pw / float(n)) * float(loss_scale)
    acc_b = np.bincount(b, weights=probs, minlength=M.shape[0])
    acc_a = np.bincount(a, weights=probs, minlength=M.shape[0])
    grad = M.T @ (acc_b - acc_a)
    if not np.isfinite(loss) or not bool(np.isfinite(grad).all()):
        raise M24BObjectiveError("Pairwise loss/gradient non-finite")
    return float(loss), np.asarray(grad, dtype=np.float64)


def consistency_penalty_matrix(
    clean_design: np.ndarray, transformed_designs: Sequence[np.ndarray]
) -> dict[str, Any]:
    """Return P=(1/K)*sum_k D_k^T D_k/n and exactness diagnostics."""
    X = np.asarray(clean_design, dtype=np.float64)
    if X.ndim != 2 or not bool(np.isfinite(X).all()):
        raise M24BObjectiveError("Clean design invalid for consistency penalty")
    if not transformed_designs:
        raise M24BObjectiveError("At least one transformed view is required")
    n, d = X.shape
    P = np.zeros((d, d), dtype=np.float64)
    max_abs_diff_direct_quadratic = 0.0
    traces = []
    for k, V in enumerate(transformed_designs):
        Vv = np.asarray(V, dtype=np.float64)
        if Vv.shape != X.shape or not bool(np.isfinite(Vv).all()):
            raise M24BObjectiveError(f"Transformed view {k} shape/value mismatch")
        D = X - Vv
        P += (D.T @ D) / float(n)
        traces.append(float(np.sum(D * D) / float(n)))
    P /= float(len(transformed_designs))
    P = 0.5 * (P + P.T)
    eig = np.linalg.eigvalsh(P)
    if float(eig[0]) < -1e-9 * max(1.0, float(eig[-1])):
        raise M24BObjectiveError(f"Consistency penalty not PSD: min eig {eig[0]}")
    if not bool(np.isfinite(P).all()):
        raise M24BObjectiveError("Consistency penalty non-finite")
    return {
        "P": P,
        "shape": [n, d],
        "trace": float(np.trace(P)),
        "mean_view_direct_norm_squared": float(np.mean(traces)),
        "view_traces": traces,
        "min_eigenvalue": float(eig[0]),
        "max_eigenvalue": float(eig[-1]),
        "rank": int(np.sum(eig > max(1e-12, 1e-10 * float(eig[-1])))),
        "psd_verified_tolerance": 1e-9 * max(1.0, float(eig[-1])),
    }


class RobustLinearObjective:
    """Convex (H6-A smooth max) pairwise objective with locked robust terms."""

    def __init__(
        self,
        X: np.ndarray,
        a_idx: np.ndarray,
        b_idx: np.ndarray,
        *,
        mode: str,
        l2: float = L2_LOCKED,
        groups: Sequence[GroupPairSpec] | None = None,
        alpha: float = H6_ALPHA,
        tau: float = H6_TAU,
        lambda_group: float = H6_LAMBDA_DISPERSION,
        consistency_P: np.ndarray | None = None,
        lambda_consistency: float = H7_LAMBDA_CONSISTENCY,
        pair_weights: np.ndarray | None = None,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        if self.X.ndim != 2 or self.X.shape[0] == 0 or self.X.shape[1] == 0:
            raise M24BObjectiveError("Objective X invalid")
        if not bool(np.isfinite(self.X).all()):
            raise M24BObjectiveError("Objective X non-finite")
        self.a_idx = np.asarray(a_idx, dtype=np.int64).reshape(-1)
        self.b_idx = np.asarray(b_idx, dtype=np.int64).reshape(-1)
        if len(self.a_idx) == 0 or len(self.a_idx) != len(self.b_idx):
            raise M24BObjectiveError("Objective comparable pairs invalid")
        self.mode = str(mode)
        if self.mode not in ("uniform", "h6a", "h6b", "h7", "h6a_h7", "h8"):
            raise M24BObjectiveError(f"Unknown robust objective mode: {self.mode}")
        self.l2 = float(l2)
        if not np.isfinite(self.l2) or self.l2 < 0.0:
            raise M24BObjectiveError("Invalid l2")
        self.alpha = float(alpha)
        self.tau = float(tau)
        self.lambda_group = float(lambda_group)
        self.lambda_consistency = float(lambda_consistency)
        self.groups = list(groups or [])
        self.consistency_P = None if consistency_P is None else np.asarray(consistency_P, dtype=np.float64)
        self.pair_weights = None if pair_weights is None else np.asarray(pair_weights, dtype=np.float64).reshape(-1)
        if self.consistency_P is not None:
            if self.consistency_P.shape != (self.X.shape[1], self.X.shape[1]):
                raise M24BObjectiveError("Consistency P dimension mismatch")
            if not bool(np.isfinite(self.consistency_P).all()):
                raise M24BObjectiveError("Consistency P non-finite")
        if self.pair_weights is not None:
            if len(self.pair_weights) != len(self.a_idx):
                raise M24BObjectiveError("Pair weight length mismatch")
            if not bool(np.isfinite(self.pair_weights).all()) or bool((self.pair_weights < 0.0).any()):
                raise M24BObjectiveError("Pair weights invalid")
            if abs(float(np.mean(self.pair_weights)) - 1.0) > 1e-9:
                raise M24BObjectiveError("Pair weights must have mean 1 (total mass preserved)")
        if self.mode in ("h6a", "h6a_h7"):
            if not (0.0 <= self.alpha <= 1.0) or self.tau <= 0.0:
                raise M24BObjectiveError("Invalid H6-A alpha/tau")
            if not self.groups:
                raise M24BObjectiveError("H6-A requires eligible groups; none provided")
            for g in self.groups:
                if g.n_pairs == 0:
                    raise M24BObjectiveError(f"Eligible group has no pairs: {g.group_id}")
        if self.mode == "h6b":
            if not (0.0 <= self.lambda_group <= 10.0):
                raise M24BObjectiveError("Invalid H6-B lambda_group")
            if len(self.groups) < 2:
                raise M24BObjectiveError("H6-B dispersion requires at least two eligible groups")
        if self.mode in ("h7", "h6a_h7"):
            if self.consistency_P is None:
                raise M24BObjectiveError("H7 consistency requires penalty matrix")
            if not np.isfinite(self.lambda_consistency) or self.lambda_consistency < 0.0:
                raise M24BObjectiveError("Invalid H7 lambda")

    def _global(self, w: np.ndarray) -> tuple[float, np.ndarray]:
        return pair_loss_grad(self.X, w, self.a_idx, self.b_idx)

    def _group_losses_grads(self, w: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        losses = []
        grads = []
        for g in self.groups:
            l, gr = pair_loss_grad(self.X, w, g.a_idx, g.b_idx)
            losses.append(l)
            grads.append(gr)
        return np.asarray(losses, dtype=np.float64), grads

    def group_weights(self, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.groups:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        losses = np.asarray([pair_loss_grad(self.X, w, g.a_idx, g.b_idx)[0] for g in self.groups], dtype=np.float64)
        max_l = float(losses.max())
        ex = np.exp((losses - max_l) / self.tau)
        sm = ex / float(np.sum(ex))
        return losses, sm

    def objective_gradient(self, w: np.ndarray) -> tuple[float, np.ndarray]:
        beta = np.asarray(w, dtype=np.float64).reshape(-1)
        if len(beta) != self.X.shape[1] or not bool(np.isfinite(beta).all()):
            raise M24BObjectiveError("Invalid coefficient vector")
        reg = 0.5 * self.l2 * float(beta @ beta)
        g_reg = self.l2 * beta
        if self.mode == "uniform":
            l, g = self._global(beta)
            return float(l + reg), g + g_reg
        if self.mode == "h8":
            l, g = pair_loss_grad(self.X, beta, self.a_idx, self.b_idx, pair_weights=self.pair_weights)
            return float(l + reg), g + g_reg
        l_g, g_g = self._global(beta)
        if self.mode in ("h6a", "h6a_h7"):
            losses, grads = self._group_losses_grads(beta)
            max_l = float(losses.max())
            ex = np.exp((losses - max_l) / self.tau)
            sum_ex = float(np.sum(ex))
            sm = ex / sum_ex
            robust = float(max_l + self.tau * np.log(sum_ex / float(len(losses))))
            g_robust = np.zeros_like(beta)
            for wt, gr in zip(sm, grads):
                g_robust += float(wt) * gr
            loss = (1.0 - self.alpha) * l_g + self.alpha * robust
            grad = (1.0 - self.alpha) * g_g + self.alpha * g_robust
        elif self.mode == "h6b":
            losses, grads = self._group_losses_grads(beta)
            mean_l = float(np.mean(losses))
            disp = float(np.mean((losses - mean_l) ** 2))
            g_disp = np.zeros_like(beta)
            for lv, gr in zip(losses, grads):
                g_disp += (2.0 * (float(lv) - mean_l) / float(len(losses))) * gr
            loss = l_g + self.lambda_group * disp
            grad = g_g + self.lambda_group * g_disp
        elif self.mode == "h7":
            cons = float(beta @ (self.consistency_P @ beta))
            loss = l_g + self.lambda_consistency * cons
            grad = g_g + self.lambda_consistency * (2.0 * (self.consistency_P @ beta))
        else:
            raise M24BObjectiveError(f"Unhandled mode: {self.mode}")
        if self.mode == "h6a_h7":
            cons = float(beta @ (self.consistency_P @ beta))
            loss = loss + self.lambda_consistency * cons
            grad = grad + self.lambda_consistency * (2.0 * (self.consistency_P @ beta))
        loss = float(loss + reg)
        grad = np.asarray(grad + g_reg, dtype=np.float64)
        if not np.isfinite(loss) or not bool(np.isfinite(grad).all()):
            raise M24BObjectiveError("Objective/gradient non-finite")
        return float(loss), grad

    def diagnostics(self, w: np.ndarray) -> dict[str, Any]:
        beta = np.asarray(w, dtype=np.float64).reshape(-1)
        value, grad = self.objective_gradient(beta)
        l_g, g_g = self._global(beta)
        reg = 0.5 * self.l2 * float(beta @ beta)
        group_rows = []
        losses_arr = np.zeros(0, dtype=np.float64)
        weights_arr = np.zeros(0, dtype=np.float64)
        disp = None
        max_group_loss = None
        min_group_loss = None
        if self.groups:
            losses, grads = self._group_losses_grads(beta)
            losses_arr = losses
            if self.mode in ("h6a", "h6a_h7"):
                max_l = float(losses.max())
                ex = np.exp((losses - max_l) / self.tau)
                weights_arr = ex / float(np.sum(ex))
            else:
                weights_arr = np.full(len(losses), 1.0 / float(len(losses)), dtype=np.float64)
            mean_l = float(np.mean(losses))
            disp = float(np.mean((losses - mean_l) ** 2))
            max_group_loss = float(losses.max())
            min_group_loss = float(losses.min())
            for i, g in enumerate(self.groups):
                group_rows.append({
                    "group_id": g.group_id,
                    "n_patients": int(g.n_patients),
                    "events": int(g.events),
                    "censored": int(g.censored),
                    "comparable_pairs": int(g.n_pairs),
                    "loss": float(losses[i]),
                    "robust_weight": float(weights_arr[i]),
                })
        cons = None
        if self.consistency_P is not None:
            cons = float(beta @ (self.consistency_P @ beta))
        # Effective global pair-weight diagnostics.
        if self.mode == "h8" and self.pair_weights is not None:
            pw = self.pair_weights
        else:
            pw = np.full(len(self.a_idx), 1.0 / float(len(self.a_idx)), dtype=np.float64)
        eff_n = float((pw.sum() ** 2) / np.sum(pw ** 2)) if np.sum(pw ** 2) > 0 else 0.0
        ess_frac = float(eff_n / len(pw)) if len(pw) else None
        # Patient influence: each pair contributes its pair weight to both endpoints.
        influence = np.bincount(self.a_idx, weights=pw, minlength=self.X.shape[0])
        influence += np.bincount(self.b_idx, weights=pw, minlength=self.X.shape[0])
        infl_sum = float(influence.sum())
        infl_sorted = np.sort(influence)
        infl_max = float(infl_sorted[-1]) if len(infl_sorted) else 0.0
        infl_top5_share = float(infl_sorted[-5:].sum() / infl_sum) if infl_sum > 0 and len(infl_sorted) >= 5 else None
        gini_num = np.sum((2.0 * np.arange(1, len(infl_sorted) + 1) - len(infl_sorted) - 1.0) * infl_sorted)
        gini = float(gini_num / (len(infl_sorted) * infl_sum)) if infl_sum > 0 and len(infl_sorted) > 1 else 0.0
        return {
            "mode": self.mode,
            "objective_value": float(value),
            "global_pair_loss": float(l_g),
            "regularization_penalty": float(reg),
            "l2": float(self.l2),
            "n_rows": int(self.X.shape[0]),
            "n_features": int(self.X.shape[1]),
            "n_comparable_pairs": int(len(self.a_idx)),
            "gradient_l2_norm": float(np.linalg.norm(grad)),
            "gradient_inf_norm": float(np.max(np.abs(grad))),
            "coef_l2_norm": float(np.linalg.norm(beta)),
            "coef_l1_norm": float(np.sum(np.abs(beta))),
            "coef_fingerprint": fingerprint_array(beta),
            "group_count": int(len(self.groups)),
            "groups": group_rows,
            "group_loss_mean": float(np.mean(losses_arr)) if len(losses_arr) else None,
            "group_loss_max": max_group_loss,
            "group_loss_min": min_group_loss,
            "group_loss_dispersion": disp,
            "group_robust_weights": [float(x) for x in weights_arr.tolist()],
            "group_effective_weight_ess_fraction": float(1.0 / (len(weights_arr) * np.sum(weights_arr ** 2))) if len(weights_arr) else None,
            "group_weight_normalized_sum": float(weights_arr.sum()) if len(weights_arr) else None,
            "consistency_penalty_value_wTPw": cons,
            "consistency_objective_contribution": (float(self.lambda_consistency * cons) if cons is not None else None),
            "lambda_consistency": float(self.lambda_consistency),
            "alpha": float(self.alpha) if self.mode in ("h6a", "h6a_h7") else None,
            "tau": float(self.tau) if self.mode in ("h6a", "h6a_h7") else None,
            "lambda_group": float(self.lambda_group) if self.mode == "h6b" else None,
            "pair_weight_mean": float(np.mean(pw)),
            "pair_weight_max": float(np.max(pw)),
            "pair_weight_min": float(np.min(pw)),
            "pair_weight_ess": eff_n,
            "pair_weight_ess_fraction_of_pairs": ess_frac,
            "patient_influence_max": infl_max,
            "patient_influence_top5_share": infl_top5_share,
            "patient_influence_gini": gini,
        }


def fingerprint_array(arr: np.ndarray) -> str:
    import hashlib
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    if not bool(np.isfinite(a).all()):
        raise M24BObjectiveError("Cannot fingerprint non-finite array")
    return hashlib.sha256(a.tobytes()).hexdigest()


@dataclass
class FittedRobustLinearRanker:
    model_id: str
    feature_columns: tuple[str, ...]
    coef_: np.ndarray
    objective_value: float
    gradient_norm: float
    diagnostics: dict[str, Any]
    objective: RobustLinearObjective

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if tuple(str(c) for c in X.columns) != self.feature_columns:
                raise M24BObjectiveError("Robust ranker prediction columns/order mismatch")
            M = X.to_numpy(dtype=np.float64)
        else:
            M = np.asarray(X, dtype=np.float64)
            if M.ndim != 2 or M.shape[1] != len(self.feature_columns):
                raise M24BObjectiveError("Robust ranker prediction matrix shape mismatch")
        if not bool(np.isfinite(M).all()):
            raise M24BObjectiveError("Robust ranker prediction input non-finite")
        out = M @ self.coef_
        if not bool(np.isfinite(out).all()):
            raise M24BObjectiveError("Robust ranker prediction non-finite")
        return np.asarray(out, dtype=np.float64).reshape(-1)


def fit_robust_linear_ranker(
    X: pd.DataFrame | np.ndarray,
    event: Sequence[int] | np.ndarray,
    time: Sequence[float] | np.ndarray,
    *,
    mode: str,
    model_id: str,
    groups: Sequence[GroupPairSpec] | None = None,
    consistency_P: np.ndarray | None = None,
    pair_weights: np.ndarray | None = None,
    l2: float = L2_LOCKED,
    alpha: float = H6_ALPHA,
    tau: float = H6_TAU,
    lambda_group: float = H6_LAMBDA_DISPERSION,
    lambda_consistency: float = H7_LAMBDA_CONSISTENCY,
    solver_options: Mapping[str, Any] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> FittedRobustLinearRanker:
    if isinstance(X, pd.DataFrame):
        cols = tuple(str(c) for c in X.columns)
        M = X.to_numpy(dtype=np.float64)
    else:
        M = np.asarray(X, dtype=np.float64)
        if feature_columns is None:
            raise M24BObjectiveError("feature_columns required for ndarray input")
        cols = tuple(str(c) for c in feature_columns)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        raise M24BObjectiveError("Robust ranker training matrix invalid")
    if not bool(np.isfinite(M).all()):
        raise M24BObjectiveError("Robust ranker training matrix non-finite")
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    if len(ev) != M.shape[0] or len(tm) != M.shape[0]:
        raise M24BObjectiveError("Training target length mismatch")
    a_idx, b_idx = build_comparable_pairs(ev, tm)
    if len(a_idx) == 0:
        raise M24BObjectiveError("No comparable training pairs")
    obj = RobustLinearObjective(
        M, a_idx, b_idx, mode=mode, l2=l2, groups=groups, alpha=alpha, tau=tau,
        lambda_group=lambda_group, consistency_P=consistency_P,
        lambda_consistency=lambda_consistency, pair_weights=pair_weights,
    )
    opts = dict(SOLVER_OPTIONS)
    if solver_options:
        opts.update(dict(solver_options))
    result = minimize(
        obj.objective_gradient,
        np.zeros(M.shape[1], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": int(opts["max_iter"]), "ftol": float(opts["ftol"]),
                 "gtol": float(opts["gtol"]), "maxls": int(opts["maxls"])},
    )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise M24BObjectiveError(f"Robust ranker non-finite optimizer output: {model_id}")
    w = np.asarray(result.x, dtype=np.float64)
    value, grad = obj.objective_gradient(w)
    grad_norm = float(np.linalg.norm(grad))
    converged = bool(result.success) and np.isfinite(value) and np.isfinite(grad_norm)
    if not converged:
        raise M24BObjectiveError(
            f"Robust ranker did not converge: {model_id}, mode={mode}, message={result.message}, grad={grad_norm}"
        )
    diag = obj.diagnostics(w)
    diag.update({
        "model_id": str(model_id),
        "optimizer_method": "L-BFGS-B",
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "iterations": int(getattr(result, "nit", 0)),
        "function_evaluations": int(getattr(result, "nfev", 0)),
        "objective_value": float(value),
        "gradient_l2_norm": grad_norm,
        "convergence_status": "converged",
        "solver_options": {"maxiter": int(opts["max_iter"]), "ftol": float(opts["ftol"]),
                           "gtol": float(opts["gtol"]), "maxls": int(opts["maxls"])},
        "l2": float(l2),
    })
    return FittedRobustLinearRanker(
        model_id=str(model_id), feature_columns=cols, coef_=w,
        objective_value=float(value), gradient_norm=grad_norm,
        diagnostics=diag, objective=obj,
    )


def build_group_pair_specs(
    *,
    domain_masks_train: Mapping[str, np.ndarray],
    eligible_domains: Sequence[str],
    event_train: np.ndarray,
    time_train: np.ndarray,
) -> tuple[list[GroupPairSpec], dict[str, Any]]:
    """Build within-group comparable pair indices for eligible training domains."""
    ev = np.asarray(event_train, dtype=int).reshape(-1)
    tm = np.asarray(time_train, dtype=float).reshape(-1)
    specs: list[GroupPairSpec] = []
    details = {}
    for d in eligible_domains:
        if d not in domain_masks_train:
            raise M24BObjectiveError(f"Eligible domain missing mask: {d}")
        mask = np.asarray(domain_masks_train[d], dtype=bool).reshape(-1)
        if len(mask) != len(ev):
            raise M24BObjectiveError(f"Domain mask length mismatch: {d}")
        local = np.flatnonzero(mask)
        e_d = ev[local]
        t_d = tm[local]
        n = int(len(local))
        events = int(e_d.sum())
        censored = int(n - events)
        if n > 0 and events > 0:
            a_l, b_l = build_comparable_pairs(e_d, t_d)
        else:
            a_l = np.zeros(0, dtype=np.int64)
            b_l = np.zeros(0, dtype=np.int64)
        spec = GroupPairSpec(
            group_id=str(d),
            a_idx=local[a_l].astype(np.int64),
            b_idx=local[b_l].astype(np.int64),
            n_patients=n, events=events, censored=censored,
        )
        specs.append(spec)
        details[d] = {
            "n_patients": n, "events": events, "censored": censored,
            "within_group_comparable_pairs": int(spec.n_pairs),
        }
    return specs, details


def compute_h8_pair_weights(
    *,
    train_ids: Sequence[str],
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    inner_group_values: np.ndarray,
    inner_component_scores: np.ndarray,
    low_margin_threshold: float,
    low_margin_weight: float,
    other_weight: float = 1.0,
) -> dict[str, Any]:
    """Compute H8 pair weights using strictly inner-cross-fitted A/B margins."""
    n = len(train_ids)
    a = np.asarray(a_idx, dtype=np.int64).reshape(-1)
    b = np.asarray(b_idx, dtype=np.int64).reshape(-1)
    groups = np.asarray(inner_group_values, dtype=int).reshape(-1)
    scores = np.asarray(inner_component_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != n or scores.shape[1] < 2:
        raise M24BObjectiveError("Inner crossfit component score matrix invalid")
    if len(groups) != n:
        raise M24BObjectiveError("Inner group value length mismatch")
    if not bool(np.isfinite(scores[:, :2]).all()):
        raise M24BObjectiveError("Inner crossfit A/B score non-finite")
    same_inner = groups[a] == groups[b]
    ab_avg = 0.5 * (scores[:, 0] + scores[:, 1])
    margin = np.abs(ab_avg[a] - ab_avg[b])
    low = same_inner & (margin < float(low_margin_threshold))
    raw_weights = np.where(low, float(low_margin_weight), float(other_weight))
    # Preserve total eligible pair-weight mass: mean weight = 1.
    weights = raw_weights * (float(len(raw_weights)) / float(raw_weights.sum()))
    if not bool(np.isfinite(weights).all()) or bool((weights <= 0.0).any()):
        raise M24BObjectiveError("Invalid H8 pair weights")
    return {
        "pair_weights": weights,
        "raw_weights": raw_weights,
        "low_mask": low,
        "same_inner_mask": same_inner,
        "margin": margin,
        "summary": {
            "n_pairs": int(len(a)),
            "same_inner_fold_pairs": int(same_inner.sum()),
            "cross_inner_fold_pairs": int((~same_inner).sum()),
            "low_margin_same_inner_pairs": int(low.sum()),
            "low_margin_pair_fraction": float(low.mean()) if len(low) else 0.0,
            "pair_weight_mean": float(np.mean(weights)),
            "pair_weight_min": float(np.min(weights)),
            "pair_weight_max": float(np.max(weights)),
            "pair_weight_sum": float(np.sum(weights)),
            "raw_weight_sum": float(np.sum(raw_weights)),
            "normalization_factor": float(len(raw_weights) / raw_weights.sum()),
            "ess_fraction": float((weights.sum() ** 2) / (len(weights) * np.sum(weights ** 2))),
            "inner_group_values_used": sorted(int(v) for v in np.unique(groups).tolist()),
            "threshold": float(low_margin_threshold),
            "low_weight_before_normalization": float(low_margin_weight),
            "other_weight_before_normalization": float(other_weight),
        },
    }
