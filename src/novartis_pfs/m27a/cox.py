"""Deterministic float64 Cox partial-likelihood engine for M27A.

Implements Breslow tied-event partial likelihood, analytical score and observed
information, damped Newton-Raphson with step-halving, deterministic structural
rank handling, nested LRT, efficient-score test and secondary Wald diagnostic.
No historical code is modified and no real patient data are accessed.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
from scipy.stats import chi2


class CoxError(ValueError):
    """Invalid Cox engine input or numerical failure."""


def _validate_survival(time: Any, event: Any) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(time, dtype=np.float64)
    e = np.asarray(event, dtype=np.float64)
    if t.ndim != 1 or e.ndim != 1 or t.shape != e.shape:
        raise CoxError("time and event must be one-dimensional arrays of equal length")
    if t.size == 0:
        raise CoxError("empty survival sample")
    if not np.all(np.isfinite(t)):
        raise CoxError("time contains non-finite values")
    if not np.all((e == 0.0) | (e == 1.0)):
        raise CoxError("event must contain only 0/1 values")
    return t, e.astype(np.int8)


def _validate_design(X: Any, n: int) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] != n:
        raise CoxError("design matrix must be 2-D with rows matching survival sample")
    if arr.shape[1] == 0:
        raise CoxError("design matrix must contain at least one column")
    if not np.all(np.isfinite(arr)):
        raise CoxError("design matrix contains non-finite values")
    return arr


@dataclass
class StructuralDesign:
    n: int
    p_input: int
    kept_indices: list[int]
    exclusions: list[dict[str, Any]]
    effective_rank: int
    condition_number: float | None
    max_vif: float | None
    near_collinear: bool
    scaled_condition_number: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def structural_design(
    X: Any,
    *,
    rank_tol: float = 1e-8,
    constant_tol: float = 1e-12,
    vif_flag: float = 1e4,
    condition_flag: float = 1e10,
) -> StructuralDesign:
    """Outcome-independent deterministic column retention and collinearity diagnostics.

    Columns are considered in their given order. Constant, duplicate and exact
    linear-dependence directions are excluded against previously retained columns.
    Near-collinear but identifiable columns are retained and flagged; no outcome
    information is used.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise CoxError("invalid design for structural rank")
    if not np.all(np.isfinite(arr)):
        raise CoxError("design contains non-finite values")
    n, p = arr.shape
    kept: list[int] = []
    exclusions: list[dict[str, Any]] = []
    basis_cols: list[np.ndarray] = []

    for j in range(p):
        col = arr[:, j]
        scale = max(1.0, float(np.max(np.abs(col))))
        if float(np.max(col) - np.min(col)) <= constant_tol * scale:
            exclusions.append({"input_index": int(j), "reason": "constant", "detail": "zero variance"})
            continue
        if not basis_cols:
            kept.append(j)
            basis_cols.append(col / max(1e-300, float(np.linalg.norm(col))))
            continue
        # Orthonormal basis of retained columns via pivoted QR for stability.
        B = np.column_stack(basis_cols)
        # Re-orthonormalize basis when needed.
        Q, _ = np.linalg.qr(B, mode="reduced")
        proj = Q @ (Q.T @ col)
        resid = col - proj
        col_norm = max(1e-300, float(np.linalg.norm(col)))
        resid_norm = float(np.linalg.norm(resid))
        if resid_norm <= rank_tol * col_norm:
            # Distinguish duplicate from general linear dependence.
            unit = col / col_norm
            max_corr = 0.0
            for idx in kept:
                other = arr[:, idx]
                denom = max(1e-300, float(np.linalg.norm(other)) * col_norm)
                max_corr = max(max_corr, abs(float(other @ col) / denom))
            reason = "duplicate" if max_corr > 1.0 - 1e-10 else "linear_dependence"
            exclusions.append(
                {
                    "input_index": int(j),
                    "reason": reason,
                    "detail": f"residual_norm_ratio={resid_norm / col_norm:.3e}",
                    "max_abs_normalized_correlation_with_retained": float(max_corr),
                }
            )
            continue
        kept.append(j)
        basis_cols.append(resid / resid_norm)

    cond = None
    scaled_cond = None
    max_vif = None
    near = False
    if kept:
        Xk = arr[:, kept]
        # Scaled (unit-norm column) condition number is scale invariant.
        norms = np.linalg.norm(Xk, axis=0)
        Xs = Xk / np.maximum(norms, 1e-300)
        sv = np.linalg.svd(Xs, compute_uv=False)
        if sv.size and sv[-1] > 0:
            cond = float(sv[0] / sv[-1])
            scaled_cond = cond
            near = max(near, cond > condition_flag)
        else:
            scaled_cond = float("inf")
            near = True
        # VIF on centered correlation-like Gram where nonconstant.
        if len(kept) > 1:
            centered = Xk - Xk.mean(axis=0, keepdims=True)
            sd = centered.std(axis=0)
            if np.all(sd > 0):
                corr = np.corrcoef(centered, rowvar=False)
                try:
                    vif = np.diag(np.linalg.inv(corr))
                    max_vif = float(np.max(vif))
                    near = near or (not np.isfinite(max_vif)) or max_vif > vif_flag
                except np.linalg.LinAlgError:
                    max_vif = float("inf")
                    near = True
            else:
                max_vif = float("inf")
                near = True
        else:
            max_vif = 1.0
    return StructuralDesign(
        n=int(n),
        p_input=int(p),
        kept_indices=[int(i) for i in kept],
        exclusions=exclusions,
        effective_rank=len(kept),
        condition_number=cond,
        max_vif=max_vif,
        near_collinear=bool(near),
        scaled_condition_number=scaled_cond,
    )


def _prepare_risk_set(time: np.ndarray, event: np.ndarray) -> dict[str, Any]:
    order = np.argsort(time, kind="mergesort")
    ts = time[order]
    es = event[order].astype(bool)
    ut, first = np.unique(ts, return_index=True)
    grp = np.searchsorted(ut, ts)
    event_pos = np.flatnonzero(es)
    risk_start_for_event = first[grp[event_pos]]
    return {
        "order": order,
        "time_sorted": ts,
        "event_sorted": es,
        "unique_times": ut,
        "first": first,
        "grp": grp,
        "event_pos": event_pos,
        "event_risk_start": risk_start_for_event,
        "n_events": int(event_pos.size),
    }


def _ll_grad_info_sorted(
    Xs: np.ndarray,
    beta: np.ndarray,
    cache: dict[str, Any],
    *,
    need_derivatives: bool = True,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Breslow log-likelihood, score and observed information on sorted risk sets."""
    etas = Xs @ beta
    if not np.all(np.isfinite(etas)):
        raise CoxError("non-finite linear predictor")
    max_eta = float(np.max(etas))
    min_eta = float(np.min(etas))
    # Large-range fallback: rescale group-by-group from right to left so that
    # each risk-set sum is represented relative to its own suffix maximum.
    if max_eta - min_eta > 600.0:
        ut = cache["unique_times"]
        first = cache["first"]
        es = cache["event_sorted"]
        n = etas.size
        p = Xs.shape[1]
        S0 = 0.0
        S1 = np.zeros(p, dtype=np.float64)
        S2 = np.zeros((p, p), dtype=np.float64)
        running_max = -np.inf
        ll_total = 0.0
        grad_total = np.zeros(p, dtype=np.float64)
        info_total = np.zeros((p, p), dtype=np.float64)
        for g in range(len(ut) - 1, -1, -1):
            start = int(first[g])
            end = int(first[g + 1]) if g + 1 < len(ut) else n
            eg = etas[start:end]
            Xg = Xs[start:end]
            gmax = float(np.max(eg))
            if np.isfinite(running_max) and gmax <= running_max:
                wg = np.exp(eg - running_max)
            else:
                if np.isfinite(running_max):
                    scale = float(np.exp(running_max - gmax))
                    S0 *= scale
                    S1 *= scale
                    S2 *= scale
                running_max = gmax
                wg = np.exp(eg - running_max)
            S0 += float(np.sum(wg))
            S1 += np.sum(wg[:, None] * Xg, axis=0)
            S2 += (wg[:, None, None] * Xg[:, :, None] * Xg[:, None, :]).sum(axis=0)
            ev_mask = es[start:end]
            d_ev = int(np.sum(ev_mask))
            if d_ev > 0:
                logS0 = float(np.log(S0) + running_max)
                ll_total += float(np.sum(eg[ev_mask])) - d_ev * logS0
                if need_derivatives:
                    mean = S1 / S0
                    grad_total += np.sum(Xg[ev_mask], axis=0) - d_ev * mean
                    cov = S2 / S0 - np.outer(mean, mean)
                    info_total += d_ev * cov
        if not need_derivatives:
            return float(ll_total), None, None
        info_total = 0.5 * (info_total + info_total.T)
        if not (np.isfinite(ll_total) and np.all(np.isfinite(grad_total)) and np.all(np.isfinite(info_total))):
            raise CoxError("non-finite stable large-range likelihood derivatives")
        return float(ll_total), grad_total, info_total
    shifted = etas - max_eta
    w = np.exp(shifted)
    S0_rows = np.cumsum(w[::-1])[::-1]
    ev_pos = cache["event_pos"]
    ev_risk = cache["event_risk_start"]
    S0_ev = S0_rows[ev_risk]
    if np.any(S0_ev <= 0.0) or not np.all(np.isfinite(S0_ev)):
        raise CoxError("invalid risk-set denominator")
    ll = float(np.sum(etas[ev_pos] - max_eta - np.log(S0_ev)))
    if not np.isfinite(ll):
        raise CoxError("non-finite log-likelihood")
    if not need_derivatives:
        return ll, None, None
    wx = w[:, None] * Xs
    S1_rows = np.cumsum(wx[::-1], axis=0)[::-1]
    S1 = S1_rows[ev_risk]
    mean = S1 / S0_ev[:, None]
    X_ev = Xs[ev_pos]
    grad = np.sum(X_ev - mean, axis=0)
    # S2 risk-set cumulative sums: vectorized over p x p for typical small p.
    p = Xs.shape[1]
    weighted_xx = (w[:, None, None] * Xs[:, :, None] * Xs[:, None, :])[::-1]
    S2_rows = np.cumsum(weighted_xx, axis=0)[::-1]
    S2_risk = S2_rows[ev_risk]
    mean_cov = mean[:, :, None] * mean[:, None, :]
    cov = S2_risk / S0_ev[:, None, None] - mean_cov
    info = np.sum(cov, axis=0)
    info = 0.5 * (info + info.T)
    if not (np.all(np.isfinite(grad)) and np.all(np.isfinite(info))):
        raise CoxError("non-finite score or information")
    return ll, grad, info


def cox_ll_grad_info(
    time: Any,
    event: Any,
    X: Any,
    beta: Any,
    *,
    cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Public Breslow likelihood/score/information evaluation at fixed beta."""
    t, e = _validate_survival(time, event)
    arr = _validate_design(X, t.size)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    if b.size != arr.shape[1] or not np.all(np.isfinite(b)):
        raise CoxError("beta shape/non-finite mismatch")
    if cache is None:
        cache = _prepare_risk_set(t, e)
    if cache["n_events"] == 0:
        raise CoxError("no observed events")
    order = cache["order"]
    ll, g, info = _ll_grad_info_sorted(arr[order], b, cache, need_derivatives=True)
    return {
        "loglik": float(ll),
        "score": g,
        "information": info,
        "n_events": int(cache["n_events"]),
        "max_abs_linear_predictor": float(np.max(np.abs(arr @ b))),
    }


@dataclass
class CoxFit:
    status: str
    converged: bool
    loglik: float | None
    beta_full: np.ndarray | None
    beta_kept: np.ndarray | None
    kept_indices: list[int]
    effective_rank: int
    score_norm: float | None
    iterations: int
    convergence_message: str
    condition_number: float | None
    info_condition_number: float | None
    near_collinear: bool
    separation_suspected: bool
    exclusions: list[dict[str, Any]]
    structure: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.beta_full is not None:
            out["beta_full"] = [float(x) for x in self.beta_full]
        if self.beta_kept is not None:
            out["beta_kept"] = [float(x) for x in self.beta_kept]
        return out


def fit_cox(
    time: Any,
    event: Any,
    X: Any,
    *,
    max_iter: int = 100,
    tol: float = 1e-9,
    rank_tol: float = 1e-8,
    separation_threshold: float = 50.0,
) -> CoxFit:
    """Fit unpenalized Breslow Cox model with deterministic step-halving Newton."""
    t, e = _validate_survival(time, event)
    arr = _validate_design(X, t.size)
    struct = structural_design(arr, rank_tol=rank_tol)
    if struct.effective_rank == 0:
        return CoxFit(
            status="NO_IDENTIFIABLE_COLUMNS",
            converged=False,
            loglik=None,
            beta_full=None,
            beta_kept=np.zeros(0),
            kept_indices=[],
            effective_rank=0,
            score_norm=None,
            iterations=0,
            convergence_message="all design columns structurally excluded",
            condition_number=struct.condition_number,
            info_condition_number=None,
            near_collinear=struct.near_collinear,
            separation_suspected=False,
            exclusions=struct.exclusions,
            structure=struct.as_dict(),
        )
    cache = _prepare_risk_set(t, e)
    if cache["n_events"] == 0:
        return CoxFit(
            status="NO_EVENTS",
            converged=False,
            loglik=None,
            beta_full=np.zeros(arr.shape[1]),
            beta_kept=np.zeros(struct.effective_rank),
            kept_indices=struct.kept_indices,
            effective_rank=struct.effective_rank,
            score_norm=None,
            iterations=0,
            convergence_message="no observed events",
            condition_number=struct.condition_number,
            info_condition_number=None,
            near_collinear=struct.near_collinear,
            separation_suspected=False,
            exclusions=struct.exclusions,
            structure=struct.as_dict(),
        )
    order = cache["order"]
    Xs = arr[order][:, struct.kept_indices]
    beta = np.zeros(struct.effective_rank, dtype=np.float64)
    ll_prev = -np.inf
    converged = False
    msg = "max_iter_reached"
    grad = None
    info = None
    it = 0
    try:
        for it in range(1, max_iter + 1):
            ll, g, H = _ll_grad_info_sorted(Xs, beta, cache, need_derivatives=True)
            grad, info = g, H
            if np.linalg.norm(g, ord=np.inf) < tol * max(1.0, abs(ll)):
                converged = True
                msg = "gradient_converged"
                ll_prev = ll
                break
            evals = np.linalg.eigvalsh(info)
            if evals.size == 0 or evals[0] <= 0.0 and abs(evals[0]) < 1e-12 * max(1.0, abs(evals[-1])):
                return CoxFit(
                    status="SINGULAR_INFORMATION",
                    converged=False,
                    loglik=float(ll),
                    beta_full=_expand_beta(beta, struct.kept_indices, arr.shape[1]),
                    beta_kept=beta.copy(),
                    kept_indices=struct.kept_indices,
                    effective_rank=struct.effective_rank,
                    score_norm=float(np.linalg.norm(g)),
                    iterations=it,
                    convergence_message="non-positive observed information eigenvalue",
                    condition_number=struct.condition_number,
                    info_condition_number=float(evals[-1] / max(abs(evals[0]), 1e-300)) if evals.size else None,
                    near_collinear=True,
                    separation_suspected=True,
                    exclusions=struct.exclusions,
                    structure=struct.as_dict(),
                )
            # Solve Newton system; catch ill-conditioning explicitly.
            try:
                step = np.linalg.solve(info, g)
            except np.linalg.LinAlgError:
                return CoxFit(
                    status="SINGULAR_INFORMATION",
                    converged=False,
                    loglik=float(ll),
                    beta_full=_expand_beta(beta, struct.kept_indices, arr.shape[1]),
                    beta_kept=beta.copy(),
                    kept_indices=struct.kept_indices,
                    effective_rank=struct.effective_rank,
                    score_norm=float(np.linalg.norm(g)),
                    iterations=it,
                    convergence_message="linear solve failed",
                    condition_number=struct.condition_number,
                    info_condition_number=float(evals[-1] / max(abs(evals[0]), 1e-300)) if evals.size else None,
                    near_collinear=True,
                    separation_suspected=True,
                    exclusions=struct.exclusions,
                    structure=struct.as_dict(),
                )
            if not np.all(np.isfinite(step)):
                raise CoxError("non-finite Newton step")
            # Step-halving to enforce monotone likelihood increase.
            alpha = 1.0
            accepted = False
            ll_new = ll
            beta_new = beta
            while alpha > 1e-10:
                cand = beta + alpha * step
                try:
                    ll_cand, _, _ = _ll_grad_info_sorted(Xs, cand, cache, need_derivatives=False)
                except CoxError:
                    ll_cand = -np.inf
                if np.isfinite(ll_cand) and ll_cand >= ll - 1e-12 * max(1.0, abs(ll)):
                    beta_new = cand
                    ll_new = ll_cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                return CoxFit(
                    status="LINE_SEARCH_FAILED",
                    converged=False,
                    loglik=float(ll),
                    beta_full=_expand_beta(beta, struct.kept_indices, arr.shape[1]),
                    beta_kept=beta.copy(),
                    kept_indices=struct.kept_indices,
                    effective_rank=struct.effective_rank,
                    score_norm=float(np.linalg.norm(g)),
                    iterations=it,
                    convergence_message="step-halving failed to increase likelihood",
                    condition_number=struct.condition_number,
                    info_condition_number=float(evals[-1] / max(abs(evals[0]), 1e-300)) if evals.size else None,
                    near_collinear=struct.near_collinear,
                    separation_suspected=True,
                    exclusions=struct.exclusions,
                    structure=struct.as_dict(),
                )
            beta = beta_new
            ll_prev = ll_new
            if float(np.max(np.abs(alpha * step))) < tol * (1.0 + float(np.max(np.abs(beta)))):
                converged = True
                msg = "step_converged"
                break
            if float(np.max(np.abs(beta))) > separation_threshold and float(np.linalg.norm(g)) > 1e-6:
                return CoxFit(
                    status="SEPARATION_SUSPECTED",
                    converged=False,
                    loglik=float(ll_new),
                    beta_full=_expand_beta(beta, struct.kept_indices, arr.shape[1]),
                    beta_kept=beta.copy(),
                    kept_indices=struct.kept_indices,
                    effective_rank=struct.effective_rank,
                    score_norm=float(np.linalg.norm(g)),
                    iterations=it,
                    convergence_message="large coefficient with non-negligible score",
                    condition_number=struct.condition_number,
                    info_condition_number=None,
                    near_collinear=struct.near_collinear,
                    separation_suspected=True,
                    exclusions=struct.exclusions,
                    structure=struct.as_dict(),
                )
        # Final evaluation.
        ll_final, g_final, info_final = _ll_grad_info_sorted(Xs, beta, cache, need_derivatives=True)
        grad = g_final
        info = info_final
        ll_prev = ll_final
        if not converged and float(np.linalg.norm(g_final, ord=np.inf)) < tol * max(1.0, abs(ll_final)):
            converged = True
            msg = "final_gradient_converged"
        evals = np.linalg.eigvalsh(info)
        info_cond = float(evals[-1] / max(abs(evals[0]), 1e-300)) if evals.size else None
        separation = bool(np.max(np.abs(beta)) > separation_threshold)
        return CoxFit(
            status="OK" if converged else "NOT_CONVERGED",
            converged=bool(converged),
            loglik=float(ll_final),
            beta_full=_expand_beta(beta, struct.kept_indices, arr.shape[1]),
            beta_kept=beta.copy(),
            kept_indices=struct.kept_indices,
            effective_rank=struct.effective_rank,
            score_norm=float(np.linalg.norm(grad)) if grad is not None else None,
            iterations=int(it),
            convergence_message=msg,
            condition_number=struct.condition_number,
            info_condition_number=info_cond,
            near_collinear=struct.near_collinear,
            separation_suspected=separation,
            exclusions=struct.exclusions,
            structure=struct.as_dict(),
        )
    except CoxError as exc:
        return CoxFit(
            status="NUMERICAL_FAILURE",
            converged=False,
            loglik=float(ll_prev) if np.isfinite(ll_prev) else None,
            beta_full=_expand_beta(beta, struct.kept_indices, arr.shape[1]) if beta.size else None,
            beta_kept=beta.copy(),
            kept_indices=struct.kept_indices,
            effective_rank=struct.effective_rank,
            score_norm=float(np.linalg.norm(grad)) if grad is not None else None,
            iterations=int(it),
            convergence_message=str(exc),
            condition_number=struct.condition_number,
            info_condition_number=None,
            near_collinear=struct.near_collinear,
            separation_suspected=False,
            exclusions=struct.exclusions,
            structure=struct.as_dict(),
        )


def _expand_beta(beta_kept: np.ndarray, kept_indices: list[int], p: int) -> np.ndarray:
    out = np.zeros(p, dtype=np.float64)
    for pos, idx in enumerate(kept_indices):
        out[idx] = beta_kept[pos]
    return out


def _fit_kept_arrays(
    time: np.ndarray,
    event: np.ndarray,
    X: np.ndarray,
    fit: CoxFit,
) -> np.ndarray:
    if not fit.converged or fit.beta_kept is None:
        raise CoxError(f"Cox fit not usable for inference: {fit.status}")
    return fit.beta_kept


def nested_lrt(
    time: Any,
    event: Any,
    baseline: Any,
    block: Any | None = None,
    *,
    max_iter: int = 100,
    tol: float = 1e-9,
    rank_tol: float = 1e-8,
) -> dict[str, Any]:
    """Nested Breslow Cox likelihood-ratio test with effective-rank df."""
    t, e = _validate_survival(time, event)
    S = np.asarray(baseline, dtype=np.float64)
    if S.ndim == 1:
        S = S.reshape(-1, 1)
    if S.ndim != 2 or S.shape[0] != t.size:
        raise CoxError("baseline shape mismatch")
    if block is None:
        Z = np.empty((t.size, 0), dtype=np.float64)
    else:
        Z = np.asarray(block, dtype=np.float64)
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        if Z.ndim != 2 or Z.shape[0] != t.size:
            raise CoxError("block shape mismatch")
    X0 = S
    X1 = np.column_stack([S, Z]) if Z.shape[1] else S
    fit0 = fit_cox(t, e, X0, max_iter=max_iter, tol=tol, rank_tol=rank_tol)
    fit1 = fit_cox(t, e, X1, max_iter=max_iter, tol=tol, rank_tol=rank_tol)
    out: dict[str, Any] = {
        "method": "nested_breslow_lrt",
        "null_status": fit0.status,
        "alternative_status": fit1.status,
        "null_effective_rank": fit0.effective_rank,
        "alternative_effective_rank": fit1.effective_rank,
        "null_loglik": fit0.loglik,
        "alternative_loglik": fit1.loglik,
        "null_exclusions": fit0.exclusions,
        "alternative_exclusions": fit1.exclusions,
        "null_condition_number": fit0.condition_number,
        "alternative_condition_number": fit1.condition_number,
        "null_near_collinear": fit0.near_collinear,
        "alternative_near_collinear": fit1.near_collinear,
        "null_iterations": fit0.iterations,
        "alternative_iterations": fit1.iterations,
    }
    if not (fit0.converged and fit1.converged):
        out.update({"status": "FAILED", "statistic": None, "df": None, "p_value": None})
        return out
    df = int(fit1.effective_rank - fit0.effective_rank)
    raw = 2.0 * (float(fit1.loglik) - float(fit0.loglik))
    statistic = max(0.0, raw) if np.isfinite(raw) else 0.0
    if df <= 0:
        p = 1.0 if statistic <= 0.0 else 0.0
        status = "DEGENERATE_NO_ADDED_RANK"
    else:
        p = float(chi2.sf(statistic, df))
        status = "OK"
    out.update(
        {
            "status": status,
            "statistic": float(statistic),
            "raw_statistic": float(raw),
            "df": df,
            "p_value": float(p),
            "null_fit": fit0.as_dict(),
            "alternative_fit": fit1.as_dict(),
        }
    )
    return out


def efficient_score_test(
    time: Any,
    event: Any,
    baseline: Any,
    block: Any,
    *,
    max_iter: int = 100,
    tol: float = 1e-9,
    rank_tol: float = 1e-8,
    eig_tol: float = 1e-10,
) -> dict[str, Any]:
    """Nuisance-adjusted efficient-score test for an added block.

    Evaluates the score for the block at the fitted null baseline coefficient with
    gamma=0 and uses the Schur-complement efficient information
    I_eff = I_ZZ - I_SZ' I_SS^{-1} I_SZ on structurally retained block columns.
    """
    t, e = _validate_survival(time, event)
    S = np.asarray(baseline, dtype=np.float64)
    if S.ndim == 1:
        S = S.reshape(-1, 1)
    Z = np.asarray(block, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    if S.ndim != 2 or Z.ndim != 2 or S.shape[0] != t.size or Z.shape[0] != t.size:
        raise CoxError("baseline/block shape mismatch")
    fit0 = fit_cox(t, e, S, max_iter=max_iter, tol=tol, rank_tol=rank_tol)
    base: dict[str, Any] = {
        "method": "efficient_score_test",
        "null_status": fit0.status,
        "null_loglik": fit0.loglik,
        "null_effective_rank": fit0.effective_rank,
        "null_exclusions": fit0.exclusions,
        "null_condition_number": fit0.condition_number,
    }
    if not fit0.converged:
        base.update({"status": "FAILED", "statistic": None, "df": None, "p_value": None})
        return base
    # Structural design of [S, Z]; baseline columns kept first by ordering.
    X_all = np.column_stack([S, Z])
    struct = structural_design(X_all, rank_tol=rank_tol)
    kept_global = struct.kept_indices
    base_kept = [i for i in kept_global if i < S.shape[1]]
    z_kept = [i - S.shape[1] for i in kept_global if i >= S.shape[1]]
    base.update(
        {
            "baseline_effective_rank": len(base_kept),
            "block_input_dim": int(Z.shape[1]),
            "block_retained_indices": [int(i) for i in z_kept],
            "block_retained_dim": len(z_kept),
            "block_exclusions": [
                e for e in struct.exclusions if int(e.get("input_index", -1)) >= S.shape[1]
            ],
            "combined_structure": struct.as_dict(),
        }
    )
    if len(base_kept) != S.shape[1] or len(z_kept) == 0:
        base.update({"status": "DEGENERATE", "statistic": 0.0, "df": 0, "p_value": 1.0})
        return base
    # Baseline coefficient fitted on S; S structurally retained here.
    beta0 = fit0.beta_kept.copy()  # length S.shape[1]
    X_full = np.column_stack([S, Z[:, z_kept]])
    theta0 = np.concatenate([beta0, np.zeros(len(z_kept))])
    cache = _prepare_risk_set(t, e)
    order = cache["order"]
    eval_grid = _ll_grad_info_sorted(X_full[order], theta0, cache, need_derivatives=True)
    _, grad, info = eval_grid
    p0 = S.shape[1]
    pz = len(z_kept)
    U_Z = grad[p0:]
    I_SS = info[:p0, :p0]
    I_SZ = info[:p0, p0:]
    I_ZZ = info[p0:, p0:]
    try:
        I_eff = I_ZZ - I_SZ.T @ np.linalg.solve(I_SS, I_SZ)
    except np.linalg.LinAlgError:
        I_eff = I_ZZ - I_SZ.T @ np.linalg.pinv(I_SS, rcond=1e-12) @ I_SZ
    I_eff = 0.5 * (I_eff + I_eff.T)
    # Spectral treatment of rank deficiency: positive eigenvalues above tolerance rank.
    eigvals, eigvecs = np.linalg.eigh(I_eff)
    scale = max(1.0, float(np.max(np.abs(eigvals)))) if eigvals.size else 1.0
    pos = eigvals > eig_tol * scale
    df = int(np.sum(pos))
    if df == 0:
        stat = 0.0
        pval = 1.0
        status = "DEGENERATE_ZERO_EFFICIENT_INFORMATION"
    else:
        inv_eig = np.where(pos, 1.0 / np.maximum(eigvals, 1e-300), 0.0)
        I_pinv = (eigvecs * inv_eig) @ eigvecs.T
        stat = float(U_Z @ I_pinv @ U_Z)
        stat = max(0.0, stat)
        pval = float(chi2.sf(stat, df))
        status = "OK" if df == pz else "RANK_REDUCED"
    base.update(
        {
            "status": status,
            "statistic": stat,
            "df": df,
            "p_value": pval,
            "score_block": [float(x) for x in U_Z],
            "efficient_information": I_eff.tolist(),
            "efficient_information_eigenvalues": [float(x) for x in eigvals],
            "efficient_information_rank": df,
            "score_norm": float(np.linalg.norm(U_Z)),
            "efficient_information_condition_number": (
                float(eigvals[pos][-1] / eigvals[pos][0]) if df > 0 else None
            ),
        }
    )
    return base


def wald_test_from_fit(fit: CoxFit, block_column_start: int, block_n_columns: int) -> dict[str, Any]:
    """Secondary Wald diagnostic for a block from a converged full Cox fit."""
    if not fit.converged or fit.beta_kept is None or fit.loglik is None:
        return {"status": "FAILED", "statistic": None, "df": None, "p_value": None}
    kept = list(fit.kept_indices)
    positions = [i for i, idx in enumerate(kept) if idx >= block_column_start and idx < block_column_start + block_n_columns]
    if not positions:
        return {"status": "DEGENERATE", "statistic": 0.0, "df": 0, "p_value": 1.0}
    # Recompute information at final beta on kept columns.
    # The fit object does not retain the design, so callers needing Wald should
    # use wald_test directly; this helper is intentionally a guarded rejection.
    return {
        "status": "REQUIRES_DESIGN",
        "message": "Use wald_test(time,event,X,fit) to compute the secondary Wald diagnostic.",
        "block_positions": positions,
    }


def wald_test(
    time: Any,
    event: Any,
    X: Any,
    *,
    block_column_start: int,
    block_n_columns: int,
    fit: CoxFit | None = None,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Secondary Wald test for coefficients in block columns of a full design."""
    t, e = _validate_survival(time, event)
    arr = _validate_design(X, t.size)
    if fit is None:
        fit = fit_cox(t, e, arr, max_iter=max_iter, tol=tol)
    if not fit.converged or fit.beta_kept is None:
        return {"status": "FAILED", "statistic": None, "df": None, "p_value": None}
    kept = list(fit.kept_indices)
    positions = [
        pos
        for pos, idx in enumerate(kept)
        if block_column_start <= idx < block_column_start + block_n_columns
    ]
    if not positions:
        return {"status": "DEGENERATE", "statistic": 0.0, "df": 0, "p_value": 1.0}
    cache = _prepare_risk_set(t, e)
    maybe = cox_ll_grad_info(t, e, arr[:, kept], fit.beta_kept, cache=cache)
    info = maybe["information"]
    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(info, rcond=1e-12)
    beta_block = fit.beta_kept[positions]
    cov_block = cov[np.ix_(positions, positions)]
    try:
        stat = float(beta_block @ np.linalg.solve(cov_block, beta_block))
    except np.linalg.LinAlgError:
        stat = float(beta_block @ np.linalg.pinv(cov_block, rcond=1e-12) @ beta_block)
    stat = max(0.0, stat)
    df = len(positions)
    return {
        "status": "OK",
        "statistic": stat,
        "df": int(df),
        "p_value": float(chi2.sf(stat, df)),
        "beta_block": [float(x) for x in beta_block],
    }


def scalar_breslow_loglik(
    time: Any,
    event: Any,
    X: Any,
    beta: Any,
) -> float:
    """Independent event-by-event Breslow partial log-likelihood oracle."""
    t, e = _validate_survival(time, event)
    arr = _validate_design(X, t.size)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    if b.size != arr.shape[1]:
        raise CoxError("beta mismatch")
    eta = arr @ b
    total = 0.0
    for i in range(t.size):
        if e[i] == 1:
            risk_eta = eta[t >= t[i]]
            m = float(np.max(risk_eta))
            logden = m + float(np.log(np.sum(np.exp(risk_eta - m))))
            total += float(eta[i] - logden)
    return float(total)


def scalar_breslow_grad_info(
    time: Any,
    event: Any,
    X: Any,
    beta: Any,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Independent direct-loop Breslow loglik/gradient/information oracle."""
    t, e = _validate_survival(time, event)
    arr = _validate_design(X, t.size)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    eta = arr @ b
    p = arr.shape[1]
    ll = 0.0
    g = np.zeros(p)
    info = np.zeros((p, p))
    for i in range(t.size):
        if e[i] != 1:
            continue
        risk = t >= t[i]
        risk_eta = eta[risk]
        Xi = arr[risk]
        m = float(np.max(risk_eta))
        wi = np.exp(risk_eta - m)
        s0 = float(np.sum(wi))
        s1 = np.sum(wi[:, None] * Xi, axis=0)
        s2 = (wi[:, None, None] * Xi[:, :, None] * Xi[:, None, :]).sum(axis=0)
        mean = s1 / s0
        ll += float(eta[i] - m - np.log(s0))
        g += arr[i] - mean
        info += s2 / s0 - np.outer(mean, mean)
    info = 0.5 * (info + info.T)
    return float(ll), g, info


def efron_loglik_scalar(time: Any, event: Any, X: Any, beta: Any) -> float:
    """Independent scalar Efron partial log-likelihood for tied-event sensitivity."""
    t, e = _validate_survival(time, event)
    arr = _validate_design(X, t.size)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    if b.size != arr.shape[1]:
        raise CoxError("beta mismatch")
    eta = arr @ b
    max_eta = float(np.max(eta))
    w = np.exp(eta - max_eta)
    ll = 0.0
    for ti in np.unique(t[e == 1]):
        D = (t == ti) & (e == 1)
        R = t >= ti
        d = int(np.sum(D))
        S0R = float(np.sum(w[R]))
        S0D = float(np.sum(w[D]))
        if S0D <= 0 or S0R <= 0:
            raise CoxError("invalid Efron denominator")
        ll += float(np.sum(eta[D] - max_eta))
        for k in range(d):
            ll -= float(np.log(S0R - (k / d) * S0D))
    return float(ll)


def efron_loglik_vectorized(time: Any, event: Any, X: Any, beta: Any) -> float:
    """Independent vectorized Efron partial log-likelihood (comparison helper)."""
    t, e = _validate_survival(time, event)
    arr = _validate_design(X, t.size)
    b = np.asarray(beta, dtype=np.float64).reshape(-1)
    eta = arr @ b
    shift = float(np.max(eta))
    w = np.exp(eta - shift)
    order = np.argsort(t, kind="mergesort")
    ts, es, ws, etas = t[order], e[order], w[order], eta[order]
    event_pos = np.flatnonzero(es == 1)
    ll = float(np.sum(etas[event_pos] - shift))
    for ti in np.unique(ts[event_pos]):
        risk = ts >= ti
        tied = (ts == ti) & (es == 1)
        d = int(np.sum(tied))
        s0r = float(np.sum(ws[risk]))
        s0d = float(np.sum(ws[tied]))
        for k in range(d):
            ll -= float(np.log(s0r - (k / d) * s0d))
    return float(ll)


def harrell_c(time: Any, event: Any, risk: Any) -> float:
    """Harrell C with lifelines-compatible tie conventions; higher risk = earlier event."""
    t, e = _validate_survival(time, event)
    r = np.asarray(risk, dtype=np.float64)
    if r.ndim != 1 or r.size != t.size or not np.all(np.isfinite(r)):
        raise CoxError("risk must be finite one-dimensional matching survival sample")
    num = 0.0
    den = 0
    for i in np.flatnonzero(e == 1):
        ti = t[i]
        # Event-event equal-time pairs excluded; event vs censor at same time
        # is comparable with the censored member treated as longer.
        comp = (t > ti) | ((t == ti) & (e == 0))
        m = int(np.sum(comp))
        if m == 0:
            continue
        rj = r[comp]
        gt = int(np.sum(r[i] > rj))
        eq = int(np.sum(r[i] == rj))
        num += gt + 0.5 * eq
        den += m
    if den == 0:
        raise CoxError("no comparable pairs")
    return float(num / den)


def comparable_pair_count(time: Any, event: Any) -> int:
    t, e = _validate_survival(time, event)
    count = 0
    for i in np.flatnonzero(e == 1):
        ti = t[i]
        count += int(np.sum((t > ti) | ((t == ti) & (e == 0))))
    return int(count)
