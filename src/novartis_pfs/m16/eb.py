"""Deterministic regularized empirical Bayes longitudinal trajectory models for M16.

Implements:
- B1 independent per-channel random-intercept/random-slope empirical Bayes models.
- B2 joint shared two-dimensional latent random-intercept/slope model with fixed unit
  loadings after channel standardization and channel-specific residual noise.
Both are fitted by deterministic regularized EM using training patients only and
actual observation days t = day / 99. Population parameters, standardization,
covariance and noise terms are estimated from training observations only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from novartis_pfs.m16.config import (
    CHANNELS,
    COV_MIN_EIGENVALUE,
    COV_PRIOR_DIAG,
    COV_SHRINKAGE,
    EM_CONVERGENCE_TOLERANCE,
    EM_LOGLIK_TOLERANCE,
    FIXED_EFFECT_RIDGE,
    INDEPENDENT_BASIS,
    INDEPENDENT_SUMMARIES,
    JOINT_BASIS,
    JOINT_SUMMARIES,
    MAX_EM_ITERATIONS,
    SIGMA2_FLOOR,
    SIGMA2_PRIOR_INIT,
)
from novartis_pfs.m16.longitudinal import (
    LongitudinalDataError,
    add_standardized_values,
    fit_standardization,
)


class EBModelError(ValueError):
    """Invalid longitudinal model input or numerical failure."""


def _cholesky_solve(V: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, float]:
    try:
        cf = cho_factor(V, lower=True, check_finite=False)
    except Exception as exc:
        raise EBModelError(f"Non-positive-definite marginal covariance: {type(exc).__name__}") from exc
    B_arr = np.asarray(B, dtype=float)
    was_1d = B_arr.ndim == 1
    rhs = B_arr.reshape(-1, 1) if was_1d else B_arr
    sol = cho_solve(cf, rhs, check_finite=False)
    logdet = float(2.0 * np.sum(np.log(np.diag(cf[0]))))
    sol_arr = np.asarray(sol, dtype=float)
    if was_1d:
        sol_arr = sol_arr.reshape(-1)
    return sol_arr, logdet


def _regularize_covariance(
    D_avg: np.ndarray,
    *,
    prior_diag: Sequence[float] = COV_PRIOR_DIAG,
    shrinkage: float = COV_SHRINKAGE,
    min_eigenvalue: float = COV_MIN_EIGENVALUE,
) -> np.ndarray:
    D_avg = 0.5 * (np.asarray(D_avg, dtype=float) + np.asarray(D_avg, dtype=float).T)
    prior = np.diag(np.asarray(prior_diag, dtype=float))
    D = (1.0 - float(shrinkage)) * D_avg + float(shrinkage) * prior
    D = 0.5 * (D + D.T)
    vals, vecs = np.linalg.eigh(D)
    vals = np.maximum(vals, float(min_eigenvalue))
    D = vecs @ np.diag(vals) @ vecs.T
    D = 0.5 * (D + D.T)
    if not bool(np.linalg.eigvalsh(D).min() > 0):
        raise EBModelError("Covariance regularization failed positive definiteness")
    return D


def _validate_day_window(observations: pd.DataFrame) -> None:
    if len(observations) == 0:
        return
    days = observations["day"].to_numpy(dtype=float)
    if not bool(np.isfinite(days).all()):
        raise LongitudinalDataError("Non-finite observation day")
    if bool((days > 99.0).any()) or bool((days < -28.0).any()):
        raise LongitudinalDataError("Observation day outside authorized Day -28..99 window")
    if bool((observations["channel"].astype(str) == "ECOG").any()):
        vals = observations.loc[observations["channel"].astype(str) == "ECOG", "oriented_value"].to_numpy(dtype=float)
        if bool((vals < 0.0).any() or (vals > 4.0).any()):
            raise LongitudinalDataError("ECOG oriented measurements outside ordinal 0-4 bounds")


def _patient_arrays(observations: pd.DataFrame, patient_ids: Sequence[str], channels: Sequence[str]) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Return nested patient -> channel -> (t, y_std) arrays sorted by time."""

    ch_set = set(channels)
    pid_set = set(str(p) for p in patient_ids)
    tmp: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for rec in observations.itertuples(index=False):
        pid = str(rec.USUBJID)
        ch = str(rec.channel)
        if pid not in pid_set or ch not in ch_set:
            continue
        tmp.setdefault((pid, ch), []).append((float(rec.t), float(rec.y_std)))
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {str(p): {} for p in patient_ids}
    for (pid, ch), vals in tmp.items():
        vals_sorted = sorted(vals, key=lambda z: z[0])
        out[pid][ch] = (
            np.asarray([z[0] for z in vals_sorted], dtype=float),
            np.asarray([z[1] for z in vals_sorted], dtype=float),
        )
    return out


@dataclass
class IndependentEBModel:
    standardization: dict[str, dict[str, float]]
    alpha: dict[str, float]
    beta: dict[str, float]
    D: dict[str, list[list[float]]]
    sigma2: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(cls, raw_observations: pd.DataFrame, training_ids: Sequence[str]) -> "IndependentEBModel":
        if not isinstance(raw_observations, pd.DataFrame):
            raise EBModelError("Independent EB fit requires raw observation DataFrame")
        required = {"USUBJID", "channel", "day", "oriented_value"}
        if not required.issubset(raw_observations.columns):
            raise EBModelError("Independent EB observations missing required columns")
        _validate_day_window(raw_observations)
        ids = [str(p) for p in training_ids]
        id_set = set(ids)
        train_obs = raw_observations.loc[raw_observations["USUBJID"].astype(str).isin(id_set)].reset_index(drop=True)
        standardization = fit_standardization(train_obs, ids)
        std_obs = add_standardized_values(train_obs, standardization)
        arrays = _patient_arrays(std_obs, ids, CHANNELS)
        alpha_out: dict[str, float] = {}
        beta_out: dict[str, float] = {}
        D_out: dict[str, list[list[float]]] = {}
        sigma2_out: dict[str, float] = {}
        diag: dict[str, Any] = {}
        ridge = float(FIXED_EFFECT_RIDGE)
        for ch in CHANNELS:
            pats = [pid for pid in ids if ch in arrays[pid]]
            if not pats:
                alpha_out[ch] = 0.0
                beta_out[ch] = 0.0
                D_out[ch] = np.diag(COV_PRIOR_DIAG).tolist()
                sigma2_out[ch] = float(SIGMA2_PRIOR_INIT)
                diag[ch] = {"observed_patients": 0, "observations": 0, "converged": True, "iterations": 0, "loglik": None, "skipped_no_training_observations": True}
                continue
            # Fixed-effect initialization via ridge OLS on training observations.
            X_all = np.vstack([np.column_stack([np.ones_like(arrays[p][ch][0]), arrays[p][ch][0]]) for p in pats])
            y_all = np.concatenate([arrays[p][ch][1] for p in pats])
            A0 = X_all.T @ X_all + ridge * np.eye(2)
            rhs0 = X_all.T @ y_all
            try:
                ab = np.linalg.solve(A0, rhs0)
            except Exception as exc:
                raise EBModelError(f"OLS init failed for {ch}") from exc
            alpha, beta = float(ab[0]), float(ab[1])
            D = np.diag(np.asarray(COV_PRIOR_DIAG, dtype=float))
            sigma2 = float(SIGMA2_PRIOR_INIT)
            converged = False
            loglik = 0.0
            prev_loglik = -np.inf
            iterations = 0
            for it in range(1, MAX_EM_ITERATIONS + 1):
                iterations = it
                A_fixed = np.zeros((2, 2), dtype=float)
                rhs_fixed = np.zeros(2, dtype=float)
                b_sum_outer = np.zeros((2, 2), dtype=float)
                C_sum = np.zeros((2, 2), dtype=float)
                resid_sq_sum = 0.0
                n_rows = 0
                loglik = 0.0
                cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
                for pid in pats:
                    t = arrays[pid][ch][0]
                    y = arrays[pid][ch][1]
                    n_i = len(t)
                    X_i = np.column_stack([np.ones(n_i), t])
                    Z_i = X_i
                    V = sigma2 * np.eye(n_i) + Z_i @ D @ Z_i.T
                    V = 0.5 * (V + V.T)
                    theta_old = np.array([alpha, beta], dtype=float)
                    r = y - X_i @ theta_old
                    Vinv_y, logdet = _cholesky_solve(V, y)
                    Vinv_X, _ = _cholesky_solve(V, X_i)
                    if np.ndim(Vinv_X) == 1:
                        Vinv_X = Vinv_X.reshape(n_i, 2)
                    Vinv_r = Vinv_y - Vinv_X @ theta_old
                    A_fixed += X_i.T @ Vinv_X
                    rhs_fixed += X_i.T @ Vinv_y
                    b = D @ Z_i.T @ Vinv_r
                    C = D - D @ Z_i.T @ Vinv_X @ D
                    C = 0.5 * (C + C.T)
                    b_sum_outer += np.outer(b, b)
                    C_sum += C
                    # Expected residual squared for sigma^2 update.
                    mean_res = y - X_i @ theta_old - Z_i @ b
                    trace_term = float(np.sum((Z_i @ C) * Z_i))
                    resid_sq_sum += float(mean_res @ mean_res) + trace_term
                    n_rows += n_i
                    loglik += -0.5 * float(n_i * np.log(2.0 * np.pi) + logdet + float(r @ Vinv_r))
                    cache.append((b, C, X_i, y))
                A_fixed += ridge * np.eye(2)
                ab_new = np.linalg.solve(A_fixed, rhs_fixed)
                alpha_new, beta_new = float(ab_new[0]), float(ab_new[1])
                n_obs = len(pats)
                D_avg = (b_sum_outer + C_sum) / float(n_obs)
                D_new = _regularize_covariance(D_avg)
                sigma2_new = max(float(resid_sq_sum) / float(max(n_rows, 1)), float(SIGMA2_FLOOR))
                delta = max(
                    abs(alpha_new - alpha), abs(beta_new - beta),
                    float(np.max(np.abs(D_new - D))), abs(sigma2_new - sigma2),
                )
                alpha, beta, D, sigma2 = alpha_new, beta_new, D_new, sigma2_new
                loglik_prev = loglik
                if delta < EM_CONVERGENCE_TOLERANCE and (
                    it > 1 and abs(loglik - prev_loglik) / max(1.0, abs(prev_loglik)) < EM_LOGLIK_TOLERANCE
                    or it == 1
                ):
                    converged = True
                    break
                prev_loglik = loglik
            if not converged:
                raise EBModelError(f"Independent EB EM did not converge for channel {ch} in {iterations} iterations")
            alpha_out[ch] = float(alpha)
            beta_out[ch] = float(beta)
            D_out[ch] = [[float(D[0, 0]), float(D[0, 1])], [float(D[1, 0]), float(D[1, 1])]]
            sigma2_out[ch] = float(sigma2)
            diag[ch] = {
                "observed_patients": int(len(pats)),
                "observations": int(sum(len(arrays[p][ch][0]) for p in pats)),
                "converged": True,
                "iterations": int(iterations),
                "loglik": float(loglik),
                "alpha": float(alpha),
                "beta": float(beta),
                "D": D_out[ch],
                "sigma2": float(sigma2),
            }
        return cls(
            standardization=standardization,
            alpha=alpha_out,
            beta=beta_out,
            D=D_out,
            sigma2=sigma2_out,
            diagnostics={
                "model": "independent_empirical_bayes_per_channel",
                "converged": bool(all(v.get("converged", False) for v in diag.values())),
                "channels": diag,
                "training_patients": len(ids),
                "em_max_iterations": MAX_EM_ITERATIONS,
                "convergence_tolerance": EM_CONVERGENCE_TOLERANCE,
                "loglik_tolerance": EM_LOGLIK_TOLERANCE,
            },
        )

    def _standardize_rows(self, raw_rows: Sequence[tuple[str, float, float]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        grouped: dict[str, list[tuple[float, float]]] = {}
        for channel, day, oriented_value in raw_rows:
            ch = str(channel)
            if ch not in CHANNELS:
                raise EBModelError(f"Unknown channel: {ch}")
            day_f = float(day)
            if not np.isfinite(day_f) or day_f < -28.0 or day_f > 99.0:
                raise LongitudinalDataError("Observation day outside authorized Day -28..99 window")
            par = self.standardization[ch]
            y = (float(oriented_value) - float(par["mean"])) / float(par["std"])
            grouped.setdefault(ch, []).append((day_f / 99.0, y))
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ch, vals in grouped.items():
            vals_sorted = sorted(vals, key=lambda z: z[0])
            out[ch] = (
                np.asarray([z[0] for z in vals_sorted], dtype=float),
                np.asarray([z[1] for z in vals_sorted], dtype=float),
            )
        return out

    def posterior_from_raw_rows(self, raw_rows: Sequence[tuple[str, float, float]]) -> dict[str, dict[str, Any]]:
        grouped = self._standardize_rows(raw_rows)
        out: dict[str, dict[str, Any]] = {}
        for ch in CHANNELS:
            D = np.asarray(self.D[ch], dtype=float)
            if ch not in grouped:
                out[ch] = {
                    "b": np.zeros(2, dtype=float),
                    "C": D.copy(),
                    "level_day0": float(self.alpha[ch]),
                    "change_day99": float(self.beta[ch]),
                    "level_day99": float(self.alpha[ch] + self.beta[ch]),
                    "population_expectation_used": True,
                }
                continue
            t, y = grouped[ch]
            X = np.column_stack([np.ones_like(t), t])
            V = self.sigma2[ch] * np.eye(len(t)) + X @ D @ X.T
            V = 0.5 * (V + V.T)
            r = y - (self.alpha[ch] + self.beta[ch] * t)
            Vinv_r, _ = _cholesky_solve(V, r)
            Vinv_X, _ = _cholesky_solve(V, X)
            if np.ndim(Vinv_X) == 1:
                Vinv_X = Vinv_X.reshape(len(t), 2)
            b = D @ X.T @ Vinv_r
            C = D - D @ X.T @ Vinv_X @ D
            C = 0.5 * (C + C.T)
            out[ch] = {
                "b": np.asarray(b, dtype=float),
                "C": C,
                "level_day0": float(self.alpha[ch] + b[0]),
                "change_day99": float(self.beta[ch] + b[1]),
                "level_day99": float(self.alpha[ch] + self.beta[ch] + b[0] + b[1]),
                "population_expectation_used": False,
            }
        return out

    def patient_summaries_from_raw_rows(self, raw_rows: Sequence[tuple[str, float, float]]) -> dict[str, Any]:
        post = self.posterior_from_raw_rows(raw_rows)
        # Fixed equal-channel convention: mean over all six channels; missing channels use population expectation.
        level0 = float(np.mean([post[ch]["level_day0"] for ch in CHANNELS]))
        change = float(np.mean([post[ch]["change_day99"] for ch in CHANNELS]))
        level99 = float(level0 + change)
        var_diag = [float(post[ch]["C"][0, 0]) for ch in CHANNELS]
        var_slope = [float(post[ch]["C"][1, 1]) for ch in CHANNELS]
        return {
            "summaries": {
                "indep_day0_level": level0,
                "indep_change_through_day99": change,
                "indep_day99_level": level99,
            },
            "basis": [level0, change],
            "basis_names": list(INDEPENDENT_BASIS),
            "posterior_uncertainty_diagnostic_only": {
                "mean_channel_intercept_posterior_variance": float(np.mean(var_diag)),
                "mean_channel_slope_posterior_variance": float(np.mean(var_slope)),
            },
            "channels": {
                ch: {
                    "level_day0": float(post[ch]["level_day0"]),
                    "change_day99": float(post[ch]["change_day99"]),
                    "level_day99": float(post[ch]["level_day99"]),
                    "population_expectation_used": bool(post[ch]["population_expectation_used"]),
                }
                for ch in CHANNELS
            },
        }

    def predict_observation_expected(self, raw_rows: Sequence[tuple[str, float, float]], channel: str, t_star: float) -> float:
        if channel not in CHANNELS:
            raise EBModelError(f"Unknown channel: {channel}")
        grouped = self._standardize_rows(raw_rows)
        D = np.asarray(self.D[channel], dtype=float)
        if channel in grouped:
            t, y = grouped[channel]
            X = np.column_stack([np.ones_like(t), t])
            V = self.sigma2[channel] * np.eye(len(t)) + X @ D @ X.T
            V = 0.5 * (V + V.T)
            r = y - (self.alpha[channel] + self.beta[channel] * t)
            Vinv_r, _ = _cholesky_solve(V, r)
            b = D @ X.T @ Vinv_r
        else:
            b = np.zeros(2, dtype=float)
        pred = float(self.alpha[channel] + self.beta[channel] * float(t_star) + b[0] + b[1] * float(t_star))
        if not np.isfinite(pred):
            raise EBModelError("Non-finite independent EB observation expectation")
        return pred

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "independent_eb",
            "standardization": self.standardization,
            "alpha": self.alpha,
            "beta": self.beta,
            "D": self.D,
            "sigma2": self.sigma2,
            "diagnostics": self.diagnostics,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IndependentEBModel":
        if payload.get("model_type") != "independent_eb":
            raise EBModelError("Not an independent EB checkpoint")
        return cls(
            standardization=payload["standardization"],
            alpha={k: float(v) for k, v in payload["alpha"].items()},
            beta={k: float(v) for k, v in payload["beta"].items()},
            D={k: [[float(x) for x in row] for row in v] for k, v in payload["D"].items()},
            sigma2={k: float(v) for k, v in payload["sigma2"].items()},
            diagnostics=dict(payload["diagnostics"]),
        )


@dataclass
class JointEBModel:
    standardization: dict[str, dict[str, float]]
    alpha: dict[str, float]
    beta: dict[str, float]
    D: list[list[float]]
    sigma2: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(cls, raw_observations: pd.DataFrame, training_ids: Sequence[str]) -> "JointEBModel":
        if not isinstance(raw_observations, pd.DataFrame):
            raise EBModelError("Joint EB fit requires raw observation DataFrame")
        required = {"USUBJID", "channel", "day", "oriented_value"}
        if not required.issubset(raw_observations.columns):
            raise EBModelError("Joint EB observations missing required columns")
        _validate_day_window(raw_observations)
        ids = [str(p) for p in training_ids]
        id_set = set(ids)
        train_obs = raw_observations.loc[raw_observations["USUBJID"].astype(str).isin(id_set)].reset_index(drop=True)
        standardization = fit_standardization(train_obs, ids)
        std_obs = add_standardized_values(train_obs, standardization)
        # Patient arrays across all six channels.
        ch_index = {ch: i for i, ch in enumerate(CHANNELS)}
        patient_rows: dict[str, list[tuple[int, float, float]]] = {pid: [] for pid in ids}
        for rec in std_obs.itertuples(index=False):
            pid = str(rec.USUBJID)
            if pid in patient_rows:
                patient_rows[pid].append((ch_index[str(rec.channel)], float(rec.t), float(rec.y_std)))
        for pid in patient_rows:
            patient_rows[pid].sort(key=lambda z: (z[1], z[0]))
        pats = [pid for pid in ids if len(patient_rows[pid]) > 0]
        M = len(CHANNELS)
        # Initialization per channel OLS.
        alpha_vec = np.zeros(M, dtype=float)
        beta_vec = np.zeros(M, dtype=float)
        for mi, ch in enumerate(CHANNELS):
            rows = [(t, y) for pid in pats for (m, t, y) in patient_rows[pid] if m == mi]
            if rows:
                t_arr = np.asarray([z[0] for z in rows], dtype=float)
                y_arr = np.asarray([z[1] for z in rows], dtype=float)
                X = np.column_stack([np.ones_like(t_arr), t_arr])
                try:
                    ab = np.linalg.solve(X.T @ X + FIXED_EFFECT_RIDGE * np.eye(2), X.T @ y_arr)
                except Exception as exc:
                    raise EBModelError(f"Joint OLS init failed for {ch}") from exc
                alpha_vec[mi], beta_vec[mi] = float(ab[0]), float(ab[1])
        D = np.diag(np.asarray(COV_PRIOR_DIAG, dtype=float))
        sigma2_vec = np.full(M, float(SIGMA2_PRIOR_INIT), dtype=float)
        ridge = float(FIXED_EFFECT_RIDGE)
        converged = False
        iterations = 0
        loglik = 0.0
        prev_loglik = -np.inf
        n_fixed = 2 * M
        if len(pats) == 0:
            raise EBModelError("Joint EB requires at least one training patient with observations")
        for it in range(1, MAX_EM_ITERATIONS + 1):
            iterations = it
            A_fixed = np.zeros((n_fixed, n_fixed), dtype=float)
            rhs_fixed = np.zeros(n_fixed, dtype=float)
            b_sum_outer = np.zeros((2, 2), dtype=float)
            C_sum = np.zeros((2, 2), dtype=float)
            resid_sq_by_channel = np.zeros(M, dtype=float)
            count_by_channel = np.zeros(M, dtype=float)
            loglik = 0.0
            for pid in pats:
                rows = patient_rows[pid]
                n_i = len(rows)
                m_idx = np.asarray([r[0] for r in rows], dtype=int)
                t = np.asarray([r[1] for r in rows], dtype=float)
                y = np.asarray([r[2] for r in rows], dtype=float)
                X = np.zeros((n_i, n_fixed), dtype=float)
                for j in range(n_i):
                    X[j, m_idx[j]] = 1.0
                    X[j, M + m_idx[j]] = t[j]
                Z = np.column_stack([np.ones(n_i), t])
                R = np.diag(sigma2_vec[m_idx])
                V = R + Z @ D @ Z.T
                V = 0.5 * (V + V.T)
                fixed_mean = alpha_vec[m_idx] + beta_vec[m_idx] * t
                theta_old = np.concatenate([alpha_vec, beta_vec])
                r = y - fixed_mean
                Vinv_y, logdet = _cholesky_solve(V, y)
                Vinv_X, _ = _cholesky_solve(V, X)
                Vinv_Z, _ = _cholesky_solve(V, Z)
                if np.ndim(Vinv_Z) == 1:
                    Vinv_Z = Vinv_Z.reshape(n_i, 2)
                Vinv_r = Vinv_y - Vinv_X @ theta_old
                A_fixed += X.T @ Vinv_X
                rhs_fixed += X.T @ Vinv_y
                b = D @ Z.T @ Vinv_r
                C = D - D @ Z.T @ Vinv_Z @ D
                C = 0.5 * (C + C.T)
                b_sum_outer += np.outer(b, b)
                C_sum += C
                mean_res = y - fixed_mean - Z @ b
                # Per-row expected residual variance contribution using diagonal of Z C Z^T.
                zc = (Z @ C) * Z
                resid_by_row = mean_res * mean_res + np.sum(zc, axis=1)
                for j in range(n_i):
                    resid_sq_by_channel[m_idx[j]] += float(resid_by_row[j])
                    count_by_channel[m_idx[j]] += 1.0
                loglik += -0.5 * float(n_i * np.log(2.0 * np.pi) + logdet + float(r @ Vinv_r))
            A_fixed += ridge * np.eye(n_fixed)
            try:
                fixed_new = np.linalg.solve(A_fixed, rhs_fixed)
            except Exception as exc:
                raise EBModelError("Joint EB fixed-effect solve failed") from exc
            alpha_new = fixed_new[:M]
            beta_new = fixed_new[M:]
            D_avg = (b_sum_outer + C_sum) / float(len(pats))
            D_new = _regularize_covariance(D_avg)
            sigma2_new = sigma2_vec.copy()
            for mi in range(M):
                if count_by_channel[mi] > 0:
                    sigma2_new[mi] = max(float(resid_sq_by_channel[mi]) / float(count_by_channel[mi]), float(SIGMA2_FLOOR))
                else:
                    sigma2_new[mi] = float(SIGMA2_PRIOR_INIT)
            delta = max(
                float(np.max(np.abs(alpha_new - alpha_vec))),
                float(np.max(np.abs(beta_new - beta_vec))),
                float(np.max(np.abs(D_new - D))),
                float(np.max(np.abs(sigma2_new - sigma2_vec))),
            )
            alpha_vec, beta_vec, D, sigma2_vec = alpha_new, beta_new, D_new, sigma2_new
            if delta < EM_CONVERGENCE_TOLERANCE and (
                it > 1 and abs(loglik - prev_loglik) / max(1.0, abs(prev_loglik)) < EM_LOGLIK_TOLERANCE
                or it == 1
            ):
                converged = True
                break
            prev_loglik = loglik
        if not converged:
            raise EBModelError(f"Joint EB EM did not converge in {iterations} iterations")
        alpha_out = {ch: float(alpha_vec[i]) for i, ch in enumerate(CHANNELS)}
        beta_out = {ch: float(beta_vec[i]) for i, ch in enumerate(CHANNELS)}
        sigma2_out = {ch: float(sigma2_vec[i]) for i, ch in enumerate(CHANNELS)}
        D_list = [[float(D[0, 0]), float(D[0, 1])], [float(D[1, 0]), float(D[1, 1])]]
        diagnostics = {
            "model": "joint_shared_latent_empirical_bayes",
            "converged": True,
            "iterations": int(iterations),
            "loglik": float(loglik),
            "training_patients": len(ids),
            "observed_training_patients": len(pats),
            "n_observations": int(sum(len(patient_rows[p]) for p in pats)),
            "alpha": alpha_out,
            "beta": beta_out,
            "D": D_list,
            "sigma2": sigma2_out,
            "em_max_iterations": MAX_EM_ITERATIONS,
            "convergence_tolerance": EM_CONVERGENCE_TOLERANCE,
            "loglik_tolerance": EM_LOGLIK_TOLERANCE,
        }
        return cls(
            standardization=standardization,
            alpha=alpha_out,
            beta=beta_out,
            D=D_list,
            sigma2=sigma2_out,
            diagnostics=diagnostics,
        )

    def _standardize_rows(self, raw_rows: Sequence[tuple[str, float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ch_index = {ch: i for i, ch in enumerate(CHANNELS)}
        items: list[tuple[int, float, float]] = []
        for channel, day, oriented_value in raw_rows:
            ch = str(channel)
            if ch not in CHANNELS:
                raise EBModelError(f"Unknown channel: {ch}")
            day_f = float(day)
            if not np.isfinite(day_f) or day_f < -28.0 or day_f > 99.0:
                raise LongitudinalDataError("Observation day outside authorized Day -28..99 window")
            par = self.standardization[ch]
            y = (float(oriented_value) - float(par["mean"])) / float(par["std"])
            items.append((ch_index[ch], day_f / 99.0, y))
        items.sort(key=lambda z: (z[1], z[0]))
        m_idx = np.asarray([z[0] for z in items], dtype=int)
        t = np.asarray([z[1] for z in items], dtype=float)
        y = np.asarray([z[2] for z in items], dtype=float)
        return m_idx, t, y

    def posterior_from_raw_rows(self, raw_rows: Sequence[tuple[str, float, float]]) -> dict[str, Any]:
        m_idx, t, y = self._standardize_rows(raw_rows)
        M = len(CHANNELS)
        D = np.asarray(self.D, dtype=float)
        if len(t) == 0:
            return {
                "b": np.zeros(2, dtype=float),
                "C": D.copy(),
                "population_expectation_used": True,
            }
        Z = np.column_stack([np.ones_like(t), t])
        alpha_vec = np.asarray([self.alpha[ch] for ch in CHANNELS], dtype=float)
        beta_vec = np.asarray([self.beta[ch] for ch in CHANNELS], dtype=float)
        sigma2_vec = np.asarray([self.sigma2[ch] for ch in CHANNELS], dtype=float)
        R = np.diag(sigma2_vec[m_idx])
        V = R + Z @ D @ Z.T
        V = 0.5 * (V + V.T)
        r = y - (alpha_vec[m_idx] + beta_vec[m_idx] * t)
        Vinv_r, _ = _cholesky_solve(V, r)
        Vinv_Z, _ = _cholesky_solve(V, Z)
        if np.ndim(Vinv_Z) == 1:
            Vinv_Z = Vinv_Z.reshape(len(t), 2)
        b = D @ Z.T @ Vinv_r
        C = D - D @ Z.T @ Vinv_Z @ D
        C = 0.5 * (C + C.T)
        return {"b": np.asarray(b, dtype=float), "C": C, "population_expectation_used": False}

    def patient_summaries_from_raw_rows(self, raw_rows: Sequence[tuple[str, float, float]]) -> dict[str, Any]:
        post = self.posterior_from_raw_rows(raw_rows)
        b = post["b"]
        C = post["C"]
        alpha_bar = float(np.mean([self.alpha[ch] for ch in CHANNELS]))
        beta_bar = float(np.mean([self.beta[ch] for ch in CHANNELS]))
        level0 = float(alpha_bar + b[0])
        change = float(beta_bar + b[1])
        level99 = float(level0 + change)
        return {
            "summaries": {
                "joint_day0_level": level0,
                "joint_change_through_day99": change,
                "joint_day99_level": level99,
            },
            "basis": [level0, change],
            "basis_names": list(JOINT_BASIS),
            "posterior_mean_latent": {"b0": float(b[0]), "b1": float(b[1])},
            "posterior_uncertainty_diagnostic_only": {
                "var_b0": float(C[0, 0]),
                "var_b1": float(C[1, 1]),
                "cov_b0_b1": float(C[0, 1]),
                "population_expectation_used": bool(post["population_expectation_used"]),
            },
        }

    def predict_observation_expected(self, raw_rows: Sequence[tuple[str, float, float]], channel: str, t_star: float) -> float:
        if channel not in CHANNELS:
            raise EBModelError(f"Unknown channel: {channel}")
        post = self.posterior_from_raw_rows(raw_rows)
        b = post["b"]
        pred = float(self.alpha[channel] + self.beta[channel] * float(t_star) + b[0] + b[1] * float(t_star))
        if not np.isfinite(pred):
            raise EBModelError("Non-finite joint EB observation expectation")
        return pred

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "joint_eb",
            "standardization": self.standardization,
            "alpha": self.alpha,
            "beta": self.beta,
            "D": self.D,
            "sigma2": self.sigma2,
            "diagnostics": self.diagnostics,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "JointEBModel":
        if payload.get("model_type") != "joint_eb":
            raise EBModelError("Not a joint EB checkpoint")
        return cls(
            standardization=payload["standardization"],
            alpha={k: float(v) for k, v in payload["alpha"].items()},
            beta={k: float(v) for k, v in payload["beta"].items()},
            D=[[float(x) for x in row] for row in payload["D"]],
            sigma2={k: float(v) for k, v in payload["sigma2"].items()},
            diagnostics=dict(payload["diagnostics"]),
        )
