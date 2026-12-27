"""Fold-local deterministic non-negative matrix factorization (Family C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from .categorical import RareCategoricalEncoder
from .common import M21RepresentationError, canonical_row_order, stable_json_state


@dataclass
class NonnegativeMatrixFactorization:
    factors: int = 4
    support_min: int = 20
    l2_stabilization: float = 0.01
    max_iter: int = 2000
    tolerance: float = 5e-4
    init_floor: float = 1e-6
    encoder_: RareCategoricalEncoder | None = None
    category_columns_: list[str] | None = None
    basis_: np.ndarray | None = None  # K x Q, each row unit L2 norm
    factor_scales_: np.ndarray | None = None
    init_floor_: float | None = None
    convergence_: dict[str, Any] | None = None
    training_reconstruction_: dict[str, Any] | None = None
    fitted_: bool = False
    _fit_category_order_: list[str] | None = None

    def fit(self, frame: pd.DataFrame) -> "NonnegativeMatrixFactorization":
        if self.fitted_:
            raise M21RepresentationError("NMF already fitted")
        if int(self.factors) != 4:
            raise M21RepresentationError("M21 NMF factor count is locked to 4")
        if len(frame) == 0:
            raise M21RepresentationError("NMF fit requires non-empty covariates")
        if self.l2_stabilization < 0.0 or not np.isfinite(self.l2_stabilization):
            raise M21RepresentationError("Invalid NMF L2 stabilization")
        enc = RareCategoricalEncoder(support_min=int(self.support_min)).fit(frame)
        # Canonical row sort makes initialization/update sums independent of input row order.
        order = canonical_row_order(frame, list(enc.field_names))
        ordered = frame.iloc[order].reset_index(drop=True)
        design = enc.transform(ordered)
        X = design.to_numpy(dtype=float)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise M21RepresentationError("NMF design matrix invalid")
        if not bool(np.isfinite(X).all()) or np.any(X < -1e-12):
            raise M21RepresentationError("NMF input design must be nonnegative finite")
        X = np.maximum(X, 0.0)
        n, q = X.shape
        k = int(self.factors)
        if q < 1:
            raise M21RepresentationError("NMF requires at least one category")
        # Truncated SVD only for deterministic NNDSVD-style initialization.
        u, s, vt = np.linalg.svd(X, full_matrices=False)
        W = np.zeros((n, k), dtype=float)
        H = np.zeros((k, q), dtype=float)
        floor = float(self.init_floor)
        n_comp = min(k, len(s))
        for j in range(k):
            if j < n_comp:
                a = np.sqrt(max(float(s[j]), 0.0)) * u[:, j]
                b = np.sqrt(max(float(s[j]), 0.0)) * vt[j, :]
                a = np.where(a > 0.0, a, floor)
                b = np.where(b > 0.0, b, floor)
                # Preserve original positive parts; deterministic positive floor for zeros.
                W[:, j] = np.maximum(a, floor)
                H[j, :] = np.maximum(b, floor)
            else:
                W[:, j] = floor
                H[j, :] = floor
        XHt = X @ H.T
        WtX = W.T @ X
        prev_obj = np.inf
        converged = False
        objective_history: list[float] = []
        last_obj = np.inf
        eps = 1e-12
        lam = float(self.l2_stabilization)
        for it in range(1, int(self.max_iter) + 1):
            HHt = H @ H.T
            denom_w = W @ HHt + lam * W + eps
            W = W * (XHt / denom_w)
            W = np.maximum(W, floor)
            WtW = W.T @ W
            WtX = W.T @ X
            denom_h = WtW @ H + lam * H + eps
            H = H * (WtX / denom_h)
            H = np.maximum(H, floor)
            XHt = X @ H.T
            if it == 1 or it % 5 == 0 or it == int(self.max_iter):
                residual = X - W @ H
                obj = float(0.5 * np.sum(residual ** 2) + 0.5 * lam * (np.sum(W ** 2) + np.sum(H ** 2)))
                if not np.isfinite(obj):
                    raise M21RepresentationError("NMF produced non-finite objective")
                objective_history.append(obj)
                if it > 1:
                    rel = abs(prev_obj - obj) / max(1.0, abs(prev_obj))
                    if rel <= float(self.tolerance):
                        converged = True
                        last_obj = obj
                        break
                prev_obj = obj
                last_obj = obj
        # Final exact objective. If final history missing, add it.
        residual = X - W @ H
        final_obj = float(0.5 * np.sum(residual ** 2) + 0.5 * lam * (np.sum(W ** 2) + np.sum(H ** 2)))
        if not np.isfinite(final_obj):
            raise M21RepresentationError("NMF final objective non-finite")
        if len(objective_history) == 0 or it == 1:
            objective_history.append(final_obj)
        else:
            if abs(objective_history[-1] - final_obj) > 1e-15:
                objective_history.append(final_obj)
        if not converged and len(objective_history) >= 2:
            rel = abs(objective_history[-2] - objective_history[-1]) / max(1.0, abs(objective_history[-2]))
            if rel <= float(self.tolerance):
                converged = True
        # Deterministic factor scale normalization: unit-norm H rows; absorb norm in W.
        scales = np.linalg.norm(H, axis=1)
        if np.any(~np.isfinite(scales)) or np.any(scales <= 1e-12):
            raise M21RepresentationError("NMF degenerate factor scale")
        H = H / scales[:, None]
        W = W * scales[None, :]
        # Deterministic ordering by descending mean W usage, tie by H rounded lexicographic.
        def _key(j: int) -> tuple[float, tuple[float, ...]]:
            return (-float(W[:, j].sum()), tuple(float(v) for v in np.round(H[j, :], 12)))
        perm = sorted(range(k), key=_key)
        H = H[perm, :]
        W = W[:, perm]
        scales = scales[perm]
        if not bool(np.isfinite(H).all()) or np.any(H <= 0.0):
            raise M21RepresentationError("NMF basis non-finite or nonpositive")
        if not bool(np.isfinite(W).all()) or np.any(W <= 0.0):
            raise M21RepresentationError("NMF coefficients non-finite or negative")
        self.encoder_ = enc
        self.category_columns_ = list(design.columns)
        self.basis_ = H
        self.factor_scales_ = scales
        self.init_floor_ = floor
        self.convergence_ = {
            "converged_relative_objective": bool(converged),
            "iterations": int(it),
            "max_iter": int(self.max_iter),
            "tolerance": float(self.tolerance),
            "objective_initial_or_early": float(objective_history[0]),
            "objective_final": float(final_obj),
            "objective_history_sample": [float(v) for v in objective_history],
            "objective_non_increasing": bool(all(objective_history[i + 1] <= objective_history[i] + 1e-8 for i in range(len(objective_history) - 1))),
            "all_nonnegative": bool(np.all(W >= 0.0) and np.all(H >= 0.0)),
            "l2_stabilization": float(lam),
            "init": "NNDSVD-style positive-part truncated SVD with fixed positive floor for zero entries",
            "init_floor": floor,
        }
        # Independent per-row NNLS projection of training data for reconstruction diagnostics.
        train_w = self._project_matrix(X)
        self.training_reconstruction_ = self._reconstruction_diagnostics(X, train_w)
        self.fitted_ = True
        return self

    def _check(self) -> None:
        if not self.fitted_ or self.encoder_ is None or self.basis_ is None or self.category_columns_ is None:
            raise M21RepresentationError("NMF is not fitted")

    def _project_one(self, x: np.ndarray) -> np.ndarray:
        H = self.basis_
        assert H is not None
        k = H.shape[0]
        lam = float(self.l2_stabilization)
        # Augmented NNLS for min ||H^T w - x||^2 + lam ||w||^2, w>=0.
        A = np.vstack([H.T, np.sqrt(max(lam, 0.0)) * np.eye(k)])
        b = np.concatenate([np.asarray(x, dtype=float), np.zeros(k, dtype=float)])
        w, _ = nnls(A, b)
        if not bool(np.isfinite(w).all()) or np.any(w < -1e-12):
            raise M21RepresentationError("NMF independent projection failed/non-finite")
        return np.maximum(np.asarray(w, dtype=float), 0.0)

    def _project_matrix(self, X: np.ndarray) -> np.ndarray:
        rows = [self._project_one(X[i, :]) for i in range(X.shape[0])]
        return np.vstack(rows) if rows else np.zeros((0, int(self.factors)), dtype=float)

    def _reconstruction_diagnostics(self, X: np.ndarray, W: np.ndarray) -> dict[str, Any]:
        H = self.basis_
        assert H is not None
        recon = W @ H
        residual = X - recon
        frob_sq = float(np.sum(residual ** 2))
        total_sq = float(np.sum(X ** 2))
        col_mean = X.mean(axis=0)
        marginal_res = X - col_mean[None, :]
        marginal_sq = float(np.sum(marginal_res ** 2))
        mean_row_sq = float(np.mean(np.sum(residual ** 2, axis=1))) if len(X) else 0.0
        rel_improve = float(1.0 - frob_sq / marginal_sq) if marginal_sq > 0 else 0.0
        # Factor utilization and correlations.
        factor_means = W.mean(axis=0).tolist() if len(W) else [0.0] * H.shape[0]
        factor_positive_fraction = [float(np.mean(W[:, j] > 1e-12)) if len(W) else 0.0 for j in range(W.shape[1])]
        if W.shape[1] > 1 and len(W) > 1 and np.all(W.std(axis=0) > 1e-12):
            corr = np.corrcoef(W, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            max_abs_corr = float(np.max(np.abs(corr - np.eye(corr.shape[0]))))
        else:
            max_abs_corr = 0.0
        svals = np.linalg.svd(H, compute_uv=False)
        eff_rank = int(np.sum(svals > 1e-8 * max(1.0, float(svals[0])))) if len(svals) else 0
        return {
            "training_rows": int(X.shape[0]),
            "category_count": int(X.shape[1]),
            "reconstruction_frobenius_squared": frob_sq,
            "input_frobenius_squared": total_sq,
            "normalized_reconstruction_error": float(np.sqrt(frob_sq / max(total_sq, 1e-12))),
            "mean_row_squared_error": mean_row_sq,
            "marginal_reference_frobenius_squared": marginal_sq,
            "relative_frobenius_error_improvement_vs_training_marginal": rel_improve,
            "factor_utilization_mean_coefficient": factor_means,
            "factor_positive_fraction": factor_positive_fraction,
            "factor_max_abs_correlation": max_abs_corr,
            "basis_effective_rank": eff_rank,
            "min_coefficient": float(np.min(W)) if len(W) else 0.0,
            "max_coefficient": float(np.max(W)) if len(W) else 0.0,
        }

    def transform_with_diagnostics(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._check()
        design, rdiag = self.encoder_.transform_with_diagnostics(frame)
        design = design.loc[:, list(self.category_columns_)]
        X = design.to_numpy(dtype=float)
        if len(X) == 0:
            out = pd.DataFrame({f"m21_nmf::{j:02d}": np.zeros(0, dtype=float) for j in range(int(self.factors))})
            return out, {"rows": 0, **rdiag}
        if not bool(np.isfinite(X).all()) or np.any(X < -1e-12):
            raise M21RepresentationError("NMF query design invalid")
        W = self._project_matrix(np.maximum(X, 0.0))
        if not bool(np.isfinite(W).all()) or np.any(W < -1e-12):
            raise M21RepresentationError("NMF query coefficients invalid")
        out = pd.DataFrame({f"m21_nmf::{j:02d}": W[:, j] for j in range(W.shape[1])})
        diag = {
            **rdiag,
            "rows": int(len(X)),
            "out_of_support_rate": float(rdiag.get("out_of_support_rate_by_field_cell", 0.0)),
            "query_reconstruction": self._reconstruction_diagnostics(np.maximum(X, 0.0), W),
            "converged_relative_objective": bool((self.convergence_ or {}).get("converged_relative_objective", False)),
            "iterations": int((self.convergence_ or {}).get("iterations", 0)),
        }
        return out.reset_index(drop=True), diag

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame)[0]

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return stable_json_state({
            "factors": int(self.factors),
            "support_min": int(self.support_min),
            "l2_stabilization": float(self.l2_stabilization),
            "max_iter": int(self.max_iter),
            "tolerance": float(self.tolerance),
            "init_floor": float(self.init_floor),
            "encoder": self.encoder_.state_dict(),
            "category_columns": self.category_columns_,
            "basis": self.basis_,
            "factor_scales": self.factor_scales_,
            "convergence": self.convergence_,
            "training_reconstruction": self.training_reconstruction_,
        })

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "NonnegativeMatrixFactorization":
        return cls(
            factors=int(state["factors"]),
            support_min=int(state["support_min"]),
            l2_stabilization=float(state["l2_stabilization"]),
            max_iter=int(state["max_iter"]),
            tolerance=float(state["tolerance"]),
            init_floor=float(state["init_floor"]),
            encoder_=RareCategoricalEncoder.from_state(state["encoder"]),
            category_columns_=list(state["category_columns"]),
            basis_=np.asarray(state["basis"], dtype=float),
            factor_scales_=np.asarray(state["factor_scales"], dtype=float),
            init_floor_=float(state["init_floor"]),
            convergence_=dict(state["convergence"]),
            training_reconstruction_=dict(state["training_reconstruction"]),
            fitted_=True,
        )

    def release(self) -> None:
        self.encoder_ = None
        self.category_columns_ = None
        self.basis_ = None
        self.factor_scales_ = None
        self.convergence_ = None
        self.training_reconstruction_ = None
        self.fitted_ = False
