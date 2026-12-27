"""M21.1 numerical audit, signed-equivalence and generalized ridge utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, qr, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.modeling.types import SurvivalTargets


class M21_1MathError(RuntimeError):
    """Invalid matrix, penalty, numerical decomposition or fit failure."""


# ---------------------------------------------------------------------------
# Signed duplicate equivalence / matrix audit
# ---------------------------------------------------------------------------


def _union_find_components(n: int, edges: Sequence[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [sorted(v) for v in sorted(groups.values(), key=lambda g: (min(g), len(g)))]


def signed_equivalence_classes(
    matrix: np.ndarray,
    feature_names: Sequence[str],
    *,
    x_count: int,
    numerical_identity_abs_tol: float,
    signed_equivalence_abs_tol: float,
    prefer_x_canonical: bool = False,
) -> list[dict[str, Any]]:
    """Deterministic pairwise signed-equivalence classes on training columns.

    Two columns are in the same signed-equivalence class when max|a-b| or
    max|a+b| <= signed_equivalence_abs_tol. Numerical-identity edges use the
    separately predeclared (usually smaller/equal) numerical tolerance.
    """
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] != len(feature_names) or M.shape[0] == 0:
        raise M21_1MathError("Signed-equivalence matrix shape or feature names mismatch")
    if not bool(np.isfinite(M).all()):
        raise M21_1MathError("Signed-equivalence matrix contains non-finite values")
    q = M.shape[1]
    edges: list[tuple[int, int]] = []
    same_sign = np.zeros((q, q), dtype=bool)
    opposite_sign = np.zeros((q, q), dtype=bool)
    for j in range(q):
        for k in range(j + 1, q):
            diff = float(np.max(np.abs(M[:, j] - M[:, k])))
            if diff <= signed_equivalence_abs_tol:
                edges.append((j, k))
                opposite_sign[j, k] = opposite_sign[k, j] = False
                same_sign[j, k] = same_sign[k, j] = diff <= numerical_identity_abs_tol
                continue
            summ = float(np.max(np.abs(M[:, j] + M[:, k])))
            if summ <= signed_equivalence_abs_tol:
                edges.append((j, k))
                opposite_sign[j, k] = opposite_sign[k, j] = True
                same_sign[j, k] = same_sign[k, j] = False
    components = _union_find_components(q, edges)
    classes: list[dict[str, Any]] = []
    for members in components:
        x_members = [j for j in members if j < x_count]
        if prefer_x_canonical and x_members:
            canonical = x_members[0]
        else:
            canonical = members[0]
        signs: dict[int, int] = {}
        byte_flags: dict[int, bool] = {}
        canonical_bytes = np.ascontiguousarray(M[:, canonical], dtype=np.float64).tobytes()
        for j in members:
            if j == canonical:
                signs[j] = 1
            else:
                diff = float(np.max(np.abs(M[:, j] - M[:, canonical])))
                summ = float(np.max(np.abs(M[:, j] + M[:, canonical])))
                if diff <= signed_equivalence_abs_tol:
                    signs[j] = 1
                elif summ <= signed_equivalence_abs_tol:
                    signs[j] = -1
                else:
                    raise M21_1MathError(
                        f"Non-transitive signed-equivalence component at {j}/{canonical}"
                    )
            byte_flags[j] = (
                np.ascontiguousarray(M[:, j], dtype=np.float64).tobytes() == canonical_bytes
            )
        classes.append({
            "canonical_index": int(canonical),
            "canonical_feature": str(feature_names[canonical]),
            "members": [int(j) for j in members],
            "member_features": [str(feature_names[j]) for j in members],
            "multiplicity": int(len(members)),
            "redundant_columns": int(len(members) - 1),
            "unordered_pairs": int(len(members) * (len(members) - 1) // 2),
            "signs_relative_to_canonical": {str(j): int(signs[j]) for j in members},
            "negative_relative_sign_count": int(sum(1 for j in members if signs[j] < 0)),
            "byte_identical_to_canonical": {str(j): bool(byte_flags[j]) for j in members},
            "x_member_indices": [int(j) for j in members if j < x_count],
            "z_member_indices": [int(j) for j in members if j >= x_count],
        })
    return classes


def byte_group_audit(matrix: np.ndarray) -> dict[str, Any]:
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2 or not bool(np.isfinite(M).all()):
        raise M21_1MathError("Byte-group matrix invalid or non-finite")
    groups: dict[bytes, list[int]] = {}
    for j in range(M.shape[1]):
        key = np.ascontiguousarray(M[:, j], dtype=np.float64).tobytes()
        groups.setdefault(key, []).append(j)
    sizes = [len(v) for v in groups.values()]
    hist_repeated = sum(s - 1 for s in sizes)
    unordered = sum(s * (s - 1) // 2 for s in sizes)
    multi = [sorted(v) for v in groups.values() if len(v) > 1]
    return {
        "number_of_columns": int(M.shape[1]),
        "distinct_byte_groups": int(len(groups)),
        "historical_repeated_column_counter": int(hist_repeated),
        "redundant_columns": int(hist_repeated),
        "duplicate_equivalence_classes": int(len(multi)),
        "unordered_duplicate_pairs": int(unordered),
        "max_group_multiplicity": int(max(sizes) if sizes else 0),
        "duplicate_groups": multi,
    }


def duplicate_audit(
    matrix: np.ndarray,
    feature_names: Sequence[str],
    *,
    x_count: int,
    numerical_identity_abs_tol: float,
    signed_equivalence_abs_tol: float,
) -> dict[str, Any]:
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] != len(feature_names):
        raise M21_1MathError("Duplicate audit shape mismatch")
    byte_a = byte_group_audit(M)
    classes = signed_equivalence_classes(
        M, feature_names, x_count=x_count,
        numerical_identity_abs_tol=numerical_identity_abs_tol,
        signed_equivalence_abs_tol=signed_equivalence_abs_tol,
        prefer_x_canonical=False,
    )
    multi = [c for c in classes if c["multiplicity"] > 1]
    signed_redundant = sum(c["redundant_columns"] for c in multi)
    signed_pairs = sum(c["unordered_pairs"] for c in multi)
    # Numerical-identical classes use same-sign only, via exact matrix construction trick
    # of pair checks limited to abs diff; compute directly.
    q = M.shape[1]
    edges = []
    for j in range(q):
        for k in range(j + 1, q):
            if float(np.max(np.abs(M[:, j] - M[:, k]))) <= numerical_identity_abs_tol:
                edges.append((j, k))
    num_components = _union_find_components(q, edges)
    num_multi = [g for g in num_components if len(g) > 1]
    num_redundant = sum(len(g) - 1 for g in num_multi)
    num_pairs = sum(len(g) * (len(g) - 1) // 2 for g in num_multi)
    exact_negative_pairs = 0
    for j in range(q):
        for k in range(j + 1, q):
            if float(np.max(np.abs(M[:, j] + M[:, k]))) <= signed_equivalence_abs_tol:
                exact_negative_pairs += 1
    return {
        "byte_identical": byte_a,
        "numerically_identical": {
            "redundant_columns": int(num_redundant),
            "duplicate_equivalence_classes": int(len(num_multi)),
            "unordered_duplicate_pairs": int(num_pairs),
            "max_group_multiplicity": int(max((len(g) for g in num_multi), default=1)),
        },
        "signed_equivalence": {
            "classes": classes,
            "non_singleton_classes": multi,
            "signed_equivalence_class_count": int(len(multi)),
            "redundant_columns": int(signed_redundant),
            "unordered_pairs": int(signed_pairs),
            "max_group_multiplicity": int(max((c["multiplicity"] for c in multi), default=1)),
            "negative_relative_sign_columns": int(sum(c["negative_relative_sign_count"] for c in multi)),
            "exact_negative_unordered_pairs": int(exact_negative_pairs),
        },
    }


def matrix_spectrum_audit(
    matrix: np.ndarray,
    feature_names: Sequence[str],
    *,
    rank_abs_tol: float,
    rank_rel_tol: float,
    near_duplicate_thresholds: Sequence[float],
) -> dict[str, Any]:
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] != len(feature_names) or M.shape[0] == 0:
        raise M21_1MathError("Spectrum audit matrix mismatch")
    if not bool(np.isfinite(M).all()):
        raise M21_1MathError("Spectrum audit matrix non-finite")
    n, q = M.shape
    means = M.mean(axis=0)
    stds = M.std(axis=0, ddof=0)
    s = np.linalg.svd(M, compute_uv=False)
    s0 = float(s[0]) if len(s) else 0.0
    cutoff = max(float(rank_abs_tol), float(rank_rel_tol) * s0)
    rank = int(np.sum(s > cutoff))
    energy = s ** 2
    total_energy = float(energy.sum())
    if total_energy > 0.0:
        p = energy / total_energy
        eff_rank_entropy = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-300)))))
        stable_rank = float(total_energy / (s0 ** 2)) if s0 > 0 else 0.0
    else:
        eff_rank_entropy = 0.0
        stable_rank = 0.0
    cond_retained = float(s0 / s[rank - 1]) if rank > 0 and s[rank - 1] > 0 else None
    max_abs = float(np.max(np.abs(M)))
    max_abs_col_mean = float(np.max(np.abs(means)))
    max_abs_col_std_dev = float(np.max(np.abs(stds - 1.0)))
    zero_var = int(np.sum(stds <= 1e-15))
    corr_stats: dict[str, Any] = {
        "computable": bool(q > 1 and n > 1 and zero_var == 0),
        "max_abs_offdiagonal_correlation": None,
        "mean_abs_offdiagonal_correlation": None,
        "pairs_ge_threshold": {},
        "top_pairs": [],
    }
    if corr_stats["computable"]:
        corr = np.corrcoef(M, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        off = np.abs(corr - np.eye(q))
        tri = np.triu_indices(q, k=1)
        vals = off[tri]
        corr_stats["max_abs_offdiagonal_correlation"] = float(vals.max()) if len(vals) else 0.0
        corr_stats["mean_abs_offdiagonal_correlation"] = float(vals.mean()) if len(vals) else 0.0
        for threshold in near_duplicate_thresholds:
            corr_stats["pairs_ge_threshold"][f"{float(threshold):g}"] = int(np.sum(vals >= float(threshold)))
        order = np.argsort(-vals)[: min(10, len(vals))]
        top = []
        for idx in order:
            j, k = int(tri[0][idx]), int(tri[1][idx])
            top.append({
                "feature_a": str(feature_names[j]),
                "feature_b": str(feature_names[k]),
                "abs_correlation": float(vals[idx]),
            })
        corr_stats["top_pairs"] = top
    return {
        "rows": int(n),
        "columns": int(q),
        "feature_names": [str(x) for x in feature_names],
        "column_mean_min": float(np.min(means)),
        "column_mean_max": float(np.max(means)),
        "column_mean_max_abs": max_abs_col_mean,
        "column_std_min": float(np.min(stds)),
        "column_std_max": float(np.max(stds)),
        "column_std_max_abs_deviation_from_one": max_abs_col_std_dev,
        "zero_variance_columns": zero_var,
        "max_abs_matrix_entry": max_abs,
        "rank_abs_tol": float(rank_abs_tol),
        "rank_rel_tol": float(rank_rel_tol),
        "rank_singular_value_cutoff": float(cutoff),
        "numerical_rank": int(rank),
        "rank_deficiency": int(q - rank),
        "singular_values_all": [float(v) for v in s],
        "singular_value_max": s0,
        "singular_value_min_retained": float(s[rank - 1]) if rank > 0 else None,
        "singular_value_max_min_retained_ratio": cond_retained,
        "raw_full_singular_value_ratio_s0_over_s_last": float(s0 / s[-1]) if len(s) and s[-1] > 0 else None,
        "effective_rank_entropy": eff_rank_entropy,
        "stable_rank": stable_rank,
        "frobenius_norm": float(np.sqrt(total_energy)),
        "correlation_diagnostics": corr_stats,
    }


# ---------------------------------------------------------------------------
# Projection and orthogonal compression transforms
# ---------------------------------------------------------------------------


@dataclass
class ProjectionTransform:
    B: np.ndarray  # qX x qZ
    V_res: np.ndarray  # qZ x r_res
    rank_x: int
    rank_z: int
    rank_w: int
    rank_z_parallel: int
    rank_z_residual: int
    x_cutoff: float
    residual_cutoff: float

    def residual_coordinates(self, X_query: np.ndarray, Z_query: np.ndarray) -> np.ndarray:
        Xq = np.asarray(X_query, dtype=np.float64)
        Zq = np.asarray(Z_query, dtype=np.float64)
        if Xq.ndim != 2 or Zq.ndim != 2 or Xq.shape[0] != Zq.shape[0]:
            raise M21_1MathError("Projection query X/Z shape mismatch")
        if Xq.shape[1] != self.B.shape[0] or Zq.shape[1] != self.B.shape[1]:
            raise M21_1MathError("Projection query feature count mismatch")
        if not bool(np.isfinite(Xq).all()) or not bool(np.isfinite(Zq).all()):
            raise M21_1MathError("Projection query contains non-finite values")
        Z_res = Zq - Xq @ self.B
        return Z_res @ self.V_res

    def residual_matrix(self, X_query: np.ndarray, Z_query: np.ndarray) -> np.ndarray:
        Xq = np.asarray(X_query, dtype=np.float64)
        Zq = np.asarray(Z_query, dtype=np.float64)
        return Zq - Xq @ self.B

    def state_dict(self) -> dict[str, Any]:
        return {
            "B": self.B.tolist(),
            "V_res": self.V_res.tolist(),
            "rank_x": int(self.rank_x),
            "rank_z": int(self.rank_z),
            "rank_w": int(self.rank_w),
            "rank_z_parallel": int(self.rank_z_parallel),
            "rank_z_residual": int(self.rank_z_residual),
            "x_cutoff": float(self.x_cutoff),
            "residual_cutoff": float(self.residual_cutoff),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "ProjectionTransform":
        return cls(
            B=np.asarray(state["B"], dtype=np.float64),
            V_res=np.asarray(state["V_res"], dtype=np.float64),
            rank_x=int(state["rank_x"]), rank_z=int(state["rank_z"]), rank_w=int(state["rank_w"]),
            rank_z_parallel=int(state["rank_z_parallel"]),
            rank_z_residual=int(state["rank_z_residual"]),
            x_cutoff=float(state["x_cutoff"]), residual_cutoff=float(state["residual_cutoff"]),
        )


@dataclass
class SVDCompressionTransform:
    V_r: np.ndarray  # p x r
    rank: int
    retained_singular_values: np.ndarray
    cutoff: float

    def transform(self, W_query: np.ndarray) -> np.ndarray:
        Wq = np.asarray(W_query, dtype=np.float64)
        if Wq.ndim != 2 or Wq.shape[1] != self.V_r.shape[0]:
            raise M21_1MathError("SVD compression query shape mismatch")
        if not bool(np.isfinite(Wq).all()):
            raise M21_1MathError("SVD compression query non-finite")
        return Wq @ self.V_r

    def state_dict(self) -> dict[str, Any]:
        return {
            "V_r": self.V_r.tolist(),
            "rank": int(self.rank),
            "retained_singular_values": self.retained_singular_values.tolist(),
            "cutoff": float(self.cutoff),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "SVDCompressionTransform":
        return cls(
            V_r=np.asarray(state["V_r"], dtype=np.float64),
            rank=int(state["rank"]),
            retained_singular_values=np.asarray(state["retained_singular_values"], dtype=np.float64),
            cutoff=float(state["cutoff"]),
        )


def fit_svd_compression(
    W_train: np.ndarray,
    *,
    rank_abs_tol: float,
    rank_rel_tol: float,
) -> tuple[SVDCompressionTransform, dict[str, Any]]:
    W = np.asarray(W_train, dtype=np.float64)
    if W.ndim != 2 or not bool(np.isfinite(W).all()):
        raise M21_1MathError("SVD compression training matrix invalid")
    _, s, vt = np.linalg.svd(W, full_matrices=False)
    cutoff = max(float(rank_abs_tol), float(rank_rel_tol) * (float(s[0]) if len(s) else 0.0))
    rank = int(np.sum(s > cutoff))
    if rank < 1:
        raise M21_1MathError("SVD compression retains zero directions")
    V_r = vt[:rank, :].T
    transform = SVDCompressionTransform(
        V_r=np.asarray(V_r, dtype=np.float64),
        rank=rank,
        retained_singular_values=np.asarray(s[:rank], dtype=np.float64),
        cutoff=float(cutoff),
    )
    Q = transform.transform(W)
    return transform, {
        "input_shape": list(W.shape),
        "rank": rank,
        "cutoff": float(cutoff),
        "retained_singular_values": [float(v) for v in s[:rank]],
        "dropped_singular_values_max": float(s[rank]) if rank < len(s) else 0.0,
        "reconstruction_max_abs_error": float(np.max(np.abs(Q @ V_r.T - W))) if W.size else 0.0,
        "V_r_fingerprint": fingerprint_array(V_r),
    }


@dataclass
class QRGeneralizedTransform:
    B: np.ndarray  # n x r orthonormal basis
    A: np.ndarray  # r x p
    P: np.ndarray  # r x r generalized penalty matrix (A A^T)^-1
    rank: int
    cutoff: float
    reconstruction_max_abs_error: float
    penalty_min_eigenvalue: float
    penalty_max_eigenvalue: float
    penalty_condition_number: float

    def recover_beta(self, theta: np.ndarray) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        if len(th) != self.A.shape[0] or not bool(np.isfinite(th).all()):
            raise M21_1MathError("QR generalized theta shape/nonfinite mismatch")
        beta = self.A.T @ (self.P @ th)
        if not bool(np.isfinite(beta).all()):
            raise M21_1MathError("QR generalized beta recovery non-finite")
        return beta

    def predict_from_thetal(self, theta: np.ndarray, W_query: np.ndarray) -> np.ndarray:
        beta = self.recover_beta(theta)
        Wq = np.asarray(W_query, dtype=np.float64)
        if Wq.ndim != 2 or Wq.shape[1] != self.A.shape[1]:
            raise M21_1MathError("QR generalized query shape mismatch")
        out = Wq @ beta
        if not bool(np.isfinite(out).all()):
            raise M21_1MathError("QR generalized prediction non-finite")
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "B": self.B.tolist(), "A": self.A.tolist(), "P": self.P.tolist(),
            "rank": int(self.rank), "cutoff": float(self.cutoff),
            "reconstruction_max_abs_error": float(self.reconstruction_max_abs_error),
            "penalty_min_eigenvalue": float(self.penalty_min_eigenvalue),
            "penalty_max_eigenvalue": float(self.penalty_max_eigenvalue),
            "penalty_condition_number": float(self.penalty_condition_number),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "QRGeneralizedTransform":
        return cls(
            B=np.asarray(state["B"], dtype=np.float64),
            A=np.asarray(state["A"], dtype=np.float64),
            P=np.asarray(state["P"], dtype=np.float64),
            rank=int(state["rank"]), cutoff=float(state["cutoff"]),
            reconstruction_max_abs_error=float(state["reconstruction_max_abs_error"]),
            penalty_min_eigenvalue=float(state["penalty_min_eigenvalue"]),
            penalty_max_eigenvalue=float(state["penalty_max_eigenvalue"]),
            penalty_condition_number=float(state["penalty_condition_number"]),
        )


def fit_qr_generalized_transform(
    W_train: np.ndarray,
    *,
    rank_abs_tol: float,
    rank_rel_tol: float,
) -> tuple[QRGeneralizedTransform, dict[str, Any]]:
    W = np.asarray(W_train, dtype=np.float64)
    if W.ndim != 2 or not bool(np.isfinite(W).all()):
        raise M21_1MathError("QR generalized training matrix invalid")
    n, p = W.shape
    s = np.linalg.svd(W, compute_uv=False)
    cutoff = max(float(rank_abs_tol), float(rank_rel_tol) * (float(s[0]) if len(s) else 0.0))
    rank = int(np.sum(s > cutoff))
    if rank < 1:
        raise M21_1MathError("QR generalized transform rank is zero")
    Qfull, Rfull, pivotal = qr(W, pivoting=True, mode="economic")
    if Qfull.shape[1] < rank:
        raise M21_1MathError("Pivoted QR basis smaller than required rank")
    B = np.asarray(Qfull[:, :rank], dtype=np.float64)
    A = np.asarray(B.T @ W, dtype=np.float64)
    recon = float(np.max(np.abs(B @ A - W))) if W.size else 0.0
    if recon > max(1e-8, 1e-10 * float(np.max(np.abs(W)))):
        raise M21_1MathError(f"QR generalized reconstruction residual too large: {recon}")
    C = A @ A.T
    if C.shape != (rank, rank) or not bool(np.isfinite(C).all()):
        raise M21_1MathError("A A^T invalid")
    if float(np.max(np.abs(C - C.T))) > 1e-10 * max(1.0, float(np.max(np.abs(C)))):
        raise M21_1MathError("A A^T not symmetric")
    # Stable generalized penalty P = (A A^T)^{-1} from SVD of A, avoiding
    # explicit inverse of an ill-conditioned Gram matrix.
    ua, sa, _vta = np.linalg.svd(A, full_matrices=False)
    if len(sa) != rank or float(sa[-1]) <= 0.0 or not bool(np.isfinite(sa).all()):
        raise M21_1MathError("A is not full row rank for generalized penalty")
    P = (ua / (sa ** 2)[None, :]) @ ua.T
    P = 0.5 * (P + P.T)
    if not bool(np.isfinite(P).all()):
        raise M21_1MathError("Generalized penalty matrix non-finite")
    eig = np.linalg.eigvalsh(P)
    if float(eig[0]) <= 0.0:
        raise M21_1MathError("Generalized penalty matrix not positive definite")
    transform = QRGeneralizedTransform(
        B=B, A=A, P=P, rank=rank, cutoff=float(cutoff),
        reconstruction_max_abs_error=recon,
        penalty_min_eigenvalue=float(eig[0]),
        penalty_max_eigenvalue=float(eig[-1]),
        penalty_condition_number=float(eig[-1] / eig[0]),
    )
    return transform, {
        "rank": rank,
        "cutoff": float(cutoff),
        "pivotal_indices": [int(v) for v in pivotal[:rank]],
        "qr_reconstruction_max_abs_error": recon,
        "A_shape": list(A.shape),
        "A_singular_value_min": float(sa[-1]),
        "A_singular_value_max": float(sa[0]),
        "A_A_condition_number": float((sa[0] / sa[-1]) ** 2),
        "penalty_min_eigenvalue": float(eig[0]),
        "penalty_max_eigenvalue": float(eig[-1]),
        "penalty_condition_number": float(eig[-1] / eig[0]),
        "penalty_fingerprint": fingerprint_array(P),
    }


def build_projection_transform(
    X_train: np.ndarray,
    Z_train: np.ndarray,
    *,
    rank_abs_tol: float,
    rank_rel_tol: float,
    near_thresholds: Sequence[float] = (0.95, 0.999, 0.9999),
) -> tuple[ProjectionTransform, dict[str, Any]]:
    X = np.asarray(X_train, dtype=np.float64)
    Z = np.asarray(Z_train, dtype=np.float64)
    if X.ndim != 2 or Z.ndim != 2 or X.shape[0] != Z.shape[0]:
        raise M21_1MathError("Projection X/Z shape mismatch")
    if X.shape[0] == 0 or X.shape[1] == 0 or Z.shape[1] == 0:
        raise M21_1MathError("Projection requires non-empty X and Z")
    if not bool(np.isfinite(X).all()) or not bool(np.isfinite(Z).all()):
        raise M21_1MathError("Projection training matrix non-finite")
    n, qx = X.shape
    qz = Z.shape[1]
    ux, sx, vxt = np.linalg.svd(X, full_matrices=False)
    cutoff_x = max(float(rank_abs_tol), float(rank_rel_tol) * (float(sx[0]) if len(sx) else 0.0))
    rank_x = int(np.sum(sx > cutoff_x))
    if rank_x < 1:
        raise M21_1MathError("X has zero numerical rank")
    pinv_x = (vxt[:rank_x, :].T / sx[:rank_x][None, :]) @ ux[:, :rank_x].T
    B = np.asarray(pinv_x @ Z, dtype=np.float64)
    Z_parallel = X @ B
    Z_residual = Z - Z_parallel
    if not bool(np.isfinite(B).all()) or not bool(np.isfinite(Z_residual).all()):
        raise M21_1MathError("Projection produced non-finite matrices")
    u_r, s_r, vt_r = np.linalg.svd(Z_residual, full_matrices=False)
    cutoff_r = max(float(rank_abs_tol), float(rank_rel_tol) * (float(s_r[0]) if len(s_r) else 0.0))
    rank_res = int(np.sum(s_r > cutoff_r)) if len(s_r) and s_r[0] > float(rank_abs_tol) else 0
    V_res = np.asarray(vt_r[:rank_res, :].T, dtype=np.float64) if rank_res > 0 else np.zeros((qz, 0), dtype=np.float64)
    transform = ProjectionTransform(
        B=B, V_res=V_res, rank_x=rank_x,
        rank_z=int(np.sum(np.linalg.svd(Z, compute_uv=False) > max(float(rank_abs_tol), float(rank_rel_tol) * float(np.linalg.svd(Z, compute_uv=False)[0])))),
        rank_w=int(np.sum(np.linalg.svd(np.concatenate([X, Z], axis=1), compute_uv=False) > max(float(rank_abs_tol), float(rank_rel_tol) * float(np.linalg.svd(np.concatenate([X, Z], axis=1), compute_uv=False)[0])))),
        rank_z_parallel=int(np.sum(np.linalg.svd(Z_parallel, compute_uv=False) > cutoff_x)),
        rank_z_residual=rank_res,
        x_cutoff=float(cutoff_x), residual_cutoff=float(cutoff_r),
    )
    # Rank sanity checks: parallel and residual ranks individually cannot exceed rank(Z);
    # their sum can exceed rank(Z) because column pairs can couple components.
    if transform.rank_z_parallel > transform.rank_z or transform.rank_z_residual > transform.rank_z:
        raise M21_1MathError(
            f"Projection component rank exceeds rank(Z): par={transform.rank_z_parallel}, res={transform.rank_z_residual}, rank_z={transform.rank_z}"
        )
    if transform.rank_z > transform.rank_z_parallel + transform.rank_z_residual:
        raise M21_1MathError(
            f"Projection rank sum below rank(Z): {transform.rank_z_parallel}+{transform.rank_z_residual}<{transform.rank_z}"
        )
    if transform.rank_x + transform.rank_z_residual != transform.rank_w:
        raise M21_1MathError(
            f"Projection rank increment mismatch: {transform.rank_x}+{transform.rank_z_residual}!={transform.rank_w}"
        )
    orth = X.T @ Z_residual
    max_abs_orth = float(np.max(np.abs(orth))) if orth.size else 0.0
    norm_x = float(np.linalg.norm(X))
    norm_res = float(np.linalg.norm(Z_residual))
    rel_orth = float(max_abs_orth / max(norm_x * norm_res, 1e-300))
    recon_resid = float(np.max(np.abs(Z_parallel + Z_residual - Z))) if Z.size else 0.0
    Z_energy = float(np.sum(Z ** 2))
    par_energy = float(np.sum(Z_parallel ** 2))
    res_energy = float(np.sum(Z_residual ** 2))
    col_z_norm2 = np.sum(Z ** 2, axis=0)
    col_res_norm2 = np.sum(Z_residual ** 2, axis=0)
    col_res_frac = np.where(col_z_norm2 > 0, col_res_norm2 / col_z_norm2, 0.0)
    B_s = np.linalg.svd(B, compute_uv=False)
    B_rank = int(np.sum(B_s > cutoff_x))
    B_cond_retained = float(B_s[0] / B_s[B_rank - 1]) if B_rank > 0 else None
    zero_residual_columns = int(np.sum(np.sqrt(np.maximum(col_res_norm2, 0.0)) <= float(rank_abs_tol)))
    # Residual query transform on training (must reconstruct residual).
    Q_res_train = Z_residual @ V_res
    Q_res_train_recon = Q_res_train @ V_res.T
    stats = {
        "X_shape": list(X.shape),
        "Z_shape": list(Z.shape),
        "rank_x": transform.rank_x,
        "rank_z": transform.rank_z,
        "rank_w": transform.rank_w,
        "rank_increment_rank_w_minus_rank_x": int(transform.rank_w - transform.rank_x),
        "rank_z_parallel": transform.rank_z_parallel,
        "rank_z_residual": transform.rank_z_residual,
        "rank_z_partition_inequality_passed": True,
        "rank_z_equals_parallel_plus_residual": bool(
            transform.rank_z == transform.rank_z_parallel + transform.rank_z_residual
        ),
        "rank_w_decomposition_identity_passed": True,
        "x_rank_cutoff": float(cutoff_x),
        "residual_rank_cutoff": float(cutoff_r),
        "x_singular_values_all": [float(v) for v in sx],
        "residual_singular_values_all": [float(v) for v in s_r],
        "residual_retained_singular_values": [float(v) for v in s_r[:rank_res]],
        "z_frobenius_squared": Z_energy,
        "parallel_frobenius_squared": par_energy,
        "residual_frobenius_squared": res_energy,
        "parallel_energy_fraction": float(par_energy / Z_energy) if Z_energy > 0 else 0.0,
        "residual_energy_fraction": float(res_energy / Z_energy) if Z_energy > 0 else 0.0,
        "orthogonality_XT_Zresidual_max_abs": max_abs_orth,
        "orthogonality_XT_Zresidual_relative_frobenius": rel_orth,
        "orthogonality_abs_tol_pass": bool(max_abs_orth <= float(rank_abs_tol) * 100.0),
        "orthogonality_rel_tol_pass": bool(rel_orth <= float(rank_rel_tol)),
        "decomposition_reconstruction_max_abs_error": recon_resid,
        "zero_residual_columns": zero_residual_columns,
        "column_residual_energy_fraction_min": float(np.min(col_res_frac)),
        "column_residual_energy_fraction_median": float(np.median(col_res_frac)),
        "column_residual_energy_fraction_max": float(np.max(col_res_frac)),
        "column_residual_energies": [
            {
                "column_index": int(j),
                "residual_frobenius_squared": float(col_res_norm2[j]),
                "residual_energy_fraction": float(col_res_frac[j]),
            } for j in range(qz)
        ],
        "B_shape": list(B.shape),
        "B_rank": B_rank,
        "B_retained_singular_value_min": float(B_s[B_rank - 1]) if B_rank > 0 else None,
        "B_retained_singular_value_max": float(B_s[0]) if len(B_s) else 0.0,
        "B_condition_number_retained": B_cond_retained,
        "B_max_abs_entry": float(np.max(np.abs(B))),
        "B_fingerprint": fingerprint_array(B),
        "V_res_shape": list(V_res.shape),
        "V_res_fingerprint": fingerprint_array(V_res),
        "training_residual_compression_reconstruction_max_abs_error": float(
            np.max(np.abs(Q_res_train_recon - Z_residual))
        ) if Z_residual.size else 0.0,
        "training_residual_compressed_frobenius_squared": float(np.sum(Q_res_train ** 2)),
        "training_Z_residual_energy_fraction_preserved_by_retained_rank": (
            float(np.sum(Q_res_train ** 2) / res_energy) if res_energy > 0 else None
        ),
        "no_whitening_or_restandardization": True,
    }
    return transform, stats


def field_residual_summary(
    stats: Mapping[str, Any],
    z_feature_names: Sequence[str],
) -> dict[str, Any]:
    """Aggregate per-column residual energies by M21 source categorical field."""
    cols = list(stats["column_residual_energies"])
    fields: dict[str, dict[str, Any]] = {}
    for j, name in enumerate(z_feature_names):
        parts = str(name).split("::")
        field = parts[1] if len(parts) >= 3 and parts[0] == "m21_cat" else "__unknown__"
        rec = cols[j]
        f = fields.setdefault(field, {
            "column_count": 0,
            "residual_frobenius_squared_sum": 0.0,
            "max_column_residual_energy_fraction": 0.0,
            "column_residual_energy_fractions": [],
        })
        f["column_count"] += 1
        f["residual_frobenius_squared_sum"] += float(rec["residual_frobenius_squared"])
        f["max_column_residual_energy_fraction"] = max(
            f["max_column_residual_energy_fraction"], float(rec["residual_energy_fraction"])
        )
        f["column_residual_energy_fractions"].append(float(rec["residual_energy_fraction"]))
    total = float(stats["residual_frobenius_squared"])
    out = {}
    for field, f in sorted(fields.items()):
        out[field] = {
            "column_count": int(f["column_count"]),
            "residual_frobenius_squared_sum": float(f["residual_frobenius_squared_sum"]),
            "fraction_of_total_residual_energy": float(f["residual_frobenius_squared_sum"] / total) if total > 0 else 0.0,
            "max_column_residual_energy_fraction": float(f["max_column_residual_energy_fraction"]),
            "mean_column_residual_energy_fraction": float(np.mean(f["column_residual_energy_fractions"])),
        }
    return out


# ---------------------------------------------------------------------------
# Generalized / preconditioned pairwise ranking
# ---------------------------------------------------------------------------


def penalty_matrix_from_spec(penalty: Mapping[str, Any], dim: int) -> tuple[np.ndarray, dict[str, Any]]:
    kind = str(penalty.get("kind"))
    if kind == "scalar":
        value = float(penalty["value"])
        if not np.isfinite(value) or value <= 0.0:
            raise M21_1MathError("Scalar penalty must be positive finite")
        Q = np.eye(dim, dtype=np.float64) * value
        info = {"kind": "scalar", "lambda": value, "dimension": int(dim)}
    elif kind == "diag":
        arr = np.asarray(penalty["values"], dtype=np.float64).reshape(-1)
        if len(arr) != dim or not bool(np.isfinite(arr).all()) or np.any(arr <= 0.0):
            raise M21_1MathError("Diagonal penalty must be positive finite with matching dimension")
        Q = np.diag(arr)
        info = {
            "kind": "diag", "dimension": int(dim), "min": float(arr.min()), "max": float(arr.max()),
            "unique_rounded_values": sorted(float(v) for v in np.unique(np.round(arr, 12))),
        }
    elif kind == "matrix":
        Q = np.asarray(penalty["matrix"], dtype=np.float64)
        if Q.shape != (dim, dim) or not bool(np.isfinite(Q).all()):
            raise M21_1MathError("Matrix penalty shape/nonfinite invalid")
        asym = float(np.max(np.abs(Q - Q.T)))
        scale = max(1.0, float(np.max(np.abs(Q))))
        if asym > 1e-10 * scale:
            raise M21_1MathError("Matrix penalty is not symmetric")
        Q = 0.5 * (Q + Q.T)
        try:
            cho_factor(Q, lower=True, check_finite=True)
        except Exception as exc:
            raise M21_1MathError("Matrix penalty is not positive definite") from exc
        eig = np.linalg.eigvalsh(Q)
        if float(eig[0]) <= 0.0:
            raise M21_1MathError("Matrix penalty not positive definite")
        info = {
            "kind": "matrix", "dimension": int(dim), "min_eigenvalue": float(eig[0]),
            "max_eigenvalue": float(eig[-1]), "condition_number": float(eig[-1] / eig[0]),
            "penalty_fingerprint": fingerprint_array(Q),
        }
    else:
        raise M21_1MathError(f"Unknown penalty kind: {kind}")
    return Q, info


@dataclass
class FittedGeneralizedPairwiseRanker:
    model_id: str
    config_id: str
    penalty_info: dict[str, Any]
    coef_: np.ndarray
    objective_value: float
    gradient_norm: float
    diagnostics: dict[str, Any]

    def predict(self, X: np.ndarray) -> np.ndarray:
        M = np.asarray(X, dtype=np.float64)
        if M.ndim != 2 or M.shape[1] != len(self.coef_):
            raise M21_1MathError("Generalized ranker prediction shape mismatch")
        if not bool(np.isfinite(M).all()):
            raise M21_1MathError("Generalized ranker prediction input non-finite")
        out = M @ self.coef_
        if not bool(np.isfinite(out).all()):
            raise M21_1MathError("Generalized ranker prediction output non-finite")
        return np.asarray(out, dtype=np.float64).reshape(-1)


def pairwise_loss_gradient(
    X: np.ndarray,
    weights: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    penalty_Q: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    M = np.asarray(X, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if M.ndim != 2 or M.shape[1] != len(w) or len(a_idx) == 0:
        raise M21_1MathError("Pairwise objective input shape mismatch")
    scores = M @ w
    margins = scores[b_idx] - scores[a_idx]
    loss = float(np.mean(np.logaddexp(0.0, margins)))
    probs = expit(margins) / float(len(a_idx))
    n = M.shape[0]
    accum_b = np.bincount(b_idx, weights=probs, minlength=n)
    accum_a = np.bincount(a_idx, weights=probs, minlength=n)
    grad = M.T @ (accum_b - accum_a)
    if penalty_Q is not None:
        Q = np.asarray(penalty_Q, dtype=np.float64)
        loss += 0.5 * float(w @ (Q @ w))
        grad = grad + Q @ w
    if not np.isfinite(loss) or not bool(np.isfinite(grad).all()):
        raise M21_1MathError("Pairwise objective/gradient non-finite")
    return loss, np.asarray(grad, dtype=np.float64)


def fit_generalized_pairwise_ranking(
    X: np.ndarray | pd.DataFrame,
    targets: SurvivalTargets,
    *,
    penalty: Mapping[str, Any],
    model_id: str,
    config_id: str,
    solver_options: Mapping[str, Any],
) -> FittedGeneralizedPairwiseRanker:
    M = np.asarray(X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else X, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        raise M21_1MathError("Generalized ranker training matrix invalid")
    if not bool(np.isfinite(M).all()):
        raise M21_1MathError("Generalized ranker training matrix non-finite")
    ev = np.asarray(targets.event, dtype=int).reshape(-1)
    ti = np.asarray(targets.time, dtype=np.float64).reshape(-1)
    if len(ev) != M.shape[0]:
        raise M21_1MathError("Generalized ranker target length mismatch")
    a_idx, b_idx = build_comparable_pairs(ev, ti)
    if len(a_idx) == 0:
        raise M21_1MathError("Generalized ranker has no comparable training pairs")
    n, d = M.shape
    Q, penalty_info = penalty_matrix_from_spec(penalty, d)
    # Mathematically exact preconditioning: minimize f(w) + 0.5 w^T Q w
    # via u with w = Q^{-1/2} u and 0.5 ||u||^2.
    if penalty_info["kind"] == "diag":
        arr = np.asarray(penalty["values"], dtype=np.float64).reshape(-1)
        scale = np.sqrt(arr)
        M_pre = M / scale[None, :]

        def recover_w(u: np.ndarray) -> np.ndarray:
            return u / scale

        def unpack_u_w(u: np.ndarray) -> np.ndarray:
            return u
    else:
        L = np.linalg.cholesky(Q)
        # M_pre = M @ L^{-T}
        M_pre = solve_triangular(L, M.T, lower=True).T

        def recover_w(u: np.ndarray) -> np.ndarray:
            return solve_triangular(L.T, u, lower=False)

        def unpack_u_w(u: np.ndarray) -> np.ndarray:
            return u

    options = {
        "maxiter": int(solver_options.get("max_iter", solver_options.get("maxiter", 400))),
        "ftol": float(solver_options.get("ftol", 1e-13)),
        "gtol": float(solver_options.get("gtol", 1e-8)),
        "maxls": int(solver_options.get("maxls", 50)),
    }

    def objective_base(u: np.ndarray) -> tuple[float, np.ndarray]:
        w = recover_w(u)
        scores = M @ w
        margins = scores[b_idx] - scores[a_idx]
        loss = float(np.mean(np.logaddexp(0.0, margins))) + 0.5 * float(unpack_u_w(u) @ unpack_u_w(u))
        probs = expit(margins) / float(len(a_idx))
        g_scores = np.bincount(b_idx, weights=probs, minlength=n) - np.bincount(a_idx, weights=probs, minlength=n)
        # gradient wrt u = M_pre^T g_scores + u
        grad = M_pre.T @ g_scores + unpack_u_w(u)
        return loss, grad

    result = minimize(
        objective_base,
        np.zeros(d, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        options=options,
    )
    if not np.all(np.isfinite(result.x)) or not np.isfinite(float(result.fun)):
        raise M21_1MathError("Generalized pairwise ranking produced non-finite parameters")
    w = recover_w(result.x)
    if not bool(np.isfinite(w).all()):
        raise M21_1MathError("Generalized pairwise ranking recovered non-finite weights")
    objective, grad = pairwise_loss_gradient(M, w, a_idx, b_idx, Q)
    grad_norm = float(np.linalg.norm(grad))
    converged = bool(result.success) and np.isfinite(objective) and np.isfinite(grad_norm)
    if not converged:
        raise M21_1MathError(
            f"Generalized pairwise ranking did not converge: {result.message} (model={model_id})"
        )
    diag = {
        "library": "m21_1_numpy_scipy_preconditioned_pairwise_ranking",
        "model_id": str(model_id),
        "config_id": str(config_id),
        "objective": "uniform pairwise logistic loss + generalized positive-definite Ridge penalty",
        "n_rows": int(n),
        "n_features": int(d),
        "n_pairs": int(len(a_idx)),
        "penalty": penalty_info,
        "preconditioned": True,
        "optimizer_method": "L-BFGS-B",
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message)[:200],
        "iterations": int(getattr(result, "nit", 0)),
        "function_evaluations": int(getattr(result, "nfev", 0)),
        "objective_value": float(objective),
        "gradient_l2_norm": grad_norm,
        "convergence_status": "converged" if converged else "failed",
        "solver_options": options,
        "coef_l2_norm": float(np.linalg.norm(w)),
        "coef_l1_norm": float(np.sum(np.abs(w))),
        "coef_fingerprint": fingerprint_array(w),
    }
    return FittedGeneralizedPairwiseRanker(
        model_id=str(model_id), config_id=str(config_id), penalty_info=penalty_info,
        coef_=np.asarray(w, dtype=np.float64), objective_value=float(objective),
        gradient_norm=grad_norm, diagnostics=diag,
    )


# ---------------------------------------------------------------------------
# Generic helpers / serialization
# ---------------------------------------------------------------------------


def fingerprint_array(arr: np.ndarray) -> str:
    import hashlib
    a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
    if not bool(np.isfinite(a).all()):
        raise M21_1MathError("Cannot fingerprint non-finite array")
    return hashlib.sha256(a.tobytes()).hexdigest()


def max_abs_difference(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(aa) != len(bb):
        raise M21_1MathError("Prediction difference length mismatch")
    if len(aa) == 0:
        return 0.0
    return float(np.max(np.abs(aa - bb)))


def prediction_ties(predictions: Sequence[float] | np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
    p = np.asarray(predictions, dtype=np.float64).reshape(-1)
    return p[a_idx] == p[b_idx]


def ranking_summary(predictions: Sequence[float] | np.ndarray, a_idx: np.ndarray, b_idx: np.ndarray) -> dict[str, Any]:
    p = np.asarray(predictions, dtype=np.float64).reshape(-1)
    diff = p[a_idx] - p[b_idx]
    ties = diff == 0.0
    units = (diff > 0.0).astype(np.float64) + 0.5 * ties.astype(np.float64)
    return {
        "pair_count": int(len(diff)),
        "concordance_units": float(units.sum()),
        "concordance": float(units.mean()) if len(units) else None,
        "tied_pair_count": int(ties.sum()),
        "tied_pair_fraction": float(ties.mean()) if len(ties) else None,
        "positive_margin_count": int(np.sum(diff > 0.0)),
        "negative_margin_count": int(np.sum(diff < 0.0)),
    }
