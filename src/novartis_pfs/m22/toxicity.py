"""M22 canonical toxicity detail parser and immutable prevalence-aware feature factory.

The factory implements fit/transform separation for:
- documented total burden features,
- raw breadth/concentration summaries,
- support-aware rare pooling (fixed positive-patient support threshold 10),
- term-frequency and TF-IDF representations,
- empirical within-view composition shrinkage (alpha fixed 2.0),
- a fixed rank-2 centered SVD with deterministic sign convention,
- diagnostic documentation/total-detail coherence indicators (D01 only).

Only documented competition raw fields are used. Masked category identities are
never inferred, missing detail is never converted into observed absence, and no
outcome, identifier, validation or query-cohort statistic enters fitting.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    ALL_VIEW_COLUMNS,
    REQUIRED_RAW_COLUMNS,
    VIEW_COLUMNS,
    VIEW_FAMILY,
    VIEW_NAMES,
    VIEW_SLOT_INDICES,
    compact_canonical_json,
    sha256_text,
)


class M22ToxicityError(RuntimeError):
    """Invalid toxicity input, feature formula, support or numerical state."""


def _strip_obj(series: pd.Series) -> pd.Series:
    obj = series.astype(object)
    missing = obj.isna()
    text = obj.where(~missing, "").astype(str).str.strip()
    return text.mask(text.eq(""), pd.NA)


def _parse_nonnegative_numeric(series: pd.Series, column: str, *, require_integer: bool = True) -> np.ndarray:
    text = _strip_obj(series)
    parsed = pd.to_numeric(text, errors="coerce")
    nonmissing = text.notna().to_numpy()
    if bool((nonmissing & parsed.isna().to_numpy()).any()):
        raise M22ToxicityError(f"{column} contains non-numeric nonblank values")
    arr = parsed.to_numpy(dtype=float)
    arr[~nonmissing] = np.nan
    if bool((~np.isfinite(arr) & nonmissing).any()):
        raise M22ToxicityError(f"{column} contains non-finite values")
    finite = np.isfinite(arr)
    if bool((arr[finite] < 0.0).any()):
        raise M22ToxicityError(f"{column} contains negative count values")
    if require_integer and bool((np.floor(arr[finite]) != arr[finite]).any()):
        raise M22ToxicityError(f"{column} must contain integer count values")
    return arr


def parse_toxicity_raw_main(raw_main: pd.DataFrame, patient_ids: Sequence[str]) -> "ToxicityRawTable":
    """Parse raw main-table toxicity fields for exact requested patient ID order."""
    ids = [str(v) for v in patient_ids]
    if len(set(ids)) != len(ids):
        raise M22ToxicityError("Duplicate requested patient IDs")
    if not isinstance(raw_main, pd.DataFrame) or "USUBJID" not in raw_main.columns:
        raise M22ToxicityError("raw_main must be a DataFrame containing USUBJID")
    missing_cols = [c for c in REQUIRED_RAW_COLUMNS if c not in raw_main.columns]
    if missing_cols:
        raise M22ToxicityError(f"Missing required toxicity source columns: {missing_cols[:8]}")
    work = raw_main.copy(deep=True)
    work["USUBJID"] = work["USUBJID"].astype(str)
    if work["USUBJID"].duplicated().any():
        raise M22ToxicityError("raw_main contains duplicate USUBJID")
    if set(work["USUBJID"]) != set(ids):
        raise M22ToxicityError("raw_main patient ID set differs from requested IDs")
    work = work.set_index("USUBJID").loc[ids].reset_index()
    totals = {}
    for fam, col in (("CTC", "CTCCOUNT"), ("SAE", "SAECOUNT")):
        totals[fam] = _parse_nonnegative_numeric(work[col], col, require_integer=True)
    views: dict[str, np.ndarray] = {}
    for g in VIEW_NAMES:
        cols = VIEW_COLUMNS[g]
        mat = np.empty((len(ids), len(cols)), dtype=float)
        for j, col in enumerate(cols):
            mat[:, j] = _parse_nonnegative_numeric(work[col], col, require_integer=True)
        views[g] = mat
    return ToxicityRawTable(patient_ids=tuple(ids), totals=totals, views=views)


@dataclass(frozen=True)
class ToxicityRawTable:
    """Immutable parsed toxicity state preserving missing/zero/positive states."""

    patient_ids: tuple[str, ...]
    totals: dict[str, np.ndarray]
    views: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        n = len(self.patient_ids)
        if len(set(self.patient_ids)) != n:
            raise M22ToxicityError("ToxicityRawTable patient IDs must be unique")
        for key, arr in list(self.totals.items()) + list(self.views.items()):
            a = np.asarray(arr, dtype=float)
            if a.ndim == 1 or key in self.totals:
                if a.shape[0] != n:
                    raise M22ToxicityError(f"ToxicityRawTable row count mismatch: {key}")
            else:
                if a.shape[0] != n:
                    raise M22ToxicityError(f"ToxicityRawTable row count mismatch: {key}")
            if np.isinf(a).any():
                raise M22ToxicityError(f"ToxicityRawTable infinite values in {key}")
            if np.isfinite(a).any() and float(np.nanmin(a)) < 0.0:
                raise M22ToxicityError(f"ToxicityRawTable negative values in {key}")
        for g in VIEW_NAMES:
            if g not in self.views or self.views[g].shape != (n, len(VIEW_COLUMNS[g])):
                raise M22ToxicityError(f"ToxicityRawTable view shape mismatch: {g}")

    @property
    def n(self) -> int:
        return len(self.patient_ids)

    def view_observed(self, g: str) -> np.ndarray:
        return np.isfinite(self.views[g]).any(axis=1)

    def view_complete(self, g: str) -> np.ndarray:
        return np.isfinite(self.views[g]).all(axis=1)

    def copy_with(
        self,
        *,
        totals: Mapping[str, np.ndarray] | None = None,
        views: Mapping[str, np.ndarray] | None = None,
    ) -> "ToxicityRawTable":
        new_totals = {k: np.array(v, dtype=float, copy=True) for k, v in self.totals.items()}
        new_views = {k: np.array(v, dtype=float, copy=True) for k, v in self.views.items()}
        if totals:
            for k, v in totals.items():
                new_totals[k] = np.array(v, dtype=float, copy=True)
        if views:
            for k, v in views.items():
                new_views[k] = np.array(v, dtype=float, copy=True)
        return ToxicityRawTable(self.patient_ids, new_totals, new_views)

    def blank_views(self, view_names: Sequence[str]) -> "ToxicityRawTable":
        views = {k: np.array(v, copy=True) for k, v in self.views.items()}
        for g in view_names:
            if g not in views:
                raise M22ToxicityError(f"Unknown view: {g}")
            views[g][:] = np.nan
        return self.copy_with(views=views)

    def blank_columns(self, columns: Sequence[str]) -> "ToxicityRawTable":
        views = {k: np.array(v, copy=True) for k, v in self.views.items()}
        colset = set(columns)
        for g in VIEW_NAMES:
            for j, c in enumerate(VIEW_COLUMNS[g]):
                if c in colset:
                    views[g][:, j] = np.nan
        return self.copy_with(views=views)

    def blank_rare_slots(self, rare_indices: Mapping[str, Sequence[int]]) -> "ToxicityRawTable":
        views = {k: np.array(v, copy=True) for k, v in self.views.items()}
        for g, idx in rare_indices.items():
            if g not in views:
                raise M22ToxicityError(f"Unknown view in rare mask: {g}")
            for j in idx:
                views[g][:, int(j)] = np.nan
        return self.copy_with(views=views)

    def blank_totals(self) -> "ToxicityRawTable":
        return self.copy_with(totals={"CTC": np.full(self.n, np.nan), "SAE": np.full(self.n, np.nan)})

    def blank_all_toxicity(self) -> "ToxicityRawTable":
        n = self.n
        totals = {"CTC": np.full(n, np.nan), "SAE": np.full(n, np.nan)}
        views = {g: np.full((n, len(VIEW_COLUMNS[g])), np.nan) for g in VIEW_NAMES}
        return ToxicityRawTable(self.patient_ids, totals, views)


def apply_deterministic_detail_thinning(
    table: ToxicityRawTable,
    *,
    seed: int,
    prefix: str,
) -> tuple[ToxicityRawTable, dict[str, Any]]:
    """Remove ~50% observed positive detail entries by stable patient-field hash."""
    views = {g: np.array(v, copy=True) for g, v in table.views.items()}
    total_pos = 0
    removed = 0
    per_view = {g: {"positive_entries": 0, "removed_entries": 0} for g in VIEW_NAMES}
    for i, pid in enumerate(table.patient_ids):
        for g in VIEW_NAMES:
            arr = views[g]
            for j, col in enumerate(VIEW_COLUMNS[g]):
                val = arr[i, j]
                if np.isfinite(val) and val > 0.0:
                    total_pos += 1
                    per_view[g]["positive_entries"] += 1
                    digest = hashlib.sha256(f"{prefix}|seed={int(seed)}|{pid}|{col}".encode("utf-8")).digest()
                    if int.from_bytes(digest[:8], "big") % 2 == 0:
                        arr[i, j] = np.nan
                        removed += 1
                        per_view[g]["removed_entries"] += 1
    meta = {
        "scenario_id": "T06_DETERMINISTIC_DETAIL_THINNING",
        "hash_rule": f"SHA-256('{prefix}|seed={int(seed)}|USUBJID|column') first 8 bytes big-endian even => blank observed positive entry",
        "seed": int(seed),
        "positive_detail_entries_total": int(total_pos),
        "removed_entries": int(removed),
        "retained_entries": int(total_pos - removed),
        "removed_fraction": float(removed / total_pos) if total_pos else 0.0,
        "per_view": per_view,
        "documented_totals_preserved": True,
        "outcomes_unchanged": True,
        "no_fabricated_values": True,
        "patient_ids_used_only_inside_stress_operator_never_as_features": True,
    }
    return table.copy_with(views=views), meta


# ---------------------------------------------------------------------------
# Feature-name helpers
# ---------------------------------------------------------------------------

def feature_name_burden() -> tuple[str, ...]:
    cols = []
    for fam in ("ctc", "sae"):
        cols.extend([
            f"m22_tox_{fam}_total", f"m22_tox_{fam}_log1p",
            f"m22_tox_{fam}_positive", f"m22_tox_{fam}_ge2",
        ])
    return tuple(cols)


def feature_name_breadth_unpooled() -> tuple[str, ...]:
    out = []
    for g in VIEW_NAMES:
        gl = g.lower()
        out.extend([
            f"m22_tox_{gl}_raw_k_positive", f"m22_tox_{gl}_raw_max_share",
            f"m22_tox_{gl}_raw_entropy", f"m22_tox_{gl}_raw_effective_breadth",
            f"m22_tox_{gl}_raw_simpson", f"m22_tox_{gl}_raw_norm_entropy",
        ])
    return tuple(out)


def feature_name_doc() -> tuple[str, ...]:
    out = []
    suffixes = (
        "total_missing", "total_observed", "total_positive",
        "positive_total_no_observed_detail", "positive_total_zero_retained_positive_detail",
        "positive_total_incomplete_detail", "positive_total_any_positive_detail",
        "positive_total_both_views_positive_retained", "positive_detail_with_missing_total",
        "positive_detail_with_zero_total", "any_view_partial_missing_slots",
        "both_views_unavailable", "any_view_unavailable", "both_views_observed_complete",
        "any_view_mass_exceeds_total", "any_view_mass_below_total",
    )
    for fam in ("ctc", "sae"):
        for suf in suffixes:
            out.append(f"m22_doc_{fam}_{suf}")
    return tuple(out)


DOC_SUFFIXES = (
    "total_missing", "total_observed", "total_positive",
    "positive_total_no_observed_detail", "positive_total_zero_retained_positive_detail",
    "positive_total_incomplete_detail", "positive_total_any_positive_detail",
    "positive_total_both_views_positive_retained", "positive_detail_with_missing_total",
    "positive_detail_with_zero_total", "any_view_partial_missing_slots",
    "both_views_unavailable", "any_view_unavailable", "both_views_observed_complete",
    "any_view_mass_exceeds_total", "any_view_mass_below_total",
)


def _stat_summary(vals: np.ndarray) -> dict[str, Any]:
    a = np.asarray(vals, dtype=float).reshape(-1)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0, "mean": None, "std_ddof0": None, "min": None, "max": None,
                "quantiles_05_25_50_75_95": None}
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std_ddof0": float(a.std(ddof=0)),
        "min": float(a.min()),
        "max": float(a.max()),
        "quantiles_05_25_50_75_95": [float(v) for v in np.quantile(a, [0.05, 0.25, 0.5, 0.75, 0.95])],
    }


def _entropy_from_shares(p: np.ndarray) -> float:
    pos = p[p > 0.0]
    if len(pos) == 0:
        return float("nan")
    return float(-np.sum(pos * np.log(pos)))


def _composition_summaries(p_row: np.ndarray) -> tuple[float, float, float, float, float, float]:
    """Return K, max_share, entropy, effective_breadth, simpson, normalized_entropy.

    p_row contains shares for supported slots + rare share; NaN entries (missing
    supported slots) are excluded. For fully observed or unpooled positive views
    the finite shares sum to one. Conventions: K=0 and remaining summaries NaN
    for observed zero-mass views; K>=1 for positive-mass views; single-category
    (K=1) has H=0, effective breadth=1, normalized entropy=0.0.
    """
    p = np.asarray(p_row, dtype=float)
    finite = p[np.isfinite(p)]
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    if float(np.sum(finite)) <= 0.0:
        return 0.0, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    pos = finite[finite > 0.0]
    k = int(len(pos))
    max_share = float(np.max(finite))
    h = _entropy_from_shares(pos)
    eff = float(math.exp(h))
    simpson = float(np.sum(pos ** 2))
    norm_ent = float(h / math.log(k)) if k > 1 else 0.0
    return float(k), max_share, float(h), eff, simpson, norm_ent


class ToxicityRepresentationFactory:
    """Immutable fitted prevalence-aware toxicity representation state."""

    def __init__(self, state: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
        self._state = dict(state)
        self._arrays = {k: np.array(v, copy=True) for k, v in arrays.items()}
        for arr in self._arrays.values():
            arr.setflags(write=False)

    # ---- properties ----
    @property
    def min_positive_support(self) -> int:
        return int(self._state["min_positive_support"])

    @property
    def alpha(self) -> float:
        return float(self._state["alpha"])

    @property
    def svd_rank(self) -> int:
        return int(self._state["svd_rank"])

    @property
    def supported_names(self) -> dict[str, tuple[str, ...]]:
        return {g: tuple(self._state["views"][g]["supported_names"]) for g in VIEW_NAMES}

    @property
    def supported_indices(self) -> dict[str, tuple[int, ...]]:
        return {g: tuple(int(x) for x in self._state["views"][g]["supported_indices"]) for g in VIEW_NAMES}

    @property
    def rare_indices(self) -> dict[str, tuple[int, ...]]:
        return {g: tuple(int(x) for x in self._state["views"][g]["rare_indices"]) for g in VIEW_NAMES}

    @property
    def slot_supports(self) -> dict[str, tuple[int, ...]]:
        return {g: tuple(int(x) for x in self._state["views"][g]["slot_supports"]) for g in VIEW_NAMES}

    @property
    def rare_support(self) -> dict[str, int]:
        return {g: int(self._state["views"][g]["rare_support"]) for g in VIEW_NAMES}

    @property
    def idf_supported(self) -> dict[str, np.ndarray]:
        return {g: self._arrays[f"idf_supported_{g}"] for g in VIEW_NAMES}

    @property
    def idf_rare(self) -> dict[str, float]:
        return {g: float(self._state["views"][g]["idf_rare"]) for g in VIEW_NAMES}

    @property
    def q_supported(self) -> dict[str, np.ndarray]:
        return {g: self._arrays[f"q_supported_{g}"] for g in VIEW_NAMES}

    @property
    def q_rare(self) -> dict[str, float]:
        return {g: float(self._state["views"][g]["q_rare"]) for g in VIEW_NAMES}

    @property
    def svd_retained_columns(self) -> tuple[str, ...]:
        return tuple(self._state["svd"]["retained_columns"])

    @property
    def svd_basis(self) -> np.ndarray:
        return self._arrays["svd_basis"]

    @property
    def svd_column_means(self) -> np.ndarray:
        return self._arrays["svd_column_means"]

    def svd_state(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._state["svd"]))
    # ---- fitting ----
    @classmethod
    def fit(
        cls,
        table: ToxicityRawTable,
        *,
        min_positive_support: int = 10,
        alpha: float = 2.0,
        svd_rank: int = 2,
    ) -> "ToxicityRepresentationFactory":
        if int(min_positive_support) != 10:
            raise M22ToxicityError("M22 support threshold is locked at 10")
        if float(alpha) != 2.0:
            raise M22ToxicityError("M22 shrinkage alpha is locked at 2.0")
        if int(svd_rank) != 2:
            raise M22ToxicityError("M22 SVD rank is locked at 2")
        if table.n == 0:
            raise M22ToxicityError("Cannot fit toxicity factory on zero rows")
        n = table.n
        view_state: dict[str, Any] = {}
        arrays: dict[str, np.ndarray] = {}
        for g in VIEW_NAMES:
            X = table.views[g]
            s = X.shape[1]
            pos = np.isfinite(X) & (X > 0.0)
            supports = pos.sum(axis=0).astype(int)
            sup_idx = [j for j in range(s) if int(supports[j]) >= int(min_positive_support)]
            rare_idx = [j for j in range(s) if int(supports[j]) < int(min_positive_support)]
            if rare_idx:
                rare_support = int(np.sum(np.any(pos[:, rare_idx], axis=1)))
            else:
                rare_support = 0
            idf_sup = np.array([
                math.log((1.0 + n) / (1.0 + float(supports[j]))) + 1.0 for j in sup_idx
            ], dtype=float)
            idf_rare = math.log((1.0 + n) / (1.0 + float(rare_support))) + 1.0
            # Empirical marginal composition over pooled vocabulary (observed entries only).
            total_mass = float(np.nansum(X))
            if not np.isfinite(total_mass):
                total_mass = 0.0
            if total_mass > 0.0:
                q_sup = np.array([
                    float(np.nansum(X[:, j])) / total_mass for j in sup_idx
                ], dtype=float)
                rare_mass_total = float(np.nansum(X[:, rare_idx])) if rare_idx else 0.0
                q_rare = rare_mass_total / total_mass
                degenerate_uniform = False
            else:
                vocab_size = len(sup_idx) + 1
                q_sup = np.full(len(sup_idx), 1.0 / vocab_size, dtype=float)
                q_rare = 1.0 / vocab_size
                degenerate_uniform = True
            if not np.isfinite(q_sup).all() or not np.isfinite(q_rare):
                raise M22ToxicityError("Non-finite marginal composition prior")
            if sup_idx:
                if q_sup.min() < -1e-15 or q_rare < -1e-15:
                    raise M22ToxicityError("Negative marginal composition prior")
                if abs(float(q_sup.sum() + q_rare) - 1.0) > 1e-10:
                    raise M22ToxicityError("Marginal composition prior does not sum to one")
            view_state[g] = {
                "slots": len(VIEW_COLUMNS[g]),
                "slot_supports": [int(x) for x in supports],
                "supported_indices": sup_idx,
                "supported_names": [VIEW_COLUMNS[g][j] for j in sup_idx],
                "rare_indices": rare_idx,
                "rare_support": rare_support,
                "idf_supported": [float(v) for v in idf_sup],
                "idf_rare": float(idf_rare),
                "q_supported": [float(v) for v in q_sup],
                "q_rare": float(q_rare),
                "degenerate_prior_uniform_used": bool(degenerate_uniform),
                "zero_positive_support_indices": [j for j in range(s) if int(supports[j]) == 0],
            }
            arrays[f"idf_supported_{g}"] = idf_sup
            arrays[f"q_supported_{g}"] = q_sup
        # ---- fixed rank-2 SVD on all permitted existing-schema detail slots ----
        flat_names = list(ALL_VIEW_COLUMNS)
        raw_logs = _flat_log_detail_matrix(table, flat_names)
        retained: list[int] = []
        excluded: list[dict[str, Any]] = []
        means: list[float] = []
        for j, name in enumerate(flat_names):
            col = raw_logs[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                excluded.append({"column": name, "reason": "no_observed_finite_value"})
                continue
            if float(finite.std(ddof=0)) <= 1e-12 or len(np.unique(finite)) <= 1:
                excluded.append({"column": name, "reason": "constant_or_single_value_in_training"})
                continue
            retained.append(j)
            means.append(float(np.mean(finite)))
        if len(retained) < 2:
            raise M22ToxicityError("Degenerate SVD: fewer than two nonconstant detail columns")
        p = len(retained)
        retained_names = [flat_names[j] for j in retained]
        col_means = np.asarray(means, dtype=float)
        # Build centered matrix with training-mean neutral imputation for missing entries.
        L = raw_logs[:, retained]
        Z = np.where(np.isfinite(L), L - col_means[None, :], 0.0)
        if not bool(np.isfinite(Z).all()):
            raise M22ToxicityError("Non-finite SVD training matrix")
        # Canonical raw-state row ordering makes the fitted basis invariant to input row order.
        order = _canonical_raw_row_order(table)
        Z_ordered = Z[order]
        try:
            U, S, Vt = np.linalg.svd(Z_ordered, full_matrices=False)
        except Exception as exc:
            raise M22ToxicityError(f"SVD failed: {type(exc).__name__}") from exc
        if not (np.isfinite(S).all() and np.isfinite(Vt).all()):
            raise M22ToxicityError("Non-finite SVD decomposition")
        s_max = float(S[0]) if len(S) else 0.0
        tol = float(max(Z_ordered.shape) * np.finfo(np.float64).eps * s_max)
        if len(S) < 2 or not np.isfinite(s_max) or s_max <= 0.0 or float(S[1]) <= tol:
            raise M22ToxicityError("Degenerate SVD basis: numerical rank < 2")
        V2 = np.array(Vt[:2, :].T, dtype=float, copy=True)
        signs = []
        for j in range(2):
            vec = V2[:, j]
            idx = int(np.argmax(np.abs(vec)))
            val = float(vec[idx])
            if not np.isfinite(val) or abs(val) <= 0.0:
                raise M22ToxicityError("Degenerate SVD basis: zero loading vector")
            sign = 1.0 if val > 0.0 else -1.0
            if sign < 0.0:
                V2[:, j] = -V2[:, j]
            signs.append({
                "component": j + 1,
                "anchor_retained_column_index": idx,
                "anchor_column": retained_names[idx],
                "original_anchor_value": val,
                "applied_sign": sign,
            })
        if not bool(np.isfinite(V2).all()):
            raise M22ToxicityError("Non-finite SVD right singular vectors")
        gram = V2.T @ V2
        if float(np.max(np.abs(gram - np.eye(2)))) > 1e-9:
            raise M22ToxicityError("SVD basis columns are not orthonormal")
        proj = Z_ordered @ V2
        recon = proj @ V2.T
        total_norm = float(np.linalg.norm(Z_ordered))
        err_norm = float(np.linalg.norm(Z_ordered - recon))
        rel_recon_err = float(err_norm / total_norm) if total_norm > 0.0 else 0.0
        energy = S ** 2
        total_energy = float(energy.sum())
        explained = {
            "component_1": float(energy[0] / total_energy) if total_energy > 0 else 0.0,
            "component_2": float(energy[1] / total_energy) if total_energy > 0 else 0.0,
            "top2": float(energy[:2].sum() / total_energy) if total_energy > 0 else 0.0,
        }
        per_view_loading_energy: dict[str, Any] = {}
        view_of_col = {}
        for j, name in enumerate(flat_names):
            view_of_col[name] = name.split("_", 1)[0]
        for g in VIEW_NAMES:
            idxs = [i for i, name in enumerate(retained_names) if view_of_col[name] == g]
            per_view_loading_energy[g] = {
                "retained_columns": len(idxs),
                "component_1_energy_fraction_of_loadings": float(np.sum(V2[idxs, 0] ** 2) / np.sum(V2[:, 0] ** 2)) if idxs else 0.0,
                "component_2_energy_fraction_of_loadings": float(np.sum(V2[idxs, 1] ** 2) / np.sum(V2[:, 1] ** 2)) if idxs else 0.0,
            }
        svd_state = {
            "rank": 2,
            "input_flat_schema_columns": len(flat_names),
            "retained_columns": retained_names,
            "retained_count": p,
            "excluded_columns": excluded,
            "column_means": [float(v) for v in col_means],
            "singular_values_full": [float(v) for v in S],
            "singular_value_tolerance": float(tol),
            "top_two_singular_values": [float(S[0]), float(S[1])],
            "explained_energy": explained,
            "sign_convention": "descending singular value; each right singular vector positive at largest-abs loading, ties earliest retained schema column",
            "sign_anchors": signs,
            "training_reconstruction_relative_frobenius_error": rel_recon_err,
            "training_reconstruction_max_abs_error": float(np.max(np.abs(Z_ordered - recon))) if Z_ordered.size else 0.0,
            "training_imputed_zero_fraction": float(np.mean(~np.isfinite(L))) if L.size else 0.0,
            "per_view_loading_energy": per_view_loading_energy,
            "row_order_canonical_sort_used_for_fit": True,
        }
        arrays["svd_basis"] = V2
        arrays["svd_column_means"] = col_means
        state = {
            "min_positive_support": int(min_positive_support),
            "alpha": float(alpha),
            "svd_rank": int(svd_rank),
            "n_train": int(n),
            "views": view_state,
            "svd": svd_state,
        }
        return cls(state, arrays)

    # ---- transformations ----
    def _view_arrays(self, table: ToxicityRawTable) -> dict[str, dict[str, np.ndarray]]:
        if table.n == 0:
            raise M22ToxicityError("Transform requires non-empty raw table")
        out: dict[str, dict[str, np.ndarray]] = {}
        for g in VIEW_NAMES:
            X = table.views[g]
            observed = np.isfinite(X).any(axis=1)
            complete = np.isfinite(X).all(axis=1)
            with np.errstate(invalid="ignore"):
                N = np.nansum(X, axis=1)
            N = np.where(observed, N, np.nan)
            sup_idx = list(self.supported_indices[g])
            rare_idx = list(self.rare_indices[g])
            sup_names = list(self.supported_names[g])
            # rare mass/breadth based on training-rare schema slots
            if rare_idx:
                R = X[:, rare_idx]
                R_obs = np.isfinite(R)
                R_pos = R_obs & (R > 0.0)
                rare_mass = np.sum(np.where(R_pos, R, 0.0), axis=1)
                rare_breadth = R_pos.sum(axis=1).astype(float)
            else:
                rare_mass = np.zeros(table.n, dtype=float)
                rare_breadth = np.zeros(table.n, dtype=float)
            rare_mass = np.where(observed, rare_mass, np.nan)
            rare_breadth = np.where(observed, rare_breadth, np.nan)
            # supported matrices
            Xs = X[:, sup_idx] if sup_idx else np.empty((table.n, 0), dtype=float)
            logX = np.full_like(Xs, np.nan, dtype=float)
            fin = np.isfinite(Xs)
            logX[fin] = np.log1p(Xs[fin])
            out[g] = {
                "observed": observed, "complete": complete, "N": N, "X": X,
                "Xs": Xs, "logXs": logX, "rare_mass": rare_mass, "rare_breadth": rare_breadth,
                "sup_idx": np.asarray(sup_idx, dtype=int), "sup_names": tuple(sup_names),
                "rare_idx": np.asarray(rare_idx, dtype=int),
            }
        return out

    def _doc_block(self, table: ToxicityRawTable) -> pd.DataFrame:
        fams = {"ctc": ("CTC", ("CTCSOC", "CTCHLG")), "sae": ("SAE", ("SAESOC", "SAEHLG"))}
        out: dict[str, np.ndarray] = {}
        n = table.n
        for fam, (tot_key, views_pair) in fams.items():
            total = table.totals[tot_key]
            t_obs = np.isfinite(total)
            t_miss = ~t_obs
            t_pos = t_obs & (total > 0.0)
            t_zero = t_obs & (total == 0.0)
            v_stats = {}
            any_pos = np.zeros(n, dtype=bool)
            any_obs = np.zeros(n, dtype=bool)
            any_complete = np.zeros(n, dtype=bool)
            any_partial = np.zeros(n, dtype=bool)
            any_unavail = np.zeros(n, dtype=bool)
            N_views = []
            for g in views_pair:
                X = table.views[g]
                obs = np.isfinite(X).any(axis=1)
                comp = np.isfinite(X).all(axis=1)
                pos = np.isfinite(X) & (X > 0.0)
                N = np.nansum(X, axis=1)
                N = np.where(obs, N, np.nan)
                v_stats[g] = {"obs": obs, "comp": comp, "pos": pos.any(axis=1), "N": N}
                any_pos |= v_stats[g]["pos"]
                any_obs |= obs
                any_complete &= comp
                any_partial |= (obs & ~comp)
                any_unavail |= ~obs
                N_views.append(N)
            # any_complete initialized true then &= comp; must require both observed complete
            both_complete = v_stats[views_pair[0]]["comp"] & v_stats[views_pair[1]]["comp"]
            both_unavail = (~v_stats[views_pair[0]]["obs"]) & (~v_stats[views_pair[1]]["obs"])
            any_unavail_single = (~v_stats[views_pair[0]]["obs"]) | (~v_stats[views_pair[1]]["obs"])
            both_pos_views = (
                (v_stats[views_pair[0]]["N"] > 0.0) & (v_stats[views_pair[1]]["N"] > 0.0)
            )
            def _nan_if_missing_total(cond: np.ndarray) -> np.ndarray:
                arr = cond.astype(float)
                arr[t_miss] = np.nan
                return arr
            out[f"m22_doc_{fam}_total_missing"] = t_miss.astype(float)
            out[f"m22_doc_{fam}_total_observed"] = t_obs.astype(float)
            out[f"m22_doc_{fam}_total_positive"] = _nan_if_missing_total(t_pos)
            out[f"m22_doc_{fam}_positive_total_no_observed_detail"] = _nan_if_missing_total(t_pos & ~any_obs)
            out[f"m22_doc_{fam}_positive_total_zero_retained_positive_detail"] = _nan_if_missing_total(t_pos & ~any_pos)
            out[f"m22_doc_{fam}_positive_total_incomplete_detail"] = _nan_if_missing_total(
                t_pos & ((~any_complete) | (~any_pos))
            )
            out[f"m22_doc_{fam}_positive_total_any_positive_detail"] = _nan_if_missing_total(t_pos & any_pos)
            out[f"m22_doc_{fam}_positive_total_both_views_positive_retained"] = _nan_if_missing_total(t_pos & both_pos_views)
            out[f"m22_doc_{fam}_positive_detail_with_missing_total"] = (t_miss & any_pos).astype(float)
            out[f"m22_doc_{fam}_positive_detail_with_zero_total"] = _nan_if_missing_total(t_zero & any_pos)
            out[f"m22_doc_{fam}_any_view_partial_missing_slots"] = any_partial.astype(float)
            out[f"m22_doc_{fam}_both_views_unavailable"] = both_unavail.astype(float)
            out[f"m22_doc_{fam}_any_view_unavailable"] = any_unavail_single.astype(float)
            out[f"m22_doc_{fam}_both_views_observed_complete"] = both_complete.astype(float)
            exceeds = np.zeros(n, dtype=bool)
            below = np.zeros(n, dtype=bool)
            for N in N_views:
                obs_N = np.isfinite(N)
                exceeds |= obs_N & np.isfinite(total) & (N > total)
                below |= obs_N & np.isfinite(total) & (N < total)
            out[f"m22_doc_{fam}_any_view_mass_exceeds_total"] = _nan_if_missing_total(exceeds)
            out[f"m22_doc_{fam}_any_view_mass_below_total"] = _nan_if_missing_total(below)
        cols = list(feature_name_doc())
        df = pd.DataFrame({c: np.asarray(out[c], dtype=float) for c in cols})
        return df

    def compute_blocks(self, table: ToxicityRawTable) -> dict[str, pd.DataFrame]:
        """Compute raw feature blocks for an aligned toxicity table."""
        n = table.n
        V = self._view_arrays(table)
        # burden
        burden: dict[str, np.ndarray] = {}
        for fam_l, fam_u in (("ctc", "CTC"), ("sae", "SAE")):
            D = table.totals[fam_u]
            finite = np.isfinite(D)
            burden[f"m22_tox_{fam_l}_total"] = D
            burden[f"m22_tox_{fam_l}_log1p"] = np.where(finite, np.log1p(D), np.nan)
            burden[f"m22_tox_{fam_l}_positive"] = np.where(finite, (D > 0.0).astype(float), np.nan)
            burden[f"m22_tox_{fam_l}_ge2"] = np.where(finite, (D >= 2.0).astype(float), np.nan)
        burden_df = pd.DataFrame(burden, columns=list(feature_name_burden()))

        # breadth unpooled
        breadth: dict[str, np.ndarray] = {}
        for g in VIEW_NAMES:
            gl = g.lower()
            X = V[g]["X"]
            obs = V[g]["observed"]
            N = V[g]["N"]
            k = np.where(obs, np.sum(np.isfinite(X) & (X > 0.0), axis=1).astype(float), np.nan)
            maxs = np.full(n, np.nan)
            ent = np.full(n, np.nan)
            eff = np.full(n, np.nan)
            simp = np.full(n, np.nan)
            nent = np.full(n, np.nan)
            pos_rows = obs & (N > 0.0)
            for i in np.nonzero(pos_rows)[0]:
                row = X[i]
                pos = row[np.isfinite(row) & (row > 0.0)]
                shares = pos / float(N[i])
                _, ms, h, ef, sp, ne = _composition_summaries(shares)
                maxs[i], ent[i], eff[i], simp[i], nent[i] = ms, h, ef, sp, ne
            breadth[f"m22_tox_{gl}_raw_k_positive"] = k
            breadth[f"m22_tox_{gl}_raw_max_share"] = maxs
            breadth[f"m22_tox_{gl}_raw_entropy"] = ent
            breadth[f"m22_tox_{gl}_raw_effective_breadth"] = eff
            breadth[f"m22_tox_{gl}_raw_simpson"] = simp
            breadth[f"m22_tox_{gl}_raw_norm_entropy"] = nent
        breadth_df = pd.DataFrame(breadth, columns=list(feature_name_breadth_unpooled()))

        # pooling log-count block
        pooling: dict[str, np.ndarray] = {}
        for g in VIEW_NAMES:
            gl = g.lower()
            logXs = V[g]["logXs"]
            names = V[g]["sup_names"]
            for j, raw_name in enumerate(names):
                idx = int(raw_name.split("_")[1])
                pooling[f"m22_tox_{gl}_logcount_{idx:02d}"] = logXs[:, j]
            rm = V[g]["rare_mass"]
            pooling[f"m22_tox_{gl}_rare_mass_log1p"] = np.where(np.isfinite(rm), np.log1p(rm), np.nan)
            pooling[f"m22_tox_{gl}_rare_breadth"] = V[g]["rare_breadth"]
        pooling_df = pd.DataFrame(pooling)

        # composition (empirical) and shrunk blocks
        comp: dict[str, np.ndarray] = {}
        shrunk: dict[str, np.ndarray] = {}
        for g in VIEW_NAMES:
            gl = g.lower()
            vg = V[g]
            obs = vg["observed"]
            N = vg["N"]
            pos_mass = obs & (N > 0.0)
            Xs = vg["Xs"]
            logXs = vg["logXs"]
            names = vg["sup_names"]
            S = Xs.shape[1]
            sup_idx = list(self.supported_indices[g])
            # empirical shares
            share = np.full((n, S), np.nan)
            shr_share = np.full((n, S), np.nan)
            for j in range(S):
                x = Xs[:, j]
                valid = pos_mass & np.isfinite(x)
                share[valid, j] = x[valid] / N[valid]
            # rare share
            rare_share = np.full(n, np.nan)
            rare_mass = vg["rare_mass"]
            valid_pos = pos_mass
            rare_share[valid_pos] = rare_mass[valid_pos] / N[valid_pos]
            # summary features computed from empirical pooled composition
            k_sum = np.full(n, np.nan)
            maxs = np.full(n, np.nan); ent = np.full(n, np.nan); eff = np.full(n, np.nan)
            simp = np.full(n, np.nan); nent = np.full(n, np.nan)
            for i in np.nonzero(obs)[0]:
                k_sum[i] = float(np.sum(np.isfinite(Xs[i]) & (Xs[i] > 0.0)) + (1.0 if np.isfinite(rare_mass[i]) and rare_mass[i] > 0.0 else 0.0))
                if N[i] > 0.0:
                    pvec = np.concatenate([
                        np.where(np.isfinite(Xs[i]), Xs[i] / float(N[i]), np.nan),
                        np.array([float(rare_mass[i]) / float(N[i])]),
                    ])
                    _, ms, h, ef, sp, ne = _composition_summaries(pvec)
                    maxs[i], ent[i], eff[i], simp[i], nent[i] = ms, h, ef, sp, ne
            # shrunk shares using prior q
            qs = self.q_supported[g]
            qr = self.q_rare[g]
            alpha = self.alpha
            for j in range(S):
                x = Xs[:, j]
                valid = pos_mass & np.isfinite(x)
                shr_share[valid, j] = (x[valid] + alpha * qs[j]) / (N[valid] + alpha)
            shr_rare = np.full(n, np.nan)
            shr_rare[valid_pos] = (rare_mass[valid_pos] + alpha * qr) / (N[valid_pos] + alpha)
            for j, raw_name in enumerate(names):
                idx = int(raw_name.split("_")[1])
                comp[f"m22_tox_{gl}_share_{idx:02d}"] = share[:, j]
                shrunk[f"m22_tox_{gl}_shrunk_share_{idx:02d}"] = shr_share[:, j]
            comp[f"m22_tox_{gl}_share_rare"] = rare_share
            shrunk[f"m22_tox_{gl}_shrunk_share_rare"] = shr_rare
            for d in (comp, shrunk):
                d[f"m22_tox_{gl}_rare_breadth"] = vg["rare_breadth"]
                d[f"m22_tox_{gl}_k_positive"] = k_sum
                d[f"m22_tox_{gl}_max_share"] = maxs
                d[f"m22_tox_{gl}_entropy"] = ent
                d[f"m22_tox_{gl}_effective_breadth"] = eff
                d[f"m22_tox_{gl}_simpson"] = simp
                d[f"m22_tox_{gl}_norm_entropy"] = nent
        comp_df = pd.DataFrame(comp)
        shrunk_df = pd.DataFrame(shrunk)
        # Term-frequency and TF-IDF blocks (support-aware pooled vocabulary).
        tf: dict[str, np.ndarray] = {}
        tfidf: dict[str, np.ndarray] = {}
        for g in VIEW_NAMES:
            gl = g.lower()
            vg = V[g]
            obs = vg["observed"]; N = vg["N"]
            Xs = vg["Xs"]; logXs = vg["logXs"]; names = vg["sup_names"]
            S = Xs.shape[1]
            rare_mass = vg["rare_mass"]
            rare_log = np.where(np.isfinite(rare_mass), np.log1p(rare_mass), np.nan)
            idf_sup = self.idf_supported[g]; idf_rare = self.idf_rare[g]
            tf_vec = logXs.copy()
            tfidf_vec = logXs * idf_sup[None, :] if S else logXs.copy()
            rare_tf = np.full(n, np.nan)
            rare_idf = np.full(n, np.nan)
            for i in np.nonzero(obs)[0]:
                if N[i] > 0.0:
                    fin = np.isfinite(tf_vec[i])
                    cs = [float(v) for v in tf_vec[i, fin]]
                    if np.isfinite(rare_log[i]):
                        cs.append(float(rare_log[i]))
                    norm = float(np.linalg.norm(np.asarray(cs, dtype=float)))
                    if not np.isfinite(norm) or norm <= 0.0:
                        raise M22ToxicityError(f"Invalid TF norm view {g}")
                    tf_vec[i, fin] = tf_vec[i, fin] / norm
                    rare_tf[i] = rare_log[i] / norm if np.isfinite(rare_log[i]) else np.nan
                    fin_i = np.isfinite(tfidf_vec[i])
                    ci = [float(v) for v in tfidf_vec[i, fin_i]]
                    rv = rare_log[i] * idf_rare if np.isfinite(rare_log[i]) else np.nan
                    if np.isfinite(rv):
                        ci.append(float(rv))
                    norm_i = float(np.linalg.norm(np.asarray(ci, dtype=float)))
                    if not np.isfinite(norm_i) or norm_i <= 0.0:
                        raise M22ToxicityError(f"Invalid TF-IDF norm view {g}")
                    tfidf_vec[i, fin_i] = tfidf_vec[i, fin_i] / norm_i
                    rare_idf[i] = rv / norm_i if np.isfinite(rv) else np.nan
                else:
                    fin = np.isfinite(tf_vec[i])
                    tf_vec[i, fin] = 0.0
                    rare_tf[i] = 0.0 if np.isfinite(rare_log[i]) else np.nan
                    fin_i = np.isfinite(tfidf_vec[i])
                    tfidf_vec[i, fin_i] = 0.0
                    rv = rare_log[i] * idf_rare if np.isfinite(rare_log[i]) else np.nan
                    rare_idf[i] = 0.0 if np.isfinite(rv) else np.nan
            for j, raw_name in enumerate(names):
                idx = int(raw_name.split("_")[1])
                tf[f"m22_tox_{gl}_tf_{idx:02d}"] = tf_vec[:, j]
                tfidf[f"m22_tox_{gl}_tfidf_{idx:02d}"] = tfidf_vec[:, j]
            tf[f"m22_tox_{gl}_tf_rare"] = rare_tf
            tfidf[f"m22_tox_{gl}_tfidf_rare"] = rare_idf
        tf_df = pd.DataFrame(tf)
        tfidf_df = pd.DataFrame(tfidf)
        # SVD block
        svd_block = self._svd_transform(table)
        return {
            "burden": burden_df,
            "breadth": breadth_df,
            "pooling": pooling_df,
            "composition": comp_df,
            "tf": tf_df,
            "tfidf": tfidf_df,
            "shrunk": shrunk_df,
            "svd2": svd_block,
            "doc": self._doc_block(table),
        }

    def _svd_transform(self, table: ToxicityRawTable) -> pd.DataFrame:
        names = self.svd_retained_columns
        means = self.svd_column_means
        basis = self.svd_basis
        flat = _flat_log_detail_matrix(table, list(ALL_VIEW_COLUMNS))
        index_map = {c: i for i, c in enumerate(ALL_VIEW_COLUMNS)}
        idx = [index_map[c] for c in names]
        L = flat[:, idx]
        Z = np.where(np.isfinite(L), L - means[None, :], 0.0)
        if not bool(np.isfinite(Z).all()):
            raise M22ToxicityError("Non-finite SVD query matrix")
        scores = Z @ basis
        if not bool(np.isfinite(scores).all()):
            raise M22ToxicityError("Non-finite SVD scores")
        return pd.DataFrame({
            "m22_tox_svd2_component_1": scores[:, 0],
            "m22_tox_svd2_component_2": scores[:, 1],
        })

    def svd_query_diagnostics(self, table: ToxicityRawTable) -> dict[str, Any]:
        names = self.svd_retained_columns
        means = self.svd_column_means
        basis = self.svd_basis
        flat = _flat_log_detail_matrix(table, list(ALL_VIEW_COLUMNS))
        index_map = {c: i for i, c in enumerate(ALL_VIEW_COLUMNS)}
        idx = [index_map[c] for c in names]
        L = flat[:, idx]
        Z = np.where(np.isfinite(L), L - means[None, :], 0.0)
        scores = Z @ basis
        total_norm = float(np.linalg.norm(Z))
        proj_norm = float(np.linalg.norm(scores))
        captured = float(proj_norm ** 2)
        rel_recon = None
        if total_norm > 0:
            rel_recon = float(math.sqrt(max(total_norm ** 2 - captured, 0.0)) / total_norm)
        return {
            "n_rows": int(table.n),
            "retained_columns": len(names),
            "missing_entry_fraction_retained": float(np.mean(~np.isfinite(L))) if L.size else 0.0,
            "latent_component_1": _stat_summary(scores[:, 0]),
            "latent_component_2": _stat_summary(scores[:, 1]),
            "validation_centered_energy_fraction_captured_top2": float(captured / (total_norm ** 2)) if total_norm > 0 else None,
            "validation_relative_reconstruction_error": rel_recon,
        }

    def metadata(self) -> dict[str, Any]:
        """Aggregate state metadata without patient data (safe for reports/checkpoints)."""
        views = {}
        for g in VIEW_NAMES:
            v = self._state["views"][g]
            views[g] = {
                "slots": v["slots"],
                "supported_slots": [v["supported_names"][i] for i in range(len(v["supported_names"]))],
                "supported_indices": [int(x) for x in v["supported_indices"]],
                "rare_indices": [int(x) for x in v["rare_indices"]],
                "slot_supports": [int(x) for x in v["slot_supports"]],
                "rare_support": int(v["rare_support"]),
                "idf_supported": {v["supported_names"][i]: float(v["idf_supported"][i]) for i in range(len(v["supported_names"]))},
                "idf_rare": float(v["idf_rare"]),
                "q_supported": {v["supported_names"][i]: float(v["q_supported"][i]) for i in range(len(v["supported_names"]))},
                "q_rare": float(v["q_rare"]),
                "degenerate_prior_uniform_used": bool(v["degenerate_prior_uniform_used"]),
                "zero_positive_support_indices": [int(x) for x in v["zero_positive_support_indices"]],
            }
        sv = dict(self._state["svd"])
        # Keep full singular values in private state only; metadata includes top values and counts.
        sv_meta = {
            "rank": int(sv["rank"]),
            "input_flat_schema_columns": int(sv["input_flat_schema_columns"]),
            "retained_columns": list(sv["retained_columns"]),
            "retained_count": int(sv["retained_count"]),
            "excluded_columns": list(sv["excluded_columns"]),
            "singular_value_tolerance": float(sv["singular_value_tolerance"]),
            "top_two_singular_values": list(sv["top_two_singular_values"]),
            "explained_energy": dict(sv["explained_energy"]),
            "sign_anchors": list(sv["sign_anchors"]),
            "training_reconstruction_relative_frobenius_error": float(sv["training_reconstruction_relative_frobenius_error"]),
            "training_reconstruction_max_abs_error": float(sv["training_reconstruction_max_abs_error"]),
            "training_imputed_zero_fraction": float(sv["training_imputed_zero_fraction"]),
            "per_view_loading_energy": dict(sv["per_view_loading_energy"]),
        }
        return {
            "min_positive_support": int(self._state["min_positive_support"]),
            "alpha": float(self._state["alpha"]),
            "svd_rank": int(self._state["svd_rank"]),
            "n_train": int(self._state["n_train"]),
            "views": views,
            "svd": sv_meta,
        }

    def state_dict(self) -> dict[str, Any]:
        """Full JSON-serializable fitted state for serialization/reload parity tests."""
        return {
            "state": json.loads(json.dumps(self._state)),
            "arrays": {k: np.asarray(v, dtype=float).tolist() for k, v in self._arrays.items()},
        }

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any]) -> "ToxicityRepresentationFactory":
        state = payload["state"]
        arrays = {str(k): np.asarray(v, dtype=float) for k, v in payload["arrays"].items()}
        return cls(state, arrays)

    def state_fingerprint(self) -> str:
        payload = {
            "state": self._state,
            "arrays": {
                k: np.ascontiguousarray(v, dtype="<f8").tobytes().hex()
                for k, v in sorted(self._arrays.items())
            },
        }
        return sha256_text(compact_canonical_json(payload))


def _flat_log_detail_matrix(table: ToxicityRawTable, flat_names: Sequence[str]) -> np.ndarray:
    out = np.empty((table.n, len(flat_names)), dtype=float)
    lookup = {}
    for g in VIEW_NAMES:
        for j, col in enumerate(VIEW_COLUMNS[g]):
            lookup[col] = (g, j)
    for j, name in enumerate(flat_names):
        if name not in lookup:
            raise M22ToxicityError(f"Unknown flat detail column: {name}")
        g, k = lookup[name]
        vals = table.views[g][:, k]
        out[:, j] = np.where(np.isfinite(vals), np.log1p(vals), np.nan)
    return out


def _canonical_raw_row_order(table: ToxicityRawTable) -> np.ndarray:
    # Sort rows by raw toxicity state (totals + view values) with missing sentinel -1.
    parts = [table.totals["CTC"], table.totals["SAE"]]
    for g in VIEW_NAMES:
        parts.append(table.views[g])
    key_mat = np.concatenate([np.asarray(p, dtype=float).reshape(table.n, -1) for p in parts], axis=1)
    key_mat = np.where(np.isfinite(key_mat), key_mat, -1.0)
    keys = [tuple(float(x) for x in row) for row in key_mat]
    return np.asarray(sorted(range(table.n), key=lambda i: keys[i]), dtype=int)


def normal_entropy_convention() -> str:
    return "H=-sum p log p natural log with 0 log 0=0; effective breadth exp(H); Simpson=sum p^2; normalized entropy H/log(K) for K>1 else deterministic 0.0 for K=1; composition summaries NaN for zero-mass or unavailable detail views"
