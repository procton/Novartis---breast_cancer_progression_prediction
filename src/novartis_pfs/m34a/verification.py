"""Synthetic deterministic parity checks for the M34A reference audit.

These functions reproduce only deterministic mathematical contracts found in the
reviewed public notebook and compare them with independent brute-force oracles.
No third-party notebook code is executed, no external model is loaded, and no
real patient records are used.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import norm, rankdata


def rank01(x: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if len(arr) == 0:
        return np.zeros(0, dtype=float)
    return rankdata(arr) / max(len(arr), 1)


def scores_of(rank: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(rank, dtype=float).reshape(-1)
    if len(arr) == 0:
        return np.zeros(0, dtype=float)
    return norm.ppf((rankdata(arr) - 0.5) / len(arr))


def probit(risk: np.ndarray | Sequence[float]) -> np.ndarray:
    r = rankdata(np.asarray(risk, dtype=float).reshape(-1))
    n = len(r)
    if n <= 4:
        return r / max(n, 1) - 0.5
    return norm.ppf(np.clip((r - 0.5) / max(n, 1), 1e-4, 1.0 - 1e-4))


class PairEngine:
    """Faithful deterministic pair-index and Harrell-C convention from the source."""

    def __init__(self, T: Sequence[float], E: Sequence[bool | int]):
        t = np.asarray(T, dtype=float)
        e = np.asarray(E, dtype=bool)
        first = np.flatnonzero(e)
        later = t[first][:, None] < t
        same = (t[first][:, None] == t) & ~e
        row, self.j = np.nonzero(later | same)
        self.i = first[row]

    def __call__(self, risk: Sequence[float]) -> float:
        r = np.asarray(risk, dtype=float)
        a, b = r[self.i], r[self.j]
        if len(a) == 0:
            return 0.5
        return float((np.count_nonzero(a > b) + 0.5 * np.count_nonzero(a == b)) / len(a))


def pair_engine_oracle(T: Sequence[float], E: Sequence[bool | int], risk: Sequence[float]) -> float:
    t = [float(x) for x in T]
    e = [bool(x) for x in E]
    r = [float(x) for x in risk]
    num = 0.0
    den = 0
    for i in range(len(t)):
        if not e[i]:
            continue
        for j in range(len(t)):
            if i == j:
                continue
            comparable = (t[i] < t[j]) or (t[i] == t[j] and not e[j])
            if not comparable:
                continue
            den += 1
            if r[i] > r[j]:
                num += 1.0
            elif r[i] == r[j]:
                num += 0.5
    return 0.5 if den == 0 else num / den


def martingale_target_oracle(T: Sequence[float], E: Sequence[float | int]) -> np.ndarray:
    t = np.asarray(T, dtype=float)
    e = np.asarray(E, dtype=float)
    unique = np.unique(t)
    out = np.zeros(len(t), dtype=float)
    for i, ti in enumerate(t):
        expected = 0.0
        for u in unique:
            if u <= ti:
                events = float(np.sum(e[t == u]))
                risk = float(np.sum(t >= u))
                if risk > 0:
                    expected += events / risk
        out[i] = e[i] - expected
    return out


def martingale_target(T: Sequence[float], E: Sequence[float | int]) -> np.ndarray:
    t = np.asarray(T, dtype=float)
    e = np.asarray(E, dtype=float)
    _, at, size = np.unique(t, return_inverse=True, return_counts=True)
    still = len(e) - np.cumsum(size) + size
    return e - np.cumsum(np.bincount(at, e) / still)[at]


def km(T: Sequence[float], E: Sequence[float | int]) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(T, dtype=float)
    e = np.asarray(E, dtype=float)
    ut = np.unique(t)
    d = np.array([e[t == u].sum() for u in ut], dtype=float)
    n = np.array([(t >= u).sum() for u in ut], dtype=float)
    return ut, np.cumprod(1.0 - d / n)


def tgt_rank(T: Sequence[float], E: Sequence[float | int]) -> np.ndarray:
    t = np.asarray(T, dtype=float)
    e = np.asarray(E, dtype=float)
    ut, S = km(t, e)
    s = S[np.searchsorted(ut, t)]
    return np.where(e == 1, s, s / 2.0)


def tgt_rmst(T: Sequence[float], E: Sequence[float | int], tau: float = 1095.0) -> np.ndarray:
    def rm(tt: np.ndarray, ee: np.ndarray) -> float:
        ut, S = km(tt, ee)
        k = ut < tau
        g = np.r_[0.0, ut[k], tau]
        return float(np.sum(np.r_[1.0, S[k]] * np.diff(g)))

    t = np.asarray(T, dtype=float)
    e = np.asarray(E, dtype=float)
    n = len(t)
    a = rm(t, e)
    idx = np.arange(n)
    return -np.array([n * a - (n - 1) * rm(t[idx != i], e[idx != i]) for i in range(n)])


def tgt_logt(T: Sequence[float], E: Sequence[float | int]) -> np.ndarray:
    t = np.asarray(T, dtype=float)
    e = np.asarray(E, dtype=float)
    ut, S = km(t, e)
    pm = -np.diff(np.r_[1.0, S])
    lt = np.log(ut)
    y = np.log(t).copy()
    tail = S[-1]
    lmax = np.log(ut[-1] * 1.5)
    for i in np.where(e == 0)[0]:
        k = ut > t[i]
        w = pm[k].sum() + tail
        y[i] = ((pm[k] * lt[k]).sum() + tail * lmax) / w if w > 0 else lmax
    return -y


def rmst_targets(T: Sequence[float], E: Sequence[float | int], horizons: Sequence[float] = (365.0, 730.0, 1095.0)) -> list[np.ndarray]:
    t = np.maximum(np.asarray(T, dtype=float) - 99.0, 0.0)
    e = np.asarray(E, dtype=bool)
    n = len(t)
    when = np.unique(t[e])
    at_risk = t[:, None] >= when
    fails = (t[:, None] == when) & e[:, None]
    risk = at_risk.sum(0)
    events = fails.sum(0)
    left = risk - at_risk
    hazard = np.divide(events - fails, left, out=np.zeros(left.shape, dtype=float), where=left > 0)
    targets: list[np.ndarray] = []
    for h in horizons:
        k = int(np.searchsorted(when, float(h)))
        width = np.diff(np.r_[0.0, when[:k], float(h)])
        everyone = np.r_[1.0, np.cumprod(1.0 - events[:k] / risk[:k])] @ width
        without = np.column_stack([np.ones(n), np.cumprod(1.0 - hazard[:, :k], axis=1)]) @ width
        targets.append((n * everyone - (n - 1) * without) / float(h))
    return targets


def rmst_targets_bruteforce_oracle(T: Sequence[float], E: Sequence[float | int], h: float = 365.0) -> np.ndarray:
    t = np.maximum(np.asarray(T, dtype=float) - 99.0, 0.0)
    e = np.asarray(E, dtype=bool)
    n = len(t)

    def rm_value(tt: np.ndarray, ee: np.ndarray) -> float:
        ut, S = km(tt, ee)
        return float(np.sum(np.r_[1.0, S[ut < h]] * np.diff(np.r_[0.0, ut[ut < h], h])))

    full = rm_value(t, e)
    out = np.zeros(n, dtype=float)
    for i in range(n):
        keep = np.arange(n) != i
        out[i] = n * full - (n - 1) * rm_value(t[keep], e[keep])
    return out / h


def day99_final_exact(stages: Mapping[str, np.ndarray], z: Mapping[str, np.ndarray], study: str) -> np.ndarray:
    g = scores_of(stages["G"])
    time_rank = np.asarray(z["Free time"], dtype=float)
    if study == "registry":
        shift = 0.12 * np.clip(time_rank - g, -0.75, 0.75)
    else:
        previous = scores_of(stages["v17"])
        middle = np.median(np.stack([g, previous, time_rank]), axis=0)
        shift = 0.22 * np.clip(middle - g, -0.50, 0.50)
    return rank01(g + shift)


def final_adjustment_oracle(g: Sequence[float], previous: Sequence[float], time_rank: Sequence[float], study: str) -> np.ndarray:
    g = np.asarray(g, dtype=float)
    tr = np.asarray(time_rank, dtype=float)
    if study == "registry":
        shift = 0.12 * np.clip(tr - g, -0.75, 0.75)
    else:
        prev = np.asarray(previous, dtype=float)
        middle = np.median(np.stack([g, prev, tr], axis=0), axis=0)
        shift = 0.22 * np.clip(middle - g, -0.50, 0.50)
    return rankdata(g + shift) / max(len(g), 1)


def v17_adjust(v15: Sequence[float], blend: Sequence[float], study: str) -> np.ndarray:
    v15 = np.asarray(v15, dtype=float)
    if study == "registry":
        return v15.copy()
    s, b = scores_of(v15), scores_of(np.asarray(blend, dtype=float))
    return rank01(s + 0.55 * np.clip(s - b, -0.40, 0.40))


def shares_blend(components: Mapping[str, Sequence[float]], columns: Sequence[str], weights: Sequence[float]) -> np.ndarray:
    mat = np.ascontiguousarray(np.column_stack([rank01(components[c]) for c in columns]))
    return rank01(mat @ np.asarray(weights, dtype=float))


def signed_scores_blend(votes: Mapping[str, Sequence[float]], weights: Mapping[str, float]) -> np.ndarray:
    vals = [float(w) * scores_of(votes[k]) for k, w in weights.items()]
    return rank01(np.sum(np.vstack(vals), axis=0))


def core_stack(votes: Mapping[str, Sequence[float]], weights: Mapping[str, float]) -> np.ndarray:
    vals = [float(w) * scores_of(votes[k]) for k, w in weights.items()]
    return rank01(np.sum(np.vstack(vals), axis=0))


def g_step(current: Sequence[float], votes: Mapping[str, Sequence[float]], weights: Mapping[str, float]) -> np.ndarray:
    start = scores_of(np.asarray(current, dtype=float))
    step = np.zeros(len(start), dtype=float)
    for k, w in weights.items():
        step = step + float(w) * scores_of(votes[k])
    return rank01(start + step)


def cohort_composition_probe() -> dict[str, Any]:
    """Demonstrate transductive within-batch rank dependence with a fixed synthetic cohort."""
    # Shared four patients plus two extra patients. Component raw risks are synthetic
    # integers; adding two patients changes each rank01 scale differently and swaps
    # the ordering of two unchanged shared patients.
    comp_a_full = np.array([5.0, 3.0, 5.0, 6.0, 6.0, 1.0])
    comp_b_full = np.array([6.0, 2.0, 1.0, 5.0, 5.0, 4.0])
    subset = np.array([0, 1, 2, 3])
    w = np.array([1.0, -0.5])  # synthetic signed blend coefficients for the probe only
    full_raw = np.column_stack([rank01(comp_a_full), rank01(comp_b_full)]) @ w
    full = rank01(full_raw)
    subset_raw = np.column_stack([rank01(comp_a_full[subset]), rank01(comp_b_full[subset])]) @ w
    subset_final = rank01(subset_raw)
    full_on_shared = full[subset]
    # Spearman between full-cohort and subset-cohort rankings for shared patients
    full_order = rankdata(full_on_shared)
    subset_order = rankdata(subset_final)
    spearman = float(np.corrcoef(full_order, subset_order)[0, 1])
    return {
        "synthetic_only": True,
        "n_shared_patients": 4,
        "n_added_patients": 2,
        "max_abs_final_rank01_difference_shared": float(np.max(np.abs(full_on_shared - subset_final))),
        "max_abs_rank_position_change_shared": float(np.max(np.abs(np.argsort(np.argsort(full_on_shared)) - np.argsort(np.argsort(subset_final))))),
        "spearman_shared_full_vs_subset": spearman,
        "order_changed_shared": bool(not np.array_equal(np.argsort(full_on_shared), np.argsort(subset_final))),
        "interpretation": "Within-batch rank/probit transformations are transductive: adding patients changes component rank scales and can change final ordering of unchanged patients; this is documented behavior, not automatically rejected for M34A.",
    }


def source_constant_parity(extracted: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    ref = config["reference_contracts_to_verify"]
    checks: dict[str, Any] = {}
    shares = extracted.get("SHARES", {})
    shares_map = shares if isinstance(shares, dict) else {}
    expected_shares = ref["seven_ranker_shares"]
    checks["shares_registry_exact"] = bool(
        shares_map.get("registry") == expected_shares["registry"]
        and shares_map.get("trial") == expected_shares["trial"]
        and shares_map.get("index") == expected_shares["component_order"]
    )
    resolved = extracted.get("RESOLVED", {})
    checks["resolved_exact"] = bool(resolved == ref["resolved_coefficients"])
    checks["core_weights_present"] = bool(isinstance(extracted.get("CORE_WEIGHTS"), dict) and set(extracted["CORE_WEIGHTS"]) == {"registry", "trial"})
    checks["g_step_present"] = bool(isinstance(extracted.get("G_STEP"), dict) and set(extracted["G_STEP"]) == {"registry", "trial"})
    checks["free_time_exact"] = bool(abs(float(extracted.get("FREE_TIME", -1.0)) - 0.30) <= 1e-15)
    checks["l26_headers_exact"] = bool(
        extracted.get("L26_HR") == ["BR", "F", "V1", "M", "Y", "K", "P", "S", "M75F", "M75Y"]
        and extracted.get("L26_HT") == ["BT", "C", "F", "V1", "Y", "M", "K", "W", "P", "V1LP", "A"]
    )
    checks["l26_mix_exact"] = bool(extracted.get("L26_MIX") == ["BT", "C", "F", "V1", "Y", "M", "K", "W", "P", "V1LP"])
    checks["l26_prior_exact"] = bool(
        extracted.get("L26_PRIOR") == {
            "sR": 0.0327, "sT": 0.0414, "tR": 0.012, "tT": 0.02,
            "lev": 0.03, "s0R": 0.155, "s0T": 0.25, "nug": 0.001, "small": 0.002,
        }
    )
    checks["probit_columns_count"] = len(extracted.get("PROBIT_COLUMNS", []))
    checks["time_columns_count"] = len(extracted.get("TIME_COLUMNS", []))
    checks["probit_columns_nonempty"] = bool(checks["probit_columns_count"] == 140)
    checks["time_columns_exact_count"] = bool(checks["time_columns_count"] == 31)
    checks["blocks_exact"] = bool(tuple(extracted.get("BLOCKS", [])) == ("K", "W", "P"))
    checks["all_source_constant_checks_passed"] = bool(
        checks["shares_registry_exact"] and checks["resolved_exact"] and checks["core_weights_present"]
        and checks["g_step_present"] and checks["free_time_exact"] and checks["l26_headers_exact"]
        and checks["l26_mix_exact"] and checks["l26_prior_exact"] and checks["probit_columns_nonempty"]
        and checks["time_columns_exact_count"] and checks["blocks_exact"]
    )
    return checks


def run_numerical_parity(extracted: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    # rank transforms and ties
    x = np.array([0.4, 0.4, 0.8, 0.1, 0.9])
    r = rank01(x)
    checks["rank01_values_exact"] = bool(np.array_equal(r, np.array([0.5, 0.5, 0.8, 0.2, 1.0])))
    s = scores_of(r)
    checks["rank01_ties_average"] = bool(r[0] == r[1])
    checks["scores_of_ties_equal"] = bool(s[0] == s[1])
    checks["scores_of_finite"] = bool(np.isfinite(s).all())
    p_small = probit(np.array([4.0, 3.0, 2.0, 1.0]))
    checks["probit_small_centered_ranks_exact"] = bool(np.allclose(p_small, np.array([0.5, 0.25, 0.0, -0.25]), atol=1e-15))
    p_large = probit(np.array([5.0, 3.0, 3.0, 1.0, 2.0]))
    expected_large = norm.ppf(np.clip((rankdata([5.0, 3.0, 3.0, 1.0, 2.0]) - 0.5) / 5.0, 1e-4, 1 - 1e-4))
    checks["probit_large_exact_max_error"] = float(np.max(np.abs(p_large - expected_large)))
    # PairEngine independent oracle with event/censor equal-time tie
    T = np.array([100.0, 200.0, 200.0, 300.0, 400.0, 500.0])
    E = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
    risks = np.array([0.8, 0.5, 0.5, 0.2, 0.9, 0.1])
    pe = PairEngine(T, E)
    c1, c2 = pe(risks), pair_engine_oracle(T, E, risks)
    checks["pair_engine_oracle_max_error"] = float(abs(c1 - c2))
    checks["pair_engine_tie_half"] = bool(abs(PairEngine(np.array([1.0, 2.0]), np.array([1, 0]))(np.array([0.5, 0.5])) - 0.5) <= 1e-15)
    checks["pair_engine_no_comparable_half"] = bool(PairEngine(np.array([1.0, 2.0]), np.array([0, 0]))(np.array([0.1, 0.2])) == 0.5)
    # martingale target
    T2 = np.array([100.0, 120.0, 120.0, 200.0, 250.0, 300.0])
    E2 = np.array([1, 1, 0, 1, 0, 0], dtype=float)
    m1, m2 = martingale_target(T2, E2), martingale_target_oracle(T2, E2)
    checks["martingale_oracle_max_error"] = float(np.max(np.abs(m1 - m2)))
    # KM and pseudo targets
    ut, S = km(T2, E2)
    checks["km_monotone"] = bool(np.all(np.diff(S) <= 1e-15) and np.all(S >= 0) and np.all(S <= 1))
    rk, lg, rmst = tgt_rank(T2, E2), tgt_logt(T2, E2), tgt_rmst(T2, E2)
    checks["target_rank_finite"] = bool(np.isfinite(rk).all())
    checks["target_logt_finite"] = bool(np.isfinite(lg).all())
    checks["target_rmst_finite"] = bool(np.isfinite(rmst).all())
    # PFT RMST target formula vs brute-force jackknife
    targets = rmst_targets(T2, E2, horizons=(150.0, 300.0))
    for h, target in ((150.0, targets[0]), (300.0, targets[1])):
        oracle = rmst_targets_bruteforce_oracle(T2, E2, h=h)
        checks[f"rmst_target_{int(h)}_max_error"] = float(np.max(np.abs(target - oracle)))
    # Final adjustment registry and trial exact formulas
    rng = np.random.default_rng(34)
    n = 12
    stages = {
        "G": rank01(rng.normal(size=n)),
        "v17": rank01(rng.normal(size=n)),
    }
    z = {"Free time": scores_of(rank01(rng.normal(size=n)))}
    g_scores = scores_of(stages["G"])
    prev_scores = scores_of(stages["v17"])
    for study in ("registry", "trial"):
        actual = day99_final_exact(stages, z, study)
        oracle = final_adjustment_oracle(g_scores, prev_scores, z["Free time"], study)
        checks[f"day99_final_{study}_max_error"] = float(np.max(np.abs(actual - oracle)))
        checks[f"day99_final_{study}_finite"] = bool(np.isfinite(actual).all() and actual.min() >= 0 and actual.max() <= 1)
        # formula constants exact
        expected_shift = (
            0.12 * np.clip(z["Free time"] - g_scores, -0.75, 0.75)
            if study == "registry"
            else 0.22 * np.clip(np.median(np.stack([g_scores, prev_scores, z["Free time"]], axis=0), axis=0) - g_scores, -0.50, 0.50)
        )
        checks[f"day99_final_{study}_shift_exact"] = bool(np.allclose(actual, rank01(g_scores + expected_shift), atol=1e-15))
    v15 = rank01(rng.normal(size=n))
    blend = rank01(rng.normal(size=n))
    checks["v17_registry_identity"] = bool(np.array_equal(v17_adjust(v15, blend, "registry"), v15))
    v17_trial = v17_adjust(v15, blend, "trial")
    expected_v17 = rank01(scores_of(v15) + 0.55 * np.clip(scores_of(v15) - scores_of(blend), -0.40, 0.40))
    checks["v17_trial_exact"] = bool(np.allclose(v17_trial, expected_v17, atol=1e-15))
    # Signed coefficients and shares arithmetic
    comps = {"a": np.array([0.1, 0.4, 0.9, 0.2, 0.7]), "b": np.array([0.9, 0.3, 0.2, 0.8, 0.1]), "c": np.array([0.2, 0.8, 0.4, 0.5, 0.3])}
    sh = shares_blend(comps, ["a", "b", "c"], [0.39, 0.20, 0.41])
    expected_sh = rank01(np.column_stack([rank01(comps[k]) for k in ("a", "b", "c")]) @ np.array([0.39, 0.20, 0.41]))
    checks["shares_blend_exact"] = bool(np.allclose(sh, expected_sh, atol=1e-15))
    sg = signed_scores_blend(comps, {"a": 1.535, "b": -0.383, "c": 0.202})
    checks["signed_blend_exact"] = bool(np.allclose(sg, rank01(1.535 * scores_of(comps["a"]) - 0.383 * scores_of(comps["b"]) + 0.202 * scores_of(comps["c"])), atol=1e-15))
    cw = core_stack(comps, {"a": 1.665, "b": -0.631, "c": 0.101})
    checks["core_stack_exact"] = bool(np.allclose(cw, rank01(1.665 * scores_of(comps["a"]) - 0.631 * scores_of(comps["b"]) + 0.101 * scores_of(comps["c"])), atol=1e-15))
    gs = g_step(comps["a"], comps, {"b": -0.037, "c": 0.101})
    checks["g_step_exact"] = bool(np.allclose(gs, rank01(scores_of(comps["a"]) - 0.037 * scores_of(comps["b"]) + 0.101 * scores_of(comps["c"])), atol=1e-15))
    const_checks = source_constant_parity(extracted, config)
    checks.update(const_checks)
    cohort = cohort_composition_probe()
    checks["cohort_composition_dependence_detected"] = bool(cohort["order_changed_shared"])
    checks["cohort_composition_max_rank_diff"] = cohort["max_abs_final_rank01_difference_shared"]
    # define pass/fail criteria; deterministic only
    max_error_keys = [k for k in checks if k.endswith("_max_error") or k.endswith("_max_abs_error")]
    max_error = max([float(checks[k]) for k in max_error_keys] + [0.0])
    bool_checks = {k: v for k, v in checks.items() if isinstance(v, bool)}
    all_math_ok = all(bool_checks.values()) and max_error <= 1e-10
    # Branch status table
    branches = [
        {"branch": "deterministic_math_rank_probit_pair_rmst_final_adjustment", "status": "EXACT_PARITY" if all_math_ok else "PARITY_FAILED", "executed": True, "evidence": "synthetic deterministic parity checks passed" if all_math_ok else "see failed checks"},
        {"branch": "source_constant_and_weight_tables", "status": "EXACT_PARITY" if const_checks["all_source_constant_checks_passed"] else "PARITY_FAILED", "executed": True, "evidence": "AST literal extraction matches locked contracts"},
        {"branch": "feature_engineering_tables", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "source preserved; synthetic table construction not executed"},
        {"branch": "ForkClinical_clinical_panel", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "native XGBoost/CatBoost/sklearn available but no training executed"},
        {"branch": "ClinicalTrio", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "native CatBoost/XGBoost/sklearn available but no training executed"},
        {"branch": "ProbitEnsemble", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "depends on torch/CatBoost/sklearn and repeated bagging; no training executed"},
        {"branch": "IntervalHazard_BaggedHazard", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "CatBoost native observed; no training executed"},
        {"branch": "StudyEnsemble_study_model", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "native branches present; study-specific trial branch includes SurvivalPFN"},
        {"branch": "K_W_kernel_and_tree_blocks", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "CatBoost/XGBoost/sklearn/NumPy/SciPy; no training executed"},
        {"branch": "P_TabPFN_v2_block", "status": "BLOCKED", "executed": False, "evidence": "tabpfn package/wheels/checkpoints unavailable locally and not native; Prior Labs License 1.1 unresolved"},
        {"branch": "SurvivalPFN_v01_trial_Day100", "status": "BLOCKED", "executed": False, "evidence": "checkpoint SHA verified Apache-2.0 locally but survivalpfn package non-native and external-model authorization unresolved; no torch execution performed"},
        {"branch": "ProgressionFreeTime_RMST12", "status": "SOURCE_PRESERVED_EXECUTION_PENDING", "executed": False, "evidence": "RMST target formula synthetically verified; sklearn regressor fitting not executed"},
        {"branch": "stacked_public_stages_trial_solver", "status": "BLOCKED", "executed": False, "evidence": "public-board weights/trial solver compliance unresolved; no execution"},
        {"branch": "full_study_predictions_and_submission", "status": "BLOCKED", "executed": False, "evidence": "requires P block/TabPFN plus SurvivalPFN and unresolved compliance clearances"},
    ]
    status_rank = {
        "EXACT_PARITY": 0, "NUMERICAL_PARITY_WITHIN_DOCUMENTED_TOLERANCE": 1,
        "SOURCE_PRESERVED_EXECUTION_PENDING": 2, "BLOCKED": 3, "PARITY_FAILED": 4,
    }
    # principal parity state: blocked dominates for full reproduction; deterministic checks still reported
    return {
        "schema_version": "m34a-numerical-parity-v1",
        "milestone": "M34A",
        "aggregate_only_no_patient_identifiers": True,
        "synthetic_only": True,
        "no_third_party_notebook_executed": True,
        "no_real_patient_data_used": True,
        "deterministic_math_all_checks_passed": bool(all_math_ok),
        "source_constant_checks": const_checks,
        "checks": checks,
        "max_abs_numeric_error": float(max_error),
        "cohort_composition_probe": cohort,
        "branch_statuses": branches,
        "overall_reproduction_parity_status": "BLOCKED",
        "overall_reproduction_parity_reason": "Deterministic contracts achieve parity, but full reference pipeline requires blocked TabPFN/SurvivalPFN assets plus unresolved compliance clearances; no model branch parity is claimed.",
        "documented_tolerance": 1e-10,
        "failures": [] if all_math_ok and const_checks["all_source_constant_checks_passed"] else [k for k, v in checks.items() if isinstance(v, bool) and not v],
    }
