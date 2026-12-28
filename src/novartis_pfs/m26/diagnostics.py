"""Mechanism, tail, censoring, time-bin and non-transitivity diagnostics (M26)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import kendalltau, spearmanr

from novartis_pfs.modeling.m6_models import build_comparable_pairs

from .config import (
    AXIS_NAMES,
    FINITE_HORIZON_DAYS,
    METASTATIC_SLOT_COLUMNS,
    RMST_HORIZON_DAYS,
    TRIPLE_DIAGNOSTIC_SAMPLE_SIZE,
    TRIPLE_DIAGNOSTIC_SEED,
    sha256_text,
)
from .pairwise import (
    interval_start_survival,
    pair_component_matrix,
    survival_at_time,
)


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else None


def _safe_kendall(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    val = float(kendalltau(a, b, variant="b").statistic)
    return val if np.isfinite(val) else None


def _quantiles(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(arr) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "q05": 0.0, "q25": 0.0, "q50": 0.0, "q75": 0.0, "q95": 0.0}
    q = np.quantile(arr, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "q05": float(q[0]),
        "q25": float(q[1]),
        "q50": float(q[2]),
        "q75": float(q[3]),
        "q95": float(q[4]),
    }


def survival_crossing_and_hazard_order_stats(
    lam_query: np.ndarray,
    lam_ref: np.ndarray,
    *,
    supported_max_followup_days: float,
    chunk_size: int = 64,
) -> dict[str, Any]:
    """Analytic piecewise-exponential survival crossing and hazard-order changes."""
    q = np.asarray(lam_query, dtype=np.float64)
    r = np.asarray(lam_ref, dtype=np.float64)
    if q.ndim != 2 or r.ndim != 2 or q.shape[1] != 3 or r.shape[1] != 3:
        raise ValueError("Hazard matrix shape mismatch")
    boundary1, boundary2 = 266.0, 631.0
    total_pairs = int(q.shape[0] * r.shape[0])
    any_cross = 0
    cross_supported = 0
    cross_extrapolated = 0
    boundary_equal = 0
    identical = 0
    order_change_pairs = 0
    order_change_transitions = 0
    earliest_cross_times: list[float] = []
    for start in range(0, q.shape[0], chunk_size):
        stop = min(start + chunk_size, q.shape[0])
        lq = q[start:stop, None, :]
        lr = r[None, :, :]
        # shape (chunk, n_ref, 3)
        d = lq - lr
        # log survival ratio at t=0,266,631
        logr1 = -d[:, :, 0] * boundary1
        logr2 = logr1 - d[:, :, 1] * (boundary2 - boundary1)
        # slopes in each interval: -d_k
        # find earliest crossing > 0
        cross = np.zeros(logr1.shape, dtype=bool)
        first_t = np.full(logr1.shape, np.nan, dtype=np.float64)
        ident = (d[:, :, 0] == 0.0) & (d[:, :, 1] == 0.0) & (d[:, :, 2] == 0.0)
        identical += int(ident.sum())
        # interval 1 boundary crossing at 266
        m_b1 = (logr1 == 0.0) & ((d[:, :, 0] != 0.0) | (d[:, :, 1] != 0.0) | (d[:, :, 2] != 0.0))
        boundary_equal += int(m_b1.sum())
        cross |= m_b1
        first_t = np.where(m_b1, boundary1, first_t)
        # interval 2 interior crossing: logr1 and logr2 opposite sign
        m_i2 = (logr1 * logr2 < 0.0) & (d[:, :, 1] != 0.0)
        d2_safe = np.where(d[:, :, 1] != 0.0, d[:, :, 1], 1.0)
        t_i2 = boundary1 + logr1 / d2_safe
        # root formula: logR(t)=logr1 - d2*(t-266); root t=266+logr1/d2; require in (266,631)
        valid_i2 = m_i2 & (t_i2 > boundary1 + 1e-12) & (t_i2 < boundary2 - 1e-12)
        first_t = np.where(valid_i2 & (~cross), t_i2, first_t)
        cross |= valid_i2
        # boundary 631
        m_b2 = (logr2 == 0.0) & ((d[:, :, 0] != 0.0) | (d[:, :, 1] != 0.0) | (d[:, :, 2] != 0.0))
        boundary_equal += int(m_b2.sum())
        m_b2_new = m_b2 & (~cross)
        first_t = np.where(m_b2_new, boundary2, first_t)
        cross |= m_b2_new
        # tail interval 3: root after 631 when logr2/d3 > 0 and d3 != 0
        with np.errstate(divide="ignore", invalid="ignore"):
            delta = logr2 / d[:, :, 2]
        m_tail = (d[:, :, 2] != 0.0) & np.isfinite(delta) & (delta > 1e-12)
        t_tail = boundary2 + delta
        first_t = np.where(m_tail & (~cross), t_tail, first_t)
        cross |= m_tail
        any_cross += int(cross.sum())
        supp = cross & (first_t <= float(supported_max_followup_days) + 1e-12)
        cross_supported += int(supp.sum())
        cross_extrapolated += int((cross & (~supp)).sum())
        # hazard order changes between adjacent intervals
        s0 = np.sign(d[:, :, 0])
        s1 = np.sign(d[:, :, 1])
        s2 = np.sign(d[:, :, 2])
        ch01 = (s0 != s1) & ((s0 != 0) | (s1 != 0))
        ch12 = (s1 != s2) & ((s1 != 0) | (s2 != 0))
        order_change_pairs += int((ch01 | ch12).sum())
        order_change_transitions += int(ch01.sum() + ch12.sum())
        if cross.any():
            earliest_cross_times.extend(first_t[cross].astype(float).tolist())
    return {
        "query_reference_pair_count": total_pairs,
        "supported_max_followup_days": float(supported_max_followup_days),
        "identical_hazard_curve_pair_count": int(identical),
        "identical_hazard_curve_pair_fraction": float(identical / total_pairs) if total_pairs else 0.0,
        "survival_crossing_pair_count": int(any_cross),
        "survival_crossing_pair_fraction": float(any_cross / total_pairs) if total_pairs else 0.0,
        "crossing_within_supported_followup_count": int(cross_supported),
        "crossing_within_supported_followup_fraction": float(cross_supported / total_pairs) if total_pairs else 0.0,
        "model_extrapolated_crossing_count": int(cross_extrapolated),
        "model_extrapolated_crossing_fraction": float(cross_extrapolated / total_pairs) if total_pairs else 0.0,
        "boundary_equal_survival_pair_count": int(boundary_equal),
        "hazard_order_change_pair_count": int(order_change_pairs),
        "hazard_order_change_pair_fraction": float(order_change_pairs / total_pairs) if total_pairs else 0.0,
        "hazard_order_change_transition_count": int(order_change_transitions),
        "crossing_time_days_distribution": _quantiles(np.asarray(earliest_cross_times)) if earliest_cross_times else None,
    }


def time_bin_pair_decomposition(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> dict[str, Any]:
    """Comparable-pair concordance decomposition by earlier observed PROGRESSDAY bin."""
    a = np.asarray(pred_a, dtype=np.float64).reshape(-1)
    b = np.asarray(pred_b, dtype=np.float64).reshape(-1)
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=int).reshape(-1)
    ai, bi = build_comparable_pairs(e, t)
    earlier_time = t[ai]
    bins = {
        "early_le_365": earlier_time <= 365.0,
        "intermediate_366_730": (earlier_time > 365.0) & (earlier_time <= 730.0),
        "late_gt_730": earlier_time > 730.0,
    }
    out: dict[str, Any] = {"all_bins": {}}
    da = a[ai] - a[bi]
    db = b[ai] - b[bi]
    ua = (da > 0).astype(float) + 0.5 * (da == 0).astype(float)
    ub = (db > 0).astype(float) + 0.5 * (db == 0).astype(float)
    net = ua - ub
    rec = np.maximum(net, 0.0)
    los = np.maximum(-net, 0.0)
    dis = np.sign(da) != np.sign(db)
    for name, mask in [("all_bins", np.ones(len(ai), dtype=bool)), *bins.items()]:
        cnt = int(mask.sum())
        out[name] = {
            "eligible_comparable_pair_count": cnt,
            "recovered_equivalent_pairs": float(rec[mask].sum()),
            "lost_equivalent_pairs": float(los[mask].sum()),
            "net_equivalent_pair_change": float(net[mask].sum()),
            "candidate_concordance": float(ua[mask].sum() / cnt) if cnt else None,
            "comparator_concordance": float(ub[mask].sum() / cnt) if cnt else None,
            "paired_concordance_difference_candidate_minus_comparator": float(net[mask].sum() / cnt) if cnt else None,
            "pair_disagreement_count": int(dis[mask].sum()),
            "pair_disagreement_fraction": float(dis[mask].sum() / cnt) if cnt else None,
        }
    return out


def km_censoring_distribution(
    tau_train: Sequence[float],
    event_train: Sequence[int],
    eval_times: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Marginal Kaplan-Meier censoring survival G(t) from outer-training outcomes only.

    Censoring event convention: event=0 in the outcomes is a censoring event at
    observed tau_train; observed progression (event=1) is censoring-free follow-up.
    G(t)=P(C>t) estimated with standard KM product over censoring times <=t.
    """
    tau = np.asarray(tau_train, dtype=np.float64).reshape(-1)
    ev = np.asarray(event_train, dtype=int).reshape(-1)
    if len(tau) != len(ev) or len(tau) == 0:
        raise ValueError("Invalid censoring training vectors")
    censor_event = ev == 0
    times_u = np.unique(tau[censor_event])
    G = 1.0
    surv_vals = []
    for t in times_u:
        n_risk = int(np.sum(tau >= t))
        d = int(np.sum(censor_event & (tau == t)))
        if n_risk > 0 and d > 0:
            G *= 1.0 - float(d) / float(n_risk)
        surv_vals.append(float(G))
    eval_t = np.asarray(eval_times, dtype=np.float64).reshape(-1)
    if len(times_u) == 0:
        eval_right = np.ones(len(eval_t), dtype=np.float64)
        eval_left = np.ones(len(eval_t), dtype=np.float64)
    else:
        idx_right = np.searchsorted(times_u, eval_t, side="right") - 1
        eval_right = np.where(idx_right >= 0, np.asarray(surv_vals)[np.maximum(idx_right, 0)], 1.0)
        idx_left = np.searchsorted(times_u, eval_t, side="left") - 1
        eval_left = np.where(idx_left >= 0, np.asarray(surv_vals)[np.maximum(idx_left, 0)], 1.0)
    return {
        "censoring_event_convention": "censoring event = (PROGRESS == 0) at observed residual time tau",
        "fit_scope": "outer_training_outcomes_only",
        "censoring_time_count": int(len(times_u)),
        "censoring_time_min": float(times_u.min()) if len(times_u) else None,
        "censoring_time_max": float(times_u.max()) if len(times_u) else None,
        "G_min_over_training_censor_times": float(min(surv_vals)) if surv_vals else 1.0,
        "unique_censor_times": [float(x) for x in times_u],
        "survival_after_censor_time": [float(x) for x in surv_vals],
        "eval_right_continuous": eval_right,
        "eval_left_limit": eval_left,
        "eval_distribution": {
            "G_right": _quantiles(eval_right),
            "G_left": _quantiles(eval_left),
            "fraction_G_below_0_05": float(np.mean(eval_right < 0.05)),
            "fraction_G_below_0_10": float(np.mean(eval_right < 0.10)),
            "fraction_G_below_0_20": float(np.mean(eval_right < 0.20)),
            "minimum_G": float(np.min(eval_right)) if len(eval_right) else 1.0,
        },
    }


def censoring_weighted_reference_score(
    lam_query: np.ndarray,
    lam_ref: np.ndarray,
    tau_ref: Sequence[float],
    event_ref: Sequence[int],
    *,
    finite_horizon: bool = False,
    chunk_size: int = 64,
) -> dict[str, Any]:
    """Descriptive reference-censoring-weighted pair score using outer-training outcomes only.

    Weight each outer-training reference patient j by 1/G_left(tau_j) estimated
    from outer-training censoring outcomes. This is a sensitivity diagnostic; it
    never enters primary predictions or official C-index.
    """
    q = np.asarray(lam_query, dtype=np.float64)
    r = np.asarray(lam_ref, dtype=np.float64)
    km = km_censoring_distribution(tau_ref, event_ref, tau_ref)
    g_left = np.asarray(km["eval_left_limit"], dtype=np.float64)
    if bool((g_left <= 0.0).any()):
        return {
            "status": "INSUFFICIENT_CENSORING_SUPPORT",
            "reason": "training censoring survival G_left reached zero for at least one reference patient",
            "censoring_weighted_score": None,
        }
    weights = 1.0 / g_left
    if not bool(np.isfinite(weights).all()):
        return {"status": "INSUFFICIENT_CENSORING_SUPPORT", "reason": "non-finite censoring weights"}
    w_sum = float(weights.sum())
    ess = float(w_sum * w_sum / np.sum(weights * weights))
    scores = np.empty(q.shape[0], dtype=np.float64)
    for start in range(0, q.shape[0], chunk_size):
        stop = min(start + chunk_size, q.shape[0])
        D = pair_component_matrix(q[start:stop], r, finite_horizon=finite_horizon)
        scores[start:stop] = (D @ weights) / w_sum
    return {
        "status": "OK",
        "finite_horizon": bool(finite_horizon),
        "reference_weights": "1 / G_left(tau_j) computed from outer-training censoring KM only",
        "weight_mean": float(np.mean(weights)),
        "weight_max": float(np.max(weights)),
        "weight_ess": ess,
        "weight_ess_fraction_of_reference": float(ess / len(weights)),
        "G_min_reference": float(g_left.min()),
        "G_below_0_05_reference_fraction": float(np.mean(g_left < 0.05)),
        "censoring_weighted_score": scores,
        "censoring_weighted_score_distribution": _quantiles(scores),
        "censoring_km_min_over_censor_times": float(km["G_min_over_training_censor_times"]),
        "censoring_km_eval_distribution": km["eval_distribution"],
        "limitation": "Marginal KM censoring sensitivity assumes non-informative censoring for interpretation and does not solve informative censoring; primary C-index unchanged.",
    }


def non_transitivity_analysis(
    lam_val: np.ndarray,
    r_pair_val: np.ndarray,
    *,
    seed_material: str,
    sample_size: int = TRIPLE_DIAGNOSTIC_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Detect cycles in direct model pair preferences and scalar-order disagreement."""
    lam = np.asarray(lam_val, dtype=np.float64)
    rp = np.asarray(r_pair_val, dtype=np.float64).reshape(-1)
    n = lam.shape[0]
    if n < 3:
        return {"status": "NOT_EVALUABLE", "reason": "fewer than 3 validation patients"}
    D = pair_component_matrix(lam, lam)
    np.fill_diagonal(D, 0.0)
    # Direct model preference sign between i,j: D(i,j)>0 means i expires earlier (higher risk).
    S = np.sign(D)
    # Pair disagreement between direct sign(D(i,j)) and scalar order sign(r_i - r_j)
    iu, ju = np.triu_indices(n, k=1)
    direct_sign = S[iu, ju]
    scalar_diff = rp[iu] - rp[ju]
    scalar_sign = np.sign(scalar_diff)
    comparable = (direct_sign != 0) & (scalar_sign != 0)
    disagreements = int(np.sum((direct_sign != scalar_sign) & comparable))
    ties_direct = int(np.sum(direct_sign == 0))
    ties_scalar = int(np.sum(scalar_sign == 0))
    # Deterministic bounded triple sample without replacement using seeded rng.
    seed_int = int(sha256_text(str(seed_material))[:8], 16)
    rng = np.random.default_rng(seed_int)
    # generate random ordered distinct triples via argsort of random scores per draw
    draws = rng.random((sample_size, n))
    triples = np.argsort(draws, axis=1)[:, :3]
    # canonical unordered triple sort
    triples = np.sort(triples, axis=1)
    triples = np.unique(triples, axis=0)
    if len(triples) > sample_size:
        triples = triples[:sample_size]
    a = triples[:, 0]
    b = triples[:, 1]
    c = triples[:, 2]
    # A cycle if a->b, b->c, c->a all same directional orientation (all >0 or all <0)
    s_ab = S[a, b]
    s_bc = S[b, c]
    s_ca = S[c, a]
    cyclic_pos = (s_ab > 0) & (s_bc > 0) & (s_ca > 0)
    cyclic_neg = (s_ab < 0) & (s_bc < 0) & (s_ca < 0)
    cyclic = cyclic_pos | cyclic_neg
    transitive = ((s_ab > 0) & (s_bc > 0) & (s_ca < 0)) | ((s_ab < 0) & (s_bc < 0) & (s_ca > 0))
    ties_in_triples = int(np.sum((s_ab == 0) | (s_bc == 0) | (s_ca == 0)))
    return {
        "status": "OK",
        "n_patients": int(n),
        "pair_count": int(len(iu)),
        "pair_direct_vs_scalar_disagreement_count": int(disagreements),
        "pair_direct_vs_scalar_comparable_count": int(comparable.sum()),
        "pair_direct_vs_scalar_disagreement_fraction": float(disagreements / comparable.sum()) if comparable.sum() else None,
        "direct_preference_tie_fraction": float(ties_direct / len(iu)) if len(iu) else None,
        "scalar_order_tie_fraction": float(ties_scalar / len(iu)) if len(iu) else None,
        "sampled_triple_count": int(len(triples)),
        "cyclic_triple_count": int(cyclic.sum()),
        "cyclic_triple_fraction": float(cyclic.sum() / len(triples)) if len(triples) else 0.0,
        "transitive_triple_count": int(transitive.sum()),
        "cyclic_triple_fraction_computed_by_cycle_counts": float(cyclic.sum() / (cyclic.sum() + transitive.sum())) if (cyclic.sum() + transitive.sum()) else 0.0,
        "triple_tie_containing_count": int(ties_in_triples),
        "sample_size_requested": int(sample_size),
        "seed_material": str(seed_material),
        "note": "Scalar reference-averaged score imposes a total order even if direct pairwise preferences contain cycles; diagnostic only.",
    }


def tail_sensitivity_metrics(
    lam_query: np.ndarray,
    lam_ref: np.ndarray,
    score_inf: np.ndarray,
    score_finite: np.ndarray,
    *,
    reference_finite: np.ndarray | None = None,
) -> dict[str, Any]:
    """Tail extrapolation sensitivity metrics for TV pair scores."""
    inf = np.asarray(score_inf, dtype=np.float64).reshape(-1)
    fin = np.asarray(score_finite, dtype=np.float64).reshape(-1)
    if len(inf) != len(fin):
        raise ValueError("Tail sensitivity score length mismatch")
    tail_delta = inf - fin
    order_inf = np.argsort(inf, kind="mergesort")
    order_fin = np.argsort(fin, kind="mergesort")
    rank_inf = np.empty_like(order_inf)
    rank_fin = np.empty_like(order_fin)
    rank_inf[order_inf] = np.arange(len(inf))
    rank_fin[order_fin] = np.arange(len(fin))
    rank_changed = int(np.sum(rank_inf != rank_fin))
    unresolved = np.asarray(
        survival_at_time(lam_query, FINITE_HORIZON_DAYS)[:, None]
        * survival_at_time(lam_ref, FINITE_HORIZON_DAYS)[None, :],
        dtype=np.float64,
    )
    surv_q_631 = survival_at_time(lam_query, FINITE_HORIZON_DAYS)
    surv_r_631 = survival_at_time(lam_ref, FINITE_HORIZON_DAYS)
    # Tail contribution magnitude relative to infinite-horizon score.
    denom = np.maximum(np.abs(inf), 1e-15)
    abs_tail_fraction = np.where(denom > 1e-12, np.abs(tail_delta) / denom, 0.0)
    return {
        "finite_horizon_days": float(FINITE_HORIZON_DAYS),
        "score_infinite_distribution": _quantiles(inf),
        "score_finite_distribution": _quantiles(fin),
        "tail_delta_infinite_minus_finite_distribution": _quantiles(tail_delta),
        "mean_abs_tail_delta": float(np.mean(np.abs(tail_delta))),
        "max_abs_tail_delta": float(np.max(np.abs(tail_delta))),
        "mean_abs_tail_delta_relative_to_infinite_score": float(np.mean(abs_tail_fraction)),
        "max_abs_tail_delta_relative_to_infinite_score": float(np.max(abs_tail_fraction)),
        "spearman_infinite_vs_finite": _safe_spearman(inf, fin),
        "kendall_tau_b_infinite_vs_finite": _safe_kendall(inf, fin),
        "rank_changed_row_count_infinite_vs_finite": int(rank_changed),
        "rank_changed_row_fraction_infinite_vs_finite": float(rank_changed / len(inf)) if len(inf) else 0.0,
        "mean_abs_rank_change_infinite_vs_finite": float(np.mean(np.abs(rank_inf - rank_fin))) if len(inf) else 0.0,
        "query_survival_at_631_distribution": _quantiles(surv_q_631),
        "reference_survival_at_631_distribution": _quantiles(surv_r_631),
        "mean_unresolved_pair_mass_at_631": float(np.mean(unresolved)),
        "max_unresolved_pair_mass_at_631": float(np.max(unresolved)),
        "fraction_query_ref_pairs_with_unresolved_mass_gt_0_5": float(np.mean(unresolved > 0.5)),
        "fraction_query_ref_pairs_with_unresolved_mass_gt_0_25": float(np.mean(unresolved > 0.25)),
        "note": "Infinite-horizon scores depend on model extrapolation beyond observed follow-up; tail diagnostics are descriptive only.",
    }


def hazard_coefficient_summary(
    fold_records: Sequence[Mapping[str, Any]],
    *,
    compact_feature_names: Sequence[str],
) -> dict[str, Any]:
    """Aggregate PH/TV coefficients and TV deviations across folds and repeats.

    fold_records each: fold_key, repeat_seed, outer_fold, feature_names,
    ph_beta, tv_beta, tv_gamma (3 x 2 intervals x axes), tv_alpha, ph_alpha.
    """
    out: dict[str, Any] = {}
    for a_idx, axis in enumerate(AXIS_NAMES):
        gamma_by_fold = []
        theta_by_fold = []
        ph_eff_by_fold = []
        tv_effective_by_fold = []
        common_tv_beta = []
        common_ph_beta = []
        slot_beta_sum = []
        fold_keys = []
        repeat_seeds = []
        for rec in fold_records:
            names = list(rec["feature_names"])
            tv_beta = np.asarray(rec["tv_beta"], dtype=np.float64)
            ph_beta = np.asarray(rec["ph_beta"], dtype=np.float64)
            gamma = np.asarray(rec["tv_gamma"], dtype=np.float64)
            theta = np.asarray(rec["tv_theta_gamma"], dtype=np.float64)
            if gamma.shape != (3, 2) or theta.shape != (2, 2):
                raise ValueError("Unexpected TV gamma/theta shape in coefficient summary")
            common_tv = float(tv_beta[names.index(axis)]) if axis in names else 0.0
            common_ph = float(ph_beta[names.index(axis)]) if axis in names else 0.0
            slot_sum = float(sum(ph_beta[i] for i, nm in enumerate(names) if nm in METASTATIC_SLOT_COLUMNS))
            common_tv_beta.append(common_tv)
            common_ph_beta.append(common_ph)
            slot_beta_sum.append(slot_sum)
            gamma_by_fold.append(gamma[:, a_idx].copy())
            theta_by_fold.append(theta[a_idx, :].copy())
            tv_effective_by_fold.append(common_tv + gamma[:, a_idx])
            ph_eff_by_fold.append(common_ph)
            fold_keys.append(rec["fold_key"])
            repeat_seeds.append(int(rec["repeat_seed"]))
        g_arr = np.vstack(gamma_by_fold)  # folds x 3
        th_arr = np.vstack(theta_by_fold)  # folds x 2 contrasts
        eff_arr = np.vstack(tv_effective_by_fold)
        common_tv_arr = np.asarray(common_tv_beta)
        common_ph_arr = np.asarray(common_ph_beta)
        slot_arr = np.asarray(slot_beta_sum)
        interval_summaries = {}
        for k, label in enumerate(("I1_(0,266]", "I2_(266,631]", "I3_(631,inf)")):
            interval_summaries[label] = {
                "gamma_deviation_mean": float(np.mean(g_arr[:, k])),
                "gamma_deviation_std": float(np.std(g_arr[:, k], ddof=0)),
                "gamma_deviation_min": float(np.min(g_arr[:, k])),
                "gamma_deviation_max": float(np.max(g_arr[:, k])),
                "gamma_positive_fold_count": int(np.sum(g_arr[:, k] > 0.0)),
                "gamma_negative_fold_count": int(np.sum(g_arr[:, k] < 0.0)),
                "gamma_sign_consistency_fraction_positive": float(np.mean(g_arr[:, k] > 0.0)),
                "gamma_sign_consistency_fraction_negative": float(np.mean(g_arr[:, k] < 0.0)),
                "effective_coefficient_mean": float(np.mean(eff_arr[:, k])),
                "effective_coefficient_std": float(np.std(eff_arr[:, k], ddof=0)),
                "effective_coefficient_min": float(np.min(eff_arr[:, k])),
                "effective_coefficient_max": float(np.max(eff_arr[:, k])),
                "effective_positive_fold_count": int(np.sum(eff_arr[:, k] > 0.0)),
                "effective_negative_fold_count": int(np.sum(eff_arr[:, k] < 0.0)),
            }
        # Across-repeat stability: per-repeat means of gamma and effective.
        repeat_summary = {}
        for seed in sorted(set(repeat_seeds)):
            idx = [i for i, s in enumerate(repeat_seeds) if s == seed]
            repeat_summary[str(seed)] = {
                "fold_count": len(idx),
                "gamma_interval_mean": [float(x) for x in g_arr[idx].mean(axis=0)],
                "effective_interval_mean": [float(x) for x in eff_arr[idx].mean(axis=0)],
            }
        rep_means_g = np.asarray([repeat_summary[str(s)]["gamma_interval_mean"] for s in sorted(set(repeat_seeds))])
        rep_means_eff = np.asarray([repeat_summary[str(s)]["effective_interval_mean"] for s in sorted(set(repeat_seeds))])
        # Stable departure rule from locked config: axis x orthonormal contrast.
        stable_axis = False
        stable_details = []
        contrast_summary = {}
        for m in range(2):
            vals = th_arr[:, m]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=0))
            pos_count = int(np.sum(vals > 0.0))
            neg_count = int(np.sum(vals < 0.0))
            contrast_summary[f"contrast_{m+1}"] = {
                "mean": mean_v,
                "std": std_v,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "positive_fold_count": pos_count,
                "negative_fold_count": neg_count,
                "sign_consistency_fraction_positive": float(np.mean(vals > 0.0)),
                "sign_consistency_fraction_negative": float(np.mean(vals < 0.0)),
            }
            for sign_name, cond_sign in (("positive", vals > 0.0), ("negative", vals < 0.0)):
                if int(cond_sign.sum()) >= 12 and abs(mean_v) >= std_v and abs(mean_v) > 0.0:
                    stable_axis = True
                    stable_details.append({
                        "basis_contrast": m + 1,
                        "sign": sign_name,
                        "same_sign_fold_count": int(cond_sign.sum()),
                        "mean": mean_v,
                        "std": std_v,
                    })
        out[axis] = {
            "axis_index": a_idx,
            "in_direct_encoded_compact_x": bool(axis in set(compact_feature_names)),
            "common_coefficient_definition": (
                "encoded compact feature beta coefficient (z column equals encoded axis column)"
                if axis in set(compact_feature_names)
                else "0.0 by zero-sum parameterization because this axis is not a direct encoded compact x column; common disease-burden effect is absorbed through the six compact metastatic_location_slot columns"
            ),
            "common_coefficient_tv_mean": float(np.mean(common_tv_arr)),
            "common_coefficient_tv_std": float(np.std(common_tv_arr, ddof=0)),
            "common_coefficient_tv_mean_repeat_means": {str(s): float(np.mean(common_tv_arr[[i for i, r in enumerate(repeat_seeds) if r == s]])) for s in sorted(set(repeat_seeds))},
            "common_coefficient_ph_mean": float(np.mean(common_ph_arr)),
            "common_coefficient_ph_std": float(np.std(common_ph_arr, ddof=0)),
            "common_coefficient_positive_fold_count_tv": int(np.sum(common_tv_arr > 0.0)),
            "common_coefficient_negative_fold_count_tv": int(np.sum(common_tv_arr < 0.0)),
            "implied_common_metastatic_slot_beta_sum_mean": float(np.mean(slot_arr)),
            "implied_common_metastatic_slot_beta_sum_std": float(np.std(slot_arr, ddof=0)),
            "departure_from_proportional_hazards_mean_gamma_l2_norm": float(np.mean(np.linalg.norm(g_arr, axis=1))),
            "departure_from_proportional_hazards_max_gamma_l2_norm": float(np.max(np.linalg.norm(g_arr, axis=1))),
            "departure_relative_to_common_beta_l2": float(np.mean(np.linalg.norm(g_arr, axis=1) / max(np.mean(np.abs(common_tv_arr)), 1e-12))) if axis in set(compact_feature_names) else None,
            "intervals": interval_summaries,
            "across_repeat_stability": {
                "repeat_means_gamma": repeat_summary,
                "max_abs_difference_between_repeat_means_gamma": float(np.max(np.ptp(rep_means_g, axis=0))),
                "max_abs_difference_between_repeat_means_effective": float(np.max(np.ptp(rep_means_eff, axis=0))),
                "repeat_gamma_interval_mean_sign_consistent_all_3_repeats": {
                    f"interval_{k+1}": bool(
                        np.all(rep_means_g[:, k] > 0.0) or np.all(rep_means_g[:, k] < 0.0)
                    )
                    for k in range(3)
                },
            },
            "orthonormal_contrast_coefficient_summary": contrast_summary,
            "stable_departure_from_proportionality": bool(stable_axis),
            "stable_departure_details": stable_details,
            "fold_level_gamma_deviations": {
                fold_keys[i]: {
                    "I1": float(g_arr[i, 0]), "I2": float(g_arr[i, 1]), "I3": float(g_arr[i, 2]),
                    "common_beta_tv": float(common_tv_arr[i]),
                    "common_beta_ph": float(common_ph_arr[i]),
                }
                for i in range(len(fold_keys))
            },
        }
    out["sum_gamma_across_intervals_max_abs"] = float(max(
        max(abs(out[a]["fold_level_gamma_deviations"][fk]["I1"] + out[a]["fold_level_gamma_deviations"][fk]["I2"] + out[a]["fold_level_gamma_deviations"][fk]["I3"]) for fk in out[a]["fold_level_gamma_deviations"])
        for a in AXIS_NAMES
    ))
    return out
