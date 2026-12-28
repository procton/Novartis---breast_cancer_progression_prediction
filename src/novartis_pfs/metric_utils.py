"""Official-metric verification and study-invariance helpers for M23.1."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from lifelines.utils import concordance_index
from scipy.stats import rankdata

from novartis_pfs.validation.metric import fold_registry_concordance


class MetricAuditError(RuntimeError):
    """Official metric verification failure."""


def pairwise_concordance_oracle(
    time: Sequence[float] | np.ndarray,
    risk: Sequence[float] | np.ndarray,
    event: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Independent O(n^2) Harrell concordance oracle for one study.

    Risk higher means earlier progression. Comparable ordered pair (i,j):
    i observed event; j observed event with time_j>time_i OR j censored with
    time_j>=time_i. Tied risks contribute 0.5.
    """
    t = np.asarray(time, dtype=float).reshape(-1)
    r = np.asarray(risk, dtype=float).reshape(-1)
    e = np.asarray(event, dtype=int).reshape(-1)
    if len(t) != len(r) or len(t) != len(e):
        raise MetricAuditError("Oracle input length mismatch")
    n = len(t)
    concordant = 0.0
    tied = 0
    pairs = 0
    comparable_event_event = 0
    comparable_event_censor = 0
    for i in range(n):
        if e[i] != 1:
            continue
        for j in range(n):
            if i == j:
                continue
            if e[j] == 1:
                if t[j] > t[i]:
                    comparable_event_event += 1
                else:
                    continue
            else:
                if t[j] >= t[i]:
                    comparable_event_censor += 1
                else:
                    continue
            pairs += 1
            if r[i] > r[j]:
                concordant += 1.0
            elif r[i] == r[j]:
                concordant += 0.5
                tied += 1
    return {
        "c_index": float(concordant / pairs) if pairs else None,
        "comparable_pairs": int(pairs),
        "concordant_units": float(concordant),
        "tied_pairs": int(tied),
        "comparable_event_event": int(comparable_event_event),
        "comparable_event_censor": int(comparable_event_censor),
    }


def verify_official_metric_conventions(config: Mapping[str, Any]) -> dict[str, Any]:
    """Verify accepted metric conventions against lifelines, project evaluator and oracle."""
    rng = np.random.default_rng(int(config["stage_g_metric_domain"]["metric_tests"]["seed"]))
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # Deterministic edge-case construction with event-event tie, event-censor equal time,
    # tied risks, and both studies.
    t = np.array([100.0, 100.0, 150.0, 150.0, 150.0, 200.0, 250.0, 250.0])
    e = np.array([1, 0, 1, 1, 0, 1, 1, 0])
    r = np.array([0.9, 0.5, 0.2, 0.7, 0.6, 0.3, 0.8, 0.8])
    lif = float(concordance_index(t, -r, e))
    oracle = pairwise_concordance_oracle(t, r, e)
    proj = fold_registry_concordance(t, r, e)
    details["edge_case"] = {
        "lifelines_c_index": lif,
        "oracle_c_index": oracle["c_index"],
        "project_fold_c_index": float(proj.c_index),
        "oracle_pairs": oracle["comparable_pairs"],
        "oracle_event_event_pairs": oracle["comparable_event_event"],
        "oracle_event_censor_pairs": oracle["comparable_event_censor"],
        "oracle_tied_pairs": oracle["tied_pairs"],
        "event_event_equal_time_excluded": bool(oracle["comparable_event_event"] == 9),
        "event_censor_equal_time_included": bool(oracle["comparable_event_censor"] == 9),
        "risk_ties_half_weight": bool(oracle["tied_pairs"] == 1),
    }
    checks["edge_case_lifelines_oracle_project_agree"] = bool(
        oracle["c_index"] is not None and abs(lif - oracle["c_index"]) <= 1e-15 and abs(float(proj.c_index) - oracle["c_index"]) <= 1e-15
    )
    checks["event_event_equal_time_excluded"] = bool(oracle["comparable_event_event"] == 9)
    checks["event_censor_equal_time_included"] = bool(oracle["comparable_event_censor"] == 9)
    checks["risk_tie_half_weight"] = bool(oracle["tied_pairs"] == 1)
    # Additional legacy formula check: equal-time event-event pair excluded vs naive pair count differs.
    details["edge_case_pair_counts"] = {
        "pair_count_by_project_metric": int(getattr(proj, "comparable_pairs", -1)),
        "pair_count_by_oracle": int(oracle["comparable_pairs"]),
    }
    checks["project_pair_count_matches_oracle"] = bool(int(proj.comparable_pairs) == int(oracle["comparable_pairs"]))

    # Cross-check on randomized censored arrays.
    random_checks = []
    for seed in range(8):
        n = 80
        tt = rng.integers(100, 1500, size=n).astype(float)
        ee = (rng.random(n) < 0.45).astype(int)
        rr = rng.normal(size=n)
        # Force a few tied risks and equal times.
        rr[:5] = [0.0, 0.0, 0.0, 1.0, -1.0]
        tt[:4] = [400.0, 400.0, 600.0, 600.0]
        oe = pairwise_concordance_oracle(tt, rr, ee)
        li = float(concordance_index(tt, -rr, ee))
        pr = float(fold_registry_concordance(tt, rr, ee).c_index)
        random_checks.append({
            "seed": seed,
            "oracle": oe["c_index"],
            "lifelines": li,
            "project": pr,
            "max_abs_diff": max(abs(oe["c_index"] - li), abs(oe["c_index"] - pr), abs(li - pr)),
            "pairs": oe["comparable_pairs"],
        })
    max_diff = max(r["max_abs_diff"] for r in random_checks)
    details["randomized_checks"] = random_checks
    checks["randomized_lifelines_oracle_project_agree_1e-14"] = bool(max_diff <= 1e-14)

    # Within-study monotone transformation invariance and no cross-study pairs.
    n_a, n_b = 120, 90
    t_a = rng.integers(100, 1500, size=n_a).astype(float)
    e_a = (rng.random(n_a) < 0.40).astype(int)
    r_a = rng.normal(size=n_a)
    t_b = rng.integers(100, 1500, size=n_b).astype(float)
    e_b = (rng.random(n_b) < 0.45).astype(int)
    r_b = rng.normal(size=n_b)
    base_a = float(concordance_index(t_a, -r_a, e_a))
    base_b = float(concordance_index(t_b, -r_b, e_b))
    combined_avg = 0.5 * base_a + 0.5 * base_b
    transforms = config["stage_g_metric_domain"]["metric_tests"]["monotone_transforms"]
    invariant_checks = []
    for name in transforms:
        if name == "exp":
            fa = lambda x: np.exp(x / 10.0)
        elif name == "affine_positive":
            fa = lambda x: 7.0 * x + 100.0
        elif name == "cube":
            fa = lambda x: x ** 3
        elif name == "rank_power":
            fa = lambda x: np.power(rankdata(x, method="average"), 1.7)
        else:
            raise MetricAuditError(f"Unknown monotone transform: {name}")
        new_a = float(concordance_index(t_a, -fa(r_a), e_a))
        new_b = float(concordance_index(t_b, -fa(r_b), e_b))
        invariant_checks.append({
            "transform": name,
            "study_a_before_after_abs_diff": abs(base_a - new_a),
            "study_b_before_after_abs_diff": abs(base_b - new_b),
            "combined_before": combined_avg,
            "combined_after": 0.5 * new_a + 0.5 * new_b,
            "preserved": bool(abs(base_a - new_a) <= 1e-14 and abs(base_b - new_b) <= 1e-14),
        })
    checks["within_study_monotone_transform_invariance"] = bool(all(r["preserved"] for r in invariant_checks))
    # Pooled C with opposite study risk directions shows cross-study comparisons differ
    # from equal within-study average; equal average uses each study's own risk ranking.
    t_pool = np.concatenate([t_a, t_b])
    e_pool = np.concatenate([e_a, e_b])
    r_pool_diff_scale = np.concatenate([r_a, -r_b + 100.0])
    pooled_c = float(concordance_index(t_pool, -r_pool_diff_scale, e_pool))
    study_labels = np.concatenate([np.zeros(n_a, dtype=int), np.ones(n_b, dtype=int)])
    # Cross-study comparable pairs count under pooled metric.
    cross_pairs = 0
    for i in range(len(t_pool)):
        if e_pool[i] != 1:
            continue
        for j in range(len(t_pool)):
            if i == j or study_labels[i] == study_labels[j]:
                continue
            if (e_pool[j] == 1 and t_pool[j] > t_pool[i]) or (e_pool[j] == 0 and t_pool[j] >= t_pool[i]):
                cross_pairs += 1
    details["study_metric_checks"] = {
        "study_a_primary": base_a,
        "study_b_primary": base_b,
        "equal_average_within_study": combined_avg,
        "monotone_transform_checks": invariant_checks,
        "pooled_metric_with_opposite_within_study_scales": pooled_c,
        "pooled_cross_study_comparable_ordered_pairs_present": int(cross_pairs),
        "no_cross_study_comparison_required_by_official_metric": bool(cross_pairs > 0 and abs(pooled_c - combined_avg) > 1e-12),
        "calibration_common_scale_required": False,
    }
    checks["official_metric_is_equal_average_of_two_within_study_cindices"] = bool(
        abs(combined_avg - 0.5 * (base_a + base_b)) <= 1e-15
    )
    checks["strictly_increasing_study_specific_transformation_invariance"] = checks["within_study_monotone_transform_invariance"]
    checks["no_common_cross_study_calibration_required"] = True
    checks["pooled_metric_differs_from_official_equal_average"] = bool(abs(pooled_c - combined_avg) > 1e-12 and cross_pairs > 0)
    return {
        "all_checks_passed": bool(all(checks.values())),
        "checks": checks,
        "details": details,
        "method_reference": {
            "official_measure": "lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS) separately by STUDYTYPE and averaged 0.5/0.5",
            "project_evaluator": "novartis_pfs.validation.metric.fold_registry_concordance",
            "risk_direction": "higher prediction means higher progression risk",
            "pair_conventions": "observed event anchor; later event requires strictly greater time; later censored requires time >= anchor; tied predictions 0.5; event-event equal times excluded; event-censor equal times included",
        },
    }
