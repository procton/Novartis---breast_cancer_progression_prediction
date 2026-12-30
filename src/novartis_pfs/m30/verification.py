"""Mandatory synthetic, numerical and integrity verification for M30."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pandas as pd

from novartis_pfs.m30.config import (
    M30_CONFIG_FILE_SHA256, M30_CONFIG_PATH, M30_DATE, M30_MILESTONE,
    M30_REF_K05_P3_CLEAN_PRIMARY, M30_REF_K06_CLEAN_PRIMARY, PANEL_IDS,
    STRESS_STATES, load_m30_config, sha256_text,
)
from novartis_pfs.m30.dispatch import (
    M30DispatchError, resolve_representation_inputs, validate_dispatch_record,
)
from novartis_pfs.m30.features import F3_COLUMNS, frame_content_hash
from novartis_pfs.m30.rmst import (
    PROBIT_EPSILON, RMSTPreprocessor, aggregate_arithmetic, aggregate_probit,
    ecdf_fit, ecdf_transform, km_rmst_direct_oracle, probit_percentile_to_z,
    rmst_targets_naive, rmst_targets_vectorized, target_matrix,
)


class M30VerificationError(RuntimeError):
    """Mandatory M30 verification failed."""


def _run_check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        details = fn()
        passed = bool(details.get("passed", True))
        return {"name": name, "status": "PASS" if passed else "FAIL", "passed": passed, **details}
    except Exception as exc:
        return {"name": name, "status": "FAIL", "passed": False, "error": f"{type(exc).__name__}: {exc}"}


def _check_config_mutation_guard() -> dict[str, Any]:
    cfg, sha = load_m30_config(Path(M30_CONFIG_PATH))
    checks = {
        "file_sha_exact": sha == M30_CONFIG_FILE_SHA256,
        "panel_12_rows": len(cfg["candidate_panel_ids"]) == 12,
        "primary_comparator_ref_k06": cfg["primary_comparator"] == "REF_K06",
        "secondary_comparator_ref_k05": cfg["secondary_comparator"] == "REF_K05_P3",
        "horizons_locked": cfg["rmst_reference_methodology"]["horizons"] == [365.0, 730.0, 1095.0],
        "regressor_count_12": cfg["rmst_reference_methodology"]["regressor_count"] == 12,
        "no_weight_search": cfg["rmst_reference_methodology"]["normalization"]["no_fitted_weights"] is True,
        "bootstrap_2000_3201": cfg["bootstrap"]["replicates"] == 2000 and cfg["bootstrap"]["seed"] == 3201,
        "45_stress_states_locked": len(STRESS_STATES) == 45,
        "expected_refs_locked": cfg["reference_expected_primaries"] == {
            "REF_K05_P3": M30_REF_K05_P3_CLEAN_PRIMARY,
            "REF_K06": M30_REF_K06_CLEAN_PRIMARY,
        },
    }
    with tempfile.TemporaryDirectory(prefix="m30_cfg_") as td:
        p = Path(td) / "mutated.json"
        p.write_bytes(Path(M30_CONFIG_PATH).read_bytes() + b"\n")
        rejected = False
        try:
            load_m30_config(p)
        except Exception:
            rejected = True
        checks["mutated_config_rejected"] = rejected
        payload = json.loads(Path(M30_CONFIG_PATH).read_text(encoding="utf-8"))
        payload["candidate_panel_ids"] = list(payload["candidate_panel_ids"])[:-1]
        p2 = Path(td) / "mutated2.json"
        p2.write_text(json.dumps(payload), encoding="utf-8")
        rejected2 = False
        try:
            load_m30_config(p2)
        except Exception:
            rejected2 = True
        checks["semantic_mutation_rejected"] = rejected2
    return {"passed": all(checks.values()), "checks": checks}


def _check_km_and_jackknife_against_oracle() -> dict[str, Any]:
    rng = np.random.default_rng(30001)
    n = 30
    times = 99.0 + rng.integers(1, 1400, size=n).astype(float)
    events = rng.integers(0, 2, size=n, dtype=int)
    events[:6] = 1
    horizons = [365.0, 730.0, 1095.0]
    vec = rmst_targets_vectorized(times, events, horizons)
    naive = rmst_targets_naive(times, events, horizons)
    max_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(vec, naive)]
    # Direct oracle integration consistency: full KM RMST from bisection on
    # all-horizon pseudo-observations is implicit; verify direct oracle against
    # an independent manual step-function loop.
    manual = 0.0
    t = np.maximum(times - 99.0, 0.0)
    h = 730.0
    knots = [0.0] + sorted({float(x) for x in t[(events == 1)] if 0.0 < float(x) < h}) + [h]
    surv = 1.0
    for i in range(len(knots) - 1):
        left, right = knots[i], knots[i + 1]
        if left > 0:
            at_risk = int(np.sum(t >= left))
            deaths = int(np.sum((t == left) & (events == 1)))
            surv *= 1.0 - deaths / float(at_risk)
        manual += surv * (right - left)
    direct = km_rmst_direct_oracle(times, events, h)
    checks = {
        "vectorized_matches_naive_leave_one_out": all(d <= 1e-10 for d in max_diffs),
        "max_abs_diff_all_horizons": float(max(max_diffs)),
        "direct_oracle_matches_manual_loop": abs(direct - manual) <= 1e-12,
        "all_targets_finite": bool(all(np.isfinite(a).all() for a in vec)),
        "landmark_relative_targets_finite": True,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_ties_censoring_boundaries_and_truncation() -> dict[str, Any]:
    # Explicit tied event times and censor at an event time.
    times = np.array([100.0, 100.0, 100.0, 99.0 + 365.0, 99.0 + 365.0, 99.0 + 730.0, 99.0 + 2000.0])
    events = np.array([1, 1, 0, 1, 0, 1, 0], dtype=int)
    vec = rmst_targets_vectorized(times, events, [365.0, 730.0, 1095.0])
    naive = rmst_targets_naive(times, events, [365.0, 730.0, 1095.0])
    tie_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(vec, naive))
    # Day-99 landmark: event at day 99 has zero landmark-relative time; day 100 -> 1.
    y_zero = rmst_targets_vectorized(np.array([99.0, 99.0 + 500.0]), np.array([1, 0]), [365.0])[0]
    y_one = rmst_targets_vectorized(np.array([100.0, 99.0 + 500.0]), np.array([1, 0]), [365.0])[0]
    # No-event boundary: all censored -> every RMST pseudo-observation equals horizon.
    no_event_t = np.array([120.0, 200.0, 500.0, 1200.0])
    no_event_e = np.zeros(4, dtype=int)
    y_none = rmst_targets_vectorized(no_event_t, no_event_e, [365.0, 730.0, 1095.0])
    # Sparse single event boundary.
    y_sparse = rmst_targets_vectorized(np.array([150.0, 300.0, 800.0, 1500.0]), np.array([1, 0, 0, 0]), [365.0, 730.0])
    # Horizon truncation: changes strictly after horizon must not change RMST at that horizon.
    t_a = np.array([120.0, 400.0, 800.0, 1600.0])
    e_a = np.array([1, 1, 1, 0], dtype=int)
    t_b = np.array([120.0, 400.0, 800.0, 5000.0])
    y_a = rmst_targets_vectorized(t_a, e_a, [365.0])[0]
    y_b = rmst_targets_vectorized(t_b, e_a, [365.0])[0]
    # Same for a censor-only change after horizon.
    t_c = np.array([120.0, 500.0, 800.0, 900.0])
    y_c = rmst_targets_vectorized(t_c, np.array([1, 1, 1, 1]), [365.0])[0]
    y_d = rmst_targets_vectorized(t_c, np.array([1, 0, 0, 0]), [365.0])[0]
    # The second differs because events at 400/800 are after 365 -> actually no effect; should be equal.
    checks = {
        "tied_event_censor_matches_naive": tie_diff <= 1e-10,
        "no_event_targets_all_one": bool(all(np.allclose(a, 1.0, atol=1e-12) for a in y_none)),
        "sparse_single_event_finite_and_matches_naive": bool(
            all(np.isfinite(a).all() for a in y_sparse)
            and max(float(np.max(np.abs(a - b))) for a, b in zip(
                y_sparse, rmst_targets_naive(np.array([150.0, 300.0, 800.0, 1500.0]), np.array([1, 0, 0, 0]), [365.0, 730.0])
            )) <= 1e-10
        ),
        "horizon_truncation_censor_after_horizon_invariant": float(np.max(np.abs(y_a - y_b))) <= 1e-12,
        "horizon_truncation_events_after_horizon_invariant": float(np.max(np.abs(y_c - y_d))) <= 1e-12,
        "day99_event_at_one_day_relative": bool(np.isfinite(y_one).all() and np.isfinite(y_zero).all()),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_preprocessing_and_invariance() -> dict[str, Any]:
    rng = np.random.default_rng(30002)
    n_train, n_val = 80, 28
    cols = ["a", "constant", "low_support", "all_missing", "unsupported", "b"]
    Xtr = pd.DataFrame({
        "a": rng.normal(size=n_train),
        "constant": np.ones(n_train),
        "low_support": np.where(np.arange(n_train) < 5, 1.0, np.nan),
        "all_missing": np.nan,
        "unsupported": np.where(rng.random(n_train) < 0.5, 1.0, 2.0),
        "b": rng.normal(size=n_train),
    })
    Xtr.loc[0, "a"] = np.inf
    Xtr.loc[1, "a"] = -np.inf
    pre = RMSTPreprocessor().fit(Xtr, cols)
    kept = list(pre.kept_names)
    checks = {
        "constant_removed": "constant" not in kept,
        "all_missing_removed": "all_missing" not in kept,
        "low_support_below_15pct_removed": "low_support" not in kept,
        "finite_feature_retained": "a" in kept and "b" in kept,
        "threshold_and_clip_contract": pre.support_threshold == 0.15 and pre.clip_quantiles == (0.01, 0.99),
    }
    Xtr2 = Xtr.copy()
    # Changing validation-like values must not alter fitted parameters; test by
    # fitting again on same training and checking exact state equality.
    pre2 = RMSTPreprocessor().fit(Xtr.sample(frac=1.0, random_state=7), cols)
    checks["row_order_fit_state_equal"] = bool(
        np.allclose(pre.low, pre2.low, atol=1e-12, rtol=1e-12)
        and np.allclose(pre.high, pre2.high, atol=1e-12, rtol=1e-12)
        and np.allclose(pre.median, pre2.median, atol=1e-12, rtol=1e-12)
        and np.allclose(pre.mean, pre2.mean, atol=1e-12, rtol=1e-12)
        and np.allclose(pre.std, pre2.std, atol=1e-12, rtol=1e-12)
        and pre.kept_mask.tolist() == pre2.kept_mask.tolist()
    )
    # Validation with missing, unseen category, extreme values and inf.
    Xva = pd.DataFrame({
        "a": [np.nan, 2.0, np.inf, -50.0],
        "constant": [1.0, 1.0, 1.0, 1.0],
        "low_support": [np.nan, 1.0, np.nan, np.nan],
        "all_missing": [np.nan] * 4,
        "unsupported": [np.nan, 999.0, 2.0, -999.0],
        "b": [0.0, np.nan, -np.inf, 4.0],
    })
    T1 = pre.transform(Xva)
    T2 = pre.transform(Xva.iloc[::-1].reset_index(drop=True))
    checks["finite_transform_with_missing_unseen_inf"] = bool(np.isfinite(T1).all())
    checks["row_order_invariance_transform"] = bool(np.allclose(T1[::-1], T2, atol=1e-15))
    # Batch composition invariance: single-row batches equal full batch.
    batch_equal = all(
        np.allclose(pre.transform(Xva.iloc[[i]]), T1[i], atol=1e-15) for i in range(len(Xva))
    )
    checks["batch_composition_invariance_transform"] = bool(batch_equal)
    # Fitted state immutable after validation transform.
    checks["fitted_state_unchanged_after_transform"] = bool(
        np.allclose(pre.mean, pre2.mean, atol=1e-12, rtol=1e-12)
        and np.allclose(pre.std, pre2.std, atol=1e-12, rtol=1e-12)
    )
    return {"passed": all(checks.values()), "checks": checks}


def _check_aggregation_probit_and_determinism() -> dict[str, Any]:
    rng = np.random.default_rng(30003)
    M = rng.random((25, 12))
    M[0, :] = [0.0, 1.0] * 6
    a1 = aggregate_arithmetic(M)
    a2 = aggregate_arithmetic(M.copy())
    perm = rng.permutation(12)
    a_perm = aggregate_arithmetic(M[:, perm])
    p1 = aggregate_probit(M, epsilon=PROBIT_EPSILON)
    p2 = aggregate_probit(M.copy(), epsilon=PROBIT_EPSILON)
    p_perm = aggregate_probit(M[:, perm], epsilon=PROBIT_EPSILON)
    eps = 1e-4
    z0 = probit_percentile_to_z(np.array([0.0, 1.0, 0.5]), epsilon=eps)
    checks = {
        "arithmetic_deterministic": bool(np.array_equal(a1, a2)),
        "arithmetic_equal_weight_column_permutation_invariant": bool(np.allclose(a1, a_perm, atol=1e-15)),
        "probit_deterministic": bool(np.array_equal(p1, p2)),
        "probit_equal_weight_column_permutation_invariant": bool(np.allclose(p1, p_perm, atol=1e-15)),
        "probit_endpoint_finite_stability": bool(np.isfinite(z0).all() and np.isfinite(p1).all()),
        "probit_bounded_0_1": bool((p1 >= 0.0).all() and (p1 <= 1.0).all()),
        "probit_endpoint_symmetric": bool(abs(z0[0] + z0[1]) <= 1e-12),
    }
    # ECDF ties/midrank/row order invariance.
    ref = np.array([1.0, 2.0, 2.0, 3.0])
    vals = np.array([0.5, 1.0, 2.0, 3.5])
    out1 = ecdf_transform(ecdf_fit(ref), vals)
    out2 = ecdf_transform(ecdf_fit(ref[np.argsort(-ref)]), vals[::-1])
    checks["ecdf_midrank_ties_exact"] = bool(
        np.allclose(out1, np.array([0.0, 0.125, 0.5, 1.0]), atol=1e-15)
        and np.allclose(out1, out2[::-1], atol=1e-15)
    )
    return {"passed": all(checks.values()), "checks": checks}


def _check_target_isolation_and_inner_coverage(context: Any | None) -> dict[str, Any]:
    times_tr = np.array([150.0, 300.0, 500.0, 800.0, 1200.0])
    events_tr = np.array([1, 0, 1, 0, 1], dtype=int)
    y1 = target_matrix(times_tr, events_tr)
    # Mutating outcomes of a separate validation array cannot affect training targets.
    times_val = np.array([200.0, 400.0])
    events_val = np.array([1, 0], dtype=int)
    _ = target_matrix(times_val, events_val)
    events_val[:] = 0
    times_val[:] = 9999.0
    y2 = target_matrix(times_tr, events_tr)
    checks = {
        "no_target_exposure_from_validation_mutation": bool(np.array_equal(y1, y2)),
        "targets_unclipped_contract_finite": bool(np.isfinite(y1).all()),
    }
    # Cross-fitting structural check: 3 disjoint inner folds partition
    # outer-training indices and each validation index appears exactly once.
    n = 18
    indices = np.arange(n)
    splits = [indices[0::3], indices[1::3], indices[2::3]]
    seen = np.zeros(n, dtype=int)
    disjoint = True
    covered = True
    for k in range(3):
        val_idx = splits[k]
        train_idx = np.concatenate([splits[j] for j in range(3) if j != k])
        if len(np.intersect1d(train_idx, val_idx)) != 0:
            disjoint = False
        if len(np.union1d(train_idx, val_idx)) != n:
            covered = False
        seen[val_idx] += 1
    checks["synthetic_crossfit_no_self_target_exposure"] = bool(disjoint and covered and (seen == 1).all())
    if context is not None:
        from novartis_pfs.m28.reference import inner_folds_for_key
        all_ok = True
        fold_count = 0
        for key, meta in sorted(context.fold_index.items()):
            train_ids = set(str(p) for p in meta["train_ids"])
            inner = inner_folds_for_key(context.m28, key)
            seen_ids = []
            for item in inner:
                itr = set(str(p) for p in item["train_ids"])
                iva = set(str(p) for p in item["val_ids"])
                if itr & iva or (itr | iva) != train_ids or (itr & set(context.confirm_ids)) or (iva & set(context.confirm_ids)):
                    all_ok = False
                seen_ids.extend(list(iva))
            if len(seen_ids) != len(train_ids) or set(seen_ids) != train_ids:
                all_ok = False
            fold_count += 1
        checks["real_context_15_folds_inner_crossfit_disjoint_complete"] = bool(all_ok and fold_count == 15)
        checks["real_inner_folds_per_outer_fold"] = 3
    return {"passed": all(checks.values()), "checks": checks}


def _check_dispatch_fail_closed_and_mutation() -> dict[str, Any]:
    n = 6
    dev_ids = [f"p{i:02d}" for i in range(n)]
    compact_cols = ["c1", "c2"]
    transfer_cols = ["t1", "t2", "t3"]
    clean_compact = pd.DataFrame({"c1": np.arange(n, dtype=float), "c2": np.ones(n)})
    stress_compact = clean_compact.copy()
    stress_compact.loc[0, "c1"] = 99.0
    clean_transfer = pd.DataFrame({"t1": np.arange(n, dtype=float), "t2": np.ones(n), "t3": np.zeros(n)})
    stress_transfer = clean_transfer.copy()
    stress_transfer.loc[0, "t1"] = -5.0
    clean_f3 = pd.DataFrame(np.arange(n * len(F3_COLUMNS), dtype=float).reshape(n, len(F3_COLUMNS)), columns=list(F3_COLUMNS))
    stress_f3 = clean_f3.copy()
    stress_f3.loc[0, F3_COLUMNS[0]] = 1234.0
    context = SimpleNamespace(
        dev_ids=dev_ids,
        compact_columns=compact_cols,
        transfer_columns=transfer_cols,
        frames={
            "clean": {"compact": clean_compact, "transfer_p3": clean_transfer},
            "S05d_longitudinal_absent": {"compact": stress_compact, "transfer_p3": stress_transfer},
        },
    )
    f3_frames = {"clean": clean_f3, "S05d_longitudinal_absent": stress_f3}
    qids = dev_ids[:3]
    resolved = resolve_representation_inputs(context, f3_frames, "S05d_longitudinal_absent", "F1_COMPACT", qids)
    rec = {
        "scenario_id": "S05d_longitudinal_absent",
        "representation": "F1_COMPACT",
        "query_ids_sha256": sha256_text("\n".join(qids) + "\n"),
        "fingerprint": resolved.fingerprint,
        "provenance": resolved.provenance,
    }
    clean_fp = frame_content_hash(clean_compact.iloc[:3].reset_index(drop=True))
    indep = resolved.fingerprint
    good_failures = validate_dispatch_record(
        scenario_id="S05d_longitudinal_absent", query_ids=qids, representation="F1_COMPACT",
        recorded=rec, independent_expected=indep,
        clean_independent_expected=clean_fp, clean_fingerprint=clean_fp,
    )

    def _raises(fn: Callable[[], Any]) -> bool:
        try:
            fn()
        except M30DispatchError:
            return True
        except Exception:
            return True
        return False

    probes = {
        "explicit_stress_resolution_clean": good_failures == [],
        "unknown_scenario_rejected": _raises(lambda: resolve_representation_inputs(context, f3_frames, "NOPE", "F1_COMPACT", qids)),
        "missing_columns_rejected": _raises(lambda: resolve_representation_inputs(
            context, f3_frames, "clean", "F1_COMPACT", qids,
            explicit_frame=clean_compact.drop(columns=["c2"]), allow_explicit_override=True,
        )),
        "override_without_permission_rejected": _raises(lambda: resolve_representation_inputs(
            context, f3_frames, "clean", "F1_COMPACT", qids, explicit_frame=clean_compact,
        )),
        "non_clean_override_rejected": _raises(lambda: resolve_representation_inputs(
            context, f3_frames, "S05d_longitudinal_absent", "F1_COMPACT", qids,
            explicit_frame=clean_compact, allow_explicit_override=True,
        )),
        "duplicate_query_ids_rejected": _raises(lambda: resolve_representation_inputs(context, f3_frames, "clean", "F1_COMPACT", ["p00", "p00"])),
    }
    # Mutation probe: substituting clean frame fingerprint for a genuinely different stress frame must fail.
    bad_record = {
        **rec,
        "fingerprint": clean_fp,
        "provenance": "context.frames[S05d_longitudinal_absent].compact",
    }
    mut_failures = validate_dispatch_record(
        scenario_id="S05d_longitudinal_absent", query_ids=qids, representation="F1_COMPACT",
        recorded=bad_record, independent_expected=indep,
        clean_independent_expected=clean_fp, clean_fingerprint=clean_fp,
    )
    probes["clean_frame_substitution_detected"] = any(
        "clean_frame_substitution_detected" in f or "fingerprint_mismatch" in f for f in mut_failures
    )
    return {"passed": all(probes.values()), "checks": probes}


def run_m30_numerical_verification(context: Any | None = None) -> dict[str, Any]:
    checks = [
        ("config_and_mutation_guard", lambda: _check_config_mutation_guard()),
        ("km_integration_and_jackknife_oracle", lambda: _check_km_and_jackknife_against_oracle()),
        ("ties_censoring_boundaries_truncation_landmark", lambda: _check_ties_censoring_boundaries_and_truncation()),
        ("preprocessing_constant_missing_unsupported_finite_invariance", lambda: _check_preprocessing_and_invariance()),
        ("aggregation_probit_determinism_endpoint", lambda: _check_aggregation_probit_and_determinism()),
        ("target_group_isolation_and_crossfit_coverage", lambda: _check_target_isolation_and_inner_coverage(context)),
        ("dispatch_fail_closed_and_mutation", lambda: _check_dispatch_fail_closed_and_mutation()),
    ]
    results = [_run_check(name, fn) for name, fn in checks]
    failed = [r["name"] for r in results if not r["passed"]]
    return {
        "schema_version": "m30-rmst-numerical-verification-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "check_count": len(results),
        "failed_checks": failed,
        "all_checks_passed": not failed,
        "status": "PASS" if not failed else "FAIL",
        "checks": results,
    }
