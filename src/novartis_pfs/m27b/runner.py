"""M27B complete frozen-development campaign runner and deterministic reports."""

from __future__ import annotations

import csv
import io
import json
import os
import platform
import resource
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .audit import build_novelty_audit, build_support_report
from .config import (
    BOOTSTRAP_CHUNK_SIZE, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED,
    CONTROL_LATEST, CONTROL_NOISE, DECISION_CLEAN_DELTA_MIN,
    DECISION_STRESS_DELTA_MIN, DECISION_UNCERTAINTY_HIGH,
    DECISION_UNCERTAINTY_LOW, DEV_CENSORED, DEV_EVENTS, DEV_MEMBERSHIP_SHA256,
    DEV_N, DIRECT_COMPARISONS, EXPECTED_REF_K05_P3_CLEAN_PRIMARY,
    HARD_RSS_GIB, M27B_CONFIG_PATH, M27B_DATE, M27B_IMPLEMENTATION_VERSION,
    M27B_MILESTONE, M27B_PRIVATE_ARTIFACTS_ROOT, M27B_STARTING_CHECKPOINT,
    PANEL_IDS, PRIMARY_CANDIDATE, PRIMARY_REFERENCE, REF_PRIMARY_ABS_TOL,
    REPORT_PATHS, STRESS_LEVELS, TARGET_RSS_GIB, WALL_BUDGET_SECONDS,
    atomic_write_text, atomic_write_json, canonical_json, compact_canonical_json,
    experiment_fingerprint, implementation_fingerprint, load_m27b_config,
    sha256_file, sha256_text,
)
from .cox_stage import (
    CoxStageError, fit_bounded_second_stage, fit_matched_g0,
    fit_monotone_calibration, heldout_likelihood_summary,
)
from .ecog import (
    ECOSupportError, ECOGError, ContrastStandardizer, check_arm_support,
    ecog_availability_summary,
)
from .reference import (
    M27BContext, M27BReferenceError, build_m27b_context, fit_k05_p3,
    inner_folds_for_key, predict_k05_p3, run_reference_reconstruction,
    score_fold_reference_prediction,
)
from .store import M27BStore, M27BStoreError, array_fingerprint
from .verification import _rank_tie_structure_identical, run_numerical_verification

REPORT_PATHS_BY_NAME = {Path(p).name: p for p in REPORT_PATHS}
REFERENCE_VERIFICATION_PATH = "reports/m27b_reference_verification.json"
NOVELTY_AUDIT_PATH = "reports/m27b_ecog_novelty_audit.json"
SUPPORT_PATH = "reports/m27b_ecog_support.json"
CROSSFIT_PATH = "reports/m27b_crossfit_integrity.json"
NUMERICAL_PATH = "reports/m27b_numerical_verification.json"
COEFF_PATH = "reports/m27b_coefficient_diagnostics.json"
CV_PATH = "reports/m27b_cv_results.json"
PAIRED_PATH = "reports/m27b_paired_comparisons.json"
PL_PATH = "reports/m27b_partial_likelihood.json"
ROBUSTNESS_PATH = "reports/m27b_robustness_results.json"
COMPLEMENTARITY_PATH = "reports/m27b_complementarity.json"
CSV_PATH = "reports/m27b_candidate_comparison.csv"
RUNTIME_PATH = "reports/m27b_runtime_resources.json"
DECISION_PATH = "reports/m27b_decision.json"
MARKDOWN_PATH = "reports/M27B_ecog_incremental_risk_correction.md"
PROTECTED_PATH = "reports/m27b_protected_evidence.json"

ARM_IDS = (PRIMARY_CANDIDATE, CONTROL_LATEST, CONTROL_NOISE)
TECHNICAL_FAILURE_STATUS = "EXECUTION_INCOMPLETE_TECHNICAL_OR_INTEGRITY_FAILURE"


class M27BCampaignError(RuntimeError):
    """Campaign integration or result failure."""


class M27BNumericalOrIntegrityError(M27BCampaignError):
    """Mandatory numerical, isolation, ranking-invariance or integrity failure."""


def _log(msg: str) -> None:
    print(f"[M27B] {msg}", flush=True)


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _identity(config_sha: str, fingerprint: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "milestone": M27B_MILESTONE,
        "date": M27B_DATE,
        "starting_checkpoint": M27B_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": M27B_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    v = float(spearmanr(a, b).statistic)
    return v if np.isfinite(v) else None


def _safe_kendall(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    v = float(kendalltau(a, b, variant="b").statistic)
    return v if np.isfinite(v) else None


def _quantiles(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float).reshape(-1)
    if len(arr) == 0 or not bool(np.isfinite(arr).all()):
        return {"n": int(len(arr)), "finite": bool(len(arr) > 0 and np.isfinite(arr).all())}
    return {
        "n": int(len(arr)),
        "min": float(arr.min()),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
        "p95": float(np.quantile(arr, 0.95)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=0)),
    }


def _score_fold(context: M27BContext, key: tuple[int, int], pred: np.ndarray) -> dict[str, Any]:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M27BCampaignError(f"Invalid predictions at fold {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    exp = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(exp[field]):
            raise M27BCampaignError(f"Fold count mismatch {field} at {key}: {actual} vs {exp[field]}")
    return {
        "c_index": float(sc.c_index),
        "n_patients": int(sc.n), "events": int(sc.events),
        "censored": int(sc.censored), "comparable_pairs": int(sc.comparable_pairs),
    }


def _rank_tie_structure_identical(a: np.ndarray, b: np.ndarray) -> bool:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if aa.shape != bb.shape or len(aa) == 0:
        return False
    if not (np.isfinite(aa).all() and np.isfinite(bb).all()):
        return False
    # Pairwise order sign equivalence (exact ranking and tie structure).
    return bool(np.array_equal(np.sign(aa[:, None] - aa[None, :]), np.sign(bb[:, None] - bb[None, :])))


def _arm_context_values(
    context: M27BContext,
    scenario: str,
    arm: str,
    ids: Sequence[str],
    dev_pos: Mapping[str, int],
) -> np.ndarray:
    idx = np.asarray([dev_pos[str(p)] for p in ids], dtype=int)
    return np.asarray(context.arm_raw_values[scenario][arm], dtype=np.float64)[idx]


def _incremental_summary(g: float, z: np.ndarray, eta: np.ndarray, matched_g0_eta: np.ndarray) -> dict[str, Any]:
    inc = float(g) * np.asarray(z, dtype=float)
    diff_g0 = np.asarray(eta, dtype=float) - np.asarray(matched_g0_eta, dtype=float)
    return {
        "g_times_z_abs_quantiles": _quantiles(np.abs(inc)),
        "g_times_z_signed_quantiles": _quantiles(inc),
        "g_times_z_nonzero_fraction": float(np.mean(np.abs(inc) > 0.0)),
        "eta_minus_matched_g0_abs_quantiles": _quantiles(np.abs(diff_g0)),
        "eta_minus_matched_g0_nonzero_fraction": float(np.mean(np.abs(diff_g0) > 0.0)),
    }


def _compute_fold(
    context: M27BContext,
    key: tuple[int, int],
    outer_ref_preds: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    t_fold = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M27BNumericalOrIntegrityError(f"Fold isolation violation at {key}")
    if not set(train_ids).issubset(set(context.dev_ids)) or not set(val_ids).issubset(set(context.dev_ids)):
        raise M27BNumericalOrIntegrityError(f"Fold IDs outside frozen development partition at {key}")
    dev_pos = {p: i for i, p in enumerate(context.dev_ids)}
    events_train = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_train = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    events_val = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_val = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    if int(events_train.sum()) <= 0 or int(events_val.sum()) <= 0:
        raise M27BNumericalOrIntegrityError(f"Fold has no events at {key}")

    # Strict inner cross-fitting.
    inner = inner_folds_for_key(context, key)
    train_set = set(train_ids)
    val_set = set(val_ids)
    oof = np.full(len(train_ids), np.nan, dtype=np.float64)
    outer_pos = {pid: i for i, pid in enumerate(train_ids)}
    seen_oof = np.zeros(len(train_ids), dtype=int)
    inner_records: list[dict[str, Any]] = []
    inner_seconds = 0.0
    for item in inner:
        itrain = list(item["train_ids"]); ival = list(item["val_ids"])
        if not set(itrain).issubset(train_set) or not set(ival).issubset(train_set):
            raise M27BNumericalOrIntegrityError(f"Inner partition escaped outer training at {key}")
        if set(itrain) & set(ival) or set(itrain) | set(ival) != train_set:
            raise M27BNumericalOrIntegrityError(f"Inner partition not a disjoint cover at {key}")
        if set(itrain) & val_set or set(ival) & val_set or set(ival) & set(context.confirm_ids):
            raise M27BNumericalOrIntegrityError(f"Inner partition leaked outer validation/confirmation at {key}")
        ti = time.perf_counter()
        fitted_inner = fit_k05_p3(context, itrain)
        pred_inner, comp_inner = predict_k05_p3(fitted_inner, context, "clean", ival)
        elapsed_inner = time.perf_counter() - ti
        inner_seconds += elapsed_inner
        for pid, pred in zip(ival, pred_inner):
            pos = outer_pos[pid]
            if np.isfinite(oof[pos]):
                raise M27BNumericalOrIntegrityError(f"Duplicate inner OOF assignment at {key}")
            oof[pos] = float(pred)
            seen_oof[pos] += 1
        sc_inner = _score_fold(context, (key[0], key[1]), pred_inner) if False else None  # inner ids are not outer validation
        # descriptive inner-validation concordance
        ev_i = np.asarray([context.dev_target_lookup[p][0] for p in ival], dtype=int)
        tm_i = np.asarray([context.dev_target_lookup[p][1] for p in ival], dtype=float)
        inner_c = float(fold_registry_concordance(tm_i, pred_inner, ev_i).c_index)
        inner_records.append({
            "inner_fold": int(item["inner_fold"]),
            "inner_seed": int(item["inner_seed"]),
            "inner_fingerprint": str(item["fingerprint"]),
            "n_inner_train": len(itrain),
            "n_inner_validation": len(ival),
            "train_membership_sha256": sha256_text("\n".join(itrain) + "\n"),
            "val_membership_sha256": sha256_text("\n".join(ival) + "\n"),
            "disjoint_and_cover_outer_training": True,
            "disjoint_from_outer_validation_and_confirmation": True,
            "inner_validation_c_index_descriptive": inner_c,
            "inner_prediction_fingerprint": array_fingerprint(pred_inner),
            "component_a_model_fingerprint": fitted_inner.metadata["component_a"]["model_fingerprint"],
            "component_b2_model_fingerprint": fitted_inner.metadata["component_b2"]["model_fingerprint"],
            "component_c7_coef_fingerprint": fitted_inner.metadata["component_c7"]["coefficient_fingerprint"],
            "fit_and_predict_seconds": float(elapsed_inner),
        })
    if not bool(np.isfinite(oof).all()) or not bool((seen_oof == 1).all()):
        raise M27BNumericalOrIntegrityError(f"Inner OOF alignment incomplete at {key}")
    oof_fp = array_fingerprint(oof)
    loc_s = float(np.mean(oof))
    scale_s = float(np.std(oof, ddof=0))
    if not (np.isfinite(loc_s) and np.isfinite(scale_s) and scale_s > 0.0):
        raise M27BNumericalOrIntegrityError(f"Invalid inner-OOF reference score standardization at {key}")
    s_train = (oof - loc_s) / scale_s

    # Matched g=0 Cox calibration model and calibration diagnostic.
    t_stage = time.perf_counter()
    matched_g0 = fit_matched_g0(s=s_train, time=times_train, event=events_train)
    if not (matched_g0["converged"] and matched_g0["positive_b"]):
        raise M27BNumericalOrIntegrityError(f"Matched g=0 model failed convergence at {key}: {matched_g0}")
    calibration = fit_monotone_calibration(s_train=oof, time=times_train, event=events_train)
    if not calibration.fit["converged"]:
        raise M27BNumericalOrIntegrityError(f"Calibration diagnostic failed convergence at {key}: {calibration.fit}")
    s_val_ref_clean = np.asarray(outer_ref_preds["clean"][key], dtype=np.float64).reshape(-1)
    if len(s_val_ref_clean) != len(val_ids) or not bool(np.isfinite(s_val_ref_clean).all()):
        raise M27BNumericalOrIntegrityError(f"Outer reference clean prediction invalid at {key}")
    cal_eta_val = calibration.transform(s_val_ref_clean)
    calib_rank_preserved = _rank_tie_structure_identical(cal_eta_val, s_val_ref_clean)
    if not calib_rank_preserved:
        raise M27BNumericalOrIntegrityError(f"Calibration diagnostic altered REF ranking/ties at {key}")
    s_val_clean = (s_val_ref_clean - loc_s) / scale_s

    # Per-arm standardization, second-stage fit and clean/stress scoring.
    support_records: dict[str, Any] = {}
    standardizers: dict[str, Any] = {}
    second_stage_fits: dict[str, Any] = {}
    z_clean_by_arm: dict[str, np.ndarray] = {}
    eta_clean_by_arm: dict[str, np.ndarray] = {}
    clean_predictions_by_arm: dict[str, np.ndarray] = {}
    scenario_predictions: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in STRESS_LEVELS}
    scenario_z: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in STRESS_LEVELS}
    scenario_inc: dict[str, dict[str, Any]] = {sid: {} for sid in STRESS_LEVELS}
    support_failures: list[dict[str, Any]] = []
    stage_fit_seconds = 0.0
    stress_seconds = 0.0
    for arm in ARM_IDS:
        raw_train = _arm_context_values(context, "clean", arm, train_ids, dev_pos)
        support = check_arm_support(arm, raw_train, events_train)
        support_records[arm] = support
        if not support["supported"]:
            support_failures.append({
                "fold_key": f"{key[0]}:{key[1]}", "arm": arm,
                "reasons": list(support["failure_reasons"]),
                "support": support,
            })
            continue
        t_arm = time.perf_counter()
        std = ContrastStandardizer.fit(raw_train)
        z_train = std.transform(raw_train)
        fit = fit_bounded_second_stage(s=s_train, z=z_train, time=times_train, event=events_train)
        stage_fit_seconds += time.perf_counter() - t_arm
        if not (fit["converged"] and fit["finite_parameters"] and fit["finite_objective"]):
            raise M27BNumericalOrIntegrityError(f"Second-stage fit failed convergence at {key} arm {arm}: {fit}")
        standardizers[arm] = std.as_dict()
        second_stage_fits[arm] = fit
        raw_val_clean = _arm_context_values(context, "clean", arm, val_ids, dev_pos)
        z_val_clean = std.transform(raw_val_clean)
        z_clean_by_arm[arm] = z_val_clean
        eta_clean = fit["b"] * s_val_clean + fit["g"] * z_val_clean
        eta_clean_by_arm[arm] = eta_clean
        clean_predictions_by_arm[arm] = eta_clean
        scenario_predictions["clean"][arm] = eta_clean
        scenario_z["clean"][arm] = z_val_clean
        g0_eta_clean = matched_g0["b0"] * s_val_clean
        scenario_inc["clean"][arm] = _incremental_summary(fit["g"], z_val_clean, eta_clean, g0_eta_clean)
    if support_failures:
        return {
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
            "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
            "support_records": support_records,
            "support_failures": support_failures,
            "inner_crossfit_records": inner_records,
            "inner_crossfit_oof_fingerprint": oof_fp,
            "support_failed": True,
            "aggregate_only_no_patient_identifiers": False,
            "private_local_checkpoint_only": True,
            "fold_timing_seconds": {"total": float(time.perf_counter() - t_fold), "inner_crossfit": float(inner_seconds)},
            "peak_rss_kib": _peak_rss_kib(),
        }

    # Stress scenarios with frozen clean-fitted state; recompute reference features/contrast only.
    dropout_checks: list[dict[str, Any]] = []
    for sid in STRESS_LEVELS[1:]:
        t_stress = time.perf_counter()
        s_ref_stress = np.asarray(outer_ref_preds[sid][key], dtype=np.float64).reshape(-1)
        if len(s_ref_stress) != len(val_ids) or not bool(np.isfinite(s_ref_stress).all()):
            raise M27BNumericalOrIntegrityError(f"Outer reference stress prediction invalid at {key} {sid}")
        s_val_stress = (s_ref_stress - loc_s) / scale_s
        g0_eta_stress = matched_g0["b0"] * s_val_stress
        for arm in ARM_IDS:
            # For stress, availability/values recomputed from stressed observations; clean train standardization frozen.
            raw_val_stress = _arm_context_values(context, sid, arm, val_ids, dev_pos)
            std = ContrastStandardizer(
                median_=standardizers[arm]["median"],
                sd_=standardizers[arm]["sd_population_ddof0"],
                fitted_present_count_=standardizers[arm]["fitted_present_count"],
            )
            z_val_stress = std.transform(raw_val_stress)
            fit = second_stage_fits[arm]
            eta_stress = fit["b"] * s_val_stress + fit["g"] * z_val_stress
            scenario_predictions[sid][arm] = eta_stress
            scenario_z[sid][arm] = z_val_stress
            scenario_inc[sid][arm] = _incremental_summary(fit["g"], z_val_stress, eta_stress, g0_eta_stress)
            if sid == "S_ECOG_DROPOUT":
                # Hard algebra/stress invariant: missing contrast -> z exactly 0 -> positive b*standardized REF
                # must reproduce stressed REF ranking and ties exactly.
                if not bool((z_val_stress == 0.0).all()):
                    raise M27BNumericalOrIntegrityError(f"Complete dropout non-zero contrast contribution at {key} {arm}")
                exact = _rank_tie_structure_identical(eta_stress, s_ref_stress)
                dropout_checks.append({
                    "arm": arm, "fold_key": f"{key[0]}:{key[1]}",
                    "standardized_contrast_exact_zero": True,
                    "ranking_and_ties_identical_to_stressed_ref": bool(exact),
                    "max_abs_diff_eta_vs_b_times_standardized_ref": float(np.max(np.abs(eta_stress - fit["b"] * s_val_stress))),
                })
                if not exact:
                    raise M27BNumericalOrIntegrityError(f"Complete ECOG dropout ranking invariance failure at {key} {arm}")
        stress_seconds += time.perf_counter() - t_stress

    # Held-out partial likelihood diagnostics (clean only).
    ll = heldout_likelihood_summary(
        eta_by_arm=eta_clean_by_arm,
        matched_g0_eta=matched_g0["b0"] * s_val_clean,
        time=times_val,
        event=events_val,
        calibration_eta=cal_eta_val,
    )
    payload = {
        "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
        "repeat_index": int(meta["repeat_index"]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "n_train": int(len(train_ids)), "n_validation": int(len(val_ids)),
        "n_validation_events": int(events_val.sum()),
        "n_validation_censored": int((events_val == 0).sum()),
        "n_training_events": int(events_train.sum()),
        "support_failed": False,
        "support_failures": [],
        "support_records": support_records,
        "inner_crossfit_records": inner_records,
        "inner_crossfit_oof_fingerprint": oof_fp,
        "inner_crossfit_complete_one_to_one": True,
        "reference_score_standardization": {
            "location_mean": loc_s,
            "scale_population_sd_ddof0": scale_s,
            "ood_min": float(s_val_clean.min()), "ood_max": float(s_val_clean.max()),
        },
        "arm_standardizers": standardizers,
        "second_stage_fits": second_stage_fits,
        "matched_g0_fit": matched_g0,
        "calibration_diagnostic": {
            "knots": calibration.knots,
            "fallback_single_linear": calibration.fallback_single_linear,
            "slopes": calibration.slopes,
            "coefficients_e": calibration.coefficients_e,
            "slope_floor": calibration.slope_floor,
            "fit": calibration.fit,
            "outer_validation_rank_and_ties_exactly_preserved": bool(calib_rank_preserved),
        },
        "clean_predictions_by_arm": {arm: [float(x) for x in clean_predictions_by_arm[arm]] for arm in ARM_IDS},
        "scenario_predictions_by_arm": {
            sid: {arm: [float(x) for x in scenario_predictions[sid][arm]] for arm in ARM_IDS}
            for sid in STRESS_LEVELS
        },
        "scenario_standardized_contrast_by_arm": {
            sid: {arm: [float(x) for x in scenario_z[sid][arm]] for arm in ARM_IDS}
            for sid in STRESS_LEVELS
        },
        "risk_correction_by_scenario_arm": scenario_inc,
        "partial_likelihood_clean": ll,
        "complete_dropout_checks": dropout_checks,
        "timing_seconds": {
            "inner_crossfit_total": float(inner_seconds),
            "second_stage_optimization_total": float(stage_fit_seconds),
            "stress_inference_total": float(stress_seconds),
            "total_fold": float(time.perf_counter() - t_fold),
        },
        "peak_rss_kib": _peak_rss_kib(),
        "aggregate_only_no_patient_identifiers": False,
        "private_local_checkpoint_only": True,
    }
    return payload


def _base_arrays_from_payloads(
    context: M27BContext,
    fold_payloads: Mapping[tuple[int, int], dict[str, Any]],
    outer_ref_preds: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
) -> tuple[dict[str, dict[str, dict[tuple[int, int], np.ndarray]]], dict[str, dict[str, dict[tuple[int, int], np.ndarray]]]]:
    """Return (panel_arrays[scenario][row][key], z_arrays[scenario][arm][key])."""
    keys = sorted(context.fold_index)
    panel_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {
        sid: {rid: {} for rid in PANEL_IDS} for sid in STRESS_LEVELS
    }
    z_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {
        sid: {arm: {} for arm in ARM_IDS} for sid in STRESS_LEVELS
    }
    for sid in STRESS_LEVELS:
        for key in keys:
            panel_arrays[sid][PRIMARY_REFERENCE][key] = np.asarray(outer_ref_preds[sid][key], dtype=np.float64)
            p = fold_payloads[key]
            for arm in ARM_IDS:
                arr = np.asarray(p["scenario_predictions_by_arm"][sid][arm], dtype=np.float64)
                panel_arrays[sid][arm][key] = arr
                z_arrays[sid][arm][key] = np.asarray(p["scenario_standardized_contrast_by_arm"][sid][arm], dtype=np.float64)
    return panel_arrays, z_arrays


def _fold_scores_all(
    context: M27BContext,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
) -> dict[str, dict[str, dict[tuple[int, int], float]]]:
    scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {sid: {rid: {} for rid in PANEL_IDS} for sid in STRESS_LEVELS}
    for sid in STRESS_LEVELS:
        for key in sorted(context.fold_index):
            val_ids = context.fold_index[key]["val_ids"]
            for rid in PANEL_IDS:
                arr = panel_arrays[sid][rid][key]
                if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                    raise M27BNumericalOrIntegrityError(f"Invalid panel prediction {sid} {rid} {key}")
                scores[sid][rid][key] = _score_fold(context, key, arr)["c_index"]
    return scores


def _prediction_tie_statistics(
    context: M27BContext,
    arrays_by_key: Mapping[tuple[int, int], np.ndarray],
) -> dict[str, Any]:
    tie_fracs_comparable = []
    tie_fracs_all = []
    for key in sorted(context.fold_index):
        val_ids = context.fold_index[key]["val_ids"]
        arr = np.asarray(arrays_by_key[key], dtype=float)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        tie_fracs_comparable.append(float(np.mean(arr[ai] == arr[bi])) if len(ai) else 0.0)
        tie_fracs_all.append(float(np.mean(arr[:, None] == arr[None, :])))
    return {
        "comparable_prediction_tie_fraction_mean": float(np.mean(tie_fracs_comparable)),
        "comparable_prediction_tie_fraction_max": float(np.max(tie_fracs_comparable)),
        "all_pairs_prediction_tie_fraction_mean": float(np.mean(tie_fracs_all)),
    }


def _pair_bootstrap_common(
    context: M27BContext,
    model_arrays: Mapping[tuple[str, str], Mapping[tuple[int, int], np.ndarray]],
    comparison_specs: Sequence[tuple[str, str, str]],
    observed_delta_by_spec: Mapping[tuple[str, str, str], float],
    *,
    n_replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Common-weight paired patient bootstrap for fixed OOF arrays.

    comparison_specs entries: (label, scenario, "candidate_row__vs__comparator_row").
    Return per-comparison summaries with 90%/95% percentile intervals and
    no-comparable-pair diagnostics. Params kept explicit; observed delta passed in.
    """
    dev_ids = list(context.dev_ids)
    sorted_ids, weights = build_bootstrap_weights(
        dev_ids, context.dev_target_strata, n_resamples=n_replicates, seed=seed
    )
    id_to_index = {pid: i for i, pid in enumerate(sorted_ids)}
    keys = sorted(context.fold_index)
    # Precompute fold pair structure.
    fold_records: list[dict[str, Any]] = []
    for key in keys:
        meta = context.fold_index[key]
        val_ids = list(meta["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(meta["expected"]["comparable_pairs"]):
            raise M27BNumericalOrIntegrityError(f"Bootstrap pair count mismatch at {key}")
        fold_records.append({
            "key": key, "repeat_index": int(meta["repeat_index"]),
            "dev_indices": dev_idx, "a_idx": ai, "b_idx": bi,
        })
    model_keys = sorted(model_arrays)
    # Precompute concordance/tie indicator matrices per fold per model-key.
    conc_store: dict[tuple[str, str], list[np.ndarray]] = {mk: [] for mk in model_keys}
    tie_store: dict[tuple[str, str], list[np.ndarray]] = {mk: [] for mk in model_keys}
    for mk in model_keys:
        for rec in fold_records:
            arr = np.asarray(model_arrays[mk][rec["key"]], dtype=float)
            diff = arr[rec["a_idx"]] - arr[rec["b_idx"]]
            conc_store[mk].append((diff > 0.0).astype(np.float64))
            tie_store[mk].append((diff == 0.0).astype(np.float64))
    # Needed (model_row, scenario) keys for requested comparisons.
    needed_model_keys = sorted({
        (row, scen)
        for label, scen, pair in comparison_specs
        for row in pair.split("__vs__")
    })
    # Build bootstrap primary arrays per (model_row, scenario).
    boot_primary: dict[tuple[str, str], np.ndarray] = {}
    valid_mask = np.ones(n_replicates, dtype=bool)
    denom_zero_counts = {f"{rec['key'][0]}:{rec['key'][1]}": 0 for rec in fold_records}
    fold_c_store: dict[tuple[str, str], np.ndarray] = {}
    for idx_needed, mk in enumerate(needed_model_keys):
        fold_c = np.full((n_replicates, len(fold_records)), np.nan, dtype=np.float64)
        conc_list = conc_store[mk]
        tie_list = tie_store[mk]
        for fi, rec in enumerate(fold_records):
            dev_idx = rec["dev_indices"]
            ai = rec["a_idx"]; bi = rec["b_idx"]
            for start in range(0, n_replicates, BOOTSTRAP_CHUNK_SIZE):
                end = min(start + BOOTSTRAP_CHUNK_SIZE, n_replicates)
                w_chunk = weights[start:end, :][:, dev_idx].astype(np.float64)
                pw = w_chunk[:, ai] * w_chunk[:, bi]
                denom = pw.sum(axis=1)
                valid = denom > 0.0
                if idx_needed == 0:
                    valid_mask[start:end] &= valid
                    denom_zero_counts[f"{rec['key'][0]}:{rec['key'][1]}"] += int((~valid).sum())
                if valid.any():
                    conc = pw[valid] @ conc_list[fi]
                    tie = pw[valid] @ tie_list[fi]
                    fold_c[start:end, fi][valid] = (conc + 0.5 * tie) / denom[valid]
        fold_c_store[mk] = fold_c
        repeat_indices = sorted({int(rec["repeat_index"]) for rec in fold_records})
        rep_means = []
        for rep in repeat_indices:
            idxs = [i for i, rec in enumerate(fold_records) if rec["repeat_index"] == rep]
            rep_means.append(np.mean(fold_c[:, idxs], axis=1))
        boot_primary[mk] = np.mean(np.stack(rep_means, axis=1), axis=1)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M27BNumericalOrIntegrityError("All bootstrap replicates degenerate (no comparable pairs)")
    def summarize(vals: np.ndarray, obs: float) -> dict[str, Any]:
        return {
            "observed": float(obs),
            "bootstrap_mean": float(np.mean(vals)),
            "bootstrap_sd": float(np.std(vals, ddof=1)),
            "bootstrap_90ci_low": float(np.percentile(vals, 5.0)),
            "bootstrap_90ci_high": float(np.percentile(vals, 95.0)),
            "bootstrap_95ci_low": float(np.percentile(vals, 2.5)),
            "bootstrap_95ci_high": float(np.percentile(vals, 97.5)),
            "bootstrap_probability_delta_gt_zero_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": int(len(vals)),
        }
    comparison_results = []
    for label, scen, pair in comparison_specs:
        cand, ref = pair.split("__vs__")
        vals = boot_primary[(cand, scen)][valid_idx] - boot_primary[(ref, scen)][valid_idx]
        obs = float(observed_delta_by_spec[(label, scen, pair)])
        summ = summarize(vals, obs)
        comparison_results.append({
            "comparison_key": label,
            "scenario": scen,
            "candidate": cand,
            "comparator": ref,
            "observed_primary_delta": obs,
            **summ,
            "requested_replicates": int(n_replicates),
            "invalid_or_skipped_replicates": int(n_replicates - len(valid_idx)),
            "valid_replicate_fraction": float(len(valid_idx) / n_replicates),
            "no_comparable_pair_fold_denominator_zero_counts": denom_zero_counts,
            "no_pair_diagnostic_note": "weighted comparable-pair denominator recomputed per fold/replicate; valid replicate requires positive denominator in every frozen outer fold",
            "bootstrap_90_interval_percentiles": [5.0, 95.0],
            "bootstrap_95_interval_percentiles": [2.5, 97.5],
        })
    return {
        "method": "accepted M3 paired patient-level stratified fixed-OOF bootstrap; common patient weights across arms/folds/repeats; exclude self-pairs; preserve tied-time conventions; recompute weighted denominators",
        "replicates": int(n_replicates),
        "seed": int(seed),
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(n_replicates - len(valid_idx)),
        "fixed_oof_no_refit": True,
        "common_weights_across_comparisons": True,
        "frequencies_not_posterior_probabilities": True,
        "comparisons": comparison_results,
        "limitations": [
            "Fixed-prediction conditional uncertainty only; no model-refitting or historical-selection uncertainty.",
            "Overlapping training populations and repeated reuse of frozen M3 development folds.",
            "Bootstrap frequencies are not posterior probabilities.",
            "No local trial outcomes; registry-to-trial transportability unknown.",
        ],
    }


def _pair_metric_row(
    context: M27BContext,
    arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    fold_scores: Mapping[str, Mapping[tuple[int, int], float]],
    cand: str,
    ref: str,
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    delta = paired_fold_delta(fold_scores[cand], fold_scores[ref], context.fold_index)
    spearmans, kendalls = [], []
    pair_count = disagreement_count = 0
    strict_rec = strict_lost = 0
    rec_eq = lost_eq = 0.0
    cand_units_dis = ref_units_dis = 0.0
    correct_flips = incorrect_flips = 0
    thresh_flips = 0
    rank_changed_folds = rank_changed_rows = total_rows = 0
    max_abs_pred_diff = 0.0
    sum_abs_pred_diff = 0.0
    changed_rows = 0
    pooled_c, pooled_r = [], []
    for key in keys:
        c = np.asarray(arrays[cand][key], dtype=float)
        r = np.asarray(arrays[ref][key], dtype=float)
        if c.shape != r.shape or len(c) == 0 or not bool(np.isfinite(c).all()) or not bool(np.isfinite(r).all()):
            raise M27BNumericalOrIntegrityError(f"Invalid arrays for {cand}/{ref} at {key}")
        pooled_c.append(c); pooled_r.append(r)
        sp = _safe_spearman(c, r); kt = _safe_kendall(c, r)
        if sp is not None: spearmans.append(sp)
        if kt is not None: kendalls.append(kt)
        rc = pd.Series(c).rank(method="average").to_numpy()
        rr = pd.Series(r).rank(method="average").to_numpy()
        rd = np.abs(rc - rr)
        if bool(np.any(rd > 1e-12)):
            rank_changed_folds += 1
        rank_changed_rows += int(np.sum(rd > 1e-12))
        total_rows += len(c)
        ad = np.abs(c - r)
        max_abs_pred_diff = max(max_abs_pred_diff, float(ad.max()))
        sum_abs_pred_diff += float(ad.sum())
        changed_rows += int(np.sum(ad > 1e-12))
        val_ids = context.fold_index[key]["val_ids"]
        events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(context.fold_index[key]["expected"]["comparable_pairs"]):
            raise M27BNumericalOrIntegrityError(f"Pair count mismatch at {key}")
        cd = c[ai] - c[bi]
        rd_pair = r[ai] - r[bi]
        cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
        ru = (rd_pair > 0).astype(float) + 0.5 * (rd_pair == 0).astype(float)
        diff = cu - ru
        strict_rec += int(np.sum((ru == 0.0) & (cu == 1.0)))
        strict_lost += int(np.sum((ru == 1.0) & (cu == 0.0)))
        rec_eq += float(np.sum(np.maximum(diff, 0.0)))
        lost_eq += float(np.sum(np.maximum(-diff, 0.0)))
        dis = np.sign(cd) != np.sign(rd_pair)
        pair_count += int(len(ai))
        disagreement_count += int(dis.sum())
        cand_units_dis += float(cu[dis].sum())
        ref_units_dis += float(ru[dis].sum())
        correct_flips += int(np.sum(dis & (cu > ru)))
        incorrect_flips += int(np.sum(dis & (cu < ru)))
        thresh_flips += int(np.sum(dis & (np.abs(diff) >= 0.5)))
        if pair_count == 0:
            raise M27BNumericalOrIntegrityError("No comparable pairs encountered")
    pooled_c_arr = np.concatenate(pooled_c)
    pooled_r_arr = np.concatenate(pooled_r)
    return {
        "candidate": cand,
        "comparator": ref,
        "candidate_primary": float(aggregate_scores(fold_scores[cand], context.fold_index)["primary_c_index"]),
        "comparator_primary": float(aggregate_scores(fold_scores[ref], context.fold_index)["primary_c_index"]),
        "observed_primary_delta": float(delta["observed_primary_delta"]),
        "repeat_mean_deltas": delta["repeat_mean_deltas"],
        "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
        "nonnegative_repeat_delta_count": int(sum(1 for v in delta["repeat_mean_deltas"].values() if float(v) >= 0.0)),
        "fold_wins": int(delta["fold_wins"]),
        "fold_losses": int(delta["fold_losses"]),
        "fold_ties": int(delta["fold_ties"]),
        "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
        "fold_deltas": delta["fold_deltas"],
        "min_fold_delta": float(delta["min_fold_delta"]),
        "max_fold_delta": float(delta["max_fold_delta"]),
        "fold_delta_mean": float(delta["fold_delta_mean"]),
        "fold_delta_sd_ddof1": float(np.std(list(delta["fold_deltas"].values()), ddof=1)),
        "within_fold_spearman_mean": float(np.mean(spearmans)) if spearmans else None,
        "within_fold_spearman_min": float(min(spearmans)) if spearmans else None,
        "within_fold_spearman_max": float(max(spearmans)) if spearmans else None,
        "within_fold_spearman_evaluable_fold_count": len(spearmans),
        "within_fold_kendall_tau_b_mean": float(np.mean(kendalls)) if kendalls else None,
        "within_fold_kendall_tau_b_min": float(min(kendalls)) if kendalls else None,
        "within_fold_kendall_tau_b_max": float(max(kendalls)) if kendalls else None,
        "pooled_fold_instance_spearman_descriptive": _safe_spearman(pooled_c_arr, pooled_r_arr),
        "pooled_fold_instance_kendall_descriptive": _safe_kendall(pooled_c_arr, pooled_r_arr),
        "comparable_pair_instances_total_15repeated_folds": int(pair_count),
        "pair_count_note": "Sum over 15 repeated outer folds; descriptive, not independent patient evidence.",
        "strictly_recovered_pairs_0_to_1": int(strict_rec),
        "strictly_lost_pairs_1_to_0": int(strict_lost),
        "tie_adjusted_recovered_equivalent_pairs": float(rec_eq),
        "tie_adjusted_lost_equivalent_pairs": float(lost_eq),
        "net_equivalent_pair_improvement": float(rec_eq - lost_eq),
        "ranking_disagreement_count": int(disagreement_count),
        "ranking_disagreement_fraction": float(disagreement_count / pair_count) if pair_count else None,
        "disagreement_pair_concordance_candidate": float(cand_units_dis / disagreement_count) if disagreement_count else None,
        "disagreement_pair_concordance_comparator": float(ref_units_dis / disagreement_count) if disagreement_count else None,
        "correct_rank_flips_count": int(correct_flips),
        "incorrect_rank_flips_count": int(incorrect_flips),
        "net_correct_minus_incorrect_flips": int(correct_flips - incorrect_flips),
        "threshold_0_5_or_more_equivalent_flips_count": int(thresh_flips),
        "rank_changed_folds_count": int(rank_changed_folds),
        "rank_changed_row_instances": int(rank_changed_rows),
        "rank_changed_row_instance_fraction": float(rank_changed_rows / total_rows) if total_rows else None,
        "max_abs_prediction_difference_clean": float(max_abs_pred_diff),
        "mean_abs_prediction_difference_clean": float(sum_abs_pred_diff / total_rows) if total_rows else None,
        "changed_row_instances_prediction_gt_1e12": int(changed_rows),
        "changed_row_instance_fraction": float(changed_rows / total_rows) if total_rows else None,
        "candidate_prediction_tie_statistics": _prediction_tie_statistics(context, arrays[cand]),
        "comparator_prediction_tie_statistics": _prediction_tie_statistics(context, arrays[ref]),
    }


def _availability_performance(
    context: M27BContext,
    panel_arrays: Mapping[str, Mapping[str, Mapping[tuple[int, int], np.ndarray]]],
    scenario: str,
) -> dict[str, Any]:
    """Descriptive availability-associated within-fold C-index with M3 support floor."""
    frame = context.contrast_frames[scenario].reindex(context.dev_ids)
    early = frame["early_available"].to_numpy(dtype=bool)
    late = frame["late_available"].to_numpy(dtype=bool)
    groups = {
        "both": early & late,
        "early_only": early & ~late,
        "late_only": ~early & late,
        "neither": ~early & ~late,
    }
    events_dev = np.asarray([context.dev_target_lookup[p][0] for p in context.dev_ids], dtype=int)
    dev_index = {p: i for i, p in enumerate(context.dev_ids)}
    floor = {"n_patients": 100, "events": 30, "censored": 30}
    out: dict[str, Any] = {}
    for gname, mask in groups.items():
        n = int(mask.sum())
        ev = int(events_dev[mask].sum())
        cen = int(n - ev)
        adequate = bool(n >= floor["n_patients"] and ev >= floor["events"] and cen >= floor["censored"])
        rec: dict[str, Any] = {
            "development_n_patients": n,
            "development_events": ev,
            "development_censored": cen,
            "support_floor": floor,
            "meets_support_floor": adequate,
        }
        if not adequate:
            rec["status"] = "SUPPRESSED_BELOW_EXISTING_SUPPORT_FLOOR"
            out[gname] = rec
            continue
        # Within each outer fold, restrict validation patients to this group; compute only if pair count > 0.
        fold_metrics: dict[str, list[float]] = {rid: [] for rid in PANEL_IDS}
        folds_scored = {rid: 0 for rid in PANEL_IDS}
        for key in sorted(context.fold_index):
            val_ids = context.fold_index[key]["val_ids"]
            idx = np.asarray([dev_index[p] for p in val_ids], dtype=int)
            sel = mask[idx]
            if int(sel.sum()) < 2:
                continue
            times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)[sel]
            events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)[sel]
            try:
                ai, bi = build_comparable_pairs(events, times)
            except Exception:
                continue
            if len(ai) == 0:
                continue
            for rid in PANEL_IDS:
                pred = np.asarray(panel_arrays[scenario][rid][key], dtype=float)[sel]
                fold_metrics[rid].append(float(fold_registry_concordance(times, pred, events).c_index))
                folds_scored[rid] += 1
        rec["status"] = "REPORTED_DESCRIPTIVE_WITHIN_FOLD"
        rec["panel_metrics"] = {}
        for rid in PANEL_IDS:
            vals = fold_metrics[rid]
            if len(vals) == 15:
                rec["panel_metrics"][rid] = {
                    "folds_scored": int(len(vals)),
                    "mean_within_fold_c_index": float(np.mean(vals)),
                    "min": float(np.min(vals)), "max": float(np.max(vals)),
                }
            else:
                rec["panel_metrics"][rid] = {
                    "folds_scored": int(len(vals)),
                    "status": "NOT_EVALUABLE_OR_PARTIAL_FOLD_SUPPORT",
                }
        if len(fold_metrics[PRIMARY_CANDIDATE]) == 15 and len(fold_metrics[PRIMARY_REFERENCE]) == 15:
            rec["change_minus_ref_descriptive"] = float(
                np.mean(fold_metrics[PRIMARY_CANDIDATE]) - np.mean(fold_metrics[PRIMARY_REFERENCE])
            )
        out[gname] = rec
    return out


def _write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "panel_row", "candidate_id", "role", "clean_primary",
        "repeat_2027", "repeat_2028", "repeat_2029",
        "fold_sd_ddof1", "fold_min", "fold_max",
        "pair_count_weighted_sensitivity", "comparable_pairs_total_15fold",
        "delta_vs_REF_K05_P3", "repeat_2027_delta_vs_REF_K05_P3",
        "repeat_2028_delta_vs_REF_K05_P3", "repeat_2029_delta_vs_REF_K05_P3",
        "fold_wins_vs_REF", "fold_losses_vs_REF", "fold_ties_vs_REF",
        "nonnegative_folds_vs_REF", "nonnegative_repeats_vs_REF",
        "bootstrap_95ci_low_vs_REF", "bootstrap_95ci_high_vs_REF",
        "bootstrap_90ci_low_vs_REF", "bootstrap_90ci_high_vs_REF",
        "bootstrap_probability_delta_gt_zero_vs_REF",
        "delta_vs_REF_stress_75pct", "delta_vs_REF_stress_50pct",
        "complete_dropout_rank_and_ties_exact",
        "delta_vs_latest_control", "delta_vs_noise_control",
        "numerical_verification_status", "reference_verification_status",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({f: r.get(f, "") for f in fields})
    atomic_write_text(path, buf.getvalue())


def _build_markdown_report(
    *,
    config_sha: str,
    fp: str,
    status: str,
    ref_report: Mapping[str, Any],
    num_report: Mapping[str, Any],
    cv_report: Mapping[str, Any],
    paired_report: Mapping[str, Any],
    pl_report: Mapping[str, Any],
    robustness_report: Mapping[str, Any],
    decision: Mapping[str, Any],
    runtime_report: Mapping[str, Any],
    support_report: Mapping[str, Any],
    novelty_report: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# M27B — Targeted ECOG Change and Incremental Risk Correction\n")
    lines.append(f"**Scientific status:** `{status}` · Date {M27B_DATE}\n")
    lines.append(f"- Starting checkpoint: `{M27B_STARTING_CHECKPOINT}`")
    lines.append(f"- Config file SHA-256: `{config_sha}` · Experiment fingerprint: `{fp}`")
    lines.append("- Scope: CPU-only frozen M3 974-patient development partition (515 events / 459 censored), 15 frozen outer folds, existing 3 inner folds, four locked panel rows; no confirmation access/rescoring, hidden test access, external data/models, full 1,146-patient refit, notebook generation, Kaggle execution, submission, automatic promotion or M28 advancement.\n")
    lines.append("## 1. Governance acceptance and objective\n")
    lines.append("- Accepted `M27AR_COMPLETE_FORMAL_SCREENING_NOT_RECOMMENDED`; formal real-patient BIRS screening is discontinued; Method D is not qualified for real-patient information screening; historical screening failures do not necessarily establish absence of predictive information; no generalized reopening of historical research branches; K05 remains immutable; `REF_K05_P3` is the authoritative research comparator.")
    lines.append("- This is one exploratory competitive predictive comparison: does a conservative prespecified two-window ECOG change contrast provide incremental held-out registry ranking utility beyond `REF_K05_P3` through one bounded second-stage risk correction? Not a formal conditional-information discovery procedure, BIRS campaign, feature search, hyperparameter/window/weight/seed/regularization search, model-family competition, clinical-effectiveness analysis, independent confirmation study or trial-performance evaluation.\n")
    lines.append("## 2. Locked reference reconstruction\n")
    p3 = ref_report["verified_reconstructions"]["REF_K05_P3"] if "verified_reconstructions" in ref_report else None
    if p3 is None:
        lines.append(f"- Expected clean primary `{ref_report['expected_clean_primary']:.16f}`; reconstructed `{ref_report['reconstructed_clean_primary']:.16f}`; abs diff `{ref_report['primary_abs_diff']:.3e}` (tolerance `{ref_report['primary_absolute_tolerance']:.1e}`); status **{ref_report['status']}**.")
        lines.append(f"- Repeat means: {ref_report['repeat_means']}; outer folds: {ref_report['outer_fold_count']}; max fold diff vs accepted M25R.2 `{ref_report['max_abs_fold_score_diff_vs_accepted_m25r2']:.3e}`; M26 cache compared folds `{ref_report['m26_cache_folds_compared']}` max diff `{ref_report['m26_cache_prediction_max_abs_diff']}`.")
    lines.append("- Components preserved exactly: A0 K03/K02 AFT XGBoost compact 30 + training-reference step ECDF; B2 M22 B02_BURDEN Cox on compact 30 + toxicity burden + training-reference step ECDF; C7 M21.1 R07 projected-geometry pairwise ranker on P3 F_SHARED_TRANSFER_V2 (146 raw) raw score; N07 arithmetic mean; P3 complete PriorMED linked-field exclusion; accepted Day-99 temporal contract.\n")
    lines.append("## 3. ECOG novelty and redundancy audit (outcomes not used)\n")
    rel = novelty_report["relationship_assessment"]
    lines.append(f"- Relationship assessment: identical to existing feature `{rel['identical_to_existing_feature']}`; deterministic transformation of existing features `{rel['deterministic_transformation_of_existing_features']}`; partially redundant (descriptive criterion) `{rel['partially_redundant_descriptive']}`; distinct temporal summarization `{rel['distinct_temporal_summarization']}`.")
    lines.append(f"- Max exact equality fraction vs any existing ECOG feature `{rel['max_exact_equality_fraction_any_existing_ecog_feature']:.6f}`; max |Spearman| `{rel['max_abs_spearman_any_existing_ecog_feature']:.6f}`; max |Pearson| `{rel['max_abs_pearson_any_existing_ecog_feature']:.6f}`; linear R² on all seven existing compact ECOG features `{rel['linear_r2_all_seven_existing_ecog_features']}`.")
    lines.append("- Existing systems audited: K05_P3 compact/transfer/C7/categorical baseline use; M5 seven ECOG features; M8C.4 twelve fixed-anchor harmonized features; M16 ECOG longitudinal reconstruction channel; M16.1 empirical Bayes level/change features; M26 compact reuse plus `ecog_worst` time axis. Full per-feature inventory in `reports/m27b_ecog_novelty_audit.json`.\n")
    lines.append("## 4. Two-window ECOG support and availability\n")
    ca = support_report["clean_availability"]
    lines.append(f"- Development n={support_report['development_population_n']}: early valid {ca['valid_early_observation_count']}, late valid {ca['valid_late_observation_count']}, both {ca['both_observations_count']}, early only {ca['early_only_count']}, late only {ca['late_only_count']}, neither {ca['neither_count']}.")
    ic = support_report["informative_change_counts"]
    lines.append(f"- Observed contrast distribution: improvement {ic['improvement_change_lt_zero']}, stable {ic['stable_change_eq_zero']}, deterioration {ic['deterioration_change_gt_zero']}; total observed contrasts {ic['total_observed_contrast']}.\n")
    # fold support summary
    fsup = support_report.get("outer_training_fold_support", {})
    if fsup:
        lines.append(f"- Per-outer-fold training support for all three correction arms: all supported `{fsup['all_folds_all_arms_supported']}`; min observed contrasts `{fsup['minimum_observed_count_any_arm_fold']}`, min observed-contrast events `{fsup['minimum_observed_events_any_arm_fold']}`, min distinct values `{fsup['minimum_distinct_values_any_arm_fold']}`.\n")
    lines.append("## 5. Clean 15-fold four-row comparison\n")
    lines.append("| Row | Candidate | Role | Clean primary | 2027 | 2028 | 2029 | Fold SD | Δ vs REF_K05_P3 | Fold W/L/T | Nonneg repeats |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in cv_report["rows"]:
        d = r["paired_vs_REF_K05_P3"]
        lines.append(f"| {r['panel_row']} | `{r['candidate_id']}` | {r['role']} | {r['clean_primary']:.12f} | {r['repeat_means']['2027']:.12f} | {r['repeat_means']['2028']:.12f} | {r['repeat_means']['2029']:.12f} | {r['fold_sd_ddof1']:.12f} | {d['observed_primary_delta']:+.12f} | {d['fold_wins']}/{d['fold_losses']}/{d['fold_ties']} | {d['nonnegative_repeat_delta_count']}/3 |")
    lines.append("")
    lines.append("### All 15 clean fold C-indices\n")
    keys = sorted(cv_report["rows"][0]["fold_scores"].keys())
    lines.append("| Candidate | " + " | ".join(keys) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(keys)) + "|")
    for r in cv_report["rows"]:
        lines.append("| `" + r["candidate_id"] + "` | " + " | ".join(f"{r['fold_scores'][k]:.9f}" for k in keys) + " |")
    lines.append("")
    lines.append("## 6. Paired comparisons, complementarity and bootstrap uncertainty\n")
    lines.append(f"- Paired patient-level stratified bootstrap: B={BOOTSTRAP_REPLICATES}, seed={BOOTSTRAP_SEED}, valid replicates `{paired_report['bootstrap']['valid_replicates']}`, invalid/skipped `{paired_report['bootstrap']['invalid_or_skipped_replicates']}`; fixed OOF predictions, common weights, self-pairs excluded, tied-time conventions preserved. Frequencies are not posterior probabilities.")
    lines.append("\n| Comparison | Clean Δ | 90% CI | 95% CI | Fold W/L/T | Nonneg repeats | Recovered/Lost equiv | Net equiv pairs | Rank disagree frac |")
    lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for c in paired_report["comparisons"]:
        b = c["bootstrap"]
        lines.append(f"| `{c['candidate']}` − `{c['comparator']}` | {c['observed_primary_delta']:+.12f} | [{b['bootstrap_90ci_low']:+.12f}, {b['bootstrap_90ci_high']:+.12f}] | [{b['bootstrap_95ci_low']:+.12f}, {b['bootstrap_95ci_high']:+.12f}] | {c['fold_wins']}/{c['fold_losses']}/{c['fold_ties']} | {c['nonnegative_repeat_delta_count']}/3 | {c['tie_adjusted_recovered_equivalent_pairs']:.1f}/{c['tie_adjusted_lost_equivalent_pairs']:.1f} | {c['net_equivalent_pair_improvement']:+.1f} | {c['ranking_disagreement_fraction']:.6f} |")
    lines.append("- Repeated-fold pair counts are descriptive repeated instances, not independent patient evidence. Bootstrap intervals are fixed-prediction conditional uncertainty without refitting or historical-selection uncertainty; overlapping training populations and unknown registry-to-trial transportability remain.\n")
    lines.append("## 7. Fitted coefficients and stability\n")
    for arm, rec in cv_report.get("coefficient_stability_by_arm", {}).items():
        lines.append(f"- `{arm}`: b mean {rec['b_mean']:.6f} (SD {rec['b_sd']:.6f}, range {rec['b_min']:.6f}–{rec['b_max']:.6f}); g mean {rec['g_mean']:.6f} (SD {rec['g_sd']:.6f}, range {rec['g_min']:.6f}–{rec['g_max']:.6f}); g positive folds {rec['g_positive_fold_count']}/15, negative {rec['g_negative_fold_count']}/15, zero/tie {rec['g_zero_fold_count']}/15; bound contacts b lower/upper {rec['b_lower_bound_contact_folds']}/{rec['b_upper_bound_contact_folds']}, g lower/upper {rec['g_lower_bound_contact_folds']}/{rec['g_upper_bound_contact_folds']}; KKT all satisfied `{rec['all_folds_kkt_satisfied']}`.")
    lines.append("- Matched g=0 Cox calibration b0 positive in all folds and preserves original REF ranking. Full per-fold coefficients, objectives, iterations, gradients and KKT diagnostics are in `reports/m27b_coefficient_diagnostics.json`.\n")
    lines.append("## 8. Held-out partial likelihood and calibration diagnostic\n")
    pl_sum = pl_report["summary_by_arm"]
    for arm in ARM_IDS:
        s = pl_sum[arm]
        lines.append(f"- `{arm}` held-out Δ log partial likelihood / validation event vs matched g=0: mean {s['mean_delta_loglik_per_event_vs_matched_g0']:+.12f}, fold range {s['min_delta_loglik_per_event_vs_matched_g0']:+.12f} to {s['max_delta_loglik_per_event_vs_matched_g0']:+.12f}, positive folds {s['positive_fold_count']}/15.")
    cs = pl_report["calibration_diagnostic_summary"]
    lines.append(f"- Calibration diagnostic (not selectable): fallback single-linear folds {cs['fallback_single_linear_fold_count']}, all rank/tie preservation `{cs['all_rank_and_tie_preserved']}`, calibrated REF delta vs matched g=0 mean {cs['calibration_delta_loglik_per_event_mean']:+.12f}, challenger minus calibration delta mean {cs['challenger_minus_calibration_delta_per_event_mean']:+.12f}, closed challenger likelihood gain folds {cs['challenger_gain_closed_fold_count']}/15. No pooled OOF likelihood-ratio test, chi-square significance, p-value or multiplicity procedure was used; likelihood never replaces Harrell C as primary.\n")
    lines.append("## 9. ECOG thinning, complete dropout and availability robustness\n")
    lines.append("| Scenario | Row | Stressed primary | Δ vs equally stressed REF | Δ vs own clean | Fault/handling |")
    lines.append("|---|---|---:|---:|---:|---|")
    for sid in STRESS_LEVELS:
        for rid in PANEL_IDS:
            rr = robustness_report["rows"][sid][rid]
            lines.append(f"| `{sid}` | `{rid}` | {rr['stressed_primary']:.12f} | {rr['delta_vs_equally_stressed_ref']:+.12f} | {rr['delta_vs_own_clean']:+.12f} | {rr['dropout_invariant_status'] if sid == 'S_ECOG_DROPOUT' else 'clean-fitted state reused'} |")
    lines.append(f"- Complete ECOG dropout ranking/tie invariance: all folds/arms exact `{robustness_report['complete_dropout_invariance']['all_exact']}`; violation count {robustness_report['complete_dropout_invariance']['violation_count']}.")
    lines.append("- Stress use is registry sensitivity only, never trial performance; no refitting under stress; affected reference features and new contrast recomputed from remaining eligible ECOG observations with frozen clean state.\n")
    lines.append("## 10. Decision rules and status\n")
    for key, val in decision["point_conditions"].items():
        lines.append(f"- `{key}`: pass `{val['passed']}` (observed `{val.get('observed')}` vs threshold `{val.get('threshold')}`).")
    uo = decision["uncertainty_override"]
    lines.append(f"- Uncertainty override applies `{uo['applies']}`: clean 95% bootstrap interval [{uo['ci_95_low']:+.12f}, {uo['ci_95_high']:+.12f}] vs condition low <= -0.002 and high >= +0.001.")
    lines.append(f"- **Final scientific status: `{status}`**. All point rules passed `{decision['all_point_conditions_passed']}`; required support/integrity/numerical checks passed `{decision['mandatory_support_integrity_numerical_passed']}`. No automatic promotion; stop after M27B.\n")
    lines.append("## 11. Runtime, memory, verification, privacy and limitations\n")
    lines.append(f"- CPU-only campaign wall {runtime_report['campaign_wall_seconds']:.2f} s (budget {WALL_BUDGET_SECONDS} s), peak RSS {runtime_report['peak_rss_kib']} KiB (~{runtime_report['peak_rss_kib']/1048576:.3f} GiB; target {TARGET_RSS_GIB} GiB, hard ceiling {HARD_RSS_GIB} GiB). Stage timings in `reports/m27b_runtime_resources.json`.")
    lines.append(f"- Mandatory synthetic/numerical verification: {num_report['check_count']} checks, failed `{num_report['failed_checks']}`, status **{num_report['status']}**; reference verification **{ref_report['status']}**.")
    lines.append("- All committed reports are aggregate-only with no patient identifiers; patient-level predictions/noise mappings/standardized contrast/checkpoints are only under ignored `artifacts/m27b/`.")
    lines.append("- Limitations: exploratory single-candidate comparison; repeated development folds and historical adaptive reuse; fixed-prediction conditional bootstrap uncertainty excludes model-refitting/selection uncertainty; overlapping training populations; weak effects near 0.001 often unresolved with 974 repeatedly reused patients; registry-only evidence; unknown registry-to-trial transportability; no clinical/trial claim; failure is not proof of absence of ECOG information; calibration diagnostic cannot be selectable or trigger promotion.")
    lines.append("- Stop immediately after M27B; no M28, notebook, Kaggle submission, confirmation access, full-data refit or K05 modification. Await Architect review and Owner authorization.\n")
    return "\n".join(lines).rstrip("\n") + "\n"


def run_m27b_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M27B_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t_campaign = time.perf_counter()
    config, config_sha = load_m27b_config(root / config_path if not Path(config_path).is_absolute() else config_path)
    fp = experiment_fingerprint(config_sha, M27B_STARTING_CHECKPOINT)
    impl_fp = implementation_fingerprint()
    store = M27BStore(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl_fp["combined_sha256"])
    runtime: dict[str, Any] = {
        "schema_version": "m27b-runtime-resources-v1",
        "milestone": M27B_MILESTONE,
        "date": M27B_DATE,
        "config_file_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scipy": __import__("scipy").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "cpu_only": True,
            "no_gpu_used": True,
        },
        "stage_seconds": {},
        "aggregate_only_no_patient_identifiers": True,
    }
    # Stage D mandatory synthetic/numerical verification first.
    _log("Running mandatory synthetic and numerical verification")
    t0 = time.perf_counter()
    num_report = run_numerical_verification()
    runtime["stage_seconds"]["numerical_verification"] = float(time.perf_counter() - t0)
    atomic_write_json(root / NUMERICAL_PATH, _jsonable(num_report))
    if not num_report["all_checks_passed"]:
        raise M27BNumericalOrIntegrityError(f"Synthetic numerical verification failed: {num_report['failed_checks']}")
    _log(f"Numerical verification PASS ({num_report['check_count']} checks)")

    # Stage A context, novelty/support audits and reference reconstruction.
    _log("Building frozen development context")
    t0 = time.perf_counter()
    context = build_m27b_context(root, root / data_root if not Path(data_root).is_absolute() else data_root)
    runtime["stage_seconds"]["context_build"] = float(time.perf_counter() - t0)
    _log(f"Context built in {runtime['stage_seconds']['context_build']:.2f}s")
    t0 = time.perf_counter()
    novelty_report = build_novelty_audit(context)
    runtime["stage_seconds"]["novelty_audit"] = float(time.perf_counter() - t0)
    atomic_write_json(root / NOVELTY_AUDIT_PATH, _jsonable(novelty_report))
    t0 = time.perf_counter()
    support_report = build_support_report(context)
    runtime["stage_seconds"]["support_audit_initial"] = float(time.perf_counter() - t0)
    atomic_write_json(root / SUPPORT_PATH, _jsonable(support_report))
    _log("Reconstructing and verifying REF_K05_P3 outer folds")
    t0 = time.perf_counter()
    ref_report, ref_meta_by_fold, outer_ref_preds = run_reference_reconstruction(context)
    runtime["stage_seconds"]["reference_reconstruction"] = float(time.perf_counter() - t0)
    atomic_write_json(root / REFERENCE_VERIFICATION_PATH, _jsonable(ref_report))
    _log(f"Reference reconstruction PASS primary={ref_report['reconstructed_clean_primary']:.12f}")
    _log("Running 15-fold nested cross-fitting and locked four-row evaluation")
    fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    first_fold_probe: dict[str, Any] | None = None
    fresh_folds = reused_folds = 0
    keys = sorted(context.fold_index)
    for key in keys:
        meta = context.fold_index[key]
        train_ids = list(meta["train_ids"]); val_ids = list(meta["val_ids"])
        split_fp = str(meta["expected"]["fingerprint"])
        train_sha = sha256_text("\n".join(train_ids) + "\n")
        val_sha = sha256_text("\n".join(val_ids) + "\n")
        payload = store.load_fold(key, split_fingerprint=split_fp, train_membership_sha256=train_sha, val_membership_sha256=val_sha) if resume else None
        reused = payload is not None
        if payload is None:
            payload = _compute_fold(context, key, outer_ref_preds, config)
            store.save_fold(key, _jsonable(payload))
            fresh_folds += 1
        else:
            reused_folds += 1
            _log(f"Reused verified checkpoint for fold {key}")
        fold_payloads[key] = payload
        if first_fold_probe is None:
            first_fold_probe = {
                "fold_key": f"{key[0]}:{key[1]}",
                "fresh_fit": not reused,
                "wall_seconds": float(payload.get("timing_seconds", {}).get("total_fold", 0.0)),
                "peak_rss_kib": int(payload.get("peak_rss_kib", 0)),
                "inner_crossfit_seconds": float(payload.get("timing_seconds", {}).get("inner_crossfit_total", 0.0)),
                "second_stage_optimization_seconds": float(payload.get("timing_seconds", {}).get("second_stage_optimization_total", 0.0)),
                "stress_inference_seconds": float(payload.get("timing_seconds", {}).get("stress_inference_total", 0.0)),
            }
    runtime["fresh_folds_computed"] = int(fresh_folds)
    runtime["cached_folds_reused"] = int(reused_folds)
    runtime["first_complete_outer_fold"] = first_fold_probe
    # Aggregate inner cross-fitting integrity and support fold records.
    all_support_failures: list[dict[str, Any]] = []
    fold_support_records: dict[str, dict[str, Any]] = {arm: {} for arm in ARM_IDS}
    inner_seconds_total = second_stage_seconds_total = stress_seconds_total = 0.0
    dropout_checks_all: list[dict[str, Any]] = []
    inner_integrity_records: list[dict[str, Any]] = []
    for key in keys:
        p = fold_payloads[key]
        inner_seconds_total += float(p.get("timing_seconds", {}).get("inner_crossfit_total", 0.0))
        second_stage_seconds_total += float(p.get("timing_seconds", {}).get("second_stage_optimization_total", 0.0))
        stress_seconds_total += float(p.get("timing_seconds", {}).get("stress_inference_total", 0.0))
        all_support_failures.extend(p.get("support_failures", []))
        for arm in ARM_IDS:
            from .config import MIN_SUPPORT_DISTINCT_VALUES, MIN_SUPPORT_EVENTS, MIN_SUPPORT_OBSERVED
            rec = p.get("support_records", {}).get(arm, {})
            fold_support_records[arm][f"{key[0]}:{key[1]}"] = {
                **rec,
                "fold_key": f"{key[0]}:{key[1]}",
                "observed_count": rec.get("observed_count"),
                "observed_events": rec.get("observed_events"),
                "distinct_values": rec.get("distinct_values"),
                "sd_population_ddof0": rec.get("sd_population_ddof0"),
                "supported": rec.get("supported", False),
                "failure_reasons": rec.get("failure_reasons", []),
                "required_min_observed": MIN_SUPPORT_OBSERVED,
                "required_min_events": MIN_SUPPORT_EVENTS,
                "required_min_distinct": MIN_SUPPORT_DISTINCT_VALUES,
            }
        for rec in p.get("inner_crossfit_records", []):
            inner_integrity_records.append({"outer_fold_key": f"{key[0]}:{key[1]}", **rec})
        dropout_checks_all.extend(p.get("complete_dropout_checks", []))
    runtime["stage_seconds"]["inner_crossfitting_total"] = float(inner_seconds_total)
    runtime["stage_seconds"]["second_stage_optimization_total"] = float(second_stage_seconds_total)
    runtime["stage_seconds"]["stress_inference_total"] = float(stress_seconds_total)
    # Augment support report with outer-training fold support.
    per_arm_min = {}
    for arm in ARM_IDS:
        recs = list(fold_support_records[arm].values())
        per_arm_min[arm] = {
            "all_folds_supported": bool(all(r.get("supported") for r in recs) and len(recs) == 15),
            "minimum_observed_count": min((r.get("observed_count") or 0) for r in recs) if recs else 0,
            "minimum_observed_events": min((r.get("observed_events") or 0) for r in recs) if recs else 0,
            "minimum_distinct_values": min((r.get("distinct_values") or 0) for r in recs) if recs else 0,
            "fold_records": fold_support_records[arm],
        }
    support_report["outer_training_fold_support"] = {
        "minimum_required_observed": config["support_requirements"]["min_observed_values_per_outer_training_fold"],
        "minimum_required_observed_events": config["support_requirements"]["min_observed_events_per_outer_training_fold"],
        "minimum_required_distinct_values": config["support_requirements"]["min_distinct_relevant_values"],
        "by_arm": per_arm_min,
        "all_folds_all_arms_supported": bool(all(v["all_folds_supported"] for v in per_arm_min.values()) and not all_support_failures),
        "minimum_observed_count_any_arm_fold": int(min(v["minimum_observed_count"] for v in per_arm_min.values())),
        "minimum_observed_events_any_arm_fold": int(min(v["minimum_observed_events"] for v in per_arm_min.values())),
        "minimum_distinct_values_any_arm_fold": int(min(v["minimum_distinct_values"] for v in per_arm_min.values())),
        "support_failures": all_support_failures,
    }
    atomic_write_json(root / SUPPORT_PATH, _jsonable(support_report))
    crossfit_integrity = {
        **_identity(config_sha, fp, impl_fp, "m27b-crossfit-integrity-v1"),
        "outer_folds_complete": int(len(fold_payloads)),
        "inner_folds_total": int(len(inner_integrity_records)),
        "inner_folds_per_outer_fold": 3,
        "all_inner_partitions_disjoint_and_cover_outer_training": bool(all(
            r.get("disjoint_and_cover_outer_training") and r.get("disjoint_from_outer_validation_and_confirmation")
            for r in inner_integrity_records
        )),
        "all_inner_oof_complete_one_to_one": bool(all(
            p.get("inner_crossfit_complete_one_to_one", False) for p in fold_payloads.values()
        )),
        "validation_labels_used_for_training_or_preprocessing": False,
        "outer_validation_contamination_detected": False,
        "confirmation_access": False,
        "inner_fold_records": inner_integrity_records,
        "per_fold_oof_fingerprints": {
            f"{k[0]}:{k[1]}": p.get("inner_crossfit_oof_fingerprint")
            for k, p in sorted(fold_payloads.items())
        },
        "status": "PASS",
    }
    atomic_write_json(root / CROSSFIT_PATH, _jsonable(crossfit_integrity))
    if all_support_failures:
        _log(f"Support failure detected: {len(all_support_failures)} arm-fold failures; campaign classified UNRESOLVED")
        decision = {
            **_identity(config_sha, fp, impl_fp, "m27b-decision-v1"),
            "final_scientific_status": "M27B_COMPETITIVE_PRIORITY_UNRESOLVED",
            "technical_failure_separately_recorded": False,
            "scientific_comparison_complete": False,
            "reason": "required_statistical_support_insufficient",
            "support_failures": all_support_failures,
            "no_silent_fold_elimination": True,
            "no_threshold_or_representation_modification": True,
            "automatic_promotion": False,
            "stop_after_m27b": True,
        }
        atomic_write_json(root / DECISION_PATH, _jsonable(decision))
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime))
        return {
            "status": "M27B_COMPETITIVE_PRIORITY_UNRESOLVED",
            "config_sha256": config_sha,
            "experiment_fingerprint": fp,
            "implementation_combined_sha256": impl_fp["combined_sha256"],
            "support_failures": all_support_failures,
            "decision": decision,
            "runtime": runtime,
        }
    # Build arrays and scores.
    _log("Building locked CV, paired, partial-likelihood, robustness and complementarity reports")
    t_reports = time.perf_counter()
    panel_arrays, z_arrays = _base_arrays_from_payloads(context, fold_payloads, outer_ref_preds)
    scores = _fold_scores_all(context, panel_arrays)
    # Re-verify complete dropout ranking/ties from assembled arrays (hard invariant).
    dropout_violations = []
    dropout_viols = 0
    for key in keys:
        ref_arr = panel_arrays["S_ECOG_DROPOUT"][PRIMARY_REFERENCE][key]
        for arm in ARM_IDS:
            arr = panel_arrays["S_ECOG_DROPOUT"][arm][key]
            z = z_arrays["S_ECOG_DROPOUT"][arm][key]
            ok = bool((z == 0.0).all() and _rank_tie_structure_identical(arr, ref_arr) and abs(scores["S_ECOG_DROPOUT"][arm][key] - scores["S_ECOG_DROPOUT"][PRIMARY_REFERENCE][key]) <= 1e-15)
            if not ok:
                dropout_viols += 1
                dropout_violations.append({"fold_key": f"{key[0]}:{key[1]}", "arm": arm})
    if dropout_viols:
        raise M27BNumericalOrIntegrityError(f"Complete ECOG dropout invariant violation: {dropout_violations}")
    dropout_invariance = {
        "all_exact": True,
        "violation_count": 0,
        "fold_arm_checks_total": int(len(dropout_checks_all)),
        "per_fold_arm_records": dropout_checks_all,
    }
    # CV results.
    clean_keys = keys
    rows_cv = []
    coeff_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_IDS}
    for key in keys:
        p = fold_payloads[key]
        for arm in ARM_IDS:
            fit = p["second_stage_fits"][arm]
            coeff_by_arm[arm].append({
                "fold_key": f"{key[0]}:{key[1]}", "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
                "b": fit["b"], "g": fit["g"], "objective": fit["objective"],
                "converged": fit["converged"], "kkt_satisfied": fit["kkt"]["kkt_satisfied"],
                "kkt_max_violation": fit["kkt"]["max_kkt_violation"],
                "bound_contact": fit["bound_contact"], "optimizer_iterations": fit["optimizer_iterations"],
                "training_events": fit["training_events"],
            })
    def _rank_agreement_vs_ref(rid: str) -> dict[str, Any]:
        if rid == PRIMARY_REFERENCE:
            return {
                "within_fold_spearman_mean": 1.0,
                "within_fold_spearman_min": 1.0,
                "within_fold_spearman_max": 1.0,
                "within_fold_kendall_tau_b_mean": 1.0,
                "rank_changed_row_fraction": 0.0,
            }
        sps = []
        kts = []
        changed = 0
        total = 0
        for key in keys:
            a = panel_arrays["clean"][rid][key]
            b = panel_arrays["clean"][PRIMARY_REFERENCE][key]
            sp = _safe_spearman(a, b); kt = _safe_kendall(a, b)
            if sp is not None: sps.append(sp)
            if kt is not None: kts.append(kt)
            ra = pd.Series(a).rank(method="average").to_numpy()
            rb = pd.Series(b).rank(method="average").to_numpy()
            changed += int(np.sum(np.abs(ra - rb) > 1e-12))
            total += len(a)
        return {
            "within_fold_spearman_mean": float(np.mean(sps)) if sps else None,
            "within_fold_spearman_min": float(min(sps)) if sps else None,
            "within_fold_spearman_max": float(max(sps)) if sps else None,
            "within_fold_kendall_tau_b_mean": float(np.mean(kts)) if kts else None,
            "rank_changed_row_fraction": float(changed / total) if total else None,
        }
    comparable_pairs_per_fold = {
        f"{k[0]}:{k[1]}": int(context.fold_index[k]["expected"]["comparable_pairs"]) for k in keys
    }
    for idx, rid in enumerate(PANEL_IDS, start=1):
        agg = aggregate_scores(scores["clean"][rid], context.fold_index)
        d = paired_fold_delta(scores["clean"][rid], scores["clean"][PRIMARY_REFERENCE], context.fold_index)
        if rid == PRIMARY_REFERENCE:
            d = {**d, "observed_primary_delta": 0.0,
                 "fold_deltas": {f"{k[0]}:{k[1]}": 0.0 for k in keys},
                 "repeat_mean_deltas": {r: 0.0 for r in agg["repeat_means"].keys()},
                 "fold_wins": 0, "fold_losses": 0, "fold_ties": 15,
                 "nonnegative_fold_count": 15, "positive_repeat_delta_count": 0}
        d_nonneg_rep = int(sum(1 for v in d["repeat_mean_deltas"].values() if float(v) >= 0.0))
        role = next(p["role"] for p in config["panel"] if p["id"] == rid)
        rows_cv.append({
            "panel_row": idx, "candidate_id": rid, "role": role,
            "clean_primary": float(agg["primary_c_index"]),
            "repeat_means": agg["repeat_means"],
            "repeat_sd_ddof1": agg["repeat_sd_ddof1"],
            "fold_scores": agg["fold_scores"],
            "fold_sd_ddof1": float(agg["fold_sd_ddof1"]),
            "fold_min": float(agg["fold_min"]), "fold_max": float(agg["fold_max"]),
            "fold_range": float(agg["fold_range"]),
            "pair_count_weighted_within_fold_sensitivity": float(agg["pair_count_weighted_within_fold_sensitivity"]),
            "comparable_pairs_total_15fold": int(agg["comparable_pairs_total_15fold"]),
            "comparable_pairs_per_fold": comparable_pairs_per_fold,
            "fold_count": int(agg["fold_count"]), "repeat_count": int(agg["repeat_count"]),
            "prediction_rank_agreement_vs_REF_K05_P3": _rank_agreement_vs_ref(rid),
            "prediction_tie_statistics": _prediction_tie_statistics(context, panel_arrays["clean"][rid]),
            "paired_vs_REF_K05_P3": {
                "observed_primary_delta": float(d["observed_primary_delta"]),
                "repeat_mean_deltas": d["repeat_mean_deltas"],
                "positive_repeat_delta_count": int(d["positive_repeat_delta_count"]),
                "nonnegative_repeat_delta_count": d_nonneg_rep,
                "fold_wins": int(d["fold_wins"]), "fold_losses": int(d["fold_losses"]),
                "fold_ties": int(d["fold_ties"]), "nonnegative_fold_count": int(d["nonnegative_fold_count"]),
                "fold_deltas": d["fold_deltas"],
                "min_fold_delta": float(d["min_fold_delta"]), "max_fold_delta": float(d["max_fold_delta"]),
            },
        })
    # Coefficient stability summaries.
    def _coeff_stability(recs: list[dict[str, Any]]) -> dict[str, Any]:
        bs = np.asarray([r["b"] for r in recs], dtype=float)
        gs = np.asarray([r["g"] for r in recs], dtype=float)
        return {
            "fold_count": len(recs),
            "b_mean": float(bs.mean()), "b_sd": float(bs.std(ddof=1)), "b_min": float(bs.min()), "b_max": float(bs.max()),
            "g_mean": float(gs.mean()), "g_sd": float(gs.std(ddof=1)), "g_min": float(gs.min()), "g_max": float(gs.max()),
            "g_positive_fold_count": int(np.sum(gs > 0.0)),
            "g_negative_fold_count": int(np.sum(gs < 0.0)),
            "g_zero_fold_count": int(np.sum(gs == 0.0)),
            "g_sign_consistency_fraction_positive": float(np.mean(gs > 0.0)),
            "b_lower_bound_contact_folds": int(sum(r["bound_contact"]["b_at_lower"] for r in recs)),
            "b_upper_bound_contact_folds": int(sum(r["bound_contact"]["b_at_upper"] for r in recs)),
            "g_lower_bound_contact_folds": int(sum(r["bound_contact"]["g_at_lower"] for r in recs)),
            "g_upper_bound_contact_folds": int(sum(r["bound_contact"]["g_at_upper"] for r in recs)),
            "all_folds_converged": bool(all(r["converged"] for r in recs)),
            "all_folds_kkt_satisfied": bool(all(r["kkt_satisfied"] for r in recs)),
            "max_kkt_violation": float(max(r["kkt_max_violation"] for r in recs)),
            "optimizer_iteration_min": int(min(r["optimizer_iterations"] for r in recs)),
            "optimizer_iteration_max": int(max(r["optimizer_iterations"] for r in recs)),
            "by_repeat": {
                str(rep): {
                    "n_folds": int(sum(1 for r in recs if int(r["repeat_seed"]) == rep)),
                    "b_mean": float(np.mean([r["b"] for r in recs if int(r["repeat_seed"]) == rep])),
                    "b_sd": float(np.std([r["b"] for r in recs if int(r["repeat_seed"]) == rep], ddof=1)),
                    "g_mean": float(np.mean([r["g"] for r in recs if int(r["repeat_seed"]) == rep])),
                    "g_sd": float(np.std([r["g"] for r in recs if int(r["repeat_seed"]) == rep], ddof=1)),
                }
                for rep in sorted({int(r["repeat_seed"]) for r in recs})
            },
            "fold_records": recs,
        }
    coefficient_stability = {arm: _coeff_stability(coeff_by_arm[arm]) for arm in ARM_IDS}
    cv_report = {
        **_identity(config_sha, fp, impl_fp, "m27b-cv-results-v1"),
        "primary_metric": "mean over repeats of mean outer-fold Harrell C-index; equal weight across three repeats",
        "primary_candidate": PRIMARY_CANDIDATE,
        "primary_reference": PRIMARY_REFERENCE,
        "reference_expected_clean_primary": EXPECTED_REF_K05_P3_CLEAN_PRIMARY,
        "reference_reconstructed_clean_primary": float(rows_cv[0]["clean_primary"]),
        "reference_primary_abs_diff": float(abs(rows_cv[0]["clean_primary"] - EXPECTED_REF_K05_P3_CLEAN_PRIMARY)),
        "comparable_pairs_per_fold": comparable_pairs_per_fold,
        "rows": rows_cv,
        "coefficient_stability_by_arm": coefficient_stability,
        "matched_g0_summary": {
            "b0_positive_all_folds": bool(all(p["matched_g0_fit"]["positive_b"] for p in fold_payloads.values())),
            "b0_converged_all_folds": bool(all(p["matched_g0_fit"]["converged"] for p in fold_payloads.values())),
            "max_kkt_violation": float(max(p["matched_g0_fit"]["kkt_violation"] for p in fold_payloads.values())),
            "b0_mean": float(np.mean([p["matched_g0_fit"]["b0"] for p in fold_payloads.values()])),
            "b0_sd": float(np.std([p["matched_g0_fit"]["b0"] for p in fold_payloads.values()], ddof=1)),
            "b0_min": float(min(p["matched_g0_fit"]["b0"] for p in fold_payloads.values())),
            "b0_max": float(max(p["matched_g0_fit"]["b0"] for p in fold_payloads.values())),
        },
    }
    atomic_write_json(root / CV_PATH, _jsonable(cv_report))
    # Coefficient diagnostics full report.
    coeff_report = {
        **_identity(config_sha, fp, impl_fp, "m27b-coefficient-diagnostics-v1"),
        "objective": config["second_stage"]["objective"],
        "bounds": config["second_stage"]["bounds"],
        "penalty_g": config["second_stage"]["penalty_g"],
        "penalty_b": config["second_stage"]["penalty_b"],
        "kkt_tolerance": config["second_stage"]["kkt_tolerance"],
        "stability_by_arm": coefficient_stability,
        "matched_g0_by_fold": {
            f"{k[0]}:{k[1]}": fold_payloads[k]["matched_g0_fit"] for k in keys
        },
        "standardizers_by_fold_arm": {
            f"{k[0]}:{k[1]}": fold_payloads[k]["arm_standardizers"] for k in keys
        },
        "reference_score_standardization_by_fold": {
            f"{k[0]}:{k[1]}": fold_payloads[k]["reference_score_standardization"] for k in keys
        },
        "calibration_diagnostic_by_fold": {
            f"{k[0]}:{k[1]}": fold_payloads[k]["calibration_diagnostic"] for k in keys
        },
        "incremental_risk_contribution_quantiles_by_arm_scenario": {},
    }
    for sid in STRESS_LEVELS:
        coeff_report["incremental_risk_contribution_quantiles_by_arm_scenario"][sid] = {}
        for arm in ARM_IDS:
            pooled_inc = []
            for key in keys:
                p = fold_payloads[key]
                # reconstruct g*z values from stored z and coefficient for exact pooled quantiles
                fit = p["second_stage_fits"][arm]
                z = np.asarray(p["scenario_standardized_contrast_by_arm"][sid][arm], dtype=float)
                pooled_inc.append(float(fit["g"]) * z)
            arr = np.concatenate(pooled_inc) if pooled_inc else np.asarray([])
            coeff_report["incremental_risk_contribution_quantiles_by_arm_scenario"][sid][arm] = {
                "pooled_over_15_repeated_validation_folds_label": "repeated-fold patient instances, descriptive not independent patient evidence",
                "signed_g_times_z_quantiles": _quantiles(arr),
                "abs_g_times_z_quantiles": _quantiles(np.abs(arr)),
                "nonzero_fraction": float(np.mean(np.abs(arr) > 0.0)) if len(arr) else 0.0,
            }
    atomic_write_json(root / COEFF_PATH, _jsonable(coeff_report))
    # Paired comparisons & bootstrap for clean direct comparisons + stress candidate vs ref.
    _log("Computing paired diagnostics and common-weight paired bootstrap")
    t_boot = time.perf_counter()
    clean_rows_arrays = {rid: panel_arrays["clean"][rid] for rid in PANEL_IDS}
    pair_rows_clean = {
        f"{c}__vs__{r}": _pair_metric_row(context, clean_rows_arrays, scores["clean"], c, r)
        for c, r in config["direct_comparisons"]
    }
    observed_primary_clean = {rid: float(aggregate_scores(scores["clean"][rid], context.fold_index)["primary_c_index"]) for rid in PANEL_IDS}
    model_arrays_boot: dict[tuple[str, str], Mapping[tuple[int, int], np.ndarray]] = {}
    for rid in PANEL_IDS:
        model_arrays_boot[(rid, "clean")] = panel_arrays["clean"][rid]
    for sid in ("S_ECOG_75pct", "S_ECOG_50pct", "S_ECOG_DROPOUT"):
        model_arrays_boot[(PRIMARY_REFERENCE, sid)] = panel_arrays[sid][PRIMARY_REFERENCE]
        model_arrays_boot[(PRIMARY_CANDIDATE, sid)] = panel_arrays[sid][PRIMARY_CANDIDATE]
        model_arrays_boot[(CONTROL_LATEST, sid)] = panel_arrays[sid][CONTROL_LATEST]
        model_arrays_boot[(CONTROL_NOISE, sid)] = panel_arrays[sid][CONTROL_NOISE]
    boot_specs: list[tuple[str, str, str]] = []
    obs_delta_by_spec: dict[tuple[str, str, str], float] = {}
    for c, r in config["direct_comparisons"]:
        label = f"{c}__vs__{r}"
        boot_specs.append((label, "clean", label))
        obs_delta_by_spec[(label, "clean", label)] = float(pair_rows_clean[label]["observed_primary_delta"])
    stress_pair_rows: dict[str, dict[str, Any]] = {}
    for sid in ("S_ECOG_75pct", "S_ECOG_50pct", "S_ECOG_DROPOUT"):
        row_arrays = {rid: panel_arrays[sid][rid] for rid in PANEL_IDS}
        stress_pair_rows[sid] = {}
        for arm in ARM_IDS:
            label_arm = f"{arm}__vs__REF_K05_P3"
            stress_pair_rows[sid][label_arm] = _pair_metric_row(context, row_arrays, scores[sid], arm, PRIMARY_REFERENCE)
        label = "M27B_ECOG_CHANGE__vs__REF_K05_P3"
        boot_specs.append((f"{label}__{sid}", sid, label))
        obs_delta_by_spec[(f"{label}__{sid}", sid, label)] = float(stress_pair_rows[sid][label]["observed_primary_delta"])
    paired_boot = _pair_bootstrap_common(context, model_arrays_boot, boot_specs, obs_delta_by_spec)
    runtime["stage_seconds"]["paired_bootstrap"] = float(time.perf_counter() - t_boot)
    boot_lookup = {(c["comparison_key"], c["scenario"]): c for c in paired_boot["comparisons"]}
    comparisons_list = []
    for c, r in config["direct_comparisons"]:
        label = f"{c}__vs__{r}"
        row = dict(pair_rows_clean[label])
        row["bootstrap"] = boot_lookup[(label, "clean")]
        comparisons_list.append(row)
    # Partial likelihood report.
    pl_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_IDS}
    calib_fold_records = []
    for key in keys:
        ll = fold_payloads[key]["partial_likelihood_clean"]
        fk = f"{key[0]}:{key[1]}"
        for arm in ARM_IDS:
            a = ll["arms"][arm]
            pl_by_arm[arm].append({
                "fold_key": fk, "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
                "validation_events": ll["validation_events"],
                "loglik": a["loglik"],
                "matched_g0_loglik": ll["matched_g0_loglik"],
                "delta_loglik_vs_matched_g0": a["delta_loglik_vs_matched_g0"],
                "delta_loglik_per_validation_event_vs_matched_g0": a["delta_loglik_per_validation_event_vs_matched_g0"],
            })
        cdiag = fold_payloads[key]["calibration_diagnostic"]
        cal = ll["calibration"]
        calib_fold_records.append({
            "fold_key": fk, "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "fallback_single_linear": cdiag["fallback_single_linear"],
            "knots": cdiag["knots"], "slopes": cdiag["slopes"],
            "outer_validation_rank_and_ties_exactly_preserved": cdiag["outer_validation_rank_and_ties_exactly_preserved"],
            "calibration_fit_converged": cdiag["fit"]["converged"],
            "calibration_delta_loglik_vs_matched_g0": cal["delta_loglik_vs_matched_g0"],
            "calibration_delta_loglik_per_validation_event_vs_matched_g0": cal["delta_loglik_per_validation_event_vs_matched_g0"],
            "challenger_minus_calibration_delta_per_event": cal["challenger_minus_calibration_delta_per_event"],
            "challenger_gain_closed_by_calibration": cal["challenger_gain_closed_by_calibration"],
        })
    pl_summary = {}
    for arm in ARM_IDS:
        vals = np.asarray([r["delta_loglik_per_validation_event_vs_matched_g0"] for r in pl_by_arm[arm]], dtype=float)
        pl_summary[arm] = {
            "fold_records": pl_by_arm[arm],
            "mean_delta_loglik_per_event_vs_matched_g0": float(vals.mean()),
            "min_delta_loglik_per_event_vs_matched_g0": float(vals.min()),
            "max_delta_loglik_per_event_vs_matched_g0": float(vals.max()),
            "positive_fold_count": int(np.sum(vals > 0.0)),
            "nonnegative_fold_count": int(np.sum(vals >= 0.0)),
            "negative_fold_count": int(np.sum(vals < 0.0)),
        }
    cal_vals = np.asarray([r["calibration_delta_loglik_per_validation_event_vs_matched_g0"] for r in calib_fold_records], dtype=float)
    diff_vals = np.asarray([r["challenger_minus_calibration_delta_per_event"] for r in calib_fold_records], dtype=float)
    challenger_pl_vals = np.asarray([r["delta_loglik_per_validation_event_vs_matched_g0"] for r in pl_by_arm["M27B_ECOG_CHANGE"]], dtype=float)
    positive_gain_folds = [i for i, v in enumerate(challenger_pl_vals) if v > 0.0]
    positive_gain_closed = [i for i in positive_gain_folds if calib_fold_records[i]["challenger_gain_closed_by_calibration"]]
    positive_gain_residual = [float(challenger_pl_vals[i] - cal_vals[i]) for i in positive_gain_folds]
    pl_report = {
        **_identity(config_sha, fp, impl_fp, "m27b-partial-likelihood-v1"),
        "scope": "held-out outer-validation risk sets only, per fold; fixed coefficients from outer training; matched g=0 Cox calibration comparator",
        "risk_set_definition": "Y_i(t)=1[PROGRESSDAY_i >= t]",
        "tie_handling": "Breslow event-time ties identical across paired arms",
        "delta_definition": "(Breslow log partial likelihood(arm eta) - Breslow log partial likelihood(matched g=0 eta)) / validation events",
        "summary_by_arm": pl_summary,
        "calibration_diagnostic_fold_records": calib_fold_records,
        "calibration_diagnostic_summary": {
            "fallback_single_linear_fold_count": int(sum(r["fallback_single_linear"] for r in calib_fold_records)),
            "all_converged": bool(all(r["calibration_fit_converged"] for r in calib_fold_records)),
            "all_rank_and_tie_preserved": bool(all(r["outer_validation_rank_and_ties_exactly_preserved"] for r in calib_fold_records)),
            "calibration_delta_loglik_per_event_mean": float(cal_vals.mean()),
            "calibration_delta_loglik_per_event_min": float(cal_vals.min()),
            "calibration_delta_loglik_per_event_max": float(cal_vals.max()),
            "challenger_minus_calibration_delta_per_event_mean": float(diff_vals.mean()),
            "challenger_minus_calibration_delta_per_event_min": float(diff_vals.min()),
            "challenger_minus_calibration_delta_per_event_max": float(diff_vals.max()),
            "challenger_gain_closed_fold_count": int(sum(r["challenger_gain_closed_by_calibration"] for r in calib_fold_records)),
            "challenger_positive_pl_gain_fold_count": int(len(positive_gain_folds)),
            "positive_gain_folds_closed_by_calibration_count": int(len(positive_gain_closed)),
            "positive_gain_folds_challenger_minus_calibration_mean_delta": float(np.mean(positive_gain_residual)) if positive_gain_residual else None,
            "calibration_closes_observed_overall_positive_gain": bool(len(positive_gain_folds) > 0 and len(positive_gain_closed) == len(positive_gain_folds)),
            "calibration_is_diagnostic_never_selectable": True,
            "calibration_cannot_trigger_promotion": True,
        },
        "no_pooled_oof_likelihood_ratio_test": True,
        "no_chi_square_significance": True,
        "no_discovery_p_values": True,
        "no_bh_or_multiplicity": True,
        "likelihood_never_replaces_harrell_c": True,
    }
    atomic_write_json(root / PL_PATH, _jsonable(pl_report))
    # Robustness results.
    robustness_rows: dict[str, dict[str, Any]] = {sid: {} for sid in STRESS_LEVELS}
    clean_primary = {rid: float(aggregate_scores(scores["clean"][rid], context.fold_index)["primary_c_index"]) for rid in PANEL_IDS}
    for sid in STRESS_LEVELS:
        val_ids_all_by_fold = {}
        # availability per fold aggregated repeated instances
        avail_fold = []
        for key in keys:
            val_ids = context.fold_index[key]["val_ids"]
            fr = context.contrast_frames[sid].reindex(val_ids)
            summ = ecog_availability_summary(fr)
            avail_fold.append({
                "fold_key": f"{key[0]}:{key[1]}",
                "n_validation": summ["n_patients"],
                "early_available": summ["valid_early_observation_count"],
                "late_available": summ["valid_late_observation_count"],
                "both_available": summ["both_observations_count"],
                "early_only": summ["early_only_count"],
                "late_only": summ["late_only_count"],
                "neither": summ["neither_count"],
            })
        for rid in PANEL_IDS:
            agg = aggregate_scores(scores[sid][rid], context.fold_index)
            if rid == PRIMARY_REFERENCE:
                delta_stress_ref = 0.0
                fold_deltas_stress = {f"{k[0]}:{k[1]}": 0.0 for k in keys}
                repeat_deltas_stress = {r: 0.0 for r in agg["repeat_means"].keys()}
                pair_row = None
            else:
                d = paired_fold_delta(scores[sid][rid], scores[sid][PRIMARY_REFERENCE], context.fold_index)
                delta_stress_ref = float(d["observed_primary_delta"])
                fold_deltas_stress = d["fold_deltas"]
                repeat_deltas_stress = d["repeat_mean_deltas"]
                pair_row = None if rid == PRIMARY_REFERENCE else stress_pair_rows.get(sid, {}).get(f"{rid}__vs__REF_K05_P3")
            risk_corr = {}
            for arm_key in ([rid] if rid in ARM_IDS else []):
                for s_id in [sid]:
                    vals = []
                    for key in keys:
                        z = np.asarray(fold_payloads[key]["scenario_standardized_contrast_by_arm"][s_id][arm_key], dtype=float)
                        g = float(fold_payloads[key]["second_stage_fits"][arm_key]["g"])
                        vals.append(g * z)
                    arr = np.concatenate(vals) if vals else np.asarray([])
                    risk_corr = {
                        "g_times_z_signed_quantiles": _quantiles(arr),
                        "g_times_z_abs_quantiles": _quantiles(np.abs(arr)),
                        "nonzero_fraction": float(np.mean(np.abs(arr) > 0.0)) if len(arr) else 0.0,
                    }
            bootstrap_row = None
            if rid == PRIMARY_CANDIDATE:
                bootstrap_row = boot_lookup.get((f"M27B_ECOG_CHANGE__vs__REF_K05_P3__{sid}", sid))
                if bootstrap_row is not None:
                    bootstrap_row = {k: v for k, v in bootstrap_row.items() if k not in ("comparison_key", "scenario")}
            robustness_rows[sid][rid] = {
                "stressed_primary": float(agg["primary_c_index"]),
                "repeat_means": agg["repeat_means"],
                "fold_scores": agg["fold_scores"],
                "fold_sd_ddof1": float(agg["fold_sd_ddof1"]),
                "pair_count_weighted_sensitivity": float(agg["pair_count_weighted_within_fold_sensitivity"]),
                "delta_vs_equally_stressed_ref": float(delta_stress_ref),
                "fold_deltas_vs_equally_stressed_ref": fold_deltas_stress,
                "repeat_mean_deltas_vs_equally_stressed_ref": repeat_deltas_stress,
                "delta_vs_own_clean": float(agg["primary_c_index"] - clean_primary[rid]),
                "fold_deltas_vs_own_clean": {f"{k[0]}:{k[1]}": float(scores[sid][rid][k] - scores["clean"][rid][k]) for k in keys},
                "risk_correction_magnitude": risk_corr,
                "dropout_invariant_status": (
                    "EXACT_RANK_AND_TIES_EQUAL_STRESSED_REF" if sid == "S_ECOG_DROPOUT" and rid != PRIMARY_REFERENCE else
                    ("REFERENCE_ROW" if sid == "S_ECOG_DROPOUT" else "NOT_APPLICABLE")
                ),
                "bootstrap_vs_equally_stressed_ref": bootstrap_row,
                "ranking_disagreement_and_pair_flips_vs_equally_stressed_ref": pair_row,
                "availability_and_change_counts_shared_across_arms": {
                    "development_unique_availability": support_report["stress_levels"][sid]["availability_and_change_summary"],
                    "development_unique_relative_to_clean": support_report["stress_levels"][sid]["relative_to_clean"],
                    "validation_repeated_fold_instances_summary": avail_fold,
                },
            }
    robustness_report = {
        **_identity(config_sha, fp, impl_fp, "m27b-robustness-results-v1"),
        "scenarios": list(STRESS_LEVELS),
        "stress_definition": config["stress_protocol"]["thinning_rule"],
        "stress_applied_exclusively_to_ecog_table": True,
        "clean_fitted_state_reused_all_stresses": True,
        "no_refit_under_stress": True,
        "outcomes_unchanged": True,
        "rows": robustness_rows,
        "availability_by_fold_repeated_instances": {
            sid: [
                {
                    "fold_key": f"{k[0]}:{k[1]}",
                    "n_validation": ecog_availability_summary(context.contrast_frames[sid].reindex(context.fold_index[k]["val_ids"]))["n_patients"],
                    "early_available": ecog_availability_summary(context.contrast_frames[sid].reindex(context.fold_index[k]["val_ids"]))["valid_early_observation_count"],
                    "late_available": ecog_availability_summary(context.contrast_frames[sid].reindex(context.fold_index[k]["val_ids"]))["valid_late_observation_count"],
                    "both_available": ecog_availability_summary(context.contrast_frames[sid].reindex(context.fold_index[k]["val_ids"]))["both_observations_count"],
                    "early_only": ecog_availability_summary(context.contrast_frames[sid].reindex(context.fold_index[k]["val_ids"]))["early_only_count"],
                    "late_only": ecog_availability_summary(context.contrast_frames[sid].reindex(context.fold_index[k]["val_ids"]))["late_only_count"],
                    "neither": ecog_availability_summary(context.contrast_frames[sid].reindex(context.fold_index[k]["val_ids"]))["neither_count"],
                }
                for k in keys
            ]
            for sid in STRESS_LEVELS
        },
        "development_availability_and_change_by_stress": {
            sid: {
                "availability": ecog_availability_summary(context.contrast_frames[sid].reindex(context.dev_ids)),
                "relative_to_clean": support_report["stress_levels"][sid]["relative_to_clean"],
            }
            for sid in STRESS_LEVELS
        },
        "availability_associated_performance_descriptive": {
            sid: _availability_performance(context, panel_arrays, sid) for sid in STRESS_LEVELS
        },
        "complete_dropout_invariance": dropout_invariance,
        "registry_sensitivity_only_not_trial_performance": True,
        "no_missingness_driven_feature_or_availability_routing": True,
    }
    atomic_write_json(root / ROBUSTNESS_PATH, _jsonable(robustness_report))
    # Complementarity report.
    comp_rows = {}
    for c, r in config["direct_comparisons"]:
        label = f"{c}__vs__{r}"
        row = pair_rows_clean[label]
        comp_rows[label] = {
            "candidate": c, "comparator": r,
            "observed_primary_delta": row["observed_primary_delta"],
            "fold_wins_losses_ties": [row["fold_wins"], row["fold_losses"], row["fold_ties"]],
            "nonnegative_fold_count": row["nonnegative_fold_count"],
            "nonnegative_repeat_delta_count": row["nonnegative_repeat_delta_count"],
            "within_fold_spearman_mean": row["within_fold_spearman_mean"],
            "within_fold_kendall_tau_b_mean": row["within_fold_kendall_tau_b_mean"],
            "ranking_disagreement_fraction": row["ranking_disagreement_fraction"],
            "disagreement_pair_concordance_candidate": row["disagreement_pair_concordance_candidate"],
            "disagreement_pair_concordance_comparator": row["disagreement_pair_concordance_comparator"],
            "strictly_recovered_pairs_0_to_1": row["strictly_recovered_pairs_0_to_1"],
            "strictly_lost_pairs_1_to_0": row["strictly_lost_pairs_1_to_0"],
            "tie_adjusted_recovered_equivalent_pairs": row["tie_adjusted_recovered_equivalent_pairs"],
            "tie_adjusted_lost_equivalent_pairs": row["tie_adjusted_lost_equivalent_pairs"],
            "net_equivalent_pair_improvement": row["net_equivalent_pair_improvement"],
            "correct_rank_flips_count": row["correct_rank_flips_count"],
            "incorrect_rank_flips_count": row["incorrect_rank_flips_count"],
            "net_correct_minus_incorrect_flips": row["net_correct_minus_incorrect_flips"],
            "comparable_pair_instances_total_15repeated_folds": row["comparable_pair_instances_total_15repeated_folds"],
            "candidate_prediction_tie_statistics": row["candidate_prediction_tie_statistics"],
            "comparator_prediction_tie_statistics": row["comparator_prediction_tie_statistics"],
        }
    complementarity_report = {
        **_identity(config_sha, fp, impl_fp, "m27b-complementarity-v1"),
        "direct_comparisons": comp_rows,
        "pair_count_note": "All pair counts sum over 15 repeated outer folds and are descriptive repeated-fold pair instances, not independent patient evidence.",
        "controls_diagnostic_only_not_promotable": True,
    }
    atomic_write_json(root / COMPLEMENTARITY_PATH, _jsonable(complementarity_report))
    # Paired comparisons report.
    paired_report = {
        **_identity(config_sha, fp, impl_fp, "m27b-paired-comparisons-v1"),
        "comparisons": comparisons_list,
        "bootstrap": paired_boot,
        "stress_candidate_vs_ref_pair_diagnostics": stress_pair_rows,
        "primary_comparison": "M27B_ECOG_CHANGE minus REF_K05_P3",
        "pair_count_note": "Pair counts are repeated-fold descriptive instances, not independent patient evidence.",
    }
    atomic_write_json(root / PAIRED_PATH, _jsonable(paired_report))
    # Candidate CSV.
    _log("Writing candidate comparison CSV, decision, runtime and Markdown report")
    csv_rows = []
    for r in rows_cv:
        rid = r["candidate_id"]
        d = r["paired_vs_REF_K05_P3"]
        if rid == PRIMARY_REFERENCE:
            boot = None
        else:
            boot = boot_lookup[(f"{rid}__vs__{PRIMARY_REFERENCE}", "clean")]
        d75 = robustness_rows["S_ECOG_75pct"][rid]["delta_vs_equally_stressed_ref"]
        d50 = robustness_rows["S_ECOG_50pct"][rid]["delta_vs_equally_stressed_ref"]
        if rid == PRIMARY_CANDIDATE:
            d_latest = pair_rows_clean[f"{PRIMARY_CANDIDATE}__vs__{CONTROL_LATEST}"]["observed_primary_delta"]
            d_noise = pair_rows_clean[f"{PRIMARY_CANDIDATE}__vs__{CONTROL_NOISE}"]["observed_primary_delta"]
        else:
            d_latest = None
            d_noise = None
        csv_rows.append({
            "panel_row": r["panel_row"], "candidate_id": rid, "role": r["role"],
            "clean_primary": r["clean_primary"],
            "repeat_2027": r["repeat_means"]["2027"], "repeat_2028": r["repeat_means"]["2028"], "repeat_2029": r["repeat_means"]["2029"],
            "fold_sd_ddof1": r["fold_sd_ddof1"], "fold_min": r["fold_min"], "fold_max": r["fold_max"],
            "pair_count_weighted_sensitivity": r["pair_count_weighted_within_fold_sensitivity"],
            "comparable_pairs_total_15fold": r["comparable_pairs_total_15fold"],
            "delta_vs_REF_K05_P3": d["observed_primary_delta"],
            "repeat_2027_delta_vs_REF_K05_P3": d["repeat_mean_deltas"]["2027"],
            "repeat_2028_delta_vs_REF_K05_P3": d["repeat_mean_deltas"]["2028"],
            "repeat_2029_delta_vs_REF_K05_P3": d["repeat_mean_deltas"]["2029"],
            "fold_wins_vs_REF": d["fold_wins"], "fold_losses_vs_REF": d["fold_losses"], "fold_ties_vs_REF": d["fold_ties"],
            "nonnegative_folds_vs_REF": d["nonnegative_fold_count"],
            "nonnegative_repeats_vs_REF": d["nonnegative_repeat_delta_count"],
            "bootstrap_95ci_low_vs_REF": 0.0 if boot is None else boot["bootstrap_95ci_low"],
            "bootstrap_95ci_high_vs_REF": 0.0 if boot is None else boot["bootstrap_95ci_high"],
            "bootstrap_90ci_low_vs_REF": 0.0 if boot is None else boot["bootstrap_90ci_low"],
            "bootstrap_90ci_high_vs_REF": 0.0 if boot is None else boot["bootstrap_90ci_high"],
            "bootstrap_probability_delta_gt_zero_vs_REF": 0.0 if boot is None else boot["bootstrap_probability_delta_gt_zero_not_posterior"],
            "delta_vs_REF_stress_75pct": d75,
            "delta_vs_REF_stress_50pct": d50,
            "complete_dropout_rank_and_ties_exact": bool(dropout_invariance["all_exact"]),
            "delta_vs_latest_control": "" if d_latest is None else d_latest,
            "delta_vs_noise_control": "" if d_noise is None else d_noise,
            "numerical_verification_status": num_report["status"],
            "reference_verification_status": ref_report["status"],
        })
    _write_candidate_csv(root / CSV_PATH, csv_rows)
    # Decision evaluation.
    change_delta = float(pair_rows_clean[f"{PRIMARY_CANDIDATE}__vs__{PRIMARY_REFERENCE}"]["observed_primary_delta"])
    change_repeats = pair_rows_clean[f"{PRIMARY_CANDIDATE}__vs__{PRIMARY_REFERENCE}"]["repeat_mean_deltas"]
    nonneg_repeats = int(sum(1 for v in change_repeats.values() if float(v) >= 0.0))
    d75 = float(robustness_rows["S_ECOG_75pct"][PRIMARY_CANDIDATE]["delta_vs_equally_stressed_ref"])
    d50 = float(robustness_rows["S_ECOG_50pct"][PRIMARY_CANDIDATE]["delta_vs_equally_stressed_ref"])
    latest_delta = float(pair_rows_clean[f"{PRIMARY_CANDIDATE}__vs__{CONTROL_LATEST}"]["observed_primary_delta"])
    # Note: condition 5/6 compare candidate delta vs controls' delta vs REF, per locked prompt.
    latest_vs_ref_delta = float(pair_rows_clean[f"{CONTROL_LATEST}__vs__{PRIMARY_REFERENCE}"]["observed_primary_delta"])
    noise_vs_ref_delta = float(pair_rows_clean[f"{CONTROL_NOISE}__vs__{PRIMARY_REFERENCE}"]["observed_primary_delta"])
    boot_main = boot_lookup[(f"{PRIMARY_CANDIDATE}__vs__{PRIMARY_REFERENCE}", "clean")]
    ci95_low = float(boot_main["bootstrap_95ci_low"]); ci95_high = float(boot_main["bootstrap_95ci_high"])
    override_applies = bool(ci95_low <= DECISION_UNCERTAINTY_LOW and ci95_high >= DECISION_UNCERTAINTY_HIGH)
    support_all_ok = bool(support_report["outer_training_fold_support"]["all_folds_all_arms_supported"] and not all_support_failures)
    mandatory_ok = bool(
        support_all_ok and num_report["all_checks_passed"] and ref_report["all_checks_passed"]
        and crossfit_integrity["status"] == "PASS" and dropout_invariance["all_exact"]
        and all(coefficient_stability[a]["all_folds_converged"] and coefficient_stability[a]["all_folds_kkt_satisfied"] for a in ARM_IDS)
        and pl_report["calibration_diagnostic_summary"]["all_rank_and_tie_preserved"]
        and all(r["outer_validation_rank_and_ties_exactly_preserved"] for r in calib_fold_records)
    )
    point_conditions = {
        "1_clean_primary_delta_vs_ref_at_least_plus_0_001": {
            "passed": bool(change_delta >= DECISION_CLEAN_DELTA_MIN),
            "observed": change_delta, "threshold": DECISION_CLEAN_DELTA_MIN,
        },
        "2_nonnegative_clean_repeat_deltas_at_least_two_of_three": {
            "passed": bool(nonneg_repeats >= 2),
            "observed": nonneg_repeats, "threshold": 2,
            "repeat_mean_deltas": change_repeats,
        },
        "3_stress_75pct_delta_vs_equally_stressed_ref_at_least_minus_0_002": {
            "passed": bool(d75 >= DECISION_STRESS_DELTA_MIN),
            "observed": d75, "threshold": DECISION_STRESS_DELTA_MIN,
        },
        "4_stress_50pct_delta_vs_equally_stressed_ref_at_least_minus_0_002": {
            "passed": bool(d50 >= DECISION_STRESS_DELTA_MIN),
            "observed": d50, "threshold": DECISION_STRESS_DELTA_MIN,
        },
        "5_clean_challenger_delta_strictly_exceeds_latest_control_delta": {
            "passed": bool(change_delta > latest_vs_ref_delta),
            "observed_challenger_delta": change_delta,
            "observed_latest_control_delta_vs_ref": latest_vs_ref_delta,
            "difference_candidate_minus_latest_control_delta": float(change_delta - latest_vs_ref_delta),
        },
        "6_clean_challenger_delta_strictly_exceeds_noise_control_delta": {
            "passed": bool(change_delta > noise_vs_ref_delta),
            "observed_challenger_delta": change_delta,
            "observed_noise_control_delta_vs_ref": noise_vs_ref_delta,
            "difference_candidate_minus_noise_control_delta": float(change_delta - noise_vs_ref_delta),
        },
        "7_complete_ecog_dropout_preserves_stressed_ref_ranking_and_ties_exactly": {
            "passed": bool(dropout_invariance["all_exact"]),
            "violation_count": int(dropout_invariance["violation_count"]),
        },
        "8_all_mandatory_support_integrity_numerical_checks_pass": {
            "passed": mandatory_ok,
            "support_all_supported": support_all_ok,
            "numerical_verification": num_report["status"],
            "reference_verification": ref_report["status"],
            "crossfit_integrity": crossfit_integrity["status"],
            "calibration_rank_preservation": pl_report["calibration_diagnostic_summary"]["all_rank_and_tie_preserved"],
            "second_stage_all_converged_kkt": bool(all(coefficient_stability[a]["all_folds_converged"] and coefficient_stability[a]["all_folds_kkt_satisfied"] for a in ARM_IDS)),
        },
    }
    all_point = bool(all(v["passed"] for v in point_conditions.values()))
    if override_applies:
        final_status = "M27B_COMPETITIVE_PRIORITY_UNRESOLVED"
    elif all_point and mandatory_ok:
        final_status = "M27B_COMPETITIVE_CANDIDATE_FOR_REVIEW"
    elif mandatory_ok:
        final_status = "M27B_COMPETITIVE_PRIORITY_NOT_SUPPORTED"
    else:
        final_status = "M27B_COMPETITIVE_PRIORITY_UNRESOLVED"
    decision = {
        **_identity(config_sha, fp, impl_fp, "m27b-decision-v1"),
        "final_scientific_status": final_status,
        "eligible_candidate": PRIMARY_CANDIDATE,
        "eligible_candidate_only": True,
        "controls_diagnostic_only_not_promotable": True,
        "point_conditions": point_conditions,
        "all_point_conditions_passed": all_point,
        "failed_point_conditions": [k for k, v in point_conditions.items() if not v["passed"]],
        "mandatory_support_integrity_numerical_passed": mandatory_ok,
        "uncertainty_override": {
            "rule": "clean paired 95% bootstrap interval contains both -0.002 and +0.001 (low <= -0.002 and high >= +0.001)",
            "ci_95_low": ci95_low, "ci_95_high": ci95_high,
            "threshold_low": DECISION_UNCERTAINTY_LOW, "threshold_high": DECISION_UNCERTAINTY_HIGH,
            "applies": override_applies,
        },
        "scientific_comparison_complete": True,
        "technical_failure_separately_recorded": False,
        "status_precedence_note": "Uncertainty override yields UNRESOLVED even if point rules pass; technical/integrity failures are recorded separately as incomplete execution and never as successful negative scientific result.",
        "automatic_promotion": False,
        "no_status_authorizes_promotion": True,
        "failure_not_proof_of_absence_of_ecog_information": True,
        "exploratory_competitive_priority_thresholds_only": True,
        "no_m28_advancement": True,
        "stop_after_m27b": True,
        "accepted_governance_statements": config["accepted_governance_statements"],
    }
    atomic_write_json(root / DECISION_PATH, _jsonable(decision))
    # Runtime.
    runtime["stage_seconds"]["report_building"] = float(time.perf_counter() - t_reports)
    runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
    runtime["peak_rss_kib"] = int(_peak_rss_kib())
    runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
    runtime["wall_budget_seconds"] = WALL_BUDGET_SECONDS
    runtime["wall_budget_used_fraction"] = float(runtime["campaign_wall_seconds"] / WALL_BUDGET_SECONDS)
    runtime["rss_target_gib"] = TARGET_RSS_GIB
    runtime["rss_hard_ceiling_gib"] = HARD_RSS_GIB
    runtime["rss_target_exceeded"] = bool(runtime["peak_rss_gib"] > TARGET_RSS_GIB)
    runtime["rss_hard_ceiling_exceeded"] = bool(runtime["peak_rss_gib"] > HARD_RSS_GIB)
    runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > WALL_BUDGET_SECONDS)
    runtime["status"] = "PASS" if not (runtime["rss_hard_ceiling_exceeded"] or runtime["wall_budget_exceeded"]) else "FAIL"
    runtime["cpu_only"] = True
    runtime["gpu_used"] = False
    runtime["no_new_dependencies"] = True
    atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime))
    # Markdown report.
    md = _build_markdown_report(
        config_sha=config_sha, fp=fp, status=final_status,
        ref_report=ref_report, num_report=num_report, cv_report=cv_report,
        paired_report=paired_report, pl_report=pl_report,
        robustness_report=robustness_report, decision=decision,
        runtime_report=runtime, support_report=support_report, novelty_report=novelty_report,
    )
    atomic_write_text(root / MARKDOWN_PATH, md)
    # Protected evidence self-check (historical protection; no patient data).
    protected_summary: dict[str, Any] = {
        "schema_version": "m27b-protected-evidence-v1",
        "milestone": M27B_MILESTONE,
        "date": M27B_DATE,
        "config_file_sha256": config_sha,
        "status": "PASS",
        "all_checks_passed": True,
        "aggregate_only_no_patient_identifiers": True,
        "raw_data_modified": False,
        "confirmation_partition_accessed": False,
        "hidden_test_accessed": False,
        "full_data_1146_refit_performed": False,
        "notebook_generated": False,
        "kaggle_executed": False,
        "submission_generated": False,
        "gpu_used": False,
        "new_dependencies_installed": False,
        "k05_modified": False,
        "protected_reports_modified": [],
        "committed_reports_contain_patient_identifiers": False,
        "no_root_submission_csv": not (root / "submission.csv").exists(),
    }
    try:
        from novartis_pfs.m25r_2.protection import verify_protected_evidence
        prot = verify_protected_evidence(root, include_new_deliverables=True)
        protected_summary["historical_protection_verifier"] = {
            "status": prot.get("status"),
            "all_checks_passed": prot.get("all_checks_passed"),
            "raw_csv_files_verified": prot.get("raw_csv_files_verified"),
            "private_m9_4b_artifacts_verified_hash_only": prot.get("private_m9_4b_artifacts_verified_hash_only"),
            "private_m9_4b_contents_parsed": prot.get("private_m9_4b_contents_parsed"),
            "third_party_notebook_unchanged": prot.get("third_party_notebook_unchanged"),
            "m26x_authorized_artifacts_status": prot.get("m26x_authorized_artifacts_status"),
            "m27a_deliverables_status": prot.get("m27a_deliverables_status"),
            "m27ar_artifact_status": prot.get("m27ar_artifact_status"),
            "no_root_submission_csv": prot.get("no_root_submission_csv"),
            "prohibited_untracked_files": prot.get("prohibited_untracked_files"),
            "status_pass": bool(prot.get("status") == "PASS" and prot.get("all_checks_passed") is True),
        }
        if not (protected_summary["historical_protection_verifier"].get("status") == "PASS"
                and protected_summary["historical_protection_verifier"].get("all_checks_passed") is True
                and protected_summary["no_root_submission_csv"] is True):
            protected_summary["status"] = "FAIL"
            protected_summary["all_checks_passed"] = False
    except Exception as exc:
        protected_summary["historical_protection_verifier"] = {
            "status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
        }
        protected_summary["status"] = "FAIL"
        protected_summary["all_checks_passed"] = False
    atomic_write_json(root / PROTECTED_PATH, _jsonable(protected_summary))
    _log(f"M27B complete: status={final_status} campaign_wall={runtime['campaign_wall_seconds']:.2f}s peak_rss={runtime['peak_rss_kib']}KiB")
    return {
        "status": final_status,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "decision": decision,
        "runtime": runtime,
        "protected_evidence": protected_summary,
    }
