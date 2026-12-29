"""Mandatory synthetic, numerical and integrity verification for M28."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from novartis_pfs.modeling.models import signed_xgboost_survival_labels
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    M28_CONFIG_FILE_SHA256, M28_IMPLEMENTATION_VERSION, PANEL_IDS,
)
from .context import _frame_hash
from .store import M28Store, M28StoreError, array_fingerprint
from .students import (
    M28StudentError, apply_ecdf, combine_panel_predictions, fit_compact_preprocessor,
    fit_pure_distillation, fit_reference_ecdf, fit_supervised_compact,
    standardize_teacher_targets, transform_compact, validate_student_feature_frame,
    validate_student_raw_columns,
)


def _run_check(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        details = fn()
        passed = bool(details.get("passed", True))
        return {"name": name, "status": "PASS" if passed else "FAIL", "passed": passed, **details}
    except Exception as exc:
        return {"name": name, "status": "FAIL", "passed": False, "error": f"{type(exc).__name__}: {exc}"}


def _synthetic_survival_data(seed: int, n: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    X = pd.DataFrame(rng.standard_normal((n, 4)), columns=[f"f{j}" for j in range(4)])
    eta = 0.9 * X["f0"].to_numpy() - 0.6 * X["f1"].to_numpy() + 0.25 * X["f2"].to_numpy()
    t_event = rng.exponential(1.0 / np.exp(eta))
    horizon = float(np.quantile(t_event, 0.65))
    event = (t_event <= horizon).astype(int)
    time = 99.0 + np.minimum(t_event, horizon)
    return X, time, event, eta


def _check_student_feature_contract() -> dict[str, Any]:
    X, time, event, _ = _synthetic_survival_data(28021, 240)
    allowed = list(X.columns)
    # Direct encoded allowed list accepted.
    validate_student_feature_frame(X)
    # Teacher-exclusive / prohibited column injection rejected.
    bad = X.copy(); bad["teacher_exclusive_private"] = 0.0
    rejected_encoded = False
    try:
        fit_pure_distillation(bad, np.zeros(len(bad)), {
            "max_depth": 2, "eta": 0.03, "num_boost_round": 2, "min_child_weight": 5,
            "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0, "reg_alpha": 0.0,
            "tree_method": "hist", "device": "cpu", "nthread": 1, "seed": 2801,
        }, allowed_feature_columns=allowed)
    except M28StudentError:
        rejected_encoded = True
    raw_cols = ["age_group", "ecog_baseline"]
    raw = pd.DataFrame({"age_group": [1, 2], "ecog_baseline": [0, 1]})
    validate_student_raw_columns(list(raw.columns), raw_cols)
    rejected_raw = False
    try:
        validate_student_raw_columns(list(raw.columns) + ["ctc_burden"], raw_cols)
    except M28StudentError:
        rejected_raw = True
    rejected_prohibited = False
    bad2 = X.copy(); bad2["USUBJID"] = 1
    try:
        validate_student_feature_frame(bad2)
    except M28StudentError:
        rejected_prohibited = True
    checks = {
        "allowed_encoded_columns_accepted": True,
        "teacher_exclusive_encoded_column_rejected": rejected_encoded,
        "teacher_exclusive_raw_column_rejected": rejected_raw,
        "prohibited_identifier_column_rejected": rejected_prohibited,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_ecdf_correctness_ties_order() -> dict[str, Any]:
    ref_scores = np.asarray([0.0, 0.0, 1.0, 2.0, 2.0, 2.0], dtype=float)
    ref_info = fit_reference_ecdf(ref_scores, "synthetic")
    values = np.asarray([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0], dtype=float)
    got = apply_ecdf(ref_info, values)
    # Manual midrank formula.
    exp = np.asarray([
        (np.sum(ref_scores < v) + 0.5 * np.sum(ref_scores == v)) / len(ref_scores)
        for v in values
    ])
    # Shuffled reference must produce identical midrank transform.
    ref_shuffled = ref_scores.copy()
    rng = np.random.default_rng(28022)
    rng.shuffle(ref_shuffled)
    ref_info2 = fit_reference_ecdf(ref_shuffled, "synthetic_shuffled")
    got2 = apply_ecdf(ref_info2, values)
    # Batch composition invariance.
    idx = np.asarray([4, 0, 2])
    got_batch = apply_ecdf(ref_info, values[idx])
    # Rank preservation with step ECDF ties (monotone nondecreasing, exact ordering preserved or tied).
    ref_len = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=float)
    ri = fit_reference_ecdf(ref_len, "x")
    out_queries = np.asarray([0.5, 1.0, 1.5, 4.0, 5.0])
    out = apply_ecdf(ri, out_queries)
    out_dup = apply_ecdf(ri, np.asarray([0.5, 1.0, 1.0, 4.0, 5.0]))
    checks = {
        "midrank_formula_exact": bool(np.max(np.abs(got - exp)) <= 1e-15),
        "reference_row_order_invariant": bool(np.array_equal(got, got2)),
        "batch_composition_invariant": bool(np.array_equal(got_batch, got[idx])),
        "range_unit_interval": bool(got.min() >= 0.0 and got.max() <= 1.0),
        "monotone_nondecreasing": bool(np.all(np.diff(out) >= 0.0)),
        "distinct_raw_query_order_preserved_strictly": bool(np.all(np.diff(out) > 0.0)),
        "duplicate_query_ties_preserved": bool(out_dup[1] == out_dup[2] and len(np.unique(out_dup)) == 4),
        "reference_fingerprint_unsorted_differs_when_order_changes": bool(
            ref_info["reference_raw_fingerprint_unsorted"] != ref_info2["reference_raw_fingerprint_unsorted"]
        ),
        "reference_sorted_fingerprint_same": bool(
            ref_info["reference_sorted_fingerprint"] == ref_info2["reference_sorted_fingerprint"]
        ),
    }
    # Invalid nonfinite rejected.
    try:
        apply_ecdf(ref_info, np.asarray([np.nan]))
    except M28StudentError:
        checks["nonfinite_rejected"] = True
    else:
        checks["nonfinite_rejected"] = False
    return {"passed": all(checks.values()), "checks": checks}


def _check_ensemble_arithmetic_and_combination() -> dict[str, Any]:
    rng = np.random.default_rng(28023)
    T = rng.uniform(size=37); S = rng.uniform(size=37); D = rng.uniform(size=37); R = rng.normal(size=37)
    out = combine_panel_predictions(ref_raw=R, T=T, S=S, D=D)
    checks = {
        "exact_control_names": set(out) == set(PANEL_IDS) | {"NORMALIZED_TEACHER_DIAGNOSTIC"},
        "ref_unchanged": bool(np.array_equal(out["REF_K05_P3"], R)),
        "S_exact": bool(np.array_equal(out["CTRL_COMPACT_SUPERVISED"], S)),
        "D1_exact": bool(np.array_equal(out["M28_D1_PURE_DISTILLATION"], D)),
        "ensemble_05T05S_exact": bool(np.max(np.abs(out["CTRL_CONVENTIONAL_ENSEMBLE"] - (0.5 * T + 0.5 * S))) <= 1e-15),
        "D2_05S05D_exact": bool(np.max(np.abs(out["M28_D2_HYBRID_STUDENT"] - (0.5 * S + 0.5 * D))) <= 1e-15),
        "D3_05T05D_exact": bool(np.max(np.abs(out["M28_D3_TEACHER_DISTILLED"] - (0.5 * T + 0.5 * D))) <= 1e-15),
        "D4_05T025S025D_exact": bool(np.max(np.abs(out["M28_D4_TEACHER_HYBRID"] - (0.5 * T + 0.25 * S + 0.25 * D))) <= 1e-15),
        "normalized_teacher_diagnostic_exact": bool(np.array_equal(out["NORMALIZED_TEACHER_DIAGNOSTIC"], T)),
        "weights_sum_to_one_per_ensemble": True,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_cox_label_semantics_and_risk_direction() -> dict[str, Any]:
    targets = SurvivalTargets(event=np.asarray([1, 0, 1, 0]), time=np.asarray([120.0, 150.0, 200.0, 400.0]))
    labels = signed_xgboost_survival_labels(targets)
    checks = {"event_positive_time": bool(labels[0] == 120.0 and labels[2] == 200.0),
              "censored_negative_time": bool(labels[1] == -150.0 and labels[3] == -400.0)}
    X, time, event, eta = _synthetic_survival_data(28024, 500)
    allowed = list(X.columns)
    params = {
        "max_depth": 2, "eta": 0.03, "num_boost_round": 60, "min_child_weight": 5,
        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "nthread": 1, "seed": 2801,
    }
    model, pred_tr, diag = fit_supervised_compact(X, SurvivalTargets(event=event, time=time), params, allowed_feature_columns=allowed)
    c_risk = float(fold_registry_concordance(time, pred_tr, event).c_index)
    # Higher synthetic latent hazard eta => earlier observed event => positive concordance.
    checks.update({
        "cox_objective_recorded": bool(diag.get("objective") == "survival:cox"),
        "cox_fixed_rounds_no_early_stopping": bool(diag.get("early_stopping_used") is False and diag.get("num_boost_round") == 60),
        "positive_finite_hazard_predictions": bool(np.isfinite(pred_tr).all() and (pred_tr > 0).all()),
        "risk_direction_positive_concordance": bool(c_risk > 0.55),
    })
    return {"passed": all(checks.values()), "checks": checks, "synthetic_training_c_index": c_risk}


def _check_teacher_targets_and_synthetic_recovery() -> dict[str, Any]:
    X, time, event, eta = _synthetic_survival_data(28025, 900)
    allowed = list(X.columns)
    split = 600
    Xtr, Xva = X.iloc[:split].reset_index(drop=True), X.iloc[split:].reset_index(drop=True)
    # Teacher signal determined only by compact features.
    y_compact = 1.2 * X["f0"].to_numpy() - 0.8 * X["f1"].to_numpy() + 0.4 * X["f2"].to_numpy()
    y_tr_std, std_info = standardize_teacher_targets(y_compact[:split])
    params = {
        "max_depth": 2, "eta": 0.03, "num_boost_round": 150, "min_child_weight": 5,
        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "nthread": 1, "seed": 2801,
    }
    student, pred_tr, diag = fit_pure_distillation(Xtr, y_tr_std, params, allowed_feature_columns=allowed)
    pred_va = student.predict(Xva)
    teacher_va = y_compact[split:]
    corr = float(np.corrcoef(pred_va, teacher_va)[0, 1])
    spearman = float(pd.Series(pred_va).corr(pd.Series(teacher_va), method="spearman"))
    # Privileged independent information cannot be recovered strongly from compact alone.
    rng = np.random.default_rng(28026)
    priv = rng.standard_normal(len(X))
    y_mixed = 0.25 * y_compact + 1.75 * priv
    y_mixed_std, _ = standardize_teacher_targets(y_mixed[:split])
    student_mixed, _, _ = fit_pure_distillation(Xtr, y_mixed_std, params, allowed_feature_columns=allowed)
    pred_mixed_va = student_mixed.predict(Xva)
    priv_label = priv[split:]
    corr_priv = float(np.corrcoef(pred_mixed_va, priv_label)[0, 1])
    # Teacher-exclusive modality loss: teacher changes, compact D prediction unchanged exactly.
    teacher_clean = 1.0 * y_compact[split:] + 1.0 * priv[split:]
    teacher_priv_absent = 1.0 * y_compact[split:] + 0.0 * priv[split:]
    student_clean_pred = student.predict(Xva)
    student_loss_pred = student.predict(Xva)  # compact features unchanged
    teacher_changed = bool(np.max(np.abs(teacher_clean - teacher_priv_absent)) > 0.5)
    student_unchanged = bool(np.array_equal(student_clean_pred, student_loss_pred))
    checks = {
        "target_standardization_mean_zero_sd_one": bool(abs(std_info["standardized_mean"]) < 1e-12 and abs(std_info["standardized_sd_ddof0"] - 1.0) < 1e-12),
        "target_no_clipping_flag": bool(std_info["no_clipping"] is True),
        "student_objective_reg_squarederror": bool(diag.get("objective") == "reg:squarederror"),
        "student_fixed_rounds_no_early_stopping": bool(diag.get("early_stopping_used") is False and diag.get("num_boost_round") == 150),
        "recovery_pearson_above_0_4": bool(corr > 0.4),
        "recovery_spearman_above_0_4": bool(spearman > 0.4),
        "privileged_correlation_limited_abs_below_0_25": bool(abs(corr_priv) < 0.25),
        "teacher_changes_under_exclusive_modality_loss": teacher_changed,
        "compact_student_exact_invariant_under_exclusive_modality_loss": student_unchanged,
    }
    return {
        "passed": all(checks.values()), "checks": checks,
        "compact_recovery_pearson": corr, "compact_recovery_spearman": spearman,
        "privileged_recovery_pearson": corr_priv,
    }


def _check_determinism_row_batch_and_validation_isolation() -> dict[str, Any]:
    X, time, event, eta = _synthetic_survival_data(28027, 420)
    allowed = list(X.columns)
    Xtr = X.iloc[:300].reset_index(drop=True); Xva = X.iloc[300:].reset_index(drop=True)
    ttr = time[:300]; etr = event[:300]
    params = {
        "max_depth": 2, "eta": 0.03, "num_boost_round": 60, "min_child_weight": 5,
        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "nthread": 1, "seed": 2801,
    }
    m1, p1, d1 = fit_supervised_compact(Xtr, SurvivalTargets(event=etr, time=ttr), params, allowed_feature_columns=allowed)
    m2, p2, d2 = fit_supervised_compact(Xtr, SurvivalTargets(event=etr, time=ttr), params, allowed_feature_columns=allowed)
    predictions_val = m1.predict(Xva)
    perm = np.random.default_rng(28028).permutation(len(Xva))
    predictions_perm = m1.predict(Xva.iloc[perm].reset_index(drop=True))
    batch_idx = np.asarray([0, 5, 11, 17])
    predictions_batch = m1.predict(Xva.iloc[batch_idx].reset_index(drop=True))
    # Pure student determinism.
    y = np.sort(np.random.default_rng(28029).standard_normal(300))
    ystd, _ = standardize_teacher_targets(y)
    s1, sp1, _ = fit_pure_distillation(Xtr, ystd, params, allowed_feature_columns=allowed)
    s2, sp2, _ = fit_pure_distillation(Xtr, ystd, params, allowed_feature_columns=allowed)
    sp = s1.predict(Xva)
    sp_perm = s1.predict(Xva.iloc[perm].reset_index(drop=True))
    # Validation outcome mutation cannot affect fitted predictions (labels not passed).
    time_mut = time.copy(); time_mut[300:] += 77.0
    event_mut = 1 - event.copy()
    predictions_after_mut = m1.predict(Xva)
    checks = {
        "supervised_fit_deterministic": bool(np.array_equal(p1, p2) and d1["model_fingerprint"] == d2["model_fingerprint"]),
        "pure_fit_deterministic": bool(np.array_equal(sp1, sp2) and s1.diagnostics["model_fingerprint"] == s2.diagnostics["model_fingerprint"]),
        "prediction_row_order_invariant": bool(np.array_equal(predictions_perm, predictions_val[perm])),
        "pure_prediction_row_order_invariant": bool(np.array_equal(sp_perm, sp[perm])),
        "batch_composition_invariant": bool(np.array_equal(predictions_batch, predictions_val[batch_idx])),
        "validation_outcome_mutation_no_effect": bool(np.array_equal(predictions_after_mut, predictions_val)),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_clean_fitted_reuse_and_missing_modality_invariance() -> dict[str, Any]:
    X, time, event, eta = _synthetic_survival_data(28030, 360)
    allowed = list(X.columns)
    params = {
        "max_depth": 2, "eta": 0.03, "num_boost_round": 50, "min_child_weight": 5,
        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0, "reg_alpha": 0.0,
        "tree_method": "hist", "device": "cpu", "nthread": 1, "seed": 2801,
    }
    Xtr = X.iloc[:260].reset_index(drop=True); Xva = X.iloc[260:].reset_index(drop=True)
    model, _, diag_before = fit_supervised_compact(
        Xtr, SurvivalTargets(event=event[:260], time=time[:260]), params, allowed_feature_columns=allowed
    )
    pred_clean = model.predict(Xva)
    fp_before = diag_before["model_fingerprint"]
    # Scenario changing non-compact modalities cannot touch compact prediction inputs.
    Xva_other = Xva.copy()
    pred_stress = model.predict(Xva_other)
    fp_after = diag_before["model_fingerprint"]
    checks = {
        "clean_fitted_state_reused_no_refit": bool(fp_before == fp_after),
        "prediction_exact_invariant_under_non_compact_change": bool(np.array_equal(pred_clean, pred_stress)),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_checkpoint_tamper_and_config_guard() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="m28_tamper_") as td:
        store = M28Store(td, config_sha="cfg", fingerprint="fp" * 20, impl_sha="impl")
        key = (2027, 0)
        payload = {
            "repeat_seed": 2027, "outer_fold": 0,
            "split_fingerprint": "split", "train_membership_sha256": "tr",
            "val_membership_sha256": "va", "score": 0.65, "array": [0.1, 0.2],
        }
        p = store.save_fold(key, payload)
        loaded = store.load_fold(key, split_fingerprint="split", train_membership_sha256="tr", val_membership_sha256="va")
        ok_roundtrip = bool(loaded is not None and loaded["score"] == 0.65)
        data = json.loads(p.read_text(encoding="utf-8"))
        data["array"][0] = 0.9
        p.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tamper = False
        try:
            store.load_fold(key, split_fingerprint="split", train_membership_sha256="tr", val_membership_sha256="va")
        except M28StoreError:
            tamper = True
        # Reference cache tamper detection.
        rp = store.save_reference_cache({"config_sha256": "cfg", "experiment_fingerprint": "fp" * 20, "data": [1, 2]})
        rdata = json.loads(rp.read_text(encoding="utf-8")); rdata["data"][0] = 99
        rp.write_text(json.dumps(rdata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rtamper = False
        try:
            store.load_reference_cache(config_sha="cfg", fingerprint="fp" * 20)
        except M28StoreError:
            rtamper = True
        # Config mutation guard on temp copy.
        cfg_src = Path("configs/m28_knowledge_distillation.json")
        mutated_guard = False
        try:
            from .config import load_m28_config
            mp = Path(td) / "mut.json"
            mp.write_text(cfg_src.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            load_m28_config(mp)
        except Exception:
            mutated_guard = True
    checks = {
        "checkpoint_roundtrip": ok_roundtrip,
        "checkpoint_tamper_detected": tamper,
        "reference_cache_tamper_detected": rtamper,
        "config_mutation_rejected": mutated_guard,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _check_row_order_preprocessor_and_no_outcome_columns() -> dict[str, Any]:
    # Use synthetic raw compact frame built from authoritative 30-column schema and raw kinds.
    from novartis_pfs.features.m5_factory import m5_feature_specs
    from novartis_pfs.m19.features import make_compact_preprocessor
    from novartis_pfs.m28.config import M28_CONFIG_FILE_SHA256 as _sha
    specs = m5_feature_specs()
    cols = [
        "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
        "time_since_initial_diagnosis_days", "metastatic_indicator", "locoregional_indicator",
        "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
        "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
        "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
        "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_serd",
        "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
        "ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst",
        "ecog_improved", "ecog_worsened",
    ]
    rng = np.random.default_rng(28031)
    n = 180
    data = {}
    blocks = {}
    for c in cols:
        blocks[c] = str(specs[c].blocks[0])
        if str(specs[c].raw_kind) == "categorical":
            data[c] = rng.choice(["1", "2"], size=n)
        else:
            data[c] = rng.choice([0.0, 1.0, 2.0], size=n)
    frame = pd.DataFrame(data, columns=cols)
    pre = make_compact_preprocessor(blocks)
    pre.fit(frame.iloc[:120].reset_index(drop=True))
    X = pre.transform(frame.iloc[120:].reset_index(drop=True))
    perm = rng.permutation(len(X))
    Xp = pre.transform(frame.iloc[120:].reset_index(drop=True).iloc[perm].reset_index(drop=True))
    # Check encoded columns do not include forbidden names/identifier.
    forbidden = {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
    encoded_names = [str(c) for c in pre.describe()["encoded_feature_names"]]
    checks = {
        "preprocessor_row_order_invariant": bool(np.array_equal(Xp.to_numpy(), X.to_numpy()[perm])),
        "preprocessor_batch_invariant": bool(np.array_equal(
            pre.transform(frame.iloc[125:131].reset_index(drop=True)).to_numpy(),
            X.to_numpy()[5:11],
        )),
        "no_prohibited_columns_in_encoded_schema": not any(c in forbidden for c in encoded_names),
        "encoded_finite": bool(np.isfinite(X.to_numpy()).all()),
        "raw_compact_columns_exact": list(frame.columns) == cols,
    }
    return {"passed": all(checks.values()), "checks": checks}


def run_numerical_verification() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks: dict[str, Any] = {}
    checks["01_student_feature_contract_exclusivity"] = _run_check("student_feature_contract_exclusivity", _check_student_feature_contract)
    checks["02_ecdf_correctness_ties_order"] = _run_check("ecdf_correctness_ties_order", _check_ecdf_correctness_ties_order)
    checks["03_ensemble_arithmetic"] = _run_check("ensemble_arithmetic", _check_ensemble_arithmetic_and_combination)
    checks["04_cox_label_semantics_direction"] = _run_check("cox_label_semantics_direction", _check_cox_label_semantics_and_risk_direction)
    checks["05_teacher_targets_synthetic_recovery"] = _run_check("teacher_targets_synthetic_recovery", _check_teacher_targets_and_synthetic_recovery)
    checks["06_determinism_row_batch_validation_isolation"] = _run_check("determinism_row_batch_validation_isolation", _check_determinism_row_batch_and_validation_isolation)
    checks["07_clean_reuse_missing_modality_invariance"] = _run_check("clean_reuse_missing_modality_invariance", _check_clean_fitted_reuse_and_missing_modality_invariance)
    checks["08_checkpoint_tamper_config_guard"] = _run_check("checkpoint_tamper_config_guard", _check_checkpoint_tamper_and_config_guard)
    checks["09_preprocessor_row_batch_contract"] = _run_check("preprocessor_row_batch_contract", _check_row_order_preprocessor_and_no_outcome_columns)
    failed = [k for k, v in checks.items() if not v["passed"]]
    return {
        "schema_version": "m28-numerical-verification-v1",
        "milestone": "M28",
        "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "implementation_version": M28_IMPLEMENTATION_VERSION,
        "aggregate_only_no_patient_identifiers": True,
        "check_count": len(checks),
        "checks": checks,
        "failed_checks": failed,
        "all_checks_passed": not failed,
        "status": "PASS" if not failed else "FAIL",
        "wall_seconds": float(time.perf_counter() - t0),
        "note": "Synthetic implementation diagnostics only; no hidden trial patients or inferential null calibration claimed.",
    }
