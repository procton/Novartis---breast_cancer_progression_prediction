"""M28 complete outer-fold teacher cross-fitting, student fitting and stress inference."""

from __future__ import annotations

import json
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from novartis_pfs.m25r_2.context import slice_frame_by_ids
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_44, DIAGNOSTIC_TEACHER_ID, PANEL_IDS, STRESS_STATES, sha256_text,
)
from .context import M28Context, _frame_hash
from .reference import M28ReferenceError, predict_teacher_scenario
from .store import array_fingerprint, sorted_reference_fingerprint
from .students import (
    M28StudentError, apply_ecdf, build_teacher_crossfit_targets,
    combine_panel_predictions, fit_compact_preprocessor, fit_pure_distillation,
    fit_reference_ecdf, fit_supervised_compact, standardize_teacher_targets,
    transform_compact, validate_student_raw_columns,
)


class M28FoldError(RuntimeError):
    """M28 fold fitting, prediction or integrity failure."""


def _rank_tie_structure_identical(a: np.ndarray, b: np.ndarray) -> bool:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if aa.shape != bb.shape or len(aa) == 0:
        return False
    return bool(np.array_equal(np.sign(aa[:, None] - aa[None, :]), np.sign(bb[:, None] - bb[None, :])))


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


def _norm_stats(arr: np.ndarray) -> dict[str, Any]:
    a = np.asarray(arr, dtype=float).reshape(-1)
    return {
        "n": int(len(a)), "min": float(a.min()), "max": float(a.max()),
        "mean": float(a.mean()), "sd_ddof0": float(a.std(ddof=0)),
        "median": float(np.median(a)), "unique_count": int(len(np.unique(a))),
    }


def _normalization_diag(raw: np.ndarray, norm: np.ndarray, times: np.ndarray, events: np.ndarray) -> dict[str, Any]:
    r = np.asarray(raw, dtype=float).reshape(-1)
    n = np.asarray(norm, dtype=float).reshape(-1)
    sc_raw = float(fold_registry_concordance(times, r, events).c_index)
    sc_norm = float(fold_registry_concordance(times, n, events).c_index)
    rank_exact = _rank_tie_structure_identical(r, n)
    ranks_r = pd.Series(r).rank(method="average").to_numpy()
    ranks_n = pd.Series(n).rank(method="average").to_numpy()
    return {
        "raw_stats": _norm_stats(r),
        "normalized_stats": _norm_stats(n),
        "raw_c_index": sc_raw,
        "normalized_c_index": sc_norm,
        "normalization_induced_c_index_change": float(sc_norm - sc_raw),
        "raw_rank_and_tie_structure_exact_equal_normalized": bool(rank_exact),
        "rank_changed_fraction": float(np.mean(np.abs(ranks_r - ranks_n) > 1e-12)),
        "spearman_raw_vs_normalized": _safe_spearman(r, n),
        "kendall_raw_vs_normalized": _safe_kendall(r, n),
        "raw_unique_count": int(len(np.unique(r))),
        "normalized_unique_count": int(len(np.unique(n))),
        "normalization_induced_tie_count_delta": int(len(np.unique(n)) - len(np.unique(r))),
    }


def compute_fold(
    context: M28Context,
    key: tuple[int, int],
    *,
    outer_teacher_payload: Mapping[str, Any],
    config: Mapping[str, Any],
    scenario_signatures: Mapping[str, Mapping[str, str]],
    m27b_oof_fingerprints: Mapping[tuple[int, int], str] | None = None,
) -> dict[str, Any]:
    t_fold = time.perf_counter()
    meta = context.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or set(train_ids) & set(context.confirm_ids) or set(val_ids) & set(context.confirm_ids):
        raise M28FoldError(f"Fold isolation violation at {key}")
    events_train = np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_train = np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    events_val = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_val = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    if int(events_train.sum()) <= 0 or int(events_val.sum()) <= 0:
        raise M28FoldError(f"Fold missing events at {key}")

    # 1. Cross-fitted teacher targets on outer-training patients only.
    t_cf = time.perf_counter()
    crossfit = build_teacher_crossfit_targets(
        context, key, m27b_oof_fingerprints=m27b_oof_fingerprints
    )
    crossfit_s = time.perf_counter() - t_cf
    oof_raw = np.asarray(crossfit["oof_raw"], dtype=float).reshape(-1)
    y_std, y_std_info = standardize_teacher_targets(oof_raw)
    if abs(float(crossfit["standardization"]["location_mean"]) - float(y_std_info["location_mean"])) > 1e-15 \
            or abs(float(crossfit["standardization"]["scale_population_sd_ddof0"]) - float(y_std_info["scale_population_sd_ddof0"])) > 1e-15:
        raise M28FoldError("Teacher target standardization mismatch")

    # 2. Compact preprocessor fitted on outer-training clean compact raw only.
    t_student = time.perf_counter()
    pre = fit_compact_preprocessor(context, train_ids, context.frames["clean"]["compact"])
    train_ids_pos = {p: i for i, p in enumerate(context.dev_ids)}
    tr_idx = np.asarray([train_ids_pos[p] for p in train_ids], dtype=int)
    compact_train = context.frames["clean"]["compact"].iloc[tr_idx].reset_index(drop=True)
    validate_student_raw_columns(list(compact_train.columns), context.compact_columns)
    pre_desc = pre.describe()
    if int(pre_desc["raw_feature_count"]) != len(context.compact_columns):
        raise M28FoldError("Compact preprocessor raw feature contract mismatch")
    allowed_encoded = [str(c) for c in pre_desc["encoded_feature_names"]]
    X_train = transform_compact(pre, compact_train, scenario="clean", expected_columns=context.compact_columns)
    if list(X_train.columns) != allowed_encoded:
        raise M28FoldError("Compact encoded schema mismatch")
    pre_fp = sha256_text(json_dumps(pre_desc))
    teacher_pre_fp = outer_teacher_payload.get("component_metadata", {}).get("component_a", {}).get("preprocessor_fingerprint")
    if teacher_pre_fp is not None and pre_fp != teacher_pre_fp:
        raise M28FoldError(f"Compact preprocessor differs from teacher compact preprocessor at {key}")
    targets_train = SurvivalTargets(event=events_train, time=times_train)
    sd = config["student_estimators"]
    params = dict(sd["shared_capacity_common_params"])
    # 3. Supervised compact control S and pure distillation student D.
    model_s, train_s_raw, diag_s = fit_supervised_compact(
        X_train, targets_train, params, allowed_feature_columns=allowed_encoded
    )
    model_d, train_d_raw, diag_d = fit_pure_distillation(
        X_train, y_std, params, allowed_feature_columns=allowed_encoded
    )
    if diag_s.get("n_features") != len(allowed_encoded) or diag_d.get("n_features") != len(allowed_encoded):
        raise M28FoldError("Student model feature count mismatch")
    # 4. Training-reference ECDF references for T, S, D.
    teacher_train_raw = np.asarray(outer_teacher_payload["teacher_training_predictions"], dtype=float).reshape(-1)
    if len(teacher_train_raw) != len(train_ids) or not bool(np.isfinite(teacher_train_raw).all()):
        raise M28FoldError("Outer teacher training predictions invalid")
    ref_T = fit_reference_ecdf(teacher_train_raw, "teacher")
    ref_S = fit_reference_ecdf(train_s_raw, "supervised_compact")
    ref_D = fit_reference_ecdf(train_d_raw, "pure_distillation")
    student_fit_s = time.perf_counter() - t_student

    # 5. Inference on clean + all 44 stress validation states using frozen clean-fitted state.
    t_stress = time.perf_counter()
    outer_teacher_preds = outer_teacher_payload["predictions"]
    if set(outer_teacher_preds) != set(STRESS_STATES):
        raise M28FoldError("Outer teacher payload missing locked scenario predictions")
    compact_pred_cache: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray]] = {}
    scenario_panel: dict[str, dict[str, np.ndarray]] = {}
    normalization_diag: dict[str, Any] = {}
    raw_clean_arrays: dict[str, np.ndarray] = {}
    compact_raw_equal_clean = {}
    teacher_input_equal_clean = {}
    clean_compact_hash = scenario_signatures["clean"]["compact"]
    for sid in STRESS_STATES:
        teacher_raw = np.asarray(outer_teacher_preds[sid], dtype=float).reshape(-1)
        if len(teacher_raw) != len(val_ids) or not bool(np.isfinite(teacher_raw).all()):
            raise M28FoldError(f"Teacher validation prediction invalid at {key}:{sid}")
        cmp_val = slice_frame_by_ids(context.frames[sid]["compact"], val_ids, context.dev_ids)
        compact_hash = scenario_signatures[sid]["compact"]
        # For S03 apply ablation explicitly in transform; key includes ablation flag.
        cache_key = (compact_hash, bool(sid == "S03_input_ablation"))
        if cache_key not in compact_pred_cache:
            X_val = transform_compact(pre, cmp_val, scenario=sid, expected_columns=context.compact_columns)
            if list(X_val.columns) != allowed_encoded:
                raise M28FoldError(f"Encoded validation schema mismatch at {key}:{sid}")
            # Validate model feature names are exact compact encoded schema and contain no prohibited columns.
            for m, label in ((model_s, "S"), (model_d, "D")):
                mcols = [str(c) for c in m.feature_columns]
                if mcols != allowed_encoded:
                    raise M28FoldError(f"Student model {label} feature columns mismatch at {key}")
            pred_s_raw = np.asarray(model_s.predict(X_val), dtype=float).reshape(-1)
            pred_d_raw = np.asarray(model_d.predict(X_val), dtype=float).reshape(-1)
            if len(pred_s_raw) != len(val_ids) or len(pred_d_raw) != len(val_ids):
                raise M28FoldError("Student prediction length mismatch")
            compact_pred_cache[cache_key] = (pred_s_raw, pred_d_raw)
        s_raw, d_raw = compact_pred_cache[cache_key]
        T = apply_ecdf(ref_T, teacher_raw)
        S = apply_ecdf(ref_S, s_raw)
        D = apply_ecdf(ref_D, d_raw)
        panel = combine_panel_predictions(ref_raw=teacher_raw, T=T, S=S, D=D)
        for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]:
            arr = np.asarray(panel[rid], dtype=float).reshape(-1)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M28FoldError(f"Invalid panel prediction {rid} at {key}:{sid}")
        scenario_panel[sid] = panel
        normalization_diag[sid] = {
            "T": _normalization_diag(teacher_raw, T, times_val, events_val),
            "S": _normalization_diag(s_raw, S, times_val, events_val),
            "D": _normalization_diag(d_raw, D, times_val, events_val),
        }
        compact_raw_equal_clean[sid] = bool(compact_hash == clean_compact_hash)
        teacher_input_equal_clean[sid] = bool(
            scenario_signatures[sid]["compact"] == scenario_signatures["clean"]["compact"]
            and scenario_signatures[sid]["transfer_p3"] == scenario_signatures["clean"]["transfer_p3"]
            and scenario_signatures[sid]["raw_main_toxicity"] == scenario_signatures["clean"]["raw_main_toxicity"]
        )
        if sid == "clean":
            raw_clean_arrays = {
                "T_raw_teacher": teacher_raw.copy(),
                "S_raw_supervised_compact": s_raw.copy(),
                "D_raw_pure_distillation": d_raw.copy(),
            }
    stress_s = time.perf_counter() - t_stress
    # Exact invariance requirement for compact D1/D2 where compact input frame equals clean.
    invariance_checks = []
    for sid in STRESS_STATES:
        if not compact_raw_equal_clean[sid]:
            continue
        exact_d1 = bool(np.array_equal(
            np.asarray(scenario_panel[sid]["M28_D1_PURE_DISTILLATION"]),
            np.asarray(scenario_panel["clean"]["M28_D1_PURE_DISTILLATION"]),
        ))
        exact_d2 = bool(np.array_equal(
            np.asarray(scenario_panel[sid]["M28_D2_HYBRID_STUDENT"]),
            np.asarray(scenario_panel["clean"]["M28_D2_HYBRID_STUDENT"]),
        ))
        exact_s = bool(np.array_equal(
            np.asarray(scenario_panel[sid]["CTRL_COMPACT_SUPERVISED"]),
            np.asarray(scenario_panel["clean"]["CTRL_COMPACT_SUPERVISED"]),
        ))
        exact_d = bool(np.array_equal(
            np.asarray(scenario_panel[sid]["M28_D1_PURE_DISTILLATION"]),
            np.asarray(scenario_panel["clean"]["M28_D1_PURE_DISTILLATION"]),
        ))
        rec = {
            "scenario": sid,
            "compact_input_frame_equal_clean": True,
            "D1_exact_prediction_invariance": exact_d1,
            "D2_exact_prediction_invariance": exact_d2,
            "S_exact_prediction_invariance": exact_s,
            "D_exact_prediction_invariance": exact_d,
        }
        invariance_checks.append(rec)
        if not (exact_d1 and exact_d2):
            raise M28FoldError(f"Representation no-op invariance violated for D1/D2 at {key}:{sid}")
    # 6. Persist payload (private; patient-level arrays under ignored artifacts/m28).
    payload = {
        "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
        "repeat_index": int(meta["repeat_index"]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "n_train": int(len(train_ids)), "n_validation": int(len(val_ids)),
        "n_training_events": int(events_train.sum()), "n_validation_events": int(events_val.sum()),
        "validation_outcomes_used_for_training_or_preprocessing": False,
        "outer_validation_outcome_isolation": True,
        "teacher_crossfit": {
            "fold_key": crossfit["fold_key"],
            "oof_fingerprint": crossfit["oof_fingerprint"],
            "oof_raw": [float(x) for x in oof_raw],
            "oof_summary": crossfit["oof_summary"],
            "standardization": crossfit["standardization"],
            "inner_fold_records": crossfit["inner_fold_records"],
            "inner_location_scale_spread": crossfit["inner_location_scale_spread"],
            "teacher_context_sizes": crossfit["teacher_context_sizes"],
            "m27b_oof_fingerprint_match": crossfit["m27b_oof_fingerprint_match"],
            "m27b_cached_oof_fingerprint_expected": crossfit["m27b_cached_oof_fingerprint_expected"],
            "complete_one_to_one_no_self_exposure": True,
        },
        "compact_preprocessor": {
            "fingerprint": pre_fp,
            "matches_teacher_compact_preprocessor_fingerprint": bool(teacher_pre_fp == pre_fp),
            "raw_feature_columns": list(context.compact_columns),
            "raw_feature_count": len(context.compact_columns),
            "encoded_feature_count": len(allowed_encoded),
            "encoded_feature_names_sha256": sha256_text("\n".join(allowed_encoded) + "\n"),
            "preprocessor_description": pre_desc,
            "acquisition_sensitive_raw_features": list(pre_desc.get("acquisition_sensitive_raw_features", [])),
        },
        "student_supervised_control": {
            "model_diagnostics": diag_s,
            "feature_columns": list(model_s.feature_columns),
            "training_raw_prediction_fingerprint": array_fingerprint(train_s_raw),
            "training_raw_prediction_stats": _norm_stats(train_s_raw),
        },
        "student_pure_distillation": {
            "model_diagnostics": diag_d,
            "feature_columns": list(model_d.feature_columns),
            "training_raw_prediction_fingerprint": array_fingerprint(train_d_raw),
            "training_raw_prediction_stats": _norm_stats(train_d_raw),
            "target_standardization": y_std_info,
        },
        "ecdf_references": {
            "T_teacher": {k: v for k, v in ref_T.items() if k != "ecdf"},
            "S_supervised_compact": {k: v for k, v in ref_S.items() if k != "ecdf"},
            "D_pure_distillation": {k: v for k, v in ref_D.items() if k != "ecdf"},
        },
        "scenario_panel_predictions": {
            sid: {rid: [float(x) for x in scenario_panel[sid][rid]] for rid in list(PANEL_IDS) + [DIAGNOSTIC_TEACHER_ID]}
            for sid in STRESS_STATES
        },
        "raw_clean_validation_predictions": {k: [float(x) for x in v] for k, v in raw_clean_arrays.items()},
        "normalization_diagnostics": normalization_diag,
        "compact_input_equal_clean_by_scenario": compact_raw_equal_clean,
        "teacher_input_equal_clean_by_scenario": teacher_input_equal_clean,
        "compact_noop_invariance_checks": invariance_checks,
        "timing_seconds": {
            "teacher_crossfit": float(crossfit_s),
            "student_fit_and_preprocessing": float(student_fit_s),
            "stress_inference": float(stress_s),
            "total_fold": float(time.perf_counter() - t_fold),
        },
        "peak_rss_kib": int(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss),
        "aggregate_only_no_patient_identifiers": False,
        "private_local_checkpoint_only": True,
    }
    return payload


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
