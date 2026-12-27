"""Single-fold M21.1 model fitting, reference parity, diagnostics and checkpointing."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from novartis_pfs.m21.config import M21_REPRESENTATION_STRESSES
from novartis_pfs.modeling.m6_models import fit_pairwise_ranking_linear
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.isolation import FoldIsolationGuard
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    DIRECT_R08_RAW_FEATURES,
    EQUIVALENCE_CONTROL_RANKERS,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    SCENARIO_ORDER_ALL,
    compact_canonical_json,
    sha256_text,
)
from .fold_utils import (
    M21_1FoldError,
    ecdf_fingerprint,
    equivalence_comparison_metrics,
    gradient_norm_for_linear,
    jsonable,
    load_m21_checkpoint,
    prediction_distribution_diagnostics,
    reconstruct_fold_matrices,
)
from .math_core import (
    FittedGeneralizedPairwiseRanker,
    M21_1MathError,
    build_projection_transform,
    duplicate_audit,
    field_residual_summary,
    fingerprint_array,
    fit_generalized_pairwise_ranking,
    fit_qr_generalized_transform,
    fit_svd_compression,
    matrix_spectrum_audit,
    max_abs_difference,
    signed_equivalence_classes,
)
from .store import M21_1Store


def _authoritative_fit(
    design: np.ndarray,
    feature_names: Sequence[str],
    targets: SurvivalTargets,
    model_id: str,
    solver: Mapping[str, Any],
) -> tuple[Any, np.ndarray, float, dict[str, Any]]:
    df = pd.DataFrame(np.asarray(design, dtype=np.float64), columns=list(feature_names))
    model = fit_pairwise_ranking_linear(
        df, targets, model_id=model_id, config_id=model_id,
        l2=1.0, max_iter=int(solver.get("max_iter", 400)),
    )
    coef = model.coef_.to_numpy(dtype=np.float64)
    diag = dict(model.diagnostics)
    return model, coef, float(diag["objective_value"]), diag


def _design_spectrum(D: np.ndarray, tol_rel: float = 1e-10, tol_abs: float = 1e-10) -> dict[str, Any]:
    M = np.asarray(D, dtype=np.float64)
    s = np.linalg.svd(M, compute_uv=False)
    cut = max(float(tol_abs), float(tol_rel) * (float(s[0]) if len(s) else 0.0))
    rank = int(np.sum(s > cut))
    energy = s ** 2
    tot = float(energy.sum())
    if tot > 0:
        p = energy / tot
        ent = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-300)))))
    else:
        ent = 0.0
    return {
        "rows": int(M.shape[0]),
        "columns": int(M.shape[1]),
        "numerical_rank": rank,
        "rank_deficiency": int(M.shape[1] - rank),
        "singular_value_max": float(s[0]) if len(s) else 0.0,
        "singular_value_min_retained": float(s[rank - 1]) if rank > 0 else None,
        "condition_number_retained": float(s[0] / s[rank - 1]) if rank > 0 and s[rank - 1] > 0 else None,
        "effective_rank_entropy": ent,
    }


def _fit_and_predict_ranker(
    ranker_id: str,
    *,
    config: Mapping[str, Any],
    matrices: Mapping[str, Any],
    proj_transform: Any,
    proj_stats: Mapping[str, Any],
    svd_transform: Any,
    qr_transform: Any,
    signed_classes_w: Sequence[Mapping[str, Any]],
    duplicate_audit_w: Mapping[str, Any],
    retained_r02: Sequence[int],
    copy_map_r03: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    Xtr = matrices["Xtr"]
    Ztr = matrices["Ztr"]
    Wtr = matrices["Wtr"]
    x_names = matrices["x_names"]
    z_names = matrices["z_names"]
    w_names = matrices["w_names"]
    qx, qz = Xtr.shape[1], Ztr.shape[1]
    X_val = matrices["X_val_by_sid"]
    Z_val = matrices["Z_val_by_sid"]
    W_val = matrices["W_val_by_sid"]
    targets = matrices["targets_train"]
    solver = config["solver"]
    ranker_defs = config["panel"]["ranker_definitions"]
    rec: dict[str, Any] = {
        "ranker_id": ranker_id,
        "definition": ranker_defs[ranker_id],
    }
    pred_sid: dict[str, np.ndarray] = {}
    equivalent_beta_full: np.ndarray | None = None
    objective = None
    gradient_norm = None
    raw_diag: dict[str, Any] = {}
    if ranker_id == "R00_ORIGINAL":
        model, coef, objective, raw_diag = _authoritative_fit(Xtr, x_names, targets, "M21_1_R00", solver)
        train_raw = Xtr @ coef
        for sid in SCENARIO_ORDER_ALL:
            pred_sid[sid] = X_val[sid] @ coef
        equivalent_beta_full = np.concatenate([coef, np.zeros(qz, dtype=np.float64)])
        gradient_norm = gradient_norm_for_linear(Xtr, coef, targets)
        penalty_info = {"kind": "scalar", "lambda": 1.0, "dimension": int(qx)}
    elif ranker_id == "R01_CATEGORICAL_FULL":
        model, coef, objective, raw_diag = _authoritative_fit(Wtr, w_names, targets, "M21_1_R01", solver)
        train_raw = Wtr @ coef
        for sid in SCENARIO_ORDER_ALL:
            pred_sid[sid] = W_val[sid] @ coef
        equivalent_beta_full = coef.copy()
        gradient_norm = gradient_norm_for_linear(Wtr, coef, targets)
        penalty_info = {"kind": "scalar", "lambda": 1.0, "dimension": int(qx + qz)}
    elif ranker_id == "R02_EXACT_DEDUPLICATED":
        retained = list(retained_r02)
        kept_names = [w_names[j] for j in retained]
        model, coef, objective, raw_diag = _authoritative_fit(
            Wtr[:, retained], kept_names, targets, "M21_1_R02", solver
        )
        train_raw = Wtr[:, retained] @ coef
        for sid in SCENARIO_ORDER_ALL:
            pred_sid[sid] = W_val[sid][:, retained] @ coef
        equivalent_beta_full = np.zeros(qx + qz, dtype=np.float64)
        equivalent_beta_full[np.asarray(retained, dtype=int)] = coef
        gradient_norm = gradient_norm_for_linear(Wtr[:, retained], coef, targets)
        penalty_info = {
            "kind": "scalar_on_retained_columns", "lambda": 1.0, "dimension": len(retained),
            "removed_redundant_columns": int(qx + qz - len(retained)),
            "no_multiplicity_compensation": True,
        }
    elif ranker_id == "R03_DUPLICATION_ONLY":
        copy_cols_tr = [s * Xtr[:, rep] for rep, s in copy_map_r03]
        design_names = x_names + [f"signed_duplicate_copy_{k:02d}::x_{rep}" for k, (rep, _s) in enumerate(copy_map_r03)]
        Dtr = np.concatenate([Xtr] + [c[:, None] for c in copy_cols_tr], axis=1) if copy_cols_tr else Xtr.copy()
        model, coef, objective, raw_diag = _authoritative_fit(Dtr, design_names, targets, "M21_1_R03", solver)
        train_raw = Dtr @ coef
        for sid in SCENARIO_ORDER_ALL:
            Xq = X_val[sid]
            if copy_cols_tr:
                Dq = np.concatenate([Xq] + [(s * Xq[:, rep])[:, None] for rep, s in copy_map_r03], axis=1)
            else:
                Dq = Xq.copy()
            pred_sid[sid] = Dq @ coef
        beta_x = coef[:qx].copy()
        for k, (rep, s) in enumerate(copy_map_r03):
            beta_x[rep] += float(s) * float(coef[qx + k])
        equivalent_beta_full = np.concatenate([beta_x, np.zeros(qz, dtype=np.float64)])
        gradient_norm = gradient_norm_for_linear(Dtr, coef, targets)
        penalty_info = {
            "kind": "scalar_with_duplicated_x_directions", "lambda": 1.0, "dimension": int(Dtr.shape[1]),
            "copies_appended": len(copy_map_r03),
            "cross_duplicate_group_effective_penalty": "lambda/(m_X+m_cross_Z) for duplicated X directions; lambda otherwise",
            "no_new_categorical_directions": True,
        }
        rec["copy_map_r03"] = [[int(r), int(s)] for r, s in copy_map_r03]
    elif ranker_id == "R04_RANK_COMPRESSED_EQUIVALENT":
        Qtr = svd_transform.transform(Wtr)
        qnames = [f"svd_rank_direction_{k:02d}" for k in range(Qtr.shape[1])]
        model, theta, objective, raw_diag = _authoritative_fit(Qtr, qnames, targets, "M21_1_R04", solver)
        train_raw = Qtr @ theta
        coef = theta.copy()
        for sid in SCENARIO_ORDER_ALL:
            pred_sid[sid] = svd_transform.transform(W_val[sid]) @ theta
        equivalent_beta_full = svd_transform.V_r @ theta
        gradient_norm = gradient_norm_for_linear(Qtr, theta, targets)
        penalty_info = {
            "kind": "scalar_on_orthogonal_svd_compressed_basis", "lambda": 1.0,
            "dimension": int(Qtr.shape[1]), "no_restandardization": True,
            "orthogonal_equivalence_control": True,
        }
        rec["compressed_coefficients"] = [float(v) for v in theta]
    elif ranker_id == "R05_GENERALIZED_RIDGE_EQUIVALENT":
        fit: FittedGeneralizedPairwiseRanker = fit_generalized_pairwise_ranking(
            qr_transform.B, targets,
            penalty={"kind": "matrix", "matrix": qr_transform.P},
            model_id="M21_1_R05", config_id="M21_1_R05", solver_options=solver,
        )
        theta = fit.coef_
        coef = theta.copy()
        beta_recover = qr_transform.recover_beta(theta)
        objective = fit.objective_value
        gradient_norm = fit.diagnostics["gradient_l2_norm"]
        raw_diag = dict(fit.diagnostics)
        train_raw = Wtr @ beta_recover
        for sid in SCENARIO_ORDER_ALL:
            pred_sid[sid] = W_val[sid] @ beta_recover
        equivalent_beta_full = beta_recover
        coef = theta.copy()
        penalty_info = {
            "kind": "generalized_penalty_matrix_AA_transpose_inverse",
            "dimension": int(qr_transform.rank), "lambda": 1.0,
            "penalty_min_eigenvalue": float(qr_transform.penalty_min_eigenvalue),
            "penalty_max_eigenvalue": float(qr_transform.penalty_max_eigenvalue),
            "penalty_condition_number": float(qr_transform.penalty_condition_number),
            "basis": "deterministic_pivoted_QR_orthonormal_B",
            "generalized_equivalence_control": True,
        }
        rec["generalized_fit_diagnostics"] = raw_diag
    elif ranker_id == "R06_RESIDUAL_CATEGORICAL":
        Qres_tr = proj_transform.residual_coordinates(Xtr, Ztr)
        Dtr = np.concatenate([Xtr, Qres_tr], axis=1) if Qres_tr.shape[1] else Xtr.copy()
        res_names = [f"residual_categorical_direction_{k:02d}" for k in range(Qres_tr.shape[1])]
        model, coef, objective, raw_diag = _authoritative_fit(
            Dtr, x_names + res_names, targets, "M21_1_R06", solver
        )
        train_raw = Dtr @ coef
        for sid in SCENARIO_ORDER_ALL:
            Xq = X_val[sid]
            Zq = Z_val[sid]
            Qres_q = proj_transform.residual_coordinates(Xq, Zq)
            Dq = np.concatenate([Xq, Qres_q], axis=1) if Qres_q.shape[1] else Xq.copy()
            pred_sid[sid] = Dq @ coef
        gamma = coef[:qx]
        delta = coef[qx:]
        delta_z = proj_transform.V_res @ delta if proj_transform.V_res.shape[1] else np.zeros(qz)
        beta_x = gamma - proj_transform.B @ delta_z
        equivalent_beta_full = np.concatenate([beta_x, delta_z])
        gradient_norm = gradient_norm_for_linear(Dtr, coef, targets)
        penalty_info = {
            "kind": "scalar_on_X_plus_orthogonal_residual_compressed_Z", "lambda": 1.0,
            "dimension": int(Dtr.shape[1]),
            "residual_rank_retained": int(Qres_tr.shape[1]),
            "residual_directions_dropped": int(qz - Qres_tr.shape[1]) if qz >= Qres_tr.shape[1] else 0,
            "preserve_original_Z_scale": True, "no_whitening": True,
            "residual_energy_fraction": float(proj_stats["residual_energy_fraction"]),
        }
        rec["residual_rank"] = int(Qres_tr.shape[1])
        rec["residual_singular_values_retained"] = list(proj_stats["residual_retained_singular_values"])
    elif ranker_id == "R07_PROJECTED_GEOMETRY_ONLY":
        B = proj_transform.B
        XB_tr = Xtr @ B
        Dtr = np.concatenate([Xtr, XB_tr], axis=1)
        xb_names = [f"x_projected_geometry_{k:02d}" for k in range(B.shape[1])]
        model, coef, objective, raw_diag = _authoritative_fit(
            Dtr, x_names + xb_names, targets, "M21_1_R07", solver
        )
        train_raw = Dtr @ coef
        for sid in SCENARIO_ORDER_ALL:
            Xq = X_val[sid]
            Dq = np.concatenate([Xq, Xq @ B], axis=1)
            pred_sid[sid] = Dq @ coef
        gamma = coef[:qx]
        delta = coef[qx:]
        beta_x = gamma + B @ delta
        equivalent_beta_full = np.concatenate([beta_x, np.zeros(qz, dtype=np.float64)])
        gradient_norm = gradient_norm_for_linear(Dtr, coef, targets)
        C7 = np.eye(qx) + B @ B.T
        cf7 = cho_factor(C7, lower=True, check_finite=True)
        P7 = cho_solve(cf7, np.eye(qx, dtype=np.float64))
        P7 = 0.5 * (P7 + P7.T)
        eig7 = np.linalg.eigvalsh(P7)
        penalty_info = {
            "kind": "scalar_on_X_plus_XB_equivalent_to_generalized_penalty_on_X", "lambda": 1.0,
            "dimension": int(Dtr.shape[1]),
            "equivalent_generalized_penalty": "(I + B B^T)^-1",
            "penalty_min_eigenvalue": float(eig7[0]),
            "penalty_max_eigenvalue": float(eig7[-1]),
            "penalty_condition_number": float(eig7[-1] / eig7[0]),
            "no_residual_categorical_information": True,
        }
        rec["equivalent_penalty_P7_min_eig"] = float(eig7[0])
        rec["equivalent_penalty_P7_max_eig"] = float(eig7[-1])
        rec["_P7_for_verification"] = P7
    elif ranker_id == "R08_CLINICAL_BLOCK_RIDGE":
        mask = np.asarray(matrices["r08_clinical_mask"], dtype=bool)
        l2_vec = np.where(mask, float(config["r08_group_penalty"]["lambda_clinical"]), float(config["r08_group_penalty"]["lambda_other"]))
        fit = fit_generalized_pairwise_ranking(
            Xtr, targets, penalty={"kind": "diag", "values": l2_vec},
            model_id="M21_1_R08", config_id="M21_1_R08", solver_options=solver,
        )
        coef = fit.coef_
        objective = fit.objective_value
        gradient_norm = fit.diagnostics["gradient_l2_norm"]
        raw_diag = dict(fit.diagnostics)
        train_raw = Xtr @ coef
        for sid in SCENARIO_ORDER_ALL:
            pred_sid[sid] = X_val[sid] @ coef
        equivalent_beta_full = np.concatenate([coef, np.zeros(qz, dtype=np.float64)])
        penalty_info = {
            "kind": "diagonal_fixed_clinical_group_ridge", "lambda_clinical": float(config["r08_group_penalty"]["lambda_clinical"]),
            "lambda_other": float(config["r08_group_penalty"]["lambda_other"]),
            "dimension": int(qx), "clinical_column_count": int(mask.sum()),
            "other_column_count": int(qx - int(mask.sum())),
            "clinical_columns": list(matrices["r08_clinical_columns"]),
            "no_penalty_optimization": True,
        }
        rec["generalized_fit_diagnostics"] = raw_diag
    else:
        raise M21_1FoldError(f"Unknown ranker id: {ranker_id}")

    if equivalent_beta_full is None or not bool(np.isfinite(equivalent_beta_full).all()):
        raise M21_1FoldError(f"Equivalent original-space coefficients invalid for {ranker_id}")
    if not bool(np.isfinite(train_raw).all()):
        raise M21_1FoldError(f"Training raw predictions non-finite for {ranker_id}")
    ecdf = TrainingReferenceECDF.fit(train_raw)
    norm_sid: dict[str, np.ndarray] = {}
    for sid in SCENARIO_ORDER_ALL:
        raw = np.asarray(pred_sid[sid], dtype=np.float64).reshape(-1)
        if len(raw) != len(matrices["val_ids"]) or not bool(np.isfinite(raw).all()):
            raise M21_1FoldError(f"Invalid raw predictions for {ranker_id}:{sid}")
        norm = np.asarray(ecdf.transform(raw), dtype=np.float64)
        if not bool(np.isfinite(norm).all()):
            raise M21_1FoldError(f"Invalid normalized predictions for {ranker_id}:{sid}")
        pred_sid[sid] = raw
        norm_sid[sid] = norm
    # Equivalent beta prediction consistency on clean validation/training where defined.
    Wval_clean = W_val["clean"]
    eq_pred_val = Wval_clean @ equivalent_beta_full
    eq_pred_tr = Wtr @ equivalent_beta_full
    eq_pred_diff_val = max_abs_difference(eq_pred_val, pred_sid["clean"])
    eq_pred_diff_tr = max_abs_difference(eq_pred_tr, train_raw)
    # Parameterization coefficient fingerprint and norms.
    param_coef = coef
    rec.update({
        "ranker_id": ranker_id,
        "feature_names_raw": (
            list(w_names) if ranker_id == "R01_CATEGORICAL_FULL" else
            [w_names[j] for j in retained_r02] if ranker_id == "R02_EXACT_DEDUPLICATED" else
            list(x_names) if ranker_id in ("R00_ORIGINAL", "R08_CLINICAL_BLOCK_RIDGE") else
            [f"parameter_{k:03d}" for k in range(len(param_coef))]
        ),
        "parameter_count": int(len(param_coef)),
        "raw_parameter_coefficients": [float(v) for v in param_coef],
        "raw_parameter_fingerprint": fingerprint_array(param_coef),
        "raw_coef_l1_norm": float(np.sum(np.abs(param_coef))),
        "raw_coef_l2_norm": float(np.linalg.norm(param_coef)),
        "raw_coef_max_abs": float(np.max(np.abs(param_coef))) if len(param_coef) else 0.0,
        "equivalent_beta_full": [float(v) for v in equivalent_beta_full],
        "equivalent_beta_fingerprint": fingerprint_array(equivalent_beta_full),
        "equivalent_beta_l1_norm": float(np.sum(np.abs(equivalent_beta_full))),
        "equivalent_beta_l2_norm": float(np.linalg.norm(equivalent_beta_full)),
        "equivalent_beta_prediction_train_max_abs_diff": eq_pred_diff_tr,
        "equivalent_beta_prediction_validation_clean_max_abs_diff": eq_pred_diff_val,
        "objective_value": float(objective),
        "gradient_l2_norm": float(gradient_norm),
        "raw_fit_diagnostics": raw_diag,
        "penalty_info": penalty_info,
        "training_raw_score_distribution": {
            "min": float(np.min(train_raw)), "max": float(np.max(train_raw)),
            "mean": float(np.mean(train_raw)), "std_ddof0": float(np.std(train_raw, ddof=0)),
            "quantiles_05_25_50_75_95": [float(v) for v in np.quantile(train_raw, [0.05, 0.25, 0.5, 0.75, 0.95])],
        },
        "training_reference_ecdf": {
            **ecdf.metadata(),
            "reference_fingerprint": ecdf_fingerprint(ecdf),
            "reference_min": float(ecdf.reference_sorted[0]),
            "reference_max": float(ecdf.reference_sorted[-1]),
        },
        "ecdf_saturation_tie_excess": prediction_distribution_diagnostics(
            pred_sid["clean"], norm_sid["clean"], ecdf=ecdf
        ),
        "prediction_distribution_validation_clean": prediction_distribution_diagnostics(
            pred_sid["clean"], norm_sid["clean"], ecdf=ecdf
        ),
        "_train_raw": train_raw,
        "_pred_raw_by_sid": pred_sid,
        "_pred_norm_by_sid": norm_sid,
        "_ecdf": ecdf,
        "_equivalent_beta_full": equivalent_beta_full,
        "_fit_object": model if "model" in locals() else None,
        "_design_train_spectrum": None,
    })
    # Design spectrum for effective dimensionality/conditioning.
    if ranker_id in ("R00_ORIGINAL",):
        rec["_design_train_spectrum"] = _design_spectrum(Xtr)
    elif ranker_id == "R01_CATEGORICAL_FULL":
        rec["_design_train_spectrum"] = _design_spectrum(Wtr)
    elif ranker_id == "R02_EXACT_DEDUPLICATED":
        rec["_design_train_spectrum"] = _design_spectrum(Wtr[:, retained_r02])
    elif ranker_id == "R03_DUPLICATION_ONLY":
        rec["_design_train_spectrum"] = _design_spectrum(
            np.concatenate([Xtr] + [(s * Xtr[:, rep])[:, None] for rep, s in copy_map_r03], axis=1) if copy_map_r03 else Xtr
        )
    elif ranker_id == "R04_RANK_COMPRESSED_EQUIVALENT":
        rec["_design_train_spectrum"] = _design_spectrum(svd_transform.transform(Wtr))
    elif ranker_id == "R05_GENERALIZED_RIDGE_EQUIVALENT":
        rec["_design_train_spectrum"] = _design_spectrum(qr_transform.B)
    elif ranker_id == "R06_RESIDUAL_CATEGORICAL":
        rec["_design_train_spectrum"] = _design_spectrum(
            np.concatenate([Xtr, proj_transform.residual_coordinates(Xtr, Ztr)], axis=1)
        )
    elif ranker_id == "R07_PROJECTED_GEOMETRY_ONLY":
        rec["_design_train_spectrum"] = _design_spectrum(
            np.concatenate([Xtr, Xtr @ proj_transform.B], axis=1)
        )
    elif ranker_id == "R08_CLINICAL_BLOCK_RIDGE":
        rec["_design_train_spectrum"] = _design_spectrum(Xtr)
    return rec


def ensure_m21_1_fold(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    store: M21_1Store,
    key: tuple[int, int],
    repo_root: str | Any,
    reference_folds: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    meta = context.fold_index[key]
    split_fp = str(meta["expected"]["fingerprint"])
    cached = store.load_fold(key, split_fp)
    if cached is not None:
        return cached
    matrices = reconstruct_fold_matrices(context, key, config)
    train_ids = matrices["train_ids"]
    val_ids = matrices["val_ids"]
    if set(train_ids) & set(val_ids) or not set(train_ids).isdisjoint(context.confirm_ids) or not set(val_ids).isdisjoint(context.confirm_ids):
        raise M21_1FoldError(f"Fold isolation violation at {key}")
    guard = FoldIsolationGuard(train_ids, protected_ids=context.confirm_ids + val_ids, stage=f"m21_1_fold:{key[0]}:{key[1]}")
    guard.assert_fit_ids(train_ids)
    m21_ckpt = load_m21_checkpoint(repo_root, key)
    if int(m21_ckpt["outer_train_n"]) != len(train_ids) or int(m21_ckpt["validation_n"]) != len(val_ids):
        raise M21_1FoldError("M21 checkpoint fold sizes mismatch")
    if m21_ckpt.get("split_fingerprint") != split_fp:
        raise M21_1FoldError("M21 checkpoint split fingerprint mismatch")
    Xtr = matrices["Xtr"]
    Ztr = matrices["Ztr"]
    Wtr = matrices["Wtr"]
    X_val = matrices["X_val_by_sid"]
    Z_val = matrices["Z_val_by_sid"]
    W_val = matrices["W_val_by_sid"]
    x_names = matrices["x_names"]
    z_names = matrices["z_names"]
    w_names = matrices["w_names"]
    qx, qz = Xtr.shape[1], Ztr.shape[1]
    tol_cfg = config["numerical_tolerances"]
    num_tol = float(tol_cfg["numerical_identity_abs_tol"])
    signed_tol = float(tol_cfg["signed_equivalence_abs_tol"])
    rank_abs = float(tol_cfg["rank_abs_tol"])
    rank_rel = float(tol_cfg["rank_rel_tol"])
    # ------------------------------------------------------------------
    # Stage B matrix redundancy / rank audits (outer-training only)
    # ------------------------------------------------------------------
    dup_x = duplicate_audit(Xtr, x_names, x_count=qx, numerical_identity_abs_tol=num_tol, signed_equivalence_abs_tol=signed_tol)
    dup_z = duplicate_audit(Ztr, z_names, x_count=0, numerical_identity_abs_tol=num_tol, signed_equivalence_abs_tol=signed_tol)
    dup_w = duplicate_audit(Wtr, w_names, x_count=qx, numerical_identity_abs_tol=num_tol, signed_equivalence_abs_tol=signed_tol)
    spec_x = matrix_spectrum_audit(Xtr, x_names, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel, near_duplicate_thresholds=tol_cfg["near_duplicate_corr_thresholds"])
    spec_z = matrix_spectrum_audit(Ztr, z_names, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel, near_duplicate_thresholds=tol_cfg["near_duplicate_corr_thresholds"])
    spec_w = matrix_spectrum_audit(Wtr, w_names, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel, near_duplicate_thresholds=tol_cfg["near_duplicate_corr_thresholds"])
    # Historical M21 byte duplicate counter parity (M21 reports repeated columns after first).
    m21_c00_dup = int(m21_ckpt["feature_collinearity_diagnostics"]["C00_CTRL_ORIGINAL"]["exact_duplicate_column_pairs"])
    m21_c01_dup = int(m21_ckpt["feature_collinearity_diagnostics"]["C01_CTRL_INDEPENDENT_CATEGORICAL"]["exact_duplicate_column_pairs"])
    hist_parity = {
        "m21_c00_exact_duplicate_column_pairs": m21_c00_dup,
        "reconstructed_x_byte_historical_repeated_counter": int(dup_x["byte_identical"]["historical_repeated_column_counter"]),
        "match_c00": int(m21_c00_dup) == int(dup_x["byte_identical"]["historical_repeated_column_counter"]),
        "m21_c01_exact_duplicate_column_pairs": m21_c01_dup,
        "reconstructed_w_byte_historical_repeated_counter": int(dup_w["byte_identical"]["historical_repeated_column_counter"]),
        "match_c01": int(m21_c01_dup) == int(dup_w["byte_identical"]["historical_repeated_column_counter"]),
    }
    if not (hist_parity["match_c00"] and hist_parity["match_c01"]):
        raise M21_1FoldError(f"Historical M21 duplicate-counter parity failed at {key}: {hist_parity}")
    # Prefer-X canonical signed classes for R02/R03.
    signed_classes_prefer_x = signed_equivalence_classes(
        Wtr, w_names, x_count=qx,
        numerical_identity_abs_tol=num_tol, signed_equivalence_abs_tol=signed_tol,
        prefer_x_canonical=True,
    )
    non_singleton_prefer = [c for c in signed_classes_prefer_x if c["multiplicity"] > 1]
    retained_r02 = sorted(c["canonical_index"] for c in signed_classes_prefer_x)
    cross_classes = [c for c in signed_classes_prefer_x if c["x_member_indices"] and c["z_member_indices"]]
    copy_map_r03: list[tuple[int, int]] = []
    for c in cross_classes:
        rep = int(c["canonical_index"])
        signs = c["signs_relative_to_canonical"]
        for zj in c["z_member_indices"]:
            copy_map_r03.append((rep, int(signs[str(zj)])))
    # Direct multiplicity weights for R03 equivalence diagnostic.
    direct_l2_weights = np.ones(qx, dtype=np.float64)
    for c in signed_classes_prefer_x:
        xm = list(c["x_member_indices"])
        zm = list(c["z_member_indices"])
        if xm and zm:
            mx, mz = len(xm), len(zm)
            for j in xm:
                direct_l2_weights[j] = 1.0 * mx / float(mx + mz)
        elif xm and not zm:
            for j in xm:
                direct_l2_weights[j] = 1.0
    # ------------------------------------------------------------------
    # Query relationship validity on clean and all 30 stressed queries
    # ------------------------------------------------------------------
    query_rel_checks: dict[str, Any] = {}
    for sid in SCENARIO_ORDER_ALL:
        Wq = W_val[sid]
        violations = []
        max_v = 0.0
        for c in non_singleton_prefer:
            rep = int(c["canonical_index"])
            sgn_map = c["signs_relative_to_canonical"]
            for member in c["members"]:
                if member == rep:
                    continue
                sign = int(sgn_map[str(member)])
                diff = float(np.max(np.abs(Wq[:, member] - sign * Wq[:, rep])))
                max_v = max(max_v, diff)
                if diff > float(tol_cfg["query_relationship_violation_abs_tol"]):
                    if len(violations) < 12:
                        violations.append({
                            "canonical_feature": w_names[rep],
                            "member_feature": w_names[member],
                            "sign": sign,
                            "max_abs_violation": diff,
                        })
                    else:
                        violations.append({"truncated": True})
        violated_count = 0
        for c in non_singleton_prefer:
            rep = int(c["canonical_index"])
            sgn_map = c["signs_relative_to_canonical"]
            vmax = 0.0
            for member in c["members"]:
                if member == rep:
                    continue
                sign = int(sgn_map[str(member)])
                vmax = max(vmax, float(np.max(np.abs(Wq[:, member] - sign * Wq[:, rep]))))
            if vmax > float(tol_cfg["query_relationship_violation_abs_tol"]):
                violated_count += 1
        full_violations = [v for v in violations if not v.get("truncated")]
        query_rel_checks[sid] = {
            "training_equivalence_classes_checked": int(len(non_singleton_prefer)),
            "violated_class_count": int(violated_count),
            "all_classes_valid": bool(violated_count == 0),
            "max_abs_relationship_violation": float(max_v),
            "violation_tolerance": float(tol_cfg["query_relationship_violation_abs_tol"]),
            "example_violations_truncated_to_12": full_violations[:12],
        }
    # ------------------------------------------------------------------
    # Projection / transforms (outer-training only)
    # ------------------------------------------------------------------
    proj_transform, proj_stats = build_projection_transform(
        Xtr, Ztr, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel,
        near_thresholds=tol_cfg["near_duplicate_corr_thresholds"],
    )
    proj_field_summary = field_residual_summary(proj_stats, z_names)
    # Add feature names to per-column residual energies for reporting.
    for entry in proj_stats["column_residual_energies"]:
        j = int(entry["column_index"])
        entry["feature_name"] = z_names[j]
        field = matrices["z_fields"][j]
        entry["source_field"] = field
    svd_transform, svd_stats = fit_svd_compression(Wtr, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel)
    qr_transform, qr_stats = fit_qr_generalized_transform(Wtr, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel)
    projection_query_diagnostics: dict[str, Any] = {}
    for sid in SCENARIO_ORDER_ALL:
        Xq = X_val[sid]
        Zq = Z_val[sid]
        Zres_q = Zq - Xq @ proj_transform.B
        z_energy = float(np.sum(Zq ** 2))
        res_energy = float(np.sum(Zres_q ** 2))
        projection_query_diagnostics[sid] = {
            "Z_query_frobenius_squared": z_energy,
            "residual_query_frobenius_squared": res_energy,
            "residual_query_energy_fraction": float(res_energy / z_energy) if z_energy > 0 else 0.0,
            "residual_query_max_abs": float(np.max(np.abs(Zres_q))) if Zres_q.size else 0.0,
            "X_query_max_abs": float(np.max(np.abs(Xq))) if Xq.size else 0.0,
        }
    # ------------------------------------------------------------------
    # Fit all nine locked rankers on clean outer training only
    # ------------------------------------------------------------------
    ranker_records: dict[str, dict[str, Any]] = {}
    for rid in RANKER_IDS:
        ranker_records[rid] = _fit_and_predict_ranker(
            rid, config=config, matrices=matrices, proj_transform=proj_transform,
            proj_stats=proj_stats, svd_transform=svd_transform, qr_transform=qr_transform,
            signed_classes_w=signed_classes_prefer_x, duplicate_audit_w=dup_w,
            retained_r02=retained_r02, copy_map_r03=copy_map_r03,
        )
    # ------------------------------------------------------------------
    # Direct generalized diagnostic fits for real-fold equivalence checks
    # ------------------------------------------------------------------
    solver = config["solver"]
    tol_ref = float(tol_cfg["reference_numerical_tolerance"])
    targets = matrices["targets_train"]
    val_events = matrices["val_events"]
    val_times = matrices["val_times"]
    direct03 = fit_generalized_pairwise_ranking(
        Xtr, targets, penalty={"kind": "diag", "values": direct_l2_weights},
        model_id="M21_1_R03_direct_multiplicity_ridge", config_id="M21_1_R03_direct", solver_options=solver,
    )
    d03_train_raw = Xtr @ direct03.coef_
    d03_ecdf = TrainingReferenceECDF.fit(d03_train_raw)
    d03_raw_sid = {sid: X_val[sid] @ direct03.coef_ for sid in SCENARIO_ORDER_ALL}
    d03_norm_sid = {sid: np.asarray(d03_ecdf.transform(d03_raw_sid[sid]), dtype=np.float64) for sid in SCENARIO_ORDER_ALL}
    P7 = ranker_records["R07_PROJECTED_GEOMETRY_ONLY"].get("_P7_for_verification")
    if P7 is None:
        raise M21_1FoldError("R07 direct generalized penalty matrix unavailable")
    direct07 = fit_generalized_pairwise_ranking(
        Xtr, targets, penalty={"kind": "matrix", "matrix": P7},
        model_id="M21_1_R07_direct_generalized", config_id="M21_1_R07_direct", solver_options=solver,
    )
    d07_train_raw = Xtr @ direct07.coef_
    d07_ecdf = TrainingReferenceECDF.fit(d07_train_raw)
    d07_raw_sid = {sid: X_val[sid] @ direct07.coef_ for sid in SCENARIO_ORDER_ALL}
    d07_norm_sid = {sid: np.asarray(d07_ecdf.transform(d07_raw_sid[sid]), dtype=np.float64) for sid in SCENARIO_ORDER_ALL}
    # Gradients for equivalence controls (ordinary l2=1).
    r01 = ranker_records["R01_CATEGORICAL_FULL"]
    r04 = ranker_records["R04_RANK_COMPRESSED_EQUIVALENT"]
    r05 = ranker_records["R05_GENERALIZED_RIDGE_EQUIVALENT"]
    r03 = ranker_records["R03_DUPLICATION_ONLY"]
    r07 = ranker_records["R07_PROJECTED_GEOMETRY_ONLY"]
    beta01 = np.asarray(r01["_equivalent_beta_full"], dtype=np.float64)
    beta04 = np.asarray(r04["_equivalent_beta_full"], dtype=np.float64)
    theta04 = np.asarray(r04["raw_parameter_coefficients"], dtype=np.float64)
    beta05 = np.asarray(r05["_equivalent_beta_full"], dtype=np.float64)
    theta05 = np.asarray(r05["raw_parameter_coefficients"], dtype=np.float64)
    beta03_x = np.asarray(r03["_equivalent_beta_full"], dtype=np.float64)[:qx]
    beta07_x = np.asarray(r07["_equivalent_beta_full"], dtype=np.float64)[:qx]
    grad_r01 = gradient_norm_for_linear(Wtr, beta01, targets)
    grad_r04 = gradient_norm_for_linear(svd_transform.transform(Wtr), theta04, targets)
    grad_r05 = gradient_norm_for_linear(Wtr, beta05, targets)
    eq_r01_r04 = equivalence_comparison_metrics(
        train_raw_a=Wtr @ beta01, train_raw_b=svd_transform.transform(Wtr) @ theta04,
        val_raw_a_by_sid=r01["_pred_raw_by_sid"], val_raw_b_by_sid=r04["_pred_raw_by_sid"],
        norm_a_by_sid=r01["_pred_norm_by_sid"], norm_b_by_sid=r04["_pred_norm_by_sid"],
        val_events=val_events, val_times=val_times,
        ecdf_a=r01["_ecdf"], ecdf_b=r04["_ecdf"],
        objective_a=float(r01["objective_value"]), objective_b=float(r04["objective_value"]),
        gradient_norm_a=grad_r01, gradient_norm_b=grad_r04,
        coef_error_max_abs=max_abs_difference(beta04, beta01),
        coef_error_l2=float(np.linalg.norm(beta04 - beta01)),
        coefficient_reconstruction_extra={
            "theta_reconstruction_max_abs": max_abs_difference(svd_transform.V_r.T @ beta01, theta04),
            "beta_fingerprint_equal": bool(r01["equivalent_beta_fingerprint"] == r04["equivalent_beta_fingerprint"]),
        },
    )
    eq_r01_r05 = equivalence_comparison_metrics(
        train_raw_a=Wtr @ beta01, train_raw_b=Wtr @ beta05,
        val_raw_a_by_sid=r01["_pred_raw_by_sid"], val_raw_b_by_sid=r05["_pred_raw_by_sid"],
        norm_a_by_sid=r01["_pred_norm_by_sid"], norm_b_by_sid=r05["_pred_norm_by_sid"],
        val_events=val_events, val_times=val_times,
        ecdf_a=r01["_ecdf"], ecdf_b=r05["_ecdf"],
        objective_a=float(r01["objective_value"]), objective_b=float(r05["objective_value"]),
        gradient_norm_a=grad_r01, gradient_norm_b=grad_r05,
        coef_error_max_abs=max_abs_difference(beta05, beta01),
        coef_error_l2=float(np.linalg.norm(beta05 - beta01)),
        coefficient_reconstruction_extra={
            "theta_from_A_beta01_max_abs": max_abs_difference(qr_transform.A @ beta01, theta05),
            "beta_fingerprint_equal": bool(r01["equivalent_beta_fingerprint"] == r05["equivalent_beta_fingerprint"]),
        },
    )
    eq_r03_direct = equivalence_comparison_metrics(
        train_raw_a=Wtr @ r03["_equivalent_beta_full"], train_raw_b=d03_train_raw,
        val_raw_a_by_sid={sid: W_val[sid] @ r03["_equivalent_beta_full"] for sid in SCENARIO_ORDER_ALL},
        val_raw_b_by_sid=d03_raw_sid,
        norm_a_by_sid=r03["_pred_norm_by_sid"], norm_b_by_sid=d03_norm_sid,
        val_events=val_events, val_times=val_times,
        ecdf_a=r03["_ecdf"], ecdf_b=d03_ecdf,
        objective_a=float(r03["objective_value"]), objective_b=float(direct03.objective_value),
        gradient_norm_a=gradient_norm_for_linear(
            np.concatenate([Xtr] + [(s * Xtr[:, rep])[:, None] for rep, s in copy_map_r03], axis=1) if copy_map_r03 else Xtr,
            np.asarray(r03["raw_parameter_coefficients"], dtype=np.float64), targets,
        ),
        gradient_norm_b=float(direct03.gradient_norm),
        coef_error_max_abs=max_abs_difference(beta03_x, direct03.coef_),
        coef_error_l2=float(np.linalg.norm(beta03_x - direct03.coef_)),
        coefficient_reconstruction_extra={"copy_count": len(copy_map_r03)},
    )
    eq_r07_direct = equivalence_comparison_metrics(
        train_raw_a=Wtr @ r07["_equivalent_beta_full"], train_raw_b=d07_train_raw,
        val_raw_a_by_sid={sid: W_val[sid] @ r07["_equivalent_beta_full"] for sid in SCENARIO_ORDER_ALL},
        val_raw_b_by_sid=d07_raw_sid,
        norm_a_by_sid=r07["_pred_norm_by_sid"], norm_b_by_sid=d07_norm_sid,
        val_events=val_events, val_times=val_times,
        ecdf_a=r07["_ecdf"], ecdf_b=d07_ecdf,
        objective_a=float(r07["objective_value"]), objective_b=float(direct07.objective_value),
        gradient_norm_a=gradient_norm_for_linear(
            np.concatenate([Xtr, Xtr @ proj_transform.B], axis=1),
            np.asarray(r07["raw_parameter_coefficients"], dtype=np.float64), targets,
        ),
        gradient_norm_b=float(direct07.gradient_norm),
        coef_error_max_abs=max_abs_difference(beta07_x, direct07.coef_),
        coef_error_l2=float(np.linalg.norm(beta07_x - direct07.coef_)),
        coefficient_reconstruction_extra={},
    )
    real_fold_equivalence = {
        "R01_vs_R04": eq_r01_r04,
        "R01_vs_R05": eq_r01_r05,
        "R03_vs_direct_multiplicity_ridge": eq_r03_direct,
        "R07_vs_direct_generalized_X": eq_r07_direct,
        "solver_settings_used_for_production_rankers": dict(solver),
        "tolerances": {
            "raw_prediction_tol": float(tol_cfg["real_fold_equivalence_raw_prediction_tol"]),
            "objective_tol": float(tol_cfg["real_fold_equivalence_objective_tol"]),
            "coef_l2_tol": float(tol_cfg["real_fold_equivalence_coef_l2_tol"]),
        },
    }
    equivalence_failures = []
    for name, eq in (
        ("R01_vs_R04", eq_r01_r04), ("R01_vs_R05", eq_r01_r05),
        ("R03_vs_direct_multiplicity_ridge", eq_r03_direct), ("R07_vs_direct_generalized_X", eq_r07_direct),
    ):
        raw_max = max(
            float(eq["training_raw_prediction_max_abs_diff"]),
            float(eq["all_31_scenarios_raw_prediction_max_abs_diff"]),
        )
        checks = {
            "raw_prediction": raw_max <= float(tol_cfg["real_fold_equivalence_raw_prediction_tol"]),
            "objective": float(eq["objective_absolute_difference"]) <= float(tol_cfg["real_fold_equivalence_objective_tol"]),
            "coef_l2": float(eq["coefficient_reconstruction_l2_error"]) <= float(tol_cfg["real_fold_equivalence_coef_l2_tol"]),
        }
        eq["real_fold_equivalence_checks"] = checks
        if not all(checks.values()):
            equivalence_failures.append({"comparison": name, "checks": checks})
    if equivalence_failures:
        raise M21_1FoldError(f"Real-fold mathematical equivalence failure at {key}: {equivalence_failures}")
    # ------------------------------------------------------------------
    # Assemble ensembles and A/B reference normals
    # ------------------------------------------------------------------
    # Use exact accepted M7 reference component normals for clean/frozen scenarios when
    # available (preserves tie structure); derive any remaining scenario component A as
    # 3*E00-B-C00 from checksum-verified M21 checkpoints (float64 roundoff ~1e-16).
    ref = (reference_folds or {}).get(key)
    a_norm_by_sid: dict[str, np.ndarray] = {}
    b_norm_by_sid: dict[str, np.ndarray] = {}
    for sid in SCENARIO_ORDER_ALL:
        b_ck = np.asarray(m21_ckpt["standalone_norm_predictions"]["TREE0_ORIGINAL"][sid], dtype=np.float64)
        c00 = np.asarray(m21_ckpt["standalone_norm_predictions"]["C00_CTRL_ORIGINAL"][sid], dtype=np.float64)
        e00 = np.asarray(m21_ckpt["ensemble_predictions"]["ENS_00"][sid], dtype=np.float64)
        if ref is not None and sid == "clean":
            a = np.asarray(ref["component_clean_norm"]["component_a_aft_ecog"], dtype=np.float64)
            b = np.asarray(ref["component_clean_norm"]["component_b_xgbcox_ecog"], dtype=np.float64)
        elif ref is not None and sid in ref.get("component_frozen_norm", {}):
            a = np.asarray(ref["component_frozen_norm"][sid]["component_a_aft_ecog"], dtype=np.float64)
            b = np.asarray(ref["component_frozen_norm"][sid]["component_b_xgbcox_ecog"], dtype=np.float64)
        else:
            b = b_ck
            a = 3.0 * e00 - b - c00
        if len(a) != len(val_ids) or not bool(np.isfinite(a).all()):
            raise M21_1FoldError(f"Derived component A normalization invalid at {key}:{sid}")
        if len(b) != len(val_ids) or not bool(np.isfinite(b).all()):
            raise M21_1FoldError(f"Derived component B normalization invalid at {key}:{sid}")
        # Verify B equals accepted M7 norm even when supplied by reference bundle.
        if max_abs_difference(b, b_ck) > 1e-12:
            raise M21_1FoldError(f"Component B reference mismatch vs M21 checkpoint at {key}:{sid}")
        a_norm_by_sid[sid] = a
        b_norm_by_sid[sid] = b
    # Verify A/B clean against accepted reference bundle when provided.
    ab_reference_check = {"available": ref is not None}
    if ref is not None:
        a_ref = np.asarray(ref["component_clean_norm"]["component_a_aft_ecog"], dtype=np.float64)
        b_ref = np.asarray(ref["component_clean_norm"]["component_b_xgbcox_ecog"], dtype=np.float64)
        a_diff = max_abs_difference(a_norm_by_sid["clean"], a_ref)
        b_diff = max_abs_difference(b_norm_by_sid["clean"], b_ref)
        ab_reference_check.update({
            "component_a_clean_max_abs_diff_vs_m7": a_diff,
            "component_b_clean_max_abs_diff_vs_m7": b_diff,
            "within_tolerance": bool(max(a_diff, b_diff) <= tol_ref),
        })
        if not ab_reference_check["within_tolerance"]:
            raise M21_1FoldError(f"Derived A/B reference normalization mismatch at {key}: {ab_reference_check}")
    ensemble_pred: dict[str, dict[str, np.ndarray]] = {}
    ensemble_formula_parity: dict[str, Any] = {}
    for rid in RANKER_IDS:
        eid = RANKER_TO_ENSEMBLE[rid]
        ensemble_pred[eid] = {}
        formula_diffs = []
        for sid in SCENARIO_ORDER_ALL:
            formula_arr = (a_norm_by_sid[sid] + b_norm_by_sid[sid] + ranker_records[rid]["_pred_norm_by_sid"][sid]) / 3.0
            if len(formula_arr) != len(val_ids) or not bool(np.isfinite(formula_arr).all()):
                raise M21_1FoldError(f"Invalid ensemble formula prediction {eid}:{key}:{sid}")
            if eid in ("E00", "E01"):
                # Preserve exact accepted M21 ENS_00/ENS_01 historical reference predictions.
                stored = np.asarray(m21_ckpt["ensemble_predictions"]["ENS_00" if eid == "E00" else "ENS_01"][sid], dtype=np.float64)
                formula_diffs.append(max_abs_difference(formula_arr, stored))
                if max_abs_difference(formula_arr, stored) > tol_ref:
                    raise M21_1FoldError(f"Historical ensemble formula parity failed {eid}:{key}:{sid}")
                arr = stored
            else:
                arr = formula_arr
            ensemble_pred[eid][sid] = np.asarray(arr, dtype=np.float64)
        if eid in ("E00", "E01"):
            ensemble_formula_parity[eid] = {
                "max_formula_vs_accepted_m21_checkpoint_diff_all_31_scenarios": float(max(formula_diffs)),
                "exact_stored_accepted_checkpoint_predictions_used": True,
            }
    # ------------------------------------------------------------------
    # Stage A reference parity vs accepted M21 checkpoints
    # ------------------------------------------------------------------
    parity_scenarios = SCENARIO_ORDER_ALL
    parity: dict[str, Any] = {}
    def _parity_series(rid: str, m21_standalone_id: str) -> dict[str, Any]:
        raw_diffs = {}
        norm_diffs = {}
        for sid in parity_scenarios:
            mraw = np.asarray(m21_ckpt["standalone_raw_predictions"][m21_standalone_id][sid], dtype=np.float64)
            mnorm = np.asarray(m21_ckpt["standalone_norm_predictions"][m21_standalone_id][sid], dtype=np.float64)
            raw_diffs[sid] = max_abs_difference(ranker_records[rid]["_pred_raw_by_sid"][sid], mraw)
            norm_diffs[sid] = max_abs_difference(ranker_records[rid]["_pred_norm_by_sid"][sid], mnorm)
        coef_ref = np.asarray(m21_ckpt["ranker_coefficients"][m21_standalone_id], dtype=np.float64)
        coef_diff = max_abs_difference(
            ranker_records[rid]["raw_parameter_coefficients"], coef_ref
        )
        clean_raw_diff = raw_diffs["clean"]
        clean_norm_diff = norm_diffs["clean"]
        max_raw = max(raw_diffs.values())
        max_norm = max(norm_diffs.values())
        return {
            "clean_raw_max_abs_diff": clean_raw_diff,
            "clean_normalized_max_abs_diff": clean_norm_diff,
            "all_31_scenarios_raw_max_abs_diff": max_raw,
            "all_31_scenarios_normalized_max_abs_diff": max_norm,
            "coefficient_max_abs_diff": coef_diff,
            "reference_standalone_id": m21_standalone_id,
            "all_within_tolerance": bool(max(clean_raw_diff, clean_norm_diff, max_raw, max_norm, coef_diff) <= tol_ref),
        }
    parity["R00_vs_M21_C00"] = _parity_series("R00_ORIGINAL", "C00_CTRL_ORIGINAL")
    parity["R01_vs_M21_C01"] = _parity_series("R01_CATEGORICAL_FULL", "C01_CTRL_INDEPENDENT_CATEGORICAL")
    tw_raw_diffs, tw_norm_diffs = {}, {}
    for sid in parity_scenarios:
        tw_raw_diffs[sid] = max_abs_difference(
            ensemble_pred["E00"][sid], np.asarray(m21_ckpt["ensemble_predictions"]["ENS_00"][sid], dtype=np.float64)
        )
        tw_norm_diffs[sid] = max_abs_difference(
            ensemble_pred["E01"][sid], np.asarray(m21_ckpt["ensemble_predictions"]["ENS_01"][sid], dtype=np.float64)
        )
    parity["E00_vs_M21_ENS_00"] = {
        "clean_max_abs_diff": tw_raw_diffs["clean"],
        "all_31_scenarios_max_abs_diff": max(tw_raw_diffs.values()),
        "all_within_tolerance": bool(max(tw_raw_diffs.values()) <= tol_ref),
    }
    parity["E01_vs_M21_ENS_01"] = {
        "clean_max_abs_diff": tw_norm_diffs["clean"],
        "all_31_scenarios_max_abs_diff": max(tw_norm_diffs.values()),
        "all_within_tolerance": bool(max(tw_norm_diffs.values()) <= tol_ref),
    }
    parity["component_ab_norm_clean_reference"] = {
        **ab_reference_check,
        "all_within_tolerance": bool(ab_reference_check.get("within_tolerance", True)) if ab_reference_check["available"] else None,
    }
    if not all(parity[k].get("all_within_tolerance", True) for k in parity):
        raise M21_1FoldError(f"M21.1 reference parity failure at {key}: {parity}")
    # ------------------------------------------------------------------
    # Stage J coefficient groups / effective regularization diagnostics
    # ------------------------------------------------------------------
    w_groups = matrices["w_groups"]
    group_names = sorted(set(w_groups))
    W_val_clean = W_val["clean"]
    coefficient_diagnostics: dict[str, Any] = {}
    effective_regularization: dict[str, Any] = {}
    for rid in RANKER_IDS:
        rec = ranker_records[rid]
        beta_full = np.asarray(rec["_equivalent_beta_full"], dtype=np.float64)
        group_diag: dict[str, Any] = {}
        total_energy = float(np.sum(beta_full ** 2))
        group_contribs = []
        for g in group_names:
            idx = [i for i, gg in enumerate(w_groups) if gg == g]
            if not idx:
                group_diag[g] = {
                    "column_count": 0, "coefficient_l2_energy": 0.0, "coefficient_l1": 0.0,
                    "coefficient_energy_share": 0.0, "validation_contribution_std": 0.0,
                    "validation_contribution_mean_abs": 0.0, "validation_contribution_variance": 0.0,
                }
                group_contribs.append(0.0)
                continue
            b_g = beta_full[idx]
            contrib = W_val_clean[:, idx] @ b_g
            group_energy = float(np.sum(b_g ** 2))
            group_contribs.append(float(np.var(contrib, ddof=0)))
            group_diag[g] = {
                "column_count": int(len(idx)),
                "coefficient_l1": float(np.sum(np.abs(b_g))),
                "coefficient_l2_energy": group_energy,
                "coefficient_energy_share": float(group_energy / total_energy) if total_energy > 0 else 0.0,
                "validation_contribution_std": float(np.std(contrib, ddof=0)),
                "validation_contribution_mean_abs": float(np.mean(np.abs(contrib))),
                "validation_contribution_variance": float(np.var(contrib, ddof=0)),
            }
        sum_group_var = float(sum(group_contribs))
        for g in group_names:
            group_diag[g]["share_of_sum_group_contribution_variance"] = (
                float(group_diag[g]["validation_contribution_variance"] / sum_group_var)
                if sum_group_var > 0 else 0.0
            )
        coefficient_diagnostics[rid] = {
            "parameterization": rec["definition"],
            "parameter_count": int(rec["parameter_count"]),
            "raw_coef_l1_norm": float(rec["raw_coef_l1_norm"]),
            "raw_coef_l2_norm": float(rec["raw_coef_l2_norm"]),
            "raw_coef_max_abs": float(rec["raw_coef_max_abs"]),
            "raw_coef_fingerprint": rec["raw_parameter_fingerprint"],
            "equivalent_original_space_beta_l1_norm": float(rec["equivalent_beta_l1_norm"]),
            "equivalent_original_space_beta_l2_norm": float(rec["equivalent_beta_l2_norm"]),
            "equivalent_original_space_beta_fingerprint": rec["equivalent_beta_fingerprint"],
            "equivalent_beta_prediction_train_max_abs_diff": float(rec["equivalent_beta_prediction_train_max_abs_diff"]),
            "equivalent_beta_prediction_validation_clean_max_abs_diff": float(rec["equivalent_beta_prediction_validation_clean_max_abs_diff"]),
            "groups": group_diag,
            "total_prediction_std_clean_validation": float(np.std(W_val_clean @ beta_full, ddof=0)),
            "sum_group_contribution_variance": sum_group_var,
            "coefficient_split_caveat": "Exact duplicate columns can split coefficients arbitrarily; group energy and prediction-contribution summaries use equivalent original-space coefficients and are descriptive, not independent feature importances.",
        }
        eff = {
            "ranker_id": rid,
            "penalty_info": rec["penalty_info"],
            "objective_value": float(rec["objective_value"]),
            "gradient_l2_norm": float(rec["gradient_l2_norm"]),
            "design_train_spectrum": rec["_design_train_spectrum"],
            "parameter_count": int(rec["parameter_count"]),
        }
        if rid == "R01_CATEGORICAL_FULL":
            # Empirical duplicate coefficient-splitting check.
            beta01v = np.asarray(rec["_equivalent_beta_full"], dtype=np.float64)
            devs = []
            for c in non_singleton_prefer:
                m = c["multiplicity"]
                rep = int(c["canonical_index"])
                signs = c["signs_relative_to_canonical"]
                theta_c = 0.0
                for j in c["members"]:
                    theta_c += float(signs[str(j)]) * float(beta01v[j])
                for j in c["members"]:
                    expected = float(signs[str(j)]) * theta_c / float(m)
                    devs.append(abs(float(beta01v[j]) - expected))
            eff["duplicate_group_empirical_min_norm_max_deviation"] = float(max(devs)) if devs else 0.0
            eff["duplicate_groups_checked"] = len(non_singleton_prefer)
            eff["effective_penalty_per_duplicate_direction"] = [
                {"multiplicity": int(c["multiplicity"]), "effective_lambda": float(1.0 / c["multiplicity"])}
                for c in non_singleton_prefer
            ]
        if rid == "R06_RESIDUAL_CATEGORICAL":
            eff["projection_residual_rank"] = int(proj_stats["rank_z_residual"])
            eff["projection_residual_energy_fraction"] = float(proj_stats["residual_energy_fraction"])
            eff["projection_parallel_energy_fraction"] = float(proj_stats["parallel_energy_fraction"])
        if rid == "R04_RANK_COMPRESSED_EQUIVALENT":
            eff["svd_compression_stats"] = svd_stats
        if rid == "R05_GENERALIZED_RIDGE_EQUIVALENT":
            eff["qr_generalized_stats"] = qr_stats
        if rid == "R07_PROJECTED_GEOMETRY_ONLY":
            eff["projection_B_rank"] = int(proj_stats["B_rank"])
            eff["projection_B_condition_number_retained"] = proj_stats["B_condition_number_retained"]
        if rid == "R08_CLINICAL_BLOCK_RIDGE":
            eff["clinical_columns_count"] = len(matrices["r08_clinical_columns"])
            eff["other_columns_count"] = int(matrices["r08_other_columns_count"])
            eff["r08_mapping_fingerprint"] = matrices["r08_mapping_fingerprint"]
            eff["clinical_columns"] = list(matrices["r08_clinical_columns"])
            eff["origin_column_counts"] = dict(matrices["r08_origin_counts"])
            eff["excluded_derived_or_ambiguous_raw_features"] = list(config["r08_group_penalty"]["excluded_derived_or_ambiguous_raw_features"])
        if rid == "R03_DUPLICATION_ONLY":
            eff["copies_appended"] = len(copy_map_r03)
            eff["cross_block_classes"] = len(cross_classes)
            eff["direct_multiplicity_ridge_weights_unique"] = sorted(float(v) for v in np.unique(np.round(direct_l2_weights, 12)))
        effective_regularization[rid] = eff
    # Free model objects not needed after extracting diagnostics; keep serializable data only.
    # Ensemble prediction distribution diagnostics.
    distribution_diagnostics: dict[str, Any] = {}
    for rid in RANKER_IDS:
        distribution_diagnostics[rid] = ranker_records[rid]["prediction_distribution_validation_clean"]
    for eid in sorted(ensemble_pred):
        arr = ensemble_pred[eid]["clean"]
        distribution_diagnostics[eid] = prediction_distribution_diagnostics(arr)
        distribution_diagnostics[eid]["ensemble_prediction_unique_count"] = int(len(np.unique(arr)))
        distribution_diagnostics[eid]["ensemble_prediction_tie_pair_fraction"] = distribution_diagnostics[eid]["raw_tie_pair_fraction"]
    # Serialize checkpoint payload (drop private arrays/objects).
    ensembles_payload = {
        eid: {
            sid: [float(x) for x in ensemble_pred[eid][sid]]
            for sid in SCENARIO_ORDER_ALL
        } for eid in sorted(ensemble_pred)
    }
    protected_rankers = {
        rid: {k: v for k, v in ranker_records[rid].items() if not k.startswith("_") and k not in ("raw_predictions_by_scenario", "normalized_predictions_by_scenario", "training_raw_predictions")}
        for rid in RANKER_IDS
    }
    payload = {
        "fold_key": [int(key[0]), int(key[1])],
        "outer_train_membership_sha256": sha256_text("\n".join(train_ids)),
        "validation_membership_sha256": sha256_text("\n".join(val_ids)),
        "outer_train_n": len(train_ids),
        "validation_n": len(val_ids),
        "feature_ordering": {
            "X_feature_names": x_names,
            "Z_feature_names": z_names,
            "W_feature_names": w_names,
            "X_feature_count": qx,
            "Z_feature_count": qz,
            "W_feature_count": qx + qz,
            "X_order_fingerprint": sha256_text("\n".join(x_names)),
            "Z_order_fingerprint": sha256_text("\n".join(z_names)),
            "W_order_fingerprint": sha256_text("\n".join(w_names)),
        },
        "preprocessing_state": {
            "preprocessor_fingerprint": matrices["preprocessor_fingerprint"],
            "rare_encoder_fingerprint": matrices["rare_encoder_fingerprint"],
            "scaler_fingerprint": matrices["scaler_fingerprint"],
            "raw_train_feature_count": int(matrices["raw_train_feature_count"]),
            "raw_features_dropped_count": int(matrices["preprocessor_dropped_raw_count"]),
            "rare_encoder_support_min": 20,
            "standardization": "training_mean_population_std_ddof0",
            "r08_clinical_mask_sha256": sha256_text(compact_canonical_json([int(v) for v in matrices["r08_clinical_mask"]])),
        },
        "matrix_redundancy_audit": {
            "X_duplicate_audit": dup_x,
            "Z_duplicate_audit": dup_z,
            "W_duplicate_audit": dup_w,
            "X_spectrum": spec_x,
            "Z_spectrum": spec_z,
            "W_spectrum": spec_w,
            "historical_m21_byte_counter_parity": hist_parity,
            "cross_block_redundancy": {
                "cross_block_signed_equivalence_classes": len(cross_classes),
                "cross_block_z_members": len(copy_map_r03),
                "cross_block_redundant_columns": int(sum(len(c["z_member_indices"]) for c in cross_classes)),
                "z_only_signed_equivalence_classes": int(sum(1 for c in non_singleton_prefer if not c["x_member_indices"])),
                "x_only_signed_equivalence_classes": int(sum(1 for c in non_singleton_prefer if not c["z_member_indices"])),
                "cross_block_classes_detail": [
                    {
                        "canonical_feature": c["canonical_feature"],
                        "multiplicity": c["multiplicity"],
                        "x_members": [w_names[j] for j in c["x_member_indices"]],
                        "z_members": [w_names[j] for j in c["z_member_indices"]],
                        "signs_relative_to_canonical": c["signs_relative_to_canonical"],
                    } for c in cross_classes
                ],
            },
        },
        "duplicate_equivalence_classes": {
            "X_classes": dup_x["signed_equivalence"]["classes"],
            "Z_classes": dup_z["signed_equivalence"]["classes"],
            "W_classes": dup_w["signed_equivalence"]["classes"],
            "R02_prefer_x_canonical_classes": signed_classes_prefer_x,
            "R02_retained_indices": [int(v) for v in retained_r02],
            "R02_removed_column_count": int(qx + qz - len(retained_r02)),
            "R03_copy_map": [[int(r), int(s)] for r, s in copy_map_r03],
        },
        "query_relationship_checks": query_rel_checks,
        "projection_diagnostics": {
            "transform_fingerprint": fingerprint_array(proj_transform.B) + ":" + fingerprint_array(proj_transform.V_res),
            "projection_stats": proj_stats,
            "field_residual_summary": proj_field_summary,
            "query_projection_diagnostics": projection_query_diagnostics,
        },
        "svd_compression_stats": svd_stats,
        "qr_generalized_stats": qr_stats,
        "ranker_fits": protected_rankers,
        "ranker_predictions": {
            "raw": {rid: {sid: [float(x) for x in ranker_records[rid]["_pred_raw_by_sid"][sid]] for sid in SCENARIO_ORDER_ALL} for rid in RANKER_IDS},
            "normalized": {rid: {sid: [float(x) for x in ranker_records[rid]["_pred_norm_by_sid"][sid]] for sid in SCENARIO_ORDER_ALL} for rid in RANKER_IDS},
            "training_raw": {rid: [float(x) for x in ranker_records[rid]["_train_raw"]] for rid in RANKER_IDS},
        },
        "ensemble_predictions": ensembles_payload,
        "ab_norm_clean": {
            "A_norm_clean": [float(x) for x in a_norm_by_sid["clean"]],
            "B_norm_clean": [float(x) for x in b_norm_by_sid["clean"]],
        },
        "reference_parity": parity,
        "ensemble_formula_parity": ensemble_formula_parity,
        "real_fold_equivalence": real_fold_equivalence,
        "coefficient_group_diagnostics": coefficient_diagnostics,
        "effective_regularization": effective_regularization,
        "score_distribution_diagnostics": distribution_diagnostics,
        "r08_mapping": {
            "clinical_column_count": len(matrices["r08_clinical_columns"]),
            "other_column_count": matrices["r08_other_columns_count"],
            "clinical_columns": list(matrices["r08_clinical_columns"]),
            "origin_column_counts": matrices["r08_origin_counts"],
            "mapping_fingerprint": matrices["r08_mapping_fingerprint"],
        },
        "runtime_seconds": float(time.perf_counter() - t_start),
    }
    return store.save_fold(key, split_fp, jsonable(payload))


def validate_cached_m21_1_fold(
    context: Any,
    checkpoint: Mapping[str, Any],
    key: tuple[int, int],
    *,
    config: Mapping[str, Any] | None = None,
) -> None:
    parity = checkpoint.get("reference_parity", {})
    required = (
        "R00_vs_M21_C00", "R01_vs_M21_C01", "E00_vs_M21_ENS_00", "E01_vs_M21_ENS_01",
        "component_ab_norm_clean_reference",
    )
    for sec in required:
        if sec not in parity:
            raise M21_1FoldError(f"Cached M21.1 checkpoint missing reference parity section {sec} at {key}")
        if parity[sec].get("all_within_tolerance") is False:
            raise M21_1FoldError(f"Cached M21.1 checkpoint reference parity failed at {key}: {sec}")
    if set(checkpoint.get("ranker_predictions", {}).get("raw", {})) != set(RANKER_IDS):
        raise M21_1FoldError(f"Cached M21.1 ranker raw predictions set mismatch at {key}")
    if set(checkpoint.get("ranker_predictions", {}).get("normalized", {})) != set(RANKER_IDS):
        raise M21_1FoldError(f"Cached M21.1 ranker normalized predictions set mismatch at {key}")
    if set(checkpoint.get("ensemble_predictions", {})) != set(RANKER_TO_ENSEMBLE.values()):
        raise M21_1FoldError(f"Cached M21.1 ensemble predictions set mismatch at {key}")
    for rid in RANKER_IDS:
        if set(checkpoint["ranker_predictions"]["raw"][rid]) != set(SCENARIO_ORDER_ALL):
            raise M21_1FoldError(f"Cached M21.1 ranker scenario set mismatch: {rid}:{key}")
    for eid in RANKER_TO_ENSEMBLE.values():
        if set(checkpoint["ensemble_predictions"][eid]) != set(SCENARIO_ORDER_ALL):
            raise M21_1FoldError(f"Cached M21.1 ensemble scenario set mismatch: {eid}:{key}")
    eq = checkpoint.get("real_fold_equivalence", {})
    for comp in ("R01_vs_R04", "R01_vs_R05", "R03_vs_direct_multiplicity_ridge", "R07_vs_direct_generalized_X"):
        if not all(eq.get(comp, {}).get("real_fold_equivalence_checks", {}).values()):
            raise M21_1FoldError(f"Cached M21.1 real-fold equivalence check failed at {key}: {comp}")
    if checkpoint.get("outer_train_n") is None or checkpoint.get("validation_n") is None:
        raise M21_1FoldError(f"Cached M21.1 checkpoint missing fold sizes at {key}")
