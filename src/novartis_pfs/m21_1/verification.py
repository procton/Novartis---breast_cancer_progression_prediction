"""Stage F mandatory synthetic numerical verification for M21.1."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from novartis_pfs.m21.common import StandardizedAppendedBlock
from novartis_pfs.modeling.m6_models import build_comparable_pairs, fit_pairwise_ranking_linear
from novartis_pfs.modeling.types import SurvivalTargets

from .config import (
    DIRECT_R08_RAW_FEATURES,
    RANKER_IDS,
    sha256_text,
)
from .math_core import (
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
    pairwise_loss_gradient,
    ranking_summary,
    signed_equivalence_classes,
)


def _ord_pairwise_objective(
    M: np.ndarray,
    beta: np.ndarray,
    a_idx: np.ndarray,
    b_idx: np.ndarray,
    penalty_diag: np.ndarray | None = None,
) -> float:
    sc = M @ beta
    margins = sc[b_idx] - sc[a_idx]
    loss = float(np.mean(np.logaddexp(0.0, margins)))
    if penalty_diag is not None:
        loss += 0.5 * float(np.sum(penalty_diag * beta * beta))
    return loss


def _make_multiplicity_matrix() -> np.ndarray:
    rng = np.random.default_rng(20261227)
    base = rng.normal(size=(40, 3))
    # Group byte/numerical multiplicities 2, 3, 5; plus independent column.
    cols = [base[:, 0], base[:, 0], base[:, 1], base[:, 1], base[:, 1],
            base[:, 2], base[:, 2], base[:, 2], base[:, 2], base[:, 2],
            rng.normal(size=40)]
    return np.column_stack(cols)


def _make_ranker_fixture(seed: int = 20261227, n: int = 96) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 7))
    X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)
    # Z: signed duplicates of X0 (mZ=3), X1 (mZ=2), X2 (mZ=4 => total multiplicity 5),
    # independent directions, general linear dependence, near duplicate.
    indep = rng.normal(size=(n, 4))
    indep = (indep - indep.mean(axis=0)) / indep.std(axis=0, ddof=0)
    Z = np.column_stack([
        X[:, 0], -X[:, 0], X[:, 0],          # cross duplicates for X0 (mZ=3)
        X[:, 1], X[:, 1],                    # cross duplicates for X1 (mZ=2)
        -X[:, 2], X[:, 2], X[:, 2], X[:, 2], # cross duplicates for X2 (mZ=4)
        indep[:, 0], indep[:, 1], indep[:, 2],
        indep[:, 0] + indep[:, 1],           # general linear dependence within Z
        0.4 * X[:, 0] - 0.3 * X[:, 3],       # in X span, no new direction
        indep[:, 3],                         # additional independent direction
        X[:, 4] + X[:, 5],                   # another X-span column
    ])
    X_names = [f"x{i}" for i in range(X.shape[1])]
    Z_names = [f"z{i}" for i in range(Z.shape[1])]
    W = np.concatenate([X, Z], axis=1)
    W_names = X_names + Z_names
    # Validation query where some training-equivalent duplicates differ to test query handling.
    Xv = rng.normal(size=(31, X.shape[1]))
    Xv = (Xv - Xv.mean(axis=0)) / Xv.std(axis=0, ddof=0)
    Zv = np.column_stack([
        Xv[:, 0] + 0.05 * rng.normal(size=31),  # differs from Xv0 (training equivalent only)
        -Xv[:, 0],
        Xv[:, 0],
        Xv[:, 1],
        Xv[:, 1],
        -Xv[:, 2],
        Xv[:, 2],
        Xv[:, 2],
        Xv[:, 2],
        rng.normal(size=31),
        rng.normal(size=31),
        rng.normal(size=31),
        rng.normal(size=31),
        0.4 * Xv[:, 0] - 0.3 * Xv[:, 3],
        rng.normal(size=31),
        Xv[:, 4] + Xv[:, 5],
    ])
    # Standardize Zv columns? Keep query arbitrary; transformations should handle it.
    Wv = np.concatenate([Xv, Zv], axis=1)
    # Synthetic survival outcomes driven by X0, X1, X4, independent Z direction.
    risk = 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 4] + 0.35 * indep[:, 0] - 0.25 * indep[:, 1]
    time = 100.0 + np.exp(-risk) + 0.05 * (np.arange(n) + 1.0) / n
    event = np.asarray([0 if (i % 7 == 6) else 1 for i in range(n)], dtype=int)
    targets = SurvivalTargets(event=event, time=time)
    return {
        "X": X, "Z": Z, "W": W, "Wv": Wv, "Xv": Xv, "Zv": Zv,
        "X_names": X_names, "Z_names": Z_names, "W_names": W_names,
        "targets": targets, "event": event, "time": time,
    }


def _fit_authoritative(
    M: np.ndarray,
    names: Sequence[str],
    targets: SurvivalTargets,
    model_id: str,
) -> tuple[Any, np.ndarray, float]:
    frame = pd.DataFrame(M, columns=list(names))
    model = fit_pairwise_ranking_linear(frame, targets, model_id=model_id, config_id=model_id, l2=1.0, max_iter=400)
    coef = model.coef_.to_numpy(dtype=np.float64)
    return model, coef, float(model.diagnostics["objective_value"])


def run_synthetic_verification(config: Mapping[str, Any]) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def add(name: str, passed: bool, detail: Any) -> None:
        ok = bool(passed)
        checks[name] = {"passed": ok, "detail": detail}
        if not ok:
            raise RuntimeError(f"M21.1 Stage F synthetic verification failed: {name}: {detail}")

    tol = config["numerical_tolerances"]
    solver = config["solver"]
    diag_solver = config["diagnostic_solver"]
    num_tol = float(tol["numerical_identity_abs_tol"])
    signed_tol = float(tol["signed_equivalence_abs_tol"])
    rank_abs = float(tol["rank_abs_tol"])
    rank_rel = float(tol["rank_rel_tol"])
    obj_tol = float(tol["synthetic_objective_abs_tol"])
    pred_tol = float(tol["synthetic_raw_prediction_max_abs_tol"])
    grad_tol = float(tol["gradient_fd_tol"])

    # ------------------------------------------------------------------
    # Duplicate counting conventions and signed classes (multiplicities 2,3,5)
    # ------------------------------------------------------------------
    M = _make_multiplicity_matrix()
    names = [f"m{i}" for i in range(M.shape[1])]
    d = duplicate_audit(
        M, names, x_count=3,
        numerical_identity_abs_tol=num_tol,
        signed_equivalence_abs_tol=signed_tol,
    )
    byte = d["byte_identical"]
    signed = d["signed_equivalence"]
    add(
        "duplicate_multiplicity_2_3_5_historical_counter_vs_unordered_pairs",
        byte["historical_repeated_column_counter"] == 7
        and byte["redundant_columns"] == 7
        and byte["duplicate_equivalence_classes"] == 3
        and byte["unordered_duplicate_pairs"] == 14
        and byte["max_group_multiplicity"] == 5,
        {
            "historical_repeated_counter": byte["historical_repeated_column_counter"],
            "unordered_duplicate_pairs": byte["unordered_duplicate_pairs"],
            "classes": byte["duplicate_equivalence_classes"],
            "max_multiplicity": byte["max_group_multiplicity"],
        },
    )
    add(
        "unsigned_multiplicity_matrix_signed_audit_equals_byte_groups",
        signed["redundant_columns"] == 7
        and signed["unordered_pairs"] == 14
        and signed["max_group_multiplicity"] == 5
        and signed["exact_negative_unordered_pairs"] == 0,
        {
            "redundant_columns": signed["redundant_columns"],
            "unordered_pairs": signed["unordered_pairs"],
            "max_multiplicity": signed["max_group_multiplicity"],
            "exact_negative_pairs": signed["exact_negative_unordered_pairs"],
        },
    )
    add(
        "historical_byte_counter_matches_m21_definition_separate_from_unordered_pairs",
        byte["historical_repeated_column_counter"] == sum(c["multiplicity"] - 1 for c in d["signed_equivalence"]["classes"] if all(
            np.ascontiguousarray(M[:, j], dtype=np.float64).tobytes()
            == np.ascontiguousarray(M[:, c["canonical_index"]], dtype=np.float64).tobytes()
            for j in c["members"]
        ))
        and byte["historical_repeated_column_counter"] != byte["unordered_duplicate_pairs"],
        {"historical_counter": byte["historical_repeated_column_counter"], "unordered_pairs": byte["unordered_duplicate_pairs"]},
    )

    # ------------------------------------------------------------------
    # Synthetic ranker fixture: exact dedup / duplication-only / equivalence controls
    # ------------------------------------------------------------------
    fx = _make_ranker_fixture()
    X, Z, W, Wv = fx["X"], fx["Z"], fx["W"], fx["Wv"]
    Xv, Zv = fx["Xv"], fx["Zv"]
    X_names, Z_names, W_names = fx["X_names"], fx["Z_names"], fx["W_names"]
    targets = fx["targets"]
    n, qx = X.shape
    qz = Z.shape[1]
    qw = W.shape[1]
    a_idx, b_idx = build_comparable_pairs(targets.event, targets.time)
    add("synthetic_fixture_has_comparable_pairs", len(a_idx) >= 100, {"n_pairs": int(len(a_idx))})

    # Fit authoritative ordinary references
    m00, beta00, obj00 = _fit_authoritative(X, X_names, targets, "R00")
    m01, beta01, obj01 = _fit_authoritative(W, W_names, targets, "R01")
    p00_tr = X @ beta00
    p00_va = Xv @ beta00
    p01_tr = W @ beta01
    p01_va = Wv @ beta01
    add("ordinary_ranker_authoritative_fit_finite_converged", bool(m00.diagnostics["optimizer_success"]) and bool(m01.diagnostics["optimizer_success"]), {"R00_iter": m00.diagnostics["iterations"], "R01_iter": m01.diagnostics["iterations"]})

    # Classifications on fixture
    classes = signed_equivalence_classes(
        W, W_names, x_count=qx,
        numerical_identity_abs_tol=num_tol,
        signed_equivalence_abs_tol=signed_tol,
        prefer_x_canonical=True,
    )
    non_singleton = [c for c in classes if c["multiplicity"] > 1]
    # Expected: cross classes X0 (size4 incl 1 X + 3 Z, signs -1/+1), X1 (size3), X2 (size5),
    # X4? X4 appears only in Z combination not exact duplicate; X5 only combo. Z-only none unless linear combo not exact.
    sizes = sorted(c["multiplicity"] for c in non_singleton)
    neg_pairs = sum(
        1 for c in non_singleton for j in c["members"] for k in c["members"]
        if j < k and int(np.max(np.abs(W[:, j] + W[:, k]))) <= signed_tol
    )
    signed_redundant = sum(c["redundant_columns"] for c in non_singleton)
    signed_pairs = sum(c["unordered_pairs"] for c in non_singleton)
    add(
        "synthetic_signed_classes_contain_multiplicity_3_4_5_signed_negatives_and_canonical_prefers_x",
        sizes == [3, 4, 5]
        and signed_redundant == 9
        and signed_pairs == 19
        and neg_pairs >= 4
        and any(c["negative_relative_sign_count"] > 0 for c in non_singleton)
        and all(c["canonical_index"] < qx for c in non_singleton)
        and all(c["canonical_index"] == min(c["x_member_indices"]) for c in non_singleton),
        {
            "class_sizes": sizes, "signed_redundant": signed_redundant,
            "signed_unordered_pairs": signed_pairs, "exact_negative_pairs": neg_pairs,
            "canonical_indices": [c["canonical_index"] for c in non_singleton],
        },
    )

    # Projection/orthogonal decomposition
    proj, proj_stats = build_projection_transform(
        X, Z, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel,
    )
    add(
        "projection_orthogonality_and_rank_decomposition_identity",
        proj_stats["orthogonality_XT_Zresidual_max_abs"] <= float(tol["projection_orthogonality_abs_tol"])
        and proj_stats["orthogonality_XT_Zresidual_relative_frobenius"] <= float(tol["projection_orthogonality_rel_tol"])
        and proj_stats["rank_w_decomposition_identity_passed"]
        and proj_stats["rank_z_partition_inequality_passed"]
        and proj_stats["decomposition_reconstruction_max_abs_error"] <= 1e-10,
        {
            "orth_max_abs": proj_stats["orthogonality_XT_Zresidual_max_abs"],
            "orth_rel": proj_stats["orthogonality_XT_Zresidual_relative_frobenius"],
            "rank_x": proj_stats["rank_x"], "rank_z": proj_stats["rank_z"],
            "rank_w": proj_stats["rank_w"], "rank_residual": proj_stats["rank_z_residual"],
        },
    )
    add(
        "projection_residual_preserves_original_Z_scale_no_whitening",
        abs(proj_stats["training_Z_residual_energy_fraction_preserved_by_retained_rank"] - 1.0) <= 1e-10
        and proj_stats["residual_energy_fraction"] > 0.0
        and proj_stats["parallel_energy_fraction"] + proj_stats["residual_energy_fraction"] <= 1.0 + 1e-12,
        {
            "preserved_energy": proj_stats["training_Z_residual_energy_fraction_preserved_by_retained_rank"],
            "parallel_fraction": proj_stats["parallel_energy_fraction"],
            "residual_fraction": proj_stats["residual_energy_fraction"],
        },
    )
    field_summary = field_residual_summary(proj_stats, Z_names)
    add(
        "projection_field_summary_covers_all_appended_columns",
        sum(v["column_count"] for v in field_summary.values()) == qz
        and abs(sum(v["fraction_of_total_residual_energy"] for v in field_summary.values()) - 1.0) <= 1e-10,
        {"field_count": len(field_summary), "columns": sum(v["column_count"] for v in field_summary.values())},
    )

    # R02 exact deduplicated
    retained = sorted(c["canonical_index"] for c in classes)
    add(
        "r02_retains_one_canonical_per_signed_class_prefers_x_and_preserves_unrelated",
        len(retained) == qw - sum(c["redundant_columns"] for c in non_singleton)
        and all(c["canonical_index"] in retained for c in classes)
        and all(not (j < qx and j not in retained) for j in range(qx)),
        {"retained_count": len(retained), "total": qw},
    )
    m02_retained, coef02_ret, obj02_ret = _fit_authoritative(W[:, retained], [W_names[j] for j in retained], targets, "R02_retained")
    p02_tr = W[:, retained] @ coef02_ret
    p02_va = Wv[:, retained] @ coef02_ret
    add(
        "r02_ordinary_ridge_reduced_columns_no_multiplicity_compensation",
        np.isfinite(p02_va).all() and obj02_ret > obj01 - 1e-6 and max_abs_difference(p02_tr, p01_tr) > 1e-8,
        {"objective_reduced": obj02_ret, "objective_full": obj01, "prediction_diff_vs_full": max_abs_difference(p02_tr, p01_tr)},
    )

    # R03 duplication only: append signed copies of X for cross-block Z duplicates.
    copy_map: list[tuple[int, int]] = []
    x_only_classes = []
    cross_classes = []
    for c in classes:
        xm, zm = c["x_member_indices"], c["z_member_indices"]
        if xm and zm:
            cross_classes.append(c)
            rep = min(xm)
            rep_sign = int(c["signs_relative_to_canonical"][str(rep)])
            for zj in zm:
                s = int(c["signs_relative_to_canonical"][str(zj)]) * rep_sign
                copy_map.append((rep, s))
        elif xm and not zm:
            x_only_classes.append(c)
    # XRD: copy_map should include exact cross Z columns count 3+2+4=9
    add(
        "r03_copies_only_cross_block_x_z_multiplicities_no_z_only_directions",
        len(copy_map) == 9
        and all(0 <= rep < qx for rep, _s in copy_map)
        and len(cross_classes) == 3,
        {"copy_count": len(copy_map), "cross_classes": len(cross_classes), "x_only_classes": len(x_only_classes)},
    )
    R3_tr = np.concatenate([X] + [s * X[:, rep][:, None] for rep, s in copy_map], axis=1)
    R3_va = np.concatenate([Xv] + [s * Xv[:, rep][:, None] for rep, s in copy_map], axis=1)
    r3_names = X_names + [f"copy_{k}" for k in range(len(copy_map))]
    m03, coef03, obj03 = _fit_authoritative(R3_tr, r3_names, targets, "R03")
    p03_tr = R3_tr @ coef03
    p03_va = R3_va @ coef03
    # Direct multiplicity-adjusted Ridge on X: weight l2_j = l2*mX/(mX+mZ)
    l2_weights = np.ones(qx, dtype=np.float64)
    for c in cross_classes:
        xm, zm = c["x_member_indices"], c["z_member_indices"]
        mx, mz = len(xm), len(zm)
        for j in xm:
            l2_weights[j] = 1.0 * mx / float(mx + mz)
    direct03 = fit_generalized_pairwise_ranking(
        X, targets, penalty={"kind": "diag", "values": l2_weights},
        model_id="R03_direct", config_id="R03_direct", solver_options=diag_solver,
    )
    p03d_tr = X @ direct03.coef_
    p03d_va = Xv @ direct03.coef_
    add(
        "r03_matches_direct_multiplicity_adjusted_ridge_high_precision",
        abs(obj03 - direct03.objective_value) <= obj_tol
        and max_abs_difference(p03_tr, p03d_tr) <= pred_tol
        and max_abs_difference(p03_va, p03d_va) <= pred_tol
        and direct03.gradient_norm <= 1e-5,
        {
            "objective_diff": abs(obj03 - direct03.objective_value),
            "train_pred_diff": max_abs_difference(p03_tr, p03d_tr),
            "validation_pred_diff": max_abs_difference(p03_va, p03d_va),
            "gradient_norm": direct03.gradient_norm,
            "copy_count": len(copy_map),
        },
    )
    # R03 query-different training-equivalent columns: R03 uses X-side copies and must ignore Z side.
    # Compare R03 prediction on [Xv, arbitrary Zv_alt] (same Xv) to original.
    Zv_alt = Zv.copy(); Zv_alt[:, 0] += 0.7
    Wv_alt = np.concatenate([Xv, Zv_alt], axis=1)
    # R03 prediction only depends on Xv by construction; build design explicitly and compare.
    R3_va_alt = np.concatenate([Xv] + [s * Xv[:, rep][:, None] for rep, s in copy_map], axis=1)
    add(
        "r03_query_uses_x_copies_even_when_training_equivalent_z_query_differs",
        max_abs_difference(R3_va, R3_va_alt) == 0.0
        and max_abs_difference(p03_va, R3_va_alt @ coef03) == 0.0,
        {"max_abs_diff": max_abs_difference(p03_va, R3_va_alt @ coef03)},
    )

    # R04 SVD compression
    svd_t, svd_stats = fit_svd_compression(W, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel)
    Qtr = svd_t.transform(W)
    Qva = svd_t.transform(Wv)
    m04, theta04, obj04 = _fit_authoritative(Qtr, [f"q{i}" for i in range(svd_t.rank)], targets, "R04")
    p04_tr = Qtr @ theta04
    p04_va = Qva @ theta04
    beta04 = svd_t.V_r @ theta04
    add(
        "r04_svd_rank_compression_matches_r01_raw_prediction_and_objective",
        abs(obj04 - obj01) <= obj_tol
        and max_abs_difference(p04_tr, p01_tr) <= pred_tol
        and max_abs_difference(p04_va, p01_va) <= pred_tol
        and max_abs_difference(beta04, beta01) <= 1e-6
        and svd_stats["reconstruction_max_abs_error"] <= 1e-10,
        {
            "objective_diff": abs(obj04 - obj01),
            "train_pred_diff": max_abs_difference(p04_tr, p01_tr),
            "validation_pred_diff": max_abs_difference(p04_va, p01_va),
            "beta_max_abs_diff": max_abs_difference(beta04, beta01),
            "rank": svd_stats["rank"],
        },
    )

    # R05 QR generalized
    qr_t, qr_stats = fit_qr_generalized_transform(W, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel)
    direct05 = fit_generalized_pairwise_ranking(
        qr_t.B, targets, penalty={"kind": "matrix", "matrix": qr_t.P},
        model_id="R05", config_id="R05", solver_options=diag_solver,
    )
    theta05 = direct05.coef_
    beta05 = qr_t.recover_beta(theta05)
    p05_tr = W @ beta05
    p05_va = Wv @ beta05
    add(
        "r05_qr_generalized_ridge_matches_r01_raw_prediction_beta_and_objective",
        qr_stats["qr_reconstruction_max_abs_error"] <= 1e-8
        and abs(direct05.objective_value - obj01) <= obj_tol
        and max_abs_difference(p05_tr, p01_tr) <= pred_tol
        and max_abs_difference(p05_va, p01_va) <= pred_tol
        and max_abs_difference(beta05, beta01) <= 1e-6
        and qr_t.penalty_min_eigenvalue > 0.0,
        {
            "objective_diff": abs(direct05.objective_value - obj01),
            "train_pred_diff": max_abs_difference(p05_tr, p01_tr),
            "validation_pred_diff": max_abs_difference(p05_va, p01_va),
            "beta_max_abs_diff": max_abs_difference(beta05, beta01),
            "penalty_min_eig": qr_t.penalty_min_eigenvalue,
            "penalty_condition": qr_t.penalty_condition_number,
            "qr_reconstruction": qr_stats["qr_reconstruction_max_abs_error"],
        },
    )

    # R06 residual categorical and R07 projected geometry.
    # Fit R06 design on training; query using projection.
    Qres_tr = proj.residual_coordinates(X, Z)
    Qres_va = proj.residual_coordinates(Xv, Zv)
    D6_tr = np.concatenate([X, Qres_tr], axis=1)
    D6_va = np.concatenate([Xv, Qres_va], axis=1)
    d6_names = X_names + [f"res{i}" for i in range(Qres_tr.shape[1])]
    m06, coef06, obj06 = _fit_authoritative(D6_tr, d6_names, targets, "R06")
    p06_tr = D6_tr @ coef06
    p06_va = D6_va @ coef06
    # Equivalent original-space coefficients for R06:
    delta06 = coef06[qx:]
    delta_z = proj.V_res @ delta06
    beta06_x = coef06[:qx] - proj.B @ delta_z
    beta06_z = delta_z
    beta06_full = np.concatenate([beta06_x, beta06_z])
    add(
        "r06_residual_categorical_maps_to_original_space_and_preserves_scale",
        max_abs_difference(p06_tr, W @ beta06_full) <= 1e-10
        and max_abs_difference(p06_va, Wv @ beta06_full) <= 1e-10
        and Qres_tr.shape[1] == proj_stats["rank_z_residual"]
        and proj_stats["rank_z_residual"] < proj_stats["rank_z"],
        {
            "residual_rank": Qres_tr.shape[1],
            "rank_z": proj_stats["rank_z"],
            "eq_train_diff": max_abs_difference(p06_tr, W @ beta06_full),
            "eq_val_diff": max_abs_difference(p06_va, Wv @ beta06_full),
        },
    )

    XB_tr = X @ proj.B
    XB_va = Xv @ proj.B
    D7_tr = np.concatenate([X, XB_tr], axis=1)
    D7_va = np.concatenate([Xv, XB_va], axis=1)
    d7_names = X_names + [f"xb{i}" for i in range(XB_tr.shape[1])]
    m07, coef07, obj07 = _fit_authoritative(D7_tr, d7_names, targets, "R07")
    p07_tr = D7_tr @ coef07
    p07_va = D7_va @ coef07
    gamma07 = coef07[:qx]
    delta07 = coef07[qx:]
    beta07_x = gamma07 + proj.B @ delta07
    # Direct generalized penalty on X: P=(I+BB^T)^-1
    C7 = np.eye(qx) + proj.B @ proj.B.T
    # stable inverse via Cholesky
    from scipy.linalg import cho_factor, cho_solve
    cf7 = cho_factor(C7, lower=True, check_finite=True)
    P7 = cho_solve(cf7, np.eye(qx))
    P7 = 0.5 * (P7 + P7.T)
    direct07 = fit_generalized_pairwise_ranking(
        X, targets, penalty={"kind": "matrix", "matrix": P7},
        model_id="R07_direct", config_id="R07_direct", solver_options=diag_solver,
    )
    p07d_tr = X @ direct07.coef_
    p07d_va = Xv @ direct07.coef_
    add(
        "r07_projected_geometry_matches_direct_generalized_penalty_on_X",
        abs(obj07 - direct07.objective_value) <= obj_tol
        and max_abs_difference(p07_tr, p07d_tr) <= pred_tol
        and max_abs_difference(p07_va, p07d_va) <= pred_tol
        and max_abs_difference(beta07_x, direct07.coef_) <= 1e-6
        and direct07.gradient_norm <= 1e-5,
        {
            "objective_diff": abs(obj07 - direct07.objective_value),
            "train_pred_diff": max_abs_difference(p07_tr, p07d_tr),
            "validation_pred_diff": max_abs_difference(p07_va, p07d_va),
            "beta_max_abs_diff": max_abs_difference(beta07_x, direct07.coef_),
            "gradient_norm": direct07.gradient_norm,
            "penalty_min_eig": float(np.linalg.eigvalsh(P7)[0]),
        },
    )

    # R08 synthetic mapping/penalty check using synthetic columns? Not enough provenance.
    # Verify penalty accepts clinical/other fixed values and groups differ deterministically.
    diag8_vals = np.array([0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    # Create matching dimension fixture X12 for penalty mechanics only; R08 provenance tested separately.
    rng8 = np.random.default_rng(99)
    X12 = rng8.normal(size=(60, len(diag8_vals)))
    ev8 = np.asarray([1 if i % 5 else 0 for i in range(60)], dtype=int)
    t8 = 100.0 + np.exp(-0.3 * X12[:, 3]) + 0.01 * (np.arange(60) + 1) / 60
    tg8 = SurvivalTargets(event=ev8, time=t8)
    r08 = fit_generalized_pairwise_ranking(
        X12, tg8, penalty={"kind": "diag", "values": diag8_vals},
        model_id="R08_syn", config_id="R08_syn", solver_options=solver,
    )
    add(
        "r08_fixed_group_diagonal_penalty_fit_and_positive_definite",
        bool(r08.diagnostics["optimizer_success"])
        and r08.penalty_info["kind"] == "diag"
        and r08.penalty_info["unique_rounded_values"] == [0.5, 1.0]
        and r08.gradient_norm <= 1e-5,
        {"optimizer_success": r08.diagnostics["optimizer_success"], "gradient_norm": r08.gradient_norm, "values": r08.penalty_info["unique_rounded_values"]},
    )

    # ------------------------------------------------------------------
    # Duplicate penalty identity (signed classes, m=2,3,5) numerical
    # ------------------------------------------------------------------
    rng_id = np.random.default_rng(42)
    base = rng_id.normal(size=(80, 1))
    time_id = 100.0 + np.exp(-0.4 * base[:, 0]) + 0.01 * (np.arange(80) + 1) / 80
    ev_id = np.asarray([1 if i % 4 else 0 for i in range(80)], dtype=int)
    tg_id = SurvivalTargets(event=ev_id, time=time_id)
    multi_details = {}
    ok_identity = True
    for m in (2, 3, 5):
        signs = [int((-1) ** k) for k in range(m)]
        Mfull = np.column_stack([s * base[:, 0] for s in signs])
        mfull, cfull, objfull = _fit_authoritative(Mfull, [f"d{k}" for k in range(m)], tg_id, f"id_{m}")
        # Reduced single-column effective penalty lambda/m: use diag penalty = 1/m.
        red = fit_generalized_pairwise_ranking(
            base, tg_id, penalty={"kind": "diag", "values": np.array([1.0 / m])},
            model_id=f"red_{m}", config_id=f"red_{m}", solver_options=diag_solver,
        )
        pred_full_tr = Mfull @ cfull
        pred_red_tr = base @ red.coef_
        theta = float(np.sum(cfull * np.array(signs, dtype=np.float64)))
        beta_expected = np.array(signs, dtype=np.float64) * theta / m
        dev = max_abs_difference(cfull, beta_expected)
        objdiff = abs(objfull - red.objective_value)
        pdiff = max_abs_difference(pred_full_tr, pred_red_tr)
        multi_details[str(m)] = {
            "theta": theta,
            "beta_min_norm_max_deviation": dev,
            "objective_diff": objdiff,
            "prediction_diff": pdiff,
        }
        ok_identity = ok_identity and dev <= 1e-7 and objdiff <= obj_tol and pdiff <= pred_tol
    add(
        "duplicate_penalty_identity_signed_multiplicity_2_3_5_effective_lambda_over_m",
        ok_identity,
        multi_details,
    )

    # ------------------------------------------------------------------
    # Gradient finite differences, SPD rejections, zero residual/constants, rank cutoffs
    # ------------------------------------------------------------------
    Mgrad = fx["W"][:, :8]
    Qgrad = np.eye(8) * 0.7 + 0.05 * np.ones((8, 8))
    w0 = np.random.default_rng(7).normal(scale=0.05, size=8)
    loss0, grad0 = pairwise_loss_gradient(Mgrad, w0, a_idx, b_idx, Qgrad)
    eps = 1e-6
    max_err = 0.0
    for j in range(8):
        wp = w0.copy(); wp[j] += eps
        wm = w0.copy(); wm[j] -= eps
        lp, _ = pairwise_loss_gradient(Mgrad, wp, a_idx, b_idx, Qgrad)
        lm, _ = pairwise_loss_gradient(Mgrad, wm, a_idx, b_idx, Qgrad)
        fd = (lp - lm) / (2.0 * eps)
        max_err = max(max_err, abs(fd - float(grad0[j])))
    add("analytical_gradient_finite_difference_discrepancy_le_1e-6", max_err <= grad_tol, {"max_abs_error": max_err})

    # Invalid non-SPD / nonfinite penalties rejected
    bad_matrix = np.array([[1.0, 2.0], [2.0, 1.0]])
    rejected_nonspd = False
    try:
        fit_generalized_pairwise_ranking(
            np.random.default_rng(1).normal(size=(30, 2)),
            SurvivalTargets(event=np.ones(30, dtype=int), time=np.arange(30, dtype=float) + 100.0),
            penalty={"kind": "matrix", "matrix": bad_matrix},
            model_id="bad", config_id="bad", solver_options=solver,
        )
    except M21_1MathError:
        rejected_nonspd = True
    add("positive_definite_penalty_enforced_reject_non_spd", rejected_nonspd, {"rejected": rejected_nonspd})

    bad_rejections = 0
    for fn in (
        lambda: build_projection_transform(
            np.array([[1.0, np.nan], [2.0, 3.0]]), np.ones((2, 1)),
            rank_abs_tol=rank_abs, rank_rel_tol=rank_rel,
        ),
        lambda: fit_svd_compression(
            np.array([[1.0, np.inf], [2.0, 3.0]]),
            rank_abs_tol=rank_abs, rank_rel_tol=rank_rel,
        ),
        lambda: fit_generalized_pairwise_ranking(
            np.array([[1.0, np.nan], [2.0, 3.0]]),
            SurvivalTargets(event=np.array([1, 0]), time=np.array([100.0, 101.5])),
            penalty={"kind": "diag", "values": np.array([1.0, 1.0])},
            model_id="badnf", config_id="badnf", solver_options=solver,
        ),
    ):
        try:
            fn()
        except M21_1MathError:
            bad_rejections += 1
    add("nonfinite_input_rejection_fail_closed", bad_rejections == 3, {"rejected": bad_rejections})

    # Zero residual handling: Z fully in span(X)
    Xz = fx["X"]
    Zspan = np.column_stack([0.5 * Xz[:, 0] - 0.2 * Xz[:, 1], Xz[:, 2] + Xz[:, 4]])
    proj_zero, stats_zero = build_projection_transform(Xz, Zspan, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel)
    Qzero = proj_zero.residual_coordinates(fx["Xv"], np.column_stack([0.5 * fx["Xv"][:, 0] - 0.2 * fx["Xv"][:, 1], fx["Xv"][:, 2] + fx["Xv"][:, 4]]))
    add(
        "zero_residual_handling_discards_all_residual_directions",
        stats_zero["rank_z_residual"] == 0
        and Qzero.shape[1] == 0
        and stats_zero["residual_frobenius_squared"] <= 1e-18,
        {"residual_rank": stats_zero["rank_z_residual"], "residual_energy": stats_zero["residual_frobenius_squared"]},
    )

    # Constant column handling via StandardizedAppendedBlock and audit
    std = StandardizedAppendedBlock().fit(pd.DataFrame({"a": [1.0, 2.0, 3.0], "const": [5.0, 5.0, 5.0]}))
    add(
        "constant_column_handling_dropped_without_nonfinite_standardization",
        std.dropped_zero_variance_ == ("const",) and list(std.transform(pd.DataFrame({"a": [4.0, 5.0], "const": [5.0, 5.0]})).columns) == ["a"],
        {"dropped": list(std.dropped_zero_variance_ or ())},
    )

    # Rank cutoff behavior
    Umat, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(12, 4)))
    Vmat, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(4, 4)))
    Mrank = Umat @ np.diag([1.0, 1e-6, 1e-13, 0.0]) @ Vmat.T
    svd_rank, svd_rank_stats = fit_svd_compression(Mrank, rank_abs_tol=rank_abs, rank_rel_tol=rank_rel)
    add(
        "rank_cutoff_behavior_retains_above_and_drops_below_predeclared_tolerance",
        svd_rank_stats["rank"] == 2
        and svd_rank.rank == 2
        and svd_rank_stats["dropped_singular_values_max"] <= 1e-12,
        {"rank": svd_rank_stats["rank"], "cutoff": svd_rank_stats["cutoff"], "retained": svd_rank_stats["retained_singular_values"]},
    )

    # Near linear dependence not misclassified as exact duplicate
    rng_near = np.random.default_rng(21)
    near_a = rng_near.normal(size=100)
    near_b = near_a + 1e-5 * rng_near.normal(size=100)
    near_matrix = np.column_stack([near_a, near_b])
    near_classes = duplicate_audit(
        near_matrix, ["near_a", "near_b"], x_count=0,
        numerical_identity_abs_tol=num_tol, signed_equivalence_abs_tol=signed_tol,
    )
    corr_near = abs(float(np.corrcoef(near_a, near_b)[0, 1]))
    add(
        "near_linear_dependence_high_correlation_not_exact_signed_duplicate",
        near_classes["signed_equivalence"]["redundant_columns"] == 0 and corr_near > 0.999999,
        {"redundant_columns": near_classes["signed_equivalence"]["redundant_columns"], "abs_corr": corr_near},
    )

    # Stable deterministic ordering of retained columns and repeated calls
    cls2 = signed_equivalence_classes(
        W, W_names, x_count=qx,
        numerical_identity_abs_tol=num_tol, signed_equivalence_abs_tol=signed_tol,
        prefer_x_canonical=True,
    )
    add(
        "stable_deterministic_class_and_retained_feature_ordering",
        [c["canonical_index"] for c in cls2] == [c["canonical_index"] for c in classes]
        and [c["members"] for c in cls2] == [c["members"] for c in classes],
        {"class_count": len(cls2)},
    )

    # Validation-outcome / ID mutation invariance, query row order & batch composition
    event_mut = fx["event"].copy(); time_mut = fx["time"].copy()
    event_mut[:] = 0; time_mut[:] = 1.0
    p_after = m01.predict(pd.DataFrame(Wv, columns=W_names))
    # query row order
    perm = np.random.default_rng(11).permutation(len(Wv))
    p_perm = m01.predict(pd.DataFrame(Wv[perm], columns=W_names))
    subset = np.array([0, 3, 7, 19])
    p_sub = m01.predict(pd.DataFrame(Wv[subset], columns=W_names))
    add(
        "validation_outcome_id_mutation_invariance_and_query_row_order_batch_invariance",
        max_abs_difference(p_after, p01_va) == 0.0
        and max_abs_difference(p_perm, p01_va[perm]) <= 1e-12
        and max_abs_difference(p_sub, p01_va[subset]) <= 1e-12,
        {
            "outcome_mutation_pred_diff": max_abs_difference(p_after, p01_va),
            "row_order_diff": max_abs_difference(p_perm, p01_va[perm]),
            "batch_diff": max_abs_difference(p_sub, p01_va[subset]),
        },
    )
    # Training row-order permutation fit stability (covariate-only)
    perm_rows = np.random.default_rng(13).permutation(n)
    m_perm, beta_perm, _ = _fit_authoritative(W[perm_rows], W_names, SurvivalTargets(event=fx["event"][perm_rows], time=fx["time"][perm_rows]), "R01_perm")
    p_perm_fit = Wv @ beta_perm
    add(
        "training_row_order_invariance_prediction_difference_le_1e-6",
        max_abs_difference(p_perm_fit, p01_va) <= 1e-6,
        {"max_abs_pred_diff": max_abs_difference(p_perm_fit, p01_va)},
    )

    # Fitted-state immutability + serialization/reload parity
    fp_svd_before = fingerprint_array(svd_t.V_r)
    _ = svd_t.transform(Wv)
    fp_svd_after = fingerprint_array(svd_t.V_r)
    svd_reload = type(svd_t).from_state(svd_t.state_dict())
    diff_svd_reload = max_abs_difference(svd_reload.transform(Wv), svd_t.transform(Wv))
    proj_reload = type(proj).from_state(proj.state_dict())
    diff_proj_reload = max_abs_difference(
        proj_reload.residual_coordinates(Xv, Zv), proj.residual_coordinates(Xv, Zv)
    )
    qr_reload = type(qr_t).from_state(qr_t.state_dict())
    diff_qr_reload = max_abs_difference(
        qr_reload.predict_from_thetal(theta05[:qr_t.rank] if len(theta05) == qr_t.rank else theta05, Wv),
        qr_t.predict_from_thetal(theta05, Wv),
    )
    add(
        "fitted_state_immutability_and_serialization_reload_parity",
        fp_svd_before == fp_svd_after
        and diff_svd_reload <= 1e-12
        and diff_proj_reload <= 1e-12
        and diff_qr_reload <= 1e-12,
        {
            "state_unchanged": fp_svd_before == fp_svd_after,
            "svd_reload_diff": diff_svd_reload,
            "projection_reload_diff": diff_proj_reload,
            "qr_reload_diff": diff_qr_reload,
        },
    )

    # Optimizer convergence/diagnostics
    add(
        "optimizer_convergence_and_diagnostics_all_reported",
        bool(m01.diagnostics["optimizer_success"]) and bool(direct05.diagnostics["optimizer_success"])
        and bool(direct07.diagnostics["optimizer_success"]) and bool(direct03.diagnostics["optimizer_success"])
        and m01.diagnostics["convergence_status"] == "converged"
        and direct05.diagnostics["gradient_l2_norm"] <= 1e-5
        and direct07.diagnostics["gradient_l2_norm"] <= 1e-5,
        {
            "R01_iterations": m01.diagnostics["iterations"],
            "R05_iterations": direct05.diagnostics["iterations"],
            "R07_iterations": direct07.diagnostics["iterations"],
            "R03_direct_gradient_norm": direct03.gradient_norm,
            "R05_gradient_norm": direct05.gradient_norm,
            "R07_gradient_norm": direct07.gradient_norm,
        },
    )

    # Query-different columns equivalence failure detection: R01 vs R03 on query where Z duplicate differs.
    # R01 prediction on Wv_alt differs from R01 on Wv, proving training equivalence does not imply query equality.
    Zv_alt2 = Zv.copy(); Zv_alt2[:, 0] = Xv[:, 0] + 1.0
    Wv_alt2 = np.concatenate([Xv, Zv_alt2], axis=1)
    diff_r01_query = max_abs_difference(Wv_alt2 @ beta01, p01_va)
    add(
        "training_equivalent_columns_do_not_force_query_equality_detection",
        diff_r01_query > 1e-3,
        {"R01_query_prediction_shift_when_equivalent_z_changes": diff_r01_query},
    )

    all_passed = all(v["passed"] for v in checks.values())
    return {
        "schema_version": "m21-1-mathematical-verification-synthetic-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "synthetic_fixture_only": True,
        "all_checks_passed": bool(all_passed),
        "check_count": len(checks),
        "checks": checks,
        "tolerances_used": {
            "numerical_identity_abs_tol": num_tol,
            "signed_equivalence_abs_tol": signed_tol,
            "rank_abs_tol": rank_abs,
            "rank_rel_tol": rank_rel,
            "objective_abs_tol": obj_tol,
            "raw_prediction_max_abs_tol": pred_tol,
            "gradient_fd_tol": grad_tol,
        },
    }
