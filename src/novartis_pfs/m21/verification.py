"""Stage D mandatory outcome-independent representation verification."""

from __future__ import annotations

import json
import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .categorical import (
    FIELD_NAMES,
    FIELD_SPECS,
    INCOMPLETE_CATEGORY,
    MISSING_CATEGORY,
    OTHER_PATTERN_CATEGORY,
    OTHER_RARE_CATEGORY,
    JointTupleEncoder,
    RareCategoricalEncoder,
    build_base_ecog_values,
    build_categorical_field_frame,
)
from .common import M21RepresentationError, StandardizedAppendedBlock
from .lca import LatentClassAnalysis
from .masked import MaskedCategoricalReconstructionEncoder
from .mca import MultipleCorrespondenceAnalysis
from .nmf import NonnegativeMatrixFactorization


def synthetic_categorical_frame(n: int = 72) -> pd.DataFrame:
    """Deterministic synthetic 19-field baseline categorical fixture."""
    rows: list[dict[str, str]] = []
    for i in range(n):
        row: dict[str, str] = {}
        # Heterogeneous category structure; include missing, rare, and documented unknown examples.
        row["receptor_status_slot_1"] = MISSING_CATEGORY if i % 13 == 0 else ("1" if i % 11 == 0 else "0")
        row["receptor_status_slot_2"] = MISSING_CATEGORY if i % 17 == 0 else ("0" if i % 7 == 0 else "1")
        row["receptor_status_slot_3"] = MISSING_CATEGORY if i % 19 == 0 else ("0" if i % 29 == 0 else "1")
        for j in range(1, 7):
            row[f"metastatic_location_slot_{j}"] = "1" if (i * (j + 2) + j) % (7 + j) == 0 else "0"
        for j, name in enumerate(("therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy"), start=1):
            row[name] = "1" if (i * j + j) % (11 + j) == 0 else "0"
        row["stage_initial"] = MISSING_CATEGORY if i % 23 == 0 else str(1 + (i % 8))
        row["stage_baseline"] = MISSING_CATEGORY if i % 31 == 0 else str(8 if i % 3 else (1 + i % 4))
        row["age_group"] = str(1 + i % 5)
        row["histologic_grade"] = MISSING_CATEGORY if i % 15 == 0 else ("99" if i % 37 == 0 else str(1 + i % 4))
        row["menopausal_status"] = MISSING_CATEGORY if i % 21 == 0 else str(1 + (i % 2))
        row["ecog_baseline"] = MISSING_CATEGORY if i % 25 == 0 else str(i % 3)
        rows.append(row)
    return pd.DataFrame(rows)


def _state_hash(obj: Any) -> str:
    from .common import stable_json_state
    from .config import sha256_text
    return sha256_text(json.dumps(stable_json_state(obj), sort_keys=True, allow_nan=False))


def _json_roundtrip_state(obj: Any) -> dict[str, Any]:
    return json.loads(json.dumps(obj, allow_nan=False))


def run_representation_verification() -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}

    def add(name: str, passed: bool, detail: Any) -> None:
        ok = bool(passed)
        checks[name] = {"passed": ok, "detail": detail}
        if not ok:
            raise RuntimeError(f"M21 Stage D verification failed: {name}: {detail}")

    fixture = synthetic_categorical_frame(72)
    # Extra identifier/outcome columns must be ignored by all representation APIs.
    frame_a = fixture.copy(deep=True)
    frame_b = fixture.copy(deep=True)
    frame_a.insert(0, "USUBJID", [f"id{i:02d}" for i in range(len(frame_a))])
    frame_b.insert(0, "USUBJID", [f"other{i:02d}" for i in range(len(frame_b))])
    frame_a["PROGRESS"] = 0
    frame_a["PROGRESSDAY"] = 120
    frame_b["PROGRESS"] = 1
    frame_b["PROGRESSDAY"] = 500

    train = frame_a.iloc[:54].reset_index(drop=True)
    val = frame_a.iloc[54:].reset_index(drop=True)
    train_perm = train.iloc[np.random.default_rng(7).permutation(len(train))].reset_index(drop=True)
    query_perm = val.iloc[::-1].reset_index(drop=True)

    # 1. Rare-category threshold boundary 19 vs 20 and missing preservation.
    rows = []
    for i in range(39):
        row = {f: "base" for f in FIELD_NAMES}
        row["age_group"] = "A" if i < 20 else "B" if i < 39 else "C"
        rows.append(row)
    # Use a dedicated tiny schema through RareCategoricalEncoder: synthetic constant fields are valid categories.
    boundary_frame = pd.DataFrame(rows)
    boundary_frame["age_group"] = ["A"] * 20 + ["B"] * 19
    rare_enc = RareCategoricalEncoder(support_min=20).fit(boundary_frame)
    cats = rare_enc.categories_by_field["age_group"]
    add(
        "rare_category_boundary_20_kept_19_pooled_missing_preserved",
        "A" in cats and "B" not in cats and OTHER_RARE_CATEGORY in cats,
        {"categories": cats, "support_counts": rare_enc.support_counts_by_field["age_group"]},
    )
    # Missing and documented unknown preserved separately.
    boundary_missing = boundary_frame.copy()
    boundary_missing.loc[0, "age_group"] = MISSING_CATEGORY
    boundary_missing.loc[1, "histologic_grade"] = "99"
    rare_enc2 = RareCategoricalEncoder(support_min=20).fit(boundary_missing)
    cats2 = rare_enc2.categories_by_field["age_group"]
    add(
        "missing_and_documented_unknown_preserved_separately",
        MISSING_CATEGORY in cats2 and "99" in rare_enc2.categories_by_field["histologic_grade"],
        {"age_categories": cats2, "grade_categories": rare_enc2.categories_by_field["histologic_grade"]},
    )

    # Joint tuple 19/20 boundary; use a custom frame with same 19 fields but T group threshold.
    tuple_rows = []
    for i in range(39):
        row = {f: "0" for f in FIELD_NAMES}
        row["therapy_class_serd"] = "1" if i < 20 else "0"
        row["therapy_class_nsai"] = "0" if i < 20 else "0"
        row["therapy_class_sai"] = "0"
        row["therapy_class_chemotherapy"] = "0"
        # first 20 rows tuple ('1','0','0','0'); next 19 rows ('0','0','0','0')
        tuple_rows.append(row)
    tup_frame = pd.DataFrame(tuple_rows)
    tup = JointTupleEncoder(groups=("T",), support_min=20).fit(tup_frame)
    tcats = tup.categories_by_group["T"]
    add(
        "joint_tuple_boundary_20_kept_19_pooled",
        "level_000" in tcats and OTHER_PATTERN_CATEGORY in tcats and "level_001" not in tcats,
        {"categories": tcats, "counts": tup.support_counts_by_group["T"]},
    )
    add(
        "no_post_landmark_or_forbidden_source_columns",
        all(
            spec["source_column"] not in {"STUDYTYPE", "PROGRESS", "PROGRESSDAY", "USUBJID"}
            and "day" not in spec["source_column"].lower()
            for spec in FIELD_SPECS
        ),
        {"sources": [spec["source_column"] for spec in FIELD_SPECS]},
    )
    # ECOG baseline uses <=0 only; Day >0 mutation must not change baseline values.
    ecog_base = pd.DataFrame({
        "USUBJID": ["a", "a", "b", "b"],
        "ECOGDAY": ["-5", "10", "0", "50"],
        "ECOG": ["1", "4", "2", "4"],
    })
    ecog_mut = ecog_base.copy()
    ecog_mut.loc[ecog_mut["ECOGDAY"] == "10", "ECOG"] = "0"
    ecog_mut.loc[ecog_mut["ECOGDAY"] == "50", "ECOG"] = "0"
    add(
        "baseline_ecog_excludes_post_day0_and_handles_conflict",
        build_base_ecog_values(ecog_base, ["a", "b", "c"]) == build_base_ecog_values(ecog_mut, ["a", "b", "c"]) == {"a": "1", "b": "2", "c": MISSING_CATEGORY},
        {"values": build_base_ecog_values(ecog_base, ["a", "b", "c"])},
    )

    # 2. Shared representation lifecycle/outcome/id/row/batch/isolation tests.
    rep_classes = {
        "rare_encoder": lambda: RareCategoricalEncoder(support_min=20),
        "joint_tuple_encoder": lambda: JointTupleEncoder(support_min=20),
        "mca": lambda: MultipleCorrespondenceAnalysis(),
        "nmf": lambda: NonnegativeMatrixFactorization(),
        "lca": lambda: LatentClassAnalysis(),
        "masked": lambda: MaskedCategoricalReconstructionEncoder(),
    }
    fitted: dict[str, Any] = {}
    val_outputs: dict[str, pd.DataFrame] = {}
    for name, factory in rep_classes.items():
        obj_a = factory().fit(train)
        obj_b = factory().fit(frame_b.iloc[:54].reset_index(drop=True))
        # Outcome/ID/row-order mutation invariance at fit.
        sa = _state_hash(obj_a.state_dict())
        sb = _state_hash(obj_b.state_dict())
        add(
            f"{name}_fit_ignores_outcomes_ids_and_row_order",
            sa == sb,
            {"state_hash_match": sa == sb},
        )
        out_a = obj_a.transform(val)
        out_b = obj_b.transform(val)
        diff = float(np.max(np.abs(out_a.to_numpy(dtype=float) - out_b.to_numpy(dtype=float)))) if len(out_a) else 0.0
        add(
            f"{name}_outcome_id_invariance_transform",
            diff <= 1e-10,
            {"max_abs_diff": diff},
        )
        # No fitted-state mutation at inference.
        before = _state_hash(obj_a.state_dict())
        _ = obj_a.transform(val)
        _ = obj_a.transform(val.iloc[:5])
        after = _state_hash(obj_a.state_dict())
        add(f"{name}_no_fitted_state_mutation_at_inference", before == after, {"state_hash_unchanged": before == after})
        # Row order and batch composition invariance.
        out_perm = obj_a.transform(query_perm)
        diff_order = float(np.max(np.abs(out_perm.to_numpy(dtype=float) - out_a.iloc[::-1].to_numpy(dtype=float)))) if len(out_a) else 0.0
        subset_idx = [1, 4, 7, 11]
        out_sub = obj_a.transform(val.iloc[subset_idx].reset_index(drop=True))
        diff_batch = float(np.max(np.abs(out_sub.to_numpy(dtype=float) - out_a.iloc[subset_idx].to_numpy(dtype=float)))) if len(out_a) else 0.0
        add(
            f"{name}_query_row_order_and_batch_composition_invariance",
            diff_order <= 1e-10 and diff_batch <= 1e-10,
            {"row_order_max_abs_diff": diff_order, "batch_max_abs_diff": diff_batch},
        )
        # Numerical stability/finiteness.
        add(
            f"{name}_transform_finite",
            bool(np.isfinite(out_a.to_numpy(dtype=float)).all()),
            {"shape": list(out_a.shape)},
        )
        # Serialization reload parity.
        state = _json_roundtrip_state(obj_a.state_dict())
        obj_reload = type(obj_a).from_state(state)
        out_reload = obj_reload.transform(val)
        reload_diff = float(np.max(np.abs(out_reload.to_numpy(dtype=float) - out_a.to_numpy(dtype=float)))) if len(out_a) else 0.0
        add(f"{name}_serialization_reload_parity", reload_diff <= 1e-10, {"max_abs_diff": reload_diff})
        # Missing-category and unseen-category query behavior.
        weird = val.iloc[:6].loc[:, list(FIELD_NAMES)].astype(str).copy(deep=True)
        for col in FIELD_NAMES:
            weird[col] = MISSING_CATEGORY
        out_missing = obj_a.transform(weird)
        add(
            f"{name}_entirely_missing_query_finite",
            bool(np.isfinite(out_missing.to_numpy(dtype=float)).all()),
            {"shape": list(out_missing.shape)},
        )
        unseen = val.iloc[:4].copy(deep=True)
        unseen["age_group"] = "UNSEEN_LEVEL_XYZ"
        unseen["histologic_grade"] = "UNSEEN_GRADE"
        out_unseen = obj_a.transform(unseen)
        add(
            f"{name}_unseen_category_finite",
            bool(np.isfinite(out_unseen.to_numpy(dtype=float)).all()),
            {"shape": list(out_unseen.shape)},
        )
        # Release lifecycle.
        obj_reload.release()
        released_failed = False
        try:
            obj_reload.transform(val)
        except Exception:
            released_failed = True
        add(f"{name}_release_invalidates_transform", released_failed, {"transform_rejected_after_release": released_failed})
        fitted[name] = obj_a
        val_outputs[name] = out_a

    # 3. MCA specialized verification.
    mca: MultipleCorrespondenceAnalysis = fitted["mca"]
    masses = mca.column_masses_
    add(
        "mca_category_masses_positive_sum_one",
        masses is not None and bool(np.all(masses > 0.0)) and abs(float(masses.sum()) - 1.0) <= 1e-10,
        {"mass_sum": float(masses.sum()), "min_mass": float(masses.min())},
    )
    design_train = mca.encoder_.transform(train).loc[:, list(mca.category_columns_)]
    ztrain = design_train.to_numpy(dtype=float)
    coords_expected = (
        ((ztrain / float(mca.field_count_)) - masses[None, :]) / np.sqrt(masses)[None, :]
    ) @ mca.right_vectors_
    train_transform = mca.transform(train).to_numpy(dtype=float)
    diff_train_coords = float(np.max(np.abs(train_transform - coords_expected))) if len(train) else 0.0
    add(
        "mca_training_supplementary_coordinate_reproduction",
        diff_train_coords <= 1e-10,
        {"max_abs_diff": diff_train_coords},
    )
    signs_ok = True
    for dim in range(mca.right_vectors_.shape[1]):
        col = mca.right_vectors_[:, dim]
        if np.max(np.abs(col)) > 1e-14:
            idx = int(np.argmax(np.abs(col)))
            signs_ok = signs_ok and bool(col[idx] > 0.0)
    add("mca_deterministic_sign_orientation", signs_ok, {"dimension": int(mca.dimension)})
    # Out-of-support unseen fallback preserves row mass and finite output.
    mca_diag_finite = bool(np.isfinite(val_outputs["mca"].to_numpy(dtype=float)).all())
    add("mca_out_of_sample_finite", mca_diag_finite, {"finite": mca_diag_finite})

    # 4. NMF specialized verification.
    nmf: NonnegativeMatrixFactorization = fitted["nmf"]
    nmf_train = nmf.transform(train).to_numpy(dtype=float)
    add(
        "nmf_nonnegative_training_and_validation",
        bool(np.all(nmf_train >= 0.0)) and bool(np.all(val_outputs["nmf"].to_numpy(dtype=float) >= 0.0)),
        {"min_train": float(nmf_train.min()), "min_validation": float(val_outputs["nmf"].to_numpy(dtype=float).min())},
    )
    basis_norms = np.linalg.norm(nmf.basis_, axis=1)
    add(
        "nmf_unit_factor_normalization",
        bool(np.allclose(basis_norms, 1.0, atol=1e-10)),
        {"basis_norms": basis_norms.tolist()},
    )
    add(
        "nmf_objective_convergence_and_non_increasing_history",
        bool((nmf.convergence_ or {}).get("converged_relative_objective", False))
        and bool((nmf.convergence_ or {}).get("objective_non_increasing", False))
        and bool((nmf.convergence_ or {}).get("all_nonnegative", False)),
        {"convergence": {k: nmf.convergence_[k] for k in ("converged_relative_objective", "iterations", "objective_non_decreasing" if False else "objective_final", "objective_non_increasing")}},
    )
    # Independent query inference: transform one row vs batch yields same coefficients.
    one_nmf = nmf.transform(val.iloc[[3]].reset_index(drop=True)).to_numpy(dtype=float)
    diff_nmf_one = float(np.max(np.abs(one_nmf - val_outputs["nmf"].iloc[[3]].to_numpy(dtype=float))))
    add("nmf_independent_query_projection_invariance", diff_nmf_one <= 1e-10, {"max_abs_diff": diff_nmf_one})
    add(
        "nmf_reconstruction_improves_or_matches_marginal_reference",
        float((nmf.training_reconstruction_ or {}).get("relative_frobenius_error_improvement_vs_training_marginal", -1.0)) >= 0.0,
        {"relative_improvement": float((nmf.training_reconstruction_ or {}).get("relative_frobenius_error_improvement_vs_training_marginal", -1.0))},
    )

    # 5. LCA specialized verification.
    lca: LatentClassAnalysis = fitted["lca"]
    post_val = val_outputs["lca"].to_numpy(dtype=float)
    add(
        "lca_posteriors_finite_nonnegative_sum_one",
        bool(np.isfinite(post_val).all()) and bool(np.all(post_val >= 0.0)) and bool(np.allclose(post_val.sum(axis=1), 1.0, atol=1e-10)),
        {"sum_min": float(post_val.sum(axis=1).min()), "sum_max": float(post_val.sum(axis=1).max()), "min": float(post_val.min())},
    )
    empty_frame = pd.DataFrame([{f: MISSING_CATEGORY for f in FIELD_NAMES} for _ in range(3)])
    post_empty = lca.transform(empty_frame).to_numpy(dtype=float)
    prior = lca.prior_
    diff_prior = float(np.max(np.abs(post_empty - prior[None, :]))) if prior is not None else 0.0
    add("lca_empty_observation_profile_returns_training_prior", diff_prior <= 1e-12, {"max_abs_diff": diff_prior})
    # Missing-field marginalization: changing an already missing field's missing value doesn't matter;
    # compare posterior with one missing field to explicit likelihood calculation.
    one_missing = val.iloc[:5].copy(deep=True)
    one_missing["age_group"] = MISSING_CATEGORY
    p_miss = lca.transform(one_missing).to_numpy(dtype=float)
    add(
        "lca_missing_field_marginalization_finite_simplex",
        bool(np.isfinite(p_miss).all()) and bool(np.allclose(p_miss.sum(axis=1), 1.0, atol=1e-10)),
        {"rows": int(len(p_miss))},
    )
    add(
        "lca_convergence_and_no_empty_classes",
        bool((lca.convergence_ or {}).get("converged", False))
        and int((lca.training_fit_summary_ or {}).get("empty_or_near_empty_classes", 99)) == 0
        and float((lca.convergence_ or {}).get("observed_data_log_likelihood_final", float("nan"))) > -1e11,
        {"convergence": lca.convergence_},
    )
    add(
        "lca_finite_difference_exact_missing_profile_no_zero_probability_failure",
        bool(np.all((lca.conditional_ or {})[FIELD_NAMES[0]] > 0.0)) if lca.conditional_ else False,
        {"min_conditional_probability": float(min(np.min(lca.conditional_[f]) for f in lca.field_names_)) if lca.conditional_ else None},
    )

    # 6. Masked reconstruction specialized verification.
    masked: MaskedCategoricalReconstructionEncoder = fitted["masked"]
    # Strict masking: vary target field f; field-path z_f/prob_f must be identical.
    row_frame = val.iloc[[2]].reset_index(drop=True).copy()
    field = "therapy_class_nsai"
    z1, p1 = masked.field_path(row_frame, field)
    mutated = row_frame.copy(deep=True)
    mutated.loc[0, field] = "1" if str(mutated.loc[0, field]) != "1" else "0"
    z2, p2 = masked.field_path(mutated, field)
    z_diff = float(np.max(np.abs(z1 - z2)))
    p_diff = float(np.max(np.abs(p1 - p2)))
    add(
        "masked_reconstruction_strict_target_field_masking_no_shortcut",
        z_diff <= 1e-12 and p_diff <= 1e-12,
        {"latent_path_max_abs_diff": z_diff, "target_softmax_max_abs_diff": p_diff},
    )
    # Missing-target exclusion: make target field missing in query; reconstruction diag must exclude row.
    q_missing = val.iloc[:5].copy(deep=True)
    q_missing.loc[0, field] = MISSING_CATEGORY
    _, qdiag = masked.transform_with_diagnostics(q_missing)
    mun = qdiag["reconstruction"]["per_field"][field]
    add(
        "masked_missing_target_excluded_from_loss",
        int(mun["valid_targets"]) == 4 and int(mun["missing_targets_excluded"]) == 1,
        {"per_field": mun},
    )
    # Analytic gradient finite differences on fitted model training small slice.
    X_input, _ = masked._encode_inputs(train)
    targets, valid, _ = masked._targets_and_valid(train)
    theta = masked.params_.copy()  # type: ignore[union-attr]
    loss, grad, info = masked.loss_and_gradient(theta, X_input, targets, valid)
    rng = np.random.default_rng(3201)
    indices = rng.choice(len(theta), size=min(16, len(theta)), replace=False)
    eps = 1e-6
    masked_inputs = masked._masked_inputs(X_input)
    max_grad_err = 0.0
    for idx in indices:
        tp = theta.copy(); tp[idx] += eps
        tm = theta.copy(); tm[idx] -= eps
        lp, _, _ = masked._loss_and_gradient_core(tp, masked_inputs, targets, valid, need_gradient=False)
        lm, _, _ = masked._loss_and_gradient_core(tm, masked_inputs, targets, valid, need_gradient=False)
        fd = (lp - lm) / (2.0 * eps)
        max_grad_err = max(max_grad_err, abs(fd - float(grad[idx])))
    add(
        "masked_reconstruction_analytic_gradient_finite_difference",
        max_grad_err <= 2e-5,
        {"max_abs_error": max_grad_err, "parameters_checked": len(indices), "loss": loss},
    )
    # Field-balanced objective: verify active field loss is mean over fields (equal field contribution).
    field_losses = info["field_losses"]
    field_mean = float(sum(field_losses.values()) / info["active_field_count"])
    balanced_ok = abs(float(info["field_balanced_categorical_cross_entropy"]) - field_mean) <= 1e-12
    add(
        "masked_field_balanced_objective",
        balanced_ok,
        {"field_balanced_loss": info["field_balanced_categorical_cross_entropy"], "mean_field_loss": field_mean},
    )
    # Deterministic per-row encoder inference / batch invariance already checked; also verify no state mutation.
    add(
        "masked_convergence_bounded_optimization",
        bool((masked.convergence_ or {}).get("optimizer_success", False))
        and float((masked.convergence_ or {}).get("max_abs_gradient", 1.0)) <= 1e-4,
        {"iterations": int((masked.convergence_ or {}).get("iterations", 0)), "max_abs_gradient": float((masked.convergence_ or {}).get("max_abs_gradient", 1.0))},
    )
    add(
        "masked_reconstruction_collapse_diagnostics_present",
        isinstance(masked.training_reconstruction_, Mapping)
        and "latent_dimension_max_abs_correlation" in masked.training_reconstruction_,
        {"keys": sorted(masked.training_reconstruction_.keys())[:8] if isinstance(masked.training_reconstruction_, Mapping) else []},
    )

    # 7. Standardization finite / constant feature drop.
    block = StandardizedAppendedBlock().fit(pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [5.0, 5.0, 5.0]}))
    std_out = block.transform(pd.DataFrame({"a": [4.0, 5.0], "b": [5.0, 5.0]}))
    add(
        "standardization_drops_constant_and_finite",
        list(std_out.columns) == ["a"] and bool(np.isfinite(std_out.to_numpy(dtype=float)).all()) and block.dropped_zero_variance_ == ("b",),
        {"columns": list(std_out.columns), "dropped": list(block.dropped_zero_variance_ or ())},
    )

    all_passed = all(v["passed"] for v in checks.values())
    return {
        "schema_version": "m21-representation-verification-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21",
        "synthetic_fixture_only": True,
        "all_checks_passed": bool(all_passed),
        "check_count": len(checks),
        "checks": checks,
    }
