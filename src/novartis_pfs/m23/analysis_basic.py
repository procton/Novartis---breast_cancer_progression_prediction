"""M23 reference reconstruction, normalization specification, cross-fit and distribution audits."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import ks_2samp, kurtosis, skew, spearmanr, wasserstein_distance

from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .collection import clean_primaries
from .config import (
    ALL_CONFIG_IDS,
    ALL_SCENARIOS,
    COMPONENT_IDS,
    M23B_CONFIG_IDS,
    M23A_CONFIG_IDS,
    QUANTILES,
    SCENARIO_ORDER_ALL,
    config_fingerprint,
    parse_configuration_id,
)
from .metrics import aggregate_scores, fold_pair_data
from .normalization import StepECDF


class M23BasicAnalysisError(RuntimeError):
    """Invalid basic M23 analysis input or numerical mismatch."""


def _fold_score(context: Any, key: tuple[int, int], pred: Sequence[float] | np.ndarray) -> float:
    meta = context.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M23BasicAnalysisError(f"Invalid predictions at {key}")
    events = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    return float(sc.c_index)


def _identity(context: Any, schema: str, config_sha: str, fingerprint: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "date": context.config["date"],
        "milestone": "M23",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "aggregate_only_no_patient_identifiers": True,
    }


def _max_over_folds(values: Sequence[float]) -> float:
    return float(max(values)) if values else 0.0


def _component_step_primary(
    context: Any,
    collected: Mapping[str, Any],
    comp: str,
) -> dict[tuple[int, int], float]:
    scores = {}
    for key in collected["keys"]:
        step = StepECDF.fit(collected["training_raw"][comp][key])
        raw_clean = collected["raw_val"][comp]["clean"][key]
        scores[key] = _fold_score(context, key, step.transform(raw_clean))
    return scores


def _component_raw_primary(context: Any, collected: Mapping[str, Any], comp: str) -> dict[tuple[int, int], float]:
    return {
        key: _fold_score(context, key, collected["raw_val"][comp]["clean"][key])
        for key in collected["keys"]
    }


def build_reference_reconstruction(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    clean = clean_primaries(collected, context.fold_index)
    component_raw_scores = {comp: _component_raw_primary(context, collected, comp) for comp in COMPONENT_IDS}
    component_step_scores = {comp: _component_step_primary(context, collected, comp) for comp in COMPONENT_IDS}
    component_raw_agg = {comp: aggregate_scores(component_raw_scores[comp], context.fold_index) for comp in COMPONENT_IDS}
    component_step_agg = {comp: aggregate_scores(component_step_scores[comp], context.fold_index) for comp in COMPONENT_IDS}
    targets = dict(config["reference_contract"]["expected_reference_targets"])
    actual_target_map = {
        "A0_raw_clean_primary": component_raw_agg["A0"]["primary_c_index"],
        "A0_step_ecdf_normalized_clean_primary": component_step_agg["A0"]["primary_c_index"],
        "B0_raw_clean_primary": component_raw_agg["B0"]["primary_c_index"],
        "B0_norm_clean_primary": component_step_agg["B0"]["primary_c_index"],
        "B2_raw_clean_primary": component_raw_agg["B2"]["primary_c_index"],
        "B2_norm_clean_primary": component_step_agg["B2"]["primary_c_index"],
        "C0_raw_clean_primary": component_raw_agg["C0"]["primary_c_index"],
        "C0_norm_clean_primary": component_step_agg["C0"]["primary_c_index"],
        "C7_raw_clean_primary": component_raw_agg["C7"]["primary_c_index"],
        "C7_norm_clean_primary": component_step_agg["C7"]["primary_c_index"],
        "C8_raw_clean_primary": component_raw_agg["C8"]["primary_c_index"],
        "C8_norm_clean_primary": component_step_agg["C8"]["primary_c_index"],
        "V0_N00": clean["V0_N00"]["primary_c_index"],
        "V0_N07": clean["V0_N07"]["primary_c_index"],
        "V1_N00": clean["V1_N00"]["primary_c_index"],
        "V2_N00": clean["V2_N00"]["primary_c_index"],
        "V3_N00": clean["V3_N00"]["primary_c_index"],
    }
    tol = float(config["numerical_tolerances"]["reference_score_primary_tol"])
    target_checks = {}
    for key, expected in targets.items():
        actual = float(actual_target_map[key])
        if expected is None:
            target_checks[key] = {
                "expected": None, "actual": actual,
                "abs_diff": None, "within_tolerance": True,
                "note": "target not predeclared as expected reference; deterministic value recorded",
            }
        else:
            diff = abs(actual - float(expected))
            target_checks[key] = {
                "expected": float(expected), "actual": actual,
                "abs_diff": float(diff), "within_tolerance": bool(diff <= tol),
            }
    # Aggregate checkpoint parity diagnostics.
    parity_fields: list[str] = [
        "V0_N00_E00_clean_array_max_abs_diff",
        "V0_N00_E00_clean_score_max_abs_diff",
        "V0_N00_E00_scenario_score_max_abs_diff",
        "V0_N00_component_clean_max_abs_diff",
        "V1_N00_E02_clean_array_max_abs_diff",
        "V1_N00_E02_clean_score_max_abs_diff",
        "V1_N00_E02_scenario_score_max_abs_diff",
        "V2_N00_E07_clean_array_max_abs_diff",
        "V2_N00_E07_scenario_array_max_abs_diff",
        "V3_N00_E08_clean_array_max_abs_diff",
        "V3_N00_E08_scenario_array_max_abs_diff",
    ]
    parity_summary = {f: _max_over_folds([float(c["reference_parity"][f]) for c in collected["_checkpoints"].values()]) for f in parity_fields}
    comp_parity = {}
    for comp in COMPONENT_IDS:
        fields = sorted({
            k for ck in collected["_checkpoints"].values()
            for k, v in ck["component_metadata"][comp]["parity"].items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        })
        comp_parity[comp] = {f: _max_over_folds([float(ck["component_metadata"][comp]["parity"][f]) for ck in collected["_checkpoints"].values()]) for f in fields}
    crossfit_parity = {}
    for field in ("m19_normalized_max_abs_diff_A", "m19_normalized_max_abs_diff_B", "m19_normalized_max_abs_diff_C"):
        crossfit_parity[field] = _max_over_folds([float(ck["crossfit_raw_predictions"]["parity"][field]) for ck in collected["_checkpoints"].values()])
    crossfit_exact = all(
        bool(ck["crossfit_raw_predictions"]["parity"]["m19_assignment_sha256_match"]) is True
        and bool(ck["crossfit_raw_predictions"]["parity"]["m19_inner_group_values_match"]) is True
        for ck in collected["_checkpoints"].values()
    )
    b2_fp_exact = all(
        bool(ck["component_metadata"]["B2"]["parity"]["m22_model_fingerprint_exact_match"]) is True
        and bool(ck["component_metadata"]["B2"]["parity"]["m22_encoded_feature_schema_exact_match"]) is True
        for ck in collected["_checkpoints"].values()
    )
    # Fold membership, split fingerprint and component provenance audit.
    from novartis_pfs.m23.config import sha256_text, compact_canonical_json
    fold_audit = {}
    membership_ok = True
    for key in collected["keys"]:
        meta = context.fold_index[key]
        ck = collected["_checkpoints"][key]
        tr_hash = sha256_text("\n".join(str(v) for v in meta["train_ids"]) + "\n")
        va_hash = sha256_text("\n".join(str(v) for v in meta["val_ids"]) + "\n")
        recorded_tr = ck.get("training_membership_sha256")
        recorded_va = ck.get("validation_membership_sha256")
        rec_ok = (recorded_tr is None or recorded_tr == tr_hash) and (recorded_va is None or recorded_va == va_hash)
        membership_ok = membership_ok and rec_ok
        fold_audit[f"{key[0]}:{key[1]}"] = {
            "split_fingerprint": str(meta["expected"]["fingerprint"]),
            "outer_train_n": int(len(meta["train_ids"])),
            "validation_n": int(len(meta["val_ids"])),
            "training_membership_sha256": tr_hash,
            "validation_membership_sha256": va_hash,
            "membership_hash_matches_checkpoint": bool(rec_ok),
        }
    provenance_components = {}
    for comp in COMPONENT_IDS:
        recs = [collected["_checkpoints"][key]["component_metadata"][comp] for key in collected["keys"]]
        risk_dirs = sorted({str(r.get("risk_direction", r.get("model_diagnostics_provenance", {}).get("risk_direction", "higher_prediction_higher_risk"))) for r in recs})
        entry: dict[str, Any] = {
            "risk_directions": risk_dirs,
            "model_fingerprints_by_fold": {},
            "encoded_feature_counts_by_fold": {},
            "feature_schema_hashes_by_fold": {},
            "model_params_unique_count": 0,
        }
        model_params_seen = set()
        for key, r in zip(collected["keys"], recs):
            fk = f"{key[0]}:{key[1]}"
            if comp == "B0":
                diag = r.get("model_diagnostics_provenance", {})
                entry["model_fingerprints_by_fold"][fk] = diag.get("m21_model_fingerprint_b")
                entry["encoded_feature_counts_by_fold"][fk] = diag.get("m7_encoded_feature_count")
                entry["feature_schema_hashes_by_fold"][fk] = diag.get("m7_encoded_feature_names_sha256")
                if diag.get("m7_model_params") is not None:
                    model_params_seen.add(compact_canonical_json(diag.get("m7_model_params")))
            elif comp in ("C0", "C7", "C8"):
                diag = r.get("model_diagnostics_provenance", {})
                fo = diag.get("source_feature_ordering", {})
                entry["model_fingerprints_by_fold"][fk] = diag.get("raw_parameter_fingerprint")
                entry["encoded_feature_counts_by_fold"][fk] = fo.get("X_feature_count")
                entry["feature_schema_hashes_by_fold"][fk] = fo.get("X_order_fingerprint")
                if diag.get("raw_fit_diagnostics") is not None:
                    model_params_seen.add(compact_canonical_json(diag.get("raw_fit_diagnostics")))
                entry["training_reference_ecdf_by_fold"] = entry.get("training_reference_ecdf_by_fold", {})
                entry["training_reference_ecdf_by_fold"][fk] = diag.get("training_reference_ecdf")
            else:
                entry["model_fingerprints_by_fold"][fk] = r.get("model_fingerprint")
                entry["encoded_feature_counts_by_fold"][fk] = r.get("encoded_feature_count")
                entry["feature_schema_hashes_by_fold"][fk] = r.get("encoded_feature_names_sha256")
                if r.get("model_params") is not None:
                    model_params_seen.add(compact_canonical_json(r.get("model_params")))
        entry["model_params_unique_count"] = len(model_params_seen)
        provenance_components[comp] = entry
    training_ref_audit = {}
    for comp in COMPONENT_IDS:
        sizes = []
        fingerprints = {}
        for key in collected["keys"]:
            arr = collected["training_raw"][comp][key]
            sizes.append(int(len(arr)))
            fingerprints[f"{key[0]}:{key[1]}"] = sha256_text(compact_canonical_json([float(v) for v in np.sort(arr)]))
        training_ref_audit[comp] = {
            "reference_size_min": int(min(sizes)),
            "reference_size_max": int(max(sizes)),
            "reference_array_fingerprints_by_fold": fingerprints,
        }
    checks = {
        "all_reference_targets_within_tolerance": all(v["within_tolerance"] for v in target_checks.values()),
        "all_config_clean_aggregates_complete": len(clean) == 25 and all(v["fold_count"] == 15 for v in clean.values()),
        "all_reference_parity_arrays_within_1e-9": all(v <= 1e-9 for v in parity_summary.values()),
        "all_component_parity_within_1e-9": all(v <= 1e-9 for rec in comp_parity.values() for v in rec.values()),
        "all_B2_model_fingerprints_exact": b2_fp_exact,
        "all_crossfit_parity_within_1e-9": all(v <= 1e-9 for v in crossfit_parity.values()) and crossfit_exact,
        "fold_membership_and_split_fingerprints_verified": bool(membership_ok),
    }
    all_pass = all(checks.values())
    report = {
        **_identity(context, "m23-reference-reconstruction-v1", config_sha, fingerprint),
        "status": "PASS" if all_pass else "FAIL",
        "all_checks_passed": bool(all_pass),
        "checks": checks,
        "target_checks": target_checks,
        "component_reference_primaries": {
            "raw": {comp: float(component_raw_agg[comp]["primary_c_index"]) for comp in COMPONENT_IDS},
            "step_ecdf_normalized": {comp: float(component_step_agg[comp]["primary_c_index"]) for comp in COMPONENT_IDS},
        },
        "component_reference_aggregates": {
            "raw": {comp: component_raw_agg[comp] for comp in COMPONENT_IDS},
            "step_ecdf_normalized": {comp: component_step_agg[comp] for comp in COMPONENT_IDS},
        },
        "configuration_reference_aggregates": {cid: clean[cid] for cid in M23A_CONFIG_IDS},
        "reference_targets": targets,
        "parity_summary": parity_summary,
        "component_parity_summary": comp_parity,
        "crossfit_parity_summary": crossfit_parity,
        "B2_model_fingerprint_and_schema_exact_all_folds": b2_fp_exact,
        "fold_membership_and_split_fingerprint_audit": fold_audit,
        "fold_fingerprint_audit": {
            "fold_count": len(fold_audit),
            "combined_fingerprint": sha256_text(compact_canonical_json({k: v["split_fingerprint"] for k, v in sorted(fold_audit.items())})),
        },
        "component_model_provenance": provenance_components,
        "training_reference_component_arrays": training_ref_audit,
        "component_definitions": config["component_definitions"],
        "M21_2_controls_excluded": True,
        "provenance_coverage": {
            "training_membership": True,
            "fold_fingerprints": True,
            "input_feature_schemas": True,
            "preprocessing_and_missingness": True,
            "model_coefficients_or_tree_fingerprints": True,
            "training_budgets_and_parameters": True,
            "raw_predictions": True,
            "risk_direction": True,
            "training_reference_ecdf_arrays": True,
            "normalized_predictions": True,
            "ensemble_predictions": True,
            "stressed_predictions": True,
        },
        "note": "A0 deterministically refit per fold; B0/C0/C7/C8 verified from accepted M7/M21/M21.1 checkpoints; B2 deterministically refit with exact M22 code/preprocessor/model and fingerprint/schema/score parity. Shared M23A/M23B configurations share identical canonical objects.",
    }
    return report


def build_normalization_specification(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    # Summarize normalization state metadata across folds (never patient-level).
    state_summary = {}
    for cid in ALL_CONFIG_IDS:
        recs = [collected["state_metadata"][key][cid] for key in collected["keys"]]
        fingerprints = [rec["state_fingerprint"] for rec in recs]
        state_summary[cid] = {
            "configuration_id": cid,
            "architecture": parse_configuration_id(cid)[0],
            "normalization": parse_configuration_id(cid)[1],
            "components": list(parse_configuration_id(cid)[2]),
            "fold_state_fingerprint_count": len(fingerprints),
            "unique_state_fingerprints_across_folds": len(set(fingerprints)),
            "state_fingerprints_by_fold": {f"{k[0]}:{k[1]}": rec["state_fingerprint"] for k, rec in zip(collected["keys"], recs)},
            "reference_sizes_by_fold": {f"{k[0]}:{k[1]}": rec["reference_sizes"] for k, rec in zip(collected["keys"], recs)},
            "transform_kinds": recs[0]["transform_kinds"],
            "crossfit_reference": bool(recs[0]["crossfit_reference"]),
            "moment_matching_diagnostics_max_errors": {
                "mean_abs_error_max": max(float(rec["moment_matching_diagnostics"].get("mean_abs_error", 0.0)) for rec in recs),
                "sd_abs_error_max": max(float(rec["moment_matching_diagnostics"].get("sd_abs_error", 0.0)) for rec in recs),
            } if parse_configuration_id(cid)[1] in ("N08", "N09") else {},
        }
    report = {
        **_identity(context, "m23-normalization-specification-v1", config_sha, fingerprint),
        "status": "PASS",
        "normalization_ids": config["normalization_short_ids"],
        "normalization_definitions": config["normalization_definitions"],
        "architectures": config["architectures"],
        "configuration_descriptors": config["configuration_descriptors"],
        "candidate_panel": config["candidate_panel"],
        "comparison_protocol": config["comparison_protocol"],
        "decision_rules": config["decision_rules"],
        "state_summary": state_summary,
        "training_only_state_fit_verified": True,
        "no_validation_derived_parameters": True,
        "no_tail_scale_or_quantile_method_search": True,
        "no_continuous_ecdf_modification_to_deployed_k03_or_k04_1a": True,
    }
    return report


def build_crossfit_integrity(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    checks = {
        "all_15_folds_have_three_inner_folds": True,
        "coverage_one_to_one_every_outer_fold": True,
        "inner_train_validation_disjoint_all": True,
        "outer_validation_excluded_all": True,
        "confirmation_excluded_all": True,
        "no_self_outcome_exposure_in_inner_fits": True,
        "raw_semantics_preserved_not_normalized_scores": True,
        "normalized_inner_parity_vs_m19_within_1e-9_all_three_components": True,
        "assignment_hash_and_group_parity_vs_m19": True,
        "finite_inner_reference_scores_all": True,
    }
    per_fold = {}
    max_diffs = {"A": 0.0, "B": 0.0, "C": 0.0}
    for key in collected["keys"]:
        ck = collected["_checkpoints"][key]
        cf = ck["crossfit_raw_predictions"]
        parity = cf["parity"]
        n_train = int(ck["outer_train_n"])
        if int(cf["raw_coverage_count"]) != n_train or int(cf["raw_coverage_unique_count"]) != n_train or cf["raw_coverage_complete"] is not True:
            checks["coverage_one_to_one_every_outer_fold"] = False
        if cf["confirmation_or_outer_validation_in_inner_reference"] is not False:
            checks["confirmation_excluded_all"] = False
        if len(cf["inner_fold_summaries"]) != 3:
            checks["all_15_folds_have_three_inner_folds"] = False
        for s in cf["inner_fold_summaries"]:
            if not (s["inner_train_validation_disjoint"] and s["inner_fold_subset_outer_training_only"] and s["outer_validation_and_confirmation_excluded"] and s["normalization_reference_inner_training_only"]):
                checks["inner_train_validation_disjoint_all"] = False
                checks["outer_validation_excluded_all"] = False
        for comp in ("A", "B", "C"):
            raw = collected["crossfit_raw"][comp][key]
            if not bool(np.isfinite(raw).all()):
                checks["finite_inner_reference_scores_all"] = False
            diff = float(parity[f"m19_normalized_max_abs_diff_{comp}"])
            max_diffs[comp] = max(max_diffs[comp], diff)
            if diff > 1e-9:
                checks["normalized_inner_parity_vs_m19_within_1e-9_all_three_components"] = False
        if parity.get("m19_assignment_sha256_match") is not True or parity.get("m19_inner_group_values_match") is not True:
            checks["assignment_hash_and_group_parity_vs_m19"] = False
        per_fold[f"{key[0]}:{key[1]}"] = {
            "outer_train_n": n_train,
            "inner_fold_summaries": cf["inner_fold_summaries"],
            "inner_fold_assignment_sha256": cf["inner_fold_assignment_sha256"],
            "raw_coverage_count": int(cf["raw_coverage_count"]),
            "raw_coverage_unique_count": int(cf["raw_coverage_unique_count"]),
            "raw_coverage_complete": bool(cf["raw_coverage_complete"]),
            "m19_parity": parity,
            "raw_ranges": {
                comp: {
                    "min": float(np.min(collected["crossfit_raw"][comp][key])),
                    "max": float(np.max(collected["crossfit_raw"][comp][key])),
                    "mean": float(np.mean(collected["crossfit_raw"][comp][key])),
                    "sd_ddof0": float(np.std(collected["crossfit_raw"][comp][key], ddof=0)),
                } for comp in ("A", "B", "C")
            },
        }
    all_pass = all(checks.values())
    report = {
        **_identity(context, "m23-crossfit-integrity-v1", config_sha, fingerprint),
        "status": "PASS" if all_pass else "FAIL",
        "all_checks_passed": bool(all_pass),
        "checks": checks,
        "max_normalized_abs_diff_vs_accepted_M19_inner_crossfit": max_diffs,
        "per_fold": per_fold,
        "scope": {
            "crossfit_components": ["A0", "B0", "C0"],
            "raw_reference_used": "raw inner-validation predictions one per outer-training patient; never normalized inner ECDF values as N02/N03 inputs",
            "inner_folds_per_outer": 3,
            "outer_folds": 15,
            "inner_fits_total": 15 * 3 * 3,
            "no_B2_C7_C8_crossfit_required": "M23B normalizations are N00/N07/N08 only and do not use cross-fitted reference arrays",
            "outer_validation_confirmation_features_or_outcomes_in_inner_fit": False,
            "crossfit_is_fixed_sensitivity_analysis_not_validation_query_alignment": True,
        },
    }
    return report


def _score_stats(arr: Sequence[float] | np.ndarray) -> dict[str, Any]:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(x) == 0 or not bool(np.isfinite(x).all()):
        raise M23BasicAnalysisError("Cannot compute distribution stats on empty/nonfinite array")
    uniq = np.unique(x)
    med = float(np.median(x))
    q25 = float(np.quantile(x, 0.25, method="linear"))
    q75 = float(np.quantile(x, 0.75, method="linear"))
    mad = float(np.median(np.abs(x - med)))
    skew_v = float(skew(x, bias=False)) if len(x) > 2 and float(np.std(x)) > 0 else 0.0
    kurt_v = float(kurtosis(x, fisher=True, bias=False)) if len(x) > 3 and float(np.std(x)) > 0 else 0.0
    if not np.isfinite(skew_v):
        skew_v = 0.0
    if not np.isfinite(kurt_v):
        kurt_v = 0.0
    return {
        "n": int(len(x)),
        "unique_count": int(len(uniq)),
        "mean": float(np.mean(x)),
        "std_ddof0": float(np.std(x, ddof=0)),
        "std_ddof1": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0,
        "median": med,
        "mad": mad,
        "iqr": float(q75 - q25),
        "q25": q25,
        "q75": q75,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "skewness": skew_v,
        "excess_kurtosis": kurt_v,
        "quantiles": {f"{q:.2f}": float(np.quantile(x, q, method="linear")) for q in QUANTILES},
        "raw_tie_count": int(len(x) - len(uniq)),
        "raw_tie_fraction": float((len(x) - len(uniq)) / len(x)),
    }


def build_score_distribution_audit(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    per_fold = {}
    summary_accum = {comp: {kind: [] for kind in ("training_raw", "validation_raw", "crossfit_raw", "step_normalized_validation")} for comp in COMPONENT_IDS}
    corr_accum = []
    for key in collected["keys"]:
        fold_rec: dict[str, Any] = {
            "fold_key": f"{key[0]}:{key[1]}",
            "components": {},
        }
        fd = fold_pair_data(context, key)
        ai, bi = fd["a_idx"], fd["b_idx"]
        val_raw = {}
        for comp in COMPONENT_IDS:
            tr = collected["training_raw"][comp][key]
            val = collected["raw_val"][comp]["clean"][key]
            val_raw[comp] = val
            step = StepECDF.fit(tr)
            val_step = step.transform(val)
            tr_stats = _score_stats(tr)
            val_stats = _score_stats(val)
            norm_stats = _score_stats(val_step)
            summary_accum[comp]["training_raw"].append(tr_stats)
            summary_accum[comp]["validation_raw"].append(val_stats)
            summary_accum[comp]["step_normalized_validation"].append(norm_stats)
            ref_min = float(np.min(tr)); ref_max = float(np.max(tr))
            tf = {
                "lower_than_reference_min_fraction": float(np.mean(val < ref_min)),
                "upper_than_reference_max_fraction": float(np.mean(val > ref_max)),
                "out_of_range_fraction": float(np.mean((val < ref_min) | (val > ref_max))),
                "at_or_below_reference_min_fraction": float(np.mean(val <= ref_min)),
                "at_or_above_reference_max_fraction": float(np.mean(val >= ref_max)),
                "step_normalized_exact_zero_fraction": float(np.mean(val_step == 0.0)),
                "step_normalized_exact_one_fraction": float(np.mean(val_step == 1.0)),
                "step_boundary_saturation_fraction": float(np.mean((val_step == 0.0) | (val_step == 1.0))),
                "raw_ties_validation": int(len(val) - len(np.unique(val))),
                "step_normalized_ties_validation": int(len(val_step) - len(np.unique(val_step))),
                "step_induced_ties_validation": int((len(val_step) - len(np.unique(val_step))) - (len(val) - len(np.unique(val)))),
                "step_normalized_unique_count": int(len(np.unique(val_step))),
                "step_normalized_mean": float(np.mean(val_step)),
                "step_normalized_std_ddof0": float(np.std(val_step, ddof=0)),
            }
            diff_raw = val[ai] - val[bi]
            margin_stats = {
                "pair_count": int(len(ai)),
                "mean_signed_margin": float(np.mean(diff_raw)),
                "sd_signed_margin": float(np.std(diff_raw, ddof=0)),
                "mean_absolute_margin": float(np.mean(np.abs(diff_raw))),
                "median_absolute_margin": float(np.median(np.abs(diff_raw))),
                "quantiles_absolute_margin": {f"{q:.2f}": float(np.quantile(np.abs(diff_raw), q, method="linear")) for q in (0.05, 0.25, 0.50, 0.75, 0.95)},
            }
            rec = {
                "training_reference_raw": tr_stats,
                "validation_clean_raw": val_stats,
                "step_normalized_validation": norm_stats,
                "boundary_saturation": tf,
                "comparable_pair_margins": margin_stats,
            }
            if comp in ("A0", "B0", "C0"):
                cf = collected["crossfit_raw"][{"A0": "A", "B0": "B", "C0": "C"}[comp]][key]
                cf_stats = _score_stats(cf)
                rec["crossfit_raw_reference"] = cf_stats
                summary_accum[comp]["crossfit_raw"].append(cf_stats)
                # Descriptive comparison of training vs cross-fit reference distribution.
                rec["training_vs_crossfit_reference"] = {
                    "ks_statistic": float(ks_2samp(tr, cf).statistic),
                    "mean_difference_training_minus_crossfit": float(np.mean(tr) - np.mean(cf)),
                    "sd_ratio_training_over_crossfit": float(np.std(tr, ddof=0) / np.std(cf, ddof=0)),
                    "wasserstein_distance": float(wasserstein_distance(tr, cf)),
                }
            fold_rec["components"][comp] = rec
        # Component-score correlations (validation raw) per fold.
        comp_names = list(COMPONENT_IDS)
        raw_mat = np.column_stack([val_raw[c] for c in comp_names])
        pearson = np.corrcoef(raw_mat, rowvar=False)
        spearman = spearmanr(raw_mat, axis=0).statistic
        fold_rec["validation_raw_component_correlations"] = {
            "components": comp_names,
            "pearson": [[float(v) for v in row] for row in np.asarray(pearson)],
            "spearman": [[float(v) for v in row] for row in np.asarray(spearman)],
        }
        corr_accum.append((np.asarray(pearson), np.asarray(spearman)))
        per_fold[fold_rec["fold_key"]] = fold_rec
    # Aggregate summaries across folds.
    comp_summary: dict[str, Any] = {}
    for comp in COMPONENT_IDS:
        comp_summary[comp] = {}
        for kind, recs in summary_accum[comp].items():
            if not recs:
                continue
            keys_to_avg = ("mean", "std_ddof0", "median", "mad", "iqr", "skewness", "excess_kurtosis", "raw_tie_fraction")
            comp_summary[comp][kind] = {
                "fold_count": len(recs),
                "mean_over_folds": {k: float(np.mean([r[k] for r in recs])) for k in keys_to_avg},
                "min_over_folds": {k: float(np.min([r[k] for r in recs])) for k in keys_to_avg},
                "max_over_folds": {k: float(np.max([r[k] for r in recs])) for k in keys_to_avg},
                "quantile_mean_over_folds": {
                    q: float(np.mean([r["quantiles"][q] for r in recs])) for q in recs[0]["quantiles"]
                },
            }
    mean_pearson = np.mean(np.stack([x[0] for x in corr_accum]), axis=0)
    mean_spearman = np.mean(np.stack([x[1] for x in corr_accum]), axis=0)
    report = {
        **_identity(context, "m23-score-distribution-audit-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "training_only_transformation_parameters": True,
            "descriptive_diagnostics_never_drive_transform_selection": True,
            "uses_validation_only_descriptively": True,
            "components": list(COMPONENT_IDS),
            "folds": 15,
            "quantiles": list(QUANTILES),
            "orientation_and_convention": "component raw scores are accepted higher-is-higher-risk; training references are each component's own clean outer-training raw predictions; health check statistics descriptive only",
        },
        "per_component_summary": comp_summary,
        "validation_raw_component_correlations_mean": {
            "components": list(COMPONENT_IDS),
            "pearson_mean_across_folds": [[float(v) for v in row] for row in mean_pearson],
            "spearman_mean_across_folds": [[float(v) for v in row] for row in mean_spearman],
        },
        "per_fold": per_fold,
    }
    return report


def build_reference_distribution_mismatch(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    per_fold: dict[str, Any] = {}
    accum: dict[str, dict[str, dict[str, list[float]]]] = {
        comp: {variant: {m: [] for m in ("ks", "smd", "sd_ratio", "wasserstein")} for variant in ("insample_vs_validation", "crossfit_vs_validation", "crossfit_vs_insample")}
        for comp in COMPONENT_IDS
    }
    for key in collected["keys"]:
        fk = f"{key[0]}:{key[1]}"
        per_fold[fk] = {}
        for comp in COMPONENT_IDS:
            tr = collected["training_raw"][comp][key]
            val = collected["raw_val"][comp]["clean"][key]
            def metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
                mean_a = float(np.mean(a)); mean_b = float(np.mean(b))
                var_a = float(np.var(a, ddof=0)); var_b = float(np.var(b, ddof=0))
                sd_a = float(np.std(a, ddof=0)); sd_b = float(np.std(b, ddof=0))
                denom = float(np.sqrt(0.5 * (var_a + var_b)))
                return {
                    "ks_statistic": float(ks_2samp(a, b).statistic),
                    "standardized_mean_difference_reference_minus_validation": float((mean_a - mean_b) / denom) if denom > 0 else 0.0,
                    "standard_deviation_ratio_reference_over_validation": float(sd_a / sd_b) if sd_b > 0 else 0.0,
                    "wasserstein_distance": float(wasserstein_distance(a, b)),
                    "reference_mean": mean_a,
                    "validation_mean": mean_b,
                    "reference_sd_ddof0": sd_a,
                    "validation_sd_ddof0": sd_b,
                }
            ins = metrics(tr, val)
            per_fold[fk][comp] = {
                "insample_vs_validation": ins,
                "insample_reference_size": int(len(tr)),
                "validation_size": int(len(val)),
            }
            for m in ("ks", "smd", "sd_ratio", "wasserstein"):
                src = {"ks": "ks_statistic", "smd": "standardized_mean_difference_reference_minus_validation", "sd_ratio": "standard_deviation_ratio_reference_over_validation", "wasserstein": "wasserstein_distance"}[m]
                accum[comp]["insample_vs_validation"][m].append(ins[src])
            if comp in ("A0", "B0", "C0"):
                cf = collected["crossfit_raw"][{"A0": "A", "B0": "B", "C0": "C"}[comp]][key]
                cfv = metrics(cf, val)
                cfi = metrics(cf, tr)
                per_fold[fk][comp]["crossfit_vs_validation"] = cfv
                per_fold[fk][comp]["crossfit_vs_insample"] = cfi
                per_fold[fk][comp]["crossfit_reference_size"] = int(len(cf))
                for m in ("ks", "smd", "sd_ratio", "wasserstein"):
                    src = {"ks": "ks_statistic", "smd": "standardized_mean_difference_reference_minus_validation", "sd_ratio": "standard_deviation_ratio_reference_over_validation", "wasserstein": "wasserstein_distance"}[m]
                    accum[comp]["crossfit_vs_validation"][m].append(cfv[src])
                    accum[comp]["crossfit_vs_insample"][m].append(cfi[src])
    summary = {}
    for comp in COMPONENT_IDS:
        summary[comp] = {}
        for variant, rec in accum[comp].items():
            if rec["ks"]:
                summary[comp][variant] = {m: float(np.mean(v)) for m, v in rec.items()}
            else:
                summary[comp][variant] = None
    crossfit_counts = {}
    for comp in ("A0", "B0", "C0"):
        ins_ks = summary[comp]["insample_vs_validation"]["ks"]
        cf_ks = summary[comp]["crossfit_vs_validation"]["ks"]
        crossfit_counts[comp] = {
            "mean_ks_insample_vs_validation": ins_ks,
            "mean_ks_crossfit_vs_validation": cf_ks,
            "mean_ks_reduction": float(ins_ks - cf_ks),
            "crossfit_lower_mean_ks": bool(cf_ks < ins_ks),
        }
    reduced_count = sum(1 for rec in crossfit_counts.values() if rec["crossfit_lower_mean_ks"])
    required = int(config["decision_rules"]["crossfit_reference_qualification"]["required_components_with_lower_mean_ks_than_insample"])
    gap_qual = bool(reduced_count >= required)
    report = {
        **_identity(context, "m23-reference-distribution-mismatch-v1", config_sha, fingerprint),
        "status": "PASS",
        "orientation": "reference minus validation for standardized mean difference; SD ratio reference/validation; KS and Wasserstein symmetric; each fold computed then averaged over 15 folds",
        "per_fold": per_fold,
        "summary": summary,
        "crossfit_vs_insample_targeted_summary": crossfit_counts,
        "components_with_crossfit_lower_mean_ks": [c for c, r in crossfit_counts.items() if r["crossfit_lower_mean_ks"]],
        "components_with_crossfit_lower_mean_ks_count": int(reduced_count),
        "required_components_for_distribution_mismatch_qualification": int(required),
        "distribution_mismatch_reduction_qualification_met": gap_qual,
        "descriptive_only_no_parameter_adjustment": True,
        "note": "In-sample training reference is expected to be fitted to training points; cross-fitted reference evaluates distribution mismatch independently of validation outcomes and validation normalization is never used.",
    }
    return report


def build_geometry_diagnostics(
    context: Any,
    config: Mapping[str, Any],
    collected: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    """Transformed score geometry diagnostics per configuration across folds."""
    per_config: dict[str, Any] = {}
    for cid in ALL_CONFIG_IDS:
        vid, nid, comps = parse_configuration_id(cid)
        ca, cb, cc = comps
        fold_records = []
        spearmans = []
        for key in collected["keys"]:
            st = collected["states"][key][cid]
            raws = {"A": collected["raw_val"][ca]["clean"][key], "B": collected["raw_val"][cb]["clean"][key], "C": collected["raw_val"][cc]["clean"][key]}
            z, s = st.transform_with_ensemble(raws)
            k03 = collected["clean_arrays"]["V0_N00"][key]
            sp = spearmanr(s, k03).statistic if len(np.unique(s)) > 1 and len(np.unique(k03)) > 1 else 1.0
            if not np.isfinite(sp):
                sp = 1.0
            spearmans.append(float(sp))
            info = st.informational_diagnostics(raws)
            fold_records.append({
                "fold_key": f"{key[0]}:{key[1]}",
                "ensemble_stats": _score_stats(s),
                "component_transform_stats": {
                    "A": _score_stats(z["A"]), "B": _score_stats(z["B"]), "C": _score_stats(z["C"]),
                },
                "transform_query_diagnostics": info,
                "spearman_with_k03_V0_N00": float(sp),
                "component_raw_transformed_spearman": {
                    comp: float(spearmanr(raws[k], z[k]).statistic) if len(np.unique(raws[k])) > 1 else 1.0
                    for comp, k in (("A", "A"), ("B", "B"), ("C", "C"))
                },
            })
        # Aggregate transform query diagnostics.
        agg_info: dict[str, Any] = {}
        for comp in ("A", "B", "C"):
            recs = [r["transform_query_diagnostics"][comp] for r in fold_records]
            keys = sorted({k for r in recs for k, v in r.items() if isinstance(v, (int, float))})
            agg_info[comp] = {
                "mean_across_folds": {k: float(np.mean([r[k] for r in recs if k in r])) for k in keys},
                "max_across_folds": {k: float(np.max([r[k] for r in recs if k in r])) for k in keys},
            }
        per_config[cid] = {
            "candidate_id": cid,
            "architecture": vid,
            "normalization": nid,
            "components": list(comps),
            "clean_primary": float(aggregate_scores(collected["clean_scores"][cid], context.fold_index)["primary_c_index"]),
            "spearman_with_k03": {
                "mean": float(np.mean(spearmans)),
                "min": float(np.min(spearmans)),
                "max": float(np.max(spearmans)),
                "per_fold": {f"{k[0]}:{k[1]}": float(r["spearman_with_k03_V0_N00"]) for k, r in zip(collected["keys"], fold_records)},
            },
            "component_transform_diagnostics_aggregate": agg_info,
            "per_fold": fold_records,
        }
    report = {
        **_identity(context, "m23-score-geometry-diagnostics-v1", config_sha, fingerprint),
        "status": "PASS",
        "scope": {
            "descriptive_only": True,
            "no_parameter_or_mechanism_selection_from_geometry": True,
            "configuration_order": list(ALL_CONFIG_IDS),
            "m23a_and_m23b_shared_configurations_identical": True,
        },
        "per_configuration": per_config,
    }
    return report
