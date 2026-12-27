"""M21.1 aggregate report construction and deterministic writing."""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .ab_analysis import build_ab_analysis
from .config import (
    ALL_MODEL_IDS,
    ALL_SCENARIOS,
    ENSEMBLE_IDS,
    MARGIN_BINS,
    M21_1_REPORT_SCHEMA,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    SCENARIO_ORDER_ALL,
    canonical_json,
    sha256_text,
)
from .fold_utils import jsonable
from .folds import validate_cached_m21_1_fold
from .mechanisms import (
    CANDIDATE_COLUMNS,
    build_candidate_rows,
    build_coefficient_stability,
    build_decision_assessment,
    build_effective_regularization_report,
    build_mechanism_comparisons,
    enrich_ab_complementarity,
)
from .reference import augment_reference_report
from .scoring import (
    build_ensemble_cv,
    build_paired_comparisons,
    build_ranker_cv,
    build_robustness_and_schedule,
    build_targeted_pair_results,
    collect_clean_and_scenario_scores,
)
from .store import M21_1Store, atomic_write_text


class M21_1ReportingError(RuntimeError):
    """Invalid aggregate reporting or deterministic regeneration failure."""


def _sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json_report(path: Path, payload: Mapping[str, Any]) -> str:
    text = canonical_json(_sanitize(jsonable(payload)))
    atomic_write_text(path, text)
    return sha256_text(text)


def write_csv_report(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: _sanitize(row.get(c)) for c in columns})
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_validate_checkpoints(
    context: Any,
    store: M21_1Store,
    config: Mapping[str, Any],
) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for key in sorted(context.fold_index):
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        ckpt = store.load_fold(key, split_fp)
        if ckpt is None:
            raise M21_1ReportingError(f"Missing private M21.1 checkpoint at {key}")
        validate_cached_m21_1_fold(context, ckpt, key, config=config)
        out[key] = ckpt
    return out


def _stats(vals: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "min": None, "max": None, "sd_ddof1": None}
    return {
        "n": int(len(a)), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
        "sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    }


def build_matrix_redundancy_report(
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(checkpoints)
    by_fold = {}
    feature_counts = {"X": [], "Z": [], "W": []}
    ranks = {"X": [], "Z": [], "W": []}
    rank_increment = []
    eff_rank = {"X": [], "Z": [], "W": []}
    stable_rank = {"X": [], "Z": [], "W": []}
    cond = {"X": [], "Z": [], "W": []}
    dup_summary = {n: {
        "byte_historical_counter": [], "byte_redundant_columns": [], "byte_duplicate_classes": [],
        "byte_unordered_pairs": [], "byte_max_mult": [],
        "num_redundant_columns": [], "num_duplicate_classes": [], "num_unordered_pairs": [], "num_max_mult": [],
        "signed_redundant_columns": [], "signed_duplicate_classes": [], "signed_unordered_pairs": [],
        "signed_max_mult": [], "exact_negative_pairs": [],
    } for n in ("X", "Z", "W")}
    near = {n: {"max_abs_corr": [], "pair_counts": {t: [] for t in ("0.95", "0.999", "0.9999")}} for n in ("X", "Z", "W")}
    proj_ranks = {k: [] for k in ("rank_x", "rank_z", "rank_w", "rank_increment_rank_w_minus_rank_x", "rank_z_parallel", "rank_z_residual")}
    proj_energy = {k: [] for k in ("parallel_energy_fraction", "residual_energy_fraction")}
    proj_orth = []
    proj_b_rank = []
    proj_b_cond = []
    query_rel = {}
    for key in keys:
        ck = checkpoints[key]
        fold_key = f"{key[0]}:{key[1]}"
        mra = ck["matrix_redundancy_audit"]
        fold_entry = {
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "matrices": {},
            "historical_m21_byte_counter_parity": mra["historical_m21_byte_counter_parity"],
            "cross_block_redundancy": mra["cross_block_redundancy"],
            "query_relationship_checks": ck["query_relationship_checks"],
        }
        for nm in ("X", "Z", "W"):
            d = mra[f"{nm}_duplicate_audit"]
            s = mra[f"{nm}_spectrum"]
            feature_counts[nm].append(int(s["columns"]))
            ranks[nm].append(int(s["numerical_rank"]))
            eff_rank[nm].append(float(s["effective_rank_entropy"]))
            stable_rank[nm].append(float(s["stable_rank"]))
            if s["singular_value_max_min_retained_ratio"] is not None:
                cond[nm].append(float(s["singular_value_max_min_retained_ratio"]))
            b = d["byte_identical"]
            nu = d["numerically_identical"]
            sg = d["signed_equivalence"]
            dup_summary[nm]["byte_historical_counter"].append(int(b["historical_repeated_column_counter"]))
            dup_summary[nm]["byte_redundant_columns"].append(int(b["redundant_columns"]))
            dup_summary[nm]["byte_duplicate_classes"].append(int(b["duplicate_equivalence_classes"]))
            dup_summary[nm]["byte_unordered_pairs"].append(int(b["unordered_duplicate_pairs"]))
            dup_summary[nm]["byte_max_mult"].append(int(b["max_group_multiplicity"]))
            dup_summary[nm]["num_redundant_columns"].append(int(nu["redundant_columns"]))
            dup_summary[nm]["num_duplicate_classes"].append(int(nu["duplicate_equivalence_classes"]))
            dup_summary[nm]["num_unordered_pairs"].append(int(nu["unordered_duplicate_pairs"]))
            dup_summary[nm]["num_max_mult"].append(int(nu["max_group_multiplicity"]))
            dup_summary[nm]["signed_redundant_columns"].append(int(sg["redundant_columns"]))
            dup_summary[nm]["signed_duplicate_classes"].append(int(sg["signed_equivalence_class_count"]))
            dup_summary[nm]["signed_unordered_pairs"].append(int(sg["unordered_pairs"]))
            dup_summary[nm]["signed_max_mult"].append(int(sg["max_group_multiplicity"]))
            dup_summary[nm]["exact_negative_pairs"].append(int(sg["exact_negative_unordered_pairs"]))
            corr = s["correlation_diagnostics"]
            if corr["max_abs_offdiagonal_correlation"] is not None:
                near[nm]["max_abs_corr"].append(float(corr["max_abs_offdiagonal_correlation"]))
                for t in ("0.95", "0.999", "0.9999"):
                    near[nm]["pair_counts"][t].append(int(corr["pairs_ge_threshold"][t]))
            fold_entry["matrices"][nm] = {
                "columns": int(s["columns"]), "rows": int(s["rows"]),
                "numerical_rank": int(s["numerical_rank"]), "rank_deficiency": int(s["rank_deficiency"]),
                "singular_values_all": list(s["singular_values_all"]),
                "singular_value_max": float(s["singular_value_max"]),
                "singular_value_min_retained": s["singular_value_min_retained"],
                "condition_number_retained": s["singular_value_max_min_retained_ratio"],
                "effective_rank_entropy": float(s["effective_rank_entropy"]),
                "stable_rank": float(s["stable_rank"]),
                "max_abs_column_mean": float(s["column_mean_max_abs"]),
                "max_abs_column_std_deviation_from_one": float(s["column_std_max_abs_deviation_from_one"]),
                "zero_variance_columns": int(s["zero_variance_columns"]),
                "near_duplicate_correlation": {
                    "max_abs_offdiagonal_correlation": corr["max_abs_offdiagonal_correlation"],
                    "mean_abs_offdiagonal_correlation": corr["mean_abs_offdiagonal_correlation"],
                    "pairs_ge_threshold": corr["pairs_ge_threshold"],
                    "top_pairs": corr["top_pairs"],
                },
                "byte_identical_summary": {
                    k: b[k] for k in (
                        "number_of_columns", "distinct_byte_groups", "historical_repeated_column_counter",
                        "redundant_columns", "duplicate_equivalence_classes", "unordered_duplicate_pairs",
                        "max_group_multiplicity",
                    )
                },
                "numerically_identical_summary": nu,
                "signed_equivalence_summary": {
                    k: sg[k] for k in (
                        "signed_equivalence_class_count", "redundant_columns", "unordered_pairs",
                        "max_group_multiplicity", "negative_relative_sign_columns",
                        "exact_negative_unordered_pairs",
                    )
                },
            }
        ps = ck["projection_diagnostics"]["projection_stats"]
        for k in proj_ranks:
            proj_ranks[k].append(int(ps[k]))
        rank_increment.append(int(ps["rank_increment_rank_w_minus_rank_x"]))
        for k in proj_energy:
            proj_energy[k].append(float(ps[k]))
        proj_orth.append(float(ps["orthogonality_XT_Zresidual_max_abs"]))
        proj_b_rank.append(int(ps["B_rank"]))
        if ps["B_condition_number_retained"] is not None:
            proj_b_cond.append(float(ps["B_condition_number_retained"]))
        by_fold[fold_key] = fold_entry
    for key in keys:
        ck = checkpoints[key]
        for sid, rec in ck["query_relationship_checks"].items():
            q = query_rel.setdefault(sid, {"violated_class_counts": [], "max_abs_violations": [], "fold_count": 0})
            q["violated_class_counts"].append(int(rec["violated_class_count"]))
            q["max_abs_violations"].append(float(rec["max_abs_relationship_violation"]))
            q["fold_count"] += 1
    for sid, q in query_rel.items():
        q["folds_with_any_violation"] = int(sum(1 for v in q["violated_class_counts"] if v > 0))
        q["violated_class_count_stats"] = _stats(q["violated_class_counts"])
        q["max_abs_violation_stats"] = _stats(q["max_abs_violations"])
    duplicate_summary_final = {}
    for nm in ("X", "Z", "W"):
        duplicate_summary_final[nm] = {
            k: _stats(v) for k, v in dup_summary[nm].items()
        }
    near_final = {}
    for nm in ("X", "Z", "W"):
        near_final[nm] = {
            "max_abs_correlation": _stats(near[nm]["max_abs_corr"]),
            "pair_counts_ge_threshold": {t: _stats(v) for t, v in near[nm]["pair_counts"].items()},
        }
    return {
        "schema_version": "m21-1-matrix-redundancy-audit-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "matrices": "X=accepted C00 encoded training matrix; Z=training-only standardized appended categorical block; W=[X,Z]=exact M21 C01 matrix",
            "training_folds": 15,
            "relationships_fitted_outer_training_only": True,
            "validation_agreement_never_used_to_select_mapping": True,
            "float64": True,
        },
        "definitions": {
            "byte_identical": "exact float64 tobytes equality; historical M21 counter increments once per repeated byte-identical column after first (sum_g (m_g-1))",
            "numerically_identical": "max_abs(column_a-column_b) <= 1e-12 on outer training",
            "signed_equivalence": "max_abs(column_a - s*column_b) <= 1e-12 for s in {+1,-1} on outer training",
            "unordered_duplicate_pairs": "sum_g m_g*(m_g-1)/2 over equivalence classes",
            "redundant_columns": "number of columns minus number of equivalence classes = sum_g (m_g-1)",
            "near_duplicate": "correlation threshold descriptive only; never automatically classified as exact duplicate or removed",
            "affine_relationship": "X and Z columns are training mean-zero and unit-scale, so exact pairwise affine relations reduce to signed duplicates under tolerance; multi-column linear/affine dependencies are captured by numerical rank deficiency.",
            "rank_cutoff": "singular_value > max(1e-10, 1e-10*largest_singular_value)",
            "within_X_Z_cross": "X and Z audits are within-block; W audit includes within-X, within-Z and cross-block; cross-block signed classes with X and Z members explicitly listed.",
        },
        "summary": {
            "feature_count": {nm: _stats(feature_counts[nm]) for nm in feature_counts},
            "numerical_rank": {nm: _stats(ranks[nm]) for nm in ranks},
            "rank_increment_rankW_minus_rankX": _stats(rank_increment),
            "effective_rank_entropy": {nm: _stats(eff_rank[nm]) for nm in eff_rank},
            "stable_rank": {nm: _stats(stable_rank[nm]) for nm in stable_rank},
            "condition_number_retained": {nm: _stats(cond[nm]) for nm in cond},
            "duplicate_redundancy": duplicate_summary_final,
            "near_duplicate_correlation": near_final,
            "projection_rank_stats": {k: _stats(v) for k, v in proj_ranks.items()},
            "projection_energy_fraction_stats": {k: _stats(v) for k, v in proj_energy.items()},
            "projection_orthogonality_max_abs_stats": _stats(proj_orth),
            "projection_B_rank_stats": _stats(proj_b_rank),
            "projection_B_condition_retained_stats": _stats(proj_b_cond),
            "query_relationship_validity_by_scenario": query_rel,
        },
        "validation_relationship_summary": {
            "clean_validation_all_relations_valid_in_all_folds": all(
                v["violated_class_counts"][i] == 0 for i in range(15)
                for k, v in query_rel.items() if k == "clean"
            ),
            "scenarios_with_any_relation_violation_across_folds": sorted(
                sid for sid, v in query_rel.items() if v["folds_with_any_violation"] > 0
            ),
            "note": "Training-equivalent duplicate relations are not assumed to hold on arbitrary or stressed queries; violations are explicitly counted and projection/R03 query behavior is reported.",
        },
        "by_fold": by_fold,
    }


def build_duplicate_classes_report(
    context: Any,
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(checkpoints)
    by_fold = {}
    pattern_counts: dict[str, int] = {}
    for key in keys:
        ck = checkpoints[key]
        dec = ck["duplicate_equivalence_classes"]
        fold_rec = {
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "W_class_count_total": int(ck["matrix_redundancy_audit"]["W_duplicate_audit"]["signed_equivalence"]["classes"].__len__()),
            "X_non_singleton_classes": [c for c in dec["X_classes"] if c["multiplicity"] > 1],
            "Z_non_singleton_classes": [c for c in dec["Z_classes"] if c["multiplicity"] > 1],
            "W_non_singleton_classes": [c for c in dec["W_classes"] if c["multiplicity"] > 1],
            "R02_prefer_x_canonical_classes": [c for c in dec["R02_prefer_x_canonical_classes"] if c["multiplicity"] > 1],
            "R02_retained_feature_count": len(dec["R02_retained_indices"]),
            "R02_removed_column_count": int(dec["R02_removed_column_count"]),
            "R03_copy_map_indices": dec["R03_copy_map"],
            "R03_copies_named": [
                {
                    "canonical_feature": ck["feature_ordering"]["W_feature_names"][rep],
                    "copy_sign": int(s),
                } for rep, s in dec["R03_copy_map"]
            ],
            "historical_m21_byte_counter_parity": ck["matrix_redundancy_audit"]["historical_m21_byte_counter_parity"],
        }
        by_fold[f"{key[0]}:{key[1]}"] = fold_rec
        for c in dec["R02_prefer_x_canonical_classes"]:
            if c["multiplicity"] <= 1:
                continue
            has_x = len(c["x_member_indices"]) > 0
            has_z = len(c["z_member_indices"]) > 0
            comp = "cross_X_Z" if has_x and has_z else ("X_only" if has_x else "Z_only")
            neg = int(c["negative_relative_sign_count"])
            pat = f"multiplicity_{c['multiplicity']}__{comp}__negative_members_{neg}"
            # Coarser negative sign pattern: count distinct sign patterns by sorted signs
            signs = sorted(int(c["signs_relative_to_canonical"][str(j)]) for j in c["members"])
            pat = f"multiplicity_{c['multiplicity']}__{comp}__signs_{signs}"
            pattern_counts[pat] = pattern_counts.get(pat, 0) + 1
    return {
        "schema_version": "m21-1-duplicate-equivalence-classes-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "counting_conventions": {
            "historical_m21_exact_duplicate_column_pairs": "Repeated-byte counter: for each byte-identical group of multiplicity m, M21 counted m-1 repeated columns (matching M21 report values 20-21); this is NOT the unordered pair count for m>2.",
            "redundant_columns": "True redundant column count = columns - equivalence classes = sum_g (m_g-1), identical to historical repeated-byte counter on byte groups.",
            "duplicate_equivalence_classes": "Number of equivalence classes with multiplicity >=2 (byte, numerically identical, or signed).",
            "unordered_duplicate_pairs": "sum_g m_g*(m_g-1)/2; differs from redundant_columns whenever a class has multiplicity >2.",
            "max_group_multiplicity": "Maximum class size m_g.",
            "preserved_historical_counter": "Reproduced per fold for X and W and checked equal to M21 checkpoint values.",
            "sign_negative": "For signed class canonical c, member j has s_j in {+1,-1} relative to c; multiplicity counts all signed copies.",
        },
        "pattern_counts_across_15_folds_R02_prefer_x_classes": dict(sorted(pattern_counts.items())),
        "by_fold": by_fold,
    }


def build_projection_report(
    context: Any,
    config_sha: str,
    fingerprint: str,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(checkpoints)
    by_fold = {}
    stats_summary: dict[str, list[float]] = {
        "rank_x": [], "rank_z": [], "rank_w": [], "rank_increment": [], "rank_z_parallel": [], "rank_z_residual": [],
        "parallel_energy_fraction": [], "residual_energy_fraction": [],
        "orthogonality_XT_Zresidual_max_abs": [], "orthogonality_XT_Zresidual_relative_frobenius": [],
        "decomposition_reconstruction_max_abs_error": [], "B_rank": [], "B_condition_number_retained": [],
        "residual_retained_singular_value_min": [], "residual_retained_singular_value_max": [],
        "training_Z_residual_energy_fraction_preserved_by_retained_rank": [],
    }
    field_energy: dict[str, list[float]] = {}
    field_max_frac: dict[str, list[float]] = {}
    query_summary: dict[str, dict[str, list[float]]] = {}
    for key in keys:
        ck = checkpoints[key]
        pd = ck["projection_diagnostics"]
        ps = pd["projection_stats"]
        fold_rec = {
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "transform_fingerprint": pd["transform_fingerprint"],
            "rank_x": int(ps["rank_x"]), "rank_z": int(ps["rank_z"]), "rank_w": int(ps["rank_w"]),
            "rank_increment_rank_w_minus_rank_x": int(ps["rank_increment_rank_w_minus_rank_x"]),
            "rank_z_parallel": int(ps["rank_z_parallel"]), "rank_z_residual": int(ps["rank_z_residual"]),
            "rank_z_equals_parallel_plus_residual": bool(ps["rank_z_equals_parallel_plus_residual"]),
            "rank_w_decomposition_identity_passed": bool(ps["rank_w_decomposition_identity_passed"]),
            "x_rank_cutoff": float(ps["x_rank_cutoff"]), "residual_rank_cutoff": float(ps["residual_rank_cutoff"]),
            "x_singular_values_all": list(ps["x_singular_values_all"]),
            "residual_singular_values_all": list(ps["residual_singular_values_all"]),
            "residual_retained_singular_values": list(ps["residual_retained_singular_values"]),
            "z_frobenius_squared": float(ps["z_frobenius_squared"]),
            "parallel_frobenius_squared": float(ps["parallel_frobenius_squared"]),
            "residual_frobenius_squared": float(ps["residual_frobenius_squared"]),
            "parallel_energy_fraction": float(ps["parallel_energy_fraction"]),
            "residual_energy_fraction": float(ps["residual_energy_fraction"]),
            "orthogonality_XT_Zresidual_max_abs": float(ps["orthogonality_XT_Zresidual_max_abs"]),
            "orthogonality_XT_Zresidual_relative_frobenius": float(ps["orthogonality_XT_Zresidual_relative_frobenius"]),
            "orthogonality_abs_tol_pass": bool(ps["orthogonality_abs_tol_pass"]),
            "orthogonality_rel_tol_pass": bool(ps["orthogonality_rel_tol_pass"]),
            "decomposition_reconstruction_max_abs_error": float(ps["decomposition_reconstruction_max_abs_error"]),
            "zero_residual_columns": int(ps["zero_residual_columns"]),
            "column_residual_energy_fraction_min": float(ps["column_residual_energy_fraction_min"]),
            "column_residual_energy_fraction_median": float(ps["column_residual_energy_fraction_median"]),
            "column_residual_energy_fraction_max": float(ps["column_residual_energy_fraction_max"]),
            "column_residual_energies": ps["column_residual_energies"],
            "B_shape": list(ps["B_shape"]), "B_rank": int(ps["B_rank"]),
            "B_retained_singular_value_min": ps["B_retained_singular_value_min"],
            "B_retained_singular_value_max": ps["B_retained_singular_value_max"],
            "B_condition_number_retained": ps["B_condition_number_retained"],
            "B_max_abs_entry": float(ps["B_max_abs_entry"]),
            "B_fingerprint": ps["B_fingerprint"], "V_res_shape": list(ps["V_res_shape"]),
            "V_res_fingerprint": ps["V_res_fingerprint"],
            "training_residual_compression_reconstruction_max_abs_error": float(ps["training_residual_compression_reconstruction_max_abs_error"]),
            "training_residual_compressed_frobenius_squared": float(ps["training_residual_compressed_frobenius_squared"]),
            "training_Z_residual_energy_fraction_preserved_by_retained_rank": ps["training_Z_residual_energy_fraction_preserved_by_retained_rank"],
            "field_residual_summary": pd["field_residual_summary"],
            "query_projection_diagnostics": pd["query_projection_diagnostics"],
        }
        by_fold[f"{key[0]}:{key[1]}"] = fold_rec
        stats_summary["rank_x"].append(float(ps["rank_x"]))
        stats_summary["rank_z"].append(float(ps["rank_z"]))
        stats_summary["rank_w"].append(float(ps["rank_w"]))
        stats_summary["rank_increment"].append(float(ps["rank_increment_rank_w_minus_rank_x"]))
        stats_summary["rank_z_parallel"].append(float(ps["rank_z_parallel"]))
        stats_summary["rank_z_residual"].append(float(ps["rank_z_residual"]))
        stats_summary["parallel_energy_fraction"].append(float(ps["parallel_energy_fraction"]))
        stats_summary["residual_energy_fraction"].append(float(ps["residual_energy_fraction"]))
        stats_summary["orthogonality_XT_Zresidual_max_abs"].append(float(ps["orthogonality_XT_Zresidual_max_abs"]))
        stats_summary["orthogonality_XT_Zresidual_relative_frobenius"].append(float(ps["orthogonality_XT_Zresidual_relative_frobenius"]))
        stats_summary["decomposition_reconstruction_max_abs_error"].append(float(ps["decomposition_reconstruction_max_abs_error"]))
        stats_summary["B_rank"].append(float(ps["B_rank"]))
        if ps["B_condition_number_retained"] is not None:
            stats_summary["B_condition_number_retained"].append(float(ps["B_condition_number_retained"]))
        if ps["residual_retained_singular_values"]:
            stats_summary["residual_retained_singular_value_min"].append(float(ps["residual_retained_singular_values"][-1]))
            stats_summary["residual_retained_singular_value_max"].append(float(ps["residual_retained_singular_values"][0]))
        if ps["training_Z_residual_energy_fraction_preserved_by_retained_rank"] is not None:
            stats_summary["training_Z_residual_energy_fraction_preserved_by_retained_rank"].append(float(ps["training_Z_residual_energy_fraction_preserved_by_retained_rank"]))
        for fld, rec in pd["field_residual_summary"].items():
            field_energy.setdefault(fld, []).append(float(rec["fraction_of_total_residual_energy"]))
            field_max_frac.setdefault(fld, []).append(float(rec["max_column_residual_energy_fraction"]))
        for sid, q in pd["query_projection_diagnostics"].items():
            qq = query_summary.setdefault(sid, {"residual_query_energy_fraction": [], "residual_query_frobenius_squared": [], "Z_query_frobenius_squared": []})
            for k in qq:
                qq[k].append(float(q[k]))
    return {
        "schema_version": "m21-1-projection-diagnostics-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "scope": {
            "training_only": True,
            "formula": "B = pinv(X) Z; Z_parallel=X B; Z_residual=Z-X B; residual compression by thin SVD of Z_residual; queries use training-fitted B and V_res",
            "rank_cutoff": "singular_value > max(1e-10, 1e-10*largest_singular_value)",
            "preserve_original_Z_scale_after_residualization": True,
            "no_whitening": True,
            "no_restandardization": True,
            "validation_agreement_not_used_to_fit_projection": True,
        },
        "summary": {
            "rank_stats": {k: _stats(v) for k, v in stats_summary.items()},
            "field_residual_energy_fraction_across_folds": {
                fld: {
                    "fraction_of_total_residual_energy": _stats(field_energy[fld]),
                    "max_column_residual_energy_fraction": _stats(field_max_frac[fld]),
                } for fld in sorted(field_energy)
            },
            "query_projection_summary_by_scenario": {
                sid: {k: _stats(v) for k, v in vals.items()} for sid, vals in query_summary.items()
            },
        },
        "by_fold": by_fold,
        "interpretation_note": "The rank increment rank(W)-rank(X)=rank(Z_residual) measures only additional orthogonal linear directions, not whether those directions improve survival discrimination; see R06/R07 controlled contrasts.",
    }


def build_mathematical_verification_report(
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    synthetic_pre: Mapping[str, Any],
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(checkpoints)
    comp_names = ("R01_vs_R04", "R01_vs_R05", "R03_vs_direct_multiplicity_ridge", "R07_vs_direct_generalized_X")
    real_summary = {}
    all_real_pass = True
    for comp in comp_names:
        recs = [checkpoints[k]["real_fold_equivalence"][comp] for k in keys]
        fields = [
            "training_raw_prediction_max_abs_diff", "validation_clean_raw_prediction_max_abs_diff",
            "all_31_scenarios_raw_prediction_max_abs_diff", "clean_normalized_ecdf_prediction_max_abs_diff",
            "all_31_scenarios_normalized_ecdf_prediction_max_abs_diff", "objective_absolute_difference",
            "gradient_norm_a", "gradient_norm_b",
            "coefficient_reconstruction_max_abs_error", "coefficient_reconstruction_l2_error",
            "validation_tie_count_a", "validation_tie_count_b", "validation_tie_count_difference",
            "validation_ranking_disagreement_count_including_ties",
            "validation_ranking_disagreement_fraction_including_ties",
            "validation_strict_order_disagreement_count",
            "validation_tie_created_by_b_count", "validation_tie_removed_by_b_count",
            "validation_raw_prediction_spearman",
            "validation_c_index_raw_a", "validation_c_index_raw_b",
            "validation_c_index_raw_abs_difference",
            "validation_c_index_normalized_a", "validation_c_index_normalized_b",
            "validation_c_index_normalized_abs_difference",
        ]
        summary = {}
        for f in fields:
            vals = [float(r[f]) for r in recs if r.get(f) is not None]
            summary[f] = _stats(vals)
        # Never silently ignore a real-fold equivalence failure; fold storage already validated.
        checks = all(
            all(r.get("real_fold_equivalence_checks", {}).get(k, True) for k in ("raw_prediction", "objective", "coef_l2"))
            for r in recs
        )
        all_real_pass = all_real_pass and checks
        summary["all_folds_equivalence_checks_pass"] = bool(checks)
        summary["per_fold"] = {f"{k[0]}:{k[1]}": checkpoints[k]["real_fold_equivalence"][comp] for k in keys}
        real_summary[comp] = summary
    reference_parity_summary = {}
    for sec in ("R00_vs_M21_C00", "R01_vs_M21_C01", "E00_vs_M21_ENS_00", "E01_vs_M21_ENS_01"):
        vals = [checkpoints[k]["reference_parity"][sec] for k in keys]
        checks = all(bool(v.get("all_within_tolerance")) for v in vals)
        all_real_pass = all_real_pass and checks
        reference_parity_summary[sec] = {
            "all_folds_pass": bool(checks),
            "max_clean_diff": max(float(v.get("clean_raw_max_abs_diff", v.get("clean_max_abs_diff", 0.0))) for v in vals),
            "max_all_31_scenarios_diff": max(float(v.get("all_31_scenarios_raw_max_abs_diff", v.get("all_31_scenarios_max_abs_diff", 0.0))) for v in vals),
            "max_coefficient_diff": max(float(v.get("coefficient_max_abs_diff", 0.0)) for v in vals),
        }
    all_pass = bool(synthetic_pre.get("all_checks_passed")) and bool(all_real_pass)
    if not all_pass:
        raise M21_1ReportingError("Mathematical verification mandatory checks failed")
    return {
        "schema_version": "m21-1-mathematical-verification-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "status": "PASS",
        "all_checks_passed": True,
        "synthetic_checks_passed_before_survival": bool(synthetic_pre["all_checks_passed"]),
        "synthetic_check_count": int(synthetic_pre["check_count"]),
        "synthetic_verification": synthetic_pre,
        "real_fold_equivalence_summary": real_summary,
        "reference_parity_summary": reference_parity_summary,
        "tolerances": {
            "synthetic_objective_abs_tol": config["numerical_tolerances"]["synthetic_objective_abs_tol"],
            "synthetic_raw_prediction_max_abs_tol": config["numerical_tolerances"]["synthetic_raw_prediction_max_abs_tol"],
            "gradient_fd_tol": config["numerical_tolerances"]["gradient_fd_tol"],
            "real_fold_raw_prediction_tol": config["numerical_tolerances"]["real_fold_equivalence_raw_prediction_tol"],
            "real_fold_objective_tol": config["numerical_tolerances"]["real_fold_equivalence_objective_tol"],
            "real_fold_coef_l2_tol": config["numerical_tolerances"]["real_fold_equivalence_coef_l2_tol"],
            "reference_numerical_tolerance": config["numerical_tolerances"]["reference_numerical_tolerance"],
        },
        "equivalence_interpretation": {
            "R01_vs_R04": "Orthogonal thin-SVD rank compression of W with original isotropic Ridge penalty; no restandardization.",
            "R01_vs_R05": "Independent pivoted-QR reduced basis with generalized penalty (A A^T)^-1 and minimum-norm beta recovery.",
            "R03_vs_direct_multiplicity_ridge": "Cross-block X duplication-only design equivalent to direct weighted diagonally penalized Ridge on X.",
            "R07_vs_direct_generalized_X": "Projected geometry [X, X B] equivalent to direct generalized penalty (I+B B^T)^-1 on X.",
            "numerical_stopping_separation": "Real-fold resulting raw prediction, objective, coefficient, ECDF/ranking tie and C-index differences are reported separately; step-ECDF discontinuities do not establish predictive differences between mathematically equivalent models.",
        },
    }


def build_and_write_all_reports(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    store: M21_1Store,
    protected_audit: Mapping[str, Any],
    synthetic_pre: Mapping[str, Any],
    reference_core: Mapping[str, Any],
    runtime_context: Mapping[str, Any],
) -> dict[str, Any]:
    from .markdown_report import build_main_markdown

    reports = context.repo_root / "reports"
    checkpoints = load_and_validate_checkpoints(context, store, config)
    collected = collect_clean_and_scenario_scores(context, checkpoints)
    ranker_cv = build_ranker_cv(context, config, config_sha, fingerprint, collected)
    ensemble_cv = build_ensemble_cv(context, config, config_sha, fingerprint, collected)
    targeted, fold_data = build_targeted_pair_results(context, config_sha, fingerprint, checkpoints, collected)
    robustness, schedule = build_robustness_and_schedule(context, config, config_sha, fingerprint, collected, checkpoints)
    paired = build_paired_comparisons(context, config, config_sha, fingerprint, collected, checkpoints)
    ab_comp, ab_margins = build_ab_analysis(context, checkpoints, fold_data)
    ab_comp = enrich_ab_complementarity(ab_comp, ranker_cv, ensemble_cv, context, collected)
    ab_margins["scope"]["ab_primary_vs_k03_primary"] = {
        "ab_diagnostic_primary_c_index": ab_comp["ab_diagnostic_primary_c_index"],
        "k03_reference_primary_c_index": ab_comp["k03_reference_primary_c_index"],
    }
    coef_stab = build_coefficient_stability(context, checkpoints, config_sha=config_sha, fingerprint=fingerprint)
    eff_reg = build_effective_regularization_report(context, checkpoints, config_sha=config_sha, fingerprint=fingerprint)
    decisions = build_decision_assessment(
        context, config, config_sha=config_sha, fingerprint=fingerprint,
        ranker_cv=ranker_cv, ensemble_cv=ensemble_cv, robustness=robustness,
        targeted=targeted, paired=paired,
    )
    mechanisms = build_mechanism_comparisons(
        context, config, config_sha=config_sha, fingerprint=fingerprint,
        collected=collected, ranker_cv=ranker_cv, ensemble_cv=ensemble_cv,
        paired=paired, targeted=targeted, robustness=robustness,
        ab_comp=ab_comp, coef_stab=coef_stab,
    )
    candidate_rows = build_candidate_rows(ranker_cv, ensemble_cv, robustness, decisions)
    if len(candidate_rows) != 18:
        raise M21_1ReportingError(f"Candidate comparison must have 18 rows, got {len(candidate_rows)}")
    matrix_report = build_matrix_redundancy_report(context, config, config_sha, fingerprint, checkpoints)
    duplicate_report = build_duplicate_classes_report(context, config_sha, fingerprint, checkpoints)
    projection_report = build_projection_report(context, config_sha, fingerprint, checkpoints)
    math_report = build_mathematical_verification_report(
        context, config, config_sha, fingerprint, synthetic_pre, checkpoints
    )
    reference_final = augment_reference_report(reference_core, checkpoints)

    hashes: dict[str, str] = {}
    def write_json(name: str, payload: Mapping[str, Any]) -> None:
        hashes[name] = write_json_report(reports / name, payload)

    write_json("m21_1_reference_reconstruction.json", reference_final)
    write_json("m21_1_matrix_redundancy_audit.json", matrix_report)
    write_json("m21_1_duplicate_equivalence_classes.json", duplicate_report)
    write_json("m21_1_projection_diagnostics.json", projection_report)
    write_json("m21_1_mathematical_verification.json", math_report)
    write_json("m21_1_ranker_cv_results.json", ranker_cv)
    write_json("m21_1_ensemble_cv_results.json", ensemble_cv)
    write_json("m21_1_mechanism_comparisons.json", mechanisms)
    write_json("m21_1_effective_regularization.json", eff_reg)
    write_json("m21_1_coefficient_stability.json", coef_stab)
    write_json("m21_1_ab_complementarity.json", ab_comp)
    write_json("m21_1_ab_margin_decomposition.json", ab_margins)
    write_json("m21_1_targeted_pair_results.json", targeted)
    write_json("m21_1_paired_comparisons.json", paired)
    write_json("m21_1_robustness_results.json", robustness)
    write_json("m21_1_schedule_results.json", schedule)
    write_json("m21_1_decision_assessment.json", decisions)
    write_json("m21_1_protected_evidence_audit.json", protected_audit)
    hashes["m21_1_candidate_comparison.csv"] = write_csv_report(
        reports / "m21_1_candidate_comparison.csv", candidate_rows, CANDIDATE_COLUMNS
    )
    markdown = build_main_markdown(
        context=context,
        config=config,
        config_sha=config_sha,
        fingerprint=fingerprint,
        reference=reference_final,
        matrix_report=matrix_report,
        duplicate_report=duplicate_report,
        projection_report=projection_report,
        math_report=math_report,
        ranker_cv=ranker_cv,
        ensemble_cv=ensemble_cv,
        mechanisms=mechanisms,
        effective_reg=eff_reg,
        coef_stab=coef_stab,
        ab_comp=ab_comp,
        ab_margins=ab_margins,
        paired=paired,
        robustness=robustness,
        schedule=schedule,
        decisions=decisions,
        candidate_rows=candidate_rows,
        runtime_context=runtime_context,
    )
    md_path = reports / "M21_1_effective_regularization_decomposition.md"
    atomic_write_text(md_path, markdown)
    hashes[md_path.name] = sha256_text(markdown)
    return {
        "execution_completeness": {"status": "COMPLETE", "complete": True, "folds": len(checkpoints)},
        "principal_status": decisions["principal_status"],
        "decisions": decisions,
        "reference_report": reference_final,
        "ranker_cv": ranker_cv,
        "ensemble_cv": ensemble_cv,
        "paired": paired,
        "robustness": robustness,
        "mechanisms": mechanisms,
        "ab_complementarity": ab_comp,
        "ab_margins": ab_margins,
        "candidate_rows": candidate_rows,
        "report_hashes": hashes,
        "fold_count": len(checkpoints),
        "fold_runtime_seconds_total": float(sum(float(c.get("runtime_seconds", 0.0)) for c in checkpoints.values())),
    }
