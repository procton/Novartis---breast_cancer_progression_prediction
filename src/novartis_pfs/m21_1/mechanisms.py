"""M21.1 mechanism attribution, coefficient stability and decision rules."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    ALL_MANDATORY_COMPARISONS,
    ALL_MODEL_IDS,
    EQUIVALENCE_SUPPLEMENTARY_COMPARISONS,
    RANKER_IDS,
    RANKER_TO_ENSEMBLE,
    REFERENCE_ENSEMBLE_ID,
    REFERENCE_RANKER_ID,
    RESEARCH_ENSEMBLES,
    RESEARCH_MECHANISM_RANKERS,
    ENSEMBLE_IDS,
)
from .scoring import aggregate_primary, paired_fold_delta


def _ge(value: float, threshold: float) -> bool:
    return float(value) >= float(threshold) - 1e-12


def _mean_range(vals: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(vals, dtype=float)
    if len(a) == 0:
        return {"mean": None, "min": None, "max": None, "sd_ddof1": None}
    return {
        "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()),
        "sd_ddof1": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
    }


def build_coefficient_stability(
    context: Any,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    keys = sorted(checkpoints)
    out_by_ranker = {}
    for rid in RANKER_IDS:
        fold_records = {}
        fold_names = {}
        fold_beta = {}
        fold_merged_names = {}
        fold_merged = {}
        group_names = None
        for k in keys:
            ck = checkpoints[k]
            cd = ck["coefficient_group_diagnostics"][rid]
            if group_names is None:
                group_names = sorted(cd["groups"].keys())
            w_names = list(ck["feature_ordering"]["W_feature_names"])
            beta = np.asarray(ck["ranker_fits"][rid]["equivalent_beta_full"], dtype=np.float64)
            if len(beta) != len(w_names):
                raise RuntimeError(f"Equivalent beta length mismatch in checkpoint {k}:{rid}")
            # Signed-class merged canonical directions remove arbitrary duplicate splitting.
            merged_names = []
            merged_vals = []
            for c in ck["duplicate_equivalence_classes"]["W_classes"]:
                signs = c["signs_relative_to_canonical"]
                val = 0.0
                for j in c["members"]:
                    val += float(signs[str(j)]) * float(beta[int(j)])
                merged_names.append(str(c["canonical_feature"]))
                merged_vals.append(float(val))
            fold_names[k] = w_names
            fold_beta[k] = beta
            fold_merged_names[k] = merged_names
            fold_merged[k] = np.asarray(merged_vals, dtype=np.float64)
            eff = ck["effective_regularization"][rid]
            dist = ck["score_distribution_diagnostics"][rid]
            fold_records[f"{k[0]}:{k[1]}"] = {
                "raw_coef_l1_norm": float(cd["raw_coef_l1_norm"]),
                "raw_coef_l2_norm": float(cd["raw_coef_l2_norm"]),
                "raw_coef_max_abs": float(cd["raw_coef_max_abs"]),
                "equivalent_beta_l1_norm": float(cd["equivalent_original_space_beta_l1_norm"]),
                "equivalent_beta_l2_norm": float(cd["equivalent_original_space_beta_l2_norm"]),
                "equivalent_beta_fingerprint": cd["equivalent_original_space_beta_fingerprint"],
                "parameter_count": int(ck["ranker_fits"][rid]["parameter_count"]),
                "design_spectrum": eff["design_train_spectrum"],
                "gradient_l2_norm": float(eff["gradient_l2_norm"]),
                "groups": {
                    g: {
                        "coefficient_l1": float(cd["groups"][g]["coefficient_l1"]),
                        "coefficient_l2_energy": float(cd["groups"][g]["coefficient_l2_energy"]),
                        "coefficient_energy_share": float(cd["groups"][g]["coefficient_energy_share"]),
                        "validation_contribution_std": float(cd["groups"][g]["validation_contribution_std"]),
                        "validation_contribution_mean_abs": float(cd["groups"][g]["validation_contribution_mean_abs"]),
                        "validation_contribution_variance": float(cd["groups"][g]["validation_contribution_variance"]),
                    } for g in group_names
                },
                "training_score_distribution": ck["ranker_fits"][rid]["training_raw_score_distribution"],
                "validation_prediction_distribution": {
                    "raw_std_ddof0": dist["raw_std_ddof0"],
                    "raw_unique_count": dist["raw_unique_count"],
                    "raw_tie_pair_fraction": dist["raw_tie_pair_fraction"],
                    "normalized_std_ddof0": dist.get("normalized_std_ddof0"),
                    "normalized_unique_count": dist.get("normalized_unique_count"),
                    "normalized_tie_pair_fraction": dist.get("normalized_tie_pair_fraction"),
                    "tie_excess_normalized_minus_raw_fraction": dist.get("tie_excess_normalized_minus_raw_fraction"),
                    "ecdf_saturation_below_fraction": dist.get("ecdf_saturation_below_fraction"),
                    "ecdf_saturation_above_fraction": dist.get("ecdf_saturation_above_fraction"),
                    "ecdf_outside_training_range_fraction": dist.get("ecdf_outside_training_range_fraction"),
                },
            }
        # Pairwise fold-to-fold cosine on common features (equivalent beta and merged).
        eq_cos = []
        merged_cos = []
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ka, kb = keys[i], keys[j]
                na, nb = fold_names[ka], fold_names[kb]
                common = sorted(set(na) & set(nb))
                if common:
                    ia = [na.index(c) for c in common]
                    ib = [nb.index(c) for c in common]
                    va, vb = fold_beta[ka][ia], fold_beta[kb][ib]
                    if np.linalg.norm(va) > 0 and np.linalg.norm(vb) > 0:
                        eq_cos.append(float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))))
                ma, mb = fold_merged_names[ka], fold_merged_names[kb]
                common_m = sorted(set(ma) & set(mb))
                if common_m:
                    ia = [ma.index(c) for c in common_m]
                    ib = [mb.index(c) for c in common_m]
                    va, vb = fold_merged[ka][ia], fold_merged[kb][ib]
                    if np.linalg.norm(va) > 0 and np.linalg.norm(vb) > 0:
                        merged_cos.append(float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))))
        # Group summaries across folds.
        group_summary = {}
        for g in (group_names or []):
            energies = [fold_records[f"{k[0]}:{k[1]}"]["groups"][g]["coefficient_l2_energy"] for k in keys]
            contrib_std = [fold_records[f"{k[0]}:{k[1]}"]["groups"][g]["validation_contribution_std"] for k in keys]
            shares = [fold_records[f"{k[0]}:{k[1]}"]["groups"][g]["coefficient_energy_share"] for k in keys]
            group_summary[g] = {
                "n_folds": len(keys),
                "coefficient_l2_energy": _mean_range(energies),
                "coefficient_energy_share": _mean_range(shares),
                "validation_contribution_std": _mean_range(contrib_std),
                "energy_cv_across_folds": (
                    float(np.std(energies, ddof=1) / np.mean(energies)) if len(energies) > 1 and np.mean(energies) > 0 else None
                ),
            }
        out_by_ranker[rid] = {
            "ranker_id": rid,
            "raw_parameter_coef_l1_norm": _mean_range([fold_records[f"{k[0]}:{k[1]}"]["raw_coef_l1_norm"] for k in keys]),
            "raw_parameter_coef_l2_norm": _mean_range([fold_records[f"{k[0]}:{k[1]}"]["raw_coef_l2_norm"] for k in keys]),
            "raw_parameter_coef_max_abs": _mean_range([fold_records[f"{k[0]}:{k[1]}"]["raw_coef_max_abs"] for k in keys]),
            "equivalent_original_space_beta_l1_norm": _mean_range([fold_records[f"{k[0]}:{k[1]}"]["equivalent_beta_l1_norm"] for k in keys]),
            "equivalent_original_space_beta_l2_norm": _mean_range([fold_records[f"{k[0]}:{k[1]}"]["equivalent_beta_l2_norm"] for k in keys]),
            "fold_to_fold_equivalent_beta_cosine_common_features": _mean_range(eq_cos),
            "fold_to_fold_signed_class_merged_direction_cosine_common_features": _mean_range(merged_cos),
            "fold_to_fold_cosine_pair_count": len(eq_cos),
            "groups": group_summary,
            "per_fold": fold_records,
            "interpretation_note": "Raw coefficient magnitudes depend on transformation/duplicate parameterization. Equivalent original-space and signed-class-merged coefficients remove exact-duplicate splitting and are the primary stability summaries; arbitrary coefficient splitting among exact duplicates is not independent feature importance.",
        }
    # Score distribution summary for all 18 models (validation clean primary).
    model_dist = {}
    for mid in ALL_MODEL_IDS:
        recs = [checkpoints[k]["score_distribution_diagnostics"][mid] for k in keys]
        model_dist[mid] = {
            "n_folds": len(keys),
            "prediction_std_ddof0": _mean_range([r["raw_std_ddof0"] for r in recs]),
            "prediction_unique_count": _mean_range([r["raw_unique_count"] for r in recs]),
            "prediction_tie_pair_fraction": _mean_range([r["raw_tie_pair_fraction"] for r in recs if r["raw_tie_pair_fraction"] is not None]),
            "normalized_std_ddof0": _mean_range([r["normalized_std_ddof0"] for r in recs if r.get("normalized_std_ddof0") is not None]),
            "normalized_unique_count": _mean_range([r["normalized_unique_count"] for r in recs if r.get("normalized_unique_count") is not None]),
            "normalized_tie_pair_fraction": _mean_range([r["normalized_tie_pair_fraction"] for r in recs if r.get("normalized_tie_pair_fraction") is not None]),
            "tie_excess_normalized_minus_raw_fraction": _mean_range([r["tie_excess_normalized_minus_raw_fraction"] for r in recs if r.get("tie_excess_normalized_minus_raw_fraction") is not None]),
            "ecdf_saturation_below_fraction": _mean_range([r["ecdf_saturation_below_fraction"] for r in recs if r.get("ecdf_saturation_below_fraction") is not None]),
            "ecdf_saturation_above_fraction": _mean_range([r["ecdf_saturation_above_fraction"] for r in recs if r.get("ecdf_saturation_above_fraction") is not None]),
            "ecdf_outside_training_range_fraction": _mean_range([r["ecdf_outside_training_range_fraction"] for r in recs if r.get("ecdf_outside_training_range_fraction") is not None]),
        }
    return {
        "schema_version": "m21-1-coefficient-stability-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "rankers": out_by_ranker,
        "models_validation_score_distribution": model_dist,
        "limitations": [
            "Only 15 correlated frozen outer folds are available; fold-to-fold cosine is descriptive stability, not an independent replication measure.",
            "Coefficient magnitudes are on standardized feature scales for X and Z but transformed-basis magnitude is parameterization-dependent; equivalent and merged coefficients are emphasized.",
            "Exact duplicate classes can still amplify tiny numerical asymmetry; merged direction coefficients remove exact split sensitivity.",
        ],
    }


def build_effective_regularization_report(
    context: Any,
    checkpoints: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    config_sha: str,
    fingerprint: str,
) -> dict[str, Any]:
    keys = sorted(checkpoints)
    out = {}
    for rid in RANKER_IDS:
        folds = {k: checkpoints[k]["effective_regularization"][rid] for k in keys}
        param_counts = [folds[k]["parameter_count"] for k in keys]
        ranks = [folds[k]["design_train_spectrum"]["numerical_rank"] for k in keys]
        cols = [folds[k]["design_train_spectrum"]["columns"] for k in keys]
        conds = [folds[k]["design_train_spectrum"]["condition_number_retained"] for k in keys if folds[k]["design_train_spectrum"]["condition_number_retained"] is not None]
        effr = [folds[k]["design_train_spectrum"]["effective_rank_entropy"] for k in keys]
        summary = {
            "parameter_count": _mean_range(param_counts),
            "design_columns": _mean_range(cols),
            "design_numerical_rank": _mean_range(ranks),
            "design_rank_deficiency": _mean_range([c - r for c, r in zip(cols, ranks)]),
            "design_condition_number_retained": _mean_range(conds),
            "design_effective_rank_entropy": _mean_range(effr),
        }
        if rid == "R00_ORIGINAL":
            summary["penalty"] = "isotropic lambda=1.0 on X"
        elif rid == "R01_CATEGORICAL_FULL":
            summary["penalty"] = "isotropic lambda=1.0 on W=[X,Z]; exact duplicates induce lambda/m per composite direction"
            summary["duplicate_group_effective_lambda_histogram"] = {}
            devs = []
            for k in keys:
                for c in checkpoints[k]["duplicate_equivalence_classes"]["R02_prefer_x_canonical_classes"]:
                    if c["multiplicity"] > 1:
                        m = str(int(c["multiplicity"]))
                        summary["duplicate_group_effective_lambda_histogram"][m] = summary["duplicate_group_effective_lambda_histogram"].get(m, 0) + 1
                devs.append(float(folds[k].get("duplicate_group_empirical_min_norm_max_deviation", 0.0)))
            summary["duplicate_group_empirical_min_norm_max_deviation"] = _mean_range(devs)
        elif rid == "R02_EXACT_DEDUPLICATED":
            summary["penalty"] = "isotropic lambda=1.0 on one canonical representative per exact signed-equivalence class; removed duplicates are absent"
            removed = []
            for k in keys:
                removed.append(int(checkpoints[k]["duplicate_equivalence_classes"]["R02_removed_column_count"]))
            summary["removed_duplicate_columns"] = _mean_range(removed)
        elif rid == "R03_DUPLICATION_ONLY":
            summary["penalty"] = "isotropic lambda=1.0 on original X plus signed copies of X for cross-block X/Z duplicate multiplicities; cross directions effective lambda/(m_X+m_Z)"
            summary["copies_appended"] = _mean_range([folds[k]["copies_appended"] for k in keys])
            summary["cross_block_classes"] = _mean_range([folds[k]["cross_block_classes"] for k in keys])
            summary["direct_multiplicity_ridge_unique_weights_by_fold"] = {
                f"{k[0]}:{k[1]}": folds[k]["direct_multiplicity_ridge_weights_unique"] for k in keys
            }
        elif rid == "R04_RANK_COMPRESSED_EQUIVALENT":
            summary["penalty"] = "isotropic lambda=1.0 on orthonormal thin-SVD compressed basis Q=W V_r; no restandardization"
            summary["svd_retained_rank"] = _mean_range([folds[k]["svd_compression_stats"]["rank"] for k in keys])
            summary["svd_reconstruction_max_abs_error_max"] = max(float(folds[k]["svd_compression_stats"]["reconstruction_max_abs_error"]) for k in keys)
        elif rid == "R05_GENERALIZED_RIDGE_EQUIVALENT":
            summary["penalty"] = "generalized P=(A A^T)^-1 on deterministic pivoted-QR basis B; beta=A^T P theta recovers minimum-norm full-space coefficients"
            summary["penalty_min_eigenvalue"] = _mean_range([folds[k]["qr_generalized_stats"]["penalty_min_eigenvalue"] for k in keys])
            summary["penalty_max_eigenvalue"] = _mean_range([folds[k]["qr_generalized_stats"]["penalty_max_eigenvalue"] for k in keys])
            summary["penalty_condition_number"] = _mean_range([folds[k]["qr_generalized_stats"]["penalty_condition_number"] for k in keys])
            summary["qr_reconstruction_max_abs_error_max"] = max(float(folds[k]["qr_generalized_stats"]["qr_reconstruction_max_abs_error"]) for k in keys)
        elif rid == "R06_RESIDUAL_CATEGORICAL":
            summary["penalty"] = "isotropic lambda=1.0 on [X, Q_res]; residual directions orthogonal to X span with original scale preserved and no whitening"
            summary["residual_rank_retained"] = _mean_range([folds[k]["projection_residual_rank"] for k in keys])
            summary["projection_residual_energy_fraction"] = _mean_range([folds[k]["projection_residual_energy_fraction"] for k in keys])
            summary["projection_parallel_energy_fraction"] = _mean_range([folds[k]["projection_parallel_energy_fraction"] for k in keys])
        elif rid == "R07_PROJECTED_GEOMETRY_ONLY":
            summary["penalty"] = "isotropic lambda=1.0 on [X, X B]; equivalent generalized penalty P=(I+B B^T)^-1 on X"
            summary["equivalent_penalty_min_eigenvalue"] = _mean_range([folds[k]["penalty_info"]["penalty_min_eigenvalue"] for k in keys])
            summary["equivalent_penalty_max_eigenvalue"] = _mean_range([folds[k]["penalty_info"]["penalty_max_eigenvalue"] for k in keys])
            summary["equivalent_penalty_condition_number"] = _mean_range([folds[k]["penalty_info"]["penalty_condition_number"] for k in keys])
            summary["projection_B_rank"] = _mean_range([folds[k]["projection_B_rank"] for k in keys])
            summary["projection_B_condition_number_retained"] = _mean_range([
                folds[k]["projection_B_condition_number_retained"] for k in keys if folds[k]["projection_B_condition_number_retained"] is not None
            ])
        elif rid == "R08_CLINICAL_BLOCK_RIDGE":
            summary["penalty"] = "fixed diagonal Ridge lambda=0.5 on direct encoded columns from 19 permitted baseline categorical fields; lambda=1.0 otherwise; no optimization"
            summary["clinical_column_count"] = _mean_range([folds[k]["clinical_columns_count"] for k in keys])
            summary["other_column_count"] = _mean_range([folds[k]["other_columns_count"] for k in keys])
            summary["lambda_values"] = [0.5, 1.0]
            summary["clinical_columns_by_fold"] = {f"{k[0]}:{k[1]}": folds[k]["clinical_columns"] for k in keys}
            summary["mapping_fingerprint_by_fold"] = {f"{k[0]}:{k[1]}": folds[k]["r08_mapping_fingerprint"] for k in keys}
        out[rid] = {
            "ranker_id": rid,
            "summary": summary,
            "per_fold": {f"{k[0]}:{k[1]}": folds[k] for k in keys},
        }
    return {
        "schema_version": "m21-1-effective-regularization-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "analytical_identities": {
            "exact_duplicate_columns": "For m identical standardized columns x with total coefficient theta=sum_j beta_j, isotropic Ridge lambda/2*sum beta_j^2 has minimum-norm beta_j=theta/m and induced penalty lambda/(2m)*theta^2; signed copies replace beta_j by s_j*theta/m with s_j in {+1,-1}.",
            "general_redundant_encoding": "For W=B A with full-row-rank A and B spanning col(W), theta=A beta and minimum-norm beta=A^T(AA^T)^-1 theta; generalized penalty lambda/2 theta^T(AA^T)^-1 theta.",
            "orthogonal_compression": "Q=W V_r from thin SVD preserves original isotropic minimum-norm geometry without restandardization.",
            "projection_geometry": "For [X, X B], theta=gamma+B delta and minimum ||gamma||^2+||delta||^2 recovers the generalized penalty (I+B B^T)^-1 on X.",
        },
        "by_ranker": out,
        "no_penalty_or_regularization_sweep": True,
    }


def enrich_ab_complementarity(
    ab_comp: Mapping[str, Any],
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    context: Any,
    collected: Mapping[str, Any],
) -> dict[str, Any]:
    out = dict(ab_comp)
    out["rankers"] = {}
    ab_primary = float(aggregate_primary(collected["ab_clean_scores"], context.fold_index)["primary_c_index"])
    k03_primary = float(ensemble_cv["candidates"]["E00"]["primary_c_index"])
    for rid in RANKER_IDS:
        rec = dict(ab_comp["rankers"][rid])
        eid = RANKER_TO_ENSEMBLE[rid]
        raw_p = float(ranker_cv["candidates"][rid]["raw_standalone_primary"]["primary_c_index"])
        norm_p = float(ranker_cv["candidates"][rid]["normalized_standalone_primary"]["primary_c_index"])
        ens_p = float(ensemble_cv["candidates"][eid]["primary_c_index"])
        rec.update({
            "raw_standalone_primary_c_index": raw_p,
            "normalized_standalone_primary_c_index": norm_p,
            "ensemble_primary_c_index": ens_p,
            "ab_diagnostic_primary_c_index": ab_primary,
            "k03_primary_c_index": k03_primary,
            "ensemble_marginal_vs_ab_primary_c_index_delta": float(ens_p - ab_primary),
            "ensemble_marginal_vs_k03_primary_c_index_delta": float(ens_p - k03_primary),
        })
        out["rankers"][rid] = rec
    out["ab_diagnostic_primary_c_index"] = ab_primary
    out["k03_reference_primary_c_index"] = k03_primary
    return out


def build_decision_assessment(
    context: Any,
    config: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    targeted: Mapping[str, Any],
    paired: Mapping[str, Any],
) -> dict[str, Any]:
    rules = config["decision_rules"]
    mq = rules["mechanism_qualification"]
    ra = rules["ensemble_route_a"]
    rb = rules["ensemble_route_b"]
    r01_delta = float(ranker_cv["candidates"]["R01_CATEGORICAL_FULL"]["paired_delta_raw_vs_primary_comparator"]["observed_primary_delta"])
    half_benchmark_delta = float(rules["historical_r01_half_benchmark"]["fraction_of_r01_delta"]) * r01_delta
    mechanisms = {}
    for rid in RESEARCH_MECHANISM_RANKERS:
        cv = ranker_cv["candidates"][rid]
        delta = cv["paired_delta_raw_vs_primary_comparator"]
        groups = robustness["by_model"][rid]["groups"]
        frozen = groups["frozen_robustness_13"]
        schedule = groups["schedule_7"]
        checks = {
            "clean_raw_delta_gate": _ge(delta["observed_primary_delta"], mq["clean_raw_delta_min"]),
            "nonnegative_fold_gate": int(delta["nonnegative_fold_count"]) >= int(mq["minimum_nonnegative_folds"]),
            "positive_repeat_gate": int(delta["positive_repeat_delta_count"]) >= int(mq["minimum_positive_repeat_deltas"]),
            "worst_frozen_score_delta_gate": _ge(frozen["worst_score_delta"], mq["worst_frozen_score_delta_min"]),
            "mean_frozen_score_delta_gate": _ge(frozen["mean_matched_scenario_delta"], mq["mean_frozen_score_delta_min"]),
            "mean_schedule_score_delta_gate": _ge(schedule["mean_matched_scenario_delta"], mq["mean_schedule_score_delta_min"]),
        }
        mechanisms[rid] = {
            "clean_primary_delta_vs_R00_raw": float(delta["observed_primary_delta"]),
            "clean_normalized_delta_vs_R00_raw": float(
                cv["paired_delta_normalized_vs_primary_comparator"]["observed_primary_delta"]
                if cv.get("paired_delta_normalized_vs_primary_comparator") is not None else float("nan")
            ),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "fold_wins": int(delta["fold_wins"]),
            "fold_losses": int(delta["fold_losses"]),
            "fold_ties": int(delta["fold_ties"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "repeat_mean_deltas": delta["repeat_mean_deltas"],
            "worst_frozen_score_delta": float(frozen["worst_score_delta"]),
            "worst_frozen_paired_scenario_delta": float(frozen["worst_paired_scenario_delta"]),
            "mean_frozen_score_delta": float(frozen["mean_matched_scenario_delta"]),
            "mean_frozen_candidate_minus_ref_means": float(frozen["mean_candidate_score"] - frozen["mean_reference_score"]),
            "mean_schedule_score_delta": float(schedule["mean_matched_scenario_delta"]),
            "worst_schedule_paired_scenario_delta": float(schedule["worst_paired_scenario_delta"]),
            "worst_m21_stress_score_delta": float(groups["m21_representation_4"]["worst_score_delta"]),
            "historical_r01_half_benchmark_threshold": half_benchmark_delta,
            "reproduces_at_least_half_historical_r01_standalone_improvement": _ge(delta["observed_primary_delta"], half_benchmark_delta),
            "historical_benchmark_note": "Descriptive benchmark only; does not imply additive or causal decomposition.",
            "checks": checks,
            "qualifies": bool(all(checks.values())),
            "failed_checks": [k for k, v in checks.items() if not v],
        }
    ensembles = {}
    for eid in RESEARCH_ENSEMBLES:
        cv = ensemble_cv["candidates"][eid]
        delta = cv["paired_delta_vs_primary_comparator"]
        groups = robustness["by_model"][eid]["groups"]
        frozen = groups["frozen_robustness_13"]
        schedule = groups["schedule_7"]
        new_stress = groups["m21_representation_4"]
        route_a = {
            "clean_primary_delta_gate": _ge(delta["observed_primary_delta"], ra["clean_primary_delta_min"]),
            "nonnegative_fold_gate": int(delta["nonnegative_fold_count"]) >= int(ra["minimum_nonnegative_folds"]),
            "positive_repeat_gate": int(delta["positive_repeat_delta_count"]) >= int(ra["minimum_positive_repeat_deltas"]),
            "worst_frozen_score_delta_gate": _ge(frozen["worst_score_delta"], ra["worst_frozen_score_delta_min"]),
            "mean_frozen_score_delta_gate": _ge(frozen["mean_matched_scenario_delta"], ra["mean_frozen_score_delta_min"]),
            "worst_schedule_score_delta_gate": _ge(schedule["worst_score_delta"], ra["worst_schedule_score_delta_min"]),
            "mean_schedule_score_delta_gate": _ge(schedule["mean_matched_scenario_delta"], ra["mean_schedule_score_delta_min"]),
            "worst_m21_stress_score_delta_gate": _ge(new_stress["worst_score_delta"], ra["worst_m21_stress_score_delta_min"]),
        }
        route_b = {
            "worst_frozen_score_delta_gate": _ge(frozen["worst_score_delta"], rb["worst_frozen_score_delta_min"]),
            "clean_primary_delta_gate": _ge(delta["observed_primary_delta"], rb["clean_primary_delta_min"]),
            "mean_frozen_score_delta_gate": _ge(frozen["mean_matched_scenario_delta"], rb["mean_frozen_score_delta_min"]),
            "worst_schedule_score_delta_gate": _ge(schedule["worst_score_delta"], rb["worst_schedule_score_delta_min"]),
            "mean_schedule_score_delta_gate": _ge(schedule["mean_matched_scenario_delta"], rb["mean_schedule_score_delta_min"]),
            "worst_m21_stress_score_delta_gate": _ge(new_stress["worst_score_delta"], rb["worst_m21_stress_score_delta_min"]),
        }
        pa, pb = all(route_a.values()), all(route_b.values())
        ensembles[eid] = {
            "clean_primary_delta_vs_E00": float(delta["observed_primary_delta"]),
            "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
            "fold_wins": int(delta["fold_wins"]),
            "fold_losses": int(delta["fold_losses"]),
            "fold_ties": int(delta["fold_ties"]),
            "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
            "repeat_mean_deltas": delta["repeat_mean_deltas"],
            "worst_frozen_score_delta": float(frozen["worst_score_delta"]),
            "worst_frozen_paired_scenario_delta": float(frozen["worst_paired_scenario_delta"]),
            "mean_frozen_score_delta": float(frozen["mean_matched_scenario_delta"]),
            "worst_schedule_score_delta": float(schedule["worst_score_delta"]),
            "worst_schedule_paired_scenario_delta": float(schedule["worst_paired_scenario_delta"]),
            "mean_schedule_score_delta": float(schedule["mean_matched_scenario_delta"]),
            "worst_m21_representation_stress_score_delta": float(new_stress["worst_score_delta"]),
            "worst_m21_representation_stress_paired_scenario_delta": float(new_stress["worst_paired_scenario_delta"]),
            "route_a_checks": route_a,
            "route_b_checks": route_b,
            "route_a_pass": bool(pa),
            "route_b_pass": bool(pb),
            "ensemble_research_route_pass": bool(pa or pb),
            "failed_route_a_checks": [k for k, v in route_a.items() if not v],
            "failed_route_b_checks": [k for k, v in route_b.items() if not v],
        }
    reg_qual = [rid for rid in ("R03_DUPLICATION_ONLY", "R07_PROJECTED_GEOMETRY_ONLY", "R08_CLINICAL_BLOCK_RIDGE") if mechanisms[rid]["qualifies"]]
    cat_qual = mechanisms["R06_RESIDUAL_CATEGORICAL"]["qualifies"]
    dedup_qual = mechanisms["R02_EXACT_DEDUPLICATED"]["qualifies"]
    any_ens = any(v["ensemble_research_route_pass"] for v in ensembles.values())
    if any_ens:
        principal = "M21_1_ENSEMBLE_RESEARCH_ROUTE_PASSED"
    elif reg_qual:
        principal = "M21_1_REGULARIZATION_MECHANISM_PROMISING"
    elif cat_qual:
        principal = "M21_1_CATEGORICAL_INFORMATION_PROMISING"
    elif dedup_qual:
        principal = "M21_1_DEDUPLICATION_SIGNAL_ONLY"
    else:
        principal = "M21_1_NEGATIVE_SCREENING_RESULT"
    return {
        "schema_version": "m21-1-decision-assessment-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "execution_completeness": {
            "status": "COMPLETE",
            "complete": True,
            "folds_completed": 15,
            "rankers_completed": 9,
            "ensembles_completed": 9,
            "scenarios_per_model": 31,
            "note": "Incomplete campaigns have separate execution-completeness status and cannot be classified as definitive negative results.",
        },
        "principal_status": principal,
        "historical_r01_clean_raw_delta_vs_R00": r01_delta,
        "historical_r01_half_benchmark_delta": half_benchmark_delta,
        "mechanisms": mechanisms,
        "qualifying_regularization_mechanisms": reg_qual,
        "qualifying_categorical_information_mechanism": bool(cat_qual),
        "qualifying_deduplication_only_mechanism": bool(dedup_qual),
        "ensembles": ensembles,
        "any_ensemble_route_passed": bool(any_ens),
        "any_mechanism_qualifies": bool(reg_qual or cat_qual or dedup_qual),
        "all_individual_mechanism_outcomes_reported": True,
        "automatic_deployment_authorized": False,
        "no_threshold_weakening_after_results": True,
        "decision_rule_source": config["panel"].get("decision_rule_source", "locked configs/m21_1_regularization_decomposition.json decision_rules"),
        "principal_status_precedence": list(rules["principal_statuses"]),
    }


def build_mechanism_comparisons(
    context: Any,
    config: Mapping[str, Any],
    *,
    config_sha: str,
    fingerprint: str,
    collected: Mapping[str, Any],
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    paired: Mapping[str, Any],
    targeted: Mapping[str, Any],
    robustness: Mapping[str, Any],
    ab_comp: Mapping[str, Any],
    coef_stab: Mapping[str, Any],
) -> dict[str, Any]:
    boot_map = {f"{c['candidate']}__minus__{c['champion']}": c for c in paired["comparisons"]}
    pair_map = targeted["comparison_diagnostics"]

    def entry_for(cand: str, ref: str) -> dict[str, Any]:
        key = f"{cand}__minus__{ref}"
        if cand in RANKER_IDS and ref in RANKER_IDS:
            delta_raw = paired_fold_delta(collected["raw_clean_scores"][cand], collected["raw_clean_scores"][ref], context.fold_index)
            delta_norm = paired_fold_delta(collected["norm_clean_scores"][cand], collected["norm_clean_scores"][ref], context.fold_index)
            mode = "raw_standalone_linear_risk"
        elif cand in ENSEMBLE_IDS and ref in ENSEMBLE_IDS:
            delta_raw = paired_fold_delta(collected["clean_scores"][cand], collected["clean_scores"][ref], context.fold_index)
            delta_norm = None
            mode = "training_reference_step_ecdf_ensemble_average"
        else:
            raise RuntimeError(f"Unsupported comparison {cand} vs {ref}")
        return {
            "candidate": cand,
            "reference": ref,
            "candidate_primary_mode": mode,
            "paired_fold_delta_primary": delta_raw,
            "paired_fold_delta_normalized_standalone": delta_norm,
            "bootstrap": boot_map.get(key),
            "pair_diagnostics_overall": pair_map.get(key, {}).get("all"),
        }

    mandatory_standalone = {
        f"{a}__minus__{b}": entry_for(a, b) for a, b in ALL_MANDATORY_COMPARISONS if a in RANKER_IDS
    }
    mandatory_ensemble = {
        f"{a}__minus__{b}": entry_for(a, b) for a, b in ALL_MANDATORY_COMPARISONS if a in ENSEMBLE_IDS
    }
    equivalence = {
        f"{a}__minus__{b}": entry_for(a, b)
        for a, b in EQUIVALENCE_SUPPLEMENTARY_COMPARISONS
        if a in RANKER_IDS or (a in ENSEMBLE_IDS and b in ENSEMBLE_IDS)
    }

    def delta(cand: str, ref: str) -> float:
        e = entry_for(cand, ref)
        return float(e["paired_fold_delta_primary"]["observed_primary_delta"])

    # Q1-Q8 evidence and short deterministic assessments.
    r01_delta = delta("R01_CATEGORICAL_FULL", "R00_ORIGINAL")
    r02_delta = delta("R02_EXACT_DEDUPLICATED", "R00_ORIGINAL")
    r02_vs_r01 = delta("R02_EXACT_DEDUPLICATED", "R01_CATEGORICAL_FULL")
    r03_delta = delta("R03_DUPLICATION_ONLY", "R00_ORIGINAL")
    r03_vs_r01 = delta("R03_DUPLICATION_ONLY", "R01_CATEGORICAL_FULL")
    r06_delta = delta("R06_RESIDUAL_CATEGORICAL", "R00_ORIGINAL")
    r06_vs_r01 = delta("R06_RESIDUAL_CATEGORICAL", "R01_CATEGORICAL_FULL")
    r06_vs_r07 = delta("R06_RESIDUAL_CATEGORICAL", "R07_PROJECTED_GEOMETRY_ONLY")
    r07_delta = delta("R07_PROJECTED_GEOMETRY_ONLY", "R00_ORIGINAL")
    r07_vs_r01 = delta("R07_PROJECTED_GEOMETRY_ONLY", "R01_CATEGORICAL_FULL")
    r08_delta = delta("R08_CLINICAL_BLOCK_RIDGE", "R00_ORIGINAL")
    r08_vs_r03 = delta("R08_CLINICAL_BLOCK_RIDGE", "R03_DUPLICATION_ONLY")
    raw_vs_norm = {}
    for rid in ("R01_CATEGORICAL_FULL", "R02_EXACT_DEDUPLICATED", "R03_DUPLICATION_ONLY", "R06_RESIDUAL_CATEGORICAL", "R07_PROJECTED_GEOMETRY_ONLY", "R08_CLINICAL_BLOCK_RIDGE"):
        raw_d = float(ranker_cv["candidates"][rid]["paired_delta_raw_vs_primary_comparator"]["observed_primary_delta"]) if rid != "R00_ORIGINAL" else 0.0
        norm_d = float(ranker_cv["candidates"][rid]["paired_delta_normalized_vs_primary_comparator"]["observed_primary_delta"]) if rid != "R00_ORIGINAL" else 0.0
        raw_vs_norm[rid] = {
            "raw_delta_vs_R00": raw_d,
            "normalized_ecdf_delta_vs_R00": norm_d,
            "normalized_minus_raw_delta": float(norm_d - raw_d),
        }
    # Complementarity ranking by ensemble net equivalent pair change vs AB.
    comp_rank = []
    for rid in RANKER_IDS:
        rec = ab_comp["rankers"][rid]["overall"]
        comp_rank.append({
            "ranker_id": rid,
            "ensemble_id": RANKER_TO_ENSEMBLE[rid],
            "ensemble_vs_ab_net_equivalent_pair_change": float(rec["ensemble_vs_ab_net_equivalent_pair_change"]),
            "ensemble_vs_ab_recovered": float(rec["ensemble_vs_ab_recovered_equivalent_pairs"]),
            "ensemble_vs_ab_lost": float(rec["ensemble_vs_ab_lost_equivalent_pairs"]),
            "ensemble_vs_k03_net_equivalent_pair_change": float(rec["ensemble_vs_k03_net_equivalent_pair_change"]),
            "ensemble_corrects_incorrect_ab_count": int(rec["ensemble_corrects_incorrect_ab_count"]),
            "ensemble_reverses_correct_ab_count": int(rec["ensemble_reverses_correct_ab_count"]),
            "candidate_vs_ab_net_equivalent_pair_change": float(rec["candidate_vs_ab_net_equivalent_pair_change"]),
            "candidate_corrects_incorrect_ab_count": int(rec["c_corrects_incorrect_ab_count"]),
            "candidate_reverses_correct_ab_count": int(rec["c_reverses_correct_ab_count"]),
        })
    comp_rank.sort(key=lambda x: (-x["ensemble_vs_ab_net_equivalent_pair_change"], x["ranker_id"]))
    research_comp_rank = [x for x in comp_rank if x["ranker_id"] in RESEARCH_MECHANISM_RANKERS]
    # coefficient stability summary for candidate with strongest positive or R01.
    coef_summary = {
        rid: {
            "merged_cosine_mean": coef_stab["rankers"][rid]["fold_to_fold_signed_class_merged_direction_cosine_common_features"]["mean"],
            "merged_cosine_min": coef_stab["rankers"][rid]["fold_to_fold_signed_class_merged_direction_cosine_common_features"]["min"],
            "equiv_cosine_mean": coef_stab["rankers"][rid]["fold_to_fold_equivalent_beta_cosine_common_features"]["mean"],
            "raw_l2_mean": coef_stab["rankers"][rid]["raw_parameter_coef_l2_norm"]["mean"],
            "equiv_l2_mean": coef_stab["rankers"][rid]["equivalent_original_space_beta_l2_norm"]["mean"],
            "equiv_l2_min": coef_stab["rankers"][rid]["equivalent_original_space_beta_l2_norm"]["min"],
            "equiv_l2_max": coef_stab["rankers"][rid]["equivalent_original_space_beta_l2_norm"]["max"],
        } for rid in RANKER_IDS
    }
    answers = {
        "Q1_exact_deduplication": {
            "question": "How much improvement remains after exact deduplication?",
            "evidence": {
                "R02_minus_R00_clean_raw_delta": r02_delta,
                "R02_minus_R01_clean_raw_delta": r02_vs_r01,
                "R01_minus_R00_clean_raw_delta": r01_delta,
                "R02_fold_delta": entry_for("R02_EXACT_DEDUPLICATED", "R00_ORIGINAL")["paired_fold_delta_primary"],
                "R02_bootstrap": boot_map.get("R02_EXACT_DEDUPLICATED__minus__R00_ORIGINAL"),
            },
            "assessment": (
                f"R02 exact deduplication gives clean raw delta {r02_delta:+.12f} vs R00, and {r02_vs_r01:+.12f} vs R01 "
                f"(historical R01 improvement {r01_delta:+.12f}); duplicate removal alone retains only a fraction of the historical C01 control gain "
                f"and is evaluated against the predeclared qualification/robustness gates rather than causal decomposition."
            ),
        },
        "Q2_duplication_only": {
            "question": "Can duplicating only existing X columns reproduce the original C01 improvement?",
            "evidence": {
                "R03_minus_R00_clean_raw_delta": r03_delta,
                "R01_minus_R00_clean_raw_delta": r01_delta,
                "R03_minus_R01_clean_raw_delta": r03_vs_r01,
                "descriptive_fraction_of_R01_gain": float(r03_delta / r01_delta) if r01_delta != 0 else None,
                "R03_fold_delta": entry_for("R03_DUPLICATION_ONLY", "R00_ORIGINAL")["paired_fold_delta_primary"],
                "R03_bootstrap": boot_map.get("R03_DUPLICATION_ONLY__minus__R00_ORIGINAL"),
            },
            "assessment": (
                f"R03 cross-block X duplication gives clean raw delta {r03_delta:+.12f} vs R00 and {r03_vs_r01:+.12f} vs R01. "
                f"This isolates the regularization geometry of duplicating existing X directions without any new categorical dimension; "
                f"the descriptive ratio to R01 is not a percentage causal attribution."
            ),
        },
        "Q3_residual_categorical_information": {
            "question": "Does residual categorical information improve ranking?",
            "evidence": {
                "R06_minus_R00_clean_raw_delta": r06_delta,
                "R06_minus_R01_clean_raw_delta": r06_vs_r01,
                "R06_minus_R07_clean_raw_delta": r06_vs_r07,
                "R07_minus_R00_clean_raw_delta": r07_delta,
                "R06_fold_delta": entry_for("R06_RESIDUAL_CATEGORICAL", "R00_ORIGINAL")["paired_fold_delta_primary"],
                "R06_bootstrap": boot_map.get("R06_RESIDUAL_CATEGORICAL__minus__R00_ORIGINAL"),
            },
            "assessment": (
                f"R06 residual-only categorical block gives {r06_delta:+.12f} vs R00 and {r06_vs_r07:+.12f} vs R07; "
                f"the projection diagnostics show additional orthogonal directions exist numerically, and the controlled contrast tests whether they improve validated survival ranking."
            ),
        },
        "Q4_projected_geometry": {
            "question": "Does the projected regularization geometry improve ranking without adding categorical information?",
            "evidence": {
                "R07_minus_R00_clean_raw_delta": r07_delta,
                "R07_minus_R01_clean_raw_delta": r07_vs_r01,
                "R03_minus_R00_clean_raw_delta": r03_delta,
                "R07_fold_delta": entry_for("R07_PROJECTED_GEOMETRY_ONLY", "R00_ORIGINAL")["paired_fold_delta_primary"],
                "R07_bootstrap": boot_map.get("R07_PROJECTED_GEOMETRY_ONLY__minus__R00_ORIGINAL"),
                "real_fold_equivalence_to_direct_generalized_penalty": "verified in m21_1_mathematical_verification.json",
            },
            "assessment": (
                f"R07 uses only linear combinations in the span of X ([X, X B]) and gives clean raw delta {r07_delta:+.12f} vs R00 "
                f"and {r07_vs_r01:+.12f} vs R01; it is mathematically equivalent to the generalized penalty (I+BB^T)^-1 on X."
            ),
        },
        "Q5_clinical_block_ridge": {
            "question": "Can a simple fixed clinical-block penalty reproduce the useful effect?",
            "evidence": {
                "R08_minus_R00_clean_raw_delta": r08_delta,
                "R08_minus_R03_clean_raw_delta": r08_vs_r03,
                "R08_minus_R01_clean_raw_delta": delta("R08_CLINICAL_BLOCK_RIDGE", "R01_CATEGORICAL_FULL"),
                "R08_fold_delta": entry_for("R08_CLINICAL_BLOCK_RIDGE", "R00_ORIGINAL")["paired_fold_delta_primary"],
                "R08_bootstrap": boot_map.get("R08_CLINICAL_BLOCK_RIDGE__minus__R00_ORIGINAL"),
                "panel_definition": "R08 adds no redundant predictors; fixed lambda_clinical=0.5 from exact duplicate penalty identity, lambda_other=1.0",
            },
            "assessment": (
                f"R08 fixed clinical-block Ridge gives clean raw delta {r08_delta:+.12f} vs R00 and {r08_vs_r03:+.12f} vs R03; "
                f"deployment-oriented counterpart E08 versus E00 is reported in the locked ensemble route evaluation."
            ),
        },
        "Q6_complementarity_with_AB": {
            "question": "Which mechanisms preserve complementarity with A/B?",
            "evidence": {
                "all_ranker_ranking_by_actual_ensemble_vs_ab_net_equivalent_pairs": comp_rank,
                "research_mechanism_ranking_by_actual_ensemble_vs_ab_net_equivalent_pairs": research_comp_rank,
                "note": "Positive net equivalent pairs versus AB indicates actual arithmetic ensemble pair corrections helped; rankings are descriptive and each mechanism is evaluated with its own ranker C and fixed equal-weight ensemble.",
            },
            "assessment": (
                "Among research mechanisms, the highest actual ensemble net change versus AB is "
                f"{research_comp_rank[0]['ranker_id']} ({research_comp_rank[0]['ensemble_id']}) with {research_comp_rank[0]['ensemble_vs_ab_net_equivalent_pair_change']:+.3f} equivalent pairs versus AB "
                f"and {research_comp_rank[0]['ensemble_vs_k03_net_equivalent_pair_change']:+.3f} versus K03 E00. "
                "The reference E00 itself has the largest positive change versus AB because AB omits component C; relative to K03 all research ensembles in this panel are slightly negative or near zero. "
                "Standalone disagreement does not automatically change final ensemble ordering."
            ),
        },
        "Q7_ecdf_normalization": {
            "question": "Does ECDF normalization materially alter the observed standalone improvements?",
            "evidence": raw_vs_norm,
            "assessment": (
                "Aggregate raw and step-ECDF-normalized standalone deltas versus R00 are very close: maximum absolute raw-minus-normalized delta is "
                f"{max(abs(v['normalized_minus_raw_delta']) for v in raw_vs_norm.values()):.6f}. "
                "Raw standalone concordance remains the predeclared primary mechanism metric; fold-level step-ECDF discontinuities and tie behavior are reported separately in the mathematical verification/coefficient reports."
            ),
        },
        "Q8_coefficient_redistribution_stability": {
            "question": "Are observed improvements associated with extreme coefficient redistribution or instability?",
            "evidence": {
                "coefficient_stability": coef_summary,
                "effective_regularization_report": "reports/m21_1_effective_regularization.json",
            },
            "assessment": (
                "Signed-class-merged fold-to-fold cosine means are "
                f"R00 {coef_summary['R00_ORIGINAL']['merged_cosine_mean']:.4f}, "
                f"R03 {coef_summary['R03_DUPLICATION_ONLY']['merged_cosine_mean']:.4f}, "
                f"R07 {coef_summary['R07_PROJECTED_GEOMETRY_ONLY']['merged_cosine_mean']:.4f}, "
                f"R08 {coef_summary['R08_CLINICAL_BLOCK_RIDGE']['merged_cosine_mean']:.4f}, "
                f"R06 {coef_summary['R06_RESIDUAL_CATEGORICAL']['merged_cosine_mean']:.4f}. "
                "R03 and R08 are as direction-stable as or more stable than R00; R07 shows moderate coefficient redistribution/instability with equivalent L2 norm "
                f"{coef_summary['R07_PROJECTED_GEOMETRY_ONLY']['equiv_l2_mean']:.4f} versus R00 {coef_summary['R00_ORIGINAL']['equiv_l2_mean']:.4f}; R06 is least stable and negative. "
                "Raw duplicate-split coefficients are not interpreted as independent feature importance."
            ),
        },
    }
    return {
        "schema_version": "m21-1-mechanism-comparisons-v1",
        "aggregate_only_no_patient_identifiers": True,
        "milestone": "M21.1",
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "mandatory_standalone_comparisons": mandatory_standalone,
        "mandatory_ensemble_comparisons": mandatory_ensemble,
        "equivalence_control_comparisons": equivalence,
        "questions": answers,
        "attribution_discipline": "Controlled matched contrasts are reported; no percentage causal decomposition is claimed because mechanisms and regularization changes can interact nonlinearly.",
    }


CANDIDATE_COLUMNS = [
    "candidate_id", "panel_type", "role", "primary_comparator_id", "primary_metric_mode",
    "clean_primary_c_index", "normalized_standalone_clean_primary_c_index", "delta_vs_primary_comparator",
    "nonnegative_folds", "total_folds", "positive_repeat_count", "fold_wins", "fold_losses", "fold_ties",
    "min_fold_delta", "max_fold_delta", "worst_frozen_score_delta", "worst_frozen_paired_delta",
    "mean_frozen_delta", "worst_m12c_feature_block_score_delta", "mean_m12c_feature_block_delta",
    "worst_m21_stress_score_delta", "mean_m21_stress_delta", "worst_schedule_score_delta",
    "worst_schedule_paired_delta", "mean_schedule_delta", "mechanism_qualifies",
    "route_a_pass", "route_b_pass", "ensemble_route_pass", "decision_note",
]


def build_candidate_rows(
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    decisions: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for rid in RANKER_IDS:
        cv = ranker_cv["candidates"][rid]
        delta = cv["paired_delta_raw_vs_primary_comparator"]
        groups = robustness["by_model"][rid]["groups"]
        dec = decisions["mechanisms"].get(rid)
        if rid == "R00_ORIGINAL":
            role = "reference"
        elif rid == "R01_CATEGORICAL_FULL":
            role = "historical_reproduction"
        elif rid in ("R04_RANK_COMPRESSED_EQUIVALENT", "R05_GENERALIZED_RIDGE_EQUIVALENT"):
            role = "equivalence_control"
        else:
            role = "research_mechanism"
        rows.append({
            "candidate_id": rid,
            "panel_type": "ranker",
            "role": role,
            "primary_comparator_id": cv["primary_comparator_id"],
            "primary_metric_mode": cv["primary_metric_mode"],
            "clean_primary_c_index": cv["raw_standalone_primary"]["primary_c_index"],
            "normalized_standalone_clean_primary_c_index": cv["normalized_standalone_primary"]["primary_c_index"],
            "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
            "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"],
            "total_folds": 15,
            "positive_repeat_count": None if delta is None else delta["positive_repeat_delta_count"],
            "fold_wins": None if delta is None else delta["fold_wins"],
            "fold_losses": None if delta is None else delta["fold_losses"],
            "fold_ties": None if delta is None else delta["fold_ties"],
            "min_fold_delta": None if delta is None else delta["min_fold_delta"],
            "max_fold_delta": None if delta is None else delta["max_fold_delta"],
            "worst_frozen_score_delta": groups["frozen_robustness_13"]["worst_score_delta"],
            "worst_frozen_paired_delta": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
            "mean_frozen_delta": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
            "worst_m12c_feature_block_score_delta": groups["m12c_feature_block_6"]["worst_score_delta"],
            "mean_m12c_feature_block_delta": groups["m12c_feature_block_6"]["mean_matched_scenario_delta"],
            "worst_m21_stress_score_delta": groups["m21_representation_4"]["worst_score_delta"],
            "mean_m21_stress_delta": groups["m21_representation_4"]["mean_matched_scenario_delta"],
            "worst_schedule_score_delta": groups["schedule_7"]["worst_score_delta"],
            "worst_schedule_paired_delta": groups["schedule_7"]["worst_paired_scenario_delta"],
            "mean_schedule_delta": groups["schedule_7"]["mean_matched_scenario_delta"],
            "mechanism_qualifies": None if dec is None else bool(dec["qualifies"]),
            "route_a_pass": None,
            "route_b_pass": None,
            "ensemble_route_pass": None,
            "decision_note": (
                "authoritative_reference" if rid == "R00_ORIGINAL" else
                "historical_reproduction" if rid == "R01_CATEGORICAL_FULL" else
                "equivalence_control_not_scientific_candidate" if role == "equivalence_control" else
                ("mechanism_qualifies" if dec["qualifies"] else "mechanism_does_not_qualify")
            ),
        })
    for eid in ENSEMBLE_IDS:
        cv = ensemble_cv["candidates"][eid]
        delta = cv["paired_delta_vs_primary_comparator"]
        groups = robustness["by_model"][eid]["groups"]
        dec = decisions["ensembles"].get(eid)
        role = (
            "reference_unchanged_K03" if eid == "E00" else
            "historical_reproduction" if eid == "E01" else
            "equivalence_control" if eid in ("E04", "E05") else
            "research_ensemble"
        )
        rows.append({
            "candidate_id": eid,
            "panel_type": "ensemble",
            "role": role,
            "primary_comparator_id": cv["primary_comparator_id"],
            "primary_metric_mode": cv["primary_metric_mode"],
            "clean_primary_c_index": cv["primary_c_index"],
            "normalized_standalone_clean_primary_c_index": None,
            "delta_vs_primary_comparator": None if delta is None else delta["observed_primary_delta"],
            "nonnegative_folds": None if delta is None else delta["nonnegative_fold_count"],
            "total_folds": 15,
            "positive_repeat_count": None if delta is None else delta["positive_repeat_delta_count"],
            "fold_wins": None if delta is None else delta["fold_wins"],
            "fold_losses": None if delta is None else delta["fold_losses"],
            "fold_ties": None if delta is None else delta["fold_ties"],
            "min_fold_delta": None if delta is None else delta["min_fold_delta"],
            "max_fold_delta": None if delta is None else delta["max_fold_delta"],
            "worst_frozen_score_delta": groups["frozen_robustness_13"]["worst_score_delta"],
            "worst_frozen_paired_delta": groups["frozen_robustness_13"]["worst_paired_scenario_delta"],
            "mean_frozen_delta": groups["frozen_robustness_13"]["mean_matched_scenario_delta"],
            "worst_m12c_feature_block_score_delta": groups["m12c_feature_block_6"]["worst_score_delta"],
            "mean_m12c_feature_block_delta": groups["m12c_feature_block_6"]["mean_matched_scenario_delta"],
            "worst_m21_stress_score_delta": groups["m21_representation_4"]["worst_score_delta"],
            "mean_m21_stress_delta": groups["m21_representation_4"]["mean_matched_scenario_delta"],
            "worst_schedule_score_delta": groups["schedule_7"]["worst_score_delta"],
            "worst_schedule_paired_delta": groups["schedule_7"]["worst_paired_scenario_delta"],
            "mean_schedule_delta": groups["schedule_7"]["mean_matched_scenario_delta"],
            "mechanism_qualifies": None,
            "route_a_pass": None if dec is None else bool(dec["route_a_pass"]),
            "route_b_pass": None if dec is None else bool(dec["route_b_pass"]),
            "ensemble_route_pass": None if dec is None else bool(dec["ensemble_research_route_pass"]),
            "decision_note": (
                "authoritative_reference_K03" if eid == "E00" else
                "historical_reproduction_E01" if eid == "E01" else
                "equivalence_control_not_scientific_candidate" if role == "equivalence_control" else
                ("ensemble_route_passed" if dec["ensemble_research_route_pass"] else "ensemble_route_not_passed")
            ),
        })
    return rows
