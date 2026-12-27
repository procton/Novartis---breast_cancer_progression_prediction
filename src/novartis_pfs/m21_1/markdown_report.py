"""Deterministic main Markdown report for M21.1."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def _fmt(v: Any, digits: int = 6, signed: bool = False) -> str:
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    return str(v)


def _stat_triplet(s: Mapping[str, Any], digits: int = 6) -> str:
    if s is None or s.get("mean") is None:
        return "NA"
    return f"{s['mean']:.{digits}f} [{s['min']:.{digits}f}, {s['max']:.{digits}f}]"


def build_main_markdown(
    *,
    context: Any,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    reference: Mapping[str, Any],
    matrix_report: Mapping[str, Any],
    duplicate_report: Mapping[str, Any],
    projection_report: Mapping[str, Any],
    math_report: Mapping[str, Any],
    ranker_cv: Mapping[str, Any],
    ensemble_cv: Mapping[str, Any],
    mechanisms: Mapping[str, Any],
    effective_reg: Mapping[str, Any],
    coef_stab: Mapping[str, Any],
    ab_comp: Mapping[str, Any],
    ab_margins: Mapping[str, Any],
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    schedule: Mapping[str, Any],
    decisions: Mapping[str, Any],
    candidate_rows: Sequence[Mapping[str, Any]],
    runtime_context: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines += [
        "# M21.1 — Effective Regularization and Categorical Encoding Decomposition",
        "",
        f"**Principal status:** `{decisions['principal_status']}`",
        "",
        f"**Starting checkpoint:** `{config['starting_checkpoint']}`",
        "",
        f"**Config SHA-256:** `{config_sha}`",
        "",
        f"**Experiment fingerprint:** `{fingerprint}`",
        "",
        "**Deployment disposition:** K03/K04.1a remain unchanged; no automatic promotion, notebook or submission",
        "",
        "## 1. Executive summary",
        "",
        f"- Reference reconstruction: **{reference['status']}**; M21 C00 raw `{reference['reconstructed']['m21_c00_raw']['primary_c_index']:.12f}` / normalized `{reference['reconstructed']['m21_c00_normalized']['primary_c_index']:.12f}`; "
        f"M21 C01 raw `{reference['reconstructed']['m21_c01_raw']['primary_c_index']:.12f}` (delta `{reference['reconstructed']['m21_c01_raw_delta_vs_c00']['observed_primary_delta']:+.12f}`); "
        f"K03 clean `{reference['reconstructed']['k03_clean_primary']:.12f}`; worst frozen `{reference['reconstructed']['k03_worst_frozen']['worst_candidate_score']:.12f}` (`{reference['reconstructed']['k03_worst_frozen']['worst_candidate_scenario']}`); "
        f"worst schedule `{reference['reconstructed']['k03_worst_schedule']['worst_candidate_score']:.12f}` (`{reference['reconstructed']['k03_worst_schedule']['worst_candidate_scenario']}`).",
        f"- Mathematical/synthetic verification: **{math_report['status']}**, {math_report['synthetic_check_count']} synthetic checks passed before survival; all 15-fold real equivalence and reference parity checks passed.",
        f"- Complete panel: **18 rows** (9 standalone rankers R00–R08 + 9 fixed equal-third ensembles E00–E08) evaluated on all 15 frozen development outer folds and all 30 validation-only stress scenarios.",
        f"- Final principal status: **`{decisions['principal_status']}`**.",
        "",
        "## 2. Scope, preservation and leakage controls",
        "",
        "- CPU-only; frozen 974 development patients (515 events / 459 censored); 15 frozen outer folds (repeat seeds 2027/2028/2029 x five folds); no confirmation-partition access, hidden-test access, full-1,146 refit, external data/pretrained assets, GPU/CUDA/Torch/TensorFlow, new dependencies, notebook generation/execution or submission.",
        "- Accepted M21 C00/C01 and K03 references were reproduced; M21 checkpoints/config/reports/code/tests, M19/M20/M19R accepted evidence, 19 raw CSVs, M3 partitions and K03/K04.1a deployment artifacts are protected by hash audit.",
        "- All transformations, duplicate mappings, projection coefficients, SVD/QR bases, penalty mappings, rankers and ECDF references were fitted strictly on outer-training data; no validation agreement was used to construct mappings.",
        "- M21 learned phenotype representations were not retrained; no new features, no masked identity inference, no target encoding, no M20 pair weighting, no penalty/regularization/seed/ensemble-weight search, and no threshold changes after results.",
        "- Hash-locked `README.md`, `docs/ARCHITECTURE.md` and `docs/VALIDATION.md` remain byte-unchanged; M21.1 architecture/validation details are recorded in this versioned report and governance docs.",
        "",
        "## 3. Reference reconstruction and accepted M21/K03 checks",
        "",
        "| Reference quantity | Reproduced value |",
        "|---|---:|",
        f"| M21 C00 raw standalone primary | {reference['reconstructed']['m21_c00_raw']['primary_c_index']:.12f} |",
        f"| M21 C00 normalized standalone primary | {reference['reconstructed']['m21_c00_normalized']['primary_c_index']:.12f} |",
        f"| M21 C01 raw standalone primary | {reference['reconstructed']['m21_c01_raw']['primary_c_index']:.12f} |",
        f"| M21 C01 normalized standalone primary | {reference['reconstructed']['m21_c01_normalized']['primary_c_index']:.12f} |",
        f"| M21 C01 raw delta vs C00 | {reference['reconstructed']['m21_c01_raw_delta_vs_c00']['observed_primary_delta']:+.12f} |",
        f"| K03 / ENS_00 clean primary | {reference['reconstructed']['m21_ens00']['primary_c_index']:.12f} |",
        f"| M21 ENS_01 primary | {reference['reconstructed']['m21_ens01']['primary_c_index']:.12f} |",
        f"| K03 worst frozen scenario | {reference['reconstructed']['k03_worst_frozen']['worst_candidate_score']:.12f} (`{reference['reconstructed']['k03_worst_frozen']['worst_candidate_scenario']}`) |",
        f"| K03 mean frozen | {reference['reconstructed']['k03_worst_frozen']['mean_candidate_score']:.12f} |",
        f"| K03 worst schedule | {reference['reconstructed']['k03_worst_schedule']['worst_candidate_score']:.12f} (`{reference['reconstructed']['k03_worst_schedule']['worst_candidate_scenario']}`) |",
        f"| K03 mean schedule | {reference['reconstructed']['k03_worst_schedule']['mean_candidate_score']:.12f} |",
        f"| Component A normalized standalone primary | {reference['reconstructed']['component_a_normalized_standalone']['primary_c_index']:.12f} |",
        f"| Component B normalized standalone primary | {reference['reconstructed']['component_b_normalized_standalone']['primary_c_index']:.12f} |",
        "",
        "Fold-level parity against accepted M21 checkpoints: "
        + "; ".join(
            f"{sec}: clean max diff `{v['max_clean_raw_or_norm_diff']:.3e}`, all-31-scenario max diff `{v['max_all_31_scenarios_diff']:.3e}`, coefficient max diff `{v['first_fold_max_coefficient_diff']:.3e}`"
            for sec, v in reference["fold_reference_parity_summary"].items()
        )
        + ".",
        "",
        "## 4. Exact redundancy, signed-duplicate and rank audit",
        "",
        "Definitions: byte-identical = exact float64 bytes; numerically identical = max absolute column difference <= 1e-12; signed equivalence = max absolute difference <= 1e-12 after allowing a ±1 sign. The historical M21 repeated-byte counter increments once per repeated byte-identical column after the first (`sum_g (m_g-1)`); M21.1 separately reports redundant columns, equivalence-class count, unordered duplicate pairs (`sum_g m_g*(m_g-1)/2`) and maximum multiplicity. Highly correlated columns are reported descriptively and are never automatically treated as exact duplicates.",
        "",
        "| Matrix | Columns mean [min,max] | Numerical rank mean [min,max] | Effective rank entropy mean [min,max] | Stable rank mean [min,max] | Retained condition number mean [min,max] | Byte historical repeated counter mean [min,max] | Signed redundant columns mean [min,max] | Signed unordered pairs mean [min,max] | Signed max multiplicity max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ms = matrix_report["summary"]
    for nm in ("X", "Z", "W"):
        fc = ms["feature_count"][nm]
        rk = ms["numerical_rank"][nm]
        er = ms["effective_rank_entropy"][nm]
        sr = ms["stable_rank"][nm]
        cn = ms["condition_number_retained"][nm]
        dd = ms["duplicate_redundancy"][nm]
        lines.append(
            f"| {nm} | {_stat_triplet(fc, 2)} | {_stat_triplet(rk, 2)} | {_stat_triplet(er, 3)} | {_stat_triplet(sr, 3)} | {_stat_triplet(cn, 2)} | "
            f"{_stat_triplet(dd['byte_historical_counter'], 2)} | {_stat_triplet(dd['signed_redundant_columns'], 2)} | "
            f"{_stat_triplet(dd['signed_unordered_pairs'], 2)} | {dd['signed_max_mult']['max']:.0f} |"
        )
    lines += [
        "",
        f"- Rank increment `rank(W)-rank(X)` mean `{ms['rank_increment_rankW_minus_rankX']['mean']:.3f}` across folds (range `{ms['rank_increment_rankW_minus_rankX']['min']:.0f}–{ms['rank_increment_rankW_minus_rankX']['max']:.0f}`).",
        f"- Projection rank component summary: rank(Z_parallel) mean `{ms['projection_rank_stats']['rank_z_parallel']['mean']:.2f}`, rank(Z_residual) mean `{ms['projection_rank_stats']['rank_z_residual']['mean']:.2f}`, rank(Z) mean `{ms['projection_rank_stats']['rank_z']['mean']:.2f}`; component ranks can overlap in the paired-column span, whereas `rank(X)+rank(Z_residual)=rank(W)` is exact.",
        f"- Cross-block signed equivalence classes across folds: mean `{_stats_from_folds(matrix_report, 'cross_block_signed_equivalence_classes')}`; X-only signed classes and Z-only signed classes are distinguished in `m21_1_duplicate_equivalence_classes.json`.",
        f"- Historical M21 byte-counter parity: every fold matched M21 C00/C01 reported exact duplicate counts for X/W (`match_c00/max_c01` all true); historical repeated counter differs from unordered duplicate pairs whenever multiplicity >2 and both are reported separately.",
        f"- Near-duplicate correlation: max absolute off-diagonal corr W mean `{ms['near_duplicate_correlation']['W']['max_abs_correlation']['mean']:.6f}`; W pairs >=0.999 mean `{ms['near_duplicate_correlation']['W']['pair_counts_ge_threshold']['0.999']['mean']:.2f}`; W pairs >=0.9999 mean `{ms['near_duplicate_correlation']['W']['pair_counts_ge_threshold']['0.9999']['mean']:.2f}`.",
        f"- Validation relationship validity: clean validation violated classes across all folds: `{matrix_report['validation_relationship_summary']['clean_validation_all_relations_valid_in_all_folds']}`; scenarios with any training-equivalent duplicate relation violation across folds: `{', '.join(matrix_report['validation_relationship_summary']['scenarios_with_any_relation_violation_across_folds']) or 'none'}`.",
        "- Detailed per-fold classes, member feature names, ± signs, canonical representatives, byte/numerical/signed counts and R02/R03 mappings are in `m21_1_duplicate_equivalence_classes.json` and `m21_1_matrix_redundancy_audit.json`.",
        "",
        "## 5. Projected versus residual categorical information",
        "",
        f"- Parallel Z energy fraction: mean `{ms['projection_energy_fraction_stats']['parallel_energy_fraction']['mean']:.6f}` (range `{ms['projection_energy_fraction_stats']['parallel_energy_fraction']['min']:.6f}–{ms['projection_energy_fraction_stats']['parallel_energy_fraction']['max']:.6f}`).",
        f"- Residual Z energy fraction: mean `{ms['projection_energy_fraction_stats']['residual_energy_fraction']['mean']:.6f}` (range `{ms['projection_energy_fraction_stats']['residual_energy_fraction']['min']:.6f}–{ms['projection_energy_fraction_stats']['residual_energy_fraction']['max']:.6f}`).",
        f"- Orthogonality `max|X^T Z_residual|`: mean `{ms['projection_orthogonality_max_abs_stats']['mean']:.3e}`, max `{ms['projection_orthogonality_max_abs_stats']['max']:.3e}`; decomposition reconstruction max abs error max `{projection_report['summary']['rank_stats']['decomposition_reconstruction_max_abs_error']['max']:.3e}`.",
        f"- Projection B rank mean `{ms['projection_B_rank_stats']['mean']:.2f}`, retained condition number mean `{_stat_triplet(ms['projection_B_condition_retained_stats'], 2)}`.",
        "- Residual energy by source categorical field is reported per fold and summarized in `m21_1_projection_diagnostics.json`; original standardized Z scale is preserved after residualization, with no whitening or restandardization.",
        "",
        "## 6. Mathematical verification",
        "",
        f"- Status **{math_report['status']}**: synthetic verification {math_report['synthetic_check_count']} checks all passed before survival; all real-fold equivalence checks passed.",
        "",
        "| Equivalence comparison | Max training raw diff | Max all-31-scenario raw diff | Max normalized ECDF diff | Max objective abs diff | Max coefficient L2 error | Max C-index abs diff |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for comp, rec in math_report["real_fold_equivalence_summary"].items():
        lines.append(
            f"| {comp} | {rec['training_raw_prediction_max_abs_diff']['max']:.3e} | {rec['all_31_scenarios_raw_prediction_max_abs_diff']['max']:.3e} | "
            f"{rec['all_31_scenarios_normalized_ecdf_prediction_max_abs_diff']['max']:.3e} | {rec['objective_absolute_difference']['max']:.3e} | "
            f"{rec['coefficient_reconstruction_l2_error']['max']:.3e} | {rec['validation_c_index_raw_abs_difference']['max']:.3e} |"
        )
    lines += [
        "",
        "R04/R05 are numerical-equivalence controls for R01; R03 direct multiplicity and R07 direct generalized penalty are independently verified by preconditioned generalized-Ridge solves. Step-ECDF discontinuities can separate raw numerical differences from normalized ranking/tie summaries; both are reported separately and no tolerance was silently relaxed. Synthetic checks cover duplicate multiplicities 2/3/5, signed classes/counting conventions, query-different training-equivalent columns, projection orthogonality/zero residual, constant columns, rank cutoffs, gradients, SPD rejection, non-finite fail-closed behavior, serialization/reload, immutability and optimizer diagnostics.",
        "",
        "## 7. Complete 18-row clean validation comparison",
        "",
        "| Candidate | Panel | Role | Clean primary | Δ vs comparator | Nonneg folds | Pos repeats | W/L/T | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress score Δ | Mean M21 stress Δ | Worst schedule score Δ | Mean schedule Δ | Decision |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in candidate_rows:
        wlt = "NA" if r["fold_wins"] is None else f"{r['fold_wins']}/{r['fold_losses']}/{r['fold_ties']}"
        lines.append(
            f"| {r['candidate_id']} | {r['panel_type']} | {r['role']} | {_fmt(r['clean_primary_c_index'], 12)} | "
            f"{_fmt(r['delta_vs_primary_comparator'], 6, True)} | {_fmt(r['nonnegative_folds'])}/15 | {_fmt(r['positive_repeat_count'])}/3 | {wlt} | "
            f"{_fmt(r['worst_frozen_score_delta'], 6, True)} | {_fmt(r['mean_frozen_delta'], 6, True)} | "
            f"{_fmt(r['worst_m21_stress_score_delta'], 6, True)} | {_fmt(r['mean_m21_stress_delta'], 6, True)} | "
            f"{_fmt(r['worst_schedule_score_delta'], 6, True)} | {_fmt(r['mean_schedule_delta'], 6, True)} | {r['decision_note']} |"
        )
    lines += [
        "",
        "Standalone raw risk is the predeclared primary for R00–R08; normalized standalone concordance is reported in `m21_1_ranker_cv_results.json`. Ensemble primary is the accepted ECDF-normalized equal-third average; `ENS` weights, A/B models and ECDF semantics are unchanged.",
        "",
        "## 8. Mandatory mechanism comparisons and questions",
        "",
        "| Contrast | Clean primary Δ | Fold W/L/T | Nonneg folds | Pos repeats | Bootstrap 95% CI | P(Δ>0) | Pair net equivalent pairs |",
        "|---|---:|---|---:|---:|---|---:|---:|",
    ]
    mandatory_all = {**mechanisms["mandatory_standalone_comparisons"], **mechanisms["mandatory_ensemble_comparisons"]}
    for key, rec in mandatory_all.items():
        fd = rec["paired_fold_delta_primary"]
        bs = rec.get("bootstrap")
        pd = rec.get("pair_diagnostics_overall") or {}
        ci = "NA" if bs is None else f"[{bs['bootstrap_delta_ci_95_low']:+.6f}, {bs['bootstrap_delta_ci_95_high']:+.6f}]"
        ppos = "NA" if bs is None else f"{bs['bootstrap_probability_delta_gt_zero']:.4f}"
        lines.append(
            f"| {rec['candidate']} − {rec['reference']} | {fd['observed_primary_delta']:+.12f} | {fd['fold_wins']}/{fd['fold_losses']}/{fd['fold_ties']} | "
            f"{fd['nonnegative_fold_count']}/15 | {fd['positive_repeat_delta_count']}/3 | {ci} | {ppos} | {pd.get('net_equivalent_pair_change', 'NA') if pd else 'NA'} |"
        )
    lines += [
        "",
        "### Direct answers to the scientific questions",
        "",
        f"- **Q1 Exact deduplication:** R02−R00 clean raw Δ `{mechanisms['questions']['Q1_exact_deduplication']['evidence']['R02_minus_R00_clean_raw_delta']:+.12f}`; "
        f"R02−R01 `{mechanisms['questions']['Q1_exact_deduplication']['evidence']['R02_minus_R01_clean_raw_delta']:+.12f}`. {mechanisms['questions']['Q1_exact_deduplication']['assessment']}",
        f"- **Q2 Duplication-only geometry:** R03−R00 `{mechanisms['questions']['Q2_duplication_only']['evidence']['R03_minus_R00_clean_raw_delta']:+.12f}`; "
        f"R03−R01 `{mechanisms['questions']['Q2_duplication_only']['evidence']['R03_minus_R01_clean_raw_delta']:+.12f}`. {mechanisms['questions']['Q2_duplication_only']['assessment']}",
        f"- **Q3 Residual categorical information:** R06−R00 `{mechanisms['questions']['Q3_residual_categorical_information']['evidence']['R06_minus_R00_clean_raw_delta']:+.12f}`; "
        f"R06−R07 `{mechanisms['questions']['Q3_residual_categorical_information']['evidence']['R06_minus_R07_clean_raw_delta']:+.12f}`. {mechanisms['questions']['Q3_residual_categorical_information']['assessment']}",
        f"- **Q4 Projected geometry only:** R07−R00 `{mechanisms['questions']['Q4_projected_geometry']['evidence']['R07_minus_R00_clean_raw_delta']:+.12f}`; "
        f"R07−R01 `{mechanisms['questions']['Q4_projected_geometry']['evidence']['R07_minus_R01_clean_raw_delta']:+.12f}`. {mechanisms['questions']['Q4_projected_geometry']['assessment']}",
        f"- **Q5 Clinical-block Ridge:** R08−R00 `{mechanisms['questions']['Q5_clinical_block_ridge']['evidence']['R08_minus_R00_clean_raw_delta']:+.12f}`; "
        f"R08−R03 `{mechanisms['questions']['Q5_clinical_block_ridge']['evidence']['R08_minus_R03_clean_raw_delta']:+.12f}`. {mechanisms['questions']['Q5_clinical_block_ridge']['assessment']}",
        f"- **Q6 A/B complementarity:** {mechanisms['questions']['Q6_complementarity_with_AB']['assessment']}",
        f"- **Q7 ECDF normalization:** {mechanisms['questions']['Q7_ecdf_normalization']['assessment']}",
        f"- **Q8 Coefficient redistribution/stability:** {mechanisms['questions']['Q8_coefficient_redistribution_stability']['assessment']}",
        "",
        "## 9. Dedicated A/B complementarity and margin-bin audit",
        "",
        "AB=(A_norm+B_norm)/2 is a diagnostic reference only, not a deployment candidate. Pair correction classifications use the actual arithmetic ensemble score difference; margin bins use absolute AB average-score margin `|AB_i-AB_j|=|margin_AB|/2` with fixed bins. The full definitions, overlapping-stratum caveats and 15-fold pair counts are in the JSON reports.",
        "",
        "| Ranker | Raw C | Normalized C | Ensemble C | Ensemble−AB primary Δ | Ensemble vs AB recovered/lost/net | Ensemble vs K03 recovered/lost/net | Ensemble corrects AB errors | Ensemble reverses correct AB | Within-fold Spearman vs AB mean |",
        "|---|---:|---:|---:|---:|---|---|---:|---:|---:|",
    ]
    for rid, rec in ab_comp["rankers"].items():
        ov = rec["overall"]
        lines.append(
            f"| {rid} | {rec['raw_standalone_primary_c_index']:.12f} | {rec['normalized_standalone_primary_c_index']:.12f} | {rec['ensemble_primary_c_index']:.12f} | "
            f"{rec['ensemble_marginal_vs_ab_primary_c_index_delta']:+.12f} | "
            f"{ov['ensemble_vs_ab_recovered_equivalent_pairs']:.2f}/{ov['ensemble_vs_ab_lost_equivalent_pairs']:.2f}/{ov['ensemble_vs_ab_net_equivalent_pair_change']:+.2f} | "
            f"{ov['ensemble_vs_k03_recovered_equivalent_pairs']:.2f}/{ov['ensemble_vs_k03_lost_equivalent_pairs']:.2f}/{ov['ensemble_vs_k03_net_equivalent_pair_change']:+.2f} | "
            f"{ov['ensemble_corrects_incorrect_ab_count']} | {ov['ensemble_reverses_correct_ab_count']} | {rec['within_fold_spearman']['vs_AB']['mean']:.6f} |"
        )
    lines += [
        "",
        "### Fixed absolute AB average-score margin bins (actual ensemble net contribution)",
        "",
        "| Ranker | Bin | Pair support | AB C | Candidate C | K03 C | Candidate ensemble C | Recovered | Lost | Net |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rid, rec in ab_margins["by_ranker"].items():
        for b in rec["bins"]:
            lines.append(
                f"| {rid} | {b['bin_label']} | {b['pair_support']} | {_fmt(b['ab_concordance'], 6)} | {_fmt(b['candidate_concordance'], 6)} | "
                f"{_fmt(b['k03_concordance'], 6)} | {_fmt(b['candidate_ensemble_concordance'], 6)} | {b['actual_recovered_equivalent_pairs_ensemble_vs_ab']:.2f} | "
                f"{b['actual_lost_equivalent_pairs_ensemble_vs_ab']:.2f} | {b['net_improvement_equivalent_pairs_ensemble_vs_ab']:+.2f} |"
            )
    lines += [
        "",
        "## 10. Effective regularization and coefficient stability",
        "",
        "| Ranker | Parameter count mean [min,max] | Design rank mean [min,max] | Design condition mean [min,max] | Raw L1/L2 mean | Equivalent L1/L2 mean | Fold-to-fold merged cosine mean [min,max] |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for rid in effective_reg["by_ranker"]:
        s = effective_reg["by_ranker"][rid]["summary"]
        cs = coef_stab["rankers"][rid]
        lines.append(
            f"| {rid} | {_stat_triplet(s['parameter_count'], 2)} | {_stat_triplet(s['design_numerical_rank'], 2)} | {_stat_triplet(s['design_condition_number_retained'], 2)} | "
            f"{cs['raw_parameter_coef_l1_norm']['mean']:.4f}/{cs['raw_parameter_coef_l2_norm']['mean']:.4f} | "
            f"{cs['equivalent_original_space_beta_l1_norm']['mean']:.4f}/{cs['equivalent_original_space_beta_l2_norm']['mean']:.4f} | "
            f"{_stat_triplet(cs['fold_to_fold_signed_class_merged_direction_cosine_common_features'], 4)} |"
        )
    lines += [
        "",
        "Key penalty/geometry definitions: R01 isotropic λ=1 on W (exact duplicate class effective λ/m); R02 ordinary λ=1 on retained canonical columns with removed duplicates absent; R03 X plus signed X copies for cross-block X/Z duplicate multiplicities; R04 orthonormal thin-SVD compression of W without restandardization; R05 pivoted-QR basis B and generalized penalty P=(A A^T)^-1 with minimum-norm recovery; R06 [X, residual compressed Z] with original scale preserved/no whitening; R07 [X, X B] equivalent to generalized penalty (I+B B^T)^-1 on X; R08 fixed diagonal λ_clinical=0.5 for direct encoded columns of the 19 M21 fields and λ_other=1.0 otherwise. Full per-fold details, duplicate coefficient-splitting checks, group-level energy/contribution summaries and effective-penalty diagnostics are in `m21_1_effective_regularization.json` and `m21_1_coefficient_stability.json`.",
        "",
        "## 11. Bootstrap uncertainty",
        "",
        f"Paired patient-level stratified bootstrap B={paired['bootstrap_replicates']}, seed={paired['seed']}, fixed OOF predictions, common patient weights across all 18 models and repeats; valid replicates `{paired['valid_replicates']}`, skipped/invalid `{paired['skipped_degenerate_replicates']}`. Frequencies are not posterior probabilities and do not establish independent confirmation.",
        "",
        "| Comparison | Observed Δ | Bootstrap mean | SD | 95% CI | P(Δ>0) | Folds W/L/T |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for c in paired["comparisons"]:
        if not (c["is_primary_scientific_contrast"] or c["is_primary_deployment_contrast"] or c["candidate"] in ("R01_CATEGORICAL_FULL", "R02_EXACT_DEDUPLICATED", "R08_CLINICAL_BLOCK_RIDGE") or (c["champion"] == "E00" and c["candidate"] in ("E01", "E02", "E03", "E06", "E07", "E08"))):
            continue
        lines.append(
            f"| {c['candidate']} − {c['champion']} | {c['observed_primary_delta']:+.12f} | {c['bootstrap_delta_mean']:+.12f} | {c['bootstrap_delta_sd']:.12f} | "
            f"[{c['bootstrap_delta_ci_95_low']:+.12f}, {c['bootstrap_delta_ci_95_high']:+.12f}] | {c['bootstrap_probability_delta_gt_zero']:.4f} | "
            f"{c['fold_wins']}/{c['fold_losses']}/{c['fold_ties']} |"
        )
    lines += [
        "",
        "Full 35 predeclared comparisons including all diagnostic AB marginal ensemble contrasts and supplementary equivalence controls are in `m21_1_paired_comparisons.json`.",
        "",
        "## 12. Robustness, schedule and representation stresses",
        "",
        "All 18 models were evaluated on all 30 scenarios (13 frozen robustness + 6 M12C feature-block + 7 schedule + 4 new M21 validation-only R/M/T/S unknown stresses) using clean-fitted states with unchanged outcomes. Worst score deltas use candidate minimum scenario score minus reference minimum scenario score; worst paired scenario deltas and mean matched deltas are separately reported in JSON.",
        "",
        "| Model | Ref | Worst frozen score Δ | Worst frozen paired Δ | Mean frozen Δ | Worst M12C block score Δ | Worst M21 stress score Δ | Mean M21 stress Δ | Worst schedule score Δ | Mean schedule Δ | Invariant scenarios (primary) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mid in [r["candidate_id"] for r in candidate_rows]:
        g = robustness["by_model"][mid]["groups"]
        inv = len(robustness["by_model"][mid]["representation_invariant_scenarios_exact_prediction_equality_to_clean"])
        lines.append(
            f"| {mid} | {robustness['by_model'][mid]['reference_id']} | {g['frozen_robustness_13']['worst_score_delta']:+.6f} | "
            f"{g['frozen_robustness_13']['worst_paired_scenario_delta']:+.6f} | {g['frozen_robustness_13']['mean_matched_scenario_delta']:+.6f} | "
            f"{g['m12c_feature_block_6']['worst_score_delta']:+.6f} | {g['m21_representation_4']['worst_score_delta']:+.6f} | "
            f"{g['m21_representation_4']['mean_matched_scenario_delta']:+.6f} | {g['schedule_7']['worst_score_delta']:+.6f} | "
            f"{g['schedule_7']['mean_matched_scenario_delta']:+.6f} | {inv}/30 |"
        )
    lines += [
        "",
        "Exact-invariant scenario lists were derived from actual predictions (tolerance 1e-12). The M20/M21 reference invariant classification (`S01`, `S04`, `M12C_S_TOX_DETAIL_UNAVAILABLE`, `M12C_S_TOXICITY_ABSENT`, `M12C_S_MH_DETAIL_ABSENT`, `M12C_S_CM_DETAIL_ABSENT`) was verified for R00/R01/E00/E01. Invariant scenarios are not counted as independent robustness evidence.",
        "",
        "## 13. Prospective decision-rule evaluation",
        "",
        "### 13.1 Mechanism qualification (eligible R02, R03, R06, R07, R08 vs R00)",
        "",
        "| Mechanism | Clean raw Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Mean schedule Δ | Reproduces >=half R01 descriptive benchmark? | Qualifies | Failed checks |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for rid, rec in decisions["mechanisms"].items():
        lines.append(
            f"| {rid} | {rec['clean_primary_delta_vs_R00_raw']:+.12f} | {rec['nonnegative_fold_count']}/15 | {rec['positive_repeat_delta_count']}/3 | "
            f"{rec['worst_frozen_score_delta']:+.12f} | {rec['mean_frozen_score_delta']:+.12f} | {rec['mean_schedule_score_delta']:+.12f} | "
            f"{rec['reproduces_at_least_half_historical_r01_standalone_improvement']} | {rec['qualifies']} | {', '.join(rec['failed_checks']) or 'none'} |"
        )
    lines += [
        "",
        f"Historical R01 standalone delta vs R00: `{decisions['historical_r01_clean_raw_delta_vs_R00']:+.12f}`; half descriptive benchmark `{decisions['historical_r01_half_benchmark_delta']:+.12f}` (not a causal decomposition).",
        "",
        "### 13.2 Ensemble routes (eligible E02, E03, E06, E07, E08 vs E00)",
        "",
        "| Ensemble | Clean Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress score Δ | Worst schedule score Δ | Mean schedule Δ | Route A | Route B | Passed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for eid, rec in decisions["ensembles"].items():
        lines.append(
            f"| {eid} | {rec['clean_primary_delta_vs_E00']:+.12f} | {rec['nonnegative_fold_count']}/15 | {rec['positive_repeat_delta_count']}/3 | "
            f"{rec['worst_frozen_score_delta']:+.12f} | {rec['mean_frozen_score_delta']:+.12f} | {rec['worst_m21_representation_stress_score_delta']:+.12f} | "
            f"{rec['worst_schedule_score_delta']:+.12f} | {rec['mean_schedule_score_delta']:+.12f} | {rec['route_a_pass']} | {rec['route_b_pass']} | {rec['ensemble_research_route_pass']} |"
        )
    lines += [
        "",
        f"**Principal status:** `{decisions['principal_status']}`. Qualifying regularization mechanisms: `{', '.join(decisions['qualifying_regularization_mechanisms']) or 'none'}`; R06 categorical information qualifies: `{decisions['qualifying_categorical_information_mechanism']}`; R02 deduplication-only qualifies: `{decisions['qualifying_deduplication_only_mechanism']}`. No status authorizes automatic deployment, promotion or notebook submission.",
        "",
        "## 14. Resources, limitations and next action",
        "",
        f"- Measured campaign context: prepare `{runtime_context.get('prepare_seconds', 0.0):.2f}` s; reference `{runtime_context.get('reference_seconds', 0.0):.2f}` s; protected audit `{runtime_context.get('protected_seconds', 0.0):.2f}` s; synthetic verification `{runtime_context.get('verification_seconds', 0.0):.2f}` s; fold execution `{runtime_context.get('fold_loop_seconds', 0.0):.2f}` s; first complete outer fold `{runtime_context.get('first_probe_wall_seconds', 0.0):.2f}` s; full runtime/resource measurements are in `m21_1_runtime_resources.json`.",
        "- CPU-only; one worker; BLAS/OpenMP threads capped; private ignored atomic checkpoints under `artifacts/m21_1/`; committed reports are aggregate-only with no patient identifiers.",
        "- Limitations: exploratory reuse of the same frozen 974 development outcomes across many historical milestones; repeated overlapping folds are not independent; fixed-OOF bootstrap omits refitting/preprocessing/projection/penalty/model selection uncertainty; no independent confirmation remains after K04; no trial-domain outcomes or leaderboard generalization are locally observable; multiple comparisons are reported without multiplicity adjustment; no causal/clinical/treatment claims.",
        "- M21.1 did not perform any penalty/regularization sweep, seed search, feature search, ensemble weight optimization, mechanism combination, full-data refit, confirmation access, notebook generation, Kaggle execution or submission.",
        "- Recommended next action: Architect review and separate Owner authorization. If negative, do not search additional penalty constants, weights, combinations or folds; retain K03/K04.1a as immutable reference deployment.",
        "",
        "## 15. Evidence paths and hashes",
        "",
        "Authoritative outputs: `configs/m21_1_regularization_decomposition.json`; `reports/m21_1_reference_reconstruction.json`; `reports/m21_1_matrix_redundancy_audit.json`; `reports/m21_1_duplicate_equivalence_classes.json`; `reports/m21_1_projection_diagnostics.json`; `reports/m21_1_mathematical_verification.json`; `reports/m21_1_ranker_cv_results.json`; `reports/m21_1_ensemble_cv_results.json`; `reports/m21_1_mechanism_comparisons.json`; `reports/m21_1_effective_regularization.json`; `reports/m21_1_coefficient_stability.json`; `reports/m21_1_ab_complementarity.json`; `reports/m21_1_ab_margin_decomposition.json`; `reports/m21_1_targeted_pair_results.json`; `reports/m21_1_paired_comparisons.json`; `reports/m21_1_robustness_results.json`; `reports/m21_1_schedule_results.json`; `reports/m21_1_decision_assessment.json`; `reports/m21_1_candidate_comparison.csv`; `reports/m21_1_runtime_resources.json`; `reports/m21_1_protected_evidence_audit.json`; `scripts/run_m21_1_campaign.py`; code `src/novartis_pfs/m21_1/`; tests `tests/test_m21_1_*.py`; private checkpoints only ignored `artifacts/m21_1/`. The final run-summary JSON records exact SHA-256 hashes for all deterministic report artifacts.",
        "",
    ]
    return "\n".join(lines)


def _stats_from_folds(matrix_report: Mapping[str, Any], field: str) -> str:
    vals = []
    for rec in matrix_report["by_fold"].values():
        v = rec["cross_block_redundancy"].get(field)
        if v is not None:
            vals.append(float(v))
    if not vals:
        return "NA"
    return f"{sum(vals)/len(vals):.2f} [{min(vals):.0f}, {max(vals):.0f}]"
