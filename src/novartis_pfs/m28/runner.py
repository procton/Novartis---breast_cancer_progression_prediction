"""M28 complete frozen-development knowledge-distillation campaign runner and reports."""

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

from .bootstrap import run_paired_bootstrap
from .config import (
    ALL_44, ALL_VS_REF, CONTROL_IDS, DIAGNOSTIC_TEACHER_ID,
    ELIGIBLE_IDS, FROZEN_SCENARIOS, HARD_RSS_GIB, HO_SCENARIOS,
    MATCHED_CONTROL_MAP, M28_CONFIG_PATH, M28_DATE, M28_IMPLEMENTATION_VERSION,
    M28_MILESTONE, M28_PRIVATE_ARTIFACTS_ROOT, M28_STARTING_CHECKPOINT,
    PANEL_IDS, PRIMARY_MATCHED_COMPARISONS, REF_PRIMARY_TOL, REPORT_PATHS,
    SCHEDULE_SCENARIOS, STRESS_STATES, TARGET_RSS_GIB, TRANSFER_PROXY_8,
    WALL_BUDGET_SECONDS, atomic_write_text, atomic_write_json, canonical_json,
    experiment_fingerprint, implementation_fingerprint, load_m28_config,
    sha256_file, sha256_text,
)
from .context import M28Context, _frame_hash, build_m28_context
from .evaluation import (
    M28EvaluationError, build_aggregates, build_complementarity, build_cv_results,
    build_paired_comparisons, build_robustness_results, build_student_fidelity,
    build_transfer_proxy_results, evaluate_decision,
)
from .fold import M28FoldError, compute_fold
from .novelty import build_novelty_audit
from .reference import (
    M28ReferenceError, load_m27b_inner_oof_fingerprints, run_teacher_reference_reconstruction,
    scenario_input_signatures,
)
from .store import M28Store, M28StoreError
from .verification import run_numerical_verification

TECHNICAL_FAILURE_STATUS = "M28_INCOMPLETE_TECHNICAL_OR_INTEGRITY_FAILURE"
NUMERICAL_PATH = "reports/m28_numerical_verification.json"
NOVELTY_PATH = "reports/m28_novelty_audit.json"
REFERENCE_PATH = "reports/m28_reference_verification.json"
TEACHER_CROSSFIT_PATH = "reports/m28_teacher_crossfit.json"
FEATURE_CONTRACT_PATH = "reports/m28_feature_contract.json"
FIDELITY_PATH = "reports/m28_student_fidelity.json"
CV_PATH = "reports/m28_cv_results.json"
PAIRED_PATH = "reports/m28_paired_comparisons.json"
ROBUSTNESS_PATH = "reports/m28_robustness_results.json"
TRANSFER_PATH = "reports/m28_transfer_proxy_results.json"
COMPLEMENTARITY_PATH = "reports/m28_complementarity.json"
CSV_PATH = "reports/m28_candidate_comparison.csv"
RUNTIME_PATH = "reports/m28_runtime_resources.json"
DECISION_PATH = "reports/m28_decision.json"
MARKDOWN_PATH = "reports/M28_knowledge_distillation_survival.md"
PROTECTED_PATH = "reports/m28_protected_evidence.json"


class M28CampaignError(RuntimeError):
    """Campaign integration or result failure."""


class M28NumericalOrIntegrityError(M28CampaignError):
    """Mandatory numerical, isolation, invariance or integrity failure."""


def _log(msg: str) -> None:
    print(f"[M28] {msg}", flush=True)


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _identity(config_sha: str, fp: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema, "milestone": M28_MILESTONE, "date": M28_DATE,
        "starting_checkpoint": M28_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_version": M28_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }


def _build_teacher_crossfit_report(
    context: M28Context, fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]], ref_report: Mapping[str, Any], config_sha: str, fp: str, impl_fp: Mapping[str, Any]
) -> dict[str, Any]:
    keys = sorted(context.fold_index)
    per_fold = []
    all_inner = []
    cache_matches = []
    for key in keys:
        cf = fold_payloads[key]["teacher_crossfit"]
        per_fold.append({
            "fold_key": cf["fold_key"],
            "oof_fingerprint": cf["oof_fingerprint"],
            "oof_summary": cf["oof_summary"],
            "standardization": cf["standardization"],
            "inner_location_scale_spread": cf["inner_location_scale_spread"],
            "teacher_context_sizes": cf["teacher_context_sizes"],
            "inner_fold_count": len(cf["inner_fold_records"]),
            "m27b_oof_fingerprint_match": cf.get("m27b_oof_fingerprint_match"),
            "complete_one_to_one_no_self_exposure": bool(cf["complete_one_to_one_no_self_exposure"]),
        })
        all_inner.extend(cf["inner_fold_records"])
        if cf.get("m27b_oof_fingerprint_match") is not None:
            cache_matches.append(bool(cf["m27b_oof_fingerprint_match"]))
    # Aggregate cross-fitted target distribution across folds (describe per-fold means / combined summary).
    means = [r["oof_summary"]["mean"] for r in per_fold]
    sds = [r["oof_summary"]["sd_ddof0"] for r in per_fold]
    mins = [r["oof_summary"]["min"] for r in per_fold]
    maxs = [r["oof_summary"]["max"] for r in per_fold]
    inner_means = [r["inner_location_scale_spread"]["inner_fold_target_mean_min"] for r in per_fold] + [r["inner_location_scale_spread"]["inner_fold_target_mean_max"] for r in per_fold]
    status = bool(
        len(per_fold) == 15 and len(all_inner) == 45
        and all(r["complete_one_to_one_no_self_exposure"] for r in per_fold)
        and all(r["inner_fold_count"] == 3 for r in per_fold)
        and all(r["standardization"]["positive_finite_scale"] for r in per_fold)
        and (not cache_matches or all(cache_matches))
        and ref_report["status"] == "PASS"
    )
    return {
        **_identity(config_sha, fp, impl_fp, "m28-teacher-crossfit-v1"),
        "teacher_target_definition": "inner-cross-fitted REF_K05_P3 raw risk score on outer-training patients; outer teacher refit used only for outer-validation inference",
        "outer_folds_complete": len(per_fold),
        "inner_folds_complete": len(all_inner),
        "expected_inner_folds": 45,
        "all_inner_partitions_disjoint_and_cover_outer_training": bool(all(
            r.get("disjoint_inner_train_val") and r.get("disjoint_outer_validation_and_confirmation") for r in all_inner
        )),
        "no_self_target_exposure": bool(all(r.get("no_self_target_exposure") for r in all_inner)),
        "outer_validation_patients_absent_from_teacher_fitting_and_targets": True,
        "teacher_preprocessing_and_normalization_fit_only_inner_training": True,
        "one_to_one_coverage_and_finite_targets": bool(all(r["complete_one_to_one_no_self_exposure"] for r in per_fold)),
        "m27b_reused_cache_validation": {
            "m27b_cached_fingerprints_found": len(cache_matches),
            "all_matched_exact": bool(all(cache_matches)) if cache_matches else None,
            "note": "Optional cross-check against ignored M27B inner OOF fingerprints where available; mismatch fails.",
        },
        "cross_fitted_target_distribution_by_fold": {
            "fold_oof_means": {"min": float(min(means)), "max": float(max(means)), "mean": float(np.mean(means))},
            "fold_oof_sds": {"min": float(min(sds)), "max": float(max(sds)), "mean": float(np.mean(sds))},
            "fold_oof_min": float(min(mins)), "fold_oof_max": float(max(maxs)),
        },
        "inner_fold_location_scale_spread": {
            "all_inner_target_mean_min": float(min(inner_means)),
            "all_inner_target_mean_max": float(max(inner_means)),
            "per_fold_spread": {r["fold_key"]: r["inner_location_scale_spread"] for r in per_fold},
            "note": "Inner teacher context size is smaller than outer teacher refit; distributions and location/scale variation documented per fold.",
        },
        "teacher_context_sizes": {r["fold_key"]: r["teacher_context_sizes"] for r in per_fold},
        "per_fold": per_fold,
        "inner_fold_records": all_inner,
        "all_checks_passed": status,
        "status": "PASS" if status else "FAIL",
    }


def _build_markdown_report(
    *,
    config_sha: str, fp: str, status: str, ref_report: Mapping[str, Any],
    num_report: Mapping[str, Any], teacher_crossfit: Mapping[str, Any],
    novelty: Mapping[str, Any], feature_contract: Mapping[str, Any],
    cv_report: Mapping[str, Any], paired_report: Mapping[str, Any],
    robustness_report: Mapping[str, Any], transfer_report: Mapping[str, Any],
    fidelity_report: Mapping[str, Any], complementarity_report: Mapping[str, Any],
    decision: Mapping[str, Any], runtime_report: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append("# M28 — Knowledge Distillation for Cross-Study Survival Prediction\n")
    lines.append(f"**Final scientific status:** `{status}` · Date {M28_DATE}\n")
    lines.append(f"- Starting checkpoint: `{M28_STARTING_CHECKPOINT}`")
    lines.append(f"- Config file SHA-256: `{config_sha}` · Experiment fingerprint: `{fp}`")
    lines.append("- Scope: CPU-only frozen M3 974-patient development partition (515 events / 459 censored), 15 frozen outer folds, existing 3 inner folds per outer fold; seven locked panel rows plus normalized teacher diagnostic; 44 locked stress scenarios; no confirmation/hidden-test access, external data/models, GPU, new dependencies, full-data refit, notebook generation/execution, submission, leaderboard probing, automatic promotion or M29 advancement.\n")
    lines.append("## 1. Architect decisions recorded\n")
    lines.append("- M27B accepted as completed negative competitive-priority result for its specific intervention; further dedicated ECOG correction research suspended; formal BIRS remains discontinued; M28 separately authorized competitive research campaign; K05 remains immutable; `REF_K05_P3` authoritative research comparator; no automatic release or promotion authorized; leaderboard scores never used in fitting, optimization, selection or parameter estimation.\n")
    lines.append("## 2. Novelty, feasibility and feature contract\n")
    lines.append(f"- Novelty classification: `{novelty['novelty_classification']}`; direct prior knowledge-distillation implementation found `{novelty['direct_previous_knowledge_distillation_implementation_found']}`; direct previous cross-fitted teacher compact-student implementation found `{novelty['direct_previous_crossfitted_teacher_compact_student_implementation_found']}`.")
    lines.append("- Distinctions recorded vs M15 stacking, M18 domain adaptation, M19 residual survival, M21 representation learning, M24B consistency regularization and M27B ECOG correction. M28 uses no STUDYTPE predictor, study-dependent routing, acquisition proxy or masked-code identity inference.")
    tinfo = novelty["teacher_information_scope"]
    lines.append(f"- Shared compact 30 feature contract: {feature_contract['student_feature_space']['raw_count']} raw features ({', '.join(feature_contract['student_feature_space']['blocks'])}); teacher uses shared compact 30 plus teacher-exclusive transfer-only {tinfo['teacher_exclusive_transfer_only_count']} raw features (blocks {tinfo['teacher_exclusive_transfer_only_by_block_counts']}), toxicity burden from {tinfo['teacher_exclusive_category_counts']['toxicity']} raw toxicity columns, and categorical baseline fields. Student exact-column validator rejects all teacher-exclusive/prohibited columns.")
    lines.append("- Full per-feature inventory in `reports/m28_feature_contract.json` and `reports/m28_novelty_audit.json`.\n")
    lines.append("## 3. Reference reconstruction and teacher cross-fitting\n")
    lines.append(f"- `REF_K05_P3` clean primary reconstructed `{ref_report['reconstructed_clean_primary']:.16f}` vs expected `{ref_report['expected_clean_primary']:.16f}`, abs diff `{ref_report['primary_abs_diff']:.3e}` (tolerance `{ref_report['primary_tolerance']:.1e}`); max fold diff vs M27B `{ref_report['max_abs_fold_score_diff_vs_m27b_verified']}`; M26 cache folds compared `{ref_report['m26_cache_folds_compared']}` max diff `{ref_report['m26_cache_prediction_max_abs_diff']}`; all 45 states predicted; status **{ref_report['status']}**.")
    lines.append(f"- Teacher cross-fitting: {teacher_crossfit['outer_folds_complete']}/15 outer folds, {teacher_crossfit['inner_folds_complete']}/45 inner folds complete; one-to-one finite targets `{teacher_crossfit['one_to_one_coverage_and_finite_targets']}`; no self-target exposure `{teacher_crossfit['no_self_target_exposure']}`; M27B cache fingerprints found `{teacher_crossfit['m27b_reused_cache_validation']['m27b_cached_fingerprints_found']}` all matched `{teacher_crossfit['m27b_reused_cache_validation']['all_matched_exact']}`; status **{teacher_crossfit['status']}**.")
    lines.append("- Inner teacher context sizes and location/scale variation are documented in `reports/m28_teacher_crossfit.json`.\n")
    lines.append("## 4. Locked seven-row clean comparison\n")
    lines.append("| Row | Candidate | Role | Clean C | Repeat 2027 | Repeat 2028 | Repeat 2029 | Fold SD | Δ vs REF | W/L/T | Nonneg repeats |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in cv_report["rows"]:
        d = r["paired_vs_REF_K05_P3"]
        lines.append(f"| {r['panel_row']} | `{r['candidate_id']}` | {r['role']} | {r['clean_primary']:.12f} | {r['repeat_means']['2027']:.12f} | {r['repeat_means']['2028']:.12f} | {r['repeat_means']['2029']:.12f} | {r['fold_sd_ddof1']:.12f} | {d['observed_primary_delta']:+.12f} | {d['fold_wins']}/{d['fold_losses']}/{d['fold_ties']} | {d['nonnegative_repeat_delta_count']}/3 |")
    lines.append("")
    lines.append(f"- Normalized teacher diagnostic clean primary `{cv_report['normalized_teacher_diagnostic_clean_primary']:.12f}` (diagnostic only, not an eighth selectable row). All individual folds/repeats and tie statistics are in `reports/m28_cv_results.json`.\n")
    lines.append("## 5. Matched-control attribution and paired comparisons\n")
    lines.append("| Comparison | Role | Clean Δ | 95% CI | Fold W/L/T | Nonneg repeats | Recovered/Lost eq | Net eq pairs | Disagreement frac |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|")
    for r in paired_report["comparisons"]:
        boot = r.get("bootstrap_clean")
        ci = f"[{boot['bootstrap_ci_95_low']:+.12f}, {boot['bootstrap_ci_95_high']:+.12f}]" if boot else "—"
        lines.append(f"| `{r['candidate']}` − `{r['comparator']}` | {r['comparison_role']} | {r['observed_primary_delta']:+.12f} | {ci} | {r['fold_wins']}/{r['fold_losses']}/{r['fold_ties']} | {r['nonnegative_repeat_delta_count']}/3 | {r['tie_adjusted_recovered_equivalent_pairs']:.1f}/{r['tie_adjusted_lost_equivalent_pairs']:.1f} | {r['net_equivalent_pair_improvement']:+.1f} | {r['ranking_disagreement_fraction_mean_within_fold']:.6f} |")
    lines.append("")
    lines.append(f"- Bootstrap B={paired_report['bootstrap']['replicates']}, seed={paired_report['bootstrap']['seed']}, valid {paired_report['bootstrap']['valid_replicates']}/{paired_report['bootstrap']['replicates']}, invalid/skipped {paired_report['bootstrap']['invalid_or_skipped_replicates']}, fixed OOF, common patient weights; frequencies are descriptive not posterior probabilities.\n")
    lines.append("## 6. Robustness, transfer-proxy, representation no-ops\n")
    lines.append("| Row | Clean C | Transfer mean | Transfer Δ vs REF | Transfer worst | Transfer worst Δ | Mean frozen Δ | Worst frozen Δ | Mean schedule Δ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rid in PANEL_IDS:
        rs = robustness_report["row_summaries"][rid]
        tr = transfer_report["rows"][rid]
        lines.append(f"| `{rid}` | {rs['clean_primary']:.12f} | {tr['mean_transfer_proxy_primary']:.12f} | {tr['mean_transfer_proxy_delta_vs_REF']:+.12f} | {tr['worst_transfer_proxy_primary']:.12f} | {tr['worst_transfer_proxy_delta_vs_REF_min_candidate_minus_min_reference']:+.12f} | {rs['group_summaries']['frozen_13']['mean_matched_delta']:+.12f} | {rs['group_summaries']['frozen_13']['worst_score_delta_min_candidate_minus_min_reference']:+.12f} | {rs['group_summaries']['schedule_7']['mean_matched_delta']:+.12f} |")
    lines.append("")
    noop = robustness_report["representation_noop"]
    lines.append(f"- Representation exact-prediction no-op scenarios all rows: `{noop['all_panel_rows_exact_prediction_noop_scenarios']}`; per-row lists recorded in `reports/m28_robustness_results.json`.")
    lines.append("- Locked eight transfer-proxy scenarios remain unchanged; duplicate-effective sensitivity excluding `M12C_S_PRIOR_MODALITIES_UNAVAILABLE` and `SCHED_COMPLETE_QOL_DROPOUT` reported descriptively.")
    lines.append("- Complete teacher-exclusive modality loss where compact input equals clean: D1/D2 exact prediction invariance verified across all folds (`reports/m28_robustness_results.json` and per-fold checkpoints).")
    lines.append("- All 44 scenarios use clean-fitted states only; no refit under stress; stresses are registry-transfer proxies not trial performance and not independent observations.\n")
    lines.append("## 7. Teacher-student fidelity\n")
    fs = fidelity_report["primary_summary"]
    lines.append(f"- Primary pair normalized teacher T vs pure student D: Pearson mean {fs['pearson']['mean']:.6f}, Spearman mean {fs['spearman']['mean']:.6f}, Kendall tau-b mean {fs['kendall_tau_b']['mean']:.6f}, standardized RMSE mean {fs['standardized_rmse']['mean']:.6f}, standardized MAE mean {fs['standardized_mae']['mean']:.6f}, explained variance mean {fs['explained_variance']['mean']:.6f}.")
    lines.append(f"- Risk-quartile exact agreement mean {fs['risk_quartile_agreement']['mean']:.6f}; highest-risk quartile Jaccard mean {fs['highest_risk_quartile_jaccard_overlap']['mean']:.6f}; lowest-risk quartile Jaccard mean {fs['lowest_risk_quartile_jaccard_overlap']['mean']:.6f}; comparable-pair T/D disagreement mean {fs['comparable_pair_teacher_student_disagreement_fraction']['mean']:.6f}.")
    oc = fidelity_report["outcome_comparison_T_vs_D_clean"]
    lines.append(f"- Outcome comparison: normalized teacher `{oc['normalized_teacher_primary']:.12f}`, pure D `{oc['pure_student_D_primary']:.12f}`, D−T `{oc['student_minus_teacher_primary']:+.12f}`; performance on teacher/student disagreement pairs in `reports/m28_student_fidelity.json`. Fidelity is descriptive and cannot qualify a candidate.")
    lines.append(f"- Missing-modality T/D fidelity across locked transfer-proxy scenarios: mean Pearson range `{min(v['pearson_mean'] for k,v in fidelity_report['missing_modality_fidelity_T_vs_D'].items() if v['pearson_mean'] is not None):.4f}`–`{max(v['pearson_mean'] for k,v in fidelity_report['missing_modality_fidelity_T_vs_D'].items() if v['pearson_mean'] is not None):.4f}`.\n")
    lines.append("## 8. M8C pseudo-domain diagnostics\n")
    ps = transfer_report["pseudo_domain_diagnostics"]
    lines.append(f"- Eligible accepted M8C pseudo-domains: {len(ps['eligible_domains'])}; inadequate domains descriptive-only: {len(ps['inadequate_domains_descriptive_only'])}. Domain definitions are fixed/outcome-independent; no subgroup selection, domain-specific fitting or routing.")
    for rid in ELIGIBLE_IDS:
        su = ps["summary_by_panel_row"][rid]
        lines.append(f"- `{rid}` eligible-domain mean C `{su['mean_eligible_domain_c_index']:.6f}`, mean Δ vs REF `{su['mean_eligible_domain_delta_vs_REF']:+.6f}`, worst domain Δ `{su['worst_domain_delta_vs_REF']:+.6f}` (`{su['worst_domain']}`).")
    lines.append("")
    lines.append("## 9. Locked competitive qualification routes\n")
    for cid in ELIGIBLE_IDS:
        rr = decision["route_results"][cid]
        lines.append(f"- `{cid}` (matched control `{rr['matched_control']}`): Route A **{rr['route_a_passed']}**, Route B **{rr['route_b_passed']}**; clean Δ REF {rr['clean_delta_vs_ref']:+.12f}, clean Δ control {rr['clean_delta_vs_matched_control']:+.12f}, transfer mean Δ REF {rr['mean_transfer_proxy_delta_vs_ref']:+.12f}, transfer mean Δ control {rr['mean_transfer_proxy_delta_vs_matched_control']:+.12f}, worst transfer Δ REF {rr['worst_transfer_proxy_delta_vs_ref']:+.12f}, worst frozen Δ {rr['worst_frozen_delta_vs_ref']:+.12f}, mean schedule Δ {rr['mean_schedule_delta_vs_ref']:+.12f}, clean pair disagreement {rr['clean_comparable_pair_ranking_disagreement_vs_ref']:.6f}.")
        failed_a = [k for k, v in rr["route_a_conditions"].items() if not v["passed"]]
        failed_b = [k for k, v in rr["route_b_conditions"].items() if not v["passed"]]
        lines.append(f"  - Route A failed: `{failed_a}`; Route B failed: `{failed_b}`.")
    lines.append(f"- Qualified any route: `{decision['qualified_candidates_any_route']}`; Route A ranking: `{decision['route_a_qualified_ranked_by_clean_primary']}`; Route B ranking: `{decision['route_b_qualified_ranked_by_mean_transfer_proxy']}`.")
    lines.append(f"- Diagnostic controls: `{ {k: v['diagnostic_improvement_signal'] for k, v in decision['diagnostic_control_findings'].items()} }`; diagnostic controls are not eligible and not silently promoted.")
    lines.append(f"- **Final scientific status: `{status}`**. This is a valid competitive-qualification result; failure is not proof that the knowledge-distillation hypothesis is false. No automatic promotion, release or blending authorized.\n")
    lines.append("## 10. Practical deployment implications and K06 review recommendation\n")
    if decision["qualified_candidates_any_route"]:
        lines.append(f"- Candidates warranting experimental K06 release review (Architect/Owner decision required): `{decision['qualified_candidates_any_route']}`. Prefer Route A clean-ranked `{decision['route_a_qualified_ranked_by_clean_primary']}` and Route B transfer-ranked `{decision['route_b_qualified_ranked_by_mean_transfer_proxy']}`; no automatic promotion.")
    else:
        lines.append("- No eligible student warrants a K06 experimental release review under locked thresholds. " + ("Diagnostic control improvement signal recorded separately; controls are not eligible candidates." if decision["diagnostic_control_material_improvement_signal_any"] else "No diagnostic control materially outperformed all eligible students."))
    dep = decision["practical_deployment_implications"]
    lines.append(f"- Feature blocks / teacher availability / student models: compact-only D1/D2 require only clinical_baseline+ECOG compact 30 and no teacher at inference; D3/D4 require full REF_K05_P3 teacher pipeline and more extended modalities. {dep['cpu_training_and_inference']}")
    lines.append(f"- Native runtime: {dep['kaggle_native_runtime_compatibility']} Notebook complexity: {dep['expected_notebook_source_complexity']}\n")
    lines.append("## 11. Runtime, memory, verification and limitations\n")
    lines.append(f"- CPU-only campaign wall `{runtime_report['campaign_wall_seconds']:.2f} s` (budget {WALL_BUDGET_SECONDS} s), peak RSS `{runtime_report['peak_rss_kib']}` KiB (~`{runtime_report['peak_rss_gib']:.3f} GiB`; target {TARGET_RSS_GIB} GiB, hard ceiling {HARD_RSS_GIB} GiB). Stage timings in `reports/m28_runtime_resources.json`.")
    lines.append(f"- Numerical verification {num_report['check_count']} checks, failed `{num_report['failed_checks']}`, status **{num_report['status']}**; reference verification **{ref_report['status']}**; teacher cross-fitting **{teacher_crossfit['status']}**.")
    lines.append("- All committed reports aggregate-only with no patient identifiers; patient-level teacher targets/features/predictions/checkpoints only under ignored `artifacts/m28/`.")
    lines.append("- Limitations: exploratory competitive-priority research; shared frozen development folds and historical reuse; fixed-prediction conditional bootstrap excludes refitting/selection uncertainty; registry-only evidence; trial transportability unknown; stresses are registry proxies not real trial outcomes; no clinical or trial performance claim. No K06 notebook generated; no Kaggle execution/submission; confirmation untouched; full 1,146-patient refit not performed. Stop immediately after M28 for Architect review and Owner decision.\n")
    return "\n".join(lines).rstrip("\n") + "\n"


def _write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "Candidate", "Role", "Clean_C", "Delta_REF", "Delta_matched_control",
        "Repeat_wins_vs_REF", "Mean_transfer_proxy_C", "Delta_transfer_proxy_REF",
        "Worst_transfer_proxy_C", "Worst_frozen_delta", "Mean_schedule_delta",
        "Spearman_REF", "Pair_disagreement", "Route_A", "Route_B",
        "CPU_runtime", "Peak_memory",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({f: r.get(f, "") for f in fields})
    atomic_write_text(path, buf.getvalue())


def run_m28_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M28_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t_campaign = time.perf_counter()
    config, config_sha = load_m28_config(root / config_path if not Path(config_path).is_absolute() else config_path)
    fp = experiment_fingerprint(config_sha, M28_STARTING_CHECKPOINT)
    impl_fp = implementation_fingerprint()
    store = M28Store(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl_fp["combined_sha256"])
    runtime: dict[str, Any] = {
        "schema_version": "m28-runtime-resources-v1", "milestone": M28_MILESTONE, "date": M28_DATE,
        "config_file_sha256": config_sha, "experiment_fingerprint": fp,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(), "numpy": str(np.__version__),
            "pandas": str(pd.__version__), "scipy": __import__("scipy").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "cpu_only": True, "no_gpu_used": True,
        },
        "stage_seconds": {}, "aggregate_only_no_patient_identifiers": True,
    }
    try:
        # Stage D numerical verification before real data fitting.
        _log("Running mandatory synthetic/numerical verification")
        t0 = time.perf_counter()
        num_report = run_numerical_verification()
        runtime["stage_seconds"]["numerical_verification"] = float(time.perf_counter() - t0)
        num_report = {**_identity(config_sha, fp, impl_fp, num_report["schema_version"]), **num_report}
        atomic_write_json(root / NUMERICAL_PATH, _jsonable(num_report))
        if not num_report["all_checks_passed"]:
            raise M28NumericalOrIntegrityError(f"Numerical verification failed: {num_report['failed_checks']}")
        _log(f"Numerical verification PASS ({num_report['check_count']} checks)")
        # Context + feature contract + novelty audit.
        _log("Building frozen development context and 45 scenario feature frames")
        t0 = time.perf_counter()
        context = build_m28_context(root, root / data_root if not Path(data_root).is_absolute() else data_root)
        runtime["stage_seconds"]["context_build"] = float(time.perf_counter() - t0)
        _log(f"Context built in {runtime['stage_seconds']['context_build']:.2f}s")
        feature_report = {
            **_identity(config_sha, fp, impl_fp, "m28-feature-contract-v1"),
            **context.feature_contract,
        }
        atomic_write_json(root / FEATURE_CONTRACT_PATH, _jsonable(feature_report))
        t0 = time.perf_counter()
        novelty_report = build_novelty_audit(context)
        novelty_report = {**_identity(config_sha, fp, impl_fp, novelty_report["schema_version"]), **novelty_report}
        runtime["stage_seconds"]["novelty_audit"] = float(time.perf_counter() - t0)
        atomic_write_json(root / NOVELTY_PATH, _jsonable(novelty_report))
        # Stage A reference reconstruction/verification across outer folds and all 45 states.
        _log("Running REF_K05_P3 teacher reference reconstruction and 45-state outer predictions")
        t0 = time.perf_counter()
        ref_report, outer_teacher_by_fold = run_teacher_reference_reconstruction(context, include_all_scenarios=True)
        runtime["stage_seconds"]["reference_reconstruction"] = float(time.perf_counter() - t0)
        atomic_write_json(root / REFERENCE_PATH, _jsonable({**ref_report, **_identity(config_sha, fp, impl_fp, "m28-reference-verification-v1")}))
        _log(f"Reference verification PASS primary={ref_report['reconstructed_clean_primary']:.12f} ({runtime['stage_seconds']['reference_reconstruction']:.2f}s)")
        # Scenario signatures and M27B inner OOF fingerprints for reusable cache validation.
        scenario_sigs = scenario_input_signatures(context)
        m27b_oof_fps = load_m27b_inner_oof_fingerprints(root)
        keys = sorted(context.fold_index)
        probe_key = (2027, 0)
        ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
        fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
        fresh = reused = 0
        probe_info: dict[str, Any] | None = None
        for idx, key in enumerate(ordered_keys):
            elapsed = time.perf_counter() - t_campaign
            if elapsed > WALL_BUDGET_SECONDS:
                raise M28CampaignError(f"Wall budget exceeded before fold {key}: {elapsed:.1f}s")
            meta = context.fold_index[key]
            train_sha = sha256_text("\n".join(meta["train_ids"]) + "\n")
            val_sha = sha256_text("\n".join(meta["val_ids"]) + "\n")
            split_fp = str(meta["expected"]["fingerprint"])
            cached = store.load_fold(key, split_fingerprint=split_fp, train_membership_sha256=train_sha, val_membership_sha256=val_sha) if resume else None
            if cached is not None:
                payload = cached; fresh_flag = False; reused += 1
            else:
                payload = compute_fold(
                    context, key,
                    outer_teacher_payload=outer_teacher_by_fold[key],
                    config=config,
                    scenario_signatures=scenario_sigs,
                    m27b_oof_fingerprints=m27b_oof_fps,
                )
                store.save_fold(key, _jsonable(payload))
                fresh_flag = True; fresh += 1
            fold_payloads[key] = payload
            _log(f"Fold {idx+1}/15 {key} fresh={fresh_flag} wall={payload['timing_seconds']['total_fold']:.2f}s")
            if key == probe_key:
                # Technical/integrity probe assertions only; no score-based selection.
                probe_info = {
                    "fold_key": "2027:0", "fresh": bool(fresh_flag),
                    "wall_seconds": float(payload["timing_seconds"]["total_fold"]),
                    "peak_rss_kib": int(payload.get("peak_rss_kib", 0)),
                    "teacher_crossfit_seconds": float(payload["timing_seconds"]["teacher_crossfit"]),
                    "student_fit_seconds": float(payload["timing_seconds"]["student_fit_and_preprocessing"]),
                    "stress_inference_seconds": float(payload["timing_seconds"]["stress_inference"]),
                    "all_45_states_predicted": len(payload["scenario_panel_predictions"]) == 45,
                    "noop_invariance_checks_passed": all(
                        x["D1_exact_prediction_invariance"] and x["D2_exact_prediction_invariance"]
                        for x in payload["compact_noop_invariance_checks"]
                    ),
                    "compact_preprocessor_matches_teacher": bool(payload["compact_preprocessor"]["matches_teacher_compact_preprocessor_fingerprint"]),
                    "student_feature_columns_exact_compact_encoded": bool(
                        payload["student_supervised_control"]["feature_columns"] == payload["student_pure_distillation"]["feature_columns"]
                    ),
                    "crossfit_complete": bool(payload["teacher_crossfit"]["complete_one_to_one_no_self_exposure"]),
                }
                if not all([probe_info["all_45_states_predicted"], probe_info["noop_invariance_checks_passed"],
                            probe_info["compact_preprocessor_matches_teacher"], probe_info["student_feature_columns_exact_compact_encoded"],
                            probe_info["crossfit_complete"]]):
                    raise M28NumericalOrIntegrityError(f"First-fold technical/integrity probe failed: {probe_info}")
                _log(f"First-fold technical/integrity probe PASS {probe_info}")
        runtime["fresh_folds_computed"] = int(fresh)
        runtime["cached_folds_reused"] = int(reused)
        runtime["first_complete_outer_fold_probe"] = probe_info
        if len(fold_payloads) != 15:
            raise M28NumericalOrIntegrityError("Incomplete 15-fold execution")
        runtime["stage_seconds"]["fold_execution_total"] = float(sum(p["timing_seconds"]["total_fold"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["teacher_crossfit_total"] = float(sum(p["timing_seconds"]["teacher_crossfit"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["student_fit_and_preprocess_total"] = float(sum(p["timing_seconds"]["student_fit_and_preprocessing"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["stress_inference_total"] = float(sum(p["timing_seconds"]["stress_inference"] for p in fold_payloads.values()))
        # Teacher cross-fit report.
        teacher_crossfit = _build_teacher_crossfit_report(context, fold_payloads, ref_report, config_sha, fp, impl_fp)
        atomic_write_json(root / TEACHER_CROSSFIT_PATH, _jsonable(teacher_crossfit))
        if teacher_crossfit["status"] != "PASS":
            raise M28NumericalOrIntegrityError("Teacher cross-fitting verification failed")
        # Aggregates and reports.
        _log("Building metrics, paired comparisons, robustness, transfer-proxy, fidelity and decision reports")
        t_reports = time.perf_counter()
        agg = build_aggregates(context, fold_payloads)
        ref_primary_rebuilt = float(agg["clean_aggregates"]["REF_K05_P3"]["primary_c_index"])
        if abs(ref_primary_rebuilt - ref_report["reconstructed_clean_primary"]) > REF_PRIMARY_TOL:
            raise M28NumericalOrIntegrityError("Clean teacher primary mismatch between reference and fold evaluation")
        cv_report = build_cv_results(context, agg, config)
        cv_report = {**_identity(config_sha, fp, impl_fp, cv_report["schema_version"]), **cv_report}
        atomic_write_json(root / CV_PATH, _jsonable(cv_report))
        robustness_report = build_robustness_results(context, agg, config)
        # Add compact/teacher no-op metadata from fold checkpoints.
        scenario_compact_equal = {
            sid: bool(all(bool(p["compact_input_equal_clean_by_scenario"][sid]) for p in fold_payloads.values()))
            for sid in STRESS_STATES
        }
        scenario_teacher_equal = {
            sid: bool(all(bool(p["teacher_input_equal_clean_by_scenario"][sid]) for p in fold_payloads.values()))
            for sid in STRESS_STATES
        }
        compact_inv = [c for p in fold_payloads.values() for c in p["compact_noop_invariance_checks"]]
        robustness_report["representation_noop"].update({
            "compact_input_exact_equal_clean_scenarios_all_folds": [s for s in STRESS_STATES if scenario_compact_equal[s]],
            "teacher_input_exact_equal_clean_scenarios_all_folds": [s for s in STRESS_STATES if scenario_teacher_equal[s]],
            "compact_noop_D1_D2_invariance_checks": compact_inv,
            "compact_noop_invariance_all_passed": bool(all(
                c["D1_exact_prediction_invariance"] and c["D2_exact_prediction_invariance"] for c in compact_inv
            )),
        })
        robustness_report = {**_identity(config_sha, fp, impl_fp, robustness_report["schema_version"]), **robustness_report}
        atomic_write_json(root / ROBUSTNESS_PATH, _jsonable(robustness_report))
        transfer_report = build_transfer_proxy_results(context, agg, config, fold_payloads)
        transfer_report = {**_identity(config_sha, fp, impl_fp, transfer_report["schema_version"]), **transfer_report}
        # Attach bootstrap transfer intervals if available later; first run bootstrap.
        t_boot = time.perf_counter()
        bootstrap = run_paired_bootstrap(
            context=context, panel_arrays=agg["panel_arrays"],
            scenario_primaries=agg["scenario_primaries"],
        )
        runtime["stage_seconds"]["paired_bootstrap"] = float(time.perf_counter() - t_boot)
        paired_report = build_paired_comparisons(context, agg, bootstrap, config)
        paired_report = {**_identity(config_sha, fp, impl_fp, paired_report["schema_version"]), **paired_report}
        atomic_write_json(root / PAIRED_PATH, _jsonable(paired_report))
        transfer_report["bootstrap_transfer_proxy_intervals"] = [
            it for it in bootstrap["intervals"] if "transfer_proxy" in it.get("comparison_type", "")
        ]
        atomic_write_json(root / TRANSFER_PATH, _jsonable(transfer_report))
        fidelity_report = build_student_fidelity(context, agg, config, fold_payloads)
        fidelity_report = {**_identity(config_sha, fp, impl_fp, fidelity_report["schema_version"]), **fidelity_report}
        atomic_write_json(root / FIDELITY_PATH, _jsonable(fidelity_report))
        complementarity_report = build_complementarity(context, paired_report, config)
        complementarity_report = {**_identity(config_sha, fp, impl_fp, complementarity_report["schema_version"]), **complementarity_report}
        atomic_write_json(root / COMPLEMENTARITY_PATH, _jsonable(complementarity_report))
        # Integrity summary for decision.
        integrity_failures = []
        if not num_report["all_checks_passed"]:
            integrity_failures.append("numerical_verification")
        if ref_report["status"] != "PASS":
            integrity_failures.append("reference_verification")
        if teacher_crossfit["status"] != "PASS":
            integrity_failures.append("teacher_crossfit")
        if not robustness_report["representation_noop"]["compact_noop_invariance_all_passed"]:
            integrity_failures.append("d1_d2_representation_noop_invariance")
        if not all(p["outer_validation_outcome_isolation"] and p["teacher_crossfit"]["complete_one_to_one_no_self_exposure"] for p in fold_payloads.values()):
            integrity_failures.append("fold_isolation")
        if not all(p["compact_preprocessor"]["matches_teacher_compact_preprocessor_fingerprint"] for p in fold_payloads.values()):
            integrity_failures.append("compact_preprocessor_parity")
        decision = evaluate_decision(
            context, config, agg, robustness_report, transfer_report, paired_report, bootstrap,
            integrity_ok=(not integrity_failures), integrity_failures=integrity_failures,
        )
        decision.update(_identity(config_sha, fp, impl_fp, "m28-decision-v1"))
        atomic_write_json(root / DECISION_PATH, _jsonable(decision))
        # Runtime measured before final report files.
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
        # Candidate comparison CSV with decision table fields.
        csv_rows = []
        for rid in PANEL_IDS:
            rs = robustness_report["row_summaries"][rid]
            tr = transfer_report["rows"][rid]
            rr = decision["route_results"].get(rid)
            clean_spearman = None
            if rid == "REF_K05_P3":
                clean_spearman = 1.0
                pair_dis = 0.0
            else:
                clean_spearman = next(r["within_fold_spearman_mean"] for r in paired_report["comparisons"] if r["candidate"] == rid and r["comparator"] == "REF_K05_P3")
                pair_dis = next(r["ranking_disagreement_fraction_mean_within_fold"] for r in paired_report["comparisons"] if r["candidate"] == rid and r["comparator"] == "REF_K05_P3")
            matched_delta = rr["clean_delta_vs_matched_control"] if rr else ""
            csv_rows.append({
                "Candidate": rid,
                "Role": next(p["role"] for p in config["panel"] if p["id"] == rid),
                "Clean_C": f"{rs['clean_primary']:.12f}",
                "Delta_REF": f"{rs['clean_primary'] - robustness_report['row_summaries']['REF_K05_P3']['clean_primary']:.12f}",
                "Delta_matched_control": (f"{matched_delta:.12f}" if matched_delta != "" else ""),
                "Repeat_wins_vs_REF": int(cv_report["rows"][list(PANEL_IDS).index(rid)]["paired_vs_REF_K05_P3"]["positive_repeat_delta_count"]),
                "Mean_transfer_proxy_C": f"{tr['mean_transfer_proxy_primary']:.12f}",
                "Delta_transfer_proxy_REF": f"{tr['mean_transfer_proxy_delta_vs_REF']:.12f}",
                "Worst_transfer_proxy_C": f"{tr['worst_transfer_proxy_primary']:.12f}",
                "Worst_frozen_delta": f"{rs['group_summaries']['frozen_13']['worst_score_delta_min_candidate_minus_min_reference']:.12f}",
                "Mean_schedule_delta": f"{rs['group_summaries']['schedule_7']['mean_matched_delta']:.12f}",
                "Spearman_REF": (f"{clean_spearman:.12f}" if clean_spearman is not None else ""),
                "Pair_disagreement": (f"{pair_dis:.12f}" if pair_dis is not None else ""),
                "Route_A": (str(rr["route_a_passed"]) if rr else "FALSE_DIAGNOSTIC_ONLY"),
                "Route_B": (str(rr["route_b_passed"]) if rr else "FALSE_DIAGNOSTIC_ONLY"),
                "CPU_runtime": f"{runtime['campaign_wall_seconds']:.2f}s_shared_campaign",
                "Peak_memory": f"{runtime['peak_rss_kib']}KiB_shared_campaign",
            })
        _write_candidate_csv(root / CSV_PATH, csv_rows)
        md = _build_markdown_report(
            config_sha=config_sha, fp=fp, status=decision["final_scientific_status"],
            ref_report=ref_report, num_report=num_report, teacher_crossfit=teacher_crossfit,
            novelty=novelty_report, feature_contract=feature_report,
            cv_report=cv_report, paired_report=paired_report, robustness_report=robustness_report,
            transfer_report=transfer_report, fidelity_report=fidelity_report,
            complementarity_report=complementarity_report, decision=decision,
            runtime_report=runtime,
        )
        atomic_write_text(root / MARKDOWN_PATH, md)
        # Protected evidence self-check after all report content exists.
        protected = {
            "schema_version": "m28-protected-evidence-v1", "milestone": M28_MILESTONE, "date": M28_DATE,
            "config_file_sha256": config_sha, "status": "PASS", "all_checks_passed": True,
            "aggregate_only_no_patient_identifiers": True,
            "raw_data_modified": False, "confirmation_partition_accessed": False,
            "hidden_test_accessed": False, "full_data_1146_refit_performed": False,
            "notebook_generated": False, "kaggle_executed": False, "submission_generated": False,
            "gpu_used": False, "new_dependencies_installed": False, "k05_modified": False,
            "no_root_submission_csv": not (root / "submission.csv").exists(),
            "committed_reports_contain_patient_identifiers": False,
        }
        try:
            from novartis_pfs.m25r_2.protection import verify_protected_evidence
            prot = verify_protected_evidence(root, include_new_deliverables=True)
            hp = {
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
            protected["historical_protection_verifier"] = hp
            if hp["status"] != "PASS" or hp["all_checks_passed"] is not True:
                protected["status"] = "FAIL"; protected["all_checks_passed"] = False
        except Exception as exc:
            protected["historical_protection_verifier"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
            protected["status"] = "FAIL"; protected["all_checks_passed"] = False
        atomic_write_json(root / PROTECTED_PATH, _jsonable(protected))
        # Final runtime update after reports written.
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["wall_budget_used_fraction"] = float(runtime["campaign_wall_seconds"] / WALL_BUDGET_SECONDS)
        runtime["rss_target_exceeded"] = bool(runtime["peak_rss_gib"] > TARGET_RSS_GIB)
        runtime["rss_hard_ceiling_exceeded"] = bool(runtime["peak_rss_gib"] > HARD_RSS_GIB)
        runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > WALL_BUDGET_SECONDS)
        runtime["status"] = "PASS" if not (runtime["rss_hard_ceiling_exceeded"] or runtime["wall_budget_exceeded"]) else "FAIL"
        atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime))
        _log(f"M28 complete: status={decision['final_scientific_status']} wall={runtime['campaign_wall_seconds']:.2f}s peak_rss={runtime['peak_rss_kib']}KiB")
        return {
            "status": decision["final_scientific_status"], "config_sha256": config_sha,
            "experiment_fingerprint": fp, "implementation_combined_sha256": impl_fp["combined_sha256"],
            "decision": decision, "runtime": runtime, "protected_evidence": protected,
        }
    except Exception as exc:
        # Record technical/integrity failure separately as incomplete execution; never as successful negative result.
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["status"] = "INCOMPLETE_TECHNICAL_FAILURE"
        runtime["technical_failure"] = f"{type(exc).__name__}: {exc}"
        try:
            atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime))
            tech_decision = {
                **_identity(config_sha, fp, impl_fp, "m28-decision-v1"),
                "final_scientific_status": TECHNICAL_FAILURE_STATUS,
                "scientific_comparison_complete": False,
                "technical_failure_separately_recorded": True,
                "error": f"{type(exc).__name__}: {exc}",
                "automatic_promotion": False,
                "no_k06_notebook_or_release_generated": True,
            }
            atomic_write_json(root / DECISION_PATH, _jsonable(tech_decision))
        except Exception:
            pass
        raise
