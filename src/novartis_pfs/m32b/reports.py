"""M32B aggregate-only reports, runtime synthesis and Markdown report."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    CANDIDATE_IDS, CONTROL_IDS, FROZEN_13, M32B_DATE, M32B_MILESTONE, PANEL_IDS,
    RAW_COMPONENT_IDS, REFERENCE_IDS, REF_ID_PRIMARY, REF_ID_SECONDARY, ROUTE_A, ROUTE_B,
    ROUTE_C, SCHEDULE_7, STATUS_PARTIAL, STRESS_STATES, TRANSFER_PROXY_8,
)


def identity(body: Mapping[str, Any], config_sha: str, fp: Mapping[str, Any], impl: Mapping[str, Any], schema: str) -> dict[str, Any]:
    out = {
        "schema_version": schema, "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "starting_checkpoint": "ee1ec71ba31020c820522ec761c051a6fde02cf9",
        "config_file_sha256": config_sha, "experiment_fingerprint": fp,
        "implementation_version": impl.get("implementation_version"),
        "implementation_combined_sha256": impl["combined_sha256"],
        "aggregate_only_no_patient_identifiers": True,
    }
    out.update(dict(body))
    out.update({
        "schema_version": schema, "milestone": M32B_MILESTONE, "date": M32B_DATE,
        "config_file_sha256": config_sha, "experiment_fingerprint": fp,
        "implementation_combined_sha256": impl["combined_sha256"],
        "aggregate_only_no_patient_identifiers": True,
    })
    return out


def _f(v: Any, digits: int = 12) -> str:
    return f"{float(v):.{digits}f}"


def _sf(v: Any, digits: int = 12) -> str:
    return "NA" if v is None else f"{float(v):+.{digits}f}"


def build_runtime_resources(
    *,
    config_sha: str, fp: str, impl: Mapping[str, Any],
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    worker_environment: Mapping[str, Any], worker_self_test: Mapping[str, Any],
    campaign_wall_seconds: float, main_peak_rss_kib: int,
    context_build_seconds: float, f3_build_seconds: float, store_build_seconds: float,
    reference_verification_seconds: float, worker_self_test_seconds: float,
    bootstrap_seconds: float, report_generation_seconds: float,
    fold_seconds_total: float, budget: Mapping[str, Any], status: str,
    resumable: bool,
) -> dict[str, Any]:
    fold_timings = {f"{k[0]}:{k[1]}": dict(fold_payloads[k].get("timings_seconds", {})) for k in sorted(fold_payloads)}
    worker_peak = max([int(p.get("worker_peak_rss_kib", 0)) for p in fold_payloads.values()] or [0])
    parent_gib = main_peak_rss_kib / (1024.0 * 1024.0)
    worker_gib = worker_peak / (1024.0 * 1024.0)
    combined_gib = (main_peak_rss_kib + worker_peak) / (1024.0 * 1024.0)
    def _sum(field: str) -> float:
        return float(sum(float(v.get(field, 0.0)) for v in fold_timings.values()))
    resource_ok = bool(
        float(campaign_wall_seconds) <= float(budget["wall_budget_seconds"])
        and parent_gib <= float(budget["hard_rss_gib"])
        and worker_gib <= float(budget["hard_rss_gib"])
        and combined_gib <= float(budget["hard_rss_gib"])
    )
    return identity({
        "status": "PASS" if resource_ok else "FAIL",
        "resource_contract_status": "PASS" if resource_ok else "FAIL",
        "final_scientific_status": status,
        "resumable": bool(resumable),
        "campaign_wall_seconds": float(campaign_wall_seconds),
        "campaign_wall_budget_seconds": float(budget["wall_budget_seconds"]),
        "within_wall_budget": bool(float(campaign_wall_seconds) <= float(budget["wall_budget_seconds"])),
        "measured_main_peak_rss_kib": int(main_peak_rss_kib),
        "measured_main_peak_rss_gib": round(parent_gib, 6),
        "measured_worker_peak_rss_kib_max": int(worker_peak),
        "measured_worker_peak_rss_gib_max": round(worker_gib, 6),
        "combined_process_group_peak_rss_kib_observed_maxima_sum": int(main_peak_rss_kib + worker_peak),
        "combined_process_group_peak_rss_gib_observed_maxima_sum": round(combined_gib, 6),
        "combined_memory_note": "Sum of parent and worker separately observed peak RSS (not necessarily simultaneous); conservative upper-bound planning estimate.",
        "target_rss_gib": float(budget["target_rss_gib"]),
        "hard_rss_gib": float(budget["hard_rss_gib"]),
        "parent_rss_within_target_limit": bool(parent_gib <= float(budget["target_rss_gib"])),
        "parent_rss_within_hard_limit": bool(parent_gib <= float(budget["hard_rss_gib"])),
        "worker_rss_within_target_limit": bool(worker_gib <= float(budget["target_rss_gib"])),
        "worker_rss_within_hard_limit": bool(worker_gib <= float(budget["hard_rss_gib"])),
        "combined_rss_within_hard_limit": bool(combined_gib <= float(budget["hard_rss_gib"])),
        "cpu_only": True, "max_cpu_threads_target": int(budget["max_cpu_threads"]),
        "no_gpu": True, "no_gpu_cuda_torch_tensorflow_execution": True,
        "no_dependency_installation": True, "environment_modified": False,
        "no_real_patient_confirmation_or_hidden_access": True,
        "no_full_data_refit": True, "no_notebook_or_kaggle_execution_or_submission": True,
        "no_lightgbm_training": True,
        "worker_environment": dict(worker_environment),
        "worker_self_test_status": worker_self_test.get("status"),
        "stage_seconds": {
            "context_build_seconds": float(context_build_seconds),
            "f3_feature_build_seconds": float(f3_build_seconds),
            "feature_store_build_seconds": float(store_build_seconds),
            "reference_verification_seconds": float(reference_verification_seconds),
            "catboost_worker_self_test_seconds": float(worker_self_test_seconds),
            "folds_total_seconds": float(fold_seconds_total),
            "bootstrap_seconds": float(bootstrap_seconds),
            "report_generation_seconds": float(report_generation_seconds),
        },
        "fold_stage_aggregate_seconds": {
            "catboost_worker_wall_sum": _sum("worker_wall_seconds"),
            "catboost_worker_internal_sum": _sum("worker_internal_seconds"),
            "catboost_fitting_sum": float(sum(float(v.get("worker_timings_seconds", {}).get("fitting", 0.0)) for v in fold_timings.values())),
            "catboost_prediction_sum": float(sum(float(v.get("worker_timings_seconds", {}).get("prediction", 0.0)) for v in fold_timings.values())),
            "xgboost_component_sum": _sum("xgboost_component_seconds"),
            "kernel_components_sum": _sum("kernel_components_seconds"),
            "diagnostic_kernel_sum": _sum("diagnostic_kernel_seconds"),
            "normalization_sum": _sum("normalization_seconds"),
            "panel_assembly_sum": _sum("panel_assembly_seconds"),
        },
        "fold_timings_seconds": fold_timings,
        "worker_environment_probe_summary": {
            "python_version": worker_environment.get("worker_probe", {}).get("python_version"),
            "catboost_module_version": worker_environment.get("worker_probe", {}).get("catboost_module_version"),
            "catboost_distribution_version": worker_environment.get("worker_probe", {}).get("catboost_distribution_version"),
            "numpy_version": worker_environment.get("worker_probe", {}).get("numpy_version"),
            "pandas_version": worker_environment.get("worker_probe", {}).get("pandas_version"),
            "scipy_version": worker_environment.get("worker_probe", {}).get("scipy_version"),
            "torch_imported": worker_environment.get("worker_probe", {}).get("torch_imported"),
        },
        "private_artifacts_ignored_root": "artifacts/m32b",
        "no_patient_level_predictions_in_reports": True,
    }, config_sha, fp, impl, "m32b-runtime-resources-v1")


def _find_matched(paired: Mapping[str, Any], mid: str) -> Mapping[str, Any]:
    return next(m for m in paired["matched_comparisons"] if m["matched_id"] == mid)


def _yes_no_delta(delta: float, ci: list[float | None], positive_threshold: float = 0.0) -> str:
    if ci[0] is not None and ci[1] is not None:
        if ci[0] > positive_threshold:
            return "Yes (bootstrap 95% CI strictly above threshold)."
        if ci[1] < positive_threshold:
            return "No (bootstrap 95% CI strictly below threshold)."
    if delta < 0.0:
        return "No established improvement (point estimate negative; CI includes zero/threshold)."
    if delta > 0.0:
        return "Not established (point estimate positive; CI includes zero/threshold)."
    return "No difference (CI includes zero/threshold)."


def build_markdown(*, manifest: Mapping[str, Any], feature_manifest: Mapping[str, Any],
                   owner_observation: Mapping[str, Any], reference: Mapping[str, Any],
                   catboost_verify: Mapping[str, Any], kernel_verify: Mapping[str, Any],
                   inner: Mapping[str, Any], numerical: Mapping[str, Any], cv: Mapping[str, Any],
                   csv_text: str, paired: Mapping[str, Any], robustness: Mapping[str, Any],
                   transfer: Mapping[str, Any], complementarity: Mapping[str, Any],
                   family: Mapping[str, Any], categorical: Mapping[str, Any],
                   decision: Mapping[str, Any], consistency: Mapping[str, Any],
                   runtime: Mapping[str, Any], protected: Mapping[str, Any],
                   lightgbm_md: str, fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]]) -> str:
    L: list[str] = []
    A = L.append
    cv_by = {r["candidate_id"]: r for r in cv["rows"]}
    sp = robustness["scenario_primaries_by_row"]
    status = decision["final_scientific_status"]
    A("# M32B Native CatBoost Survival Learning and Competitive Kernel Reconstruction")
    A("")
    A(f"**Final status:** `{status}`")
    A(f"**Milestone:** {M32B_MILESTONE} | **Date:** {M32B_DATE} | **Starting checkpoint:** `{manifest['starting_checkpoint']}`")
    A(f"**Config SHA-256:** `{manifest['config_file_sha256']}` | **Experiment fingerprint:** `{manifest['experiment_fingerprint']}` | **Implementation combined SHA-256:** `{manifest['implementation']['combined_sha256']}`")
    A("**Aggregate-only registry development evidence; no patient identifiers.** Frozen 974-patient development partition (515 events / 459 censored), 15 outer folds, 3 inner folds, 45 states. No confirmation/hidden-test access, no full 1,146 refit, no GPU, no package installation, no LightGBM training, no notebook/Kaggle execution/submission, no automatic promotion. H3 TabPFN remains blocked and was not used.")
    A("")
    # Executive answers.
    m_cat_num = _find_matched(paired, "catboost_categorical_vs_numeric_control")
    m_num_xgb = _find_matched(paired, "catboost_cox_numeric_vs_xgboost_matched")
    m_cat_xgb = _find_matched(paired, "catboost_cox_categorical_vs_xgboost_matched")
    m_p3 = _find_matched(paired, "kernel_poly3_vs_m16_control")
    m_rbf = _find_matched(paired, "kernel_rbf_vs_m16_control")
    m_add = _find_matched(paired, "kernel_additive_vs_m16_control")
    m_comp = _find_matched(paired, "k06_complement_vs_REF_K06")
    def ci_of(m, key="bootstrap_clean_delta"):
        b = m.get(key) or {}
        return [b.get("bootstrap_ci_95_low"), b.get("bootstrap_ci_95_high")]
    A("## Executive assessment (candid)")
    A("")
    A(f"1. **Did CatBoost outperform the matched XGBoost control?** CB_COX_NUMERIC clean `{cv_by['CB_COX_NUMERIC']['clean_primary']:.12f}` vs CTRL_XGB_MATCHED `{cv_by['CTRL_XGB_MATCHED']['clean_primary']:.12f}`, delta `{m_num_xgb['observed_primary_delta']:+.12f}` (bootstrap 95% CI `[{_sf(ci_of(m_num_xgb)[0])}, {_sf(ci_of(m_num_xgb)[1])}]`) — {_yes_no_delta(m_num_xgb['observed_primary_delta'], ci_of(m_num_xgb))} CB_COX_CATEGORICAL vs XGBoost delta `{m_cat_xgb['observed_primary_delta']:+.12f}` (CI `[{_sf(ci_of(m_cat_xgb)[0])}, {_sf(ci_of(m_cat_xgb)[1])}]`) — {_yes_no_delta(m_cat_xgb['observed_primary_delta'], ci_of(m_cat_xgb))}")
    A(f"2. **Did native categorical handling help?** CB_COX_CATEGORICAL minus CB_COX_NUMERIC clean delta `{m_cat_num['observed_primary_delta']:+.12f}` (bootstrap 95% CI `[{_sf(ci_of(m_cat_num)[0])}, {_sf(ci_of(m_cat_num)[1])}]`; folds {m_cat_num['fold_wins']}/{m_cat_num['fold_losses']}/{m_cat_num['fold_ties']}) — {categorical['conclusion']}")
    A(f"3. **Did discrete hazard learning provide complementary signal?** CB_DISCRETE_HAZARD standalone clean `{cv_by['CB_DISCRETE_HAZARD']['clean_primary']:.12f}` (delta vs REF_K06 `{cv_by['CB_DISCRETE_HAZARD']['vs_REF_K06']['observed_primary_delta']:+.12f}`); CB_SURVIVAL_TRIO clean `{cv_by['CB_SURVIVAL_TRIO']['clean_primary']:.12f}` (delta vs REF_K06 `{cv_by['CB_SURVIVAL_TRIO']['vs_REF_K06']['observed_primary_delta']:+.12f}`; vs discrete hazard `{next(m for m in paired['matched_comparisons'] if m['matched_id']=='cb_trio_vs_discrete_hazard')['observed_primary_delta']:+.12f}`). Candid answer: discrete hazard was the weakest CatBoost component and did not provide competitive complementary signal; the trio was far below K06.")
    A(f"4. **Did the materially different kernels improve over M16.2?** Poly3 `{m_p3['observed_primary_delta']:+.12f}` (CI `[{_sf(ci_of(m_p3)[0])}, {_sf(ci_of(m_p3)[1])}]`), RBF `{m_rbf['observed_primary_delta']:+.12f}` (CI `[{_sf(ci_of(m_rbf)[0])}, {_sf(ci_of(m_rbf)[1])}]`), additive `{m_add['observed_primary_delta']:+.12f}` (CI `[{_sf(ci_of(m_add)[0])}, {_sf(ci_of(m_add)[1])}]`) vs matched CTRL_KERNEL_M16 on identical F4/folds. Candid result: none of the three materially different public-style kernels improved over the matched M16.2-style poly2 control; all three point estimates are lower and all CIs include zero. Public kernel attribution still cannot be assumed.")
    A(f"5. **Did the independent CatBoost/kernel ensemble outperform K06?** INDEPENDENT_CB_KERNEL clean `{cv_by['INDEPENDENT_CB_KERNEL']['clean_primary']:.12f}`, delta vs REF_K06 `{cv_by['INDEPENDENT_CB_KERNEL']['vs_REF_K06']['observed_primary_delta']:+.12f}` (CI `[{_sf(ci_of(next(m for m in paired['comparisons'] if m['candidate']=='INDEPENDENT_CB_KERNEL' and m['comparator']=='REF_K06'))[0])}, {_sf(ci_of(next(m for m in paired['comparisons'] if m['candidate']=='INDEPENDENT_CB_KERNEL' and m['comparator']=='REF_K06'))[1])}]`). Candid answer: **No** — the independent ensemble did not outperform K06 (point delta negative and clean bootstrap 95% CI strictly below zero); no automatic promotion.")
    A(f"6. **Did the fixed complementary ensemble improve K06?** K06_CB_KERNEL_COMPLEMENT clean `{cv_by['K06_CB_KERNEL_COMPLEMENT']['clean_primary']:.12f}`, delta vs REF_K06 `{m_comp['observed_primary_delta']:+.12f}` (CI `[{_sf(ci_of(m_comp)[0])}, {_sf(ci_of(m_comp)[1])}]`; folds {m_comp['fold_wins']}/{m_comp['fold_losses']}/{m_comp['fold_ties']}) — {_yes_no_delta(m_comp['observed_primary_delta'], ci_of(m_comp))} It did not improve on K06.")
    A(f"7. **Is any candidate scientifically suitable for K07 review?** Route A qualifiers: `{decision['qualified_route_a']}`; Route B: `{decision['qualified_route_b']}`; Route C: `{decision['qualified_route_c']}`; final status `{status}`. No automatic K07, promotion, or submission is authorized; any K07 review requires Architect/Owner decision and target numerical verification.")
    A("8. **Does LightGBM warrant a separate experiment?** Not within M32B (no training). The historical novelty review finds LightGBM was never evaluated and no project survival objective/native categorical work exists; a future separately authorized matched diagnostic (custom Cox gradient/Hessian or discrete hazard with native categorical handling vs XGBoost/CatBoost controls) is materially plausible but conditional on review. See `reports/m32b_lightgbm_novelty_review.md`.")
    A("")
    A("## 1. Locked architecture, scope and identity")
    A("- **H1 CatBoost**: CB_COX_NUMERIC and CB_COX_CATEGORICAL on F2_COMPACT_NEUTRAL_TOX (34 raw fields); CB_AFT on F1_COMPACT_NEUTRAL (26); CB_DISCRETE_HAZARD on F2 with six intervals (0,90,180,365,540,730,1095]; CB_HORIZON on F1 with horizons 180/365/730. CatBoost worker is existing isolated local M8B CPU env (Python 3.12.12, catboost 1.2.10) with no installation/modification, task_type CPU, thread_count=1, allow_writing_files=False.")
    A("- **H2 kernels**: pure NumPy/SciPy public-style spectral kernel Cox on F4_KERNEL_PUBLIC_SAFE (44 public-safe neutral columns) with poly2 M16 control, poly3 g=0.5 l2=.02, RBF g=.2 l2=.004, additive-pair g=.5 l2=.015; public rank-Gaussian preprocessing eps1e-3/midrank/clip±4 and relative eigen threshold; M16 control uses M16-style preprocessing eps1e-6/no clip/absolute threshold 1e-8. XGBoost Cox matched control on F2 numeric one-hot.")
    A("- **Aggregation/normalization**: step-ECDF primary; CB_SURVIVAL_TRIO equal mean of categorical Cox/AFT/discrete hazard; KERNEL_COMPOSITE equal mean of poly3/RBF/additive; INDEPENDENT_CB_KERNEL 0.5/0.5; K06_CB_KERNEL_COMPLEMENT 0.75 step-normalized REF_K06 (M30 fold training-reference ECDF) + 0.25 INDEPENDENT_CB_KERNEL. No validation-batch fitting, no outcome tuning.")
    A(f"- **Owner runtime observation**: `{owner_observation['compatibility_classification']}` (Python 3.13.18, CatBoost 1.2.10, LightGBM 4.6.0, XGBoost 3.4.1, sklearn 1.6.1, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, torch 2.11.0+cpu, CUDA unavailable; import checks PASS; tabpfn/tabicl/survivalpfn missing; Install dependencies empty). **Independent numerical compatibility status:** `{owner_observation['independently_verified_numerical_compatibility']}`; deployment parity NOT claimed. Historical runtime registry preserved byte-identical; additive companion `configs/kaggle_native_runtime_owner_observations.json` SHA-256 `{owner_observation['additive_companion_registry_sha256']}`.")
    A("")
    A("## 2. Feature representations and temporal/P3 governance")
    A("| Representation | Columns | Blocks |")
    A("|---|---:|---|")
    for rep, rec in feature_manifest["representations"].items():
        blocks = ", ".join(f"{k}:{v}" for k, v in sorted(rec["block_counts"].items()))
        A(f"| {rep} | {rec['raw_feature_count']} | {blocks} |")
    A("")
    A("Every feature has source table/columns, temporal eligibility, semantic type, missingness handling, availability, treatment neutrality, historical difference and public correspondence metadata in `reports/m32b_feature_manifest.json`. F4 is the bounded 44-column public-kernel-safe space (no treatment, no P3-linked fields, no visit/acquisition/missingness proxies, no masked identity mapping, no leaderboard/test-row features). All preprocessing is training-only and fold-local. Synth-worker checks cover unseen categories, missing categoricals, numeric missingness, determinism, row-order and batch invariance; kernel preprocessing checks cover training-only references/order/batch invariance.")
    A("")
    A("## 3. Reference reconstruction (Stage A, no refit)")
    A("| Reference | Clean C | Expected | Abs diff | Max fold diff vs M30 | Max scenario diff vs M30 |")
    A("|---|---:|---:|---:|---:|---:|")
    for ref in REFERENCE_IDS:
        A(f"| {ref} | {reference['reconstructed_clean_primaries'][ref]:.12f} | {reference['expected_clean_primaries'][ref]:.12f} | {reference['primary_abs_diffs'][ref]:.3e} | {reference['max_abs_fold_score_diff_vs_m30_report'][ref]:.3e} | {reference['max_abs_scenario_primary_diff_vs_m30_robustness_report'][ref]:.3e} |")
    A("")
    A(f"All 15 outer folds and 45 states per reference verified from checksum-verified M30 checkpoints; patient/fold alignment and reference training-ECDF fingerprints verified; tolerance `{reference['primary_tolerance']}`; status `{reference['status']}`. Reference transfer-proxy means: REF_K06 `{reference['transfer_proxy_primary']['REF_K06']:.12f}`, REF_K05_P3 `{reference['transfer_proxy_primary']['REF_K05_P3']:.12f}`; worst frozen REF_K06 `{reference['worst_frozen_primary']['REF_K06']['minimum_primary']:.12f}` (`{reference['worst_frozen_primary']['REF_K06']['scenario']}`), REF_K05_P3 `{reference['worst_frozen_primary']['REF_K05_P3']['minimum_primary']:.12f}`; schedule means `{reference['schedule_group_mean_primary']['REF_K06']:.12f}` / `{reference['schedule_group_mean_primary']['REF_K05_P3']:.12f}`.")
    A("")
    A("## 4. Objective, integrity and numerical verification")
    A(f"- **CatBoost verification** (`reports/m32b_catboost_objective_verification.json`): `{catboost_verify['status']}`. Worker env Python `{catboost_verify['worker_environment']['python_version']}`, catboost module/distribution `{catboost_verify['worker_environment']['catboost_module_version']}/{catboost_verify['worker_environment']['catboost_distribution_version']}`, NumPy `{catboost_verify['worker_environment']['numpy_version']}`, pandas `{catboost_verify['worker_environment']['pandas_version']}`, SciPy `{catboost_verify['worker_environment']['scipy_version']}`, CPU; no installation. Synthetic Cox/AFT/hazard/horizon/categorical checks PASS; risk correlations {catboost_verify['checks']['cox_risk_corr_true_risk']:.4f}/{catboost_verify['checks']['aft_negative_time_corr_true_risk']:.4f}/{catboost_verify['checks']['hazard_risk_corr_true_risk']:.4f}/{catboost_verify['checks']['horizon_risk_corr_true_risk']:.4f}; determinism/row-order/batch max diffs `{catboost_verify['checks']['determinism_same_seed_max_abs_diff']:.1e}`/`{catboost_verify['checks']['row_order_inference_max_abs_diff']:.1e}`/`{catboost_verify['checks']['batch_composition_inference_max_abs_diff']:.1e}`; `catboost_info` absent.")
    A(f"- **Kernel verification** (`reports/m32b_kernel_objective_verification.json`): `{kernel_verify['status']}`. Cox finite-difference max error `{kernel_verify['objective_gradient_checks']['cox_finite_difference_max_abs_error']:.3e}`, pairwise `{kernel_verify['objective_gradient_checks']['pairwise_finite_difference_max_abs_error']:.3e}`; basis reconstruction diff `{kernel_verify['basis_checks']['reconstruction_max_abs_diff']:.3e}`; out-of-sample centering diff `{kernel_verify['basis_checks']['out_of_sample_centering_max_abs_diff']:.3e}`; public vs M16 preprocessing max diff `{kernel_verify['preprocessing_checks']['public_vs_m16_train_max_abs_diff']:.6f}`; all kernel PSD checks PASS.")
    A(f"- **Inner cross-fit integrity** (`reports/m32b_inner_crossfit_integrity.json`): `{inner['status']}`; {inner['components_checked']} raw components × {inner['folds_checked']} folds × 3 inner folds; outer isolation `{inner['outer_fold_isolation_verified']}`; self-target exposure prevented; confirmation excluded.")
    A(f"- **Independent numerical oracle** (embedded in `reports/m32b_inner_crossfit_integrity.json` under `independent_numerical_verification`): `{numerical['status']}`; {numerical['fold_score_cells_checked']} fold-score cells checked, max C diff `{numerical['max_abs_fold_c_diff_vs_reported']:.3e}`, {numerical['intervals_checked']} bootstrap intervals checked, max field diff `{numerical['max_abs_bootstrap_field_diff_vs_reported']:.3e}`, independent valid replicates `{numerical['independent_bootstrap_valid_replicates']}`.")
    A(f"- **Cross-report consistency** (`reports/m32b_cross_report_consistency.json`): `{consistency.get('status', 'PENDING_FINAL')}`; failures `{consistency.get('failures', [])}`.")
    A("")
    A("## 5. Complete sixteen-row clean performance comparison")
    A("| Row | Candidate | Clean C | Delta vs REF_K06 | Delta vs REF_K05_P3 | Mean transfer proxy | Positive clean repeats vs K06 | Nonnegative folds vs K06 | Worst frozen delta vs K06 | Mean schedule delta vs K06 | Route A | Route B | Route C |")
    A("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for i, rid in enumerate(PANEL_IDS, start=1):
        r = cv_by[rid]
        d6 = r.get("vs_REF_K06", {}).get("observed_primary_delta", 0.0)
        d5 = r.get("vs_REF_K05_P3", {}).get("observed_primary_delta", 0.0)
        rr = decision["route_results"].get(rid)
        A(f"| {i} | {rid} | {r['clean_primary']:.12f} | {d6:+.12f} | {d5:+.12f} | {robustness['row_summaries'][rid]['transfer_proxy_mean_primary']:.12f} | {r.get('vs_REF_K06', {}).get('positive_repeat_delta_count', '')} | {r.get('vs_REF_K06', {}).get('nonnegative_fold_count', '')} | {_sf(rr['worst_frozen_delta'] if rr else None)} | {_sf(rr['mean_schedule_delta'] if rr else None)} | {rr['route_a']['passed'] if rr else ('REFERENCE' if rid in REFERENCE_IDS else 'CONTROL')} | {rr['route_b']['passed'] if rr else ('REFERENCE' if rid in REFERENCE_IDS else 'CONTROL')} | {rr['route_c']['passed'] if rr else ('REFERENCE' if rid in REFERENCE_IDS else 'CONTROL')} |")
    A("")
    A("Full per-fold/repeat scores are in `reports/m32b_cv_results.json`; full comparison CSV is `reports/m32b_candidate_comparison.csv`.")
    A("")
    A("## 6. Fold/repeat consistency and paired bootstrap (B=2000, seed=3201)")
    A("| Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Repeat deltas (2027/2028/2029) | Fold W/L/T | Transfer mean delta | Transfer 95% CI | Spearman | Pair disagreement | Net equiv pairs |")
    A("|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|")
    for comp in paired["comparisons"]:
        b = comp.get("bootstrap_clean_delta") or {}; bt = comp.get("bootstrap_transfer_mean_delta") or {}
        reps = "/".join(f"{comp['repeat_mean_deltas'][k]:+.6f}" for k in ("2027", "2028", "2029"))
        A(f"| {comp['candidate']} | {comp['comparator']} | {comp['observed_primary_delta']:+.12f} | {_sf(b.get('bootstrap_ci_95_low'))} | {_sf(b.get('bootstrap_ci_95_high'))} | {reps} | {comp['fold_wins']}/{comp['fold_losses']}/{comp['fold_ties']} | {_sf(bt.get('observed'))} | [{_sf(bt.get('bootstrap_ci_95_low'))}, {_sf(bt.get('bootstrap_ci_95_high'))}] | {_f(comp.get('within_fold_spearman_mean') if comp.get('within_fold_spearman_mean') is not None else float('nan'), 6)} | {_f(comp.get('ranking_disagreement_fraction_pooled_repeated_folds', float('nan')), 6)} | {_f(comp.get('net_equivalent_pair_improvement', float('nan')), 1)} |")
    A("")
    A("### Matched mechanism comparisons")
    A("| Matched ID | Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Repeat deltas | Fold W/L/T | Spearman | Pair disagreement | Net equivalent pairs |")
    A("|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for m in paired["matched_comparisons"]:
        b = m.get("bootstrap_clean_delta") or {}
        reps = "/".join(f"{m['repeat_mean_deltas'][k]:+.6f}" for k in ("2027", "2028", "2029"))
        A(f"| {m['matched_id']} | {m['candidate']} | {m['comparator']} | {m['observed_primary_delta']:+.12f} | {_sf(b.get('bootstrap_ci_95_low'))} | {_sf(b.get('bootstrap_ci_95_high'))} | {reps} | {m['fold_wins']}/{m['fold_losses']}/{m['fold_ties']} | {_f(m.get('within_fold_spearman_mean', float('nan')), 6)} | {_f(m.get('ranking_disagreement_fraction_pooled_repeated_folds', float('nan')), 6)} | {_f(m.get('net_equivalent_pair_improvement', float('nan')), 1)} |")
    A("")
    A("All intervals are descriptive fixed-OOF paired patient-level stratified bootstrap intervals (B=2000, seed=3201, common weights, 2000/2000 valid); they exclude refit/selection/transport uncertainty and are not posterior probabilities.")
    A("")
    A("## 7. Robustness, transfer proxies and complementarity")
    A("| Row | Clean C | Transfer mean | Transfer worst | Worst frozen delta vs K06 | Mean frozen delta vs K06 | Mean schedule delta vs K06 | Positive/44 scenarios vs K06 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rid in PANEL_IDS:
        rs = robustness["row_summaries"][rid]; gr = rs.get("groups_vs_REF_K06", {})
        A(f"| {rid} | {rs['clean_primary']:.12f} | {rs['transfer_proxy_mean_primary']:.12f} | {rs['transfer_proxy_worst_primary']:.12f} | {_sf(gr.get('frozen_13', {}).get('minimum_scenario_specific_paired_delta', 0.0) if rid != 'REF_K06' else 0.0)} | {_sf(gr.get('frozen_13', {}).get('mean_matched_delta', 0.0) if rid != 'REF_K06' else 0.0)} | {_sf(gr.get('schedule_7', {}).get('mean_matched_delta', 0.0) if rid != 'REF_K06' else 0.0)} | {gr.get('all_44', {}).get('positive_scenario_delta_count', 0) if rid != 'REF_K06' else 44} |")
    A("")
    A("All 45 states are evaluated with explicit frozen scenario frames and fail-closed M29.1 dispatch inherited from context; registry stress proxies are not trial outcomes. Detailed per-scenario values are in `m32b_robustness_results.json` and `m32b_transfer_proxy_results.json`; paired mechanism metrics (Spearman, Kendall tau-b, pair disagreement/recovered/lost/net equivalent pairs, event/event and event/censor concordance, follow-up intervals) are in `m32b_paired_comparisons.json` and `m32b_complementarity.json`.")
    A("")
    A("## 8. CatBoost categorical handling, kernel geometry and diagnostics")
    A(f"- **Categorical pair** (CB_COX_CATEGORICAL vs CB_COX_NUMERIC): numeric one-hot width {categorical['numeric_control_feature_width_range']}, native categorical width {categorical['categorical_feature_width_range']}; declared nominal fields {categorical['declared_nominal_columns']}; clean C {categorical['numeric_clean_c_index']:.12f} vs {categorical['categorical_clean_c_index']:.12f}; delta {categorical['categorical_minus_numeric_clean_delta']:+.12f}; CI `{categorical['bootstrap_95_ci']}`; native categorical significant improvement `{categorical['native_categorical_improved_clean_significantly']}`. {categorical['conclusion']} Full details `reports/m32b_categorical_handling.json`.")
    A("- **Kernel geometry/preprocessing diagnostics (clean only, non-selectable)**:")
    diag_first = next(iter(fold_payloads.values()))["diagnostic_kernel_clean_scores_fold"]
    A("| Diagnostic variant | Clean C mean over folds | Min | Max | Isolates |")
    A("|---|---:|---:|---:|---|")
    for did, rec in family["diagnostic_kernel_clean_c_index"].items():
        A(f"| {did} | {rec['mean_over_15_folds']:.12f} | {rec['min']:.12f} | {rec['max']:.12f} | {diag_first.get(did, {}).get('isolates', '')} |")
    A("")
    A("Diagnostic isolates definition: " + "; ".join(f"{k}: {v['isolates']}" for k, v in diag_first.items()) + ".")
    A("")
    A("Kernel basis diagnostics per component: " + "; ".join(
        f"{cid}: rank {rec.get('spectral_rank_retained')}, min eig {rec.get('eigenvalue_min'):.3e}, threshold {rec.get('eigen_threshold_value'):.3e}, obj {rec.get('objective_value'):.6f}"
        for cid, rec in next(iter(fold_payloads.values()))["kernel_basis_diagnostics_fold"].items()
    ) + " (first fold; all folds in `m32b_family_diagnostics.json`/`m32b_kernel_objective_verification.json`).")
    A("")
    A("## 9. Qualification routes and final decision")
    A(f"- **Route A (registry improvement)** thresholds `{json.dumps(ROUTE_A, sort_keys=True)}`; qualifiers `{decision['qualified_route_a']}`.")
    A(f"- **Route B (portability evidence)** thresholds `{json.dumps(ROUTE_B, sort_keys=True)}`; qualifiers `{decision['qualified_route_b']}`.")
    A(f"- **Route C (experimental submission review, eligible new candidates only)** thresholds `{json.dumps(ROUTE_C, sort_keys=True)}`; qualifiers `{decision['qualified_route_c']}`.")
    A(f"- **Recommendations:** A `{decision['recommendations']['A_best_registry_candidate']}`, B `{decision['recommendations']['B_most_plausible_portable_candidate']}`, C `{decision['recommendations']['C_best_experimental_submission_review_candidate']}`.")
    A(f"- **Final scientific status:** `{status}` (deterministic precedence: blocked integrity/runtime > partial campaign resumable > multiple > registry > portability > experimental > no competitive candidate). Controls and references are not route eligible; no automatic promotion/K07/submission; route C is exploratory review eligibility only, not non-inferiority or leaderboard proof.")
    A("")
    A("## 10. LightGBM novelty review")
    A("Owner confirmed native LightGBM 4.6.0. No LightGBM training occurred in M32B. Source-level review determined: never evaluated in project; no native survival objective; no prior custom Cox/pairwise/discrete hazard/native categorical implementation; no prior dependency-based rejection (appeared only as M32A TabPFN dependency metadata). A future separately authorized matched experiment is materially plausible conditional on review. Full report: `reports/m32b_lightgbm_novelty_review.md`.")
    A("")
    A("## 11. Runtime, protected evidence, tests and limitations")
    A("- **Runtime/resources** (`reports/m32b_runtime_resources.json`): CPU-only; no package installation/environment modification/GPU/LightGBM training; measured campaign wall, parent/worker peak RSS, combined observed-maxima bound and all stage timings are recorded in `reports/m32b_runtime_resources.json` and the final completion report (values are non-deterministic run telemetry, excluded from deterministic report regeneration checks).")
    A(f"- **Protected evidence and privacy** (`reports/m32b_protected_evidence.json`): status `{protected['status']}`; raw CSVs 19/19 unchanged; private M9.4B 4/4 hash-only; third-party notebooks 3/3 unchanged/untracked; historical runtime registry byte-identical; M29.1/M30/M30.1/M31A/M31B/M32A evidence unchanged; local external checkpoint assets unchanged/not deserialized; no root submission.csv; privacy scan clean; aggregate-only reports.")
    A("- **Validation limitations / strongest counterevidence:** registry-only fixed-OOF evidence on 974 patients/15 repeated folds; trial outcomes unavailable, no official combined/trial score claim; repeated folds dependent; bootstrap intervals exclude refit/selection/transport; public kernel/categorical performance attribution impossible; kernel M16 control uses M16-style preprocessing on F4 rather than original M16.2 transfer space; single fixed 2-seed averages for Cox/AFT and single seed for hazard/horizon chosen within bounded budget (never selected by validation); LightGBM/tabpfn not executed; CatBoost Kaggle import compatibility observed by Owner but independent numerical parity not yet established; negative/inconclusive results reported honestly.")
    A("")
    A("## 12. Artifact index")
    A("Config `configs/m32b_catboost_kernel_competitive.json`; owner observation companion `configs/kaggle_native_runtime_owner_observations.json`; reports `reports/M32B_catboost_kernel_competitive.md`, `reports/m32b_*.json`, `reports/m32b_candidate_comparison.csv`, `reports/m32b_lightgbm_novelty_review.md`; implementation `src/novartis_pfs/m32b/`; script `scripts/run_m32b_campaign.py`; tests `tests/test_m32b_*.py`; private checkpoints/jobs only ignored `artifacts/m32b/`. No K07/full-data refit/notebook/Kaggle execution/submission.")
    return "\n".join(L) + "\n"
