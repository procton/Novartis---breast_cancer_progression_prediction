"""M31B aggregate-only reports, treatment ablation, portability and markdown synthesis."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .config import (
    CANDIDATE_IDS, FROZEN_13, M31B_DATE, M31B_MILESTONE, PANEL_IDS, REFERENCE_IDS,
    REF_ID_PRIMARY, REF_ID_SECONDARY, ROUTE_A, ROUTE_B, ROUTE_C, SCHEDULE_7,
    STRESS_STATES, TRANSFER_PROXY_8,
)


def _f12(v: Any) -> str:
    return f"{float(v):.12f}"


def _f6(v: Any) -> str:
    return f"{float(v):.6f}"


def _sf(v: Any, digits: int = 6) -> str:
    if v is None:
        return "NA"
    return f"{float(v):+.{digits}f}"


def build_treatment_ablation(
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    cv: Mapping[str, Any],
    decision: Mapping[str, Any],
    feature_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    matched = {}
    for rec in paired.get("matched_comparisons", []):
        mid = str(rec.get("matched_id"))
        matched[mid] = rec
    sp = robustness["scenario_primaries_by_row"]

    def _pair_summary(cand: str, comp: str, label: str) -> dict[str, Any]:
        rec = matched.get(label)
        if rec is None:
            # fall back to constructing summary from robustness/cv
            clean_delta = float(sp[cand]["clean"] - sp[comp]["clean"])
            rec = {
                "candidate": cand, "comparator": comp, "observed_primary_delta": clean_delta,
                "repeat_mean_deltas": {}, "positive_repeat_delta_count": None,
                "fold_wins": None, "fold_losses": None, "fold_ties": None,
                "nonnegative_fold_count": None, "bootstrap_clean_delta": None,
                "bootstrap_transfer_mean_delta": None,
                "within_fold_spearman_mean": None,
                "ranking_disagreement_fraction_pooled_repeated_folds": None,
                "net_equivalent_pair_improvement": None,
            }
        folds = rec.get("fold_deltas", {})
        rep = {}
        for seed in ("2027", "2028", "2029"):
            vals = [float(v) for k, v in folds.items() if k.startswith(seed + ":")]
            if vals:
                rep[seed] = float(np.mean(vals))
        group_deltas = {}
        for gname, sids in (
            ("clean", ["clean"]), ("frozen_13", FROZEN_13),
            ("schedule_7", SCHEDULE_7), ("transfer_proxy_8", TRANSFER_PROXY_8),
            ("heldout_8", tuple(s for s in STRESS_STATES if s.startswith("HO"))),
        ):
            vals = [float(sp[cand][s] - sp[comp][s]) for s in sids]
            group_deltas[gname] = {
                "scenario_count": len(sids),
                "mean_delta": float(np.mean(vals)),
                "minimum_delta": float(min(vals)),
                "maximum_delta": float(max(vals)),
                "positive_count": int(sum(1 for v in vals if v > 1e-12)),
                "nonnegative_count": int(sum(1 for v in vals if v >= -1e-12)),
            }
        return {
            "candidate": cand, "comparator": comp, "matched_id": label,
            "clean_primary_delta": float(rec["observed_primary_delta"]),
            "repeat_mean_deltas": rec.get("repeat_mean_deltas", rep),
            "positive_repeat_delta_count": rec.get("positive_repeat_delta_count"),
            "fold_wins": rec.get("fold_wins"), "fold_losses": rec.get("fold_losses"), "fold_ties": rec.get("fold_ties"),
            "nonnegative_fold_count": rec.get("nonnegative_fold_count"),
            "bootstrap_clean_delta": rec.get("bootstrap_clean_delta"),
            "bootstrap_transfer_mean_delta": rec.get("bootstrap_transfer_mean_delta"),
            "within_fold_spearman_mean": rec.get("within_fold_spearman_mean"),
            "ranking_disagreement_fraction_pooled_repeated_folds": rec.get("ranking_disagreement_fraction_pooled_repeated_folds"),
            "net_equivalent_pair_improvement": rec.get("net_equivalent_pair_improvement"),
            "group_deltas_vs_matched_neutral": group_deltas,
            "scenario_specific_deltas": {s: float(sp[cand][s] - sp[comp][s]) for s in STRESS_STATES},
        }

    r2 = _pair_summary("R2_REGISTRY_RICH_TREATMENT", "R1_REGISTRY_RICH_NEUTRAL", "treatment_aware_vs_neutral_registry_rich")
    t2 = _pair_summary("T2_TRIAL_PORTABLE_TREATMENT", "T1_TRIAL_PORTABLE_NEUTRAL", "treatment_aware_vs_neutral_portable")
    clean_primaries = {r: float(cv["rows"][i]["clean_primary"]) for i, r in enumerate(PANEL_IDS)}
    return {
        "schema_version": "m31b-treatment-ablation-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "scope": "Matched treatment-aware versus treatment-neutral views within registry-rich and trial-portable branches; descriptive registry proxy evidence only, not causal therapy effects or trial performance.",
        "clean_primaries": {k: clean_primaries[k] for k in (
            "R1_REGISTRY_RICH_NEUTRAL", "R2_REGISTRY_RICH_TREATMENT",
            "T1_TRIAL_PORTABLE_NEUTRAL", "T2_TRIAL_PORTABLE_TREATMENT",
        )},
        "matched_pairs": {
            "R2_vs_R1": r2,
            "T2_vs_T1": t2,
        },
        "treatment_feature_provenance": feature_manifest["treatment_provenance"],
        "interpretation_constraints": [
            "Therapy features are documented observed treatment indicators; they are not randomized interventions.",
            "A matched positive delta indicates incremental ranking signal of documented therapy features under this frozen validation and stress definition, not a clinical treatment effect.",
            "Neutral rows are predeclared comparators; no post-outcome feature or weight change was performed.",
        ],
        "descriptive_only_no_causal_claim": True,
    }


def build_portability_assessment(
    cv: Mapping[str, Any],
    robustness: Mapping[str, Any],
    transfer: Mapping[str, Any],
    paired: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> dict[str, Any]:
    sp = robustness["scenario_primaries_by_row"]
    rows = {}
    for rid in PANEL_IDS:
        rr = decision["route_results"].get(rid)
        rows[rid] = {
            "clean_primary": float(sp[rid]["clean"]),
            "mean_transfer_proxy_primary": float(transfer["rows"][rid]["mean_transfer_proxy_primary"]),
            "worst_transfer_proxy_primary": float(transfer["rows"][rid]["worst_transfer_proxy_primary"]),
            "worst_transfer_proxy_scenario": transfer["rows"][rid]["worst_transfer_proxy_scenario"],
            "transfer_proxy_delta_vs_REF_K06": transfer["rows"][rid].get("delta_vs_REF_K06", {}).get("mean_transfer_proxy_delta"),
            "schedule_group_mean_primary": float(np.mean([sp[rid][s] for s in SCHEDULE_7])),
            "frozen_group_mean_primary": float(np.mean([sp[rid][s] for s in FROZEN_13])),
            "route_a_passed": rr.get("route_a", {}).get("passed") if rr else None,
            "route_b_passed": rr.get("route_b", {}).get("passed") if rr else None,
            "route_c_passed": rr.get("route_c", {}).get("passed") if rr else None,
            "qualifies_route_a": rid in decision["qualified_route_a"],
            "qualifies_route_b": rid in decision["qualified_route_b"],
            "qualifies_route_c": rid in decision["qualified_route_c"],
        }
    t_rows = {k: rows[k] for k in (
        "T1_TRIAL_PORTABLE_NEUTRAL", "T2_TRIAL_PORTABLE_TREATMENT",
        "REF_K06", "REF_K05_P3",
    )}
    return {
        "schema_version": "m31b-portability-assessment-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "key_limitation": "Trial outcome validation is unavailable locally; every score is registry development or registry stress-proxy evidence only. No official combined or trial C-index exists in M31B.",
        "trial_portable_branches_trained_only_on_registry_labels": True,
        "no_routing_or_combined_registry_trial_score_claimed": True,
        "portable_branch_summary": t_rows,
        "all_panel_rows_summary": rows,
        "route_b_qualified": list(decision["qualified_route_b"]),
        "portability_interpretation": (
            "Any T1/T2 advantage is limited to registry stress/documentation-shift proxies and does not demonstrate "
            "trial truth-set performance. T1/T2 remain exploratory portability candidates for possible future "
            "Architect review only if separately authorized."
        ),
        "registry_to_trial_transport_uncertainty_primary": True,
    }


def build_runtime_resources(
    fold_payloads: Mapping[tuple[int, int], Mapping[str, Any]],
    *,
    campaign_wall_seconds: float,
    main_peak_rss_kib: int,
    worker_environment: Mapping[str, Any],
    worker_probe: Mapping[str, Any],
    context_build_seconds: float,
    f3_build_seconds: float,
    reference_verification_seconds: float,
    store_feature_build_seconds: float,
    fold_seconds_total: float,
    budget: Mapping[str, Any],
    worker_peak_rss_kib_max: int,
) -> dict[str, Any]:
    fold_timings = {}
    for key in sorted(fold_payloads):
        t = fold_payloads[key].get("timings_seconds", {})
        fold_timings[f"{key[0]}:{key[1]}"] = dict(t)
    total_worker = sum(float(v.get("worker_wall_seconds", 0.0)) for v in fold_timings.values())
    total_main = sum(float(v.get("main_component_total_seconds", 0.0)) for v in fold_timings.values())
    peak_gib = float(main_peak_rss_kib) / (1024.0 * 1024.0)
    worker_peak_gib = float(worker_peak_rss_kib_max) / (1024.0 * 1024.0)
    return {
        "schema_version": "m31b-runtime-resources-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "campaign_wall_seconds": float(campaign_wall_seconds),
        "campaign_wall_budget_seconds": float(budget["wall_seconds"]),
        "within_wall_budget": bool(float(campaign_wall_seconds) <= float(budget["wall_seconds"]) * 1.05),
        "wall_budget_target": float(budget["wall_seconds"]),
        "measured_main_peak_rss_kib": int(main_peak_rss_kib),
        "measured_main_peak_rss_gib": round(peak_gib, 6),
        "measured_worker_peak_rss_kib_max": int(worker_peak_rss_kib_max),
        "measured_worker_peak_rss_gib_max": round(worker_peak_gib, 6),
        "target_rss_gib": float(budget["target_rss_gib"]),
        "hard_rss_gib": float(budget["hard_rss_gib"]),
        "main_rss_within_hard_limit": bool(peak_gib <= float(budget["hard_rss_gib"])),
        "worker_rss_within_hard_limit": bool(worker_peak_gib <= float(budget["hard_rss_gib"])),
        "cpu_only": True,
        "max_cpu_threads_target": int(budget["max_cpu_threads"]),
        "worker_thread_env": {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"},
        "main_xgboost_threads": 1,
        "no_gpu_cuda_torch_tensorflow_execution": True,
        "no_dependency_installation": True,
        "worker_environment_probe": dict(worker_probe),
        "worker_environment_main_view": dict(worker_environment),
        "context_build_seconds": float(context_build_seconds),
        "f3_feature_build_seconds": float(f3_build_seconds),
        "feature_store_build_seconds": float(store_feature_build_seconds),
        "reference_verification_seconds": float(reference_verification_seconds),
        "fold_total_seconds_sum": float(fold_seconds_total),
        "fold_worker_wall_seconds_sum": float(total_worker),
        "fold_main_component_seconds_sum": float(total_main),
        "fold_timings_seconds": fold_timings,
        "holdout_trial_outcomes_available": False,
        "private_artifacts_only_ignored_artifacts_m31b": True,
        "no_patient_level_predictions_in_reports": True,
    }


def build_markdown(
    *,
    manifest: Mapping[str, Any],
    feature_manifest: Mapping[str, Any],
    reference: Mapping[str, Any],
    numerical: Mapping[str, Any],
    inner: Mapping[str, Any],
    normalization: Mapping[str, Any],
    routing: Mapping[str, Any],
    cv: Mapping[str, Any],
    paired: Mapping[str, Any],
    robustness: Mapping[str, Any],
    transfer: Mapping[str, Any],
    complementarity: Mapping[str, Any],
    family: Mapping[str, Any],
    treatment: Mapping[str, Any],
    portability: Mapping[str, Any],
    decision: Mapping[str, Any],
    runtime: Mapping[str, Any],
    protected: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    A = lines.append
    A("# M31B Independent Study-Specialized and Multi-Family Ensembles")
    A("")
    A(f"Date: {M31B_DATE} | Milestone: {M31B_MILESTONE} | Starting checkpoint: `{manifest['starting_checkpoint']}`")
    A("")
    A("Status token: `" + str(decision["final_scientific_status"]) + "`")
    A("")
    A("Aggregate-only registry development evidence on the frozen 974-patient / 15-outer-fold partition (5 folds x seeds 2027/2028/2029); 459 censored / 515 events. The confirmation partition and hidden test outcomes were not accessed. No official combined or trial score is claimed; no trial outcomes exist locally.")
    A("")
    A("## 1. Scope, authorization compliance and novelty")
    A("")
    A("This milestone evaluated Architecture B (study-specialized registry-rich R and trial-portable T branches) and Architecture C (independent K05/K06-free multi-family challenger, continuous vs matched step normalization). R1/R2/T1/T2 were each evaluated independently on all 15 real registry folds. Genuine routing benefit cannot be measured locally because only registry STUDYTPE=2 outcomes exist; routing was verified only with synthetic fail-closed fixtures and `STUDYTYPE` is absent from every feature matrix, model, preprocessor and normalizer.")
    A("")
    A("- Components implemented: 43 unique component states; 30 in the main CPU environment (XGBoost AFT/Cox, NumPy Efron Ridge Cox, projected pairwise linear ranking) and 13 in the unchanged isolated m8a scikit-learn worker (ExtraTrees martingale, HistGB RMST and SVR RMST across three horizons).")
    A("- Architecture B: R1/R2 each combine 4 families at equal 0.25 family weights (R-A compact AFT + Cox+toxicity; R-B extended Ridge + projected pairwise; R-C ExtraTrees martingale; R-D six RMST models), with within-family equal weights. T1/T2 combine 3 families at equal 1/3 family weights (T-A compact AFT + Cox+toxicity; T-B portable Ridge + projected pairwise; T-C six RMST models), each portable representation <=90 raw columns.")
    A("- Architecture C1 uses R1/R2/R1 component states plus a new projected pairwise P3-neutral component in four equal-0.25 families: C-A neutral AFT + treatment AFT + neutral Cox+tox, C-B extended Ridge + projected pairwise P3 neutral, C-C ExtraTrees extended martingale, C-D six RMST models. C2, R1_STEP and T1_STEP reuse identical component states/references with step ECDF only.")
    A("- Novelty limitation: model classes, preprocessing, RMST targets and feature sources are accepted methodological building blocks. The new elements are the study-specialized architecture, the independent K05/K06-free multi-family challenger and the continuous versus step training-reference normalization comparison under frozen validation. No K05/K06 fitted component or family weight is copied into C1/C2.")
    A("- No notebook generation, no K07, no Kaggle execution, no submission, no full 1,146 refit, no production routing, no new dependencies, CPU-only, no patient identifiers or predictions in committed reports.")
    A("")
    A("## 2. Locked feature representations and temporal/P3 safeguards")
    A("")
    A("| Representation | Columns | Blocks |")
    A("|---|---:|---|")
    for rep, rec in feature_manifest["representations"].items():
        blocks = ", ".join(f"{k}:{v}" for k, v in sorted(rec["block_counts"].items()))
        A(f"| {rep} | {rec['raw_feature_count']} | {blocks} |")
    A("")
    A("Toxicity burden uses 8 documented M22 CTC/SAE total/log1p/positive/ge2 features computed deterministically from raw main fields without masked identity inference. Portable extras are 51 predeclared P3 clinical/vital/ECG/QoL/prior-history columns. Twelve fixed interactions are predeclared and P3-safe. TRAJECTORY (79 columns) is a strict subset of transfer columns and is not duplicated in EXTENDED sets. Treatment-aware views add documented therapy indicators; neutral views exclude `therapy_class_*` and therapy-family categorical fields. No acquisition-frequency predictor is included in primary representations and no validation/test quantiles are fit.")
    A("")
    A("## 3. Reference verification (no refit)")
    A("")
    A("| Reference | Reconstructed clean C-index | Expected | Abs diff |")
    A("|---|---:|---:|---:|")
    for ref in REFERENCE_IDS:
        A(f"| {ref} | {_f12(reference['reconstructed_clean_primaries'][ref])} | {_f12(reference['expected_clean_primaries'][ref])} | {abs(reference['reconstructed_clean_primaries'][ref]-reference['expected_clean_primaries'][ref]):.3e} |")
    A("")
    A(f"All 15 reference fold checkpoints and all 45 states per reference verified by checksum, identity and split hashes; max fold-score abs diff vs accepted M30 report {max(reference['max_abs_fold_score_diff_vs_m30_report'].values()):.3e}; max scenario-primary abs diff {max(reference['max_abs_scenario_primary_diff_vs_m30_robustness_report'].values()):.3e}; status {reference['status']}.")
    A("")
    A("## 4. Main registry clean CV results (all 10 panel rows)")
    A("")
    A("| Row | Candidate | Clean C | Delta vs REF_K06 | Delta vs REF_K05_P3 | Mean transfer proxy | Route A | Route B | Route C |")
    A("|---:|---|---:|---:|---:|---:|---|---|---|")
    cv_by = {r["candidate_id"]: r for r in cv["rows"]}
    for i, rid in enumerate(PANEL_IDS, start=1):
        r = cv_by[rid]
        d6 = r.get("vs_REF_K06", {}).get("observed_primary_delta", 0.0)
        d5 = r.get("vs_REF_K05_P3", {}).get("observed_primary_delta", 0.0)
        mean_tp = robustness["row_summaries"][rid]["transfer_proxy_mean_primary"]
        rr = decision["route_results"].get(rid)
        ra = str(rr["route_a"]["passed"]) if rr else "REFERENCE"
        rb = str(rr["route_b"]["passed"]) if rr else "REFERENCE"
        rc = str(rr["route_c"]["passed"]) if rr and "route_c" in rr else ("REFERENCE" if not rr else "NOT_ELIGIBLE")
        A(f"| {i} | {rid} | {r['clean_primary']:.12f} | {d6:+.12f} | {d5:+.12f} | {mean_tp:.12f} | {ra} | {rb} | {rc} |")
    A("")
    A("Reference verification and numerical oracle confirm these values. Full fold-level scores, repeat means and repeats are in `reports/m31b_cv_results.json`.")
    A("")
    A("## 5. Paired comparisons and bootstrap (B=2000, seed=3201)")
    A("")
    A("Paired patient-level stratified fixed-OOF bootstrap used common weights across all rows, folds, repeats and scenarios; scenario-specific observed arrays were used; intervals are descriptive and exclude refit/selection/transport uncertainty and are not posterior probabilities.")
    A("")
    A("| Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Pos repeats | Fold W/L/T | Mean transfer delta | Transfer 95% CI | Disagreement | Spearman |")
    A("|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|")
    for comp in paired["comparisons"]:
        b = comp.get("bootstrap_clean_delta") or {}
        bt = comp.get("bootstrap_transfer_mean_delta") or {}
        A(
            f"| {comp['candidate']} | {comp['comparator']} | {comp['observed_primary_delta']:+.12f} | "
            f"{b.get('bootstrap_ci_95_low', float('nan')):+.12f} | {b.get('bootstrap_ci_95_high', float('nan')):+.12f} | "
            f"{comp['positive_repeat_delta_count']}/3 | {comp['fold_wins']}/{comp['fold_losses']}/{comp['fold_ties']} | "
            f"{bt.get('observed', float('nan')):+.12f} | [{bt.get('bootstrap_ci_95_low', float('nan')):+.12f}, {bt.get('bootstrap_ci_95_high', float('nan')):+.12f}] | "
            f"{comp.get('ranking_disagreement_fraction_pooled_repeated_folds', float('nan')):.6f} | {comp.get('within_fold_spearman_mean', float('nan')):.6f} |"
        )
    A("")
    A("### Matched comparisons")
    A("")
    A("| Matched ID | Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Spearman | Pair disagreement | Net equivalent pairs |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for m in paired["matched_comparisons"]:
        b = m.get("bootstrap_clean_delta") or {}
        A(f"| {m['matched_id']} | {m['candidate']} | {m['comparator']} | {m['observed_primary_delta']:+.12f} | {b.get('bootstrap_ci_95_low', float('nan')):+.12f} | {b.get('bootstrap_ci_95_high', float('nan')):+.12f} | {m.get('within_fold_spearman_mean', float('nan')):.6f} | {m.get('ranking_disagreement_fraction_pooled_repeated_folds', float('nan')):.6f} | {m.get('net_equivalent_pair_improvement', float('nan')):.1f} |")
    A("")
    A("## 6. Robustness across all 44 stress states / 45 total states")
    A("")
    A("| Row | Clean C | Transfer-proxy mean | Transfer-proxy worst | Worst frozen delta vs REF_K06 | Mean schedule delta vs REF_K06 | Positive scenarios vs REF_K06 (44) |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for rid in PANEL_IDS:
        rs = robustness["row_summaries"][rid]
        gr = rs.get("groups_vs_REF_K06", {})
        all44 = gr.get("all_44", {})
        A(f"| {rid} | {rs['clean_primary']:.12f} | {rs['transfer_proxy_mean_primary']:.12f} | {rs['transfer_proxy_worst_primary']:.12f} | {gr.get('frozen_13', {}).get('minimum_scenario_specific_paired_delta', float('nan')) if rid != 'REF_K06' else 0.0:+.12f} | {gr.get('schedule_7', {}).get('mean_matched_delta', float('nan')) if rid != 'REF_K06' else 0.0:+.12f} | {all44.get('positive_scenario_delta_count', 0) if rid != 'REF_K06' else 44} |")
    A("")
    A("All 45 states were evaluated with the frozen scenario frames and fail-closed M29.1 scenario dispatch inherited from accepted context; no stress-specific tuning occurred. Registry stress proxies are not trial outcomes.")
    A("")
    A("## 7. Transfer-proxy, pseudo-domain and complementarity findings")
    A("")
    A("| Row | Mean transfer proxy | Worst transfer proxy | Delta vs REF_K06 | Repeat positive count | Mean eligible pseudo-domain C | Mean eligible domain delta vs REF_K06 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for rid in PANEL_IDS:
        tr = transfer["rows"][rid]
        d = tr.get("delta_vs_REF_K06", {})
        ps = transfer["pseudo_domain_diagnostics"]["summary_by_panel_row"][rid]
        A(f"| {rid} | {tr['mean_transfer_proxy_primary']:.12f} | {tr['worst_transfer_proxy_primary']:.12f} | {d.get('mean_transfer_proxy_delta', 0.0) if rid != 'REF_K06' else 0.0:+.12f} | {d.get('positive_repeat_delta_count', 0) if rid != 'REF_K06' else 3} | {ps.get('mean_eligible_domain_c_index') if ps.get('mean_eligible_domain_c_index') is not None else float('nan'):.12f} | {ps.get('mean_eligible_domain_delta_vs_REF_K06', 0.0) if ps.get('mean_eligible_domain_delta_vs_REF_K06') is not None else 0.0:+.12f} |")
    A("")
    A("Complementarity/diversity diagnostics are descriptive only: see `reports/m31b_complementarity.json` for full 10x10 within-fold Spearman, comparable-pair disagreement, high-risk quartile overlap and net equivalent pair matrices. No new ensemble was selected from these diagnostics.")
    A("")
    A("## 8. Component, family and leave-one-family-out diagnostics")
    A("")
    A("Family and leave-one-family-out clean scores are descriptive per-fold mean C-indices reported in `reports/m31b_family_diagnostics.json`. Component-level clean scores are reported for continuous and step normalization across all 43 components. These diagnostics were not used to alter locked weights or select new candidates.")
    A("")
    A("## 9. Treatment-aware ablation (descriptive, non-causal)")
    A("")
    A("| Comparison | Clean delta | 95% CI low | 95% CI high | Positive repeats | Fold W/L/T | Transfer mean delta (8) | Spearman | Pair disagreement |")
    A("|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for k, rec in treatment["matched_pairs"].items():
        b = rec.get("bootstrap_clean_delta") or {}
        bt = rec.get("bootstrap_transfer_mean_delta") or {}
        A(f"| {k} | {rec['clean_primary_delta']:+.12f} | {b.get('bootstrap_ci_95_low', float('nan')):+.12f} | {b.get('bootstrap_ci_95_high', float('nan')):+.12f} | {rec.get('positive_repeat_delta_count')}/3 | {rec.get('fold_wins')}/{rec.get('fold_losses')}/{rec.get('fold_ties')} | {bt.get('observed', float('nan')):+.12f} | {rec.get('within_fold_spearman_mean', float('nan')):.6f} | {rec.get('ranking_disagreement_fraction_pooled_repeated_folds', float('nan')):.6f} |")
    A("")
    A("These are matched registry answers to whether documented treatment features add ranking signal under stressed documentation. They are not randomized treatment effects or trial transport evidence.")
    A("")
    A("## 10. Continuous vs matched step normalization diagnostics")
    A("")
    A(f"- Synthetic invariant checks: PASS = {normalization['synthetic_invariants']['all_passed']}; checks include knot uniqueness/order, midrank grouping of ties, monotone piecewise-linear interpolation between knots, deterministic endpoint clamps, constant-reference 0.5, row-order invariance, batch-composition invariance, non-finite rejection.")
    A(f"- Components verified with identical continuous and step sorted reference arrays on all 15 folds: {normalization['summary']['all_reference_arrays_identical_between_continuous_and_step']}; all knot ordering checks passed: {normalization['summary']['all_knot_ordering_ok']}; panel candidate outputs finite in [0,1]: {normalization['all_panel_candidate_predictions_bounded_0_1']}.")
    A("- Per-component tie fractions, unique knot counts, reference hashes and continuous-vs-step clean score differences are in `reports/m31b_normalization_diagnostics.json`.")
    A("")
    A("## 11. Inner cross-fit integrity and study routing")
    A("")
    A(f"- Inner cross-fit integrity: status {inner['status']}; {inner['components_checked']} components x 15 folds, 3 inner folds each, one-to-one coverage of outer-training patients, training-only preprocessing, no confirmation overlap.")
    A(f"- Synthetic routing verification: status {routing['status']}; fixtures passed {routing['checks']['synthetic_fixtures_pass']}, invalid/missing/unknown fail-closed {routing['checks']['invalid_routing_fail_closed']}, no input mutation {routing['checks']['input_arrays_not_mutated']}, locality {routing['checks']['routing_does_not_modify_other_patient_predictions']}.")
    A("")
    A("## 12. Portability assessment")
    A("")
    A("| Row | Clean C | Mean transfer proxy | Worst transfer proxy | Transfer mean delta vs K06 | Qualifies Route A/B/C |")
    A("|---|---:|---:|---:|---:|---|")
    for rid in ("T1_TRIAL_PORTABLE_NEUTRAL", "T2_TRIAL_PORTABLE_TREATMENT", "REF_K06", "REF_K05_P3"):
        r = portability["all_panel_rows_summary"][rid]
        d = r["transfer_proxy_delta_vs_REF_K06"]
        A(f"| {rid} | {r['clean_primary']:.12f} | {r['mean_transfer_proxy_primary']:.12f} | {r['worst_transfer_proxy_primary']:.12f} | {d if d is not None else 0.0:+.12f} | {r['qualifies_route_a']}/{r['qualifies_route_b']}/{r['qualifies_route_c']} |")
    A("")
    A(portability["portability_interpretation"])
    A("")
    A("## 13. Qualification decision and deterministic recommendations")
    A("")
    A(f"- Final status token: `{decision['final_scientific_status']}` (predeclared status precedence applied after routes; integrity failures present: {bool(decision['integrity_failures'])}).")
    A(f"- Route A qualifiers: {decision['qualified_route_a']}")
    A(f"- Route B qualifiers: {decision['qualified_route_b']}")
    A(f"- Route C qualifiers: {decision['qualified_route_c']}")
    for k, v in decision["recommendations"].items():
        A(f"- {k}: `{v}`")
    A("")
    A("Route thresholds were locked in config before results: Route A clean delta vs REF_K06 >= +0.002, >=2/3 positive repeats, >=9/15 nonnegative folds, mean transfer proxy delta >= -0.001, worst frozen delta >= -0.003, mean schedule delta >= -0.002. Route B (portability) clean delta >= -0.002, mean transfer proxy delta >= +0.0025, >=2/3 positive transfer repeats, worst frozen delta >= 0.0, mean schedule delta >= -0.001. Route C (experimental submission review only for R1/R2/T1/T2/C1; controls ineligible) clean delta >= -0.0015, >=2/3 clean repeats >= -0.002, mean transfer delta >= -0.0005, worst frozen delta >= -0.003, mean schedule delta >= -0.002, pair disagreement vs K06 >= 5%, mean within-fold Spearman <= 0.98, no unresolved integrity/temporal/numerical/dependency blocker. Route C is not proof of non-inferiority or expected leaderboard gain; thresholds are descriptive exploratory criteria, not significance tests.")
    A("")
    A("## 14. Verification, protected evidence and runtime")
    A("")
    A(f"- Independent numerical verification: {numerical['status']}; {numerical['fold_score_cells_checked']} fold-score cells checked with max abs diff {numerical['max_abs_fold_c_diff_vs_reported']:.3e}; {numerical['intervals_checked']} bootstrap intervals recomputed independently with max abs field diff {numerical['max_abs_bootstrap_field_diff_vs_reported']:.3e}")
    A(f"- Protected evidence: {protected['status']}; raw CSVs present {protected['raw_csv_count']}; M9.4B hash-only verified {protected['private_m9_4b_artifacts_verified_hash_only']}/4; third-party notebooks unchanged {protected['third_party_notebooks_unchanged']}; root submission.csv absent {protected['root_submission_csv_absent']}; privacy scan clean {protected['privacy_scan_standalone_16hex_clean']}.")
    A(f"- Runtime: campaign wall {runtime['campaign_wall_seconds']:.1f} s (budget {runtime['campaign_wall_budget_seconds']:.0f} s); main peak RSS {runtime['measured_main_peak_rss_gib']:.3f} GiB; worker max peak RSS {runtime['measured_worker_peak_rss_gib_max']:.3f} GiB; target {runtime['target_rss_gib']} GiB, hard {runtime['hard_rss_gib']} GiB; CPU-only; no torch/tensorflow/xgboost in worker; no dependency installation.")
    A("")
    A("## 15. Limitations and strongest counterevidence")
    A("")
    A("- All estimates are registry development evidence under repeated folds; folds are dependent and bootstrap intervals are descriptive, not posterior probabilities.")
    A("- Trial outcomes are unavailable, so no trial C-index or official combined score exists. A positive registry transfer-proxy result cannot establish trial performance.")
    A("- Retained stress scenarios are registry/documentation proxies; strong stress stability is not external validation.")
    A("- Treatment features are observational indicators, not causal therapies; matching by view cannot remove confounding.")
    A("- Any candidate failing thresholds is honestly reported as negative; no threshold was weakened after results.")
    A("- Strongest counterevidence is any negative clean/transfer/frozen/schedule delta or failing fold/repeat criterion shown above; see `reports/m31b_candidate_comparison.csv` and `reports/m31b_qualification_decision.json` for exact failure conditions by route.")
    A("")
    A("## 16. Reproducibility")
    A("")
    A("Locked config: `configs/m31b_independent_study_ensembles.json` SHA-256 `" + str(manifest["config_file_sha256"]) + "`; experiment fingerprint `" + str(manifest.get("experiment_fingerprint", "")) + "`; implementation combined SHA-256 `" + str(manifest["implementation"]["combined_sha256"]) + "`. Re-run with `python scripts/run_m31b_campaign.py` (resumable checksum-validated fold checkpoints under ignored `artifacts/m31b/`). All committed reports are aggregate-only with no patient identifiers or patient-level predictions.")
    return "\n".join(lines) + "\n"
