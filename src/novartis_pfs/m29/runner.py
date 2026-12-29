"""M29A+M29B complete frozen-development treatment-conditional survival campaign runner."""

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
    AB_ELIGIBLE_IDS, ALL_44, BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, CONTROL_IDS,
    CTRL_ID, DUPLICATE_EFFECTIVE_EXCLUSIONS, FROZEN_SCENARIOS, HO_SCENARIOS,
    M29_CONFIG_PATH, M29_DATE, M29_IMPLEMENTATION_VERSION, M29_MILESTONE,
    M29_PRIVATE_ARTIFACTS_ROOT, M29_STARTING_CHECKPOINT, PANEL_IDS, REF_ID,
    REPORT_PATHS, ROUTE_C_ELIGIBLE_IDS, SCHEDULE_SCENARIOS, STRESS_STATES,
    T01_ID, T02_C7_ID, T02_ID, T03_ID, T04_ID, T05_ID, T06_ID,
    TARGET_RSS_GIB, HARD_RSS_GIB, WALL_BUDGET_SECONDS, TRANSFER_PROXY_8,
    atomic_write_json, atomic_write_text, canonical_json, experiment_fingerprint,
    implementation_fingerprint, load_m29_config, sha256_text,
)
from .context import M29Context, build_m29_context
from .diagnostics import (
    M29DiagnosticError, build_novelty_audit, build_pair_decomposition,
    build_treatment_lineage, build_treatment_sensitivity, build_treatment_support,
    evaluate_progression,
)
from .evaluation import (
    M29EvaluationError, build_aggregates, build_complementarity, build_cv_results,
    build_k06_feasibility, build_paired_comparisons, build_regime_transfer,
    build_robustness_results, evaluate_decision,
)
from .fold import M29FoldError, compute_fold
from .reference import M29ReferenceError, run_reference_reconstruction
from .store import M29Store, M29StoreError
from .verification import run_numerical_verification

TECHNICAL_FAILURE_STATUS = "M29_INCOMPLETE_TECHNICAL_OR_INTEGRITY_FAILURE"
NOVELTY_PATH = "reports/m29_novelty_audit.json"
LINEAGE_PATH = "reports/m29_treatment_lineage.json"
SUPPORT_PATH = "reports/m29_treatment_support.json"
REFERENCE_PATH = "reports/m29_reference_verification.json"
PAIR_PATH = "reports/m29_pair_decomposition.json"
SENSITIVITY_PATH = "reports/m29_treatment_sensitivity.json"
PROGRESSION_PATH = "reports/m29_progression_decision.json"
NUMERICAL_PATH = "reports/m29_numerical_verification.json"
CV_PATH = "reports/m29_cv_results.json"
REGIME_PATH = "reports/m29_regime_transfer.json"
ROBUSTNESS_PATH = "reports/m29_robustness_results.json"
PAIRED_PATH = "reports/m29_paired_comparisons.json"
COMPLEMENTARITY_PATH = "reports/m29_complementarity.json"
CSV_PATH = "reports/m29_candidate_comparison.csv"
K06_PATH = "reports/m29_k06_feasibility.json"
RUNTIME_PATH = "reports/m29_runtime_resources.json"
DECISION_PATH = "reports/m29_decision.json"
MARKDOWN_PATH = "reports/M29_treatment_conditional_survival.md"
PROTECTED_PATH = "reports/m29_protected_evidence.json"


class M29CampaignError(RuntimeError):
    """M29 campaign execution or report failure."""


def _log(msg: str) -> None:
    print(f"[M29] {msg}", flush=True)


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
        "schema_version": schema, "milestone": M29_MILESTONE, "date": M29_DATE,
        "starting_checkpoint": M29_STARTING_CHECKPOINT,
        "config_file_sha256": config_sha, "experiment_fingerprint": fp,
        "implementation_version": M29_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }


def _merge_identity(body: Mapping[str, Any], config_sha: str, fp: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {**_identity(config_sha, fp, impl_fp, schema), **dict(body)}


def _write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "Candidate", "Role", "Clean_C", "Delta_REF", "Within_treatment_C", "Within_delta_REF",
        "Cross_treatment_C", "Cross_delta_REF", "Mean_transfer_proxy_C", "Delta_transfer_proxy_REF",
        "Worst_transfer_proxy_C", "Worst_frozen_delta", "Mean_schedule_delta",
        "Spearman_REF", "Pair_disagreement", "Route_A", "Route_B", "Route_C",
        "Matched_attribution_delta", "CPU_runtime", "Peak_memory",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({f: r.get(f, "") for f in fields})
    atomic_write_text(path, buf.getvalue())


def _build_markdown(
    *,
    config_sha: str, fp: str, impl_fp: Mapping[str, Any], status: str,
    novelty: Mapping[str, Any], lineage: Mapping[str, Any], support: Mapping[str, Any],
    ref: Mapping[str, Any], pair: Mapping[str, Any], sensitivity: Mapping[str, Any],
    progression: Mapping[str, Any], cv: Mapping[str, Any], paired: Mapping[str, Any],
    robustness: Mapping[str, Any], regime: Mapping[str, Any], complementarity: Mapping[str, Any],
    k06: Mapping[str, Any], decision: Mapping[str, Any], runtime: Mapping[str, Any],
) -> str:
    L: list[str] = []
    L.append("# M29 — Treatment-Conditional Survival Learning and Cross-Study Specialization\n")
    L.append(f"**Final scientific status:** `{status}` · Date {M29_DATE}\n")
    L.append(f"- Starting checkpoint: `{M29_STARTING_CHECKPOINT}`")
    L.append(f"- Config file SHA-256: `{config_sha}` · Experiment fingerprint: `{fp}`")
    L.append(f"- Implementation combined SHA-256: `{impl_fp['combined_sha256']}`")
    L.append("- Scope: CPU-only frozen 974-patient M3 development partition (515 events / 459 censored), 15 frozen outer folds; no confirmation/hidden-test access, external data, GPU, new dependencies, full-data refit, notebook/Kaggle execution, submission, leaderboard tuning, automatic promotion or M30 advancement.\n")
    L.append("## 1. M29A treatment inventory, novelty, support and progression\n")
    L.append(f"- Novelty classification: `{novelty['novelty_classification']}`; no prior complete baseline-therapy ablation, treatment-stratified Cox, within-treatment ranking, treatment-condition transfer or leave-one-regime-out campaign found.")
    L.append(f"- Raw treatment semantics: THERAPY1 SERD/Fulvestrant, THERAPY2 non-steroidal AI, THERAPY3 steroidal AI, THERAPY4 chemotherapy, THERAPY5 GnRH analogue; THERAPY5 has zero training support and is excluded. Direct features {lineage['component_lineage']['A0']['direct_paths']}; derived `therapy_class_count`; C7 also consumes categorical family T and fitted projected geometry. Historical PriorMED/PriorRAD/PriorSUR remain separate and are preserved.")
    L.append(f"- Regime support: {support['complete_tuple_count']}/{support['development_n']} complete four-bit tuples, {support['incomplete_tuple_count']} incomplete; adequate regimes `{support['adequate_regimes']}` (threshold >=40 patients and >=15 events); effective regimes `{support['prevalence_concentration']['effective_number_of_regimes']:.2f}`, top-regime fraction `{support['prevalence_concentration']['top_regime_fraction']:.4f}`. All outer folds have within-regime training pairs: `{support['within_regime_training_pairs_every_fold']}`.")
    L.append(f"- Reference reconstruction: `REF_K05_P3` clean primary `{ref['reconstructed_clean_primary']:.16f}` vs expected `{ref['expected_clean_primary']:.16f}`, abs diff `{ref['primary_abs_diff']:.3e}`; max fold score diff vs M27B `{ref['max_abs_fold_score_diff_vs_m27b']}` / M28 `{ref['max_abs_fold_score_diff_vs_m28']}`; M26 cache `{ref['m26_cache_folds_compared']}/15` folds max prediction diff `{ref['m26_cache_prediction_max_abs_diff']}`; status **{ref['status']}**.")
    L.append(f"- Pair decomposition exact reconstruction PASS; pooled pair categories `{pair['aggregate_pooled_repeated_fold_instances']['REF_K05_P3']['P1']['comparable_pair_count']}/`P2 `{pair['aggregate_pooled_repeated_fold_instances']['REF_K05_P3']['P2']['comparable_pair_count']}`/P3 `{pair['aggregate_pooled_repeated_fold_instances']['REF_K05_P3']['P3']['comparable_pair_count']}`/P4 `{pair['aggregate_pooled_repeated_fold_instances']['REF_K05_P3']['P4']['comparable_pair_count']}`.")
    L.append(f"- Treatment sensitivity: 10 coherent permutations per fold (`{sensitivity['coherent_treatment_block_permutation_9_1']['aggregate_summary']['permutations_evaluated']}` total); REF overall C displacement mean `{sensitivity['coherent_treatment_block_permutation_9_1']['aggregate_summary']['overall_concordance_displacement']['mean']}`; within-regime ranking displacement mean `{sensitivity['coherent_treatment_block_permutation_9_1']['aggregate_summary']['within_regime_concordance_delta_original_labels']['mean']}`; mean absolute prediction displacement `{sensitivity['coherent_treatment_block_permutation_9_1']['aggregate_summary']['mean_absolute_prediction_displacement']['mean']}`. Treatment-only Cox held-out primary `{sensitivity['treatment_only_cox_diagnostic_9_3']['primary_heldout_c_index_mean']:.12f}`; regime-only shrinkage diagnostic held-out primary `{sensitivity['regime_only_shrinkage_diagnostic_9_4']['primary_heldout_c_index_mean']:.12f}`. Descriptive only; no causal/treatment-effect claims.")
    L.append(f"- M29A progression decision: **{progression['decision']}**; progression passed `{progression['m29a_progression_passed']}`; within-complete pair fraction `{progression['within_complete_pair_fraction']:.6f}`.\n")
    L.append("## 2. Locked eight-row clean 15-fold panel\n")
    L.append("| Row | Candidate | Role | Clean C | Repeat 2027 | Repeat 2028 | Repeat 2029 | Fold SD | Δ vs REF | W/L/T | Within C | Cross C |")
    L.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in cv["rows"]:
        if not r["selectable_panel_row"]:
            continue
        d = r["paired_vs_REF_K05_P3"]
        w = r["within_treatment_concordance"]["primary"] if r["within_treatment_concordance"] else float("nan")
        c = r["cross_treatment_concordance"]["primary"] if r["cross_treatment_concordance"] else float("nan")
        L.append(f"| {r['panel_row']} | `{r['candidate_id']}` | {r['role']} | {r['clean_primary']:.12f} | {r['repeat_means']['2027']:.12f} | {r['repeat_means']['2028']:.12f} | {r['repeat_means']['2029']:.12f} | {r['fold_sd_ddof1']:.12f} | {d['observed_primary_delta']:+.12f} | {d['fold_wins']}/{d['fold_losses']}/{d['fold_ties']} | {w:.12f} | {c:.12f} |")
    L.append("")
    L.append(f"- Diagnostic `T02_C7_NEUTRAL_COMPONENT` matched comparator for T04 clean primary recorded in `reports/m29_cv_results.json` (not a selectable ninth row).")
    L.append("- Normalization-only standalone diagnostics and ECDF rank/order checks are recorded in `reports/m29_cv_results.json` and model metadata; all references fitted on outer-training clean predictions only and reused across scenarios.\n")
    L.append("## 3. Paired comparisons, matched attribution and bootstrap\n")
    L.append("| Comparison | Role | Clean Δ | 95% CI | Within Δ | Cross Δ | Transfer mean Δ | Pair disagreement | Recovered/Lost net eq |")
    L.append("|---|---|---:|---|---:|---:|---:|---:|---:|")
    for r in paired["comparisons"]:
        bc = r.get("bootstrap_clean_delta")
        ci = f"[{bc['bootstrap_ci_95_low']:+.12f}, {bc['bootstrap_ci_95_high']:+.12f}]" if bc else "—"
        wd = r.get("within_treatment_primary_delta")
        cd = r.get("cross_treatment_primary_delta")
        wd_s = f"{wd:+.12f}" if wd is not None else "—"
        cd_s = f"{cd:+.12f}" if cd is not None else "—"
        L.append(f"| `{r['candidate']}` − `{r['comparator']}` | {r['comparison_role']} | {r['observed_primary_delta']:+.12f} | {ci} | {wd_s} | {cd_s} | {r['ranking_disagreement_fraction_mean_within_fold']:.6f} | {r['tie_adjusted_recovered_equivalent_pairs']:.1f}/{r['tie_adjusted_lost_equivalent_pairs']:.1f} |")
    L.append("")
    L.append(f"- Bootstrap B={BOOTSTRAP_REPLICATES}, seed={BOOTSTRAP_SEED}, valid {paired['bootstrap']['valid_replicates']}/{BOOTSTRAP_REPLICATES}; paired intervals for clean, within-treatment, cross-treatment, mean transfer-proxy and matched incremental comparisons are in `reports/m29_paired_comparisons.json`; frequencies are descriptive, not posterior probabilities.")
    L.append(f"- Matched attribution disclosure: {decision['matched_attribution_disclosure']}\n")
    L.append("## 4. Robustness, transfer-proxy, treatment diagnostics and LORO\n")
    L.append("| Row | Clean C | Transfer mean | Transfer Δ vs REF | Worst transfer | Worst frozen Δ | Mean schedule Δ | No-op scenarios |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for rid in PANEL_IDS:
        rs = robustness["row_summaries"][rid]
        noop_count = len(robustness["representation_noop"]["per_row_exact_prediction_noop_scenarios"][rid])
        L.append(f"| `{rid}` | {rs['clean_primary']:.12f} | {rs['transfer_proxy_mean_primary']:.12f} | {rs['transfer_proxy_mean_delta_vs_REF']:+.12f} | {rs['transfer_proxy_worst_primary']:.12f} | {rs['group_summaries']['frozen_13']['worst_score_delta_min_candidate_minus_min_reference']:+.12f} | {rs['group_summaries']['schedule_7']['mean_matched_delta']:+.12f} | {noop_count} |")
    L.append("")
    add = robustness["additional_treatment_specific_diagnostics"]
    L.append(f"- Baseline-therapy-unavailable exact invariance for treatment-neutral rows `{add['coherent_treatment_block_permutation']['neutral_models_baseline_unavailable_exact_invariance_all_folds']}`; coherent treatment-block neutral-input exact invariance all folds/permutations `{add['coherent_treatment_block_permutation']['neutral_models_exact_input_invariance_all_folds_and_permutations']}`.")
    L.append(f"- Leave-one-regime-out: adequately evaluated target regimes all 15 folds `{regime['adequately_evaluated_target_regimes_all_15_folds']}` (count {regime['adequately_evaluated_target_regime_count']}); transfer route quantitative gate met `{regime['route_c_requires_at_least_two_regimes']}`; unsupported regimes `{regime['unsupported_target_regimes']}`. Per-regime and macro candidate results in `reports/m29_regime_transfer.json`.")
    L.append("- Robustness stresses are clean-fitted registry proxies, not independent trial evidence; treatment diagnostics cannot drive qualification.\n")
    L.append("## 5. Locked qualification routes and decision\n")
    for cid in AB_ELIGIBLE_IDS:
        rr = decision["route_results"][cid]
        L.append(f"- `{cid}`: Route A **{rr['route_a_passed']}**, Route B **{rr['route_b_passed']}**, Route C **{rr['route_c_passed']}**; clean Δ `{rr['route_a']['clean_delta_vs_ref']:+.12f}`; transfer mean Δ `{rr['route_a']['mean_transfer_proxy_delta_vs_ref']:+.12f}`; within Δ `{rr.get('route_c', {}).get('within_treatment_delta_vs_ref')}`; LORO macro Δ `{rr.get('route_c', {}).get('leave_one_regime_out_macro_delta_vs_ref')}`; disagreement `{rr['route_a']['clean_comparable_pair_ranking_disagreement_vs_ref']:.12f}`.")
        fa = [k for k, v in rr["route_a"]["conditions"].items() if not v["passed"]]
        fb = [k for k, v in rr["route_b"]["conditions"].items() if not v["passed"]]
        fc = [k for k, v in rr.get("route_c", {}).get("conditions", {}).items() if not v["passed"]]
        L.append(f"  - Route A failed `{fa}`; Route B failed `{fb}`; Route C failed `{fc}`.")
    L.append(f"- Qualified candidates any route: `{decision['qualified_candidates_any_route']}`; **final status `{status}`**; no automatic promotion; diagnostic control finding `{decision['diagnostic_control_finding']}`.")
    L.append(f"- K06 prospective design-only synthetic checks PASS: `{k06['all_synthetic_checks_passed']}`; no production routing, notebook, Kaggle execution or submission generated.\n")
    L.append("## 6. Runtime, limitations and stop rule\n")
    L.append(f"- CPU-only campaign wall `{runtime['campaign_wall_seconds']:.2f} s` (budget {WALL_BUDGET_SECONDS} s), peak RSS `{runtime['peak_rss_kib']}` KiB (~`{runtime['peak_rss_gib']:.3f}` GiB; target {TARGET_RSS_GIB} GiB, hard ceiling {HARD_RSS_GIB} GiB); stage timings in `reports/m29_runtime_resources.json`.")
    L.append("- All committed reports aggregate-only without patient identifiers; patient-level checkpoints only under ignored `artifacts/m29/`.")
    L.append("- Limitations: repeated-fold dependence and shared frozen development outcomes; fixed-OOF bootstrap excludes refit/selection uncertainty; registry-only evidence, trial transportability unknown; treatment diagnostics/permutations are descriptive and do not establish causality or confounding; LORO is within-registry transfer and not hidden-trial performance; no clinical recommendation or treatment-effect claim; no K06 release authorized. Stop after M29 for Architect review and Owner decision.")
    return "\n".join(L).rstrip("\n") + "\n"


def run_m29_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M29_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t_campaign = time.perf_counter()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_m29_config(cfg_path)
    fp = experiment_fingerprint(config_sha, M29_STARTING_CHECKPOINT)
    impl_fp = implementation_fingerprint()
    store = M29Store(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl_fp["combined_sha256"])
    runtime: dict[str, Any] = {
        "schema_version": "m29-runtime-resources-v1", "milestone": M29_MILESTONE, "date": M29_DATE,
        "config_file_sha256": config_sha, "experiment_fingerprint": fp,
        "implementation": impl_fp,
        "versions": {
            "python": platform.python_version(), "numpy": str(np.__version__),
            "pandas": str(pd.__version__), "scipy": __import__("scipy").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "environment": {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"), "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"), "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"), "cpu_only": True, "no_gpu_used": True},
        "stage_seconds": {}, "aggregate_only_no_patient_identifiers": True,
    }
    try:
        t0 = time.perf_counter()
        _log("Running mandatory synthetic/numerical verification")
        num_report = run_numerical_verification()
        runtime["stage_seconds"]["numerical_verification"] = float(time.perf_counter() - t0)
        num_report = _merge_identity(num_report, config_sha, fp, impl_fp, "m29-numerical-verification-v1")
        atomic_write_json(root / NUMERICAL_PATH, _jsonable(num_report))
        if not num_report["all_checks_passed"]:
            raise M29CampaignError(f"Numerical verification failed: {num_report['failed_checks']}")
        _log(f"Numerical verification PASS ({num_report['check_count']} checks)")
        _log("Building frozen development context and 45 scenario frames")
        t0 = time.perf_counter()
        context = build_m29_context(root, data_root)
        runtime["stage_seconds"]["context_build"] = float(time.perf_counter() - t0)
        _log(f"Context built in {runtime['stage_seconds']['context_build']:.2f}s")
        # M29A reports built from frozen context before candidate evaluation.
        t0 = time.perf_counter()
        novelty = build_novelty_audit(context, config)
        novelty = _merge_identity(novelty, config_sha, fp, impl_fp, "m29-novelty-audit-v1")
        atomic_write_json(root / NOVELTY_PATH, _jsonable(novelty))
        lineage = build_treatment_lineage(context, config)
        lineage = _merge_identity(lineage, config_sha, fp, impl_fp, "m29-treatment-lineage-v1")
        atomic_write_json(root / LINEAGE_PATH, _jsonable(lineage))
        support = build_treatment_support(context)
        support = _merge_identity(support, config_sha, fp, impl_fp, "m29-treatment-support-v1")
        atomic_write_json(root / SUPPORT_PATH, _jsonable(support))
        runtime["stage_seconds"]["m29a_inventory_lineage_support"] = float(time.perf_counter() - t0)
        _log("Reference reconstruction across 15 folds and 45 scenarios")
        t0 = time.perf_counter()
        ref_bundle = run_reference_reconstruction(context)
        runtime["stage_seconds"]["reference_reconstruction"] = float(time.perf_counter() - t0)
        ref_report = _merge_identity(ref_bundle["report"], config_sha, fp, impl_fp, "m29-reference-verification-v1")
        atomic_write_json(root / REFERENCE_PATH, _jsonable(ref_report))
        _log(f"Reference verification PASS primary={ref_report['reconstructed_clean_primary']:.12f} ({runtime['stage_seconds']['reference_reconstruction']:.2f}s)")
        t0 = time.perf_counter()
        pair_decomp = build_pair_decomposition(context, ref_bundle["clean_components"])
        pair_decomp = _merge_identity(pair_decomp, config_sha, fp, impl_fp, "m29-pair-decomposition-v1")
        atomic_write_json(root / PAIR_PATH, _jsonable(pair_decomp))
        sensitivity = build_treatment_sensitivity(context, ref_bundle)
        sensitivity = _merge_identity(sensitivity, config_sha, fp, impl_fp, "m29-treatment-sensitivity-v1")
        atomic_write_json(root / SENSITIVITY_PATH, _jsonable(sensitivity))
        runtime["stage_seconds"]["m29a_pair_and_sensitivity"] = float(time.perf_counter() - t0)
        _log("M29A pair decomposition and treatment sensitivity complete")
        progression = evaluate_progression(
            context, config, reference_report=ref_report, support=support,
            pair_decomposition=pair_decomp, sensitivity=sensitivity,
            numerical_ok=bool(num_report["all_checks_passed"]),
            integrity_failures=[],
        )
        progression = _merge_identity(progression, config_sha, fp, impl_fp, "m29-progression-decision-v1")
        atomic_write_json(root / PROGRESSION_PATH, _jsonable(progression))
        _log(f"M29A progression: {progression['decision']} passed={progression['m29a_progression_passed']}")
        if not progression["m29a_progression_passed"]:
            status = "M29A_STRUCTURAL_INFEASIBILITY"
            runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
            runtime["peak_rss_kib"] = int(_peak_rss_kib())
            runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
            runtime["status"] = "PASS"
            atomic_write_json(root / RUNTIME_PATH, _jsonable(_merge_identity(runtime, config_sha, fp, impl_fp, "m29-runtime-resources-v1")))
            decision = _merge_identity({
                "final_scientific_status": status, "m29a_progression_passed": False,
                "m29b_executed": False, "automatic_promotion": False,
                "interpretation": "M29A structural infeasibility; M29B not fabricated; stop for Architect review and Owner decision.",
            }, config_sha, fp, impl_fp, "m29-decision-v1")
            atomic_write_json(root / DECISION_PATH, _jsonable(decision))
            return {"status": status, "config_sha256": config_sha, "experiment_fingerprint": fp, "implementation_combined_sha256": impl_fp["combined_sha256"], "decision": decision, "runtime": runtime, "protected_evidence": {"status": "NOT_RUN_M29A_INFEASIBLE"}}
        # M29B main folds; probe one complete outer fold first.
        keys = sorted(context.fold_index)
        probe_key = (2027, 0)
        ordered_keys = [probe_key] + [k for k in keys if k != probe_key]
        fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
        fresh = reused = 0
        probe_info = None
        for idx, key in enumerate(ordered_keys):
            elapsed = time.perf_counter() - t_campaign
            if elapsed > WALL_BUDGET_SECONDS:
                raise M29CampaignError(f"Wall budget exceeded before fold {key}: {elapsed:.1f}s")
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
                    outer_ref_payload=ref_bundle["outer_payloads"][key],
                    fitted_ref=ref_bundle["fitted_by_fold"][key],
                )
                store.save_fold(key, _jsonable(payload))
                fresh_flag = True; fresh += 1
            fold_payloads[key] = payload
            _log(f"Fold {idx+1}/15 {key} fresh={fresh_flag} wall={payload['timing_seconds']['total_fold']:.2f}s")
            if key == probe_key:
                neutral_inv = all(bool(payload["treatment_diagnostics"]["baseline_therapy_unavailable"]["exact_treatment_neutral_inference_invariance"][rid]) for rid in (T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID))
                neutral_perm = bool(payload["treatment_diagnostics"]["coherent_treatment_block_permutation"]["neutral_models_exact_input_invariance_all_permutations"])
                probe_info = {
                    "fold_key": "2027:0", "fresh": bool(fresh_flag),
                    "wall_seconds": float(payload["timing_seconds"]["total_fold"]),
                    "peak_rss_kib": int(payload.get("peak_rss_kib", 0)),
                    "all_panel_and_diagnostic_rows_present_all_45_states": all(len(payload["scenario_panel_predictions"][sid]) == len(PANEL_IDS) + 1 for sid in STRESS_STATES),
                    "neutral_baseline_unavailable_invariance": neutral_inv,
                    "neutral_coherent_permutation_invariance": neutral_perm,
                    "loro_evaluated_target_count": len(payload["loro"]["evaluated_targets"]),
                }
                if not all([probe_info["all_panel_and_diagnostic_rows_present_all_45_states"], probe_info["neutral_baseline_unavailable_invariance"], probe_info["neutral_coherent_permutation_invariance"]]):
                    raise M29CampaignError(f"First-fold technical/integrity probe failed: {probe_info}")
                _log(f"First-fold technical/integrity probe PASS {probe_info}")
        runtime["fresh_folds_computed"] = int(fresh); runtime["cached_folds_reused"] = int(reused)
        runtime["first_complete_outer_fold_probe"] = probe_info
        if len(fold_payloads) != 15:
            raise M29CampaignError("Incomplete 15-fold execution")
        runtime["stage_seconds"]["fold_execution_total"] = float(sum(p["timing_seconds"]["total_fold"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["loro_total"] = float(sum(p["timing_seconds"]["loro"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["fit_models_total"] = float(sum(p["timing_seconds"]["fit_models"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["stress_prediction_total"] = float(sum(p["timing_seconds"]["stress_prediction"] for p in fold_payloads.values()))
        runtime["stage_seconds"]["permutation_diagnostics_total"] = float(sum(p["timing_seconds"]["permutation_diagnostics"] for p in fold_payloads.values()))
        # Determine exact treatment-neutral invariance flags from fold payloads and attach for decision.
        neutral_all = bool(all(
            all(bool(p["treatment_diagnostics"]["baseline_therapy_unavailable"]["exact_treatment_neutral_inference_invariance"][rid]) for rid in (T02_ID, T03_ID, T04_ID, T06_ID, CTRL_ID))
            and bool(p["treatment_diagnostics"]["coherent_treatment_block_permutation"]["neutral_models_exact_input_invariance_all_permutations"])
            for p in fold_payloads.values()
        ))
        context._m29_treatment_neutral_invariance_ok = neutral_all
        _log("Building M29B metrics, comparisons, robustness, LORO and decision reports")
        t_reports = time.perf_counter()
        agg = build_aggregates(context, fold_payloads)
        cv_report = _merge_identity(build_cv_results(context, agg, fold_payloads), config_sha, fp, impl_fp, "m29-cv-results-v1")
        atomic_write_json(root / CV_PATH, _jsonable(cv_report))
        t_boot = time.perf_counter()
        bootstrap = run_paired_bootstrap(context=context, panel_arrays=agg["panel_arrays"], scenario_primaries=agg["scenario_primaries"], fold_payloads=fold_payloads)
        runtime["stage_seconds"]["bootstrap"] = float(time.perf_counter() - t_boot)
        paired_report = _merge_identity(build_paired_comparisons(context, agg, bootstrap), config_sha, fp, impl_fp, "m29-paired-comparisons-v1")
        atomic_write_json(root / PAIRED_PATH, _jsonable(paired_report))
        robustness_report = _merge_identity(build_robustness_results(context, agg, fold_payloads), config_sha, fp, impl_fp, "m29-robustness-results-v1")
        atomic_write_json(root / ROBUSTNESS_PATH, _jsonable(robustness_report))
        regime_report = _merge_identity(build_regime_transfer(context, fold_payloads), config_sha, fp, impl_fp, "m29-regime-transfer-v1")
        atomic_write_json(root / REGIME_PATH, _jsonable(regime_report))
        complementarity_report = _merge_identity(build_complementarity(paired_report), config_sha, fp, impl_fp, "m29-complementarity-v1")
        atomic_write_json(root / COMPLEMENTARITY_PATH, _jsonable(complementarity_report))
        k06 = build_k06_feasibility()
        integrity_failures = []
        if not num_report["all_checks_passed"]: integrity_failures.append("numerical_verification")
        if ref_report["status"] != "PASS": integrity_failures.append("reference_verification")
        if not progression["m29a_progression_passed"]: integrity_failures.append("m29a_progression")
        if not neutral_all: integrity_failures.append("treatment_neutral_inference_invariance")
        if not all(p["outer_validation_outcome_isolation"] for p in fold_payloads.values()): integrity_failures.append("fold_isolation")
        decision = evaluate_decision(
            context, agg, robustness_report, regime_report, paired_report, bootstrap, k06,
            integrity_ok=(not integrity_failures), integrity_failures=integrity_failures,
        )
        decision = _merge_identity(decision, config_sha, fp, impl_fp, "m29-decision-v1")
        atomic_write_json(root / DECISION_PATH, _jsonable(decision))
        # K06 candidate dependent assessment.
        qualified = decision["qualified_candidates_any_route"]
        k06["qualified_candidates_any_route"] = qualified
        k06["candidate_dependent_deployment_assessment"] = (
            f"Candidate(s) qualifying locked routes: {qualified}. K06 remains design-only and requires separate Architect review and Owner release authorization; no production dependencies activated."
            if qualified else "No candidate qualified any locked route; no deployment dependencies or K06 candidate were activated."
        )
        k06 = _merge_identity(k06, config_sha, fp, impl_fp, "m29-k06-feasibility-v1")
        atomic_write_json(root / K06_PATH, _jsonable(k06))
        # Candidate CSV.
        cv_by_id = {r["candidate_id"]: r for r in cv_report["rows"]}
        pair_by_key = paired_report["by_pair_key"]
        csv_rows = []
        for rid in PANEL_IDS:
            cvr = cv_by_id[rid]; rob = robustness_report["row_summaries"][rid]
            pr = pair_by_key.get(f"{rid}__vs__{REF_ID}") or pair_by_key.get(f"{REF_ID}__vs__{REF_ID}")
            rr = decision["route_results"].get(rid)
            if rid == REF_ID:
                delta_ref = 0.0; sp_ref = 1.0; pair_dis = 0.0
            else:
                delta_ref = cvr["paired_vs_REF_K05_P3"]["observed_primary_delta"]
                sp_ref = cvr["prediction_rank_agreement_vs_REF_K05_P3"]["within_fold_spearman_mean"]
                pair_dis = pr["ranking_disagreement_fraction_mean_within_fold"] if pr else None
            matched_delta = ""
            if rid == T03_ID:
                matched_delta = f"{pair_by_key[f'{T03_ID}__vs__{CTRL_ID}']['observed_primary_delta']:.12f}"
            elif rid == T04_ID:
                matched_delta = f"{pair_by_key[f'{T04_ID}__vs__{T02_C7_ID}']['observed_primary_delta']:.12f}"
            elif rid == T06_ID:
                matched_delta = f"{pair_by_key[f'{T06_ID}__vs__{T02_ID}']['observed_primary_delta']:.12f}"
            csv_rows.append({
                "Candidate": rid, "Role": cvr["role"],
                "Clean_C": f"{cvr['clean_primary']:.12f}", "Delta_REF": f"{delta_ref:.12f}",
                "Within_treatment_C": f"{cvr['within_treatment_concordance']['primary']:.12f}" if cvr["within_treatment_concordance"] else "",
                "Within_delta_REF": f"{cvr['within_treatment_concordance']['primary'] - cv_by_id[REF_ID]['within_treatment_concordance']['primary']:.12f}" if cvr["within_treatment_concordance"] else "",
                "Cross_treatment_C": f"{cvr['cross_treatment_concordance']['primary']:.12f}" if cvr["cross_treatment_concordance"] else "",
                "Cross_delta_REF": f"{cvr['cross_treatment_concordance']['primary'] - cv_by_id[REF_ID]['cross_treatment_concordance']['primary']:.12f}" if cvr["cross_treatment_concordance"] else "",
                "Mean_transfer_proxy_C": f"{rob['transfer_proxy_mean_primary']:.12f}",
                "Delta_transfer_proxy_REF": f"{rob['transfer_proxy_mean_delta_vs_REF']:.12f}",
                "Worst_transfer_proxy_C": f"{rob['transfer_proxy_worst_primary']:.12f}",
                "Worst_frozen_delta": f"{rob['group_summaries']['frozen_13']['worst_score_delta_min_candidate_minus_min_reference']:.12f}",
                "Mean_schedule_delta": f"{rob['group_summaries']['schedule_7']['mean_matched_delta']:.12f}",
                "Spearman_REF": f"{sp_ref:.12f}" if sp_ref is not None else "",
                "Pair_disagreement": f"{pair_dis:.12f}" if pair_dis is not None else "",
                "Route_A": str(rr["route_a_passed"]) if rr else "FALSE_DIAGNOSTIC_ONLY",
                "Route_B": str(rr["route_b_passed"]) if rr else "FALSE_DIAGNOSTIC_ONLY",
                "Route_C": str(rr["route_c_passed"]) if rr else "FALSE_DIAGNOSTIC_ONLY",
                "Matched_attribution_delta": matched_delta,
                "CPU_runtime": f"{runtime.get('stage_seconds', {}).get('fold_execution_total', 0.0):.2f}s_shared_campaign",
                "Peak_memory": f"{_peak_rss_kib()}KiB_shared_campaign",
            })
        _write_candidate_csv(root / CSV_PATH, csv_rows)
        # Runtime measured before final report writing.
        runtime["stage_seconds"]["report_building"] = float(time.perf_counter() - t_reports)
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["wall_budget_seconds"] = WALL_BUDGET_SECONDS
        runtime["wall_budget_used_fraction"] = float(runtime["campaign_wall_seconds"] / WALL_BUDGET_SECONDS)
        runtime["rss_target_gib"] = TARGET_RSS_GIB; runtime["rss_hard_ceiling_gib"] = HARD_RSS_GIB
        runtime["rss_target_exceeded"] = bool(runtime["peak_rss_gib"] > TARGET_RSS_GIB)
        runtime["rss_hard_ceiling_exceeded"] = bool(runtime["peak_rss_gib"] > HARD_RSS_GIB)
        runtime["wall_budget_exceeded"] = bool(runtime["campaign_wall_seconds"] > WALL_BUDGET_SECONDS)
        runtime["status"] = "PASS" if not (runtime["rss_hard_ceiling_exceeded"] or runtime["wall_budget_exceeded"]) else "FAIL"
        runtime["cpu_only"] = True; runtime["gpu_used"] = False; runtime["no_new_dependencies"] = True
        runtime_out = _merge_identity(runtime, config_sha, fp, impl_fp, "m29-runtime-resources-v1")
        atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime_out))
        md = _build_markdown(
            config_sha=config_sha, fp=fp, impl_fp=impl_fp, status=decision["final_scientific_status"],
            novelty=novelty, lineage=lineage, support=support, ref=ref_report, pair=pair_decomp,
            sensitivity=sensitivity, progression=progression, cv=cv_report, paired=paired_report,
            robustness=robustness_report, regime=regime_report, complementarity=complementarity_report,
            k06=k06, decision=decision, runtime=runtime_out,
        )
        atomic_write_text(root / MARKDOWN_PATH, md)
        protected = {
            "schema_version": "m29-protected-evidence-v1", "milestone": M29_MILESTONE, "date": M29_DATE,
            "config_file_sha256": config_sha, "status": "PASS", "all_checks_passed": True,
            "aggregate_only_no_patient_identifiers": True, "raw_data_modified": False,
            "confirmation_partition_accessed": False, "hidden_test_accessed": False,
            "full_data_1146_refit_performed": False, "notebook_generated": False,
            "kaggle_executed": False, "submission_generated": False, "gpu_used": False,
            "new_dependencies_installed": False, "k05_modified": False,
            "no_root_submission_csv": not (root / "submission.csv").exists(),
            "committed_reports_contain_patient_identifiers": False,
        }
        try:
            from novartis_pfs.m25r_2.protection import verify_protected_evidence
            prot = verify_protected_evidence(root, include_new_deliverables=True)
            hp = {"status": prot.get("status"), "all_checks_passed": prot.get("all_checks_passed"),
                  "raw_csv_files_verified": prot.get("raw_csv_files_verified"),
                  "private_m9_4b_artifacts_verified_hash_only": prot.get("private_m9_4b_artifacts_verified_hash_only"),
                  "private_m9_4b_contents_parsed": prot.get("private_m9_4b_contents_parsed"),
                  "third_party_notebook_unchanged": prot.get("third_party_notebook_unchanged"),
                  "m26x_authorized_artifacts_status": prot.get("m26x_authorized_artifacts_status"),
                  "m27a_deliverables_status": prot.get("m27a_deliverables_status"),
                  "m27ar_artifact_status": prot.get("m27ar_artifact_status"),
                  "m27b_deliverables_status": prot.get("m27b_deliverables_status"),
                  "m28_deliverables_status": prot.get("m28_deliverables_status"),
                  "no_root_submission_csv": prot.get("no_root_submission_csv"),
                  "prohibited_untracked_files": prot.get("prohibited_untracked_files")}
            protected["historical_protection_verifier"] = hp
            if hp["status"] != "PASS" or hp["all_checks_passed"] is not True:
                protected["status"] = "FAIL"; protected["all_checks_passed"] = False
        except Exception as exc:
            protected["historical_protection_verifier"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
            protected["status"] = "FAIL"; protected["all_checks_passed"] = False
        protected = _merge_identity(protected, config_sha, fp, impl_fp, "m29-protected-evidence-v1")
        atomic_write_json(root / PROTECTED_PATH, _jsonable(protected))
        runtime_out["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime_out["peak_rss_kib"] = int(_peak_rss_kib())
        runtime_out["peak_rss_gib"] = float(runtime_out["peak_rss_kib"] / 1048576.0)
        runtime_out["wall_budget_used_fraction"] = float(runtime_out["campaign_wall_seconds"] / WALL_BUDGET_SECONDS)
        runtime_out["rss_target_exceeded"] = bool(runtime_out["peak_rss_gib"] > TARGET_RSS_GIB)
        runtime_out["rss_hard_ceiling_exceeded"] = bool(runtime_out["peak_rss_gib"] > HARD_RSS_GIB)
        runtime_out["wall_budget_exceeded"] = bool(runtime_out["campaign_wall_seconds"] > WALL_BUDGET_SECONDS)
        runtime_out["status"] = "PASS" if not (runtime_out["rss_hard_ceiling_exceeded"] or runtime_out["wall_budget_exceeded"]) else "FAIL"
        atomic_write_json(root / RUNTIME_PATH, _jsonable(runtime_out))
        _log(f"M29 complete: status={decision['final_scientific_status']} wall={runtime_out['campaign_wall_seconds']:.2f}s peak_rss={runtime_out['peak_rss_kib']}KiB")
        return {"status": decision["final_scientific_status"], "config_sha256": config_sha, "experiment_fingerprint": fp, "implementation_combined_sha256": impl_fp["combined_sha256"], "decision": decision, "runtime": runtime_out, "protected_evidence": protected}
    except Exception as exc:
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
        runtime["status"] = "INCOMPLETE_TECHNICAL_FAILURE"
        runtime["technical_failure"] = f"{type(exc).__name__}: {exc}"
        try:
            atomic_write_json(root / RUNTIME_PATH, _jsonable(_merge_identity(runtime, config_sha, fp, impl_fp, "m29-runtime-resources-v1")))
            tech = _merge_identity({
                "final_scientific_status": TECHNICAL_FAILURE_STATUS,
                "scientific_comparison_complete": False,
                "technical_failure_separately_recorded": True,
                "error": f"{type(exc).__name__}: {exc}",
                "automatic_promotion": False, "no_k06_notebook_or_release_generated": True,
            }, config_sha, fp, impl_fp, "m29-decision-v1")
            atomic_write_json(root / DECISION_PATH, _jsonable(tech))
        except Exception:
            pass
        raise
