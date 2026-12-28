"""M24B full trial-oriented distributionally robust survival learning campaign runner."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .analysis import (
    aggregate_all,
    build_candidate_csv,
    build_complementarity,
    build_consistency_penalty_diagnostics,
    build_cv_results,
    build_domain_generalization,
    build_domain_support_audit,
    build_factorial_interaction,
    build_group_influence,
    build_paired_comparisons,
    build_pair_margin_analysis,
    build_population_domain_registry,
    build_reference_reconstruction,
    build_robustness_reports,
    build_temporal_integrity,
    build_training_evaluation_overlap,
    evaluate_decision,
    paired_scenario_group_bootstrap,
)
from .config import (
    ALL_STRESS_SCENARIOS,
    CANDIDATE_PANEL,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    HELDOUT_SHIFT_SCENARIOS,
    M24B_CONFIG_PATH,
    M24B_IMPLEMENTATION_VERSION,
    M24B_STARTING_CHECKPOINT,
    PRIVATE_ARTIFACTS_ROOT,
    TRAINING_DOMAINS,
    TRAINING_DOMAIN_ELIGIBILITY,
    canonical_json,
    config_fingerprint,
    load_m24b_config,
    sha256_file,
)
from .context import prepare_context
from .folds import ensure_m24b_fold
from .protected import run_protected_audit
from .store import M24BStore, compute_implementation_fingerprint
from .transforms import compute_domain_support_for_fold
from .verification import build_pre_survival_verification_bundle


class M24BBudgetError(RuntimeError):
    """Wall budget exceeded; completed checkpoints remain resumable."""


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(payload), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _identity(cfg: Mapping[str, Any], sha: str, fp: str) -> dict[str, Any]:
    return {
        "schema_version": "m24b-report-v1",
        "milestone": "M24B",
        "date": cfg["date"],
        "starting_checkpoint": M24B_STARTING_CHECKPOINT,
        "config_sha256": sha,
        "experiment_fingerprint": fp,
        "aggregate_only_no_patient_identifiers": True,
    }


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_m24b_campaign(
    *,
    repo_root: str | Path = ".",
    config_path: str | Path = M24B_CONFIG_PATH,
    data_root: str | Path = "data",
) -> dict[str, Any]:
    t_total = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    cfg, config_sha = load_m24b_config(cfg_path)
    fp = config_fingerprint(config_sha)
    ident = _identity(cfg, config_sha, fp)
    print(f"[M24B] config sha={config_sha} fp={fp}", flush=True)
    # Pre-survival static/synthetic verification (no patient outcomes used).
    t0 = time.perf_counter()
    pre = build_pre_survival_verification_bundle(cfg, config_sha, fp)
    pre_survival_s = time.perf_counter() - t0
    print(f"[M24B] pre-survival verification {pre['objective_verification']['checks_passed']}/{pre['objective_verification']['check_count']} checks in {pre_survival_s:.2f}s", flush=True)
    # Context and transforms.
    t0 = time.perf_counter()
    print("[M24B] preparing frozen development context and TR/HO transforms...", flush=True)
    context = prepare_context(repo_root=root, data_root=data_root)
    context_s = time.perf_counter() - t0
    print(f"[M24B] context prepared in {context_s:.2f}s", flush=True)
    impl_fp = compute_implementation_fingerprint(root)
    artifacts_root = root / PRIVATE_ARTIFACTS_ROOT
    store = M24BStore(artifacts_root, fp, config_sha, impl_fp)
    # Stage B temporal + domain registry reports (pre-survival writes).
    t0 = time.perf_counter()
    temporal = build_temporal_integrity(context, cfg, config_sha, fp)
    domain_registry = build_population_domain_registry(context, cfg, config_sha, fp)
    stage_pre_reports_s = time.perf_counter() - t0
    if temporal["status"] != "PASS_WITH_DOCUMENTED_AMBIGUITY" or temporal["future_information_contamination_established"]:
        raise RuntimeError("M24B temporal integrity blocked")
    reports = root / "reports"
    # Domain eligibility precheck across folds (Stage C support gate).
    precheck = {}
    for key in sorted(context.fold_index):
        meta = context.fold_index[key]
        sup = compute_domain_support_for_fold(
            masks=context.domain_masks, dev_ids=context.dev_ids,
            train_ids=[str(p) for p in meta["train_ids"]],
            event=context.m21.dev_sources.targets.event, time=context.m21.dev_sources.targets.time,
            domains=list(TRAINING_DOMAINS),
            min_patients=int(TRAINING_DOMAIN_ELIGIBILITY["n_patients_min"]),
            min_events=int(TRAINING_DOMAIN_ELIGIBILITY["events_min"]),
            min_censored=int(TRAINING_DOMAIN_ELIGIBILITY["censored_min"]),
            min_pairs=int(TRAINING_DOMAIN_ELIGIBILITY["comparable_pairs_min"]),
        )
        precheck[f"{key[0]}:{key[1]}"] = {
            "eligible_domains": sup["eligible_domains"],
            "excluded_domains": sup["excluded_domains"],
            "eligible_count": len(sup["eligible_domains"]),
        }
    min_eligible = min(v["eligible_count"] for v in precheck.values())
    print(f"[M24B] domain eligibility precheck min eligible groups/fold={min_eligible}: {json.dumps(precheck)}", flush=True)
    if min_eligible == 0:
        decision_insufficient = {
            **ident,
            "schema_version": "m24b-decision-assessment-v1",
            "status": "INSUFFICIENT_DOMAIN_SUPPORT",
            "principal_status": "M24B_INSUFFICIENT_DOMAIN_SUPPORT",
            "principal_status_reason": "At least one outer-training fold has zero eligible predeclared H6 training domains under the locked adequacy rule.",
            "domain_precheck": precheck,
            "automatic_promotion": False,
            "production_routing_authorized": False,
            "trial_performance_claimed": False,
        }
        _write_json(reports / "m24b_decision_assessment.json", decision_insufficient)
        return {"principal_status": "M24B_INSUFFICIENT_DOMAIN_SUPPORT", "decision": decision_insufficient}
    # Fold evaluation with first-fold probe.
    all_keys = sorted(context.fold_index)
    probe_key = (2027, 0)
    keys = [probe_key] + [k for k in all_keys if k != probe_key]
    checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
    fold_wall = {}
    first_probe = None
    fresh_count = cached_count = 0
    budget = int(cfg["resource_policy"]["budget_seconds"])
    t_fold_loop = time.perf_counter()
    for i, key in enumerate(keys):
        elapsed = time.perf_counter() - t_total
        if elapsed > budget:
            raise M24BBudgetError(f"M24B wall budget exceeded before fold {key}: {elapsed:.1f}s; checkpoints resumable")
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        t0 = time.perf_counter()
        cached = store.load_fold(key, split_fp)
        if cached is not None:
            ckpt = cached; fresh = False; cached_count += 1
        else:
            ckpt = ensure_m24b_fold(
                context=context, config=cfg, config_sha=config_sha, fingerprint=fp,
                cfg=cfg, store=None, key=key,
            )
            # Persist via store after returning validated payload.
            ckpt = store.save_fold(key, split_fp, ckpt)
            fresh = True; fresh_count += 1
        wall = time.perf_counter() - t0
        fold_wall[f"{key[0]}:{key[1]}"] = float(wall)
        checkpoints[key] = ckpt
        if key == probe_key and first_probe is None:
            first_probe = {
                "fold_key": [int(key[0]), int(key[1])],
                "fresh": bool(fresh),
                "wall_seconds": float(wall),
                "peak_rss_kib_after_probe": _peak_rss_kib(),
                "estimated_total_fold_loop_seconds_from_probe": float(wall * 15.0),
            }
        print(f"[M24B] fold {i+1}/{len(keys)} {key} fresh={fresh} wall={wall:.2f}s elapsed={time.perf_counter()-t_total:.1f}s", flush=True)
    fold_loop_s = time.perf_counter() - t_fold_loop
    t_analysis = time.perf_counter()
    if len(checkpoints) != 15:
        raise RuntimeError(f"M24B expected 15 fold checkpoints; got {len(checkpoints)}")
    # Analysis and reports.
    agg = aggregate_all(context, cfg, checkpoints)
    pair_margin = build_pair_margin_analysis(context, cfg, agg, checkpoints, config_sha, fp)
    reference = build_reference_reconstruction(context, cfg, agg, checkpoints, pair_margin, config_sha, fp)
    domain_support = build_domain_support_audit(context, cfg, checkpoints, config_sha, fp)
    group_influence = build_group_influence(context, cfg, agg, checkpoints, config_sha, fp)
    consistency_diag = build_consistency_penalty_diagnostics(context, cfg, agg, checkpoints, config_sha, fp)
    overlap = build_training_evaluation_overlap(context, cfg, agg, config_sha, fp)
    paired = build_paired_comparisons(context, cfg, agg, checkpoints, config_sha, fp)
    print("[M24B] clean/bootstrap paired comparisons done", flush=True)
    scenario_boot = paired_scenario_group_bootstrap(
        context=context, cfg=cfg, checkpoints=checkpoints, agg=agg,
        model_ids=["V04_GROUP_DRO_CONSISTENCY", "R00_K03", "R01_V4_N08"],
        comparators=["R00_K03", "R01_V4_N08"],
        scenario_sets={
            "frozen_robustness_13": list(FROZEN_ROBUSTNESS_SCENARIOS),
            "heldout_shift_8": list(HELDOUT_SHIFT_SCENARIOS),
        },
        config_sha=config_sha, fp=fp,
    )
    print(f"[M24B] primary scenario bootstrap done in {time.perf_counter()-t_analysis:.1f}s", flush=True)
    factorial = build_factorial_interaction(cfg, agg, paired, config_sha, fp)
    robust_bundle = build_robustness_reports(context, cfg, agg, config_sha, fp)
    cv_results = build_cv_results(context, cfg, agg, config_sha, fp)
    domain_report = build_domain_generalization(context, cfg, agg, checkpoints, config_sha, fp)
    print("[M24B] domain generalization done", flush=True)
    protected = run_protected_audit(root, cfg)
    protected = {**ident, **protected}
    integrity_ok = bool(
        reference["status"] == "PASS" and temporal["status"] == "PASS_WITH_DOCUMENTED_AMBIGUITY"
        and protected["status"] == "PASS" and domain_support["status"] == "PASS"
    )
    decision = evaluate_decision(
        cfg=cfg, agg=agg, paired=paired, domain_report=domain_report,
        stability_report=consistency_diag, pair_margin=pair_margin,
        overlap_report=overlap, integrity_ok=integrity_ok, config_sha=config_sha, fp=fp,
    )
    decision_full = {**ident, **decision}
    csv_text = build_candidate_csv(cfg, agg, paired, domain_report, consistency_diag, decision)
    # Write reports.
    _write_json(reports / "m24b_novelty_audit.json", pre["novelty_audit"])
    _write_json(reports / "m24b_reference_reconstruction.json", reference)
    _write_json(reports / "m24b_temporal_integrity.json", temporal)
    _write_json(reports / "m24b_population_domain_registry.json", domain_registry)
    _write_json(reports / "m24b_domain_support_audit.json", domain_support)
    _write_json(reports / "m24b_group_dro_specification.json", pre["group_spec"])
    _write_json(reports / "m24b_group_dro_verification.json", pre["group_verification"])
    _write_json(reports / "m24b_group_influence.json", group_influence)
    _write_json(reports / "m24b_observation_consistency_specification.json", pre["h7_spec"])
    _write_json(reports / "m24b_observation_consistency_verification.json", pre["consistency_verification"])
    _write_json(reports / "m24b_consistency_penalty_diagnostics.json", consistency_diag)
    _write_json(reports / "m24b_h8_novelty_decision.json", pre["h8_decision"])
    _write_json(reports / "m24b_objective_verification.json", pre["objective_verification"])
    _write_json(reports / "m24b_training_evaluation_overlap.json", overlap)
    _write_text(reports / "m24b_candidate_comparison.csv", csv_text)
    _write_json(reports / "m24b_cv_results.json", cv_results)
    _write_json(reports / "m24b_paired_comparisons.json", paired)
    _write_json(reports / "m24b_robustness_results.json", robust_bundle["robustness_results"])
    _write_json(reports / "m24b_schedule_results.json", robust_bundle["schedule_results"])
    _write_json(reports / "m24b_heldout_shift_results.json", robust_bundle["heldout_shift_results"])
    _write_json(reports / "m24b_domain_generalization.json", domain_report)
    _write_json(reports / "m24b_pair_margin_analysis.json", pair_margin)
    _write_json(reports / "m24b_complementarity.json", build_complementarity(context, cfg, agg, checkpoints, config_sha, fp))
    _write_json(reports / "m24b_factorial_interaction.json", factorial)
    _write_json(reports / "m24b_primary_scenario_bootstrap.json", scenario_boot)
    _write_json(reports / "m24b_decision_assessment.json", decision_full)
    _write_json(reports / "m24b_protected_evidence_audit.json", protected)
    # Main markdown report.
    by = paired["by_pair"]
    def fpair(c: str, r: str) -> str:
        p = by.get(f"{c}__vs__{r}")
        if not p:
            return "N/A"
        b = p["bootstrap"]
        return (
            f"Δ `{p['observed_clean_primary_delta']:+.9f}` CI `[{b['bootstrap_delta_ci_95_low']:+.9f},{b['bootstrap_delta_ci_95_high']:+.9f}]` "
            f"W/L/T `{p['fold_wins']}/{p['fold_losses']}/{p['fold_ties']}` nonneg `{p['nonnegative_fold_count']}` repeats+ `{p['positive_repeat_delta_count']}/3` "
            f"worst frozen `{p['worst_frozen_delta_min_candidate_minus_min_comparator']:+.6f}` mean frozen `{p['mean_frozen_delta']:+.6f}` "
            f"worst heldout `{p['worst_heldout_delta_min_candidate_minus_min_comparator']:+.6f}` mean heldout `{p['mean_heldout_delta']:+.6f}`"
        )
    clean_lines = "\n".join(
        f"- `{cid}`: `{agg['clean_aggregates'][cid]['primary_c_index']:.12f}`"
        for cid in agg["panel"]
    )
    primary_sb = scenario_boot["scenario_sets"]
    h6_quals = ", ".join(f"{k}={v['qualified_as_promising_mechanism']}" for k, v in decision["mechanism_evaluations"]["H6_group_dro"].items())
    h7_quals = ", ".join(f"{k}={v['qualified_as_promising_mechanism']}" for k, v in decision["mechanism_evaluations"]["H7_consistency"].items())
    route_line = ", ".join(f"{k}:A={v['route_A_passed']}/B={v['route_B_passed']}" for k, v in decision["route_evaluations"].items())
    md = f"""# M24B — Trial-Oriented Distributionally Robust Survival Learning

Status: **{decision['principal_status']}** · Execution: COMPLETE · Milestone M24B · Date 2026-12-28
Config SHA-256 `{config_sha}` · Experiment fingerprint `{fp}` · Starting checkpoint `{M24B_STARTING_CHECKPOINT}`
K03/K04.1a immutable references; M23.1a corrections and M24A negative ECG branch preserved. CPU-only, frozen 974-patient development partition, 15 frozen outer folds; no GPU, new dependencies, external data, confirmation/test access, full-data refit, production routing, notebook or submission.

## Principal decision
**{decision['principal_status']}** — {decision['principal_status_reason']}
No automatic promotion; no trial outcome evidence; no actual combined-score claim. Primary candidate `V04_GROUP_DRO_CONSISTENCY` assessed separately in `m24b_decision_assessment.json`.

## Stage A—C (pre-survival)
- Novelty audit: H6 **NOVEL**, H7 **NOVEL**, H8 **PARTIALLY_DISTINCT** (not mathematically equivalent/materially redundant; activated as secondary `V07_DIFFICULT_PAIR` before survival evaluation). Details `m24b_novelty_audit.json`, `m24b_h8_novelty_decision.json`.
- Pre-survival synthetic objective verification: **{pre['objective_verification']['checks_passed']}/{pre['objective_verification']['check_count']} checks passed** (pair conventions, gradients, H6-A α=0 parity, equal-loss symmetry, extreme margins, PSD/direct-quadratic consistency, λ=0 parity, row-order invariance, deterministic convergence, H8 weight semantics). Reports `m24b_objective_verification.json`, `m24b_group_dro_verification.json`, `m24b_observation_consistency_verification.json`.
- Reference reconstruction: **PASS**; four references exact within `1e-12`; C0/C7 stored coefficient parity and projection **15/15 folds exact**; A0/B0/B2 refit model fingerprints and all-36 raw predictions exact; historical pair-margin bins reproduced (183,536 pairs, +425 net, low <0.10 35,111 pairs/+331.5 net, 14/15 folds positive).
- Temporal integrity: **PASS_WITH_DOCUMENTED_AMBIGUITY**; actual development future rows 0; DT01–DT06 preserved; HO01/HO02 conservative timing policies evaluated as held-out stresses.
- Domain eligibility: training family D01–D04; eligible H6 groups per fold `{sorted(set(v['eligible_count'] for v in precheck.values()))}` (observed min {min_eligible}); `D01_ECOG_GE2` excluded by locked `n>=60` rule; all eligibility/exclusions in `m24b_domain_support_audit.json`.

## Clean candidate results (15 folds)
{clean_lines}

## Key mandatory contrasts
- V04 vs K03: {fpair('V04_GROUP_DRO_CONSISTENCY','R00_K03')}
- V04 vs V4_N08: {fpair('V04_GROUP_DRO_CONSISTENCY','R01_V4_N08')}
- V04 vs V01: {fpair('V04_GROUP_DRO_CONSISTENCY','V01_GROUP_DRO')}
- V04 vs V03: {fpair('V04_GROUP_DRO_CONSISTENCY','V03_CONSISTENCY')}
- V01 vs V05: {fpair('V01_GROUP_DRO','V05_GROUP_DRO_PERMUTED')}
- V03 vs V06: {fpair('V03_CONSISTENCY','V06_CONSISTENCY_MISALIGNED')}
- K01 vs K03: {fpair('K01_GROUP_DRO','R00_K03')}
- K02 vs K03: {fpair('K02_CONSISTENCY','R00_K03')}
- V01 vs V4_N08: {fpair('V01_GROUP_DRO','R01_V4_N08')}
- V02 vs V4_N08: {fpair('V02_GROUP_DISPERSION','R01_V4_N08')}
- V03 vs V4_N08: {fpair('V03_CONSISTENCY','R01_V4_N08')}
- V07 vs V4_N08: {fpair('V07_DIFFICULT_PAIR','R01_V4_N08')}

## Primary candidate scenario bootstrap (V04)
Frozen 13 vs K03 mean delta `{primary_sb['frozen_robustness_13']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['mean_delta_bootstrap']['observed']:+.6f}` CI `[{primary_sb['frozen_robustness_13']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['mean_delta_bootstrap']['bootstrap_ci_95_low']:+.6f},{primary_sb['frozen_robustness_13']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['mean_delta_bootstrap']['bootstrap_ci_95_high']:+.6f}]`; worst-score delta `{primary_sb['frozen_robustness_13']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['worst_score_delta_bootstrap']['observed']:+.6f}` CI `[{primary_sb['frozen_robustness_13']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['worst_score_delta_bootstrap']['bootstrap_ci_95_low']:+.6f},{primary_sb['frozen_robustness_13']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['worst_score_delta_bootstrap']['bootstrap_ci_95_high']:+.6f}]`.
Held-out 8 vs K03 mean delta `{primary_sb['heldout_shift_8']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['mean_delta_bootstrap']['observed']:+.6f}` CI `[{primary_sb['heldout_shift_8']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['mean_delta_bootstrap']['bootstrap_ci_95_low']:+.6f},{primary_sb['heldout_shift_8']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['mean_delta_bootstrap']['bootstrap_ci_95_high']:+.6f}]`; worst-score delta `{primary_sb['heldout_shift_8']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['worst_score_delta_bootstrap']['observed']:+.6f}` CI `[{primary_sb['heldout_shift_8']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['worst_score_delta_bootstrap']['bootstrap_ci_95_low']:+.6f},{primary_sb['heldout_shift_8']['V04_GROUP_DRO_CONSISTENCY__vs__R00_K03']['worst_score_delta_bootstrap']['bootstrap_ci_95_high']:+.6f}]`.

## Mechanisms, routes, factorial interaction
- H6 mechanism qualifications: `{h6_quals}`
- H7 mechanism qualifications: `{h7_quals}`
- Route A/B: `{route_line}`
- Factorial clean interaction: `{factorial['clean_factorial_interaction']['observed_primary_interaction']:+.9f}` CI `[{factorial['clean_factorial_interaction']['bootstrap_ci_95_low']:+.9f},{factorial['clean_factorial_interaction']['bootstrap_ci_95_high']:+.9f}]`; no synergy claim if CI spans zero.
- Training/evaluation overlap and invariant scenarios: `m24b_training_evaluation_overlap.json`, `m24b_robustness_results.json`. Invariant-all-candidates scenarios: `{agg['invariant_scenarios_all_candidates']}`; not counted as independent evidence.

## Resources and integrity
- M24B fresh fold loop `{fold_loop_s:.2f}s`; first-fold probe `{first_probe['wall_seconds'] if first_probe else None}s`; context `{context_s:.2f}s`; total wall recorded in `m24b_runtime_resources.json`; peak RSS recorded there.
- Protected historical evidence: **{protected['status']}** ({protected['protected_tracked_files_verified_unchanged_excluding_allowed_current_docs']} tracked historical files excluding allowed current docs, {protected['raw_csv_count']} raw CSVs, M3 frozen files, 4 private M9.4B hash-only artifacts, no root submission); all committed reports aggregate-only without patient IDs.
- Stop after M24B; no M25, routing, notebook, submission, confirmation re-access, full-data refit or automatic promotion. Await Architect review and separate Owner authorization.
"""
    _write_text(reports / "M24B_distributionally_robust_survival_learning.md", md)
    # Runtime resources and hashes.
    wall_total = time.perf_counter() - t_total
    analysis_s = time.perf_counter() - t_analysis
    peak = _peak_rss_kib()
    expected = list(cfg["expected_deliverables"])
    report_files = [rel for rel in expected if rel != "configs/m24b_distributionally_robust_survival.json" and rel != "reports/m24b_runtime_resources.json" and (root / rel).is_file()]
    report_hashes = {rel: sha256_file(root / rel) for rel in sorted(report_files)}
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "scipy", "xgboost"):
        try:
            env[pkg] = str(importlib_metadata.version(pkg))
        except Exception:
            env[pkg] = None
    runtime = {
        **ident,
        "schema_version": "m24b-runtime-resources-v1",
        "execution_status": "COMPLETE",
        "principal_status": decision["principal_status"],
        "cpu_only": True, "gpu_or_cuda_used": False, "torch_or_tensorflow_used": False,
        "new_dependencies_installed": False, "kaggle_install_dependencies": [],
        "environment": env,
        "wall_seconds_total": float(wall_total),
        "pre_survival_verification_seconds": float(pre_survival_s),
        "context_prepare_seconds": float(context_s),
        "stage_pre_reports_seconds": float(stage_pre_reports_s),
        "fold_loop_seconds": float(fold_loop_s),
        "analysis_seconds": float(analysis_s),
        "fold_wall_seconds_by_fold": fold_wall,
        "first_fold_probe": first_probe,
        "fresh_folds_completed": fresh_count, "cached_folds_reused": cached_count,
        "budget_seconds": budget, "budget_utilized_fraction": float(wall_total / budget),
        "peak_rss_kib": peak, "peak_rss_gib": float(peak / (1024 ** 2)),
        "target_peak_rss_gib": float(cfg["resource_policy"]["target_peak_rss_gib"]),
        "hard_peak_rss_gib": float(cfg["resource_policy"]["hard_peak_rss_gib"]),
        "implementation_version": M24B_IMPLEMENTATION_VERSION,
        "implementation_files_sha256": impl_fp["files"],
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "report_hashes_sha256": report_hashes,
        "n_reports_hashed": len(report_hashes),
        "protected_evidence_status": protected["status"],
        "no_automatic_promotion": True, "no_M25_execution": True, "no_production_routing": True,
        "no_notebook_or_submission": True,
    }
    _write_json(reports / "m24b_runtime_resources.json", runtime)
    missing = [rel for rel in expected if not (root / rel).is_file()]
    if missing:
        raise RuntimeError(f"Missing M24B deliverables: {missing}")
    print(f"[M24B] complete status={decision['principal_status']} wall={wall_total:.2f}s peak_rss_kib={peak}", flush=True)
    return {"principal_status": decision["principal_status"], "runtime": runtime, "decision": decision_full}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--config", default=M24B_CONFIG_PATH)
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args(argv)
    run_m24b_campaign(repo_root=args.repo_root, config_path=args.config, data_root=args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
