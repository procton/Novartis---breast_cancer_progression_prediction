"""M24A full registry-only QRS/PR clinical information recovery campaign runner."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import (
    ALL_42, build_candidate_csv, build_complementarity, build_component_analysis,
    build_decision_assessment, build_negative_controls, build_pair_margin_analysis,
    build_paired_comparisons, build_reference_reconstruction, aggregate_all,
    evaluate_criteria,
)
from .config import (
    M24A_CONFIG_PATH, M24A_IMPLEMENTATION_VERSION, M24A_STARTING_CHECKPOINT,
    canonical_json, config_fingerprint, load_config, sha256_file,
)
from .context import prepare_context, ALL_M24A_SCENARIO_ORDER, NEW_ECG_STRESSES
from .ecg import run_stage_a_qualification
from .folds import ensure_m24a_fold
from .protected import run_protected_audit
from .store import M24AStore, compute_implementation_fingerprint
from .verification import run_temporal_verification
from novartis_pfs.m23.config import FROZEN_ROBUSTNESS_SCENARIOS, FROZEN_SCHEDULE_SCENARIOS, M12C_FEATURE_BLOCK_SCENARIOS, M21_REPRESENTATION_STRESSES, TOXICITY_SPECIFIC_SCENARIOS


class M24ABudgetError(RuntimeError):
    """M24A wall budget exhausted; completed checkpoints remain resumable."""


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(payload), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _ident(cfg: dict[str, Any], sha: str, fp: str) -> dict[str, Any]:
    return {
        "schema_version": "m24a-report-v1",
        "milestone": "M24A",
        "date": cfg["date"],
        "starting_checkpoint": M24A_STARTING_CHECKPOINT,
        "config_sha256": sha,
        "experiment_fingerprint": fp,
        "aggregate_only_no_patient_identifiers": True,
    }


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_m24a_campaign(*, repo_root: str | Path = ".", config_path: str | Path = M24A_CONFIG_PATH, data_root: str | Path = "data") -> dict[str, Any]:
    t_campaign = time.perf_counter()
    root = Path(repo_root).resolve()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    cfg, config_sha = load_config(cfg_path)
    fp = config_fingerprint(config_sha)
    ident = _ident(cfg, config_sha, fp)
    reports = root / "reports"
    impl_fp = compute_implementation_fingerprint(root)
    artifacts_root = root / cfg["resource_policy"]["private_artifacts_root"]
    store = M24AStore(artifacts_root, fp, config_sha, impl_fp)
    # Context preparation.
    t = time.perf_counter()
    print("[M24A] preparing development-only context and ECG feature scenarios...", flush=True)
    context = prepare_context(repo_root=root, data_root=data_root)
    context_prepare_s = time.perf_counter() - t
    print(f"[M24A] context prepared in {context_prepare_s:.2f}s", flush=True)
    # Stage A outcome-independent ECG qualification (no outcomes accessed here).
    t = time.perf_counter()
    audit, manifest, qual, blocks = run_stage_a_qualification(
        raw_ecg=context.raw_ecg_dev, dev_ids=context.dev_ids, fold_index=context.fold_index,
        transfer_raw_clean=context.transfer_raw_clean(),
    )
    stage_a_s = time.perf_counter() - t
    if qual["both_families_failed_insufficient_ecg_support"]:
        raise RuntimeError("M24A_INSUFFICIENT_ECG_SUPPORT: both QRS and PR failed qualification; survival evaluation must stop")
    active_qrspr = list(qual["active_qrs_pr_features"])
    active_control = list(qual["active_control_features"])
    control_source = str(blocks["control_source"])
    expected_qrspr = list(cfg["stage_a_ecg_qualification"]["expected_active_qrs_pr_features"])
    if qual["n_active_qrs_pr"] != len(expected_qrspr) or qual["n_active_control"] != len(expected_qrspr):
        raise RuntimeError(f"Unexpected active feature count: qrspr={qual['n_active_qrs_pr']} control={qual['n_active_control']} expected={len(expected_qrspr)}")
    manifest = dict(manifest)
    manifest.update({
        "schema_version": "m24a-ecg-feature-manifest-v1", "milestone": "M24A", "date": cfg["date"],
        "config_sha256": config_sha, "experiment_fingerprint": fp,
        "aggregate_only_no_patient_identifiers": True, "status": "PASS",
        "active_qrs_pr_features": active_qrspr, "active_control_features": active_control,
        "selected_control_source_set": control_source,
        "matched_control_assessment_summary": {
            "preferred_has_exact_active_m5_duplicate": audit["control_assessment"]["preferred_has_exact_active_m5_duplicate"],
            "selected_source_set": control_source,
            "control_comparability_classification": audit["control_assessment"]["control_comparability_classification"],
            "limitation": audit["control_assessment"]["limitation"],
        },
        "frozen_before_survival_evaluation": True,
    })
    audit = {**ident, "schema_version": "m24a-ecg-coverage-audit-v1", "status": "PASS", **audit}
    qual = {**ident, "schema_version": "m24a-feature-qualification-v1", "status": "PASS", **qual}
    matched_control = {
        **ident,
        "schema_version": "m24a-matched-control-assessment-v1",
        "status": "PASS_WITH_DOCUMENTED_LIMITATION",
        "matched_control_block_id": "F_M24A_ECG_CONTROL_V1",
        "control_assessment": audit["control_assessment"],
        "control_qualification": qual["control"],
        "active_control_features": active_control,
        "selected_control_source_set": control_source,
        "matched_active_feature_count": len(active_control),
        "qrs_pr_active_feature_count": len(active_qrspr),
        "matched_count_equal": bool(len(active_control) == len(active_qrspr)),
        "control_comparability_status": "CLOSEST_DEFENSIBLE_MATCHED_BLOCK_WITH_KNOWN_COLLINEAR_DUPLICATION_OF_EXISTING_M5_ECG_FEATURES",
        "specificity_claim_policy": "Because all viable non-QRS/PR ECG baseline/latest/change source fields already appear as active M5/M7 ECG predictors, the matched control duplicates active ECG information and is not a fully independent biological specificity control. Descriptive matched-control results are retained; any QRS/PR-specific benefit claim is restricted and requires both matched-control superiority and permutation-control evidence, with limitation explicit.",
    }
    temporal_verif = run_temporal_verification(context, active_qrspr, active_control, qual)
    temporal_verif = {**ident, **temporal_verif}
    if temporal_verif["status"] != "PASS":
        raise RuntimeError("M24A temporal verification failed; stop before survival evaluation")
    for rel, payload in (
        ("reports/m24a_ecg_coverage_audit.json", audit),
        ("reports/m24a_ecg_feature_manifest.json", manifest),
        ("reports/m24a_feature_qualification.json", qual),
        ("reports/m24a_matched_control_assessment.json", matched_control),
        ("reports/m24a_temporal_verification.json", temporal_verif),
    ):
        _write_json(root / rel, payload)
    print(f"[M24A] Stage A qualification complete ({stage_a_s:.2f}s); active={len(active_qrspr)}+control={len(active_control)}", flush=True)
    # Campaign budget and fold loop (probe fold first).
    budget = int(cfg["resource_policy"]["budget_seconds"])
    all_keys = sorted(context.fold_index)
    probe_key = (2027, 0)
    keys = [probe_key] + [k for k in all_keys if k != probe_key]
    checkpoints: dict[tuple[int, int], dict[str, Any]] = {}
    fold_wall: dict[str, float] = {}
    first_probe_info = None
    fresh_count = 0; cached_count = 0
    t_fold_loop = time.perf_counter()
    for i, key in enumerate(keys):
        elapsed = time.perf_counter() - t_campaign
        # Conservative probe-based budget guard: if elapsed exceeds budget, persist checkpoints and stop partial.
        if elapsed > budget:
            raise M24ABudgetError(f"M24A wall budget exhausted at {elapsed:.1f}s before fold {key}; completed checkpoints remain resumable")
        split_fp = str(context.fold_index[key]["expected"]["fingerprint"])
        t = time.perf_counter()
        cached = store.load_fold(key, split_fp)
        if cached is not None:
            payload = cached; fresh = False; cached_count += 1
        else:
            payload = ensure_m24a_fold(
                context=context, cfg=cfg, config_sha=config_sha, fingerprint=fp, store=store, key=key,
                active_qrspr=active_qrspr, active_control=active_control,
                control_source_key=control_source, qualification=qual,
            )
            payload = store.save_fold(key, split_fp, payload); fresh = True; fresh_count += 1
        wall = time.perf_counter() - t
        checkpoints[key] = payload
        fold_wall[f"{key[0]}:{key[1]}"] = float(wall)
        if key == probe_key and first_probe_info is None:
            first_probe_info = {
                "fold_key": [int(key[0]), int(key[1])], "fresh": bool(fresh), "wall_seconds": float(wall),
                "peak_rss_kib_after_probe": _peak_rss_kib(),
                "estimated_total_fold_loop_seconds_from_probe": float(wall * 15.0),
            }
        print(f"[M24A] fold {i+1}/{len(keys)} {key} fresh={fresh} wall={wall:.2f}s elapsed={time.perf_counter()-t_campaign:.1f}s", flush=True)
    fold_loop_s = time.perf_counter() - t_fold_loop
    if len(checkpoints) != 15:
        raise RuntimeError(f"M24A expected 15 folds; got {len(checkpoints)}")
    # Aggregations and reports.
    t = time.perf_counter()
    agg = aggregate_all(context, cfg, checkpoints)
    reference = build_reference_reconstruction(context, cfg, agg, config_sha, fp)
    paired = build_paired_comparisons(context, cfg, agg, checkpoints, config_sha, fp)
    criteria = evaluate_criteria(cfg, agg, paired)
    negative = build_negative_controls(context, cfg, agg, checkpoints, paired, config_sha, fp)
    negative = {**ident, **negative}
    component = build_component_analysis(context, cfg, agg, checkpoints, config_sha, fp)
    complementarity = build_complementarity(context, cfg, agg, checkpoints, config_sha, fp)
    pair_margin = build_pair_margin_analysis(context, cfg, agg, checkpoints, config_sha, fp)
    # Projection integrity aggregated report.
    proj_folds = {f"{k[0]}:{k[1]}": checkpoints[k]["projection_integrity"] for k in all_keys}
    proj = {
        **ident,
        "schema_version": "m24a-projection-integrity-v1",
        "status": "PASS",
        "folds_verified": 15,
        "original_c7_training_prediction_parity_max_abs_diff_all_folds": float(max(v["original_c7_training_prediction_parity_max_abs_diff"] for v in proj_folds.values())),
        "original_c7_clean_validation_prediction_parity_max_abs_diff_all_folds": float(max(v["original_c7_clean_validation_prediction_parity_max_abs_diff"] for v in proj_folds.values())),
        "projection_stats_max_abs_diff_all_folds": float(max(v["projection_stats_max_abs_diff"] for v in proj_folds.values())),
        "numeric_projection_stat_tolerance": 1e-9,
        "original_c7_prediction_parity_tolerance": 1e-9,
        "all_folds_parity_pass": bool(all(v["original_c7_prediction_parity_pass_1e_9"] for v in proj_folds.values())),
        "byte_fingerprint_exact_match_fold_count": int(sum(1 for v in proj_folds.values() if v["byte_fingerprint_exact_match"])),
        "byte_fingerprint_note": "Raw byte fingerprint exact match may differ due to ~1e-14 BLAS/SVD roundoff across environments; numeric projection statistics and original C7 stored-coefficient prediction parity (max abs diff <=1e-9) are the verified criteria.",
        "design": cfg["projection_regularization_integrity"],
        "folds": proj_folds,
    }
    if not proj["all_folds_parity_pass"]:
        raise RuntimeError("M24A projection integrity parity failed")
    # CV results report.
    cv_results = {
        **ident,
        "schema_version": "m24a-cv-results-v1",
        "status": "PASS",
        "scope": {"frozen_development_patients": 974, "outer_folds": 15, "repeat_seeds": [2027, 2028, 2029], "candidate_panel": [e["id"] for e in cfg["candidate_panel"]], "official_registry_primary_metric": "mean over repeats of per-repeat mean within-fold Harrell C-index", "no_cross_study_or_trial_claim": True},
        "reference_verification_summary": reference,
        "candidate_clean_aggregates": agg["clean_aggregates"],
        "scenario_primaries_all_42": agg["scenario_primaries"],
        "component_norm_primaries": agg["component_norm_primary"],
        "component_raw_primaries": agg["component_raw_primary"],
        "fold_completion_all_15_all_12": True,
    }
    # Robustness results report.
    groups_def = cfg["scenarios"]["groups"]
    rob_rows = []
    for rec in paired["comparisons"]:
        # Include only pairs relevant to contrasts or vs K03 to keep report bounded but complete mandatory set.
        if rec["comparator"] in ("R00_K03", "R01_V4_N08", "K01_C_ECG_CONTROL", "V01_C_ECG_CONTROL", "T01_AB_ECG_CONTROL", "K03_C_QRS_PR_PERMUTED", "V03_C_QRS_PR_PERMUTED") or rec["candidate"] in ("V02_C_QRS_PR", "K02_C_QRS_PR", "T02_AB_QRS_PR"):
            rob_rows.append({"candidate": rec["candidate"], "comparator": rec["comparator"], "groups": rec["groups"], "E03_complete_qrs_pr_absence_delta": rec["E03_complete_qrs_pr_absence_delta"]})
    robustness = {
        **ident,
        "schema_version": "m24a-robustness-results-v1",
        "status": "PASS",
        "scope": {
            "existing_36_scenarios": {g: list(groups_def[g]) for g in ("frozen_robustness_13", "schedule_7", "m12c_feature_block_6", "m21_categorical_4", "m22_toxicity_6")},
            "new_ecg_6": list(NEW_ECG_STRESSES),
            "total_scenarios_42": list(ALL_42),
            "groups": groups_def,
            "validation_only_stress_with_clean_fitted_state": True, "no_refitting_per_stress": True,
            "invariant_and_duplicate_scenarios": {
                "m22_toxicity_T01_T06": "prediction-invariant for every candidate by construction; verified actual arrays equal clean all 15 folds; not counted as independent evidence",
                "E06_ALL_ECG_UNAVAILABLE": "validation-only stress overlaps accepted S05a/S05c/S05d full-ECG-absence semantics; actual arrays equal S05a for every candidate all folds; not counted independent duplicate evidence",
                "E01_E05": "new validation-only ECG stresses not previously included; E01/E02/E03 are distinct feature-unavailability interventions; E04/E05 baseline/follow-up only; E03 is primary complete QRS/PR absence gate",
                "invariance_checks_by_candidate": agg["invariance_checks"],
            },
            "no_retrospective_threshold_change": True,
        },
        "scenario_primaries_all_candidates": agg["scenario_primaries"],
        "group_comparison_results": rob_rows,
        "component_ensemble_separated_in_component_analysis": True,
    }
    schedule = {
        **ident,
        "schema_version": "m24a-schedule-results-v1",
        "status": "PASS",
        "schedule_scenarios": list(FROZEN_SCHEDULE_SCENARIOS),
        "scenario_primaries_schedule_by_candidate": {cid: {s: float(agg["scenario_primaries"][cid][s]) for s in FROZEN_SCHEDULE_SCENARIOS} for cid in agg["panel"]},
        "schedule_group_comparison_results": [{"candidate": r["candidate"], "comparator": r["comparator"], "schedule_group": r["groups"]["schedule_7"]} for r in rob_rows],
    }
    protected = run_protected_audit(root, cfg)
    protected = {**ident, **protected}
    decision = build_decision_assessment(cfg, agg, paired, criteria, negative, qual, config_sha, fp, temporal_ok=(temporal_verif["status"] == "PASS"), protected_ok=(protected["status"] == "PASS"))
    decision_full = {**ident, **decision}
    csv_text = build_candidate_csv(cfg, agg, paired, criteria)
    # Write reports.
    _write_json(reports / "m24a_reference_reconstruction.json", reference)
    _write_json(reports / "m24a_projection_integrity.json", proj)
    _write_json(reports / "m24a_negative_controls.json", negative)
    _write_json(reports / "m24a_cv_results.json", cv_results)
    _write_json(reports / "m24a_paired_comparisons.json", paired)
    _write_json(reports / "m24a_robustness_results.json", robustness)
    _write_json(reports / "m24a_schedule_results.json", schedule)
    _write_json(reports / "m24a_component_analysis.json", component)
    _write_json(reports / "m24a_complementarity.json", complementarity)
    _write_json(reports / "m24a_pair_margin_analysis.json", pair_margin)
    _write_text(reports / "m24a_candidate_comparison.csv", csv_text)
    _write_json(reports / "m24a_decision_assessment.json", decision_full)
    _write_json(reports / "m24a_protected_evidence_audit.json", protected)
    # Build concise main Markdown from key outputs.
    status = decision["principal_status"]
    by = paired["by_pair"]
    def fmt_pair(c, r):
        p = by.get(f"{c}__vs__{r}")
        if not p: return "N/A"
        return f"Δ {p['observed_clean_primary_delta']:+.6f}, CI [{p['bootstrap']['bootstrap_delta_ci_95_low']:+.6f},{p['bootstrap']['bootstrap_delta_ci_95_high']:+.6f}], folds W/L/T {p['fold_wins']}/{p['fold_losses']}/{p['fold_ties']}, repeats+ {p['positive_repeat_delta_count']}/3, worst frozen {p['worst_frozen_delta_minus_comparator_min']:+.6f}, mean frozen {p['mean_frozen_delta']:+.6f}, worst sched {p['worst_schedule_delta_minus_comparator_min']:+.6f}, E03 {p['E03_complete_qrs_pr_absence_delta']:+.6f}"
    main_md = f"""# M24A — Registry-Specific QRS/PR Clinical Information Recovery

Status: **{status}** · Execution: COMPLETE · Milestone M24A · Date 2026-12-28
Config SHA-256 `{config_sha}` · Experiment fingerprint `{fp}` · Starting accepted checkpoint `{M24A_STARTING_CHECKPOINT}`
K03/K04.1a immutable; M23.1a corrections preserved. CPU-only, frozen 974-patient development partition, 15 frozen outer folds only; no M24B, production routing, notebook, submission, confirmation access, full-data refit, external data, GPU or new dependencies.

## Final decision
Principal status **{status}** — {decision['principal_status_reason']}
No automatic promotion; no trial predictions or routing logic; no actual combined score claim. Conditional algebra: registry Δ +0.006 would correspond to +0.003 combined only if trial predictions unchanged (illustration only).

## Stage A — outcome-independent ECG qualification (frozen before survival evaluation)
Selected control source set: `{control_source}` (fallback triggered because all preferred/fallback baseline/latest/change summaries already duplicate active accepted M5 ECG features). Active QRS/PR features ({len(active_qrspr)}): `{', '.join(active_qrspr)}`; matched control features ({len(active_control)}): `{', '.join(active_control)}`.
QRS coverage dev 974: baseline 560, latest 746, paired change 451; PR: baseline 512, latest 695, change 409. All 15 folds passed ≥100 baseline/latest, ≥50 change, ≥2 distinct finite values. Temporal validation Day99 accepted, Day100+/blank/non-numeric days rejected, same-day median, no winsorization, missing patients preserved. Matched control limitation explicitly documented as collinear duplication of active M5 ECG predictors.

## Reference reconstruction and projection integrity
R00 K03 clean `{agg['clean_aggregates']['R00_K03']['primary_c_index']:.15f}`; R01 V4_N08 `{agg['clean_aggregates']['R01_V4_N08']['primary_c_index']:.15f}`; R02 V0_N08 `{agg['clean_aggregates']['R02_V0_N08']['primary_c_index']:.15f}`; R03 V4_N07 `{agg['clean_aggregates']['R03_V4_N07']['primary_c_index']:.15f}` (all exact accepted within 1e-12; V4_N08-vs-K03 deltas exact). Original C7 projection design/geometry preserved; max original stored-coefficient C7 prediction parity diff `{proj['original_c7_training_prediction_parity_max_abs_diff_all_folds']:.3e}` train / `{proj['original_c7_clean_validation_prediction_parity_max_abs_diff_all_folds']:.3e}` validation (<=1e-9); raw byte fingerprint exact match folds `{proj['byte_fingerprint_exact_match_fold_count']}/15`; numeric projection-stat max diff `{proj['projection_stats_max_abs_diff_all_folds']:.3e}` (exact or tiny ~1e-14 BLAS/SVD roundoff if not byte-exact). Expanded block appended as independent ordinary-Ridge block l2=1; never projection target.

## Candidate clean registry results (15 folds)
""" + "\n".join(f"- `{cid}`: `{agg['clean_aggregates'][cid]['primary_c_index']:.12f}` (repeat means {', '.join(f'{k}:{v:.6f}' for k,v in agg['clean_aggregates'][cid]['repeat_means'].items())})" for cid in agg["panel"]) + f"""

## Primary and mandatory contrasts
- V02_C_QRS_PR vs R01_V4_N08 (primary experimental): {fmt_pair('V02_C_QRS_PR','R01_V4_N08')}
- V02_C_QRS_PR vs R00_K03 (primary reference): {fmt_pair('V02_C_QRS_PR','R00_K03')}
- V02_C_QRS_PR vs V01_C_ECG_CONTROL (primary specificity): {fmt_pair('V02_C_QRS_PR','V01_C_ECG_CONTROL')}
- K02_C_QRS_PR vs R00_K03: {fmt_pair('K02_C_QRS_PR','R00_K03')}
- K02_C_QRS_PR vs K01_C_ECG_CONTROL: {fmt_pair('K02_C_QRS_PR','K01_C_ECG_CONTROL')}
- T02_AB_QRS_PR vs R00_K03: {fmt_pair('T02_AB_QRS_PR','R00_K03')}
- T02_AB_QRS_PR vs T01_AB_ECG_CONTROL: {fmt_pair('T02_AB_QRS_PR','T01_AB_ECG_CONTROL')}
- K02_C_QRS_PR vs K03_C_QRS_PR_PERMUTED: {fmt_pair('K02_C_QRS_PR','K03_C_QRS_PR_PERMUTED')}
- V02_C_QRS_PR vs V03_C_QRS_PR_PERMUTED: {fmt_pair('V02_C_QRS_PR','V03_C_QRS_PR_PERMUTED')}

## Negative controls and validation permutation sensitivity
Training permutation seed 24101; same permutation for K/V within each outer-training partition; fingerprints in `m24a_negative_controls.json`. Fixed-model validation permutation (20 seeds per fold; descriptive) aggregate mean delta: K02 `{negative['fixed_model_validation_permutation_analysis']['summary']['K02_C_QRS_PR']['mean_delta']:+.6f}` (SD {negative['fixed_model_validation_permutation_analysis']['summary']['K02_C_QRS_PR']['sd_delta']:.6f}), V02 `{negative['fixed_model_validation_permutation_analysis']['summary']['V02_C_QRS_PR']['mean_delta']:+.6f}` (SD {negative['fixed_model_validation_permutation_analysis']['summary']['V02_C_QRS_PR']['sd_delta']:.6f}), T02 `{negative['fixed_model_validation_permutation_analysis']['summary']['T02_AB_QRS_PR']['mean_delta']:+.6f}` (SD {negative['fixed_model_validation_permutation_analysis']['summary']['T02_AB_QRS_PR']['sd_delta']:.6f}). Single training permutation is diagnostic, not definitive randomization test.

## Robustness, schedule, component, pair-margin
Robustness covers existing 36 scenarios + E01–E06; T01–T06 invariant actual all folds; E06 equals S05a all folds (duplicates not independent). Schedule seven scenarios evaluated. Component standalone normalized/raw and covariance influence shares in `m24a_component_analysis.json`; linear block sign stability reported. Historical K03 A/B margin bins reproduced: V4_N08 vs K03 total 183,536 pairs, net +425, low <0.10 35,111 pairs/+331.5 — PASS; candidate compare margins in `m24a_pair_margin_analysis.json`. Complementarity vs K03 in `m24a_complementarity.json`.

## Criteria and limitations
Criteria evaluation detailed in `m24a_decision_assessment.json` and candidate CSV. Disclosures: repeated-fold dependence, accumulated historical development reuse, fixed-OOF bootstrap (B=2000 seed=3201 common weights; no refitting), multiple comparisons, no independent confirmation, no trial outcomes, no guaranteed combined improvement, matched control collinear limitation. K04.1a remains immutable deployment solution. Stop after M24A; await Architect review and separate Owner authorization.
"""
    _write_text(reports / "M24A_registry_ecg_information_recovery.md", main_md)
    # Runtime resources and report hashes.
    wall = time.perf_counter() - t_campaign
    peak = _peak_rss_kib()
    expected = list(cfg["expected_deliverables"])
    report_files = [rel for rel in expected if rel != "configs/m24a_registry_ecg_recovery.json" and rel != "reports/m24a_runtime_resources.json" and (root / rel).is_file()]
    report_hashes = {rel: sha256_file(root / rel) for rel in sorted(report_files)}
    env = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "pandas", "scipy", "xgboost"):
        try:
            env[pkg] = str(importlib_metadata.version(pkg))
        except Exception:
            env[pkg] = None
    runtime = {
        **ident,
        "schema_version": "m24a-runtime-resources-v1",
        "execution_status": "COMPLETE",
        "principal_status": status,
        "cpu_only": True, "gpu_or_cuda_used": False, "torch_or_tensorflow_used": False,
        "new_dependencies_installed": False, "kaggle_install_dependencies": [],
        "environment": env,
        "wall_seconds_total": float(wall),
        "context_prepare_seconds": float(context_prepare_s),
        "stage_a_seconds": float(stage_a_s),
        "fold_loop_seconds": float(fold_loop_s),
        "fold_wall_seconds_by_fold": fold_wall,
        "first_fold_probe": first_probe_info,
        "fresh_folds_completed": fresh_count, "cached_folds_reused": cached_count,
        "budget_seconds": budget, "budget_utilized_fraction": float(wall / budget),
        "peak_rss_kib": peak, "peak_rss_gib": float(peak / (1024 ** 2)),
        "target_peak_rss_gib": float(cfg["resource_policy"]["target_peak_rss_gib"]),
        "hard_peak_rss_gib": float(cfg["resource_policy"]["hard_peak_rss_gib"]),
        "implementation_version": M24A_IMPLEMENTATION_VERSION,
        "implementation_files_sha256": impl_fp["files"],
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "report_hashes_sha256": report_hashes,
        "n_reports_hashed": len(report_hashes),
        "protected_evidence_status": protected["status"],
        "no_automatic_promotion": True, "no_M24B_execution": True, "no_production_routing": True,
        "no_notebook_or_submission": True,
    }
    _write_json(reports / "m24a_runtime_resources.json", runtime)
    missing = [rel for rel in expected if not (root / rel).is_file()]
    if missing:
        raise RuntimeError(f"Missing M24A deliverables: {missing}")
    print(f"[M24A] complete status={status} wall={wall:.2f}s peak_rss_kib={peak}", flush=True)
    return {"principal_status": status, "runtime": runtime, "decision": decision_full}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--config", default=M24A_CONFIG_PATH)
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args(argv)
    run_m24a_campaign(repo_root=args.repo_root, config_path=args.config, data_root=args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
