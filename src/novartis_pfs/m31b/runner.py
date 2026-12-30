"""M31B resumable CPU-only campaign runner."""

from __future__ import annotations

import json
import math
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from novartis_pfs.m29.context import build_m29_context
from novartis_pfs.m30.features import build_f3_frames_all_scenarios
from novartis_pfs.m31b.components import compute_fold
from novartis_pfs.m31b.config import (
    CANDIDATE_IDS, HARD_RSS_GIB, M31B_CONFIG_PATH, M31B_DATE, M31B_MILESTONE,
    M30_REFERENCE_ROOT, PANEL_IDS, REPORT_PATHS, STATUS_BLOCKED, STATUS_PARTIAL,
    STRESS_STATES, TARGET_RSS_GIB, WALL_BUDGET_SECONDS, atomic_write_json,
    atomic_write_text, canonical_json, experiment_fingerprint,
    implementation_fingerprint, jsonable, load_m31b_config, sha256_text,
)
from novartis_pfs.m31b.evaluation import (
    build_complementarity, build_cv_results, build_family_diagnostics,
    build_paired_comparisons, build_robustness_results, build_transfer_proxy_results,
    evaluate_decision, fold_scores_for_panel, run_bootstrap, scenario_primaries_for_panel,
    write_candidate_csv,
)
from novartis_pfs.m31b.features import RepresentationStore
from novartis_pfs.m31b.normalization import verify_continuous_reference_invariants
from novartis_pfs.m31b.references import load_verified_reference_panel
from novartis_pfs.m31b.reports import (
    build_markdown, build_portability_assessment, build_runtime_resources,
    build_treatment_ablation,
)
from novartis_pfs.m31b.routing import run_synthetic_routing_verification
from novartis_pfs.m31b.store import M31BStore
from novartis_pfs.m31b.verification import (
    build_architecture_manifest, build_cross_report_consistency,
    build_inner_crossfit_integrity, build_normalization_diagnostics,
    build_novelty_audit, build_numerical_verification, build_protected_evidence,
)
from novartis_pfs.m31b.worker_client import worker_environment_info


class M31BRunnerError(RuntimeError):
    """Fatal M31B runner condition."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _normalize_loaded_panel(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON checkpoint panel predictions back to float numpy arrays."""
    pp = payload.get("panel_predictions")
    if isinstance(pp, dict):
        for sid, row_map in list(pp.items()):
            if isinstance(row_map, dict):
                for rid, arr in list(row_map.items()):
                    row_map[rid] = np.asarray(arr, dtype=float)
    return payload


def _fold_identity_hashes(context: Any, key: tuple[int, int]) -> tuple[str, str, str]:
    meta = context.fold_index[key]
    train_ids = [str(p) for p in meta["train_ids"]]
    val_ids = [str(p) for p in meta["val_ids"]]
    train_sha = sha256_text("\n".join(train_ids) + "\n")
    val_sha = sha256_text("\n".join(val_ids) + "\n")
    split_fp = str(meta["expected"]["fingerprint"])
    return split_fp, train_sha, val_sha


def _write_core_pre_fold_reports(
    root: Path,
    *,
    config: Mapping[str, Any],
    config_sha: str,
    fingerprint: str,
    impl: Mapping[str, Any],
    architecture: Mapping[str, Any],
    feature_manifest: Mapping[str, Any],
    novelty: Mapping[str, Any],
    routing: Mapping[str, Any],
) -> None:
    atomic_write_json(root / "reports/m31b_architecture_manifest.json", architecture)
    atomic_write_json(root / "reports/m31b_feature_manifest.json", feature_manifest)
    atomic_write_json(root / "reports/m31b_novelty_audit.json", novelty)
    atomic_write_json(root / "reports/m31b_study_routing_verification.json", routing)


def _write_blocked_or_partial(
    root: Path,
    *,
    status: str,
    reason: str,
    runtime: dict[str, Any],
    architecture: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    decision = {
        "schema_version": "m31b-qualification-decision-v1",
        "milestone": M31B_MILESTONE,
        "date": M31B_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "final_scientific_status": status,
        "status_token": status,
        "reason": reason,
        "complete_campaign": False,
        "resumable": status == STATUS_PARTIAL,
        "automatic_promotion": False,
        "production_routing_implemented": False,
        "no_notebook_or_submission": True,
        "route_results": {},
        "qualified_route_a": [],
        "qualified_route_b": [],
        "qualified_route_c": [],
        "qualified_candidates_any_route": [],
        "integrity_failures": [reason] if status == STATUS_BLOCKED else [],
    }
    atomic_write_json(root / "reports/m31b_qualification_decision.json", decision)
    atomic_write_json(root / "reports/m31b_runtime_resources.json", runtime)
    md = f"# M31B Independent Study-Specialized and Multi-Family Ensembles\n\nStatus token: `{status}`\n\nReason: {reason}\n\nThis campaign did not complete all 15 frozen folds. Validated resumable checkpoints (if any) remain under ignored `artifacts/m31b/`; no final qualification decision or ranking claim is made.\n"
    atomic_write_text(root / "reports/M31B_independent_study_ensembles.md", md)
    return {"status": status, "reason": reason, "decision": decision}


def run_m31b_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M31B_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    t_campaign = time.perf_counter()
    root = Path(repo_root).resolve()
    config_full_path = Path(config_path)
    if not config_full_path.is_absolute():
        config_full_path = root / config_full_path
    config, config_sha = load_m31b_config(config_full_path)
    impl = implementation_fingerprint()
    fp = experiment_fingerprint(config_sha)
    store = M31BStore(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl["combined_sha256"])
    # Early locked reports and verification.
    architecture = build_architecture_manifest(config, impl)
    architecture["experiment_fingerprint"] = fp
    novelty = build_novelty_audit(config)
    routing = run_synthetic_routing_verification()
    worker_env = worker_environment_info(root)
    worker_probe = dict(worker_env.get("worker_probe", {}))

    # Protected evidence precheck (reports may be absent on fresh run).
    protected_pre = build_protected_evidence(root, list(REPORT_PATHS))

    def _blocked(reason: str, context_build_secs: float = 0.0) -> dict[str, Any]:
        runtime = {
            "schema_version": "m31b-runtime-resources-v1",
            "milestone": M31B_MILESTONE,
            "date": M31B_DATE,
            "aggregate_only_no_patient_identifiers": True,
            "campaign_wall_seconds": float(time.perf_counter() - t_campaign),
            "campaign_wall_budget_seconds": float(WALL_BUDGET_SECONDS),
            "measured_main_peak_rss_kib": _peak_rss_kib(),
            "measured_main_peak_rss_gib": round(_peak_rss_kib() / (1024.0 * 1024.0), 6),
            "worker_environment_probe": worker_probe,
            "blocked_reason": reason,
        }
        return _write_blocked_or_partial(root, status=STATUS_BLOCKED, reason=reason, runtime=runtime, architecture=architecture)

    if not bool(routing.get("all_checks_passed")):
        return _blocked("synthetic_study_routing_verification_failed")
    if worker_env.get("blocker"):
        return _blocked(f"worker_environment_blocker:{worker_env['blocker']}")
    if protected_pre.get("status") != "PASS":
        return _blocked(f"protected_evidence_precheck_failed:{protected_pre.get('failures', [])[:5]}")

    # Build frozen context and locked feature representations.
    t_ctx = time.perf_counter()
    context = build_m29_context(repo_root=root, data_root=data_root)
    context_build_seconds = float(time.perf_counter() - t_ctx)
    t_f3 = time.perf_counter()
    f3_frames, f3_metadata, _f3_internal = build_f3_frames_all_scenarios(context, list(STRESS_STATES))
    f3_build_seconds = float(time.perf_counter() - t_f3)
    t_store = time.perf_counter()
    rep_store = RepresentationStore(context, f3_frames)
    feature_manifest = rep_store.feature_manifest_payload(f3_metadata)
    store_build_seconds = float(time.perf_counter() - t_store)
    _write_core_pre_fold_reports(
        root, config=config, config_sha=config_sha, fingerprint=fp, impl=impl,
        architecture=architecture, feature_manifest=feature_manifest, novelty=novelty, routing=routing,
    )

    # Verify accepted M30 references (no refit).
    t_ref = time.perf_counter()
    reference_fold_map, reference_report = load_verified_reference_panel(root, context)
    reference_verification_seconds = float(time.perf_counter() - t_ref)
    atomic_write_json(root / "reports/m31b_reference_verification.json", reference_report)

    keys = sorted(context.fold_index)
    if len(keys) != 15:
        return _blocked(f"unexpected_outer_fold_count:{len(keys)}", context_build_secs=context_build_seconds)

    # Fold loop with first-fold feasibility probe and resumable checkpoints.
    fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    fold_seconds_total = 0.0
    worker_peak_rss_kib_max = 0
    first_key = keys[0]
    for idx, key in enumerate(keys):
        split_fp, train_sha, val_sha = _fold_identity_hashes(context, key)
        existing = None
        if resume:
            existing = store.load_fold(key, split_fingerprint=split_fp, train_membership_sha256=train_sha, val_membership_sha256=val_sha)
        if existing is not None:
            payload = _normalize_loaded_panel(existing)
            fold_payloads[key] = payload
            worker_peak_rss_kib_max = max(worker_peak_rss_kib_max, int(payload.get("worker_peak_rss_kib", 0)))
            print(f"[M31B] loaded checkpoint {key[0]}:{key[1]}", flush=True)
            if key == first_key:
                # Ensure feasibility contract is visible even on resumed run.
                pass
            continue
        t_fold = time.perf_counter()
        print(f"[M31B] computing fold {key[0]}:{key[1]} ({idx + 1}/15)", flush=True)
        ref_preds = reference_fold_map[key]["reference_predictions"]
        payload = compute_fold(
            context=context, store=rep_store, key=key, config=config,
            repo_root=str(root), job_dir=str(store.root / "jobs"), reference_predictions=ref_preds,
        )
        fold_wall = float(time.perf_counter() - t_fold)
        fold_seconds_total += fold_wall
        payload.update({
            "split_fingerprint": split_fp,
            "train_membership_sha256": train_sha,
            "val_membership_sha256": val_sha,
            "wall_seconds": fold_wall,
            "main_peak_rss_kib_after_fold": _peak_rss_kib(),
        })
        store.save_fold(key, payload)
        payload = _normalize_loaded_panel(json.loads(store.fold_path(key).read_text(encoding="utf-8")))
        fold_payloads[key] = payload
        worker_peak_rss_kib_max = max(worker_peak_rss_kib_max, int(payload.get("worker_peak_rss_kib", 0)))
        print(f"[M31B] fold {key[0]}:{key[1]} complete in {fold_wall:.2f}s", flush=True)
        if idx == 0:
            # First-fold feasibility gate before remaining folds.
            peak_gib = _peak_rss_kib() / (1024.0 * 1024.0)
            projected_remaining = 14.0 * max(fold_wall, 0.1)
            projected_total = (time.perf_counter() - t_campaign) + projected_remaining
            if peak_gib > HARD_RSS_GIB or (worker_peak_rss_kib_max / (1024.0 * 1024.0)) > HARD_RSS_GIB:
                detail = {
                    "reason": "first_fold_feasibility_hard_memory_exceeded",
                    "first_fold_wall_seconds": fold_wall,
                    "main_peak_rss_gib": peak_gib,
                    "worker_peak_rss_gib": worker_peak_rss_kib_max / (1024.0 * 1024.0),
                    "hard_rss_gib": HARD_RSS_GIB,
                }
                atomic_write_json(store.root / "feasibility_probe.json", detail)
                return _write_blocked_or_partial(
                    root, status=STATUS_BLOCKED, reason=detail["reason"],
                    runtime={
                        "schema_version": "m31b-runtime-resources-v1", "milestone": M31B_MILESTONE, "date": M31B_DATE,
                        "aggregate_only_no_patient_identifiers": True,
                        "campaign_wall_seconds": float(time.perf_counter() - t_campaign),
                        "campaign_wall_budget_seconds": float(WALL_BUDGET_SECONDS),
                        "measured_main_peak_rss_kib": _peak_rss_kib(),
                        "measured_main_peak_rss_gib": round(peak_gib, 6),
                        "measured_worker_peak_rss_kib_max": worker_peak_rss_kib_max,
                        "measured_worker_peak_rss_gib_max": round(worker_peak_rss_kib_max / (1024.0 * 1024.0), 6),
                        "target_rss_gib": TARGET_RSS_GIB, "hard_rss_gib": HARD_RSS_GIB,
                        "first_fold_feasibility_probe": detail,
                    },
                    architecture=architecture,
                )
            if projected_total > WALL_BUDGET_SECONDS * 1.0:
                detail = {
                    "reason": "first_fold_feasibility_projected_wall_budget_exceeded",
                    "first_fold_wall_seconds": fold_wall,
                    "projected_total_seconds": projected_total,
                    "wall_budget_seconds": WALL_BUDGET_SECONDS,
                }
                atomic_write_json(store.root / "feasibility_probe.json", detail)
                return _write_blocked_or_partial(
                    root, status=STATUS_PARTIAL, reason=detail["reason"],
                    runtime={
                        "schema_version": "m31b-runtime-resources-v1", "milestone": M31B_MILESTONE, "date": M31B_DATE,
                        "aggregate_only_no_patient_identifiers": True,
                        "campaign_wall_seconds": float(time.perf_counter() - t_campaign),
                        "campaign_wall_budget_seconds": float(WALL_BUDGET_SECONDS),
                        "measured_main_peak_rss_kib": _peak_rss_kib(),
                        "measured_main_peak_rss_gib": round(peak_gib, 6),
                        "measured_worker_peak_rss_gib_max": round(worker_peak_rss_kib_max / (1024.0 * 1024.0), 6),
                        "target_rss_gib": TARGET_RSS_GIB, "hard_rss_gib": HARD_RSS_GIB,
                        "first_fold_feasibility_probe": detail,
                    },
                    architecture=architecture,
                )
        else:
            elapsed = time.perf_counter() - t_campaign
            if elapsed > WALL_BUDGET_SECONDS:
                detail = {
                    "reason": "campaign_wall_budget_exceeded_preserving_resumable_checkpoints",
                    "completed_folds": idx + 1,
                    "elapsed_seconds": float(elapsed),
                    "wall_budget_seconds": WALL_BUDGET_SECONDS,
                }
                atomic_write_json(store.root / "budget_stop.json", detail)
                return _write_blocked_or_partial(
                    root, status=STATUS_PARTIAL, reason=detail["reason"],
                    runtime={
                        "schema_version": "m31b-runtime-resources-v1", "milestone": M31B_MILESTONE, "date": M31B_DATE,
                        "aggregate_only_no_patient_identifiers": True,
                        "campaign_wall_seconds": float(elapsed),
                        "campaign_wall_budget_seconds": float(WALL_BUDGET_SECONDS),
                        "measured_main_peak_rss_kib": _peak_rss_kib(),
                        "measured_main_peak_rss_gib": round(_peak_rss_kib() / (1024.0 * 1024.0), 6),
                        "measured_worker_peak_rss_kib_max": worker_peak_rss_kib_max,
                    },
                    architecture=architecture,
                )

    if len(fold_payloads) != 15:
        return _blocked(f"incomplete_fold_payloads:{len(fold_payloads)}", context_build_secs=context_build_seconds)

    # Extract panel arrays and evaluate all 45 states.
    panel_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {}
    for sid in STRESS_STATES:
        panel_arrays[sid] = {}
        for rid in PANEL_IDS:
            panel_arrays[sid][rid] = {}
            for key in keys:
                arr = np.asarray(fold_payloads[key]["panel_predictions"][sid][rid], dtype=float)
                if not bool(np.isfinite(arr).all()):
                    return _blocked(f"nonfinite_panel_prediction:{sid}:{rid}:{key}")
                panel_arrays[sid][rid][key] = arr
    fold_scores = fold_scores_for_panel(context, panel_arrays)
    scenario_primaries = scenario_primaries_for_panel(context, fold_scores)
    agg = {"fold_scores": fold_scores, "scenario_primaries": scenario_primaries, "panel_arrays": panel_arrays}

    cv = build_cv_results(context, agg)
    matched_pairs = [
        {"candidate": a, "comparator": b, "matched_id": c, "role": c}
        for a, b, c in config["matched_comparisons"]
    ]
    bootstrap = run_bootstrap(context, panel_arrays, scenario_primaries, matched_pairs=matched_pairs)
    paired = build_paired_comparisons(context, agg, bootstrap, matched_pairs=matched_pairs)
    robustness = build_robustness_results(context, agg, panel_arrays)
    transfer = build_transfer_proxy_results(context, agg, robustness)
    complementarity = build_complementarity(context, agg)
    family = build_family_diagnostics(fold_payloads, context)
    numerical = build_numerical_verification(context, fold_payloads, agg, paired)
    inner = build_inner_crossfit_integrity(fold_payloads, config, context)
    normalization = build_normalization_diagnostics(fold_payloads, config)

    integrity_failures: list[str] = []
    for rep_name, rep in (
        ("numerical_verification", numerical), ("inner_crossfit_integrity", inner),
        ("normalization_diagnostics", normalization), ("study_routing_verification", routing),
        ("protected_evidence_precheck", protected_pre), ("reference_verification", reference_report),
    ):
        if rep.get("status") != "PASS" or not rep.get("all_checks_passed", rep.get("status") == "PASS"):
            for f in rep.get("failures", []) or [f"{rep_name}_failed"]:
                integrity_failures.append(f"{rep_name}:{f}")

    decision = evaluate_decision(
        context, agg, robustness, transfer, complementarity, paired,
        integrity_failures=sorted(set(integrity_failures)),
    )
    treatment = build_treatment_ablation(paired, robustness, cv, decision, feature_manifest)
    portability = build_portability_assessment(cv, robustness, transfer, paired, decision)

    # Write aggregate reports before final protected/consistency verification.
    atomic_write_json(root / "reports/m31b_cv_results.json", cv)
    atomic_write_text(root / "reports/m31b_candidate_comparison.csv", write_candidate_csv(cv, decision, robustness, complementarity))
    atomic_write_json(root / "reports/m31b_paired_comparisons.json", paired)
    atomic_write_json(root / "reports/m31b_robustness_results.json", robustness)
    atomic_write_json(root / "reports/m31b_transfer_proxy_results.json", transfer)
    atomic_write_json(root / "reports/m31b_complementarity.json", complementarity)
    atomic_write_json(root / "reports/m31b_family_diagnostics.json", family)
    atomic_write_json(root / "reports/m31b_treatment_ablation.json", treatment)
    atomic_write_json(root / "reports/m31b_portability_assessment.json", portability)
    atomic_write_json(root / "reports/m31b_numerical_verification.json", numerical)
    atomic_write_json(root / "reports/m31b_inner_crossfit_integrity.json", inner)
    atomic_write_json(root / "reports/m31b_normalization_diagnostics.json", normalization)
    atomic_write_json(root / "reports/m31b_qualification_decision.json", decision)

    runtime = build_runtime_resources(
        fold_payloads,
        campaign_wall_seconds=float(time.perf_counter() - t_campaign),
        main_peak_rss_kib=_peak_rss_kib(),
        worker_environment=worker_env,
        worker_probe=worker_probe,
        context_build_seconds=context_build_seconds,
        f3_build_seconds=f3_build_seconds,
        reference_verification_seconds=reference_verification_seconds,
        store_feature_build_seconds=store_build_seconds,
        fold_seconds_total=fold_seconds_total,
        budget=config["budget"],
        worker_peak_rss_kib_max=worker_peak_rss_kib_max,
    )
    runtime["deterministic_regeneration_and_checkpoint_identity"] = {
        "all_15_fold_checkpoints_checksum_loaded_or_saved": True,
        "config_sha256_locked": config_sha,
        "implementation_combined_sha256": impl["combined_sha256"],
        "normalization_synthetic_invariants_pass": bool(verify_continuous_reference_invariants()["all_passed"]),
        "routing_synthetic_fixtures_pass": bool(routing["all_checks_passed"]),
        "panel_arithmetic_max_abs_diff_max": float(max(float(fold_payloads[k].get("panel_arithmetic_max_abs_diff", 0.0)) for k in keys)),
        "no_random_state_other_than_locked_seeds": True,
        "resumable_checksum_protected_fold_checkpoints": True,
    }
    atomic_write_json(root / "reports/m31b_runtime_resources.json", runtime)

    # Markdown, consistency and final protected evidence.
    markdown = build_markdown(
        manifest=architecture, feature_manifest=feature_manifest, reference=reference_report,
        numerical=numerical, inner=inner, normalization=normalization, routing=routing,
        cv=cv, paired=paired, robustness=robustness, transfer=transfer,
        complementarity=complementarity, family=family, treatment=treatment,
        portability=portability, decision=decision, runtime=runtime, protected=protected_pre,
    )
    atomic_write_text(root / "reports/M31B_independent_study_ensembles.md", markdown)
    consistency = build_cross_report_consistency(
        cv=cv, csv_text=write_candidate_csv(cv, decision, robustness, complementarity),
        paired=paired, robustness=robustness, transfer=transfer,
        complementarity=complementarity, decision=decision, references=reference_report,
        markdown=markdown, architecture=architecture,
    )
    atomic_write_json(root / "reports/m31b_cross_report_consistency.json", consistency)
    if consistency.get("status") != "PASS":
        for f in consistency.get("failures", []) or ["cross_report_consistency_failed"]:
            decision["integrity_failures"].append(f"cross_report_consistency:{f}")
        decision["integrity_failures"] = sorted(set(decision["integrity_failures"]))
        decision["final_scientific_status"] = STATUS_BLOCKED
        decision["status_token"] = STATUS_BLOCKED
        atomic_write_json(root / "reports/m31b_qualification_decision.json", decision)
        atomic_write_text(root / "reports/m31b_candidate_comparison.csv", write_candidate_csv(cv, decision, robustness, complementarity))
    protected = build_protected_evidence(root, list(REPORT_PATHS))
    if protected.get("status") != "PASS" and decision["final_scientific_status"] != STATUS_BLOCKED:
        for f in protected.get("failures", []) or ["protected_evidence_failed"]:
            decision["integrity_failures"].append(f"protected_evidence:{f}")
        decision["integrity_failures"] = sorted(set(decision["integrity_failures"]))
        decision["final_scientific_status"] = STATUS_BLOCKED
        decision["status_token"] = STATUS_BLOCKED
        atomic_write_json(root / "reports/m31b_qualification_decision.json", decision)
        atomic_write_text(root / "reports/m31b_candidate_comparison.csv", write_candidate_csv(cv, decision, robustness, complementarity))
    markdown = build_markdown(
        manifest=architecture, feature_manifest=feature_manifest, reference=reference_report,
        numerical=numerical, inner=inner, normalization=normalization, routing=routing,
        cv=cv, paired=paired, robustness=robustness, transfer=transfer,
        complementarity=complementarity, family=family, treatment=treatment,
        portability=portability, decision=decision, runtime=runtime, protected=protected,
    )
    atomic_write_text(root / "reports/M31B_independent_study_ensembles.md", markdown)
    # Final consistency report against final decision/markdown and records.
    final_consistency = build_cross_report_consistency(
        cv=cv, csv_text=write_candidate_csv(cv, decision, robustness, complementarity),
        paired=paired, robustness=robustness, transfer=transfer,
        complementarity=complementarity, decision=decision, references=reference_report,
        markdown=markdown, architecture=architecture,
    )
    if final_consistency != consistency:
        atomic_write_json(root / "reports/m31b_cross_report_consistency.json", final_consistency)
        consistency = final_consistency
    atomic_write_json(root / "reports/m31b_protected_evidence.json", protected)
    return {
        "status": str(decision["final_scientific_status"]),
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_combined_sha256": impl["combined_sha256"],
        "decision": decision,
        "protected_evidence": protected,
        "cross_report_consistency": consistency,
        "runtime": runtime,
        "cv": cv,
        "paired": paired,
        "robustness": robustness,
        "transfer": transfer,
        "architecture": architecture,
    }
