"""M32B resumable CPU-only campaign runner."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from novartis_pfs.m29.context import build_m29_context

from .components import compute_fold
from .config import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, CANDIDATE_IDS, HARD_RSS_GIB, M32B_CONFIG_PATH,
    M32B_DATE, M32B_MILESTONE, M32B_PRIVATE_ARTIFACTS_ROOT, M32B_STARTING_CHECKPOINT,
    PANEL_IDS, RAW_COMPONENT_IDS, REPORT_PATHS, STATUS_BLOCKED, STATUS_PARTIAL,
    STRESS_STATES, TARGET_RSS_GIB, WALL_BUDGET_SECONDS, atomic_write_json, atomic_write_text,
    canonical_json, experiment_fingerprint, implementation_fingerprint, load_m32b_config,
    sha256_file, sha256_text,
)
from .evaluation import (
    build_categorical_handling_report, build_complementarity, build_cv_results,
    build_family_diagnostics, build_paired_comparisons, build_robustness_results,
    build_transfer_proxy_results, evaluate_decision, fold_scores_for_panel, run_bootstrap,
    scenario_primaries_for_panel, write_candidate_csv,
)
from .features import build_m32b_feature_store
from .references import load_verified_reference_panel
from .reports import (
    build_markdown, build_runtime_resources, identity,
)
from .store import M32BStore
from .verification import (
    build_architecture_manifest, build_catboost_objective_report,
    build_cross_report_consistency, build_inner_crossfit_integrity,
    build_kernel_objective_report, build_lightgbm_novelty_review,
    build_numerical_verification, build_owner_runtime_observation,
    build_protected_evidence,
)
from .worker_client import run_catboost_self_test, worker_environment_info


class M32BRunnerError(RuntimeError):
    """Fatal M32B runner condition."""


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _normalize_loaded(payload: dict[str, Any]) -> dict[str, Any]:
    pp = payload.get("panel_predictions")
    if isinstance(pp, dict):
        for sid, row_map in pp.items():
            if isinstance(row_map, dict):
                for rid, arr in list(row_map.items()):
                    row_map[rid] = np.asarray(arr, dtype=float)
    return payload


def _fold_identity(context: Any, key: tuple[int, int]) -> tuple[str, str, str]:
    meta = context.fold_index[key]
    train_sha = sha256_text("\n".join(str(p) for p in meta["train_ids"]) + "\n")
    val_sha = sha256_text("\n".join(str(p) for p in meta["val_ids"]) + "\n")
    return str(meta["expected"]["fingerprint"]), train_sha, val_sha


def _write_abnormal(root: Path, *, status: str, reason: str, runtime: Mapping[str, Any],
                    config_sha: str, fp: str, impl: Mapping[str, Any]) -> dict[str, Any]:
    decision = identity({
        "final_scientific_status": status, "status_token": status, "reason": reason,
        "complete_campaign": False, "resumable": status == STATUS_PARTIAL,
        "automatic_promotion": False, "production_routing_implemented": False,
        "no_notebook_or_submission": True, "route_results": {},
        "qualified_route_a": [], "qualified_route_b": [], "qualified_route_c": [],
        "qualified_candidates_any_route": [],
        "integrity_failures": [reason] if status == STATUS_BLOCKED else [],
    }, config_sha, fp, impl, "m32b-qualification-decision-v1")
    atomic_write_json(root / "reports/m32b_qualification_decision.json", decision)
    atomic_write_json(root / "reports/m32b_runtime_resources.json", runtime)
    md = f"# M32B Native CatBoost Survival Learning and Competitive Kernel Reconstruction\n\n**Status token:** `{status}`\n\n**Reason:** {reason}\n\nThis campaign did not complete all 15 frozen folds. Validated resumable checkpoints (if any) remain under ignored `artifacts/m32b/`; no final ranking or qualification claim is made.\n"
    atomic_write_text(root / "reports/M32B_catboost_kernel_competitive.md", md)
    return {"status": status, "reason": reason, "decision": decision}


def _with_identity(payload: Mapping[str, Any], config_sha: str, fp: str, impl: Mapping[str, Any]) -> dict[str, Any]:
    schema = str(payload.get("schema_version", "m32b-report-v1"))
    body = {k: v for k, v in payload.items() if k not in (
        "schema_version", "milestone", "date", "starting_checkpoint", "config_file_sha256",
        "experiment_fingerprint", "implementation_version", "implementation_combined_sha256",
        "aggregate_only_no_patient_identifiers",
    )}
    return identity(body, config_sha, fp, impl, schema)


def run_m32b_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M32B_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    t_campaign = time.perf_counter()
    root = Path(repo_root).resolve()
    config_full = Path(config_path)
    if not config_full.is_absolute():
        config_full = root / config_full
    config, config_sha = load_m32b_config(config_full)
    impl = implementation_fingerprint()
    fp = experiment_fingerprint(config_sha)
    store = M32BStore(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl["combined_sha256"])
    budget = config["resource_limits"]

    def _runtime_partial(status: str, reason: str, fold_count: int) -> dict[str, Any]:
        return identity({
            "status": status, "reason": reason, "completed_folds": fold_count,
            "campaign_wall_seconds": float(time.perf_counter() - t_campaign),
            "campaign_wall_budget_seconds": float(WALL_BUDGET_SECONDS),
            "within_wall_budget": bool(time.perf_counter() - t_campaign <= WALL_BUDGET_SECONDS),
            "measured_main_peak_rss_kib": int(_peak_rss_kib()),
            "measured_main_peak_rss_gib": round(_peak_rss_kib() / 1048576.0, 6),
            "target_rss_gib": TARGET_RSS_GIB, "hard_rss_gib": HARD_RSS_GIB,
            "cpu_only": True, "no_gpu": True, "no_dependency_installation": True,
        }, config_sha, fp, impl, "m32b-runtime-resources-v1")

    def _blocked(reason: str, fold_count: int = 0) -> dict[str, Any]:
        rt = _runtime_partial(STATUS_BLOCKED, reason, fold_count)
        return _write_abnormal(root, status=STATUS_BLOCKED, reason=reason, runtime=rt,
                               config_sha=config_sha, fp=fp, impl=impl)

    def _partial(reason: str, fold_count: int) -> dict[str, Any]:
        rt = _runtime_partial(STATUS_PARTIAL, reason, fold_count)
        return _write_abnormal(root, status=STATUS_PARTIAL, reason=reason, runtime=rt,
                               config_sha=config_sha, fp=fp, impl=impl)

    # Preconditions and environment.
    if not (root / "configs/kaggle_native_runtime_profile_registry.json").is_file():
        return _blocked("historical_runtime_profile_registry_missing")
    if not (root / "configs/kaggle_native_runtime_owner_observations.json").is_file():
        return _blocked("additive_owner_runtime_observation_config_missing")
    if (root / "submission.csv").exists():
        return _blocked("root_submission_csv_present")
    owner_observation = build_owner_runtime_observation(root)
    atomic_write_json(root / "reports/m32b_owner_runtime_observation.json", _with_identity(owner_observation, config_sha, fp, impl))
    if owner_observation.get("status") != "PASS":
        return _blocked(f"owner_runtime_observation_invalid:{owner_observation.get('failures')}")
    worker_env = worker_environment_info(root)
    if worker_env.get("blocker"):
        return _blocked(f"catboost_worker_environment_blocker:{worker_env['blocker']}")
    t_self = time.perf_counter()
    self_test = run_catboost_self_test(root, store.root / "jobs")
    self_test_seconds = time.perf_counter() - t_self
    catboost_report = build_catboost_objective_report(self_test, config_sha, impl)
    atomic_write_json(root / "reports/m32b_catboost_objective_verification.json", _with_identity(catboost_report, config_sha, fp, impl))
    if self_test.get("status") != "PASS":
        return _blocked(f"catboost_synthetic_objective_verification_failed:{self_test.get('failures')}")
    kernel_verify = build_kernel_objective_report(config_sha, impl)
    atomic_write_json(root / "reports/m32b_kernel_objective_verification.json", _with_identity(kernel_verify, config_sha, fp, impl))
    if kernel_verify.get("status") != "PASS":
        return _blocked(f"kernel_objective_verification_failed:{kernel_verify.get('failures')}")
    architecture = build_architecture_manifest(config, config_sha, fp, impl)
    atomic_write_json(root / "reports/m32b_architecture_manifest.json", architecture)
    lightgbm_md = build_lightgbm_novelty_review()
    atomic_write_text(root / "reports/m32b_lightgbm_novelty_review.md", lightgbm_md)

    # Context / features / references.
    t_ctx = time.perf_counter()
    context = build_m29_context(repo_root=root, data_root=data_root)
    context_seconds = time.perf_counter() - t_ctx
    t_feat = time.perf_counter()
    from novartis_pfs.m30.features import build_f3_frames_all_scenarios
    f3_frames, f3_metadata, _f3_internal = build_f3_frames_all_scenarios(context, list(STRESS_STATES))
    f3_seconds = time.perf_counter() - t_feat
    t_store = time.perf_counter()
    from .features import M32BFeatureStore
    feat_store = M32BFeatureStore(context, f3_frames, f3_metadata)
    feature_manifest = feat_store.manifest_payload()
    store_seconds = time.perf_counter() - t_store
    atomic_write_json(root / "reports/m32b_feature_manifest.json", _with_identity(feature_manifest, config_sha, fp, impl))
    t_ref = time.perf_counter()
    reference_fold_map, reference_report = load_verified_reference_panel(root, context)
    ref_seconds = time.perf_counter() - t_ref
    atomic_write_json(root / "reports/m32b_reference_verification.json", _with_identity(reference_report, config_sha, fp, impl))
    if reference_report.get("status") != "PASS":
        return _blocked("reference_verification_failed")

    keys = sorted(context.fold_index)
    if len(keys) != 15:
        return _blocked(f"unexpected_outer_fold_count:{len(keys)}")

    fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    fold_seconds_total = 0.0
    first_probe = None
    for idx, key in enumerate(keys):
        split_fp, train_sha, val_sha = _fold_identity(context, key)
        existing = store.load_fold(key, split_fingerprint=split_fp, train_membership_sha256=train_sha, val_membership_sha256=val_sha) if resume else None
        if existing is not None:
            fold_payloads[key] = _normalize_loaded(existing)
            print(f"[M32B] loaded checkpoint {key[0]}:{key[1]}", flush=True)
            continue
        t_fold = time.perf_counter()
        print(f"[M32B] computing fold {key[0]}:{key[1]} ({idx+1}/15)", flush=True)
        payload = compute_fold(context=context, store=feat_store, key=key, config=config,
                               repo_root=str(root), job_dir=str(store.root / "jobs"),
                               reference_payload=reference_fold_map[key])
        fold_wall = time.perf_counter() - t_fold
        fold_seconds_total += fold_wall
        payload.update({
            "split_fingerprint": split_fp, "train_membership_sha256": train_sha,
            "val_membership_sha256": val_sha, "wall_seconds": float(fold_wall),
            "main_peak_rss_kib_after_fold": _peak_rss_kib(),
        })
        store.save_fold(key, payload)
        fold_payloads[key] = _normalize_loaded(json.loads(store.fold_path(key).read_text(encoding="utf-8")))
        print(f"[M32B] fold {key[0]}:{key[1]} complete in {fold_wall:.2f}s", flush=True)
        if idx == 0:
            peak_gib = _peak_rss_kib() / 1048576.0
            worker_peak_gib = int(payload.get("worker_peak_rss_kib", 0)) / 1048576.0
            projected = (time.perf_counter() - t_campaign) + 14.0 * max(fold_wall, 0.1)
            first_probe = {
                "fold_key": f"{key[0]}:{key[1]}", "first_fold_wall_seconds": float(fold_wall),
                "projected_total_seconds": float(projected),
                "wall_budget_seconds": float(WALL_BUDGET_SECONDS),
                "projected_within_wall_budget": bool(projected <= WALL_BUDGET_SECONDS),
                "main_peak_rss_gib": float(peak_gib), "worker_peak_rss_gib": float(worker_peak_gib),
                "hard_rss_gib": float(HARD_RSS_GIB),
                "complete_all_families_and_45_states_evaluated": True,
                "timings_seconds": payload.get("timings_seconds", {}),
            }
            atomic_write_json(store.root / "feasibility_probe.json", first_probe)
            if peak_gib > HARD_RSS_GIB or worker_peak_gib > HARD_RSS_GIB:
                return _blocked("first_fold_feasibility_hard_memory_exceeded", fold_count=1)
        elapsed = time.perf_counter() - t_campaign
        if elapsed > WALL_BUDGET_SECONDS:
            return _partial("campaign_wall_budget_exceeded_preserving_resumable_checkpoints", fold_count=idx + 1)

    if len(fold_payloads) != 15:
        return _blocked(f"incomplete_fold_payloads:{len(fold_payloads)}", fold_count=len(fold_payloads))

    # Extract panel arrays and evaluate.
    panel_arrays: dict[str, dict[str, dict[tuple[int, int], np.ndarray]]] = {}
    for sid in STRESS_STATES:
        panel_arrays[sid] = {}
        for rid in PANEL_IDS:
            panel_arrays[sid][rid] = {}
            for key in keys:
                arr = np.asarray(fold_payloads[key]["panel_predictions"][sid][rid], dtype=float)
                if not np.isfinite(arr).all():
                    return _blocked(f"nonfinite_panel_prediction:{sid}:{rid}:{key}", fold_count=15)
                panel_arrays[sid][rid][key] = arr
    fold_scores = fold_scores_for_panel(context, panel_arrays)
    scenario_primaries = scenario_primaries_for_panel(context, fold_scores)
    agg = {"fold_scores": fold_scores, "scenario_primaries": scenario_primaries, "panel_arrays": panel_arrays}

    t_boot = time.perf_counter()
    cv = build_cv_results(context, agg)
    matched_pairs = [{"candidate": a, "comparator": b, "matched_id": c} for a, b, c in config["matched_comparisons"]]
    bootstrap = run_bootstrap(context, panel_arrays, scenario_primaries, matched_pairs=matched_pairs)
    bootstrap_seconds = time.perf_counter() - t_boot
    paired = build_paired_comparisons(context, agg, bootstrap, matched_pairs=matched_pairs)
    robustness = build_robustness_results(context, agg, panel_arrays)
    transfer = build_transfer_proxy_results(context, agg, robustness)
    complementarity = build_complementarity(context, agg)
    family = build_family_diagnostics(fold_payloads, context)
    categorical = build_categorical_handling_report(fold_payloads, paired, cv)
    numerical = build_numerical_verification(context, fold_payloads, agg, paired)
    inner = build_inner_crossfit_integrity(fold_payloads, config, context)

    integrity_failures: list[str] = []
    for name, rep in (
        ("catboost_objective_verification", self_test), ("kernel_objective_verification", kernel_verify),
        ("reference_verification", reference_report), ("inner_crossfit_integrity", inner),
        ("numerical_verification", numerical), ("owner_runtime_observation", owner_observation),
    ):
        if rep.get("status") != "PASS" or not rep.get("all_checks_passed", rep.get("status") == "PASS"):
            integrity_failures.extend([f"{name}:{f}" for f in (rep.get("failures") or [name + "_failed"])])

    decision = evaluate_decision(context, agg, robustness, transfer, complementarity, paired, integrity_failures=sorted(set(integrity_failures)))

    # Wrap reports with identity.
    cv_o = _with_identity(cv, config_sha, fp, impl)
    paired_o = _with_identity(paired, config_sha, fp, impl)
    robustness_o = _with_identity(robustness, config_sha, fp, impl)
    transfer_o = _with_identity(transfer, config_sha, fp, impl)
    complementarity_o = _with_identity(complementarity, config_sha, fp, impl)
    family_o = _with_identity(family, config_sha, fp, impl)
    categorical_o = _with_identity(categorical, config_sha, fp, impl)
    numerical_o = _with_identity(numerical, config_sha, fp, impl)
    inner_o = _with_identity(inner, config_sha, fp, impl)
    inner_o["independent_numerical_verification"] = numerical_o
    decision_o = _with_identity(decision, config_sha, fp, impl)
    csv_text = write_candidate_csv(cv_o, decision_o, robustness_o, complementarity_o)

    atomic_write_json(root / "reports/m32b_cv_results.json", cv_o)
    atomic_write_text(root / "reports/m32b_candidate_comparison.csv", csv_text)
    atomic_write_json(root / "reports/m32b_paired_comparisons.json", paired_o)
    atomic_write_json(root / "reports/m32b_robustness_results.json", robustness_o)
    atomic_write_json(root / "reports/m32b_transfer_proxy_results.json", transfer_o)
    atomic_write_json(root / "reports/m32b_complementarity.json", complementarity_o)
    atomic_write_json(root / "reports/m32b_family_diagnostics.json", family_o)
    atomic_write_json(root / "reports/m32b_categorical_handling.json", categorical_o)
    atomic_write_json(root / "reports/m32b_inner_crossfit_integrity.json", inner_o)
    atomic_write_json(root / "reports/m32b_qualification_decision.json", decision_o)

    # Consistency/markdown/protected/runtime report pass.
    t_report = time.perf_counter()
    def _build_md(consistency_obj: Mapping[str, Any], protected_obj: Mapping[str, Any]) -> str:
        # Runtime placeholder only for markdown build (markdown intentionally excludes measured telemetry).
        rt_stub = {"campaign_wall_seconds": 0.0, "campaign_wall_budget_seconds": float(WALL_BUDGET_SECONDS)}
        return build_markdown(
            manifest=architecture, feature_manifest=feature_manifest, owner_observation=_with_identity(owner_observation, config_sha, fp, impl),
            reference=_with_identity(reference_report, config_sha, fp, impl),
            catboost_verify=_with_identity(catboost_report, config_sha, fp, impl),
            kernel_verify=_with_identity(kernel_verify, config_sha, fp, impl),
            inner=inner_o, numerical=numerical_o, cv=cv_o, csv_text=csv_text, paired=paired_o,
            robustness=robustness_o, transfer=transfer_o, complementarity=complementarity_o,
            family=family_o, categorical=categorical_o, decision=decision_o,
            consistency=consistency_obj, runtime=rt_stub, protected=protected_obj,
            lightgbm_md=lightgbm_md, fold_payloads=fold_payloads,
        )
    pending_consistency = {"status": "PENDING", "all_checks_passed": False, "failures": []}
    pending_protected = {"status": "PENDING", "all_checks_passed": False, "failures": []}
    markdown = _build_md(pending_consistency, pending_protected)
    consistency = build_cross_report_consistency(
        cv=cv_o, csv_text=csv_text, paired=paired_o, robustness=robustness_o, transfer=transfer_o,
        complementarity=complementarity_o, decision=decision_o, references=_with_identity(reference_report, config_sha, fp, impl),
        categorical=categorical_o, markdown=markdown, architecture=architecture,
    )
    consistency_o = _with_identity(consistency, config_sha, fp, impl)
    if consistency.get("status") != "PASS":
        decision_o["integrity_failures"] = sorted(set(list(decision_o["integrity_failures"]) + [f"cross_report_consistency:{f}" for f in consistency.get("failures", [])]))
        decision_o["final_scientific_status"] = STATUS_BLOCKED
        decision_o["status_token"] = STATUS_BLOCKED
        atomic_write_json(root / "reports/m32b_qualification_decision.json", decision_o)
        csv_text = write_candidate_csv(cv_o, decision_o, robustness_o, complementarity_o)
        atomic_write_text(root / "reports/m32b_candidate_comparison.csv", csv_text)
    markdown = _build_md(consistency_o, pending_protected)
    consistency2 = build_cross_report_consistency(
        cv=cv_o, csv_text=csv_text, paired=paired_o, robustness=robustness_o, transfer=transfer_o,
        complementarity=complementarity_o, decision=decision_o, references=_with_identity(reference_report, config_sha, fp, impl),
        categorical=categorical_o, markdown=markdown, architecture=architecture,
    )
    consistency_o = _with_identity(consistency2, config_sha, fp, impl)
    atomic_write_json(root / "reports/m32b_cross_report_consistency.json", consistency_o)
    markdown = _build_md(consistency_o, pending_protected)
    atomic_write_text(root / "reports/M32B_catboost_kernel_competitive.md", markdown)
    runtime_seconds = time.perf_counter() - t_campaign
    report_seconds = time.perf_counter() - t_report

    # Runtime report (telemetry) written before protected scan so protected includes it.
    runtime = build_runtime_resources(
        config_sha=config_sha, fp=fp, impl=impl, fold_payloads=fold_payloads,
        worker_environment=worker_env, worker_self_test=self_test,
        campaign_wall_seconds=float(time.perf_counter() - t_campaign),
        main_peak_rss_kib=_peak_rss_kib(), context_build_seconds=context_seconds,
        f3_build_seconds=f3_seconds, store_build_seconds=store_seconds,
        reference_verification_seconds=ref_seconds, worker_self_test_seconds=self_test_seconds,
        bootstrap_seconds=bootstrap_seconds, report_generation_seconds=report_seconds,
        fold_seconds_total=fold_seconds_total, budget=budget,
        status=str(decision_o["final_scientific_status"]), resumable=False,
    )
    runtime["final_scientific_status"] = str(decision_o["final_scientific_status"])
    atomic_write_json(root / "reports/m32b_runtime_resources.json", runtime)

    # Protected evidence scan final, then optional blocked rewrite.
    protected = build_protected_evidence(root, list(REPORT_PATHS))
    protected_o = _with_identity(protected, config_sha, fp, impl)
    if protected.get("status") != "PASS" and decision_o["final_scientific_status"] != STATUS_BLOCKED:
        decision_o["integrity_failures"] = sorted(set(list(decision_o["integrity_failures"]) + [f"protected_evidence:{f}" for f in protected.get("failures", [])]))
        decision_o["final_scientific_status"] = STATUS_BLOCKED
        decision_o["status_token"] = STATUS_BLOCKED
        atomic_write_json(root / "reports/m32b_qualification_decision.json", decision_o)
        csv_text = write_candidate_csv(cv_o, decision_o, robustness_o, complementarity_o)
        atomic_write_text(root / "reports/m32b_candidate_comparison.csv", csv_text)
        markdown = _build_md(consistency_o, protected_o)
        consistency = build_cross_report_consistency(
            cv=cv_o, csv_text=csv_text, paired=paired_o, robustness=robustness_o, transfer=transfer_o,
            complementarity=complementarity_o, decision=decision_o, references=_with_identity(reference_report, config_sha, fp, impl),
            categorical=categorical_o, markdown=markdown, architecture=architecture,
        )
        consistency_o = _with_identity(consistency, config_sha, fp, impl)
        atomic_write_json(root / "reports/m32b_cross_report_consistency.json", consistency_o)
        markdown = _build_md(consistency_o, protected_o)
        atomic_write_text(root / "reports/M32B_catboost_kernel_competitive.md", markdown)
        runtime["final_scientific_status"] = STATUS_BLOCKED
        atomic_write_json(root / "reports/m32b_runtime_resources.json", runtime)
        protected = build_protected_evidence(root, list(REPORT_PATHS))
        protected_o = _with_identity(protected, config_sha, fp, impl)
    atomic_write_json(root / "reports/m32b_protected_evidence.json", protected_o)
    if protected.get("status") != "PASS":
        return {"status": STATUS_BLOCKED, "reason": "protected_evidence_failed", "protected": protected_o, "decision": decision_o}

    return {
        "status": str(decision_o["final_scientific_status"]),
        "decision": decision_o,
        "cv": cv_o,
        "paired": paired_o,
        "robustness": robustness_o,
        "transfer": transfer_o,
        "complementarity": complementarity_o,
        "family": family_o,
        "categorical": categorical_o,
        "numerical": numerical_o,
        "inner": inner_o,
        "consistency": consistency_o,
        "runtime": runtime,
        "protected": protected_o,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_combined_sha256": impl["combined_sha256"],
        "first_fold_feasibility_probe": first_probe,
    }
