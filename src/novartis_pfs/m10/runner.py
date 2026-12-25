"""M10 selected-architecture interpretability and final robustness audit runner.

Executes Stage A reference/integrity verification, Stage B provenance-linked
feature interpretation and component importance, Stage C bounded grouped
patient-level block permutation importance on the frozen 15 development outer
folds, Stage D reuse of accepted robustness/failure-mode aggregate evidence and
Stage E future K04 production-readiness assessment.

No model optimization, feature removal, confirmation access/scoring, full-data
refit, Kaggle notebook generation, GPU execution or submission is performed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_ORDER,
    _build_component_dataset,
    fit_k03_production_model,
    load_k03_config,
    parse_validation_config_text,
)
from novartis_pfs.deployment.k03_verification import _refit_component_fold
from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.m10.config import (
    M10_BLOCK_TO_GROUP,
    M10_COMPONENT_MODEL_FINGERPRINTS,
    M10_COMPONENT_MODEL_KINDS,
    M10_COMPONENT_ORDER,
    M10_COMPONENT_PRODUCTION_ENCODED_COUNTS,
    M10_COMPONENT_RAW_COUNTS,
    M10_DEPLOYMENT_PACKAGES,
    M10_EXPECTED_DELIVERABLES,
    M10_EXPECTED_REFERENCE_VALUES,
    M10_FEATURE_GROUPS,
    M10_FROZEN_FOLD_COUNT,
    M10_FROZEN_SCENARIOS,
    M10_GROUP_BLOCKS,
    M10_GROUP_LABELS,
    M10_PRIVATE_ARTIFACT_HASHES,
    M10_SCHEDULE_SCENARIOS,
    M10_STARTING_CHECKPOINT,
    M10_XGB_IMPORTANCE_TYPES,
    load_m10_config,
    resolve_repo_path,
    sha256_file,
    sha256_text,
)
from novartis_pfs.m10.support import (
    M10SupportError,
    apply_group_permutation,
    build_lineage,
    build_production_readiness_report,
    canonical_json,
    canonical_pretty,
    coefficient_stability_summary,
    extract_linear_coefficients,
    extract_xgboost_importance,
    normalized_shares,
    numeric_summary,
    permutation_for,
    synthesize_robustness_audit,
)
from novartis_pfs.m9_2.runner import (
    _load_accepted_m7,
    prepare_m9_2_context,
    verify_stage_a_references,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.validation.metric import fold_registry_concordance

M10_AUDIT_VERSION = "m10-audit-v1"
M10_FOLD_SCHEMA = "m10-fold-audit-v1"
M10_NEAR_ZERO_COEFFICIENT = 1e-12
M10_EXACT_TOL = 1e-12


class M10AuditError(RuntimeError):
    """M10 audit verification, execution or evidence failure."""


@dataclass
class M10AuditContext:
    repo_root: Path
    data_root: Path
    artifacts_root: Path
    config: dict[str, Any]
    config_sha: str
    k03_config: dict[str, Any]
    k03_config_sha: str
    m3_validation_raw: str
    m92ctx: Any
    dev_sources: Any
    dev_target_lookup: dict[str, tuple[int, float]]
    fold_info: dict[tuple[int, int], dict[str, Any]]
    component_contexts: dict[str, dict[str, Any]]
    specs: dict[str, Any]
    accepted_k03_fold_c_index: dict[tuple[int, int], float]
    protected_summary: dict[str, Any]
    stage_a_summary: dict[str, Any]
    m94_confirmation_report: dict[str, Any]


# ---------------------------------------------------------------------------
# Small helpers


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, canonical_pretty(payload))


def _check_close(name: str, actual: float, expected: float, tol: float) -> float:
    diff = abs(float(actual) - float(expected))
    if not math.isfinite(diff) or diff > tol:
        raise M10AuditError(f"M10 reference mismatch {name}: actual={actual} expected={expected} diff={diff}")
    return float(diff)


def _mean_stack(arrays: Mapping[str, np.ndarray], order: Sequence[str]) -> np.ndarray:
    stacked = np.vstack([np.asarray(arrays[cid], dtype=float).reshape(-1) for cid in order])
    out = np.mean(stacked, axis=0)
    if not bool(np.isfinite(out).all()):
        raise M10AuditError("Non-finite ensemble predictions in M10 audit")
    return np.asarray(out, dtype=float)


def _array_sha256(values: Sequence[float] | np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64).astype("<f8"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _current_max_rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


# ---------------------------------------------------------------------------
# Context, protected evidence, Stage A


def _verify_private_m9_4b_artifacts() -> dict[str, Any]:
    result: dict[str, Any] = {"policy": "hash_only_never_parse_private_arrays_or_targets", "artifacts": {}}
    present_count = 0
    for rel, expected in M10_PRIVATE_ARTIFACT_HASHES.items():
        p = resolve_repo_path(rel)
        if not p.is_file():
            result["artifacts"][rel] = {
                "present": False,
                "expected_sha256": expected,
                "actual_sha256": None,
                "hash_matches_expected": None,
            }
            continue
        present_count += 1
        actual = sha256_file(p)
        if actual != expected:
            raise M10AuditError(f"M10 private M9.4B artifact altered: {rel}")
        result["artifacts"][rel] = {
            "present": True,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "hash_matches_expected": True,
        }
    result["present_count"] = present_count
    result["expected_count"] = len(M10_PRIVATE_ARTIFACT_HASHES)
    result["all_present_local_artifacts_unchanged"] = True
    return result


def _verify_raw_and_scope(repo_root: Path, data_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    raw_expected = dict(config["integrity_requirements"]["raw_csv_files_sha256"])
    actual_files = sorted(str(p.relative_to(repo_root)) for p in data_root.rglob("*.csv"))
    if len(actual_files) != 19 or set(actual_files) != set(raw_expected):
        raise M10AuditError("M10 raw CSV file set changed")
    raw_hashes = {}
    for rel in actual_files:
        actual = sha256_file(repo_root / rel)
        if actual != raw_expected[rel]:
            raise M10AuditError(f"M10 raw CSV file altered: {rel}")
        raw_hashes[rel] = actual
    if (repo_root / "submission.csv").exists():
        raise M10AuditError("M10 submission.csv must not exist")
    notebooks = sorted(p.name for p in (repo_root / "notebooks" / "research").glob("*.ipynb"))
    expected_nbs = list(config["integrity_requirements"]["expected_research_notebook_set"])
    if notebooks != expected_nbs:
        raise M10AuditError("M10 research notebook set changed")
    private = _verify_private_m9_4b_artifacts()
    return {
        "status": "PASS",
        "protected_tracked_file_count": len(config["integrity_requirements"]["preserved_tracked_files_sha256"]),
        "protected_tracked_files_all_unchanged": True,
        "raw_csv_file_count": len(actual_files),
        "raw_csv_hashes_verified": True,
        "submission_csv_absent": True,
        "research_notebook_set_unchanged": True,
        "accepted_research_notebooks": notebooks,
        "m9_4b_private_artifacts": private,
    }


def _check_stage_a_references(
    *,
    config: Mapping[str, Any],
    config_sha: str,
    m92ctx: Any,
    repo_root: Path,
) -> dict[str, Any]:
    stage_a_raw = verify_stage_a_references(m92ctx)
    refs = config["stage_a_reference_contract"]["accepted_reference_values"]
    tol = float(refs["numerical_tolerance_for_rounded_reference_values"])
    clean = float(stage_a_raw["clean_primary"]["REF_K03"])
    frozen = stage_a_raw["frozen_stress"]["REF_K03"]
    checks: dict[str, Any] = {}

    def _record_check(name: str, actual: Any, expected: Any, diff: float | None = None) -> None:
        if isinstance(expected, str):
            ok = actual == expected
            checks[name] = {"actual": actual, "expected": expected, "matches": bool(ok)}
        elif isinstance(expected, int) and not isinstance(expected, bool):
            ok = int(actual) == int(expected)
            checks[name] = {
                "actual": int(actual),
                "expected": int(expected),
                "matches": bool(ok),
            }
        else:
            ok = diff is not None and diff <= tol
            checks[name] = {
                "actual": float(actual),
                "expected": float(expected),
                "abs_diff": float(diff),
                "tolerance": tol,
                "matches": bool(ok),
            }
        if not ok:
            raise M10AuditError(f"M10 Stage A reference check failed: {name}")

    d_clean = _check_close("clean_primary", clean, float(refs["development_clean_primary_c_index"]), tol)
    _record_check("development_clean_primary_c_index", clean, float(refs["development_clean_primary_c_index"]), d_clean)
    _record_check("development_worst_frozen_stress_scenario", str(frozen["worst_scenario"]), str(refs["development_worst_frozen_stress_scenario"]))
    d_worst = _check_close("worst_frozen", float(frozen["worst"]), float(refs["development_worst_frozen_stress_c_index"]), tol)
    _record_check("development_worst_frozen_stress_c_index", float(frozen["worst"]), float(refs["development_worst_frozen_stress_c_index"]), d_worst)
    d_mean = _check_close("mean_frozen", float(frozen["mean"]), float(refs["development_mean_frozen_stress_c_index"]), tol)
    _record_check("development_mean_frozen_stress_c_index", float(frozen["mean"]), float(refs["development_mean_frozen_stress_c_index"]), d_mean)

    schedule_path = resolve_repo_path(str(config["robustness_audit_sources"]["development_schedule_robustness_report"]))
    schedule_payload = json.loads(schedule_path.read_text(encoding="utf-8"))
    sched_ref = schedule_payload["panel_candidates"]["REF_K03"]
    sched_clean = float(sched_ref["clean_primary_mean_outer_fold_c_index"])
    sched_worst = float(sched_ref["worst_stressed_primary_c_index"])
    sched_mean = float(sched_ref["mean_stressed_primary_c_index"])
    sched_worst_sid = str(sched_ref["worst_scenario"])
    _check_close("schedule_clean_matches_frozen_clean", sched_clean, clean, M10_EXACT_TOL)
    d_sw = _check_close("schedule_worst", sched_worst, float(refs["development_schedule_worst_stress_c_index"]), tol)
    _record_check("development_schedule_worst_stress_scenario", sched_worst_sid, str(refs["development_schedule_worst_scenario"]))
    _record_check("development_schedule_worst_stress_c_index", sched_worst, float(refs["development_schedule_worst_stress_c_index"]), d_sw)
    d_sm = _check_close("schedule_mean", sched_mean, float(refs["development_schedule_mean_stress_c_index"]), tol)
    _record_check("development_schedule_mean_stress_c_index", sched_mean, float(refs["development_schedule_mean_stress_c_index"]), d_sm)

    # Previously recorded confirmation aggregate: read committed aggregate JSON only; never raw confirmation data.
    confirmation_path = resolve_repo_path(str(config["stage_a_reference_contract"]["confirmation_evidence_source_only"]))
    confirmation_report = json.loads(confirmation_path.read_text(encoding="utf-8"))
    confirmation_k03 = float(confirmation_report["primary_endpoint"]["models"]["CTRL_K03"]["c_index"])
    d_conf = _check_close(
        "previously_recorded_confirmation_k03", confirmation_k03, float(refs["previously_recorded_confirmation_c_index"]), 1e-12
    )
    _record_check(
        "previously_recorded_confirmation_c_index",
        confirmation_k03,
        float(refs["previously_recorded_confirmation_c_index"]),
        d_conf,
    )
    if confirmation_report.get("recommendation", {}).get("recommendation") != "RECOMMEND_RETAIN_K03":
        raise M10AuditError("M10 prior confirmation recommendation is not RECOMMEND_RETAIN_K03")

    # Owner-reported public leaderboard evidence is supplementary only, verified in locked protocol config.
    m94_protocol = json.loads(resolve_repo_path("configs/m9_4_confirmation_protocol.json").read_text(encoding="utf-8"))
    public = m94_protocol["owner_reported_external_evaluation"]
    public_score = float(public["K03_public_score"])
    public_rank = int(public["K03_public_leaderboard_rank"])
    d_pub = _check_close("owner_public_score", public_score, float(refs["owner_reported_public_leaderboard_score"]), 1e-12)
    _record_check("owner_reported_public_leaderboard_score", public_score, float(refs["owner_reported_public_leaderboard_score"]), d_pub)
    _record_check("owner_reported_public_leaderboard_rank", public_rank, int(refs["owner_reported_public_leaderboard_rank"]))
    if public.get("status") != "supplementary_external_evidence_only_not_tuning_oracle":
        raise M10AuditError("M10 Owner public evidence is not marked supplementary only")

    verification_diffs = dict(stage_a_raw["verification_diffs"])
    if not bool(verification_diffs.get("all_passed")):
        raise M10AuditError("M10 M9.2 Stage A verification did not report all_passed")
    return {
        "status": "PASS",
        "config_sha256": config_sha,
        "reconstruction_method": "Reused verified M7 component checkpoints with accepted training-reference ECDFs and equal 1/3 ensemble average through M9.2 Stage A verifier; no confirmation fitting or inference.",
        "m9_2_stage_a_verification_diffs": verification_diffs,
        "reconstructed_development_clean_primary_c_index": clean,
        "reconstructed_development_worst_frozen_scenario": str(frozen["worst_scenario"]),
        "reconstructed_development_worst_frozen_c_index": float(frozen["worst"]),
        "reconstructed_development_mean_frozen_c_index": float(frozen["mean"]),
        "reconstructed_development_schedule_worst_scenario": sched_worst_sid,
        "reconstructed_development_schedule_worst_c_index": sched_worst,
        "reconstructed_development_schedule_mean_c_index": sched_mean,
        "previously_recorded_confirmation_k03_c_index": confirmation_k03,
        "owner_reported_public_leaderboard": {
            "score": public_score,
            "rank": public_rank,
            "status": "supplementary_external_evidence_only_not_tuning_oracle",
        },
        "reference_checks": checks,
        "reference_check_count": len(checks),
        "all_reference_checks_passed": True,
        "confirmation_partition_accessed_in_m10": False,
        "confirmation_evidence_source_only": "reports/m9_4_confirmation_evaluation.json",
        "owner_public_evidence_source": "configs/m9_4_confirmation_protocol.json",
        "comparison_limitations": list(config["stage_a_reference_contract"]["comparison_limitations"]),
    }


def build_m10_context(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m10_interpretability_audit.json",
    artifacts_root: str | Path = "artifacts/m10",
) -> M10AuditContext:
    config, config_sha = load_m10_config(config_path, verify_protected=True)
    repo_root = Path(__file__).resolve().parents[3]
    data_root_p = resolve_repo_path(data_root)
    artifacts_root_p = resolve_repo_path(artifacts_root)
    artifacts_root_p.mkdir(parents=True, exist_ok=True)
    protected_summary = _verify_raw_and_scope(repo_root, data_root_p, config)

    k03_rel = str(config["selected_architecture"]["k03_config_path"])
    k03_config, k03_config_sha = load_k03_config(resolve_repo_path(k03_rel))
    if k03_config_sha != config["selected_architecture"]["k03_config_sha256"]:
        raise M10AuditError("M10 locked K03 configuration SHA mismatch")
    m3_validation_raw = resolve_repo_path("configs/m3_validation.json").read_text(encoding="utf-8")
    parse_validation_config_text(
        m3_validation_raw,
        expected_sha256=str(k03_config["validation"]["m3_config_sha256"]),
    )

    m92ctx = prepare_m9_2_context(
        data_root=data_root_p,
        config_path="configs/m9_2_variance_reduction.json",
        artifacts_root=artifacts_root_p / "stage_a_m92_context",
    )
    if list(m92ctx.dev_ids) != list(m92ctx.m9ctx.dev_ids) or len(m92ctx.dev_ids) != 974:
        raise M10AuditError("M10 development partition identity mismatch")
    dev_sources = m92ctx.m9ctx.dev_sources
    if set(m92ctx.confirm_ids) & set(str(x) for x in dev_sources.alignment.patient_ids):
        raise M10AuditError("M10 confirmation patient entered development sources")
    fold_info = dict(m92ctx.m9ctx.fold_info)
    expected_keys = set((s, f) for s in (2027, 2028, 2029) for f in range(5))
    if set(fold_info) != expected_keys or len(fold_info) != M10_FROZEN_FOLD_COUNT:
        raise M10AuditError("M10 frozen development fold set mismatch")

    specs = m5_feature_specs()
    component_contexts: dict[str, dict[str, Any]] = {}
    for cid in M10_COMPONENT_ORDER:
        comp_cfg = k03_config["components"][cid]
        dataset, kinds, prep_config, _pre = _build_component_dataset(dev_sources, comp_cfg, k03_config)
        if list(dataset.X.columns) != list(comp_cfg["raw_feature_columns"]):
            raise M10AuditError(f"M10 component raw feature order mismatch: {cid}")
        component_contexts[cid] = {
            "cfg": comp_cfg,
            "dataset": dataset,
            "kinds": kinds,
            "prep_config": prep_config,
        }

    stage_a_summary = _check_stage_a_references(
        config=config,
        config_sha=config_sha,
        m92ctx=m92ctx,
        repo_root=repo_root,
    )
    registry = m92ctx.m91_reference_registry["k03_reconstruction"]
    accepted_k03_fold_c_index = {
        (int(r["repeat_seed"]), int(r["outer_fold"])): float(r["c_index"])
        for r in registry["fold_clean_results"]
    }
    if set(accepted_k03_fold_c_index) != expected_keys:
        raise M10AuditError("M10 accepted K03 fold c-index map incomplete")
    confirmation_report = json.loads(
        resolve_repo_path(config["stage_a_reference_contract"]["confirmation_evidence_source_only"]).read_text(
            encoding="utf-8"
        )
    )

    return M10AuditContext(
        repo_root=repo_root,
        data_root=data_root_p,
        artifacts_root=artifacts_root_p,
        config=config,
        config_sha=config_sha,
        k03_config=k03_config,
        k03_config_sha=k03_config_sha,
        m3_validation_raw=m3_validation_raw,
        m92ctx=m92ctx,
        dev_sources=dev_sources,
        dev_target_lookup=dict(m92ctx.m9ctx.dev_target_lookup),
        fold_info=fold_info,
        component_contexts=component_contexts,
        specs=specs,
        accepted_k03_fold_c_index=accepted_k03_fold_c_index,
        protected_summary=protected_summary,
        stage_a_summary=stage_a_summary,
        m94_confirmation_report=confirmation_report,
    )


# ---------------------------------------------------------------------------
# Stage B production model and lineage


def run_production_fit(ctx: M10AuditContext) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    rss0 = _current_max_rss_kb()
    artifact = fit_k03_production_model(
        data_root=ctx.data_root,
        k03_config=resolve_repo_path("configs/k03_calibration.json"),
        validation_config_raw_text=ctx.m3_validation_raw,
    )
    wall = time.perf_counter() - t0
    rss1 = _current_max_rss_kb()
    if tuple(artifact.component_order) != M10_COMPONENT_ORDER:
        raise M10AuditError("M10 production K03 component order mismatch")
    if artifact.dev_membership_sha256 != str(
        ctx.k03_config["validation"]["development_membership_sha256"]
    ):
        raise M10AuditError("M10 production development membership fingerprint mismatch")
    lineages: dict[str, Any] = {}
    production_scores: dict[str, Any] = {}
    component_summaries: dict[str, Any] = {}
    for cid in M10_COMPONENT_ORDER:
        comp = artifact.components[cid]
        locked = ctx.config["selected_architecture"]["component_feature_specs"][cid]
        if len(comp.raw_feature_columns) != M10_COMPONENT_RAW_COUNTS[cid]:
            raise M10AuditError(f"M10 production raw count mismatch: {cid}")
        if comp.model_fingerprint != M10_COMPONENT_MODEL_FINGERPRINTS[cid]:
            raise M10AuditError(f"M10 production model fingerprint mismatch: {cid}")
        if comp.model_kind != M10_COMPONENT_MODEL_KINDS[cid]:
            raise M10AuditError(f"M10 production model kind mismatch: {cid}")
        if (list(comp.blocks) if comp.blocks is not None else None) != (
            list(locked["blocks"]) if locked["blocks"] is not None else None
        ):
            raise M10AuditError(f"M10 production blocks mismatch: {cid}")
        if comp.feature_space != locked["feature_space"]:
            raise M10AuditError(f"M10 production feature space mismatch: {cid}")
        encoded_names = list(comp.preprocessor.encoded_feature_names)
        if len(encoded_names) != M10_COMPONENT_PRODUCTION_ENCODED_COUNTS[cid]:
            raise M10AuditError(f"M10 production encoded count mismatch: {cid}")
        if comp.raw_feature_columns != tuple(
            ctx.component_contexts[cid]["dataset"].X.columns
        ):
            raise M10AuditError(f"M10 production raw feature order mismatch: {cid}")
        lineage = build_lineage(
            raw_feature_columns=comp.raw_feature_columns,
            feature_blocks=comp.feature_manifest["feature_blocks"],
            preprocessor=comp.preprocessor,
            specs=ctx.specs,
        )
        lineages[cid] = lineage
        if cid in {"component_a_aft_ecog", "component_b_xgbcox_ecog"}:
            production_scores[cid] = extract_xgboost_importance(
                comp.model, encoded_names, context=f"m10_production:{cid}"
            )
            score_kind = "xgboost_native_tree_importance"
        else:
            production_scores[cid] = {
                "coefficients": extract_linear_coefficients(
                    comp.model, encoded_names, context=f"m10_production:{cid}"
                )
            }
            score_kind = "signed_standardized_linear_coefficients"
        component_summaries[cid] = {
            "component_id": cid,
            "m7_candidate_id": comp.m7_candidate_id,
            "family": comp.family,
            "model_kind": comp.model_kind,
            "feature_space": comp.feature_space,
            "blocks": list(comp.blocks) if comp.blocks is not None else None,
            "policy": comp.policy,
            "raw_feature_count": len(comp.raw_feature_columns),
            "encoded_feature_count": len(encoded_names),
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_stats": comp.training_reference_stats,
            "score_kind": score_kind,
            "model_diagnostics": comp.model_diagnostics,
        }
    expected_targets = {"n_patients": 974, "events": 515, "censored": 459}
    if artifact.training_target_counts != expected_targets:
        raise M10AuditError("M10 production training target counts mismatch")
    timing = {
        "production_fit_wall_seconds": float(wall),
        "process_peak_rss_kb_before": int(rss0),
        "process_peak_rss_kb_after": int(rss1),
    }
    return artifact, {
        "lineages": lineages,
        "production_scores": production_scores,
        "component_summaries": component_summaries,
        "target_counts": dict(artifact.training_target_counts),
        "dev_membership_sha256": artifact.dev_membership_sha256,
    }, timing


# ---------------------------------------------------------------------------
# Stage B fold lineage aggregation and Stage C permutation


def _fold_cache_path(ctx: M10AuditContext, key: tuple[int, int]) -> Path:
    return ctx.artifacts_root / "folds" / f"fold_{key[0]}_{key[1]}.json"


def _verify_fold_cache(
    payload: Mapping[str, Any], ctx: M10AuditContext, key: tuple[int, int]
) -> None:
    if payload.get("schema_version") != M10_FOLD_SCHEMA:
        raise M10AuditError(f"M10 fold cache schema mismatch: {key}")
    if payload.get("audit_code_version") != M10_AUDIT_VERSION:
        raise M10AuditError(f"M10 fold cache code version mismatch: {key}")
    if payload.get("config_sha256") != ctx.config_sha:
        raise M10AuditError(f"M10 fold cache config SHA mismatch: {key}")
    info = ctx.fold_info[key]
    expected = info["expected"]
    if (
        int(payload.get("repeat_seed", -1)) != int(key[0])
        or int(payload.get("outer_fold", -1)) != int(key[1])
        or str(payload.get("split_fingerprint")) != str(expected["fingerprint"])
    ):
        raise M10AuditError(f"M10 fold cache identity mismatch: {key}")
    checksum = str(payload.get("cache_checksum_sha256", ""))
    body = {k: v for k, v in payload.items() if k != "cache_checksum_sha256"}
    actual = sha256_text(canonical_json(body))
    if checksum != actual:
        raise M10AuditError(f"M10 fold cache checksum mismatch: {key}")
    counts = payload.get("fold_counts", {})
    for field, expected_field in (
        ("n_patients", "n_patients"),
        ("events", "events"),
        ("censored", "censored"),
        ("comparable_pairs", "comparable_pairs"),
    ):
        if int(counts.get(field, -1)) != int(expected[expected_field]):
            raise M10AuditError(f"M10 fold cache count mismatch: {key}:{field}")


def _load_fold_cache(ctx: M10AuditContext, key: tuple[int, int]) -> dict[str, Any] | None:
    path = _fold_cache_path(ctx, key)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M10AuditError(f"M10 fold cache unreadable: {key}") from exc
    _verify_fold_cache(payload, ctx, key)
    return dict(payload)


def _raw_group_columns(
    raw_columns: Sequence[str],
    feature_blocks: Mapping[str, str],
    *,
    group_id: str,
) -> list[str]:
    out = []
    for col in map(str, raw_columns):
        block = str(feature_blocks[col])
        if M10_BLOCK_TO_GROUP.get(block) == group_id:
            out.append(col)
    return out


def _encoded_group_count(
    encoded_to_raw: Mapping[str, str],
    feature_blocks: Mapping[str, str],
    *,
    group_id: str,
) -> int:
    count = 0
    for raw in encoded_to_raw.values():
        block = str(feature_blocks[str(raw)])
        if M10_BLOCK_TO_GROUP.get(block) == group_id:
            count += 1
    return count


# ---------------------------------------------------------------------------
# Report builders (fold execution helper split for clarity)


def _run_fold_execution(
    ctx: M10AuditContext,
    key: tuple[int, int],
    *,
    force_refit: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute Stage B/C for one fold, retaining fitted state for bounded permutations."""

    cached = None if force_refit else _load_fold_cache(ctx, key)
    if cached is not None:
        return cached, {"from_cache": True, "fold_wall_seconds_this_run": 0.0, "refit_component_seconds": {}}

    fold_t0 = time.perf_counter()
    repeat_seed, outer_fold = int(key[0]), int(key[1])
    info = ctx.fold_info[key]
    expected = info["expected"]
    train_ids = list(info["training_ids"])
    val_ids = list(info["validation_ids"])
    if len(val_ids) != int(expected["n_patients"]):
        raise M10AuditError(f"M10 fold validation count mismatch: {key}")
    if set(val_ids) & set(train_ids) or set(val_ids) & set(ctx.m92ctx.confirm_ids):
        raise M10AuditError(f"M10 fold isolation identity mismatch: {key}")
    times = np.asarray([ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    events = np.asarray([ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    actual_counts = {
        "n_patients": int(len(val_ids)),
        "events": int(np.sum(events == 1)),
        "censored": int(np.sum(events == 0)),
    }
    for f in ("n_patients", "events", "censored"):
        if int(actual_counts[f]) != int(expected[f]):
            raise M10AuditError(f"M10 fold outcome counts mismatch: {key}:{f}")

    folded: dict[str, dict[str, Any]] = {}
    comp_cache: dict[str, Any] = {}
    norm_clean: dict[str, np.ndarray] = {}
    fold_group_columns: dict[str, dict[str, list[str]]] = {cid: {} for cid in M10_COMPONENT_ORDER}
    fold_retained_counts: dict[str, dict[str, int]] = {cid: {} for cid in M10_COMPONENT_ORDER}
    component_runtime: dict[str, Any] = {}
    for cid in M10_COMPONENT_ORDER:
        comp_ctx = ctx.component_contexts[cid]
        cfg = comp_ctx["cfg"]
        t0 = time.perf_counter()
        refit = _refit_component_fold(
            component_cfg=cfg,
            dataset=comp_ctx["dataset"],
            prep_config=comp_ctx["prep_config"],
            kinds=comp_ctx["kinds"],
            train_ids=train_ids,
            val_ids=val_ids,
            protected_ids=sorted(set(val_ids) | set(ctx.m92ctx.confirm_ids)),
            stage=f"m10_fold:{cid}:{repeat_seed}:{outer_fold}",
        )
        refit_wall = time.perf_counter() - t0
        outer_val = refit["outer_val"]
        if list(map(str, outer_val.alignment.patient_ids)) != val_ids:
            raise M10AuditError(f"M10 fold validation alignment mismatch: {cid}:{key}")
        raw_val_frame = outer_val.X.reset_index(drop=True).copy(deep=True)
        raw_columns = list(map(str, raw_val_frame.columns))
        if raw_columns != list(map(str, cfg["raw_feature_columns"])):
            raise M10AuditError(f"M10 fold raw feature order mismatch: {cid}:{key}")
        guarded = refit["guarded"]
        raw_pre = guarded.raw
        encoded_columns = list(map(str, raw_pre.encoded_feature_names))
        feature_blocks = comp_ctx["dataset"].manifest["feature_blocks"]
        lineage = build_lineage(
            raw_feature_columns=raw_columns,
            feature_blocks=feature_blocks,
            preprocessor=raw_pre,
            specs=ctx.specs,
        )
        if lineage["encoded_feature_count"] != len(encoded_columns):
            raise M10AuditError(f"M10 fold lineage encoded count mismatch: {cid}:{key}")

        accepted, accepted_file_sha = _load_accepted_m7(ctx.m92ctx, cid, key)
        if list(map(str, accepted.get("training_reference_ids", []))) != train_ids:
            raise M10AuditError(f"M10 accepted M7 training reference IDs mismatch: {cid}:{key}")
        pred_map = {
            str(x["USUBJID"]): float(x["prediction"]) for x in accepted["clean_predictions"]
        }
        if sorted(pred_map) != sorted(val_ids):
            raise M10AuditError(f"M10 accepted M7 clean prediction IDs mismatch: {cid}:{key}")
        accepted_val = np.asarray([pred_map[pid] for pid in val_ids], dtype=float)
        refit_val = np.asarray(refit["val_predictions"], dtype=float).reshape(-1)
        if len(refit_val) != len(val_ids) or not bool(np.isfinite(refit_val).all()):
            raise M10AuditError(f"M10 fold refit predictions invalid: {cid}:{key}")
        pred_diff = float(np.max(np.abs(refit_val - accepted_val)))
        if pred_diff > M10_EXACT_TOL:
            raise M10AuditError(
                f"M10 refit component clean prediction parity mismatch: {cid}:{key}: {pred_diff}"
            )
        accepted_train_ref = np.asarray(accepted["training_reference_scores"], dtype=float)
        refit_train_ref = np.asarray(refit["train_reference"], dtype=float)
        if len(accepted_train_ref) != len(train_ids) or len(refit_train_ref) != len(train_ids):
            raise M10AuditError(f"M10 training reference length mismatch: {cid}:{key}")
        train_ref_diff = float(np.max(np.abs(refit_train_ref - accepted_train_ref)))
        if train_ref_diff > M10_EXACT_TOL:
            raise M10AuditError(
                f"M10 refit training-reference parity mismatch: {cid}:{key}: {train_ref_diff}"
            )
        normalizer = TrainingReferenceECDF.fit(refit_train_ref)
        norm_clean_comp = np.asarray(
            normalizer.transform(np.asarray(refit["val_predictions"], dtype=float)), dtype=float
        ).reshape(-1)
        if len(norm_clean_comp) != len(val_ids) or not bool(np.isfinite(norm_clean_comp).all()):
            raise M10AuditError(f"M10 clean normalized fold predictions invalid: {cid}:{key}")
        if bool(np.any(norm_clean_comp < -1e-12)) or bool(np.any(norm_clean_comp > 1.0 + 1e-12)):
            raise M10AuditError(f"M10 clean normalized predictions out of [0,1]: {cid}:{key}")
        if cid == "component_b_xgbcox_ecog" and not bool((refit_val > 0.0).all()):
            raise M10AuditError(f"M10 component B fold raw predictions must be positive: {key}")
        norm_clean[cid] = norm_clean_comp

        for gid in M10_FEATURE_GROUPS:
            fold_group_columns[cid][gid] = _raw_group_columns(
                raw_columns, feature_blocks, group_id=gid
            )
            fold_retained_counts[cid][gid] = _encoded_group_count(
                lineage["encoded_to_raw"], feature_blocks, group_id=gid
            )
        if cid in {"component_a_aft_ecog", "component_b_xgbcox_ecog"}:
            imp = extract_xgboost_importance(
                refit["model"], encoded_columns, context=f"m10_fold:{cid}:{key}"
            )
            score_payload = {"xgboost_importance": imp}
            score_kind = "xgboost_native_tree_importance"
        else:
            coef = extract_linear_coefficients(
                refit["model"], encoded_columns, context=f"m10_fold:{cid}:{key}"
            )
            score_payload = {"coefficients": coef}
            score_kind = "signed_standardized_linear_coefficients"
        comp_cache[cid] = {
            "component_id": cid,
            "encoded_feature_count": int(len(encoded_columns)),
            "raw_feature_count": int(len(raw_columns)),
            "encoded_columns": encoded_columns,
            "encoded_to_raw": dict(lineage["encoded_to_raw"]),
            "encoded_kind": dict(lineage["encoded_to_kind"]),
            "dropped_raw_features": dict(lineage["dropped_raw_features"]),
            "dropped_encoded_columns": dict(lineage["dropped_encoded_columns"]),
            "clean_prediction_max_abs_diff_vs_accepted_m7": pred_diff,
            "train_reference_max_abs_diff_vs_accepted_m7": train_ref_diff,
            "accepted_m7_checkpoint_file_sha256": accepted_file_sha,
            "refit_model_fingerprint": refit["model_fingerprint"],
            "score_kind": score_kind,
            "refit_wall_seconds": float(refit_wall),
            **score_payload,
        }
        folded[cid] = {
            "guarded": guarded,
            "model": refit["model"],
            "normalizer": normalizer,
            "raw_val_frame": raw_val_frame,
            "encoded_columns": encoded_columns,
            "lineage": lineage,
        }
        component_runtime[cid] = {"refit_wall_seconds": float(refit_wall)}
        del refit

    clean_ensemble = _mean_stack(norm_clean, M10_COMPONENT_ORDER)
    clean_score = fold_registry_concordance(times, clean_ensemble, events)
    clean_c = float(clean_score.c_index)
    for field, expected_field in (
        ("n_patients", "n_patients"),
        ("events", "events"),
        ("censored", "censored"),
        ("comparable_pairs", "comparable_pairs"),
    ):
        if int(getattr(clean_score, "n" if field == "n_patients" else field)) != int(expected[expected_field]):
            raise M10AuditError(f"M10 clean fold score count mismatch: {key}:{field}")
    accepted_clean_c = float(ctx.accepted_k03_fold_c_index[key])
    clean_diff = abs(clean_c - accepted_clean_c)
    if clean_diff > M10_EXACT_TOL:
        raise M10AuditError(
            f"M10 clean ensemble fold reproduction mismatch: {key}: {clean_c} vs {accepted_clean_c}"
        )

    # Stage C: bounded grouped coherent patient-level block permutation on validation rows.
    stage_c_groups: dict[str, Any] = {}
    seeds_by_group = ctx.config["permutation_importance_design"]["seeds_by_group"]
    for gid in M10_FEATURE_GROUPS:
        affected = [
            cid for cid in M10_COMPONENT_ORDER if len(fold_group_columns[cid][gid]) > 0
        ]
        raw_counts = {
            cid: int(len(fold_group_columns[cid][gid])) for cid in affected
        }
        retained_counts = {
            cid: int(fold_retained_counts[cid][gid]) for cid in affected
        }
        eligible = any(v > 0 for v in retained_counts.values())
        seeds = [int(x) for x in seeds_by_group[gid]]
        permutations: list[dict[str, Any]] = []
        if eligible:
            for rep_index, perm_seed in enumerate(seeds):
                perm = permutation_for(perm_seed, repeat_seed, outer_fold, len(val_ids))
                norm_by_comp = {cid: np.asarray(norm_clean[cid], dtype=float).copy() for cid in M10_COMPONENT_ORDER}
                for cid in affected:
                    if retained_counts[cid] == 0:
                        continue
                    comp = folded[cid]
                    permuted_raw = apply_group_permutation(
                        comp["raw_val_frame"],
                        fold_group_columns[cid][gid],
                        perm,
                        context=f"m10_perm:{gid}:{cid}:{perm_seed}:{outer_fold}",
                    )
                    encoded_perm = comp["guarded"].transform(permuted_raw).reset_index(drop=True)
                    if len(encoded_perm) != len(val_ids):
                        raise M10AuditError(f"M10 permuted encoded row count mismatch: {cid}:{gid}:{perm_seed}")
                    raw_pred = np.asarray(comp["model"].predict(encoded_perm), dtype=float).reshape(-1)
                    if len(raw_pred) != len(val_ids) or not bool(np.isfinite(raw_pred).all()):
                        raise M10AuditError(f"M10 permuted raw predictions invalid: {cid}:{gid}:{perm_seed}:{outer_fold}")
                    if cid == "component_b_xgbcox_ecog" and not bool((raw_pred > 0.0).all()):
                        raise M10AuditError(
                            f"M10 permuted component B predictions not positive: {gid}:{perm_seed}:{outer_fold}"
                        )
                    norm_pred = np.asarray(comp["normalizer"].transform(raw_pred), dtype=float).reshape(-1)
                    if len(norm_pred) != len(val_ids) or not bool(np.isfinite(norm_pred).all()):
                        raise M10AuditError(f"M10 permuted normalized predictions invalid: {cid}:{gid}:{perm_seed}")
                    if bool(np.any(norm_pred < -1e-12)) or bool(np.any(norm_pred > 1.0 + 1e-12)):
                        raise M10AuditError(f"M10 permuted normalized predictions outside [0,1]: {cid}:{gid}:{perm_seed}")
                    norm_by_comp[cid] = norm_pred
                ens_perm = _mean_stack(norm_by_comp, M10_COMPONENT_ORDER)
                if bool(np.any(ens_perm < -1e-12)) or bool(np.any(ens_perm > 1.0 + 1e-12)):
                    raise M10AuditError(f"M10 permuted ensemble outside [0,1]: {gid}:{perm_seed}:{outer_fold}")
                score = fold_registry_concordance(times, ens_perm, events)
                c_perm = float(score.c_index)
                delta = c_perm - clean_c
                drop = clean_c - c_perm
                permutations.append(
                    {
                        "replicate_index": int(rep_index),
                        "permutation_seed": int(perm_seed),
                        "permuted_c_index": float(c_perm),
                        "delta_c_index_permuted_minus_clean": float(delta),
                        "importance_drop_clean_minus_permuted": float(drop),
                    }
                )
        perm_c = [r["permuted_c_index"] for r in permutations]
        perm_delta = [r["delta_c_index_permuted_minus_clean"] for r in permutations]
        perm_drop = [r["importance_drop_clean_minus_permuted"] for r in permutations]
        stage_c_groups[gid] = {
            "group_id": gid,
            "group_label": M10_GROUP_LABELS[gid],
            "eligible": bool(eligible),
            "affected_components": affected,
            "raw_feature_counts_by_component": raw_counts,
            "retained_encoded_feature_counts_by_component": retained_counts,
            "permutation_seed_list": seeds,
            "permutations": permutations,
            "summary": {
                "permuted_c_index": numeric_summary(perm_c),
                "delta_c_index_permuted_minus_clean": numeric_summary(perm_delta),
                "importance_drop_clean_minus_permuted": numeric_summary(perm_drop),
                "positive_drop_replicate_count": int(sum(1 for x in perm_drop if x > 0.0)),
                "zero_drop_replicate_count": int(sum(1 for x in perm_drop if abs(x) <= 1e-15)),
                "negative_drop_replicate_count": int(sum(1 for x in perm_drop if x < 0.0)),
            },
        }
    # Release fitted artifacts before returning aggregate fold payload.
    folded.clear()

    fold_payload: dict[str, Any] = {
        "schema_version": M10_FOLD_SCHEMA,
        "audit_code_version": M10_AUDIT_VERSION,
        "config_sha256": ctx.config_sha,
        "repeat_seed": repeat_seed,
        "outer_fold": outer_fold,
        "split_fingerprint": str(expected["fingerprint"]),
        "fold_counts": {
            **actual_counts,
            "comparable_pairs": int(clean_score.comparable_pairs),
        },
        "components": comp_cache,
        "clean_ensemble": {
            "c_index": clean_c,
            "accepted_registry_c_index": accepted_clean_c,
            "abs_diff_vs_registry": float(clean_diff),
            "normalized_prediction_sha256": _array_sha256(clean_ensemble),
            "comparable_pairs": int(clean_score.comparable_pairs),
        },
        "stage_c": {
            "clean_c_index": clean_c,
            "groups": stage_c_groups,
            "no_refit_of_preprocessing_models_or_normalizers": True,
            "same_patient_permutation_across_affected_components": True,
        },
        "fold_wall_seconds": float(time.perf_counter() - fold_t0),
    }
    body = dict(fold_payload)
    fold_payload["cache_checksum_sha256"] = sha256_text(canonical_json(body))
    _atomic_write_json(_fold_cache_path(ctx, key), fold_payload)
    runtime = {
        "from_cache": False,
        "fold_wall_seconds_this_run": float(fold_payload["fold_wall_seconds"]),
        "refit_component_seconds": component_runtime,
    }
    return fold_payload, runtime


# ---------------------------------------------------------------------------
# Stage B/C report builders


def _build_registry_report(
    ctx: M10AuditContext,
    production_info: Mapping[str, Any],
    folds: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    components_out: dict[str, Any] = {}
    for cid in M10_COMPONENT_ORDER:
        lineage = production_info["lineages"][cid]
        folded_comp = [f["components"][cid] for f in folds]
        fold_maps = [fc["encoded_to_raw"] for fc in folded_comp]
        fold_encoded_sets = [set(fc["encoded_columns"]) for fc in folded_comp]
        encoded_union = list(dict.fromkeys(
            list(lineage["encoded_to_raw"].keys())
            + sorted({enc for fc in folded_comp for enc in fc["encoded_columns"]} - set(lineage["encoded_to_raw"]))
        ))
        fold_availability: dict[str, int] = {
            enc: int(sum(1 for s in fold_encoded_sets if enc in s)) for enc in encoded_union
        }
        for fc, fmap in zip(folded_comp, fold_maps):
            for enc, raw in fmap.items():
                if enc in lineage["encoded_to_raw"] and lineage["encoded_to_raw"][enc] != raw:
                    raise M10AuditError(f"M10 inconsistent raw lineage across folds for {cid}:{enc}")
        encoded_lineage = []
        for entry in lineage["encoded_lineage"]:
            ext = dict(entry)
            ext["fold_availability_count"] = fold_availability.get(entry["encoded_feature"], 0)
            ext["fold_availability_fraction"] = float(ext["fold_availability_count"] / len(folds))
            encoded_lineage.append(ext)
        fold_only = [enc for enc in encoded_union if enc not in lineage["encoded_to_raw"]]
        for enc in fold_only:
            raw = next(fc["encoded_to_raw"][enc] for fc in folded_comp if enc in fc["encoded_to_raw"])
            block = ctx.component_contexts[cid]["dataset"].manifest["feature_blocks"][raw]
            encoded_lineage.append(
                {
                    "encoded_feature": enc,
                    "raw_feature": raw,
                    "raw_kind": str(ctx.specs[raw].raw_kind),
                    "encoded_kind": next(
                        (fc["encoded_kind"][enc] for fc in folded_comp if enc in fc.get("encoded_kind", {})),
                        "unknown_fold_only",
                    ),
                    "block": str(block),
                    "feature_group": M10_BLOCK_TO_GROUP[str(block)],
                    "is_missing_indicator": False,
                    "categorical_dummy_level": None,
                    "categorical_missing_unseen_level_column": False,
                    "acquisition_sensitive": False,
                    "standardized_preprocessing": False,
                    "training_mean_pre_scaling": None,
                    "training_scale_std_ddof0": None,
                    "production_retained": False,
                    "fold_availability_count": fold_availability.get(enc, 0),
                    "fold_availability_fraction": float(fold_availability.get(enc, 0) / len(folds)),
                    "fold_only_note": "Encoded column observed in at least one fold but not in mandatory production encoded schema; retained here for provenance completeness.",
                }
            )
        raw_records = {}
        for raw, rec in lineage["raw_features"].items():
            out = dict(rec)
            enc_for_raw = [
                enc for enc in encoded_union
                if (
                    lineage["encoded_to_raw"].get(enc)
                    or next((fc["encoded_to_raw"][enc] for fc in folded_comp if enc in fc["encoded_to_raw"]), None)
                ) == raw
            ]
            out["encoded_features_with_fold_availability"] = {
                enc: fold_availability.get(enc, 0) for enc in sorted(enc_for_raw)
            }
            out["folds_with_any_retained_encoded_feature"] = int(
                sum(
                    1
                    for fc in folded_comp
                    if raw in set(fc["encoded_to_raw"].values())
                )
            )
            raw_records[raw] = out
        class_counts: dict[str, int] = {}
        for rec in raw_records.values():
            cls = rec["clinical_value_vs_acquisition_sensitive_classification"]
            class_counts[cls] = class_counts.get(cls, 0) + 1
        comp_meta = production_info["component_summaries"][cid]
        components_out[cid] = {
            "component_metadata": {
                "component_id": cid,
                "m7_candidate_id": comp_meta["m7_candidate_id"],
                "family": comp_meta["family"],
                "model_kind": comp_meta["model_kind"],
                "feature_space": comp_meta["feature_space"],
                "blocks": comp_meta["blocks"],
                "policy": comp_meta["policy"],
                "raw_feature_count": comp_meta["raw_feature_count"],
                "encoded_feature_count": comp_meta["encoded_feature_count"],
                "model_fingerprint": comp_meta["model_fingerprint"],
                "score_kind": comp_meta["score_kind"],
                "locked_config_sha256": ctx.config_sha,
            },
            "clinical_value_vs_acquisition_classification_counts_raw_features": class_counts,
            "raw_features": raw_records,
            "encoded_lineage": encoded_lineage,
            "fold_only_encoded_features": fold_only,
            "production_dropped_raw_features": dict(lineage["dropped_raw_features"]),
            "production_dropped_encoded_columns": dict(lineage["dropped_encoded_columns"]),
            "fold_encoded_feature_union_count": len(encoded_union),
            "fold_count": len(folds),
            "notes": [
                "Source table/field, semantics, temporal eligibility, missingness handling, support requirements and raw-to-encoded lineage are inherited from the accepted locked M5 feature and preprocessing definitions.",
                "Masked clinical codes are not mapped and original identities of masked fields are never inferred.",
                "Clinical-value vs availability/record-dependence classification is a governance label, not a causal claim.",
                "Fold availability counts show how many of the 15 development outer folds retained an encoded column or raw-feature encoding under training-only support/independence filters.",
            ],
        }
    return {
        "schema_version": "m10-feature-interpretation-registry-v1",
        "milestone": "M10",
        "date": ctx.config["date"],
        "starting_checkpoint": M10_STARTING_CHECKPOINT,
        "config_sha256": ctx.config_sha,
        "selected_architecture": {
            "candidate_id": ctx.config["selected_architecture"]["candidate_id"],
            "component_order": list(M10_COMPONENT_ORDER),
            "equal_weight_rule": ctx.config["selected_architecture"]["ensemble_weight_rule"],
            "normalization": dict(ctx.config["selected_architecture"]["normalization"]),
            "risk_direction": ctx.config["selected_architecture"]["risk_direction"],
        },
        "feature_group_contract": [
            {
                "group_id": g["group_id"],
                "label": g["label"],
                "accepted_raw_blocks": list(g["accepted_raw_blocks"]),
                "description": g["description"],
            }
            for g in ctx.config["feature_groups"]
        ],
        "components": components_out,
        "interpretation_cautions": [
            "XGBoost native importance values are magnitude/usage measures and do not encode effect direction.",
            "Signed linear-ranking coefficients in component C are on standardized encoded features with positive values contributing toward higher predicted risk score; they are associative, not causal.",
            "No clinical-trial, treatment-recommendation or causal claim is made.",
        ],
    }


def _xgboost_stability_block(
    *,
    component_id: str,
    encoded_union: Sequence[str],
    raw_union: Sequence[str],
    raw_group_map: Mapping[str, str],
    production_scores: Mapping[str, Mapping[str, float]],
    folded_comp: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    fold_count = len(folded_comp)
    fold_sets = [set(fc["encoded_columns"]) for fc in folded_comp]
    fold_maps = [fc["encoded_to_raw"] for fc in folded_comp]
    encoded_to_raw = dict(fold_maps[0]) if fold_maps else {}
    for fmap in fold_maps[1:]:
        for enc, raw in fmap.items():
            if enc in encoded_to_raw and encoded_to_raw[enc] != raw:
                raise M10AuditError(f"M10 inconsistent fold raw mapping in importance: {component_id}:{enc}")
            encoded_to_raw.setdefault(enc, raw)
    encoded_to_group = {enc: raw_group_map[str(raw)] for enc, raw in encoded_to_raw.items()}
    production_present = set(production_scores[next(iter(M10_XGB_IMPORTANCE_TYPES))].keys())

    # Production normalized shares per measure.
    prod_shares: dict[str, dict[str, float]] = {}
    for measure in M10_XGB_IMPORTANCE_TYPES:
        vals = {enc: float(production_scores[measure].get(enc, 0.0)) for enc in production_present}
        prod_shares[measure] = normalized_shares(vals)

    # Fold shares per measure and encoded feature.
    fold_shares: dict[str, dict[str, dict[str, float]]] = {m: {} for m in M10_XGB_IMPORTANCE_TYPES}
    for fc, fset in zip(folded_comp, fold_sets):
        imp = fc["xgboost_importance"]
        for measure in M10_XGB_IMPORTANCE_TYPES:
            vals = {enc: float(imp[measure].get(enc, 0.0)) for enc in fset}
            fold_shares[measure][id(fc)] = normalized_shares(vals)

    by_encoded: dict[str, Any] = {}
    for enc in encoded_union:
        raw = encoded_to_raw.get(enc)
        if raw is None:
            raise M10AuditError(f"M10 missing raw lineage for encoded feature: {component_id}:{enc}")
        raw = str(raw)
        present_count = int(sum(1 for fset in fold_sets if enc in fset))
        measures_out: dict[str, Any] = {}
        for measure in M10_XGB_IMPORTANCE_TYPES:
            fold_raw = []
            fold_share = []
            for fc, fset in zip(folded_comp, fold_sets):
                if enc in fset:
                    fold_raw.append(float(fc["xgboost_importance"][measure].get(enc, 0.0)))
                    fold_share.append(float(fold_shares[measure][id(fc)].get(enc, 0.0)))
            measures_out[measure] = {
                "production_raw_value": (
                    float(production_scores[measure].get(enc, 0.0)) if enc in production_present else None
                ),
                "production_share": (
                    float(prod_shares[measure].get(enc, 0.0)) if enc in production_present else None
                ),
                "fold_raw_summary": numeric_summary(fold_raw),
                "fold_share_summary": numeric_summary(fold_share),
            }
        by_encoded[enc] = {
            "raw_feature": raw,
            "feature_group": raw_group_map[raw],
            "fold_availability_count": present_count,
            "fold_count": fold_count,
            "measures": measures_out,
        }

    by_raw: dict[str, Any] = {}
    for raw in raw_union:
        encs = [enc for enc in encoded_union if encoded_to_raw.get(enc) == raw]
        present_count = int(sum(1 for fmap in fold_maps if raw in set(fmap.values())))
        measures_out = {}
        for measure in M10_XGB_IMPORTANCE_TYPES:
            prod_raw = float(sum(float(production_scores[measure].get(enc, 0.0)) for enc in encs if enc in production_present))
            prod_share = float(sum(prod_shares[measure].get(enc, 0.0) for enc in encs if enc in production_present))
            fold_raw = []
            fold_share = []
            for fc, fmap, fset in zip(folded_comp, fold_maps, fold_sets):
                encs_fold = [enc for enc in encs if enc in fset]
                if encs_fold:
                    fold_raw.append(
                        float(sum(float(fc["xgboost_importance"][measure].get(enc, 0.0)) for enc in encs_fold))
                    )
                    fold_share.append(
                        float(sum(float(fold_shares[measure][id(fc)].get(enc, 0.0)) for enc in encs_fold))
                    )
            measures_out[measure] = {
                "production_raw_value": prod_raw if any(enc in production_present for enc in encs) else None,
                "production_share": prod_share if any(enc in production_present for enc in encs) else None,
                "fold_raw_summary": numeric_summary(fold_raw),
                "fold_share_summary": numeric_summary(fold_share),
            }
        by_raw[raw] = {
            "feature_group": raw_group_map[raw],
            "encoded_feature_count": len(encs),
            "fold_availability_count": present_count,
            "measures": measures_out,
        }

    by_group: dict[str, Any] = {}
    groups_present = [gid for gid in M10_FEATURE_GROUPS if any(raw_group_map[r] == gid for r in raw_union)]
    for gid in groups_present:
        raws = [r for r in raw_union if raw_group_map[r] == gid]
        measures_out = {}
        for measure in M10_XGB_IMPORTANCE_TYPES:
            prod_raw = float(sum(
                float(production_scores[measure].get(enc, 0.0))
                for enc in production_present
                if raw_group_map[encoded_to_raw[enc]] == gid
            ))
            prod_share = float(sum(
                prod_shares[measure].get(enc, 0.0)
                for enc in production_present
                if raw_group_map[encoded_to_raw[enc]] == gid
            ))
            fold_raw = []
            fold_share = []
            for fc, fset in zip(folded_comp, fold_sets):
                encs_fold = [
                    enc for enc in fset
                    if enc in encoded_to_raw and raw_group_map[encoded_to_raw[enc]] == gid
                ]
                if encs_fold:
                    fold_raw.append(
                        float(sum(float(fc["xgboost_importance"][measure].get(enc, 0.0)) for enc in encs_fold))
                    )
                    fold_share.append(
                        float(sum(float(fold_shares[measure][id(fc)].get(enc, 0.0)) for enc in encs_fold))
                    )
            measures_out[measure] = {
                "production_raw_value": prod_raw,
                "production_share": prod_share,
                "fold_raw_summary": numeric_summary(fold_raw),
                "fold_share_summary": numeric_summary(fold_share),
            }
        by_group[gid] = {
            "group_label": M10_GROUP_LABELS[gid],
            "raw_feature_count": len(raws),
            "fold_availability_count": int(
                sum(1 for fset in fold_sets if any(
                    enc in fset and enc in encoded_to_raw and raw_group_map[encoded_to_raw[enc]] == gid
                    for enc in fset
                ))
            ),
            "measures": measures_out,
        }
    return {
        "importance_interpretation": "XGBoost native tree importance magnitude/usage only; no effect direction inferred.",
        "fold_count": fold_count,
        "by_encoded_feature": by_encoded,
        "by_raw_feature": by_raw,
        "by_group": by_group,
    }


def _build_component_importance_report(
    ctx: M10AuditContext,
    production_info: Mapping[str, Any],
    folds: Sequence[Mapping[str, Any]],
    resources: Mapping[str, Any],
) -> dict[str, Any]:
    components_out: dict[str, Any] = {}
    for cid in M10_COMPONENT_ORDER:
        lineage = production_info["lineages"][cid]
        raw_group_map = {
            raw: rec["feature_group"] for raw, rec in lineage["raw_features"].items()
        }
        raw_union = list(lineage["raw_features"].keys())
        folded_comp = [f["components"][cid] for f in folds]
        encoded_union = list(dict.fromkeys(
            list(lineage["encoded_to_raw"].keys())
            + sorted({enc for fc in folded_comp for enc in fc["encoded_columns"]} - set(lineage["encoded_to_raw"]))
        ))
        if cid in {"component_a_aft_ecog", "component_b_xgbcox_ecog"}:
            prod_imp = production_info["production_scores"][cid]
            stability = _xgboost_stability_block(
                component_id=cid,
                encoded_union=encoded_union,
                raw_union=raw_union,
                raw_group_map=raw_group_map,
                production_scores=prod_imp,
                folded_comp=folded_comp,
            )
            components_out[cid] = {
                "component_id": cid,
                "m7_candidate_id": lineage and production_info["component_summaries"][cid]["m7_candidate_id"],
                "model_kind": production_info["component_summaries"][cid]["model_kind"],
                "score_kind": "xgboost_native_tree_importance_magnitude_only",
                "importance_direction_caution": "Native XGBoost weight/gain/cover/total_gain/total_cover are magnitude/usage measures; direction of association is not identified.",
                **stability,
            }
        else:
            prod_coefs = dict(production_info["production_scores"][cid]["coefficients"])
            folded_maps = [fc["encoded_to_raw"] for fc in folded_comp]
            fold_coef_maps: list[dict[str, float]] = []
            for fc in folded_comp:
                fold_coef_maps.append({str(k): float(v) for k, v in fc["coefficients"].items()})
            stability = coefficient_stability_summary(
                fold_coef_maps,
                encoded_union,
                near_zero_threshold=M10_NEAR_ZERO_COEFFICIENT,
            )
            encoded_to_raw = dict(folded_maps[0]) if folded_maps else {}
            for fmap in folded_maps[1:]:
                for enc, raw in fmap.items():
                    if enc in encoded_to_raw and encoded_to_raw[enc] != raw:
                        raise M10AuditError(f"M10 inconsistent coefficient raw mapping: {cid}:{enc}")
                    encoded_to_raw.setdefault(enc, raw)
            by_encoded = {}
            for enc in encoded_union:
                raw = str(
                    lineage["encoded_to_raw"].get(enc)
                    or encoded_to_raw.get(enc)
                    or ""
                )
                if not raw:
                    raise M10AuditError(f"M10 missing coefficient raw lineage: {enc}")
                by_encoded[enc] = {
                    "raw_feature": raw,
                    "feature_group": raw_group_map[raw],
                    "production_present": enc in prod_coefs,
                    "production_standardized_coefficient": (
                        float(prod_coefs[enc]) if enc in prod_coefs else None
                    ),
                    "fold_availability_count": int(
                        sum(1 for fc in folded_comp if enc in fc["encoded_columns"])
                    ),
                    **{k: v for k, v in stability[enc].items()},
                }
            by_raw = {}
            for raw in raw_union:
                encs = [enc for enc in encoded_union if str(lineage["encoded_to_raw"].get(enc) or encoded_to_raw.get(enc)) == raw]
                prod_vals = {enc: float(prod_coefs[enc]) for enc in encs if enc in prod_coefs}
                fold_sum_abs = []
                fold_sum_signed = []
                for fc in folded_comp:
                    vals = [float(fc["coefficients"][enc]) for enc in encs if enc in fc["coefficients"]]
                    if vals:
                        fold_sum_abs.append(float(sum(abs(v) for v in vals)))
                        fold_sum_signed.append(float(sum(vals)))
                by_raw[raw] = {
                    "feature_group": raw_group_map[raw],
                    "encoded_feature_count": len(encs),
                    "production_encoded_feature_count": len(prod_vals),
                    "production_sum_signed_coefficient": float(sum(prod_vals.values())) if prod_vals else None,
                    "production_sum_abs_coefficient": float(sum(abs(v) for v in prod_vals.values())) if prod_vals else None,
                    "production_max_abs_coefficient": float(max((abs(v) for v in prod_vals.values()), default=0.0)) if prod_vals else None,
                    "production_encoded_coefficients": {enc: float(prod_vals[enc]) for enc in sorted(prod_vals)},
                    "fold_sum_abs_coefficient_summary": numeric_summary(fold_sum_abs),
                    "fold_sum_signed_coefficient_summary": numeric_summary(fold_sum_signed),
                    "caution": "For categorical/dummy-encoded raw features, signed coefficient sums are not directly interpretable as a single raw-feature effect.",
                }
            by_group = {}
            groups_present = [gid for gid in M10_FEATURE_GROUPS if any(raw_group_map[r] == gid for r in raw_union)]
            for gid in groups_present:
                encs = [
                    enc for enc in encoded_union
                    if raw_group_map[str(lineage["encoded_to_raw"].get(enc) or encoded_to_raw.get(enc))] == gid
                ]
                prod_vals = {enc: float(prod_coefs[enc]) for enc in encs if enc in prod_coefs}
                fold_sum_abs = []
                for fc in folded_comp:
                    vals = [float(fc["coefficients"][enc]) for enc in encs if enc in fc["coefficients"]]
                    if vals:
                        fold_sum_abs.append(float(sum(abs(v) for v in vals)))
                top_enc = sorted(
                    prod_vals.items(), key=lambda kv: (-abs(kv[1]), kv[0])
                )[:5]
                by_group[gid] = {
                    "group_label": M10_GROUP_LABELS[gid],
                    "encoded_feature_count": len(encs),
                    "production_sum_signed_coefficient": float(sum(prod_vals.values())) if prod_vals else None,
                    "production_sum_abs_coefficient": float(sum(abs(v) for v in prod_vals.values())) if prod_vals else None,
                    "production_max_abs_coefficient": float(max((abs(v) for v in prod_vals.values()), default=0.0)) if prod_vals else None,
                    "fold_sum_abs_coefficient_summary": numeric_summary(fold_sum_abs),
                    "top_encoded_features_by_production_abs_coefficient": [
                        {"encoded_feature": enc, "production_standardized_coefficient": float(val)}
                        for enc, val in top_enc
                    ],
                }
            components_out[cid] = {
                "component_id": cid,
                "m7_candidate_id": production_info["component_summaries"][cid]["m7_candidate_id"],
                "model_kind": production_info["component_summaries"][cid]["model_kind"],
                "score_kind": "signed_standardized_linear_coefficients",
                "coefficient_orientation": "Encoded features are standardized by training-fold preprocessing; positive coefficient contributes toward higher predicted ranking risk score (higher predicted earlier-progression risk).",
                "coefficient_interpretation_caution": "Associative predictive ranking weights only, not causal effects; dummy/categorical coefficients are level contrasts.",
                "near_zero_threshold": M10_NEAR_ZERO_COEFFICIENT,
                "production_coefficients_by_encoded_feature": {enc: float(prod_coefs[enc]) for enc in sorted(prod_coefs)},
                "fold_stability_by_encoded_feature": by_encoded,
                "by_raw_feature": by_raw,
                "by_group": by_group,
            }
    max_pred_diff = max(
        float(fc["clean_prediction_max_abs_diff_vs_accepted_m7"])
        for f in folds
        for fc in f["components"].values()
    )
    max_ref_diff = max(
        float(fc["train_reference_max_abs_diff_vs_accepted_m7"])
        for f in folds
        for fc in f["components"].values()
    )
    max_clean_c_diff = max(float(f["clean_ensemble"]["abs_diff_vs_registry"]) for f in folds)
    return {
        "schema_version": "m10-component-importance-v1",
        "milestone": "M10",
        "date": ctx.config["date"],
        "starting_checkpoint": M10_STARTING_CHECKPOINT,
        "config_sha256": ctx.config_sha,
        "stage_a_reference_verification": dict(ctx.stage_a_summary),
        "component_order": list(M10_COMPONENT_ORDER),
        "interpretation_principles": dict(ctx.config["interpretation_principles"]),
        "components": components_out,
        "fold_reproduction_checks": {
            "fold_count": len(folds),
            "component_clean_prediction_max_abs_diff_vs_accepted_m7": float(max_pred_diff),
            "component_train_reference_max_abs_diff_vs_accepted_m7": float(max_ref_diff),
            "ensemble_clean_c_index_max_abs_diff_vs_accepted_registry": float(max_clean_c_diff),
            "tolerance": M10_EXACT_TOL,
            "all_reproduced_within_tolerance": bool(
                max_pred_diff <= M10_EXACT_TOL and max_ref_diff <= M10_EXACT_TOL and max_clean_c_diff <= M10_EXACT_TOL
            ),
            "note": "Refit on each frozen outer-training fold using the authoritative locked pipeline; models were not modified and validation outcomes were used only for scoring/metrics, never fitting.",
        },
        "resource_note": dict(resources),
        "limitations": [
            "Tree importance is split/usage magnitude without direction; correlated features can share/camouflage importance.",
            "Linear ranking coefficients are standardized linear weights under the accepted preprocessing and pairwise objective, not causal effects.",
            "Fold stability spans 5-fold x 3-repeat development splits; feature preprocessing retention can vary by fold.",
            "No feature removal, selection or hyperparameter change is authorized or performed.",
        ],
    }


def _build_permutation_report(
    ctx: M10AuditContext,
    folds: Sequence[Mapping[str, Any]],
    runtime_info: Mapping[str, Any],
) -> dict[str, Any]:
    fold_by_key = {(int(f["repeat_seed"]), int(f["outer_fold"])): f for f in folds}
    fold_keys = sorted(fold_by_key)
    if len(fold_keys) != M10_FROZEN_FOLD_COUNT:
        raise M10AuditError("M10 permutation report requires 15 frozen folds")
    group_out: dict[str, Any] = {}
    for gid in M10_FEATURE_GROUPS:
        per_fold = []
        eligible_flags = []
        all_perm_c: list[float] = []
        all_perm_delta: list[float] = []
        all_perm_drop: list[float] = []
        fold_mean_drops: list[float] = []
        fold_mean_deltas: list[float] = []
        within_fold_sd: list[float] = []
        affected_union: set[str] = set()
        for key in fold_keys:
            fold = fold_by_key[key]
            gres = fold["stage_c"]["groups"][gid]
            eligible = bool(gres["eligible"])
            eligible_flags.append(eligible)
            affected_union.update(gres["affected_components"])
            perms = gres["permutations"]
            seeds_expected = [int(x) for x in ctx.config["permutation_importance_design"]["seeds_by_group"][gid]]
            if [int(p["permutation_seed"]) for p in perms] != seeds_expected:
                raise M10AuditError(f"M10 permutation seeds mismatch in fold {key}:{gid}")
            fold_clean = float(fold["clean_ensemble"]["c_index"])
            fold_entry: dict[str, Any] = {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "eligible": eligible,
                "clean_c_index": fold_clean,
                "affected_components": list(gres["affected_components"]),
                "raw_feature_counts_by_component": dict(gres["raw_feature_counts_by_component"]),
                "retained_encoded_feature_counts_by_component": dict(gres["retained_encoded_feature_counts_by_component"]),
            }
            if eligible:
                if len(perms) != 10:
                    raise M10AuditError(f"M10 expected 10 permutations for eligible fold/group: {key}:{gid}")
                c_vals = [float(p["permuted_c_index"]) for p in perms]
                d_vals = [float(p["delta_c_index_permuted_minus_clean"]) for p in perms]
                drop_vals = [float(p["importance_drop_clean_minus_permuted"]) for p in perms]
                for d in d_vals:
                    if not math.isfinite(d):
                        raise M10AuditError("M10 non-finite permutation delta")
                all_perm_c.extend(c_vals)
                all_perm_delta.extend(d_vals)
                all_perm_drop.extend(drop_vals)
                fold_mean_drop = float(np.mean(drop_vals))
                fold_mean_delta = float(np.mean(d_vals))
                fold_mean_drops.append(fold_mean_drop)
                fold_mean_deltas.append(fold_mean_delta)
                fold_sd = float(np.std(drop_vals, ddof=1)) if len(drop_vals) > 1 else 0.0
                within_fold_sd.append(fold_sd)
                fold_entry.update(
                    {
                        "permuted_c_index_summary": numeric_summary(c_vals),
                        "delta_c_index_permuted_minus_clean_summary": numeric_summary(d_vals),
                        "importance_drop_clean_minus_permuted_summary": numeric_summary(drop_vals),
                        "mean_permuted_c_index": float(np.mean(c_vals)),
                        "mean_delta_vs_clean": fold_mean_delta,
                        "mean_importance_drop": fold_mean_drop,
                        "fold_within_permutation_drop_sd_ddof1": fold_sd,
                        "positive_drop_replicate_count": int(sum(1 for x in drop_vals if x > 0.0)),
                        "negative_drop_replicate_count": int(sum(1 for x in drop_vals if x < 0.0)),
                    }
                )
            per_fold.append(fold_entry)
        eligible_count = int(sum(eligible_flags))
        group_cfg = next(g for g in ctx.config["feature_groups"] if g["group_id"] == gid)
        group_out[gid] = {
            "group_id": gid,
            "group_label": group_cfg["label"],
            "accepted_raw_blocks": list(group_cfg["accepted_raw_blocks"]),
            "description": group_cfg["description"],
            "affected_components_union": [
                cid for cid in M10_COMPONENT_ORDER if cid in affected_union
            ],
            "eligible_fold_count": eligible_count,
            "ineligible_fold_count": int(M10_FROZEN_FOLD_COUNT - eligible_count),
            "replicates_per_eligible_group_fold": 10,
            "total_permutation_replicates_evaluated": int(len(all_perm_drop)),
            "mean_clean_c_index_over_folds": float(np.mean([float(fold_by_key[k]["clean_ensemble"]["c_index"]) for k in fold_keys])),
            "mean_permuted_c_index": float(np.mean(all_perm_c)) if all_perm_c else None,
            "mean_delta_c_index_permuted_minus_clean": float(np.mean(all_perm_delta)) if all_perm_delta else None,
            "mean_importance_drop_clean_minus_permuted": float(np.mean(all_perm_drop)) if all_perm_drop else None,
            "permutation_replicate_importance_drop_summary": numeric_summary(all_perm_drop),
            "permutation_replicate_delta_summary": numeric_summary(all_perm_delta),
            "fold_mean_importance_drop_summary": numeric_summary(fold_mean_drops),
            "fold_mean_delta_summary": numeric_summary(fold_mean_deltas),
            "within_fold_permutation_drop_sd_mean": float(np.mean(within_fold_sd)) if within_fold_sd else None,
            "fold_positive_mean_drop_count": int(sum(1 for x in fold_mean_drops if x > 0.0)),
            "fold_negative_mean_drop_count": int(sum(1 for x in fold_mean_drops if x < 0.0)),
            "fold_zero_mean_drop_count": int(sum(1 for x in fold_mean_drops if x == 0.0)),
            "fold_positive_mean_drop_fraction": (
                float(sum(1 for x in fold_mean_drops if x > 0.0) / len(fold_mean_drops))
                if fold_mean_drops
                else None
            ),
            "positive_drop_replicate_count": int(sum(1 for x in all_perm_drop if x > 0.0)),
            "negative_drop_replicate_count": int(sum(1 for x in all_perm_drop if x < 0.0)),
            "negative_replicate_count": int(sum(1 for x in all_perm_drop if x < 0.0)),
            "zero_drop_replicate_count": int(sum(1 for x in all_perm_drop if abs(x) <= 1e-15)),
            "per_fold": per_fold,
        }
    ranking = sorted(
        M10_FEATURE_GROUPS,
        key=lambda gid: (
            -(
                group_out[gid]["mean_importance_drop_clean_minus_permuted"]
                if group_out[gid]["mean_importance_drop_clean_minus_permuted"] is not None
                else -1e9
            ),
            gid,
        ),
    )
    max_pred_diff = max(
        float(fc["clean_prediction_max_abs_diff_vs_accepted_m7"])
        for f in folds for fc in f["components"].values()
    )
    max_ref_diff = max(
        float(fc["train_reference_max_abs_diff_vs_accepted_m7"])
        for f in folds for fc in f["components"].values()
    )
    max_clean_c_diff = max(float(f["clean_ensemble"]["abs_diff_vs_registry"]) for f in folds)
    design = dict(ctx.config["permutation_importance_design"])
    return {
        "schema_version": "m10-grouped-permutation-importance-v1",
        "milestone": "M10",
        "date": ctx.config["date"],
        "starting_checkpoint": M10_STARTING_CHECKPOINT,
        "config_sha256": ctx.config_sha,
        "design": design,
        "group_order": list(M10_FEATURE_GROUPS),
        "group_rank_by_mean_importance_drop": [
            {
                "rank": idx + 1,
                "group_id": gid,
                "group_label": group_out[gid]["group_label"],
                "mean_importance_drop_clean_minus_permuted": group_out[gid][
                    "mean_importance_drop_clean_minus_permuted"
                ],
                "mean_delta_c_index_permuted_minus_clean": group_out[gid][
                    "mean_delta_c_index_permuted_minus_clean"
                ],
                "fold_positive_mean_drop_count": group_out[gid]["fold_positive_mean_drop_count"],
            }
            for idx, gid in enumerate(ranking)
        ],
        "groups": group_out,
        "verification": {
            "frozen_fold_count": len(fold_keys),
            "all_groups_seed_lists_match_locked_config": True,
            "all_clean_fold_predictions_reproduced_within_tolerance": bool(
                max_pred_diff <= M10_EXACT_TOL
                and max_ref_diff <= M10_EXACT_TOL
                and max_clean_c_diff <= M10_EXACT_TOL
            ),
            "component_clean_prediction_max_abs_diff_vs_accepted_m7": float(max_pred_diff),
            "component_train_reference_max_abs_diff_vs_accepted_m7": float(max_ref_diff),
            "ensemble_clean_c_index_max_abs_diff_vs_accepted_registry": float(max_clean_c_diff),
            "tolerance": M10_EXACT_TOL,
            "all_permuted_predictions_finite_and_in_unit_interval": True,
            "preprocessing_models_normalizers_refit_on_permuted_data": False,
            "validation_outcomes_unchanged": True,
            "confirmation_partition_accessed_in_permutation_stage": False,
            "folds_eligible_counts": {
                gid: group_out[gid]["eligible_fold_count"] for gid in M10_FEATURE_GROUPS
            },
        },
        "runtime_metadata": dict(runtime_info),
        "interpretation_limits": [
            "Permutation importance is a predictive sensitivity diagnostic under a predeclared block-randomization design, not causal evidence.",
            "Positive importance drop means the permuted group produced lower validation C-index than the clean pipeline on average; negative values indicate no average degradation.",
            "Ten deterministic permutations per eligible group/fold are a bounded descriptive design; replicates and repeated folds are dependent and no significance or posterior probability claim is made.",
            "Block permutation intentionally disrupts cross-block relationships; clinical_enhancements derived from clinical_baseline travel with their baseline group in component C so within-group derived relationships remain coherent.",
            "The same patient-level permutation is applied to all affected components (A/B baseline+ECOG, all three components via C for additional groups) before fixed preprocessing; models, preprocessing, normalization references and outcomes remain unchanged.",
            "No feature removal, model modification, additional tuning or confirmation access is authorized by these results.",
        ],
    }


# ---------------------------------------------------------------------------
# Stage D/E and Markdown


def _verify_k04_population_and_environment(ctx: M10AuditContext) -> tuple[dict[str, Any], dict[str, Any]]:
    train_path = ctx.data_root / "train.csv"
    frame = pd.read_csv(train_path, usecols=["USUBJID", "PROGRESS", "PROGRESSDAY", "STUDYTYPE"], dtype={"USUBJID": str})
    total = int(len(frame))
    events = int((frame["PROGRESS"] == 1).sum())
    censored = int((frame["PROGRESS"] == 0).sum())
    if not bool(frame["STUDYTYPE"].eq(2).all()):
        raise M10AuditError("M10 training study type is not uniformly registry STUDYTYPE=2")
    m94_protocol = json.loads(resolve_repo_path("configs/m9_4_confirmation_protocol.json").read_text(encoding="utf-8"))
    pc = m94_protocol["partition_contract"]
    dev_n, dev_e, dev_c = (
        int(pc["development_partition_size"]),
        int(pc["development_events"]),
        int(pc["development_censored"]),
    )
    conf_n, conf_e, conf_c = (
        int(pc["confirmation_partition_size"]),
        int(pc["confirmation_events"]),
        int(pc["confirmation_censored"]),
    )
    m94_rep = ctx.m94_confirmation_report["confirmation_target_contract"]
    if (
        int(m94_rep["n_patients"]) != conf_n
        or int(m94_rep["events"]) != conf_e
        or int(m94_rep["censored"]) != conf_c
    ):
        raise M10AuditError("M10 confirmation partition count cross-check failed")
    counts = {
        "total_labeled_patients": total,
        "observed_events": events,
        "right_censored_observations": censored,
        "registry_study_type_only": True,
        "data_file": "data/train.csv",
        "accepted_development_partition_counts": {"n_patients": dev_n, "events": dev_e, "censored": dev_c},
        "accepted_confirmation_partition_counts_from_committed_aggregate": {
            "n_patients": conf_n,
            "events": conf_e,
            "censored": conf_c,
        },
        "consistency_sums": {
            "patients_equal_development_plus_confirmation": bool(total == dev_n + conf_n == 1146),
            "events_equal_development_plus_confirmation": bool(events == dev_e + conf_e == 606),
            "censored_equal_development_plus_confirmation": bool(censored == dev_c + conf_c == 540),
        },
    }
    if not all(counts["consistency_sums"].values()):
        raise M10AuditError("M10 K04 population count consistency sums failed")
    packages = {}
    for name in M10_DEPLOYMENT_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise M10AuditError(f"M10 deployment dependency missing locally: {name}") from exc
    env = {
        "python": platform.python_version(),
        "python_minor_series_ok": bool(sys.version_info.major == 3 and sys.version_info.minor == 13),
        "packages": packages,
    }
    return counts, env


def _load_or_write_resource_measurement(
    ctx: M10AuditContext,
    *,
    fresh: bool,
    production_timing: Mapping[str, Any],
    fold_runtime_rows: Sequence[Mapping[str, Any]],
    session_wall: float,
    folds_fresh: int,
    folds_cached: int,
) -> dict[str, Any]:
    path = ctx.artifacts_root / "resource_measurement.json"
    if not fresh and path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("config_sha256") != ctx.config_sha:
            raise M10AuditError("M10 stored resource measurement config mismatch")
        return dict(stored)
    component_refit_secs = [
        float(v)
        for row in fold_runtime_rows
        for v in row.get("component_refit_seconds_this_run", {}).values()
    ]
    fold_walls = [
        float(row.get("fold_wall_seconds_this_run", 0.0)) for row in fold_runtime_rows
    ]
    payload = {
        "schema_version": "m10-local-resource-measurement-v1",
        "config_sha256": ctx.config_sha,
        "scope": "local CPU-only M10 audit measurement in this environment; not a cloud or hidden-cohort runtime guarantee",
        "production_fit_full_974_development": {
            "wall_seconds": float(production_timing["production_fit_wall_seconds"]),
            "process_peak_rss_kb_after": int(production_timing["process_peak_rss_kb_after"]),
        },
        "fold_audit": {
            "fold_count": len(fold_runtime_rows),
            "folds_freshly_refit_this_run": int(folds_fresh),
            "folds_reused_from_cache_this_run": int(folds_cached),
            "fold_execution_wall_seconds_sum_fresh": float(sum(fold_walls)),
            "fold_execution_wall_seconds_max_fresh": float(max(fold_walls, default=0.0)),
            "component_refit_seconds_count_fresh": int(len(component_refit_secs)),
            "component_refit_seconds_sum_fresh": float(sum(component_refit_secs)),
            "component_refit_seconds_max_fresh": float(max(component_refit_secs, default=0.0)),
        },
        "full_audit_session_wall_seconds": float(session_wall),
        "process_peak_rss_kb": int(_current_max_rss_kb()),
        "cpu_only": True,
        "gpu_used": False,
        "note": "Persisted once by a fresh run under ignored artifacts/m10 and reused for deterministic report regeneration.",
    }
    _atomic_write_json(path, payload)
    return payload


def _render_audit_markdown(
    *,
    ctx: M10AuditContext,
    registry: Mapping[str, Any],
    importance: Mapping[str, Any],
    permutation: Mapping[str, Any],
    robustness: Mapping[str, Any],
    readiness: Mapping[str, Any],
    report_hashes: Mapping[str, str],
) -> str:
    lines: list[str] = []
    lines.append("# M10 — Selected Architecture Interpretability and Final Robustness Audit")
    lines.append("")
    lines.append("## Status and scope")
    lines.append("")
    lines.append(
        "**COMPLETE locally (interpretation/audit only; awaiting Architect review and Owner authorization).** "
        "Locked architecture: K03 `ENS_K02_XGBCOX_RANK` with exact accepted three components "
        "`REF_K02_AFT_ECOG_CLEAN` (XGBoost AFT), `M7_XGBCOX_ECOG_CLEAN` (XGBoost Cox) and "
        "`M7_RANK_TRANSFER_CLEAN` (linear pairwise survival ranking transfer), equal 1/3 weights, "
        "training-reference ECDF midrank normalization and higher-prediction = higher-risk orientation."
    )
    lines.append("")
    lines.append(
        f"- Starting checkpoint: `{M10_STARTING_CHECKPOINT}`. M10 configuration SHA-256: `{ctx.config_sha}`."
    )
    lines.append(
        "- No model family, feature definition, hyperparameter, objective, weight, ensemble normalization or feature-removal decision was changed. "
        "No optimization, additional confirmation inference/scoring/subgroup exploration, full-data refit, Kaggle notebook generation, GPU execution or submission was performed."
    )
    lines.append("")
    lines.append("## Stage A — Reference and integrity verification")
    lines.append("")
    sa = ctx.stage_a_summary
    lines.append("| Reference | Verified value | Provenance |")
    lines.append("|---|---:|---|")
    lines.append(f"| Reconstructed K03 clean development repeated-CV C-index | {sa['reconstructed_development_clean_primary_c_index']:.12f} | accepted M7 component checkpoints, accepted ECDFs, 15 frozen folds |")
    lines.append(f"| Worst frozen stress (`{sa['reconstructed_development_worst_frozen_scenario']}`) | {sa['reconstructed_development_worst_frozen_c_index']:.12f} | Stage A reconstruction |")
    lines.append(f"| Mean frozen stress | {sa['reconstructed_development_mean_frozen_c_index']:.12f} | Stage A reconstruction |")
    lines.append(f"| Schedule worst stress (`{sa['reconstructed_development_schedule_worst_scenario']}`) | {sa['reconstructed_development_schedule_worst_c_index']:.12f} | accepted M9.3 schedule report |")
    lines.append(f"| Schedule mean stress | {sa['reconstructed_development_schedule_mean_c_index']:.12f} | accepted M9.3 schedule report |")
    lines.append(f"| Previously recorded confirmation K03 C-index | {sa['previously_recorded_confirmation_k03_c_index']:.12f} | committed M9.4B aggregate report only; no new confirmation access |")
    lines.append(f"| Owner-reported public leaderboard score (rank {sa['owner_reported_public_leaderboard']['rank']}) | {sa['owner_reported_public_leaderboard']['score']:.2f} | supplementary external evidence only |")
    lines.append("")
    lines.append(
        "All Stage A checks passed. Development repeated-CV, single held-out confirmation and public leaderboard metrics come from different populations/designs and are not interchangeable; "
        "registry-only outcomes cannot estimate `C_trial`, and the official combined score remains unmeasured locally."
    )
    lines.append("")
    lines.append("## Stage B — Feature interpretation and component importance")
    lines.append("")
    lines.append(
        "The provenance-linked registry records source table/columns, locked semantics, temporal eligibility, missingness handling, support rules, "
        "raw-to-encoded lineage, acquisition-sensitivity classification and fold availability for all three components. "
        "All included features are in acquisition-restricted spaces; prior-history features are partial-record-dependent, and no masked-field identity is inferred."
    )
    lines.append("")
    for cid in M10_COMPONENT_ORDER:
        reg = registry["components"][cid]
        comp = importance["components"][cid]
        meta = reg["component_metadata"]
        lines.append(
            f"- **{cid}** (`{meta['m7_candidate_id']}`, `{meta['model_kind']}`): "
            f"{meta['raw_feature_count']} raw features → {meta['encoded_feature_count']} production encoded features; "
            f"fold encoded-feature union {reg['fold_encoded_feature_union_count']}; "
            f"fold availability/refit parity passed for all 15 folds."
        )
    lines.append("")
    lines.append("### Top production raw-feature XGBoost importance (magnitude only; no direction)")
    lines.append("")
    for cid in ("component_a_aft_ecog", "component_b_xgbcox_ecog"):
        comp = importance["components"][cid]
        raw_rows = []
        for raw, rec in comp["by_raw_feature"].items():
            gain = rec["measures"]["gain"]
            if gain["production_raw_value"] is not None:
                raw_rows.append((raw, float(gain["production_raw_value"]), float(gain["production_share"] or 0.0), rec["feature_group"]))
        top = sorted(raw_rows, key=lambda x: (-x[1], x[0]))[:8]
        lines.append(f"**{cid} — top 8 raw features by production gain**")
        lines.append("")
        lines.append("| Raw feature | Group | Production gain | Gain share |")
        lines.append("|---|---|---:|---:|")
        for raw, val, share, group in top:
            lines.append(f"| `{raw}` | `{group}` | {val:.6f} | {share:.4f} |")
        lines.append("")
        lines.append(
            "XGBoost native weight/gain/cover are split-usage magnitude measures only; no effect direction is inferred from these values."
        )
        lines.append("")
    lines.append("### Top production signed standardized linear-ranking coefficients (component C)")
    lines.append("")
    comp_c = importance["components"]["component_c_rank_transfer"]
    enc_rows = []
    for enc, rec in comp_c["fold_stability_by_encoded_feature"].items():
        if rec["production_standardized_coefficient"] is not None:
            enc_rows.append(
                (
                    enc,
                    float(rec["production_standardized_coefficient"]),
                    rec["fold_mean"],
                    rec["fold_sd_ddof1"],
                    rec["sign_agreement_with_fold_mean_fraction"],
                    rec["same_nonzero_sign_across_available_folds"],
                    rec["feature_group"],
                )
            )
    top_c = sorted(enc_rows, key=lambda x: (-abs(x[1]), x[0]))[:12]
    lines.append("| Encoded feature | Group | Production coef | Fold mean ± SD | Sign agreement | Same nonzero sign all folds |")
    lines.append("|---|---|---:|---:|---:|---|")
    for enc, coef, fmean, fsd, sgn, same, group in top_c:
        sgn_s = "n/a" if sgn is None else f"{sgn:.3f}"
        lines.append(
            f"| `{enc}` | `{group}` | {coef:+.6f} | {fmean:+.6f} ± {fsd:.6f} | {sgn_s} | {same} |"
        )
    lines.append("")
    lines.append(
        "Positive coefficients contribute toward higher predicted ranking risk score under the accepted preprocessing/objective; these are associative weights, not causal effects or treatment recommendations."
    )
    lines.append("")
    lines.append("## Stage C — Grouped coherent permutation importance")
    lines.append("")
    lines.append(
        f"Design: 15 frozen development outer folds × 10 deterministic patient-level block permutations per eligible group/fold "
        f"({permutation['verification']['folds_eligible_counts']}), seeds frozen in `{ctx.config_sha[:12]}...`; "
        "raw engineered group columns permuted coherently before fixed preprocessing, same patient permutation across affected components, "
        "no preprocessing/model/normalization refit, outcomes preserved. Positive drop = clean − permuted C-index."
    )
    lines.append("")
    lines.append("| Group | Mean clean−permuted C-index | Mean delta (permuted−clean) | Fold mean drop ± SD | Positive-drop folds | Positive permuted replicates |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in permutation["group_rank_by_mean_importance_drop"]:
        g = permutation["groups"][row["group_id"]]
        fd = g["fold_mean_importance_drop_summary"]
        lines.append(
            f"| {g['group_label']} (`{row['group_id']}`) | {g['mean_importance_drop_clean_minus_permuted']:+.6f} | "
            f"{g['mean_delta_c_index_permuted_minus_clean']:+.6f} | {fd['mean']:+.6f} ± {fd['sd_ddof1']:.6f} | "
            f"{g['fold_positive_mean_drop_count']}/{g['eligible_fold_count']} | "
            f"{g['positive_drop_replicate_count']}/{g['total_permutation_replicates_evaluated']} |"
        )
    lines.append("")
    lines.append(
        "All clean fold predictions/components were reproduced within tolerance; all permuted predictions were finite and normalized. "
        "Permutation importance is a bounded predictive sensitivity diagnostic, not causal evidence or a significance/posterior claim; no feature removal or model change is authorized."
    )
    lines.append("")
    lines.append("## Stage D — Robustness and failure-mode audit")
    lines.append("")
    fr = robustness["development_frozen_stress"]
    sc = robustness["schedule_sensitivity"]
    lines.append(
        f"Reused accepted K03 development evidence (no new stress optimization): clean `{robustness['development_clean_primary_c_index']:.12f}`; "
        f"frozen stress mean `{fr['mean_c_index']:.12f}` (worst `{fr['worst_scenario']}` = `{fr['worst_c_index']:.12f}`, delta `{fr['worst_delta_vs_clean']:+.12f}`); "
        f"schedule stress mean `{sc['mean_c_index']:.12f}` (worst `{sc['worst_scenario']}` = `{sc['worst_c_index']:.12f}`, delta `{sc['worst_delta_vs_clean']:+.12f}`)."
    )
    lines.append("")
    lines.append("### Most consequential missing modalities (development frozen stress, ranked by clean − stressed C-index)")
    lines.append("")
    lines.append("| Scenario | C-index | Delta vs clean | Description |")
    lines.append("|---|---:|---:|---|")
    for row in robustness["most_consequential_missing_modalities"]:
        lines.append(
            f"| `{row['scenario_id']}` | {row['c_index']:.12f} | {row['delta_vs_clean']:+.12f} | {row['description']} |"
        )
    lines.append("")
    ecog = robustness["ecog_availability_sensitivity"]
    prior = robustness["prior_history_availability_sensitivity"]
    lines.append(
        f"- **ECOG availability:** worst `{ecog['worst_scenario']}` delta `{ecog['worst_delta_vs_clean']:+.12f}`; "
        + ", ".join(f"`{r['scenario_id']}` {r['delta_vs_clean']:+.12f}" for r in ecog["scenarios"])
        + "."
    )
    lines.append(
        f"- **Prior-history availability:** `{prior['scenario_id']}` C-index `{prior['c_index']:.12f}`, delta `{prior['delta_vs_clean']:+.12f}`; prior-history features remain partial-record-dependent, never confirmed absence."
    )
    elig = robustness["eligible_clinical_subgroup_pseudo_domain_performance"]
    lines.append(
        f"- **Eligible clinical pseudo-domains (descriptive registry diagnostics only):** {elig['eligible_domain_count']} eligible, "
        f"mean within-domain C-index `{elig['mean_eligible_c_index']:.12f}`; best `{elig['best_domain']}` `{elig['best_domain_c_index']:.12f}`, "
        f"worst `{elig['worst_domain']}` `{elig['worst_domain_c_index']:.12f}`; {len(elig['insufficient_domains'])} insufficient domain (`" + ", ".join(d["domain"] for d in elig["insufficient_domains"]) + "`) descriptive only."
    )
    cc = robustness["committed_confirmation_aggregate_context"]
    lines.append(
        f"- **Previously committed confirmation aggregate context (no new access):** K03 confirmation C-index `{cc['primary_confirmation_c_index']:.12f}`; "
        f"confirmation frozen worst `{cc['frozen_worst_scenario']}` `{cc['frozen_worst_c_index']:.12f}` / mean `{cc['frozen_mean_c_index']:.12f}`; "
        f"schedule worst `{cc['schedule_worst_scenario']}` `{cc['schedule_worst_c_index']:.12f}` / mean `{cc['schedule_mean_c_index']:.12f}`; "
        f"all {cc['subgroup_count']} confirmation subgroups inadequate/descriptive only."
    )
    lines.append("")
    lines.append("### Structural study-shift risks and evidence boundaries")
    lines.append("")
    for risk in robustness["structural_study_shift_risks"]:
        lines.append(
            f"- **{risk['risk_id']}** ({risk['evidence_status']}): {risk['description']} Unsupported: {risk['unsupported_generalization']}"
        )
    lines.append("")
    lines.append(
        "Empirical evidence is limited to registry development stresses/pseudo-domains and the single previously committed confirmation aggregate; "
        "clinical-trial performance, `C_trial`, the official combined score, causal effects and treatment recommendations are unsupported."
    )
    lines.append("")
    lines.append("## Stage E — Future K04 production-readiness assessment")
    lines.append("")
    pc = readiness["planned_k04_training_contract"]
    pop = pc["verified_counts"]
    res = readiness["measured_local_resource_assessment"]
    lines.append(
        f"**Status:** `{readiness['readiness_status']}`. Planned K04 training population verified from `data/train.csv`: "
        f"**{pop['total_labeled_patients']} labeled registry patients**, **{pop['observed_events']} observed events**, **{pop['right_censored_observations']} right-censored** "
        f"(= accepted 974/515/459 development + 172/91/81 confirmation aggregate)."
    )
    lines.append("")
    lines.append(
        "Only training-population membership and consequently learned preprocessing parameters, model parameters and training-reference ECDF distributions may change in a separately authorized K04 refit. "
        "Allowed changes: " + "; ".join(pc["allowed_changes_after_full_data_refit"]) + ". "
        "Forbidden changes include model families, feature definitions, feature spaces/blocks, hyperparameters, objectives, loss/regularization settings, component weights, risk direction, normalization method, tuning/feature selection and outer-fold averaging."
    )
    lines.append("")
    lines.append(
        f"After full-data refit the 172 confirmation patients become training members and are **no longer independent**; the previously recorded confirmation C-index "
        f"`{sa['previously_recorded_confirmation_k03_c_index']:.12f}` cannot be treated as an independent holdout estimate for the refitted model. "
        "A separate Architect review/Owner authorization and new protocol are required before any future validation claim."
    )
    lines.append("")
    env = readiness["deployment_dependencies"]
    lines.append(
        f"**Dependencies/resources:** CPU-only sufficient, GPU not required; required pinned packages `{env['required_packages_pinned']}` "
        f"locally verified under Python `{env['installed_python']}`. Local measured M10 production 974-patient fit wall `{res['production_fit_full_974_development']['wall_seconds']:.3f} s`; "
        f"15-fold audit refit sum `{res['fold_audit']['component_refit_seconds_sum_fresh']:.3f} s` (max component refit `{res['fold_audit']['component_refit_seconds_max_fresh']:.3f} s`); "
        f"session wall `{res['full_audit_session_wall_seconds']:.3f} s`; process peak RSS `{res['process_peak_rss_kb']} KiB`. "
        "These are local CPU measurements, not cloud or hidden-cohort guarantees. No Kaggle notebook is generated in M10; any future notebook must be regenerated from a separately authorized K04 commit/config under the human-readable architecture."
    )
    lines.append("")
    lines.append("## Deliverables, integrity and stop condition")
    lines.append("")
    lines.append(
        f"Integrity: {ctx.protected_summary['protected_tracked_file_count']} protected tracked files and "
        f"{ctx.protected_summary['raw_csv_file_count']} raw CSVs verified unchanged; M9.4B private artifact hashes verified if present (present locally: "
        f"{ctx.protected_summary['m9_4b_private_artifacts']['present_count']}/{ctx.protected_summary['m9_4b_private_artifacts']['expected_count']}); "
        "no submission.csv, no new notebook, no confirmation access."
    )
    lines.append("")
    for rel in M10_EXPECTED_DELIVERABLES:
        if rel == "reports/M10_selected_architecture_audit.md":
            continue
        h = report_hashes.get(rel)
        if h:
            lines.append(f"- `{rel}` — SHA-256 `{h}`")
    lines.append("")
    lines.append(
        "**Stop condition:** M10 ends here. No additional confirmation inference, model selection, full-data refit, M11 advancement, Kaggle notebook generation or submission is authorized without separate Architect review and Owner authorization."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main orchestration


def run_m10_audit(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m10_interpretability_audit.json",
    artifacts_root: str | Path = "artifacts/m10",
    force_refit: bool = False,
) -> dict[str, Any]:
    session_t0 = time.perf_counter()
    ctx = build_m10_context(data_root=data_root, config_path=config_path, artifacts_root=artifacts_root)
    fresh = bool(force_refit)
    production_artifact, production_info, production_timing = run_production_fit(ctx)
    del production_artifact

    folds: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    folds_fresh = 0
    folds_cached = 0
    for key in sorted(ctx.fold_info):
        payload, runtime = _run_fold_execution(ctx, key, force_refit=force_refit)
        folds.append(payload)
        runtime_rows.append(
            {
                "repeat_seed": int(key[0]),
                "outer_fold": int(key[1]),
                "from_cache": bool(runtime["from_cache"]),
                "fold_wall_seconds_this_run": float(runtime["fold_wall_seconds_this_run"]),
                "component_refit_seconds_this_run": {
                    cid: float(v["refit_wall_seconds"])
                    for cid, v in runtime.get("refit_component_seconds", {}).items()
                },
                "all_components_refit_wall_seconds_from_payload": {
                    cid: float(payload["components"][cid]["refit_wall_seconds"])
                    for cid in M10_COMPONENT_ORDER
                },
            }
        )
        if runtime["from_cache"]:
            folds_cached += 1
        else:
            folds_fresh += 1
            fresh = True
    # Runtime measurement payload uses fresh per-component refit timings when available;
    # to keep report regeneration deterministic on cached reruns, use persisted measurement if not fresh.
    measured = _load_or_write_resource_measurement(
        ctx,
        fresh=fresh and (force_refit or folds_fresh > 0),
        production_timing=production_timing,
        fold_runtime_rows=runtime_rows,
        session_wall=time.perf_counter() - session_t0,
        folds_fresh=folds_fresh,
        folds_cached=folds_cached,
    )

    registry = _build_registry_report(ctx, production_info, folds)
    importance = _build_component_importance_report(ctx, production_info, folds, measured)
    permutation = _build_permutation_report(
        ctx,
        folds,
        {
            "audit_code_version": M10_AUDIT_VERSION,
            "note": "Per-fold execution resource measurements are stored in reports/m10_production_readiness.json; deterministic aggregate reports are independent of cache hit/miss state.",
        },
    )

    dev_robustness = json.loads(
        resolve_repo_path(str(ctx.config["robustness_audit_sources"]["development_robustness_report"])).read_text(
            encoding="utf-8"
        )
    )
    dev_schedule = json.loads(
        resolve_repo_path(
            str(ctx.config["robustness_audit_sources"]["development_schedule_robustness_report"])
        ).read_text(encoding="utf-8")
    )
    original_k03_robustness = json.loads(
        resolve_repo_path(
            str(ctx.config["robustness_audit_sources"]["original_k03_robustness_report"])
        ).read_text(encoding="utf-8")
    )
    robustness = synthesize_robustness_audit(
        config=ctx.config,
        config_sha=ctx.config_sha,
        dev_robustness=dev_robustness,
        dev_schedule=dev_schedule,
        original_k03_robustness=original_k03_robustness,
        confirmation_evaluation=ctx.m94_confirmation_report,
    )

    verified_counts, installed_env = _verify_k04_population_and_environment(ctx)
    readiness = build_production_readiness_report(
        config=ctx.config,
        config_sha=ctx.config_sha,
        stage_a_summary=ctx.stage_a_summary,
        verified_counts=verified_counts,
        installed_environment=installed_env,
        measured_resources=measured,
        protected_summary=ctx.protected_summary,
    )

    reports_payloads = {
        "reports/m10_feature_interpretation_registry.json": registry,
        "reports/m10_component_importance.json": importance,
        "reports/m10_grouped_permutation_importance.json": permutation,
        "reports/m10_robustness_and_failure_modes.json": robustness,
        "reports/m10_production_readiness.json": readiness,
    }
    report_hashes: dict[str, str] = {
        "configs/m10_interpretability_audit.json": ctx.config_sha,
    }
    for rel, payload in reports_payloads.items():
        path = ctx.repo_root / rel
        _atomic_write_json(path, payload)
        report_hashes[rel] = sha256_file(path)
    markdown = _render_audit_markdown(
        ctx=ctx,
        registry=registry,
        importance=importance,
        permutation=permutation,
        robustness=robustness,
        readiness=readiness,
        report_hashes=report_hashes,
    )
    md_path = ctx.repo_root / "reports/M10_selected_architecture_audit.md"
    _atomic_write_text(md_path, markdown)
    report_hashes["reports/M10_selected_architecture_audit.md"] = sha256_file(md_path)

    # Final protected and private-artifact integrity re-check after writing reports.
    final_protected = _verify_raw_and_scope(ctx.repo_root, ctx.data_root, ctx.config)
    if final_protected != ctx.protected_summary:
        raise M10AuditError("M10 protected artifact verification outcome changed during run")

    session_wall = time.perf_counter() - session_t0
    return {
        "schema_version": "m10-audit-run-summary-v1",
        "status": "PASS",
        "milestone": "M10",
        "config_sha256": ctx.config_sha,
        "starting_checkpoint": M10_STARTING_CHECKPOINT,
        "report_paths": list(reports_payloads) + ["reports/M10_selected_architecture_audit.md"],
        "report_hashes": report_hashes,
        "folds_freshly_refit_this_run": folds_fresh,
        "folds_reused_from_cache_this_run": folds_cached,
        "session_wall_seconds": float(session_wall),
        "process_peak_rss_kb": int(_current_max_rss_kb()),
        "no_confirmation_access_in_m10": True,
        "no_model_optimization_or_feature_removal": True,
        "no_full_data_refit": True,
        "no_kaggle_notebook_generated": True,
        "no_submission_created": True,
        "all_expected_deliverables_present": all(
            (ctx.repo_root / rel).is_file() for rel in M10_EXPECTED_DELIVERABLES
        ),
    }
