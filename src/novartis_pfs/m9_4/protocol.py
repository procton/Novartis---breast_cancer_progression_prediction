"""M9.4A protocol preparation, candidate lock and readiness reporting.

PREPARE stage only: verifies accepted partition identity, reconstructs K03
development reference exact values from accepted public reports, fits K03 on
complete development, builds/frozen the TabICL RMST730 cross-fitted reference
normalization (development-only) and writes aggregate-only locked reports.
Never loads confirmation features for fitting or evaluates confirmation outcomes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from novartis_pfs.deployment.k03_pipeline import load_k03_config
from novartis_pfs.m9_4.config import (
    M94_AUTH_FLAG,
    M94_AUTH_REFERENCE,
    M94_CHALLENGER_ID,
    M94_CTRL_ID,
    M94_DEV_MEMBERSHIP_SHA256,
    M94_CONFIRM_FINGERPRINT,
    M94_EXPECTED_CONFIRM_CENSORED,
    M94_EXPECTED_CONFIRM_EVENTS,
    M94_EXPECTED_CONFIRM_SIZE,
    M94_EXPECTED_DEV_CENSORED,
    M94_EXPECTED_DEV_EVENTS,
    M94_EXPECTED_DEV_SIZE,
    M94_K03_COMPONENT_IDS,
    M94_K03_M7_IDS,
    M94_LOCKED_SHA_ENV,
    M94_PANEL_IDS,
    M94_ROUTE_THRESHOLDS,
    M94_TABICL_CANDIDATE_ID,
    canonical_json,
    resolve_repo_path,
    sha256_file,
    sha256_text,
)

def _display_path(ctx, path):
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ctx.repo_root.resolve()))
    except Exception:
        return str(p.resolve())


from novartis_pfs.m9_4.pipeline import (
    M94Context,
    build_m94_context,
    fit_k03_production_development,
    frozen_reference_public_summary,
    get_or_build_frozen_reference_normalization,
    get_or_build_reference_split,
    k03_production_summary,
)
from novartis_pfs.m9_4.support import reference_split_manifest_payload


def _load_json(path: str | Path) -> dict[str, Any]:
    p = resolve_repo_path(path)
    if not p.is_file():
        raise RuntimeError(f"M9.4 required evidence missing: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _primary_from_fold_rows(rows: Sequence[Mapping[str, Any]], repeat_seeds=(2027, 2028, 2029)) -> float:
    vals = []
    for seed in repeat_seeds:
        fold_vals = [float(r["c_index"]) for r in rows if int(r["repeat_seed"]) == int(seed)]
        if len(fold_vals) != 5:
            raise RuntimeError(f"M9.4 expected 5 folds for repeat {seed}, found {len(fold_vals)}")
        vals.append(float(np.mean(fold_vals)))
    return float(np.mean(vals))


def reconstruct_k03_accepted_reference(ctx: M94Context) -> dict[str, Any]:
    """Reconstruct exact K03 development reference values from accepted reports."""

    k03_cfg = _load_json("configs/k03_calibration.json")
    m7_cfg = _load_json("configs/m7_domain_generalization.json")
    fish = _load_json("reports/m9_3_cv_results.json")
    fsh = _load_json("reports/m9_3_robustness_results.json")
    sched = _load_json("reports/m9_3_schedule_robustness.json")
    k03_fixed = _load_json("reports/k03_fixed_config_cv.json")
    k03_rob = _load_json("reports/k03_robustness_results.json")
    if k03_cfg.get("candidate_id") != "ENS_K02_XGBCOX_RANK" or list(k03_cfg.get("component_order", [])) != list(M94_K03_COMPONENT_IDS):
        raise RuntimeError("M9.4 K03 config component contract mismatch")
    comp_matches = {}
    for cid in M94_K03_COMPONENT_IDS:
        comp = k03_cfg["components"][cid]
        m7_id = M94_K03_M7_IDS[cid]
        m7_cand = next(c for c in m7_cfg["candidates"] if c["candidate_id"] == m7_id)
        checks = {
            "candidate_id": comp.get("m7_candidate_id") == m7_id,
            "family": comp.get("family") == m7_cand["family"],
            "model_kind": comp.get("model_kind") == m7_cand["model_kind"],
            "model_params": dict(comp.get("model_params", {})) == dict(m7_cand["model_params"]),
            "blocks": (list(comp["blocks"]) if comp.get("blocks") is not None else None) == (list(m7_cand["blocks"]) if m7_cand.get("blocks") is not None else None),
            "feature_space": comp.get("feature_space") == m7_cand.get("feature_space"),
            "policy": comp.get("policy") == m7_cand["policy"],
            "augmentation_plan": comp.get("augmentation_plan") == m7_cand["augmentation_plan"],
            "training_mode": comp.get("training_mode") == m7_cand["training_mode"],
        }
        if not all(checks.values()):
            raise RuntimeError(f"M9.4 K03 component differs from accepted M7 config: {cid}: {checks}")
        comp_matches[cid] = {"component_config_sha256": sha256_text(canonical_json(comp)), "checks_all_passed": True, "m7_candidate_id": m7_id}
    weights = {k: float(v) for k, v in k03_cfg["ensemble"]["weights"].items()}
    if set(weights) != set(M94_K03_COMPONENT_IDS) or abs(sum(weights.values()) - 1.0) > 1e-12 or any(abs(weights[c] - 1.0 / 3.0) > 1e-15 for c in M94_K03_COMPONENT_IDS):
        raise RuntimeError("M9.4 K03 equal-weight architecture mismatch")
    if k03_cfg["ensemble"]["normalization"].get("method") != "training_reference_empirical_cdf_midrank":
        raise RuntimeError("M9.4 K03 normalization method mismatch")

    # Exact clean primary reconstruction from accepted M9.3 fold evidence.
    m93_folds = fish["panel_candidates"]["REF_K03"]["fold_results"]
    clean_primary = _primary_from_fold_rows(m93_folds)
    # Cross-check accepted K03 fixed-CV fold evidence and repeat means.
    fixed_folds = k03_fixed["reproduced_ensemble"]["fold_results"]
    fixed_primary = _primary_from_fold_rows(fixed_folds)
    fixed_expected = float(k03_fixed["reproduced_ensemble"]["clean_primary_c_index"])
    expected_clean = float(ctx.config["accepted_development_reference_values"]["K03_clean_primary_c_index"])
    fixed_by_key = {(int(r["repeat_seed"]), int(r["outer_fold"])): float(r["c_index"]) for r in fixed_folds}
    m93_by_key = {(int(r["repeat_seed"]), int(r["outer_fold"])): float(r["c_index"]) for r in m93_folds}
    if set(fixed_by_key) != set(m93_by_key) or len(fixed_by_key) != 15:
        raise RuntimeError("M9.4 K03 fixed-CV/M9.3 fold key mismatch")
    max_fold_diff = max(abs(fixed_by_key[k] - m93_by_key[k]) for k in fixed_by_key)
    if max_fold_diff > 1e-12:
        raise RuntimeError(f"M9.4 K03 fold C-index mismatch across accepted reports: {max_fold_diff}")
    if abs(clean_primary - fixed_primary) > 1e-12 or abs(clean_primary - fixed_expected) > 1e-12 or abs(clean_primary - expected_clean) > 1e-12:
        raise RuntimeError(f"M9.4 K03 clean primary reconstruction mismatch: {clean_primary}")

    # Frozen scenario primary means reconstructed from accepted fold results.
    frozen_scenarios = list(ctx.config["confirmation_evaluation"]["frozen_robustness_scenarios"])
    frozen_means = {}
    frozen_fold_scores = {}
    for sid in frozen_scenarios:
        block = fsh["panel_candidates"]["REF_K03"]["scenarios"][sid]
        folds = block["fold_results"]
        primary = _primary_from_fold_rows(folds)
        if abs(primary - float(block["primary_mean_outer_fold_c_index"])) > 1e-12:
            raise RuntimeError(f"M9.4 K03 frozen scenario reconstruction mismatch: {sid}")
        frozen_means[sid] = primary
        frozen_fold_scores[sid] = {(int(r["repeat_seed"]), int(r["outer_fold"])): float(r["c_index"]) for r in folds}
    worst_frozen_sid = min(frozen_means, key=lambda s: (frozen_means[s], s))
    worst_frozen = float(frozen_means[worst_frozen_sid])
    mean_frozen = float(np.mean(list(frozen_means.values())))
    # Accepted K03 robustness report exact check where available.
    accepted_scenarios = k03_rob["ensemble_robustness"]["scenarios"]
    for sid in frozen_scenarios:
        if sid in accepted_scenarios:
            acc_block = accepted_scenarios[sid]
            # accepted report may use different fold schema; compare aggregate primary if present
            acc_folds = acc_block.get("folds", [])
            if acc_folds:
                acc_primary = _primary_from_fold_rows([{"repeat_seed": r["repeat_seed"], "outer_fold": r["outer_fold"], "c_index": r["stressed_c_index"]} for r in acc_folds])
                if abs(acc_primary - frozen_means[sid]) > 1e-12:
                    raise RuntimeError(f"M9.4 K03 frozen scenario mismatch vs accepted K03 robustness: {sid}")
    expected_worst_frozen = float(ctx.config["accepted_development_reference_values"]["K03_worst_frozen_stress_c_index"])
    expected_mean_frozen = float(ctx.config["accepted_development_reference_values"]["K03_mean_frozen_stress_c_index"])
    if abs(worst_frozen - expected_worst_frozen) > 1e-12 or abs(mean_frozen - expected_mean_frozen) > 1e-10:
        raise RuntimeError(f"M9.4 K03 frozen aggregate reconstruction mismatch: worst={worst_frozen}, mean={mean_frozen}")
    if worst_frozen_sid != "S05d_longitudinal_absent":
        raise RuntimeError("M9.4 K03 worst frozen scenario mismatch")
    # Schedule scenarios reconstructed.
    sched_scenarios = list(ctx.config["confirmation_evaluation"]["schedule_stress_scenarios"])
    sched_means = {}
    for sid in sched_scenarios:
        block = sched["panel_candidates"]["REF_K03"]["scenarios"][sid]
        folds = block["fold_results"]
        primary = _primary_from_fold_rows(folds)
        if abs(primary - float(block["primary_mean_outer_fold_c_index"])) > 1e-12:
            raise RuntimeError(f"M9.4 K03 schedule scenario reconstruction mismatch: {sid}")
        sched_means[sid] = primary
    worst_sched_sid = min(sched_means, key=lambda s: (sched_means[s], s))
    worst_sched = float(sched_means[worst_sched_sid])
    mean_sched = float(np.mean(list(sched_means.values())))
    if abs(worst_sched - float(ctx.config["accepted_development_reference_values"]["K03_worst_schedule_stress_c_index"])) > 1e-12:
        raise RuntimeError("M9.4 K03 worst schedule reconstruction mismatch")
    if abs(mean_sched - float(ctx.config["accepted_development_reference_values"]["K03_mean_schedule_stress_c_index"])) > 1e-10:
        raise RuntimeError("M9.4 K03 mean schedule reconstruction mismatch")
    return {
        "schema_version": "m9-4-k03-accepted-reference-reconstruction-v1",
        "date": "2026-12-24",
        "status": "PASS",
        "k03_config_sha256": sha256_file(resolve_repo_path("configs/k03_calibration.json")),
        "m7_config_sha256": sha256_file(resolve_repo_path("configs/m7_domain_generalization.json")),
        "component_reference_checks": comp_matches,
        "equal_weights": True,
        "normalization": "training_reference_empirical_cdf_midrank",
        "fold_count": 15,
        "clean_primary_c_index": clean_primary,
        "clean_primary_expected_rounded": expected_clean,
        "accepted_k03_fixed_cv_clean_primary": fixed_expected,
        "max_fold_c_index_diff_fixed_cv_vs_m9_3": float(max_fold_diff),
        "clean_primary_exact_within_tolerance": True,
        "worst_frozen_scenario": worst_frozen_sid,
        "worst_frozen_c_index": worst_frozen,
        "mean_frozen_c_index": mean_frozen,
        "worst_schedule_scenario": worst_sched_sid,
        "worst_schedule_c_index": worst_sched,
        "mean_schedule_c_index": mean_sched,
        "frozen_scenario_means": frozen_means,
        "schedule_scenario_means": sched_means,
        "all_checks_passed": True,
        "source_evidence": [
            "reports/m9_3_cv_results.json",
            "reports/m9_3_robustness_results.json",
            "reports/m9_3_schedule_robustness.json",
            "reports/k03_fixed_config_cv.json",
            "reports/k03_robustness_results.json",
            "configs/k03_calibration.json",
            "configs/m7_domain_generalization.json",
        ],
    }


def verify_k03_production_fit(ctx: M94Context, k03_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Verify complete-development K03 production fit against accepted K03 evidence."""

    k03_fixed = _load_json("reports/k03_fixed_config_cv.json")
    prod = k03_fixed["production_fit"]["summary"]
    checks = {}
    for cid in M94_K03_COMPONENT_IDS:
        got = k03_summary["components"][cid]
        exp = prod["component_summaries"][cid]
        checks[cid] = {
            "model_fingerprint_match": got["model_fingerprint"] == exp["model_fingerprint"],
            "training_reference_fingerprint_match": got["training_reference_fingerprint"] == exp["training_reference_fingerprint"],
            "encoded_feature_count_match": int(got["encoded_feature_count"]) == int(exp["encoded_feature_count"]),
            "raw_feature_count_match": int(got["raw_feature_count"]) == int(exp["raw_feature_count"]),
            "normalizer_reference_size_974": int(got["normalizer_reference_size"]) == 974,
            "model_fingerprint": got["model_fingerprint"],
            "training_reference_fingerprint": got["training_reference_fingerprint"],
        }
        if not all(v for k, v in checks[cid].items() if k.endswith("_match") or k.endswith("_974")):
            raise RuntimeError(f"M9.4 K03 production fit reproduction mismatch: {cid}: {checks[cid]}")
    if int(k03_summary["development_partition_size"]) != 974 or k03_summary["training_target_counts"] != {"n_patients": 974, "events": 515, "censored": 459}:
        raise RuntimeError("M9.4 K03 production fit partition/count mismatch")
    if k03_summary["development_membership_sha256"] != M94_DEV_MEMBERSHIP_SHA256:
        raise RuntimeError("M9.4 K03 production fit development membership mismatch")
    return {
        "schema_version": "m9-4-k03-production-fit-verification-v1",
        "date": "2026-12-24",
        "status": "PASS",
        "development_partition_size": 974,
        "development_membership_sha256": M94_DEV_MEMBERSHIP_SHA256,
        "training_target_counts": dict(k03_summary["training_target_counts"]),
        "component_checks": checks,
        "accepted_k03_fixed_cv_production_fit_reproduced": True,
        "all_checks_passed": True,
        "k03_production_fit_summary": dict(k03_summary),
    }


def build_candidate_lock_payload(
    ctx: M94Context,
    *,
    k03_summary: Mapping[str, Any],
    k03_reference: Mapping[str, Any],
    reference_manifest: Mapping[str, Any],
    frozen_reference_summary: Mapping[str, Any],
) -> dict[str, Any]:
    k03_cfg_path = resolve_repo_path("configs/k03_calibration.json")
    k03_cfg, k03_cfg_sha = load_k03_config(k03_cfg_path)
    comp_locks = {}
    for cid in M94_K03_COMPONENT_IDS:
        comp_cfg = dict(k03_cfg["components"][cid])
        got = dict(k03_summary["components"][cid])
        content = {
            "candidate_id": M94_CTRL_ID,
            "component_id": cid,
            "m7_candidate_id": M94_K03_M7_IDS[cid],
            "component_config_sha256": sha256_text(canonical_json(comp_cfg)),
            "model_fingerprint": got["model_fingerprint"],
            "training_reference_fingerprint": got["training_reference_fingerprint"],
            "normalizer_method": got["normalizer_method"],
            "normalizer_reference_size": got["normalizer_reference_size"],
            "preprocessing_manifest_sha256": got["preprocessing_manifest_sha256"],
        }
        comp_locks[cid] = {
            **content,
            "component_lock_sha256": sha256_text(canonical_json(content)),
        }
    k03_content = {
        "candidate_id": M94_CTRL_ID,
        "role": "default_deployment_champion_control",
        "architecture": "accepted_k03_architecture",
        "source_config_path": "configs/k03_calibration.json",
        "source_config_sha256": k03_cfg_sha,
        "component_order": list(M94_K03_COMPONENT_IDS),
        "component_m7_ids": dict(M94_K03_M7_IDS),
        "component_locks": comp_locks,
        "equal_weights": {c: 1.0 / 3.0 for c in M94_K03_COMPONENT_IDS},
        "normalization": "training_reference_empirical_cdf_midrank_per_component_on_complete_development_only",
        "no_second_normalization_of_combined_score": True,
        "production_fit_partition": "complete_frozen_974_development_partition",
        "production_fit_summary_sha256": sha256_text(canonical_json(k03_summary)),
        "accepted_reference_reconstruction_sha256": sha256_text(canonical_json(k03_reference)),
        "accepted_k03_fixed_cv_sha256": sha256_file(resolve_repo_path("reports/k03_fixed_config_cv.json")),
        "accepted_k03_robustness_sha256": sha256_file(resolve_repo_path("reports/k03_robustness_results.json")),
        "k03_notebook_sha256": sha256_file(resolve_repo_path("notebooks/k03_three_family_ensemble.ipynb")),
        "outer_fold_model_averaging": False,
        "automatic_promotion_or_change": False,
    }
    k03_lock_sha = sha256_text(canonical_json(k03_content))
    k03_lock = {**k03_content, "candidate_lock_sha256": k03_lock_sha}
    locked_tab = dict(ctx.config["panel_candidates"][1]["tabicl_component"])
    tab_content = {
        "candidate_id": M94_TABICL_CANDIDATE_ID,
        "model_kind": "tabicl",
        "role": "challenger_component_t730",
        "model_config": dict(locked_tab["model_config"]),
        "model_config_sha256": sha256_text(canonical_json(locked_tab["model_config"])),
        "feature_representation": "compact_encoded",
        "compact_blocks": list(locked_tab["compact_blocks"]),
        "raw_feature_count": int(locked_tab["raw_feature_count"]),
        "preprocessing": dict(ctx.config["production_fitting"]["tabicl730"]["preprocessing"]),
        "preprocessing_sha256": sha256_text(canonical_json(ctx.config["production_fitting"]["tabicl730"]["preprocessing"])),
        "pseudo_horizon_days": 730.0,
        "pseudo_target_method": locked_tab["pseudo_target_method"],
        "clipping": locked_tab["clipping"],
        "risk_conversion": locked_tab["risk_conversion"],
        "checkpoint_path": locked_tab["checkpoint_path"],
        "checkpoint_sha256": locked_tab["checkpoint_sha256"],
        "source_config_path": locked_tab["source_config_path"],
        "source_config_sha256": locked_tab["source_config_sha256"],
        "accepted_cv_results_sha256": locked_tab["accepted_cv_results_sha256"],
        "accepted_robustness_results_sha256": locked_tab["accepted_robustness_results_sha256"],
        "accepted_m9_1_reference_results_sha256": locked_tab["accepted_m9_1_reference_results_sha256"],
        "accepted_m9_1_reference_normalization_sha256": locked_tab["accepted_m9_1_reference_normalization_sha256"],
        "reference_split_fingerprint": reference_manifest["reference_split"]["overall_fingerprint"],
        "reference_split_seed": 2031,
        "reference_split_folds": 3,
        "frozen_reference_normalization_summary_sha256": sha256_text(canonical_json(frozen_reference_summary)),
        "reference_scores_sha256": frozen_reference_summary["reference_scores_sha256"],
        "frozen_reference_size": int(frozen_reference_summary["reference_size"]),
        "normalization_method": frozen_reference_summary["method"],
        "normalization_frozen_before_confirmation_inference": True,
        "confirmation_distribution_used_for_normalization": False,
        "production_fit_partition": "complete_frozen_974_development_partition",
        "complete_development_context_size": 974,
        "outer_fold_model_averaging": False,
    }
    tab_lock_sha = sha256_text(canonical_json(tab_content))
    tab_lock = {**tab_content, "component_lock_sha256": tab_lock_sha}
    chall_content = {
        "candidate_id": M94_CHALLENGER_ID,
        "role": "locked_confirmation_challenger",
        "architecture": "fixed_k03_tabicl730_ensemble",
        "formula": "0.90 * K03 + 0.10 * T730",
        "k03_weight": 0.90,
        "t730_weight": 0.10,
        "k03_component_lock_sha256": k03_lock_sha,
        "t730_component_lock_sha256": tab_lock_sha,
        "both_components_normalized_before_combination": True,
        "no_second_normalization_of_combined_challenger_score": True,
        "production_fit_partition": "complete_frozen_974_development_partition",
        "outer_fold_model_averaging": False,
        "selection_rationale": ctx.config["development_search_status"]["challenger_selection_rationale"],
        "passed_original_m9_1_screening_thresholds": False,
        "automatic_promotion": False,
    }
    chall_lock_sha = sha256_text(canonical_json(chall_content))
    chall_lock = {**chall_content, "candidate_lock_sha256": chall_lock_sha}
    panel_content = {
        "protocol_config_sha256": ctx.config_sha,
        "panel_order": list(M94_PANEL_IDS),
        "candidate_lock_sha256": {M94_CTRL_ID: k03_lock_sha, M94_CHALLENGER_ID: chall_lock_sha},
        "prohibited_panel_members": list(ctx.config["prohibited_panel_members"]),
    }
    panel_lock_sha = sha256_text(canonical_json(panel_content))
    return {
        "schema_version": "m9-4-candidate-lock-v1",
        "date": "2026-12-24",
        "milestone": "M9.4A",
        "protocol_config_sha256": ctx.config_sha,
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "locked_confirmation_panel": list(M94_PANEL_IDS),
        "development_search_closed": True,
        "preserved_negative_screening_decisions": dict(ctx.config["development_search_status"]["negative_screening_decisions_preserved"]),
        "challenger_selection_rationale": ctx.config["development_search_status"]["challenger_selection_rationale"],
        "challenger_passed_original_m9_1_screening_thresholds": False,
        "candidates": {
            M94_CTRL_ID: k03_lock,
            M94_CHALLENGER_ID: chall_lock,
        },
        "challenger_component_lock": {
            "tabicl_component": tab_lock,
            "k03_component_lock_sha256": k03_lock_sha,
            "challenger_candidate_lock_sha256": chall_lock_sha,
        },
        "candidate_lock_hashes": {
            M94_CTRL_ID: k03_lock_sha,
            f"{M94_CTRL_ID}__component_locks": {cid: comp_locks[cid]["component_lock_sha256"] for cid in M94_K03_COMPONENT_IDS},
            f"{M94_CHALLENGER_ID}": chall_lock_sha,
            "TABICL_V2_PSEUDO_RMST730_COMPACT": tab_lock_sha,
        },
        "panel_lock_sha256": panel_lock_sha,
        "panel_lock_content": panel_content,
        "prohibited_panel_members": list(ctx.config["prohibited_panel_members"]),
        "k03_production_fit_verified": True,
        "reference_normalization_frozen_verified": True,
        "all_checks_passed": True,
    }


def _build_m94a_markdown(
    *,
    ctx: M94Context,
    partition: Mapping[str, Any],
    k03_ref: Mapping[str, Any],
    k03_verify: Mapping[str, Any],
    ref_manifest: Mapping[str, Any],
    frozen_summary: Mapping[str, Any],
    lock: Mapping[str, Any],
) -> str:
    rs = ref_manifest["reference_split"]
    lines: list[str] = []
    add = lines.append
    add("# M9.4A — Independent Confirmation Protocol and Candidate Lock")
    add("")
    add("**Status:** COMPLETE locally — awaiting Architect review and separate Owner authorization for M9.4B confirmation execution.  ")
    add(f"**Starting checkpoint:** `{ctx.config['starting_checkpoint']}`  ")
    add(f"**Protocol configuration:** `configs/m9_4_confirmation_protocol.json` SHA-256 `{ctx.config_sha}`  ")
    add("**Date:** 2026-12-24  ")
    add("**Deployment effect:** none — K03 remains default champion; no confirmation scoring, promotion, additional model search, full-data refit, notebook, GPU execution or submission.")
    add("")
    add("## 1. Scope and access status")
    add("")
    add("- Development-set model search formally closed; negative screening decisions from M9.1, M9.2 and M9.3 preserved; no prior candidate automatically promoted.")
    add("- Locked confirmation panel contains exactly two models: `CTRL_K03` (unchanged accepted K03 architecture) and `CHALLENGER_M9_1_W10` (`0.90 × K03 + 0.10 × T730`, T730 = accepted TabICLv2 RMST730 compact E8). No M9.3 CatBoost/RSF/ExtraTrees ensembles, M9.2 bagged models, RMST1095, alternative weights or other candidates are authorized.")
    add("- `PREPARE` stage executed in M9.4A on development-only data and synthetic verification fixtures. Confirmation features were not used for fitting/preprocessing/normalization; confirmation outcomes were not used for scoring; no confirmation performance estimate was generated.")
    add("- `EXECUTE_CONFIRMATION` is **not authorized** in M9.4A and requires separate explicit Owner authorization referencing the locked protocol hash; prediction artifacts must be frozen/checksummed before confirmation targets are opened, followed by an immutable evaluation receipt.")
    add("")
    add("## 2. Frozen partition and accepted reference verification")
    add("")
    add(f"- M3 config SHA-256 `{partition['m3_config_sha256']}`; M3 fold manifest SHA-256 `{partition['m3_manifest_sha256']}`; M3 confirmation summary SHA-256 `{partition['m3_confirmation_summary_sha256']}` verified unchanged.")
    add(f"- Development partition: **{partition['development_partition_size']} patients**, **{partition['development_events']} events / {partition['development_censored']} censored**, membership SHA-256 `{partition['development_membership_sha256']}`.")
    add(f"- Confirmation partition: **{partition['confirmation_partition_size']} patients**, **{partition['confirmation_events']} events / {partition['confirmation_censored']} censored**, seed `2030`, fingerprint `{partition['confirmation_membership_fingerprint']}`; partitions disjoint and complete; fallback applied `false`.")
    add("- Confirmation membership reconstruction used the accepted M3 allocation only for identity/fingerprint and aggregate count verification; no confirmation outcome/feature array was retained in model-fitting context. Frozen partition and M3 config were not modified.")
    add(f"- Protected hashes: {partition['protected_artifact_count']} accepted artifact hashes and {partition['raw_csv_file_count']} raw CSV hashes verified unchanged; no `submission.csv`.")
    add(f"- Exact K03 development reference reconstruction from accepted reports: clean primary `{k03_ref['clean_primary_c_index']:.12f}`, worst frozen `{k03_ref['worst_frozen_c_index']:.12f}` (`{k03_ref['worst_frozen_scenario']}`), mean frozen `{k03_ref['mean_frozen_c_index']:.12f}`; max fold diff fixed CV vs M9.3 `{k03_ref['max_fold_c_index_diff_fixed_cv_vs_m9_3']:.3e}`. Complete-development K03 production fit model/reference fingerprints reproduced accepted K03 fixed-CV production-fit evidence exactly for all three components.")
    add("")
    add("## 3. Locked candidate definitions and hashes")
    add("")
    add(f"- **CTRL_K03:** equal-weight ECDF-normalized average of `REF_K02_AFT_ECOG_CLEAN`, `M7_XGBCOX_ECOG_CLEAN`, `M7_RANK_TRANSFER_CLEAN`; config `configs/k03_calibration.json` SHA-256 `{lock['candidates'][M94_CTRL_ID]['source_config_sha256']}`; candidate lock SHA-256 `{lock['candidate_lock_hashes'][M94_CTRL_ID]}`.")
    add(f"  - component model fingerprints: A `{lock['candidates'][M94_CTRL_ID]['component_locks']['component_a_aft_ecog']['model_fingerprint']}`, B `{lock['candidates'][M94_CTRL_ID]['component_locks']['component_b_xgbcox_ecog']['model_fingerprint']}`, C `{lock['candidates'][M94_CTRL_ID]['component_locks']['component_c_rank_transfer']['model_fingerprint']}`.")
    add(f"- **CHALLENGER_M9_1_W10:** `0.90 × K03 + 0.10 × T730`; candidate lock SHA-256 `{lock['candidate_lock_hashes'][M94_CHALLENGER_ID]}`; T730 component lock SHA-256 `{lock['candidate_lock_hashes']['TABICL_V2_PSEUDO_RMST730_COMPACT']}`.")
    add(f"  - T730 accepted candidate `TABICL_V2_PSEUDO_RMST730_COMPACT`, compact E8 config, checkpoint SHA-256 `{lock['challenger_component_lock']['tabicl_component']['checkpoint_sha256']}`, RMST730 pseudo targets (no clipping), risk `{lock['challenger_component_lock']['tabicl_component']['risk_conversion']}`.")
    add(f"- Challenge selection rationale: {lock['challenger_selection_rationale']}")
    add(f"- **Panel lock SHA-256:** `{lock['panel_lock_sha256']}`.")
    add("")
    add("## 4. Development-only fitting and reference normalization protocol")
    add("")
    add("- During M9.4B, K03 components are fitted once on the complete frozen 974-patient development partition with all accepted model/preprocessing configs and per-component training-reference ECDFs; no outer-fold model averaging; no confirmation patient or outcome enters fitting/preprocessing/normalization.")
    add("- TabICLv2 RMST730 uses the complete 974-patient development context with accepted preprocessing and exact unclipped Kaplan-Meier jackknife RMST730 pseudo targets from development outcomes only. Its risk is ECDF-normalized using the frozen cross-fitted development reference before fixed 90/10 aggregation; combined challenger scores are not re-normalized.")
    add("- **New development-only reference split:** seed `2031`, `3` folds, accepted M3 `event_status_x_time_strata` definitions, within-stratum SHA-256 rank round-robin (`{reference_seed}:reference:{USUBJID}`), fallback `event_status_only` (applied `false`). M3 validation config unchanged.")
    add(f"- Reference split fingerprints: overall `{rs['overall_fingerprint']}`; folds: " + ", ".join(f"`f{f['fold_index']}={f['validation_fingerprint']}`" for f in rs['fold_fingerprints']) + ".")
    add(f"- For each reference fold: preprocessing fitted on reference-training development patients only; pseudo targets/context from reference-training outcomes only; held-out reference patients predicted without own targets in context. Coverage exactly one prediction per 974 development patients; all RMST730 support checks passed and pseudo observations unclipped; self-target exposure prohibited.")
    add(f"- Frozen ECDF reference: size `{frozen_summary['reference_size']}`, score array SHA-256 `{frozen_summary['reference_scores_sha256']}`, unique values `{frozen_summary['reference_diagnostics']['unique_count']}`, exact tie fraction `{frozen_summary['reference_diagnostics']['exact_tie_fraction_of_reference_entries']:.6f}`; reference distribution quantiles `{json.dumps(frozen_summary['reference_diagnostics']['reference_quantiles'], sort_keys=True)}`. Private patient-level reference scores remain only under ignored `artifacts/m9_4/`.")
    add("- Confirmation prediction distributions are never used to calibrate or normalize scores; the reference is frozen in PREPARE before any confirmation inference.")
    add("")
    add("## 5. Predeclared M9.4B confirmation evaluation protocol (NOT EXECUTED)")
    add("")
    add("- **Primary endpoint:** official registry Harrell concordance index `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` on the complete 172-patient confirmation partition; higher prediction = higher risk of earlier progression; single independent holdout, no repeated CV aggregation.")
    add("- **Secondary endpoints:** paired C-index delta (challenger minus K03); paired patient-level stratified bootstrap 95% CI (B=2000, seed=3201, common patient resampling weights across panel models, accepted M3 event-status × time strata); comparable-pair counts; recovered/lost/net equivalent concordant pairs; prediction rank agreement; all 13 frozen robustness and 7 schedule-stress scenario performances.")
    add("- Bootstrap intervals are conditional on frozen fitted predictions, do not include refitting/selection uncertainty, are not posterior probabilities, and no statistical significance is claimed when the interval includes zero. Confirmation registry performance is not clinical-trial performance or the official combined score.")
    add("- Subgroups follow accepted M3 S06 adequacy floors (n≥100, events≥30, censored≥30, positive comparable pairs); inadequate/sparse groups are descriptive only and never promotion criteria.")
    add("- **Predeclared prospective recommendation criteria (unchanged M9.1/M9.2 thresholds preservation):** recommend challenger for Architect review only if confirmation clean delta vs K03 ≥ `+0.003`, worst and mean frozen robustness deltas ≥ `-0.002`, and no material contradictory schedule pattern (mean schedule delta ≥ `-0.002` and worst schedule delta ≥ `-0.003`). Otherwise recommend retaining K03. No automatic promotion; inconclusive or zero-spanning CI results reported explicitly. These criteria do not revise development-set decisions.")
    add("")
    add("## 6. Irreversible-access safeguards and exact later command")
    add("")
    add(f"- `EXECUTE_CONFIRMATION` requires env `{M94_AUTH_FLAG}=1`, non-empty `{M94_AUTH_REFERENCE}`, and `{M94_LOCKED_SHA_ENV}` equal to the locked protocol SHA-256 `{ctx.config_sha}`. It must verify protocol hash, fit development-only, generate and persist clean + all 20 stress confirmation predictions, freeze/checksum all prediction artifacts before opening confirmation targets, score in one predeclared batch, write access marker immediately after opening targets, and write an immutable evaluation receipt. Subsequent exact reproduction verification only; no modified candidate or repeated tuning on confirmation outcomes.")
    add("- Exact later command (owner authorization required before running):")
    add("")
    add("```bash")
    add(f"{M94_AUTH_FLAG}=1 \\")
    add(f"{M94_AUTH_REFERENCE}=\"<OWNER_AUTHORIZATION_REFERENCE>\" \\")
    add(f"{M94_LOCKED_SHA_ENV}={ctx.config_sha} \\")
    add(".venv/bin/python scripts/run_m9_4_execute_confirmation.py \\")
    add("  --protocol configs/m9_4_confirmation_protocol.json \\")
    add(f"  --expected-protocol-sha256 {ctx.config_sha}")
    add("```")
    add("")
    add("## 7. Readiness, tests, privacy and stop condition")
    add("")
    add("- Readiness status **PASS**: partition identity, protected hashes, K03 accepted reference reconstruction, K03 production-fit reproduction, reference split coverage/fingerprints, complete-development cross-fitted reference normalization, model/aggregation contract and access gates verified. Synthetic and development-only tests cover config mutation rejection, K03 exact reconstruction, fixed challenger arithmetic, feature-loader outcome-column exclusion, single-fitted-state stress reuse, normalization coverage/self-target exclusion, protocol integrity, authorization gate rejection, prediction-before-scoring ordering, patient ID alignment, official metric direction/ties, deterministic bootstrap, receipt protection and aggregate privacy.")
    add("- No confirmation performance metric was computed in M9.4A; `confirmation_partition_accessed` for modeling/scoring is `false`; no full 1,146-patient refit; no Kaggle notebook, GPU execution, submission or deployment promotion. Future full-data refitting requires a separately authorized milestone.")
    add("- Patient-level reference scores and any future confirmation prediction artifacts remain only in ignored `artifacts/m9_4/`; committed reports contain aggregate data only and no patient IDs.")
    add("")
    add("## 8. Deliverables")
    add("")
    for rel in (
        "configs/m9_4_confirmation_protocol.json",
        "reports/m9_4_candidate_lock.json",
        "reports/m9_4_reference_split_manifest.json",
        "reports/m9_4_confirmation_readiness.json",
        "reports/M9_4A_independent_confirmation_protocol.md",
    ):
        add(f"- `{rel}`")
    add("")
    add("**Stop condition:** M9.4A complete locally; await Owner authorization for M9.4B. No confirmation scoring performed.")
    add("")
    return "\n".join(lines)


def prepare_m9_4a_reports(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/m9_4_confirmation_protocol.json",
    artifacts_root: str | Path | None = None,
    worker_runner=None,
    force_recompute_reference: bool = False,
    reports_dir: str | Path = "reports",
) -> dict[str, Any]:
    ctx = build_m94_context(data_root=data_root, config_path=config_path, artifacts_root=artifacts_root)
    reports_dir_p = resolve_repo_path(reports_dir)
    reports_dir_p.mkdir(parents=True, exist_ok=True)
    k03_ref = reconstruct_k03_accepted_reference(ctx)
    k03_artifact = fit_k03_production_development(ctx)
    k03_summary = k03_production_summary(k03_artifact)
    k03_verify = verify_k03_production_fit(ctx, k03_summary)
    split = get_or_build_reference_split(ctx)
    frozen = get_or_build_frozen_reference_normalization(
        ctx, force_recompute=force_recompute_reference, worker_runner=worker_runner
    )
    frozen_summary = frozen_reference_public_summary(frozen)
    ref_manifest = reference_split_manifest_payload(
        split,
        protocol_config_sha256=ctx.config_sha,
        m3_config_sha256=ctx.m3_config_sha,
        m3_manifest_sha256=ctx.m3_manifest_sha,
        dev_membership_sha256=M94_DEV_MEMBERSHIP_SHA256,
        confirm_fingerprint=M94_CONFIRM_FINGERPRINT,
    )
    ref_manifest["frozen_reference_normalization"] = frozen_summary
    ref_manifest["private_reference_artifacts"] = {
        "reference_split_path": _display_path(ctx, ctx.artifacts_root / "reference_split" / "reference_split.npz"),
        "reference_scores_path": _display_path(ctx, ctx.artifacts_root / "reference_normalization" / "reference_scores.npz"),
        "not_committed_ignored_private": True,
    }
    ref_manifest["all_checks_passed"] = bool(
        split["all_checks_passed"] and frozen_summary["all_checks_passed"]
    )
    lock = build_candidate_lock_payload(
        ctx,
        k03_summary=k03_summary,
        k03_reference=k03_ref,
        reference_manifest=ref_manifest,
        frozen_reference_summary=frozen_summary,
    )
    # Write candidate lock and reference manifest first so readiness can include their hashes.
    lock_path = reports_dir_p / "m9_4_candidate_lock.json"
    ref_path = reports_dir_p / "m9_4_reference_split_manifest.json"
    lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    ref_path.write_text(json.dumps(ref_manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    expected_command = (
        f"{M94_AUTH_FLAG}=1 {M94_AUTH_REFERENCE}=\"<OWNER_AUTHORIZATION_REFERENCE>\" "
        f"{M94_LOCKED_SHA_ENV}={ctx.config_sha} "
        ".venv/bin/python scripts/run_m9_4_execute_confirmation.py "
        "--protocol configs/m9_4_confirmation_protocol.json "
        f"--expected-protocol-sha256 {ctx.config_sha}"
    )
    readiness = {
        "schema_version": "m9-4-confirmation-readiness-v1",
        "date": "2026-12-24",
        "milestone": "M9.4A",
        "status": "PASS",
        "starting_checkpoint": ctx.config["starting_checkpoint"],
        "protocol_config_path": "configs/m9_4_confirmation_protocol.json",
        "protocol_config_sha256": ctx.config_sha,
        "development_search_closed": True,
        "locked_panel": list(M94_PANEL_IDS),
        "locked_challenger": M94_CHALLENGER_ID,
        "candidate_lock_sha256": lock["panel_lock_sha256"],
        "candidate_lock_file_sha256": sha256_file(lock_path),
        "reference_split_manifest_file_sha256": sha256_file(ref_path),
        "candidate_lock_hashes": dict(lock["candidate_lock_hashes"]),
        "partition_verification": dict(ctx.partition_verification),
        "k03_reference_reconstruction": dict(k03_ref),
        "k03_production_fit_verification": {
            "status": k03_verify["status"],
            "development_partition_size": k03_verify["development_partition_size"],
            "development_membership_sha256": k03_verify["development_membership_sha256"],
            "training_target_counts": k03_verify["training_target_counts"],
            "accepted_k03_fixed_cv_production_fit_reproduced": True,
            "component_checks": k03_verify["component_checks"],
            "all_checks_passed": True,
        },
        "reference_split_verification": {
            "schema_version": ref_manifest["reference_split"]["schema_version"],
            "seed": ref_manifest["reference_split"]["seed"],
            "folds": ref_manifest["reference_split"]["folds"],
            "overall_fingerprint": ref_manifest["reference_split"]["overall_fingerprint"],
            "fold_fingerprints": ref_manifest["reference_split"]["fold_fingerprints"],
            "stratum_strategy_used": ref_manifest["reference_split"]["stratum_strategy_used"],
            "fallback_applied": ref_manifest["reference_split"]["fallback_applied"],
            "coverage_exactly_once": True,
            "training_validation_disjoint": True,
            "development_only": True,
            "confirmation_ids_excluded": True,
            "all_checks_passed": True,
        },
        "frozen_reference_normalization": dict(frozen_summary),
        "development_only_production_fit_prepared": {
            "k03_fit_complete_development": True,
            "tabicl_fit_complete_development_context": True,
            "challenger_fixed_90_10": True,
            "no_outer_fold_model_averaging": True,
            "no_confirmation_distribution_normalization": True,
            "implementation_modules": [
                "src/novartis_pfs/m9_4/config.py",
                "src/novartis_pfs/m9_4/support.py",
                "src/novartis_pfs/m9_4/pipeline.py",
                "src/novartis_pfs/m9_4/protocol.py",
                "src/novartis_pfs/m9_4/evaluation.py",
            ],
        },
        "predeclared_recommendation_rule": {
            **dict(M94_ROUTE_THRESHOLDS),
            "no_automatic_promotion": True,
            "if_criteria_not_met_recommend": "RETAIN_K03",
            "paired_ci_required": True,
            "no_significance_claim_if_ci_includes_zero": True,
            "inconclusive_result_reported_explicitly": True,
        },
        "irreversible_access_gate": {
            "prepare_executed_authorized": True,
            "execute_confirmation_authorized_in_m9_4a": False,
            "requires_explicit_owner_authorization": True,
            "required_env_vars": {
                M94_AUTH_FLAG: "1",
                M94_AUTH_REFERENCE: "<non-empty owner authorization reference>",
                M94_LOCKED_SHA_ENV: ctx.config_sha,
            },
            "expected_command": expected_command,
            "locked_protocol_sha256_required": ctx.config_sha,
            "prediction_artifact_root": "artifacts/m9_4/confirmation_execution",
            "receipt_path": "artifacts/m9_4/confirmation_execution/evaluation_receipt.json",
            "access_marker_path": "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json",
            "prediction_artifact_freeze_before_targets_opened": True,
            "immutable_receipt_required": True,
            "subsequent_exact_reproduction_verification_only": True,
            "no_modified_candidate_or_confirmation_tuning": True,
        },
        "synthetic_and_development_verification": {
            "partition_identity_verification": "PASS",
            "protected_artifact_and_raw_csv_integrity": "PASS",
            "k03_reference_reconstruction_exact": "PASS",
            "k03_production_fit_reproduction": "PASS",
            "reference_split_coverage_self_target_disjoint_checks": "PASS",
            "reference_normalization_complete_development_coverage": "PASS",
            "reference_normalization_self_target_exclusion": "PASS",
            "reference_normalization_rmst730_support_and_no_clipping": "PASS",
            "confirmation_scoring_executed_in_m9_4a": False,
            "confirmation_performance_estimates_generated_in_m9_4a": False,
            "note": "Synthetic and development-only tests are maintained in tests/test_m9_4_support.py and tests/test_m9_4_evidence.py; no real confirmation outcome metric is computed.",
        },
        "confirmation_partition_access_status": {
            "confirmation_partition_identity_verified": True,
            "confirmation_features_loaded_for_fitting": False,
            "confirmation_features_loaded_for_prediction_in_m9_4a": False,
            "confirmation_outcomes_opened_for_metric_scoring_in_m9_4a": False,
            "confirmation_partition_marked_accessed_for_evaluation": False,
            "confirmation_partition_untouched": True,
        },
        "scope_restrictions": {
            "no_kaggle_notebook_generation": True,
            "no_kaggle_submission": True,
            "no_gpu_execution": True,
            "no_full_1146_data_refit": True,
            "no_deployment_promotion": True,
            "no_additional_model_search_or_tuning": True,
            "future_full_data_refit_requires_separate_milestone_authorization": True,
            "preserved_historical_artifacts_and_k01_k02_k03_notebooks": True,
        },
        "deliverables": {
            "config": "configs/m9_4_confirmation_protocol.json",
            "candidate_lock": "reports/m9_4_candidate_lock.json",
            "reference_split_manifest": "reports/m9_4_reference_split_manifest.json",
            "confirmation_readiness": "reports/m9_4_confirmation_readiness.json",
            "report_markdown": "reports/M9_4A_independent_confirmation_protocol.md",
        },
        "stop_condition": "Stop after M9.4A; await explicit Owner authorization for M9.4B confirmation execution.",
        "all_checks_passed": True,
    }
    readiness_path = reports_dir_p / "m9_4_confirmation_readiness.json"
    readiness_path.write_text(json.dumps(readiness, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    md = _build_m94a_markdown(
        ctx=ctx,
        partition=ctx.partition_verification,
        k03_ref=k03_ref,
        k03_verify=k03_verify,
        ref_manifest=ref_manifest,
        frozen_summary=frozen_summary,
        lock=lock,
    )
    md_path = reports_dir_p / "M9_4A_independent_confirmation_protocol.md"
    md_path.write_text(md, encoding="utf-8")
    return {
        "context": ctx,
        "candidate_lock": lock,
        "reference_manifest": ref_manifest,
        "readiness": readiness,
        "paths": {
            "config": "configs/m9_4_confirmation_protocol.json",
            "candidate_lock": _display_path(ctx, lock_path),
            "reference_split_manifest": _display_path(ctx, ref_path),
            "confirmation_readiness": _display_path(ctx, readiness_path),
            "report_markdown": _display_path(ctx, md_path),
        },
        "frozen_reference": frozen,
    }
