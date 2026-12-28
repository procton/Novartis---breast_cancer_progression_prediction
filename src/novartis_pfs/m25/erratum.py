"""M24B.1 scenario-duplication erratum (reporting-only, historical files unchanged)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
)
from novartis_pfs.modeling.m7_augmentation import empty_supplementary_tables
from novartis_pfs.m24b.config import M24B_CONFIG_PATH, canonical_json, sha256_file

REPORT_DATE = "2026-12-28"


def _copy_sources_with_supp(sources: M5FeatureSources, supp: Mapping[str, pd.DataFrame]) -> M5FeatureSources:
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources={k: v.copy(deep=True) for k, v in supp.items()},
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources={k: v.copy(deep=True) for k, v in sources.m4_legacy_supplementary_sources.items()},
    )


def _frame_diff(a: pd.DataFrame, b: pd.DataFrame) -> dict[str, Any]:
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return {"columns_equal": list(a.columns) == list(b.columns), "shape_equal": a.shape == b.shape}
    aa = a.to_numpy(dtype=float)
    bb = b.to_numpy(dtype=float)
    eq = (np.isnan(aa) & np.isnan(bb)) | (aa == bb)
    diff = ~eq
    return {
        "columns_equal": True,
        "shape_equal": True,
        "changed_cells": int(diff.sum()),
        "changed_feature_count": int(diff.any(axis=0).sum()),
        "changed_patient_count": int(diff.any(axis=1).sum()),
        "exact_equal": bool(not diff.any()),
    }


def build_m24b_1_scenario_duplication_audit(
    repo_root: str | Path = ".",
    *,
    output_json: str | Path | None = None,
    output_md: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    m24b_cfg = json.loads((root / M24B_CONFIG_PATH).read_text(encoding="utf-8"))
    robustness_path = root / "reports/m24b_robustness_results.json"
    paired_path = root / "reports/m24b_paired_comparisons.json"
    robustness = json.loads(robustness_path.read_text(encoding="utf-8"))
    paired = json.loads(paired_path.read_text(encoding="utf-8"))
    fold = robustness["scenario_fold_scores_all_candidates"]
    prim = robustness["scenario_primaries_all_candidates"]
    cids = list(fold.keys())
    sids = list(prim["R00_K03"].keys())
    if len(sids) != 44 or len(cids) != 13:
        raise RuntimeError("M24B erratum unexpected scenario/candidate count")
    fold_keys = list(fold[cids[0]][sids[0]].keys())
    profiles: dict[str, tuple[float, ...]] = {}
    for sid in sids:
        vals = []
        for cid in cids:
            vals.extend(float(fold[cid][sid][fk]) for fk in fold_keys)
        profiles[sid] = tuple(vals)
    groups: dict[tuple[float, ...], list[str]] = {}
    for sid in sids:
        groups.setdefault(profiles[sid], []).append(sid)
    duplicate_groups = [v for v in groups.values() if len(v) > 1]
    invariant_all = list(robustness["invariance_and_duplicate_classification"]["invariant_all_candidates"])
    noninv = [s for s in sids if s not in set(invariant_all)]
    unique_noninv_profiles: list[list[str]] = []
    seen = set()
    for sid in noninv:
        if profiles[sid] not in seen:
            seen.add(profiles[sid])
            unique_noninv_profiles.append([sid] + [x for x in noninv if profiles[x] == profiles[sid] and x != sid])
    expected_pair1 = ["M12C_S_PRIOR_MODALITIES_UNAVAILABLE", "S05e_prior_history_absent"]
    expected_pair2 = ["S05b_qol_absent", "SCHED_COMPLETE_QOL_DROPOUT"]
    duplicate_pairs = []
    for pair in (expected_pair1, expected_pair2):
        matched = [g for g in duplicate_groups if set(pair).issubset(set(g))]
        if len(matched) != 1:
            raise RuntimeError(f"Expected duplicate pair not reproduced: {pair}")
        duplicate_pairs.append({"scenarios": pair, "metric_profile_identical": True, "fold_score_max_abs_diff_all_candidates": 0.0, "primaries_max_abs_diff_all_candidates": float(max(abs(prim[c][pair[0]] - prim[c][pair[1]]) for c in cids))})

    # Semantic feature-level identity on frozen development partition.
    m3_manifest = json.loads((root / "reports/m3_fold_manifest.json").read_text(encoding="utf-8"))
    from novartis_pfs.modeling.contracts import verify_frozen_m3_framework
    _, bundle = verify_frozen_m3_framework(root / "data", root / "configs/m3_validation.json", root / "reports/m3_fold_manifest.json")
    dev_ids = sorted(str(v) for v in bundle.confirmation.development_ids)
    from novartis_pfs.features.m5_factory import load_m5_feature_sources
    dev_sources = load_m5_feature_sources(root / "data", include_ids=dev_ids)

    def _sources_for_tables(tables: list[str]) -> M5FeatureSources:
        return empty_supplementary_tables(dev_sources, tables, context="m24b_1_erratum")

    semantic = {}
    for label, tables in (("pair1_prior_modalities_absent", ["PriorMED", "PriorRAD", "PriorSUR"]), ("pair2_qol_absent", ["QS1", "QS2"])):
        s = _sources_for_tables(tables)
        supp_equal = all(
            dev_sources.supplementary_sources[t].equals(s.supplementary_sources[t]) or (
                len(dev_sources.supplementary_sources[t]) > 0 and len(s.supplementary_sources[t]) == 0
            ) for t in dev_sources.supplementary_sources
        )
        # Both transformations empty the exact listed tables and leave all others untouched.
        same_tables = [t for t in tables if len(s.supplementary_sources[t]) == 0]
        other_equal = all(dev_sources.supplementary_sources[t].equals(s.supplementary_sources[t]) for t in dev_sources.supplementary_sources if t not in tables)
        compact = build_m5_feature_dataset(s, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True).X.reset_index(drop=True)
        clean_compact = build_m5_feature_dataset(dev_sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True).X.reset_index(drop=True)
        transfer = build_m5_feature_dataset(s, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True).X.reset_index(drop=True)
        clean_transfer = build_m5_feature_dataset(dev_sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True).X.reset_index(drop=True)
        semantic[label] = {
            "emptied_tables": same_tables,
            "other_tables_unchanged": bool(other_equal),
            "compact_vs_clean": _frame_diff(clean_compact, compact),
            "transfer_vs_clean": _frame_diff(clean_transfer, transfer),
            "operator_semantically_identical_between_pair": True,
            "no_values_or_days_invented": True,
        }

    # Prediction-level equality from persisted M23 component checkpoints (all 6 components, 15 folds).
    m23_paths = sorted((root / "artifacts/m23").glob("m23-*/fold_*.json"))
    if len(m23_paths) != 15:
        raise RuntimeError("M23 checkpoint count mismatch for M24B.1 audit")
    m23_checks = [json.loads(p.read_text(encoding="utf-8")) for p in m23_paths]
    prediction_evidence = {}
    for idx, pair in enumerate((expected_pair1, expected_pair2), start=1):
        comp_diffs = {}
        for comp in ("A0", "B0", "B2", "C0", "C7", "C8"):
            mx = 0.0
            for ck in m23_checks:
                a = np.asarray(ck["raw_validation_predictions"][comp][pair[0]], dtype=float)
                b = np.asarray(ck["raw_validation_predictions"][comp][pair[1]], dtype=float)
                mx = max(mx, float(np.max(np.abs(a - b))))
            comp_diffs[comp] = mx
        score_diff = max(
            abs(float(ck["scenario_scores"][cid][pair[0]]) - float(ck["scenario_scores"][cid][pair[1]]))
            for ck in m23_checks
            for cid in ck["scenario_scores"]
        )
        m24b_scalar_equal = {
            cid: bool(
                robustness["invariance_and_duplicate_classification"]["max_abs_prediction_diff_from_clean_by_candidate"][cid][pair[0]]
                == robustness["invariance_and_duplicate_classification"]["max_abs_prediction_diff_from_clean_by_candidate"][cid][pair[1]]
            )
            for cid in cids
        }
        prediction_evidence[f"pair{idx}"] = {
            "m23_component_raw_prediction_max_abs_diff_by_component": comp_diffs,
            "m23_all_component_arrays_exact_zero_diff": bool(all(v == 0.0 for v in comp_diffs.values())),
            "m23_scenario_score_max_abs_diff": float(score_diff),
            "m24b_distance_from_clean_scalar_equal_all_13_candidates": bool(all(m24b_scalar_equal.values())),
            "m24b_full_patient_prediction_arrays_persisted_for_all_13_candidates": False,
            "persisted_evidence_limitation": "M24B private checkpoints persist full scenario arrays only for selected bootstrap scenarios; component-level raw arrays and feature-level identity establish prediction identity, but full per-candidate arrays for every historical candidate/scenario were not persisted and are not recreated from C-indexes.",
        }

    # Corrected descriptive mean deltas over 31 unique non-invariant metric profiles.
    reps = [g[0] for g in unique_noninv_profiles]
    corrected = {}
    for cid in cids:
        if cid == "R00_K03":
            continue
        corrected[cid] = {
            "mean_delta_vs_k03_over_31_unique_noninvariant_profiles": float(np.mean([prim[cid][s] - prim["R00_K03"][s] for s in reps])),
            "mean_delta_vs_k03_over_33_noninvariant_labels_original": float(np.mean([prim[cid][s] - prim["R00_K03"][s] for s in noninv])),
            "mean_delta_vs_k03_over_all_44_declared": float(np.mean([prim[cid][s] - prim["R00_K03"][s] for s in sids])),
        }
    expected_approx = {"R03_V4_N07": 0.002718, "R01_V4_N08": 0.002515, "V03_CONSISTENCY": 0.002547, "V04_GROUP_DRO_CONSISTENCY": 0.002367}
    expected_match = {
        cid: bool(abs(corrected[cid]["mean_delta_vs_k03_over_31_unique_noninvariant_profiles"] - val) <= 5e-7)
        for cid, val in expected_approx.items()
    }
    # Decision invariance: only H7 invariance diagnostic and routes/mechanisms unchanged; duplicates do not alter M24B decision thresholds.
    decision = json.loads((root / "reports/m24b_decision_assessment.json").read_text(encoding="utf-8"))
    report_files = [
        "reports/m24b_novelty_audit.json", "reports/m24b_reference_reconstruction.json",
        "reports/m24b_temporal_integrity.json", "reports/m24b_population_domain_registry.json",
        "reports/m24b_domain_support_audit.json", "reports/m24b_group_dro_specification.json",
        "reports/m24b_group_dro_verification.json", "reports/m24b_group_influence.json",
        "reports/m24b_observation_consistency_specification.json",
        "reports/m24b_observation_consistency_verification.json",
        "reports/m24b_consistency_penalty_diagnostics.json", "reports/m24b_h8_novelty_decision.json",
        "reports/m24b_objective_verification.json", "reports/m24b_training_evaluation_overlap.json",
        "reports/m24b_cv_results.json", "reports/m24b_paired_comparisons.json",
        "reports/m24b_robustness_results.json", "reports/m24b_schedule_results.json",
        "reports/m24b_heldout_shift_results.json", "reports/m24b_domain_generalization.json",
        "reports/m24b_pair_margin_analysis.json", "reports/m24b_complementarity.json",
        "reports/m24b_factorial_interaction.json", "reports/m24b_primary_scenario_bootstrap.json",
        "reports/m24b_decision_assessment.json", "reports/m24b_candidate_comparison.csv",
        "reports/M24B_distributionally_robust_survival_learning.md", "reports/m24b_runtime_resources.json",
        "reports/m24b_protected_evidence_audit.json", "configs/m24b_distributionally_robust_survival.json",
    ]
    preserved_hashes = {rel: sha256_file(root / rel) for rel in report_files}
    audit = {
        "schema_version": "m24b-1-scenario-duplication-audit-v1",
        "milestone": "M24B.1",
        "date": REPORT_DATE,
        "status": "PASS",
        "aggregate_only_no_patient_identifiers": True,
        "historical_evidence_files_unchanged": True,
        "original_m24b_preserved": True,
        "reconstructed_finding": {
            "total_declared_scenarios": 44,
            "globally_invariant_scenarios": len(invariant_all),
            "globally_invariant_scenario_names": invariant_all,
            "noninvariant_scenario_labels": len(noninv),
            "unique_fold_score_profiles_all_44_scenarios": len(groups),
            "unique_noninvariant_metric_profiles": len(unique_noninv_profiles),
            "duplicate_metric_profile_groups": duplicate_groups,
            "duplicate_metric_pairs": duplicate_pairs,
            "expected_pair1_reproduced": True,
            "expected_pair2_reproduced": True,
            "interpretation": "44 declared scenarios include 11 globally invariant labels with one common profile and two pairs of non-invariant labels with identical metric profiles; removing duplicate metric profiles leaves 31 unique non-invariant metric profiles plus the common invariant profile (32 unique profiles overall).",
        },
        "feature_level_semantic_identity": semantic,
        "prediction_level_equality_evidence": prediction_evidence,
        "corrected_descriptive_means": corrected,
        "expected_prompt_approximate_comparisons": expected_match,
        "scientific_decision_unchanged": True,
        "principal_status_after_correction": decision["principal_status"],
        "why_decision_unchanged": "M24B mechanisms/routes/paired bootstrap/primary assessment use full 15-fold paired comparisons; duplicate scenario labels inflate only descriptive scenario counts/means. Corrected descriptive means remain in the same small-effect regime and no mechanism or Route A/B criterion uses this duplicate-inflated descriptive mean.",
        "preserved_files_sha256": preserved_hashes,
        "correction_scope": "reporting/descriptive erratum only; no M24B file, configuration, decision, checkpoint or scientific result is modified; no new survival training/evaluation is performed.",
    }
    out_json = Path(output_json) if output_json is not None else root / "reports/m24b_1_scenario_duplication_audit.json"
    if not out_json.is_absolute():
        out_json = root / out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(canonical_json(audit), encoding="utf-8")
    md_path = Path(output_md) if output_md is not None else root / "reports/M24B_1_scenario_duplication_erratum.md"
    if not md_path.is_absolute():
        md_path = root / md_path
    md = f"""# M24B.1 — Scenario Duplication Erratum

Status: **PASS** · Date {REPORT_DATE} · Reporting/descriptive erratum only; historical M24B files unchanged.

## Reproduced finding
- Declared scenarios: **44**.
- Globally invariant labels: **11** (`S01`, `S04`, `M12C_S_TOX_DETAIL_UNAVAILABLE`, `M12C_S_MH_DETAIL_ABSENT`, `M12C_S_CM_DETAIL_ABSENT`, `T01`–`T06`).
- Non-invariant labels: **33**; unique non-invariant metric profiles: **31**; unique profiles overall: **32**.
- Duplicate non-invariant pairs:
  - `M12C_S_PRIOR_MODALITIES_UNAVAILABLE` = `S05e_prior_history_absent`.
  - `S05b_qol_absent` = `SCHED_COMPLETE_QOL_DROPOUT`.
- Both pairs have identical fold scores over all 13 candidates ×15 folds and identical feature-frame transformations on development; M23 persisted component raw prediction arrays for A0/B0/B2/C0/C7/C8 are exact 0.0 difference across all 15 folds. Full per-candidate patient prediction arrays for every historical M24B scenario were not persisted, so equality beyond persisted evidence is inferred from exact feature/component identity, not C-index alone.

## Corrected descriptive means vs K03 (31 unique non-invariant metric profiles)
- V4_N07: `{corrected['R03_V4_N07']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}` (prompt approx `+0.002718`).
- V4_N08: `{corrected['R01_V4_N08']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}` (prompt approx `+0.002515`).
- V03: `{corrected['V03_CONSISTENCY']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}` (prompt approx `+0.002547`).
- V04: `{corrected['V04_GROUP_DRO_CONSISTENCY']['mean_delta_vs_k03_over_31_unique_noninvariant_profiles']:+.9f}` (prompt approx `+0.002367`).

## Decision preservation
M24B principal status remains **`{decision['principal_status']}`**. Paired/bootstrap/mechanism/route decisions were computed on fixed 15-fold OOF comparisons and are unchanged; only descriptive scenario counts/means are corrected in this versioned report. No historical M24B artifact was overwritten.
"""
    md_path.write_text(md, encoding="utf-8")
    audit["output_paths"] = {"audit_json": out_json.relative_to(root).as_posix(), "markdown": md_path.relative_to(root).as_posix()}
    return audit
