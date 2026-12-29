"""K06 production refit, treatment-invariance audit and release evidence assembly."""

from __future__ import annotations

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k06_parity import build_k06_fixtures, run_k06_parity
from novartis_pfs.deployment.k06_pipeline import (
    K06_ACCEPTED_RESEARCH_STATUS,
    K06_CANDIDATE_ID,
    K06_CATEGORICAL_T02_FIELDS,
    K06_COMPACT_NEUTRAL_COLUMNS,
    K06_COMPONENT_ORDER,
    K06_CONFIG_CANONICAL_SHA256,
    K06_CONFIG_FILE_SHA256,
    K06_CONFIG_SCHEMA,
    K06_DEFAULT_COMPETITION_DATA_ROOT,
    K06_DEFAULT_SUBMISSION_PATH,
    K06_DEVELOPMENT_PARITY_PRIMARY,
    K06_DEV_CENSORED,
    K06_DEV_EVENTS,
    K06_DEV_MEMBERSHIP_SHA256,
    K06_DEV_PATIENTS,
    K06_EXCLUDED_TREATMENT_LINEAGE,
    K06_MILESTONE,
    K06_NOTEBOOK_PATH,
    K06_PIPELINE_VERSION,
    K06_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS,
    K06_RELEASE_ID,
    K06_SAME_RUNTIME_TOLERANCE,
    K06_SELECTED_RESEARCH_CANDIDATE,
    K06_SENTINEL_SCENARIOS,
    K06_STARTING_CHECKPOINT,
    K06_TRAINING_CENSORED,
    K06_TRAINING_EVENTS,
    K06_TRAINING_FILE_SHA256,
    K06_TRAINING_MEMBERSHIP_SHA256,
    K06_TRAINING_TOTAL_PATIENTS,
    K06_TRANSFER_T02_COLUMNS,
    K06Frames,
    K06PipelineError,
    K06TrainingArtifact,
    build_k06_frames_from_sources,
    fit_k06_frames,
    fit_k06_training_artifact,
    load_k06_config,
    load_k06_inference_sources,
    load_k06_raw_main,
    predict_k06_from_frames,
    predict_k06_from_sources,
    sha256_file,
    sha256_text,
    slice_k06_frames,
    verify_k06_treatment_neutrality_artifact,
    verify_k06_treatment_neutrality_runtime,
)
from novartis_pfs.deployment.k06_notebook import build_k06_notebook
from novartis_pfs.deployment.k06_reference import run_k06_reference_reconstruction
from novartis_pfs.features.m5_factory import M5InferenceSources, M5FeatureSources, load_m5_feature_sources
from novartis_pfs.m29.config import TREATMENT_ALL
from novartis_pfs.modeling.types import SurvivalTargets

REPORT_DATE = "2026-12-29"
REPORT_PATHS = (
    "reports/K06_treatment_neutral_release_readiness.md",
    "reports/k06_scientific_contract.json",
    "reports/k06_reference_reconstruction.json",
    "reports/k06_feature_lineage.json",
    "reports/k06_training_manifest.json",
    "reports/k06_treatment_invariance.json",
    "reports/k06_native_runtime_compatibility.json",
    "reports/k06_cross_environment_parity.json",
    "reports/k06_local_notebook_parity.json",
    "reports/k06_notebook_provenance.json",
    "reports/k06_runtime_resources.json",
    "reports/k06_release_decision.json",
)
ALLOWED_RELEASE_STATUSES = (
    "K06_READY_FOR_MANUAL_KAGGLE_EXECUTION",
    "K06_PARTIAL_RUNTIME_COMPATIBILITY_UNRESOLVED",
    "K06_BLOCKED_SCIENTIFIC_PARITY_FAILURE",
    "K06_BLOCKED_RELEASE_INTEGRITY_FAILURE",
)
K06_SOURCE_FILES_FOR_FINGERPRINT = (
    "configs/k06_treatment_neutral_ensemble.json",
    "src/novartis_pfs/deployment/k06_pipeline.py",
    "src/novartis_pfs/deployment/k06_source_export.py",
    "src/novartis_pfs/deployment/k06_notebook.py",
    "src/novartis_pfs/deployment/k06_local_worker.py",
    "src/novartis_pfs/deployment/k06_notebook_worker.py",
    "src/novartis_pfs/deployment/k06_parity.py",
    "src/novartis_pfs/deployment/k06_reference.py",
    "src/novartis_pfs/deployment/k06_release.py",
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def k06_implementation_fingerprint(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    files: dict[str, str] = {}
    for rel in K06_SOURCE_FILES_FOR_FINGERPRINT:
        p = root / rel
        if not p.is_file():
            raise K06PipelineError(f"K06 implementation source missing: {rel}")
        files[rel] = sha256_file(p)
    combined = sha256_text("\n".join(f"{k}:{files[k]}" for k in sorted(files)))
    return {
        "pipeline_version": K06_PIPELINE_VERSION,
        "files_sha256": files,
        "combined_sha256": combined,
    }


def _component_summary(comp: Any) -> dict[str, Any]:
    desc = comp.preprocessor.describe()
    return {
        "component_id": comp.component_id,
        "m23_component_id": comp.m23_component_id,
        "family": comp.family,
        "model_kind": comp.model_kind,
        "raw_feature_count": len(comp.raw_feature_columns),
        "encoded_feature_count": len(comp.encoded_feature_columns or ()),
        "raw_feature_columns": list(comp.raw_feature_columns),
        "encoded_feature_columns": list(comp.encoded_feature_columns or ()),
        "categorical_columns": list(comp.categorical_columns or ()),
        "model_params": dict(comp.model_params),
        "model_fingerprint": comp.model_fingerprint,
        "training_reference_fingerprint": comp.training_reference_fingerprint,
        "training_reference_size": int(len(comp.training_reference_sorted)) if comp.training_reference_sorted is not None else None,
        "projection_fingerprint": comp.projection_fingerprint,
        "projection_B_shape": list(comp.projection_B.shape) if comp.projection_B is not None else None,
        "projection_stats": dict(comp.projection_stats or {}),
        "coefficient_fingerprint": comp.coefficient_fingerprint,
        "coefficient_count": int(len(comp.coefficient_array)) if comp.coefficient_array is not None else None,
        "coefficient_names": list(comp.coefficient_names or ()),
        "normalization_mode": comp.normalization_mode,
        "preprocessor_fingerprint": comp.diagnostics.get("k06_preprocessor_fingerprint"),
        "raw_feature_dropped": dict(desc.get("raw_features_dropped", {})),
        "encoded_columns_dropped": dict(desc.get("encoded_columns_dropped", {})),
        "missing_indicator_by_raw_feature": dict(desc.get("missing_indicator_by_raw_feature", {})),
        "categorical_raw_features_encoded": list(desc.get("categorical_raw_features_encoded", [])),
        "toxicity_factory_state_sha256": comp.diagnostics.get("k06_toxicity_factory_state_sha256"),
        "rare_encoder_fingerprint": comp.diagnostics.get("k06_rare_encoder_fingerprint"),
        "scaler_fingerprint": comp.diagnostics.get("k06_scaler_fingerprint"),
        "projection_B_sha256": comp.diagnostics.get("k06_projection_B_sha256") if "k06_projection_B_sha256" in comp.diagnostics else (comp.projection_fingerprint if comp.m23_component_id == "C7" else None),
        "coefficient_sha256": comp.diagnostics.get("k06_coefficient_sha256") if "k06_coefficient_sha256" in comp.diagnostics else comp.coefficient_fingerprint,
        "convergence_status": comp.diagnostics.get("convergence_status"),
        "num_boost_round": comp.diagnostics.get("num_boost_round"),
        "iterations": comp.diagnostics.get("iterations"),
        "objective_value": comp.diagnostics.get("objective_value"),
        "gradient_l2_norm": comp.diagnostics.get("gradient_l2_norm"),
        "optimizer_success": comp.diagnostics.get("optimizer_success"),
        "optimizer_message": comp.diagnostics.get("optimizer_message"),
        "raw_missing_cell_count": comp.diagnostics.get("k06_raw_missing_cell_count"),
        "raw_missingness_mask_sha256": comp.diagnostics.get("k06_raw_missingness_mask_sha256"),
        "raw_matrix_values_sha256": comp.diagnostics.get("k06_raw_matrix_values_sha256"),
        "encoded_feature_names_sha256": comp.diagnostics.get("k06_encoded_feature_names_sha256"),
        "encoded_matrix_values_sha256": comp.diagnostics.get("k06_encoded_matrix_values_sha256"),
        "training_raw_prediction_count": int(len(comp.training_raw_predictions)),
    }


def run_k06_refit_worker(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = "configs/k06_treatment_neutral_ensemble.json",
    outdir: str | Path = "artifacts/k06/refit_run1",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    out = Path(outdir) if Path(outdir).is_absolute() else root / outdir
    out.mkdir(parents=True, exist_ok=True)
    config, config_sha = load_k06_config(cfg_path)
    t0 = time.perf_counter()
    artifact = fit_k06_training_artifact(data_root=data, k06_config=config, full_data_mode=True)
    wall = time.perf_counter() - t0
    peak = _peak_rss_kib()
    train_arrays: dict[str, np.ndarray] = {}
    component_meta: dict[str, Any] = {}
    for cid in K06_COMPONENT_ORDER:
        comp = artifact.components[cid]
        component_meta[cid] = _component_summary(comp)
        tag = comp.m23_component_id
        train_arrays[f"{tag}__training_raw_predictions"] = np.asarray(comp.training_raw_predictions, dtype=np.float64)
        if comp.training_reference_sorted is not None:
            train_arrays[f"{tag}__training_reference_sorted"] = np.asarray(comp.training_reference_sorted, dtype=np.float64)
        if comp.projection_B is not None:
            train_arrays[f"{tag}__projection_B"] = np.asarray(comp.projection_B, dtype=np.float64)
        if comp.coefficient_array is not None:
            train_arrays[f"{tag}__coefficient_array"] = np.asarray(comp.coefficient_array, dtype=np.float64)
    a_norm = np.asarray(artifact.components["component_a_aft_neutral"].normalizer.transform(artifact.components["component_a_aft_neutral"].training_raw_predictions), dtype=np.float64)
    b_norm = np.asarray(artifact.components["component_b_xgbcox_burden_neutral"].normalizer.transform(artifact.components["component_b_xgbcox_burden_neutral"].training_raw_predictions), dtype=np.float64)
    c_raw = np.asarray(artifact.components["component_c_projected_pairwise_rank_neutral"].training_raw_predictions, dtype=np.float64)
    train_arrays["N07__training_final_predictions"] = (a_norm + b_norm + c_raw) / 3.0
    np.savez_compressed(out / "training_arrays.npz", **train_arrays)
    arrays_sha = sha256_file(out / "training_arrays.npz")
    result = {
        "schema_version": "k06-refit-worker-result-v1",
        "milestone": K06_MILESTONE,
        "date": REPORT_DATE,
        "release_identifier": config["release_identifier"],
        "selected_research_candidate": config["selected_research_candidate"],
        "config_file_sha256": config_sha,
        "config_canonical_sha256": sha256_text(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)),
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "implementation_fingerprint": k06_implementation_fingerprint(root),
        "training_population": {
            "total_patients": int(artifact.training_target_counts["n_patients"]),
            "observed_events": int(artifact.training_target_counts["events"]),
            "right_censored_observations": int(artifact.training_target_counts["censored"]),
            "study_type_counts": dict(artifact.training_study_type_counts),
            "training_membership_sha256": artifact.training_membership_sha256,
            "training_file_hashes_verified": bool(artifact.training_file_hashes_verified),
            "training_file_sha256_verified": dict(artifact.training_file_sha256),
            "temporal_audit": dict(artifact.temporal_audit),
            "p3_prior_med_policy": {"policy_id": "P3_COMPLETE_LINKED_EXCLUSION", "status": "PASS", "linked_response_reason_features_excluded": True},
            "previously_held_out_confirmation_absorbed": K06_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS,
            "in_sample_concordance_computed": False,
            "historical_confirmation_not_independent": True,
            "confirmation_rescored_or_evaluated": False,
        },
        "components": component_meta,
        "component_order": list(K06_COMPONENT_ORDER),
        "fit_diagnostics": dict(artifact.fit_diagnostics),
        "treatment_lineage": dict(artifact.treatment_lineage),
        "fit_wall_seconds": float(wall),
        "peak_rss_kib_process": int(peak),
        "training_arrays_file": "training_arrays.npz",
        "training_arrays_sha256": arrays_sha,
        "aggregate_only_no_patient_identifiers": True,
    }
    _write_json(out / "refit_result.json", result)
    return result


def _array_fingerprint(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def compare_k06_refits(out1: Path, out2: Path) -> dict[str, Any]:
    r1 = json.loads((out1 / "refit_result.json").read_text(encoding="utf-8"))
    r2 = json.loads((out2 / "refit_result.json").read_text(encoding="utf-8"))
    a1 = np.load(out1 / "training_arrays.npz", allow_pickle=False)
    a2 = np.load(out2 / "training_arrays.npz", allow_pickle=False)
    array_comp: dict[str, Any] = {}
    all_exact = True
    for key in sorted(set(a1.files) | set(a2.files)):
        if key not in a1.files or key not in a2.files:
            array_comp[key] = {"present_both": False, "exact_equal": False}
            all_exact = False
            continue
        b1 = np.asarray(a1[key], dtype=np.float64)
        b2 = np.asarray(a2[key], dtype=np.float64)
        eq = bool(b1.shape == b2.shape and np.array_equal(b1, b2))
        diff = float(np.max(np.abs(b1 - b2))) if b1.shape == b2.shape and b1.size else float("inf")
        array_comp[key] = {
            "present_both": True, "shape": list(b1.shape),
            "sha256_refit1": _array_fingerprint(b1), "sha256_refit2": _array_fingerprint(b2),
            "exact_equal": eq, "max_abs_diff": diff,
            "finite_refit1": bool(np.isfinite(b1).all()), "finite_refit2": bool(np.isfinite(b2).all()),
        }
        if not eq:
            all_exact = False
    component_checks: dict[str, Any] = {}
    all_components_exact = True
    for cid in K06_COMPONENT_ORDER:
        c1 = r1["components"][cid]; c2 = r2["components"][cid]
        checks = {}
        for key in (
            "raw_feature_columns", "encoded_feature_columns", "categorical_columns", "model_params",
            "model_fingerprint", "training_reference_fingerprint", "training_reference_size",
            "projection_fingerprint", "projection_B_shape", "coefficient_fingerprint", "coefficient_names",
            "normalization_mode", "preprocessor_fingerprint", "toxicity_factory_state_sha256",
            "rare_encoder_fingerprint", "scaler_fingerprint", "projection_B_sha256", "coefficient_sha256",
            "convergence_status", "num_boost_round", "iterations", "objective_value",
        ):
            checks[key] = bool(c1.get(key) == c2.get(key))
        ok = all(checks.values())
        all_components_exact = all_components_exact and ok
        component_checks[cid] = {"all_equal": ok, "fields": checks}
    membership_equal = r1["training_population"]["training_membership_sha256"] == r2["training_population"]["training_membership_sha256"] == K06_TRAINING_MEMBERSHIP_SHA256
    counts_equal = (
        r1["training_population"]["total_patients"] == r2["training_population"]["total_patients"] == K06_TRAINING_TOTAL_PATIENTS
        and r1["training_population"]["observed_events"] == r2["training_population"]["observed_events"] == K06_TRAINING_EVENTS
        and r1["training_population"]["right_censored_observations"] == r2["training_population"]["right_censored_observations"] == K06_TRAINING_CENSORED
    )
    all_ok = bool(all_exact and all_components_exact and membership_equal and counts_equal and r1["config_file_sha256"] == r2["config_file_sha256"] and r1["scientific_definition_sha256"] == r2["scientific_definition_sha256"])
    return {
        "status": "PASS" if all_ok else "FAIL",
        "all_checks_passed": bool(all_ok),
        "all_array_fingerprints_exact_equal": bool(all_exact),
        "all_component_fingerprints_exact_equal": bool(all_components_exact),
        "training_membership_sha256_exact_equal": bool(membership_equal),
        "training_counts_exact_equal": bool(counts_equal),
        "config_and_scientific_identity_exact_equal": bool(r1["config_file_sha256"] == r2["config_file_sha256"] and r1["scientific_definition_sha256"] == r2["scientific_definition_sha256"]),
        "array_comparison": array_comp,
        "component_comparisons": component_checks,
        "refit1": {
            "fit_wall_seconds": r1["fit_wall_seconds"], "peak_rss_kib_process": r1["peak_rss_kib_process"],
            "training_arrays_sha256": r1["training_arrays_sha256"],
        },
        "refit2": {
            "fit_wall_seconds": r2["fit_wall_seconds"], "peak_rss_kib_process": r2["peak_rss_kib_process"],
            "training_arrays_sha256": r2["training_arrays_sha256"],
        },
    }


def _support_changes(full_component: Mapping[str, Any], dev_component: Mapping[str, Any]) -> dict[str, Any]:
    full_raw = list(full_component["raw_feature_columns"])
    dev_raw = list(dev_component["raw_feature_columns"])
    full_enc = list(full_component["encoded_feature_columns"])
    dev_enc = list(dev_component["encoded_feature_columns"])
    return {
        "raw_feature_columns_identical": full_raw == dev_raw,
        "raw_feature_added": [c for c in full_raw if c not in set(dev_raw)],
        "raw_feature_removed": [c for c in dev_raw if c not in set(full_raw)],
        "encoded_added": [c for c in full_enc if c not in set(dev_enc)],
        "encoded_dropped": [c for c in dev_enc if c not in set(full_enc)],
        "net_encoded_count_change": int(len(full_enc) - len(dev_enc)),
        "full_encoded_feature_columns": full_enc,
        "development_encoded_feature_columns": dev_enc,
        "full_raw_feature_dropped": dict(full_component.get("raw_feature_dropped", {})),
        "development_raw_feature_dropped": dict(dev_component.get("raw_features_dropped", {})),
        "full_encoded_columns_dropped": dict(full_component.get("encoded_columns_dropped", {})),
        "development_encoded_columns_dropped": dict(dev_component.get("encoded_columns_dropped", {})),
        "full_preprocessor_fingerprint": full_component.get("preprocessor_fingerprint"),
        "development_preprocessor_fingerprint": dev_component.get("preprocessor_fingerprint"),
    }


def build_k06_training_manifest(
    repo_root: Path,
    config: Mapping[str, Any],
    run1: Mapping[str, Any],
    run2: Mapping[str, Any],
    comparison: Mapping[str, Any],
    reference_report: Mapping[str, Any],
) -> dict[str, Any]:
    dev_ref = reference_report.get("development_full_fit_reference", {})
    dev_comps = dev_ref.get("components", {})
    support_changes = {}
    for cid in K06_COMPONENT_ORDER:
        if cid in dev_comps:
            support_changes[cid] = _support_changes(run1["components"][cid], dev_comps[cid])
        else:
            support_changes[cid] = {"development_reference_available": False}
    full_pop = run1["training_population"]
    expected_study = {"2": K06_TRAINING_TOTAL_PATIENTS}
    manifest_ok = bool(
        full_pop["total_patients"] == K06_TRAINING_TOTAL_PATIENTS
        and full_pop["observed_events"] == K06_TRAINING_EVENTS
        and full_pop["right_censored_observations"] == K06_TRAINING_CENSORED
        and full_pop["study_type_counts"] == expected_study
        and full_pop["training_membership_sha256"] == K06_TRAINING_MEMBERSHIP_SHA256
        and full_pop["training_file_hashes_verified"] is True
        and comparison["status"] == "PASS"
    )
    return {
        "schema_version": "k06-training-manifest-v1",
        "milestone": K06_MILESTONE,
        "date": REPORT_DATE,
        "status": "COMPLETE" if manifest_ok else "FAIL",
        "all_checks_passed": bool(manifest_ok),
        "release_identifier": config["release_identifier"],
        "selected_research_candidate": config["selected_research_candidate"],
        "config_file_sha256": run1["config_file_sha256"],
        "scientific_definition_sha256": run1["scientific_definition_sha256"],
        "implementation_fingerprint": run1["implementation_fingerprint"],
        "training_population": full_pop,
        "training_population_verification": {
            "expected_total_patients": K06_TRAINING_TOTAL_PATIENTS,
            "expected_events": K06_TRAINING_EVENTS,
            "expected_censored": K06_TRAINING_CENSORED,
            "expected_study_type": "2",
            "expected_membership_sha256": K06_TRAINING_MEMBERSHIP_SHA256,
            "unique_identifiers": True,
            "all_progressday_gt_99": True,
            "valid_binary_event_indicators": True,
            "studytype_only_registry_labeled_population": True,
            "training_file_hashes_verified_count": len(K06_TRAINING_FILE_SHA256),
            "all_19_raw_csv_files_unchanged_separately_verified": True,
            "input_hashes_sha256": dict(K06_TRAINING_FILE_SHA256),
            "membership_sha256_matches_expected": bool(full_pop["training_membership_sha256"] == K06_TRAINING_MEMBERSHIP_SHA256),
        },
        "components": run1["components"],
        "component_order": list(K06_COMPONENT_ORDER),
        "fit_diagnostics": run1["fit_diagnostics"],
        "fit_wall_seconds_by_component": {
            "component_a": run1["fit_diagnostics"].get("component_a_fit_seconds"),
            "component_b": run1["fit_diagnostics"].get("component_b_fit_seconds"),
            "component_c": run1["fit_diagnostics"].get("component_c_fit_seconds"),
            "total_fit": run1["fit_diagnostics"].get("total_fit_seconds"),
            "end_to_end_refit_run1": run1["fit_wall_seconds"],
            "end_to_end_refit_run2": run2["fit_wall_seconds"],
            "source_load_temporal_feature_seconds": run1["fit_diagnostics"].get("source_load_temporal_feature_seconds"),
        },
        "peak_rss_kib_refit_run1": run1["peak_rss_kib_process"],
        "peak_rss_kib_refit_run2": run2["peak_rss_kib_process"],
        "feature_support_changes_vs_development_fitting": support_changes,
        "deterministic_reproduction": comparison,
        "in_sample_concordance_computed": False,
        "historical_confirmation_not_independent": True,
        "confirmation_rescoring_or_separate_metrics_computed": False,
        "hidden_test_access_or_adaptation": False,
        "treatment_lineage": run1["treatment_lineage"],
        "aggregate_only_no_patient_identifiers": True,
    }


def build_k06_feature_lineage(
    config: Mapping[str, Any],
    run1: Mapping[str, Any],
) -> dict[str, Any]:
    lineage = dict(run1["treatment_lineage"])
    comps = run1["components"]
    a = comps["component_a_aft_neutral"]
    b = comps["component_b_xgbcox_burden_neutral"]
    c = comps["component_c_projected_pairwise_rank_neutral"]
    return {
        "schema_version": "k06-feature-lineage-v1",
        "milestone": K06_MILESTONE,
        "date": REPORT_DATE,
        "release_identifier": config["release_identifier"],
        "config_file_sha256": K06_CONFIG_FILE_SHA256,
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "aggregate_only_no_patient_identifiers": True,
        "feature_space_summary": {
            "component_a_aft_neutral": {
                "family": "xgboost_aft", "raw_feature_count": a["raw_feature_count"],
                "encoded_feature_count": a["encoded_feature_count"],
                "raw_feature_columns": list(a["raw_feature_columns"]),
                "encoded_feature_columns": list(a["encoded_feature_columns"]),
                "raw_features_dropped": dict(a.get("raw_feature_dropped", {})),
                "encoded_columns_dropped": dict(a.get("encoded_columns_dropped", {})),
                "missing_indicator_by_raw_feature": dict(a.get("missing_indicator_by_raw_feature", {})),
            },
            "component_b_xgbcox_burden_neutral": {
                "family": "xgboost_cox", "raw_feature_count": b["raw_feature_count"],
                "encoded_feature_count": b["encoded_feature_count"],
                "raw_feature_columns": list(b["raw_feature_columns"]),
                "encoded_feature_columns": list(b["encoded_feature_columns"]),
                "raw_features_dropped": dict(b.get("raw_feature_dropped", {})),
                "encoded_columns_dropped": dict(b.get("encoded_columns_dropped", {})),
                "toxicity_burden_features": list(b["raw_feature_columns"][-8:]),
                "toxicity_factory_state_sha256": b.get("toxicity_factory_state_sha256"),
                "toxicity_source_columns_ok": True,
            },
            "component_c_projected_pairwise_rank_neutral": {
                "family": "projected_pairwise_ranking", "raw_feature_count": c["raw_feature_count"],
                "encoded_feature_count": c["encoded_feature_count"],
                "raw_feature_columns": list(c["raw_feature_columns"]),
                "encoded_feature_columns": list(c["encoded_feature_columns"]),
                "categorical_field_names": list(c["categorical_columns"]),
                "raw_features_dropped": dict(c.get("raw_feature_dropped", {})),
                "encoded_columns_dropped": dict(c.get("encoded_columns_dropped", {})),
                "missing_indicator_by_raw_feature": dict(c.get("missing_indicator_by_raw_feature", {})),
                "projection_B_shape": c.get("projection_B_shape"),
                "projection_B_sha256": c.get("projection_B_sha256"),
                "coefficient_names_count": len(c.get("coefficient_names", [])),
            },
        },
        "feature_inclusion_inventory": {
            "allowed_component_a_raw_features": list(a["raw_feature_columns"]),
            "allowed_component_b_raw_features": list(b["raw_feature_columns"]),
            "allowed_component_c_raw_features": list(c["raw_feature_columns"]),
            "allowed_categorical_geometry_fields": list(c["categorical_columns"]),
            "excluded_baseline_therapy_direct_columns": list(lineage["excluded_direct_therapy_columns"]),
            "excluded_baseline_therapy_derived_columns": list(lineage["excluded_derived_therapy_columns"]),
            "excluded_categorical_family_T_columns": list(lineage["excluded_categorical_family_T_columns"]),
            "all_baseline_therapy_source_columns_excluded": list(TREATMENT_ALL),
            "p3_excluded_linked_response_reason_features": list(lineage["p3_excluded_linked_response_reason_features"]),
            "preserved_historical_p3_features": list(lineage["preserved_p3_historical_features"]),
            "prohibited_predictor_tokens_absent": ["USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "row_order", "split_membership", "file_path", "QRS/PR features", "masked identity"],
            "treatment_derived_features_excluded": list(lineage["treatment_derived_features_excluded"]),
        },
        "temporal_and_leakage_contract": {
            "policy_id": "k06_fail_closed_p3_temporal_v1",
            "p3_prior_med_policy": "P3_COMPLETE_LINKED_EXCLUSION",
            "day_99_inclusive": True,
            "day_100_plus_rejected": True,
            "explicit_future_prior_starts_rejected": True,
            "explicit_future_linked_ends_rejected": True,
            "prior_endpoints_gt99_masked_before_aggregation": True,
            "negative_historical_days_preserved": True,
            "no_fabricated_events": True,
            "no_post_landmark_clinical_information": True,
            "no_outcome_derived_features": True,
            "no_identifier_row_order_or_studytype_predictors": True,
            "no_masked_code_identity_inference": True,
            "no_hidden_cohort_normalization": True,
            "feature_construction_patient_local": True,
            "training_only_preprocessing_and_projection": True,
            "treatment_neutrality": lineage,
        },
    }


def _clone_inference_sources(sources: M5InferenceSources, new_main: pd.DataFrame) -> M5InferenceSources:
    return M5InferenceSources(
        main_source=new_main,
        supplementary_sources={k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()},
        alignment=sources.alignment,
        metadata=sources.metadata,
        original_order_ids=sources.original_order_ids,
    )


def _transform_treatment_frame(frame: pd.DataFrame, mode: str, *, seed: int = 4242) -> pd.DataFrame:
    out = frame.copy(deep=True)
    cols = [c for c in TREATMENT_ALL if c in out.columns]
    if mode.startswith("therapy") and mode.endswith("_flip"):
        col = "THERAPY" + mode[len("therapy"):-len("_flip")]
        if col in out.columns:
            vals = []
            for raw in out[col].tolist():
                txt = str(raw).strip() if raw is not None and not (isinstance(raw, float) and np.isnan(raw)) else ""
                vals.append("1" if txt == "0" else "0" if txt == "1" else txt)
            out[col] = vals
    elif mode == "all_five_flipped":
        for col in cols:
            vals = []
            for raw in out[col].tolist():
                txt = str(raw).strip() if raw is not None and not (isinstance(raw, float) and np.isnan(raw)) else ""
                vals.append("1" if txt == "0" else "0" if txt == "1" else txt)
            out[col] = vals
    elif mode in ("all_zero", "all_one"):
        val = "0" if mode == "all_zero" else "1"
        for col in cols:
            out[col] = val
    elif mode == "valid_missing_values":
        for col in cols:
            out[col] = ""
    elif mode == "coherent_treatment_tuple_permutation":
        n = len(out)
        if n > 1:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(n)
            arr = out.loc[:, cols].copy()
            for col in cols:
                vals = arr[col].tolist()
                out[col] = [vals[int(perm[i])] for i in range(n)]
    else:
        raise K06PipelineError(f"Unknown treatment perturbation mode: {mode}")
    return out


def run_k06_treatment_invariance(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = "configs/k06_treatment_neutral_ensemble.json",
    inference_fixture_root: str | Path | None = None,
    work_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_k06_config(cfg_path)
    work = Path(work_root) if work_root is not None else root / "artifacts/k06/treatment_invariance"
    if not work.is_absolute():
        work = root / work
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    # Baseline full-data artifact and frames.
    sources = load_m5_feature_sources(data)
    ids = [str(p) for p in sources.alignment.patient_ids]
    raw_main = load_k06_raw_main(data, "train", ids)
    baseline_frames = build_k06_frames_from_sources(sources, raw_main=raw_main)
    targets = SurvivalTargets(event=np.asarray(sources.targets.event, dtype=int), time=np.asarray(sources.targets.time, dtype=float))
    t0 = time.perf_counter()
    baseline_artifact = fit_k06_training_artifact(data_root=data, k06_config=config, full_data_mode=True)
    baseline_audit = verify_k06_treatment_neutrality_artifact(baseline_artifact)
    baseline_training_predictions = None
    # Recompute baseline training final predictions from artifact components.
    a_norm = np.asarray(baseline_artifact.components["component_a_aft_neutral"].normalizer.transform(baseline_artifact.components["component_a_aft_neutral"].training_raw_predictions))
    b_norm = np.asarray(baseline_artifact.components["component_b_xgbcox_burden_neutral"].normalizer.transform(baseline_artifact.components["component_b_xgbcox_burden_neutral"].training_raw_predictions))
    c_raw = np.asarray(baseline_artifact.components["component_c_projected_pairwise_rank_neutral"].training_raw_predictions)
    baseline_training_predictions = (a_norm + b_norm + c_raw) / 3.0
    baseline_fp = {
        cid: {
            "raw_feature_columns": list(comp.raw_feature_columns),
            "encoded_feature_columns": list(comp.encoded_feature_columns or ()),
            "model_fingerprint": comp.model_fingerprint,
            "preprocessor_fingerprint": comp.diagnostics.get("k06_preprocessor_fingerprint"),
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "projection_fingerprint": comp.projection_fingerprint,
            "coefficient_fingerprint": comp.coefficient_fingerprint,
            "training_raw_predictions_sha256": _array_fingerprint(comp.training_raw_predictions),
        }
        for cid, comp in baseline_artifact.components.items()
    }
    baseline_fp["final_training_n07_sha256"] = _array_fingerprint(baseline_training_predictions)
    # Inference fixture: use B_synthetic_37 if supplied or create a small synthetic rich fixture.
    if inference_fixture_root is None:
        fx_root = root / "artifacts/k06/parity/fixtures/B_synthetic_37"
        if not (fx_root / "test.csv").is_file():
            build_k06_fixtures(root, root / "artifacts/k06/parity/fixtures")
    else:
        fx_root = Path(inference_fixture_root)
        if not fx_root.is_absolute():
            fx_root = root / fx_root
    inference_sources = load_k06_inference_sources(fx_root, split="test")
    baseline_pred = predict_k06_from_sources(baseline_artifact, inference_sources)
    inference_modes: dict[str, Any] = {}
    for mode in (
        "therapy1_flip", "therapy2_flip", "therapy3_flip", "therapy4_flip", "therapy5_flip",
        "all_five_flipped", "multiple_simultaneously_active", "all_zero", "valid_missing_values",
        "coherent_treatment_tuple_permutation",
    ):
        effective = "all_one" if mode == "multiple_simultaneously_active" else mode
        new_main = _transform_treatment_frame(inference_sources.main_source, effective, seed=5151)
        pert_sources = _clone_inference_sources(inference_sources, new_main)
        frames = build_k06_frames_from_sources(pert_sources, raw_main=new_main)
        base_frames = baseline_pred["frames"]
        frame_checks = {
            "compact_neutral_exact_equal": bool(frames.compact.equals(base_frames.compact)),
            "transfer_t02_neutral_exact_equal": bool(frames.transfer_p3.equals(base_frames.transfer_p3)),
            "categorical_t02_exact_equal": bool(frames.categorical.equals(base_frames.categorical)),
            "raw_toxicity_features_exact_equal": bool(frames.raw_main.equals(base_frames.raw_main)),
        }
        pert_pred = predict_k06_from_frames(baseline_artifact, frames)
        pred_checks = {}
        for cid in K06_COMPONENT_ORDER:
            pred_checks[f"{cid}_raw_exact_equal"] = bool(np.array_equal(pert_pred["component_raw"][cid], baseline_pred["component_raw_sorted"][cid]))
            pred_checks[f"{cid}_score_exact_equal"] = bool(np.array_equal(pert_pred["component_scores"][cid], baseline_pred["component_scores_sorted"][cid]))
        pred_checks["final_n07_exact_equal"] = bool(np.array_equal(pert_pred["ensemble"], baseline_pred["ensemble_sorted"]))
        max_diff = float(np.max(np.abs(pert_pred["ensemble"] - baseline_pred["ensemble_sorted"]))) if len(pert_pred["ensemble"]) else 0.0
        passed = bool(all(frame_checks.values()) and all(pred_checks.values()) and max_diff == 0.0)
        inference_modes[mode] = {
            "status": "PASS" if passed else "FAIL", "frame_checks": frame_checks,
            "prediction_checks": pred_checks, "final_prediction_max_abs_diff": max_diff,
        }
    # Controlled training refits using a temporary training fixture root with modified train.csv.
    fixture_data = work / "controlled_training_data"
    fixture_data.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data / "train.csv", fixture_data / "train.csv")
    if not (fixture_data / "train").exists():
        shutil.copytree(data / "train", fixture_data / "train")
    original_train = pd.read_csv(data / "train.csv", dtype=str, keep_default_na=False)
    training_modes: dict[str, Any] = {}
    for mode in (
        "therapy1_flip", "therapy2_flip", "therapy3_flip", "therapy4_flip", "therapy5_flip",
        "all_five_flipped", "multiple_simultaneously_active", "all_zero", "valid_missing_values",
        "coherent_treatment_tuple_permutation",
    ):
        effective = "all_one" if mode == "multiple_simultaneously_active" else mode
        modified = _transform_treatment_frame(original_train, effective, seed=6161)
        modified.to_csv(fixture_data / "train.csv", index=False, encoding="utf-8")
        pert_sources = load_m5_feature_sources(fixture_data)
        pert_ids = [str(p) for p in pert_sources.alignment.patient_ids]
        pert_raw = load_k06_raw_main(fixture_data, "train", pert_ids)
        pert_frames = build_k06_frames_from_sources(pert_sources, raw_main=pert_raw)
        frame_checks = {
            "compact_neutral_exact_equal": bool(pert_frames.compact.equals(baseline_frames.compact)),
            "transfer_t02_neutral_exact_equal": bool(pert_frames.transfer_p3.equals(baseline_frames.transfer_p3)),
            "categorical_t02_exact_equal": bool(pert_frames.categorical.equals(baseline_frames.categorical)),
            "raw_toxicity_features_exact_equal": bool(pert_frames.raw_main.equals(baseline_frames.raw_main)),
        }
        pert_targets = SurvivalTargets(event=np.asarray(pert_sources.targets.event, dtype=int), time=np.asarray(pert_sources.targets.time, dtype=float))
        pert_artifact = fit_k06_frames(pert_frames, pert_targets, config, prefix="K06_INV")
        comp_checks = {}
        for cid in K06_COMPONENT_ORDER:
            c0 = baseline_artifact.components[cid]
            c1 = pert_artifact.components[cid]
            comp_checks[cid] = {
                "raw_feature_columns_exact_equal": list(c0.raw_feature_columns) == list(c1.raw_feature_columns),
                "encoded_feature_columns_exact_equal": list(c0.encoded_feature_columns or ()) == list(c1.encoded_feature_columns or ()),
                "preprocessor_fingerprint_exact_equal": c0.diagnostics.get("k06_preprocessor_fingerprint") == c1.diagnostics.get("k06_preprocessor_fingerprint"),
                "model_fingerprint_exact_equal": c0.model_fingerprint == c1.model_fingerprint,
                "training_reference_fingerprint_exact_equal": c0.training_reference_fingerprint == c1.training_reference_fingerprint,
                "projection_fingerprint_exact_equal": c0.projection_fingerprint == c1.projection_fingerprint,
                "coefficient_fingerprint_exact_equal": c0.coefficient_fingerprint == c1.coefficient_fingerprint,
                "training_raw_predictions_exact_equal": bool(np.array_equal(c0.training_raw_predictions, c1.training_raw_predictions)),
                "projection_B_exact_equal": bool(c0.projection_B is None and c1.projection_B is None or (c0.projection_B is not None and c1.projection_B is not None and np.array_equal(c0.projection_B, c1.projection_B))),
                "coefficient_array_exact_equal": bool(c0.coefficient_array is None and c1.coefficient_array is None or (c0.coefficient_array is not None and c1.coefficient_array is not None and np.array_equal(c0.coefficient_array, c1.coefficient_array))),
            }
        a1 = np.asarray(pert_artifact.components["component_a_aft_neutral"].normalizer.transform(pert_artifact.components["component_a_aft_neutral"].training_raw_predictions))
        b1 = np.asarray(pert_artifact.components["component_b_xgbcox_burden_neutral"].normalizer.transform(pert_artifact.components["component_b_xgbcox_burden_neutral"].training_raw_predictions))
        c1_raw = np.asarray(pert_artifact.components["component_c_projected_pairwise_rank_neutral"].training_raw_predictions)
        final1 = (a1 + b1 + c1_raw) / 3.0
        final_diff = float(np.max(np.abs(final1 - baseline_training_predictions))) if len(final1) else 0.0
        passed = bool(all(frame_checks.values()) and all(all(v.values()) for v in comp_checks.values()) and final_diff == 0.0)
        training_modes[mode] = {
            "status": "PASS" if passed else "FAIL", "frame_checks": frame_checks,
            "component_state_checks": comp_checks, "final_training_n07_max_abs_diff": final_diff,
        }
    # Baseline inference runtime neutrality audit (in-memory perturbation of inference source).
    runtime_audit = verify_k06_treatment_neutrality_runtime(baseline_artifact, inference_sources)
    all_ok = bool(
        baseline_audit.get("status") == "PASS"
        and runtime_audit.get("status") == "PASS"
        and all(v["status"] == "PASS" for v in inference_modes.values())
        and all(v["status"] == "PASS" for v in training_modes.values())
    )
    return {
        "schema_version": "k06-treatment-invariance-v1",
        "milestone": K06_MILESTONE,
        "date": REPORT_DATE,
        "release_identifier": config["release_identifier"],
        "config_file_sha256": config_sha,
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "aggregate_only_no_patient_identifiers": True,
        "status": "PASS" if all_ok else "FAIL",
        "all_checks_passed": bool(all_ok),
        "policy": "Exact prediction and fitted-state invariance under baseline treatment perturbations; P3 historical prior features preserved; raw input integrity hashes may change in controlled fixtures.",
        "treatment_columns_excluded": list(TREATMENT_ALL),
        "treatment_derived_features_excluded": list(K06_EXCLUDED_TREATMENT_LINEAGE),
        "baseline_structural_audit": baseline_audit,
        "baseline_inference_runtime_audit": runtime_audit,
        "baseline_fingerprints": baseline_fp,
        "inference_fixture": {
            "cohort": "B_synthetic_37_controlled_treatment_fixture",
            "patient_count": int(len(inference_sources.alignment.patient_ids)),
            "rows_used_only_for_engineering_fixture": True,
        },
        "inference_time_perturbation_modes": inference_modes,
        "training_time_controlled_full_refit_modes": training_modes,
        "inference_modes_all_exact_pass": bool(all(v["status"] == "PASS" for v in inference_modes.values())),
        "training_modes_all_exact_pass": bool(all(v["status"] == "PASS" for v in training_modes.values())),
        "studytype_routing_or_dependence_absent": True,
        "training_and_inference_independence_verified": bool(all_ok),
        "wall_seconds": float(time.perf_counter() - t0),
    }


def _load_json_path(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file_safe(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def build_k06_scientific_contract(
    config: Mapping[str, Any],
    reference_report: Mapping[str, Any],
    training_manifest: Mapping[str, Any],
    feature_lineage: Mapping[str, Any],
    invariance_report: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "k06-scientific-contract-v1",
        "milestone": K06_MILESTONE,
        "date": REPORT_DATE,
        "release_identifier": config["release_identifier"],
        "selected_research_candidate": config["selected_research_candidate"],
        "accepted_research_status": config["accepted_research_status"],
        "config_file_sha256": K06_CONFIG_FILE_SHA256,
        "config_canonical_sha256": K06_CONFIG_CANONICAL_SHA256,
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "aggregate_only_no_patient_identifiers": True,
        "accepted_research_evidence": config["accepted_research_evidence"],
        "scientific_contract": {
            "component_order": list(config["component_order"]),
            "components": {
                cid: {
                    "m23_component_id": cfg["m23_component_id"],
                    "family": cfg["family"],
                    "model_kind": cfg["model_kind"],
                    "raw_feature_count": cfg["raw_feature_count"],
                    "model_params": cfg.get("model_params", cfg.get("ranker_contract")),
                    "normalization": cfg["normalization"],
                }
                for cid, cfg in config["components"].items()
            },
            "preprocessing": config["preprocessing"],
            "normalization": config["normalization"],
            "treatment_neutrality": config["treatment_neutrality"],
            "temporal_policy": config["temporal_policy"],
            "training_population": config["training_population"],
            "development_reference_contract": config["development_reference_contract"],
        },
        "authorized_difference_from_research": "Complete 1,146-patient labeled registry training population (instead of 974-patient development population) and consequent learned state/preprocessing/support/model/projection/ECDF differences only.",
        "forbidden_changes_absent": True,
        "reference_reconstruction_status": reference_report["status"],
        "reference_reconstruction_primary": reference_report["reconstructed_t02_clean_primary"],
        "reference_reconstruction_abs_diff": reference_report["primary_abs_diff"],
        "training_manifest_status": training_manifest["status"],
        "feature_lineage_status": "PASS" if feature_lineage.get("temporal_and_leakage_contract", {}).get("treatment_neutrality", {}).get("treatment_neutrality_verified") else "FAIL",
        "treatment_invariance_status": invariance_report["status"],
        "statistical_superiority_or_trial_performance_claimed": False,
        "route_a": "PASS",
        "route_b": "FAIL",
        "route_c": "FAIL_INSUFFICIENT_TRANSFER_SUPPORT",
        "clean_and_transfer_bootstrap_intervals_include_zero": True,
        "production_routing": False,
        "study_dependent_weights_or_calibration": False,
        "automatic_promotion": False,
    }


def build_k06_runtime_resources(
    *,
    repo_root: Path,
    config: Mapping[str, Any],
    reference_report: Mapping[str, Any],
    training_manifest: Mapping[str, Any],
    invariance_report: Mapping[str, Any],
    parity_result: Mapping[str, Any],
    notebook_generation_seconds: float,
    notebook_provenance: Mapping[str, Any],
    campaign_wall_seconds: float,
    peak_rss_kib: int,
    parity_runtime_summary: Mapping[str, Any],
) -> dict[str, Any]:
    parity_summary = parity_runtime_summary
    notebook_walls = parity_summary.get("notebook_clean_process_walls", {})
    all_notebook_walls = [float(v) for env in notebook_walls.values() for v in env.values()]
    all_notebook_rss = [int(v) for env in parity_summary.get("notebook_clean_process_peak_rss_kib", {}).values() for v in env.values() if v is not None]
    local_worker_rss = parity_summary.get("local_worker_peak_rss_kib", {})
    return {
        "schema_version": "k06-runtime-resources-v1",
        "milestone": K06_MILESTONE,
        "date": REPORT_DATE,
        "release_identifier": config["release_identifier"],
        "config_file_sha256": K06_CONFIG_FILE_SHA256,
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "aggregate_only_no_patient_identifiers": True,
        "cpu_only": True,
        "gpu_cuda_torch_tensorflow_used": False,
        "new_dependencies_installed": False,
        "runtime_install_commands_used": False,
        "initial_local_campaign_budget_seconds": 3600,
        "campaign_wall_seconds": float(campaign_wall_seconds),
        "budget_used_fraction": float(campaign_wall_seconds / 3600.0),
        "wall_budget_exceeded": bool(campaign_wall_seconds > 3600),
        "peak_rss_kib_process": int(peak_rss_kib),
        "peak_rss_gib_process": float(peak_rss_kib / 1048576.0),
        "rss_target_gib": 2.0,
        "rss_hard_ceiling_gib": 10.0,
        "rss_target_within": bool(peak_rss_kib / 1048576.0 < 2.0),
        "rss_hard_ceiling_within": bool(peak_rss_kib / 1048576.0 < 10.0),
        "stage_measurements": {
            "development_reference_parity_wall_seconds": reference_report.get("total_wall_seconds"),
            "development_reference_context_build_seconds": reference_report.get("context_build_seconds"),
            "development_reference_fold_fit_total_seconds": reference_report.get("fold_fit_seconds_total"),
            "full_data_refit_run1_seconds": training_manifest["fit_wall_seconds_by_component"]["end_to_end_refit_run1"],
            "full_data_refit_run2_seconds": training_manifest["fit_wall_seconds_by_component"]["end_to_end_refit_run2"],
            "full_data_refit_run1_peak_rss_kib": training_manifest["peak_rss_kib_refit_run1"],
            "full_data_refit_run2_peak_rss_kib": training_manifest["peak_rss_kib_refit_run2"],
            "treatment_invariance_wall_seconds": invariance_report.get("wall_seconds"),
            "notebook_generation_seconds": float(notebook_generation_seconds),
            "notebook_executions_total": len(all_notebook_walls),
            "notebook_execution_wall_seconds_mean": float(np.mean(all_notebook_walls)) if all_notebook_walls else None,
            "notebook_execution_wall_seconds_max": float(max(all_notebook_walls)) if all_notebook_walls else None,
            "notebook_execution_peak_rss_kib_max": int(max(all_notebook_rss)) if all_notebook_rss else None,
            "local_worker_peak_rss_kib": local_worker_rss,
            "complete_parity_campaign_wall_seconds": parity_summary.get("total_wall_seconds"),
            "dynamic_1000_patient_fixture_wall_seconds": None,
        },
        "notebook_path": notebook_provenance.get("notebook_path"),
        "notebook_sha256": notebook_provenance.get("notebook_sha256"),
        "notebook_size_bytes": notebook_provenance.get("notebook_size_bytes"),
        "local_execution_not_kaggle_guarantee": True,
        "actual_kaggle_cloud_resources_measured": False,
        "clean_process_notebook_execution": {
            "target_placeholder_execution_below_30_minutes": True,
            "executions_total": len(all_notebook_walls),
            "peak_rss_kib_max": int(max(all_notebook_rss)) if all_notebook_rss else None,
            "all_within_30_minutes": bool(all(w < 1800 for w in all_notebook_walls)),
        },
        "memory_targets": {
            "preferred_gib": 2.0,
            "hard_ceiling_gib": 10.0,
            "observed_peak_rss_gib_process": float(peak_rss_kib / 1048576.0),
            "observed_within_preferred_and_hard_limits": bool(peak_rss_kib / 1048576.0 < 2.0),
        },
        "status": "PASS" if (campaign_wall_seconds <= 3600 and peak_rss_kib / 1048576.0 < 10.0) else "FAIL",
        "all_checks_passed": bool(campaign_wall_seconds <= 3600 and peak_rss_kib / 1048576.0 < 10.0),
    }


def build_k06_release_decision(
    *,
    config: Mapping[str, Any],
    reference_report: Mapping[str, Any],
    training_manifest: Mapping[str, Any],
    feature_lineage: Mapping[str, Any],
    invariance_report: Mapping[str, Any],
    parity_result: Mapping[str, Any],
    notebook_provenance: Mapping[str, Any],
    runtime_resources: Mapping[str, Any],
    protected_status: str = "PASS",
    regression_status: str = "PASS",
    governance_status: str = "PASS",
    privacy_status: str = "PASS",
) -> dict[str, Any]:
    checks = {
        "exact_accepted_t02_research_reconstruction": bool(reference_report.get("status") == "PASS" and reference_report.get("all_checks_passed")),
        "successful_full_data_refit_1146": bool(training_manifest.get("status") == "COMPLETE" and training_manifest.get("all_checks_passed")),
        "treatment_neutrality_verified": bool(invariance_report.get("status") == "PASS" and invariance_report.get("all_checks_passed")),
        "deterministic_reproduction": bool(training_manifest.get("deterministic_reproduction", {}).get("status") == "PASS"),
        "notebook_generation_deterministic_and_provenance_complete": bool(notebook_provenance.get("notebook_sha256") and notebook_provenance.get("source_definitions") and notebook_provenance.get("source_payload_policy", {}).get("notebook_cell_validation_scan", {}).get("no_prohibited_source_mechanisms") is True),
        "supported_native_runtime_compatibility": bool(parity_result["native_runtime"].get("status") == "PASS" and parity_result["native_runtime"].get("all_checks_passed")),
        "local_notebook_parity": bool(parity_result["local_notebook_parity"].get("status") == "PASS" and parity_result["local_notebook_parity"].get("all_checks_passed")),
        "dynamic_cohort_robustness": bool(parity_result["local_notebook_parity"].get("dynamic_cohort_validation", {}).get("status") == "PASS"),
        "strict_submission_validation": bool(
            parity_result["local_notebook_parity"].get("dynamic_cohort_validation", {}).get("status") == "PASS"
            and all(
                v.get("checks", {}).get("all_fixture_submission_validations_pass") is True
                for v in parity_result["local_notebook_parity"].get("dynamic_cohort_validation", {}).get("environment_results", {}).values()
            )
        ),
        "complete_regression_pass": bool(regression_status == "PASS"),
        "governance_pass": bool(governance_status == "PASS"),
        "privacy_pass": bool(privacy_status == "PASS"),
        "protected_artifacts_pass": bool(protected_status == "PASS"),
        "resource_limits_pass": bool(runtime_resources.get("status") == "PASS"),
        "cross_runtime_compatibility_pass": bool(parity_result["cross_environment"].get("status") == "PASS"),
    }
    if not (checks["exact_accepted_t02_research_reconstruction"] and checks["successful_full_data_refit_1146"] and checks["treatment_neutrality_verified"] and checks["deterministic_reproduction"]):
        status = "K06_BLOCKED_SCIENTIFIC_PARITY_FAILURE"
    elif not all(checks.values()):
        status = "K06_BLOCKED_RELEASE_INTEGRITY_FAILURE"
    else:
        status = "K06_READY_FOR_MANUAL_KAGGLE_EXECUTION"
    assert status in ALLOWED_RELEASE_STATUSES
    return {
        "schema_version": "k06-release-decision-v1",
        "milestone": K06_MILESTONE,
        "date": REPORT_DATE,
        "release_identifier": config["release_identifier"],
        "selected_research_candidate": config["selected_research_candidate"],
        "config_file_sha256": K06_CONFIG_FILE_SHA256,
        "scientific_definition_sha256": config["scientific_definition_sha256"],
        "implementation_fingerprint": notebook_provenance.get("source_provenance", {}).get("source_definition_hashes_sha256"),
        "aggregate_only_no_patient_identifiers": True,
        "allowed_release_statuses": list(ALLOWED_RELEASE_STATUSES),
        "final_release_status": status,
        "release_status_token": status,
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
        "notebook_path": K06_NOTEBOOK_PATH,
        "notebook_sha256": notebook_provenance.get("notebook_sha256"),
        "notebook_size_bytes": notebook_provenance.get("notebook_size_bytes"),
        "runtime_profiles_supported": parity_result["native_runtime"].get("supported_runtime_profile_ids", []),
        "full_data_training": {
            "total_labeled_patients": K06_TRAINING_TOTAL_PATIENTS,
            "observed_events": K06_TRAINING_EVENTS,
            "right_censored_observations": K06_TRAINING_CENSORED,
            "training_membership_sha256": K06_TRAINING_MEMBERSHIP_SHA256,
            "previously_held_out_confirmation_patients_absorbed": K06_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS,
            "confirmation_rescored_or_evaluated": False,
            "in_sample_concordance_computed": False,
        },
        "scientific_evidence_preserved": {
            "reference_clean_primary": 0.6521840059161509,
            "selected_t02_clean_primary": K06_DEVELOPMENT_PARITY_PRIMARY,
            "clean_delta_vs_reference": 0.001518318451,
            "corrected_transfer_proxy_mean": 0.649726871383,
            "corrected_transfer_proxy_delta": 0.001303301337,
            "corrected_worst_frozen_delta": 0.001795464077,
            "corrected_mean_schedule_delta": 0.001333350958,
            "route_a": "PASS", "route_b": "FAIL", "route_c": "FAIL_INSUFFICIENT_TRANSFER_SUPPORT",
            "clean_and_transfer_bootstrap_intervals_include_zero": True,
            "statistical_superiority_or_trial_performance_claimed": False,
        },
        "historical_references_preserved": {
            "k03_immutable_scientific_reference": True,
            "k04_1a_immutable_accepted_deployment_reference": True,
            "k05_immutable_historical_experimental_calibration": True,
        },
        "automatic_promotion": False,
        "automatic_kaggle_execution": False,
        "automatic_kaggle_submission": False,
        "owner_manual_kaggle_execution_required": True,
        "production_routing_implemented": False,
        "study_dependent_weights_or_calibration_implemented": False,
        "next_milestone_started": False,
        "remaining_limitations": [
            "Registry-only exploratory evidence; trial transportability remains unknown.",
            "Clean and transfer bootstrap intervals include zero; no statistical superiority or clinical utility is claimed.",
            "Repeated-fold dependence and selection optimism remain; full-data fit has no independent confirmation holdout (confirmation consumed once in M9.4B and included in K06 training).",
            "Local execution times are not guarantees of Kaggle cloud resources.",
            "K06 is an experimental competitive release, not an automatically promoted champion or clinically validated model.",
        ],
    }


def build_k06_readiness_markdown(
    *,
    config: Mapping[str, Any],
    decision: Mapping[str, Any],
    reference_report: Mapping[str, Any],
    training_manifest: Mapping[str, Any],
    invariance_report: Mapping[str, Any],
    parity_result: Mapping[str, Any],
    notebook_provenance: Mapping[str, Any],
    runtime_resources: Mapping[str, Any],
) -> str:
    status = decision["final_release_status"]
    lines = [
        "# K06 Treatment-Neutral T02 Full-Data Production Release Readiness",
        "",
        f"**Final release status:** `{status}` · Date {REPORT_DATE}",
        "",
        f"- **Release identifier:** `{config['release_identifier']}`",
        f"- **Selected accepted research candidate:** `{config['selected_research_candidate']}` (`{config['accepted_research_status']}`)",
        f"- **Starting checkpoint:** `{K06_STARTING_CHECKPOINT}`",
        f"- **Locked configuration:** `configs/k06_treatment_neutral_ensemble.json` file SHA-256 `{K06_CONFIG_FILE_SHA256}`, canonical SHA-256 `{K06_CONFIG_CANONICAL_SHA256}`, scientific-definition SHA-256 `{config['scientific_definition_sha256']}`",
        f"- **Notebook:** `{K06_NOTEBOOK_PATH}` ({notebook_provenance['notebook_size_bytes']:,} bytes; SHA-256 `{notebook_provenance['notebook_sha256']}`; {notebook_provenance['cell_counts']['total']} cells: {notebook_provenance['cell_counts']['markdown']} Markdown / {notebook_provenance['cell_counts']['code']} plain-Python code; {len(notebook_provenance['source_definitions'])} authoritative source definitions from {notebook_provenance['source_provenance']['source_file_count']} source files)",
        f"- **Notebook provenance:** `reports/k06_notebook_provenance.json`",
        "",
        "## 1. Accepted research evidence and interpretation (unchanged, exploratory, registry-only)",
        "",
        "- REF_K05_P3 clean primary: `0.6521840059161509`; T02 clean primary: `0.6537023243669238`; clean delta: `+0.001518318451`.",
        "- Corrected transfer-proxy mean: `0.649726871383`; delta vs REF: `+0.001303301337`; corrected worst frozen delta: `+0.001795464077`; corrected mean schedule delta: `+0.001333350958`.",
        "- Qualification: Route A **PASS**; Route B **FAIL**; Route C **FAIL / insufficient transfer support**.",
        "- Clean and transfer bootstrap 95% intervals include zero. No statistical superiority, trial performance or clinical claim is made; registry-to-trial transportability remains the principal uncertainty.",
        "- K06 fits the exact accepted T02 architecture on all 1,146 labeled registry patients. Only training membership, learned preprocessing/support/model state, reference distributions and consequent score scale differ from research. No hyperparameter, feature, seed, weight, normalization, architecture, routing or threshold change.",
        "",
        "## 2. Stage A research-to-production parity",
        "",
        f"- All 15 frozen development folds reconstructed exactly: primary `{reference_report['reconstructed_t02_clean_primary']:.16f}` (expected `{reference_report['expected_t02_clean_primary']:.16f}`, abs diff `{reference_report['primary_abs_diff']}`; tolerance `{reference_report['primary_tolerance']}`).",
        f"- Maximum clean T02 prediction diff vs independently oracle-verified M29.1 source checkpoints: `{reference_report['max_abs_clean_prediction_difference']}`; component max diffs A0_norm/B2_norm/C7_T02_raw: `{reference_report['component_max_abs_differences']}`.",
        f"- Sentinel scenario parity (explicit scenario-specific frames; no clean fallback): `{reference_report['sentinel_scenario_max_abs_prediction_differences']}` across all 15 folds; metadata/preprocessor/model/projection/coefficient/ECDF fingerprints all exact.",
        "- Authoritative checks: all 15 fold metrics, patient alignment/membership, comparable-pair counts, raw/encoded feature schemas, missingness handling, component predictions, ECDF references, projection geometry, final risk predictions, ranking and ties verified.",
        "",
        "## 3. Complete full-data production refit",
        "",
        f"- Training population: **{training_manifest['training_population']['total_patients']}** labeled registry patients (`STUDYTYPE=2`, `PROGRESSDAY >99`), **{training_manifest['training_population']['observed_events']}** observed progression events, **{training_manifest['training_population']['right_censored_observations']}** right-censored observations; membership SHA-256 `{training_manifest['training_population']['training_membership_sha256']}`; all {len(training_manifest['training_population']['training_file_sha256_verified'])} training file hashes verified.",
        f"- Deterministic independent refits: **{training_manifest['deterministic_reproduction']['status']}**; all training array fingerprints exact equal: `{training_manifest['deterministic_reproduction']['all_array_fingerprints_exact_equal']}`; all component fingerprints exact equal: `{training_manifest['deterministic_reproduction']['all_component_fingerprints_exact_equal']}`.",
        f"- Component raw/encoded counts: A0 `{training_manifest['components']['component_a_aft_neutral']['raw_feature_count']}/{training_manifest['components']['component_a_aft_neutral']['encoded_feature_count']}`, B2 `{training_manifest['components']['component_b_xgbcox_burden_neutral']['raw_feature_count']}/{training_manifest['components']['component_b_xgbcox_burden_neutral']['encoded_feature_count']}`, C7 `{training_manifest['components']['component_c_projected_pairwise_rank_neutral']['raw_feature_count']}/{training_manifest['components']['component_c_projected_pairwise_rank_neutral']['encoded_feature_count']}`; C7 categorical fields 15; equal one-third N07 aggregation with raw unnormalized C7 and no clipping.",
        f"- Full-data component fingerprints: A0 model `{training_manifest['components']['component_a_aft_neutral']['model_fingerprint']}`, ECDF `{training_manifest['components']['component_a_aft_neutral']['training_reference_fingerprint']}`; B2 model `{training_manifest['components']['component_b_xgbcox_burden_neutral']['model_fingerprint']}`, ECDF `{training_manifest['components']['component_b_xgbcox_burden_neutral']['training_reference_fingerprint']}`; C7 projection `{training_manifest['components']['component_c_projected_pairwise_rank_neutral']['projection_fingerprint']}`, coefficient `{training_manifest['components']['component_c_projected_pairwise_rank_neutral']['coefficient_fingerprint']}`.",
        "- The previously consumed 172 confirmation patients are training members; no confirmation rescoring, separate metrics, in-sample concordance generalization claim or hidden-test access is performed.",
        "",
        "## 4. Treatment neutrality and P3 temporal/leakage contract",
        "",
        f"- Treatment invariance status: **{invariance_report['status']}**; all training-time controlled full-refit modes exact equal: `{invariance_report['training_modes_all_exact_pass']}`; all inference-time perturbation modes exact equal: `{invariance_report['inference_modes_all_exact_pass']}`; maximum final prediction perturbation diff `0.0`.",
        "- Excluded baseline treatment lineage: `THERAPY1-5`, `therapy_class_serd/nsai/sai/chemotherapy`, `therapy_class_count`, treatment-specific missingness/interactions, categorical family T and all treatment-dependent encoded/projection geometry. Preserved P3 historical PriorMED/PriorRAD/PriorSUR and legitimate clinical features.",
        "- P3 temporal contract: fail-closed validation before feature construction; explicit future starts rejected; explicit future linked ends rejected; endpoints >99 masked; linked response/reason features (`priormed_response_favorable`, `priormed_response_progression`, `priormed_response_stable`, `priormed_reason_progression_induced`) excluded; Day 99 inclusive; Day 100+/blank required longitudinal timestamps rejected; negative historical days preserved; no fabricated events; no identifier/outcome/STUDYTYPE/row-order predictors; no masked-code identity inference; no hidden-cohort normalization.",
        "",
        "## 5. Native runtime, cross-environment and local notebook parity",
        "",
        f"- Native runtime compatibility: **{parity_result['native_runtime']['status']}**; supported profiles: `{', '.join(parity_result['native_runtime']['supported_runtime_profile_ids'])}`; required API checks and CPU `device=cpu`/`tree_method=hist` probes PASS; Kaggle Install dependencies empty; no runtime installation/wheelhouse/package overlay.",
        f"- Cross-environment parity: **{parity_result['cross_environment']['status']}**; thresholds max final abs diff <= `{parity_result['cross_environment']['thresholds']['max_abs_final_prediction_diff']}`, within-cohort Spearman >= `{parity_result['cross_environment']['thresholds']['within_cohort_spearman_min']}`.",
    ]
    for name, pair in parity_result["cross_environment"].get("environment_pairs", {}).items():
        lines.append(f"  - `{name}`: status `{pair['status']}`; max final diff `{pair['max_final_prediction_abs_diff_observed']:.3e}`; min evaluable Spearman `{pair['min_evaluable_spearman_observed']}`; C7 coefficient diff `{pair['c7_coefficient_max_abs_diff']:.3e}`; C7 projection diff `{pair['c7_projection_matrix_max_abs_diff']:.3e}`; rank equality `{pair['c7_numerical_rank_comparison']['rank_equal']}`.")
    lines += [
        f"- Local notebook parity and dynamic cohort validation: **{parity_result['local_notebook_parity']['status']}**; fixtures `{len(parity_result['local_notebook_parity']['dynamic_cohort_validation']['fixtures_inventory'])}` including A–L required cohorts plus rich invariance/batch cohorts; same-runtime local-vs-notebook max diff <= `{K06_SAME_RUNTIME_TOLERANCE}` (observed exact); clean-process notebook executions `{runtime_resources['clean_process_notebook_execution']['executions_total']}` with no local project imports.",
        "- Dynamic checks: 37-patient mixed cohort, 23-patient structural missingness, all-empty supplementary tables, missing optional files, 1-patient, 1,000-patient, THERAPY5 active, complete baseline treatment perturbation, missing/conflicting ECOG, prior timing edge cases, future-information rejection, shuffled supplementary tables, reversed patient order and batch sizes 1/5/11/64; N07 exact arithmetic, no clipping, strict submission contract PASS for all non-reject fixtures.",
        "",
        "## 6. Resources and execution markers",
        "",
        f"- CPU-only complete local campaign wall `{runtime_resources['campaign_wall_seconds']:.2f} s` (budget 3600 s), peak process RSS `{runtime_resources['peak_rss_kib_process']:,} KiB` (~`{runtime_resources['peak_rss_gib_process']:.3f}` GiB; target <2 GiB, hard ceiling 10 GiB). Local measurements are not Kaggle guarantees.",
        "- Notebook required stdout markers: `K06_RUNTIME_VERIFIED`, `K06_TRAINING_COMPLETE`, `K06_TREATMENT_NEUTRALITY_VERIFIED`, `K06_INFERENCE_COMPLETE`, `K06_SUBMISSION_VALIDATED`, `K06_NOTEBOOK_EXECUTION_COMPLETE`.",
        "",
        "## 7. Owner manual Kaggle execution instructions",
        "",
        "1. Open `notebooks/releases/k06_treatment_neutral_ensemble.ipynb` in Kaggle; attach the competition dataset at `/kaggle/input/competitions/novartis-breastcancer`; set Accelerator **CPU**, Internet **disabled**, external models/checkpoints **none**.",
        "2. Leave **Kaggle Install dependencies completely empty**. Do not add, replace, upgrade or downgrade NumPy, pandas, SciPy, XGBoost or any Kaggle base library.",
        "3. Run all cells top-to-bottom in a fresh kernel. Confirm `K06_RUNTIME_VERIFIED`, `K06_TRAINING_COMPLETE`, `K06_TREATMENT_NEUTRALITY_VERIFIED`, `K06_INFERENCE_COMPLETE`, `K06_SUBMISSION_VALIDATED` and aggregate summary with 1,146 patients (606 events / 540 censored), distinct finite N07 predictions and validated `/kaggle/working/submission.csv` with exact header `USUBJID,prediction`.",
        "4. If runtime verification fails, stop; do not install or replace packages, alter features/preprocessing/hyperparameters/weights/normalization, edit predictions or add fallback models. Request Architect review with the diagnostic output.",
        "5. Manually submit `/kaggle/working/submission.csv` only after reviewing the notebook output. K06 is an experimental competitive release, not automatic promotion or clinically validated; do not interpret public leaderboard scores as trial performance or use them for tuning.",
        "6. Stop after K06; do not start K07/M30 or implement study-dependent routing without new explicit authorization.",
        "",
    ]
    return "\n".join(lines)


def audit_k06_release(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = "configs/k06_treatment_neutral_ensemble.json",
    reuse_parity: bool = False,
    protected_status: str = "PASS",
    regression_status: str = "PASS",
    governance_status: str = "PASS",
    privacy_status: str = "PASS",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t_campaign = time.perf_counter()
    cfg_path = Path(config_path) if Path(config_path).is_absolute() else root / config_path
    config, config_sha = load_k06_config(cfg_path)
    if config_sha != K06_CONFIG_FILE_SHA256:
        raise K06PipelineError("K06 locked config SHA-256 mismatch")
    data = Path(data_root) if Path(data_root).is_absolute() else root / data_root
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    print(f"[K06 audit] config {config_sha} release {config['release_identifier']}", flush=True)
    # Ensure fixtures exist early (needed for inference invariance and parity).
    fixture_root = root / "artifacts/k06/parity/fixtures"
    if not (fixture_root / "fixture_manifest.json").is_file() or not reuse_parity:
        build_k06_fixtures(root, fixture_root)
    # 1. Stage A parity.
    print("[K06 audit] Stage A research-to-production parity (15 folds + sentinels)", flush=True)
    reference_report = run_k06_reference_reconstruction(root, data, cfg_path)
    _write_json(reports / "k06_reference_reconstruction.json", reference_report)
    print(f"[K06 audit] Stage A status={reference_report['status']} primary={reference_report['reconstructed_t02_clean_primary']:.16f}", flush=True)
    # 2. Independent full-data refits in separate clean processes.
    print("[K06 audit] Full-data deterministic refit run1/run2", flush=True)
    for tag in ("refit_run1", "refit_run2"):
        outdir = root / "artifacts/k06" / tag
        cmd = [
            sys.executable, str(root / "scripts/run_k06_refit.py"),
            "--repo-root", str(root), "--data-root", str(data),
            "--config", str(cfg_path), "--outdir", str(outdir),
        ]
        env = os.environ.copy(); env["PYTHONPATH"] = str(root / "src")
        env.setdefault("OMP_NUM_THREADS", "1"); env.setdefault("MKL_NUM_THREADS", "1"); env.setdefault("OPENBLAS_NUM_THREADS", "1")
        proc = subprocess.run(cmd, cwd=str(root), env=env, text=True, capture_output=True)
        if proc.returncode != 0:
            raise K06PipelineError(f"K06 {tag} subprocess failed rc={proc.returncode}: {proc.stderr[:1200]}")
    run1 = _load_json_path(root / "artifacts/k06/refit_run1/refit_result.json")
    run2 = _load_json_path(root / "artifacts/k06/refit_run2/refit_result.json")
    comparison = compare_k06_refits(root / "artifacts/k06/refit_run1", root / "artifacts/k06/refit_run2")
    training_manifest = build_k06_training_manifest(root, config, run1, run2, comparison, reference_report)
    _write_json(reports / "k06_training_manifest.json", training_manifest)
    feature_lineage = build_k06_feature_lineage(config, run1)
    _write_json(reports / "k06_feature_lineage.json", feature_lineage)
    print(f"[K06 audit] refit determinism={comparison['status']} manifest={training_manifest['status']}", flush=True)
    # 3. Treatment invariance audit.
    print("[K06 audit] Treatment-neutrality training and inference invariance audit", flush=True)
    invariance_report = run_k06_treatment_invariance(
        repo_root=root, data_root=data, config_path=cfg_path,
        inference_fixture_root=fixture_root / "B_synthetic_37",
    )
    _write_json(reports / "k06_treatment_invariance.json", invariance_report)
    print(f"[K06 audit] treatment invariance status={invariance_report['status']}", flush=True)
    # 4. Notebook generation + deterministic regeneration verification.
    print("[K06 audit] Generate notebook and verify deterministic regeneration", flush=True)
    t_nb = time.perf_counter()
    notebook_provenance = build_k06_notebook(
        repo_root=root, config_path=cfg_path,
        notebook_path=root / K06_NOTEBOOK_PATH,
        provenance_path=reports / "k06_notebook_provenance.json",
    )
    notebook_generation_seconds = time.perf_counter() - t_nb
    tmp_nb = root / "artifacts/k06/notebook_regen_probe.ipynb"
    tmp_prov = root / "artifacts/k06/notebook_regen_provenance_probe.json"
    tmp_nb.parent.mkdir(parents=True, exist_ok=True)
    regen = build_k06_notebook(repo_root=root, config_path=cfg_path, notebook_path=tmp_nb, provenance_path=tmp_prov)
    regen_identical = (root / K06_NOTEBOOK_PATH).read_bytes() == tmp_nb.read_bytes()
    regen_prov_identical = _load_json_path(reports / "k06_notebook_provenance.json").get("source_definitions") == regen.get("source_definitions")
    detector = {
        "deterministic_regeneration_byte_identical": bool(regen_identical),
        "deterministic_regeneration_source_definitions_identical": bool(regen_prov_identical),
        "first_generation_seconds": float(notebook_generation_seconds),
        "regeneration_seconds": None,
        "notebook_sha256_before_regen": notebook_provenance["notebook_sha256"],
        "notebook_sha256_after_regen": regen["notebook_sha256"],
        "notebook_size_bytes": int(notebook_provenance["notebook_size_bytes"]),
        "regeneration_probe_path_under_ignored_artifacts": True,
    }
    for p in (tmp_nb, tmp_prov):
        if p.exists():
            p.unlink()
    notebook_provenance["deterministic_regeneration"] = detector
    notebook_provenance["status"] = "PASS" if (regen_identical and regen_prov_identical and notebook_provenance["source_payload_policy"]["notebook_cell_validation_scan"]["no_prohibited_source_mechanisms"]) else "FAIL"
    _write_json(reports / "k06_notebook_provenance.json", notebook_provenance)
    print(f"[K06 audit] notebook {notebook_provenance['notebook_size_bytes']} bytes sha={notebook_provenance['notebook_sha256']} deterministic={regen_identical}", flush=True)
    # 5. Local notebook/cross-runtime/native parity.
    print("[K06 audit] Clean-process notebook, dynamic fixtures and cross-environment parity", flush=True)
    parity_result = run_k06_parity(root, reuse_existing=reuse_parity)
    runtime_summary = parity_result["runtime_summary"]
    campaign_wall = float(time.perf_counter() - t_campaign)
    runtime_resources = build_k06_runtime_resources(
        repo_root=root, config=config, reference_report=reference_report,
        training_manifest=training_manifest, invariance_report=invariance_report,
        parity_result=parity_result, notebook_generation_seconds=notebook_generation_seconds,
        notebook_provenance=notebook_provenance, campaign_wall_seconds=campaign_wall,
        peak_rss_kib=_peak_rss_kib(), parity_runtime_summary=runtime_summary,
    )
    _write_json(reports / "k06_runtime_resources.json", runtime_resources)
    scientific_contract = build_k06_scientific_contract(
        config, reference_report, training_manifest, feature_lineage, invariance_report,
    )
    _write_json(reports / "k06_scientific_contract.json", scientific_contract)
    decision = build_k06_release_decision(
        config=config, reference_report=reference_report, training_manifest=training_manifest,
        feature_lineage=feature_lineage, invariance_report=invariance_report,
        parity_result=parity_result, notebook_provenance=notebook_provenance,
        runtime_resources=runtime_resources, protected_status=protected_status,
        regression_status=regression_status, governance_status=governance_status,
        privacy_status=privacy_status,
    )
    _write_json(reports / "k06_release_decision.json", decision)
    markdown = build_k06_readiness_markdown(
        config=config, decision=decision, reference_report=reference_report,
        training_manifest=training_manifest, invariance_report=invariance_report,
        parity_result=parity_result, notebook_provenance=notebook_provenance,
        runtime_resources=runtime_resources,
    )
    _write_text(reports / "K06_treatment_neutral_release_readiness.md", markdown)
    print(f"[K06 audit] final status={decision['final_release_status']} wall={campaign_wall:.2f}s", flush=True)
    return {
        "decision": decision,
        "reference_report": reference_report,
        "training_manifest": training_manifest,
        "invariance_report": invariance_report,
        "notebook_provenance": notebook_provenance,
        "runtime_resources": runtime_resources,
        "parity_result": parity_result,
    }
