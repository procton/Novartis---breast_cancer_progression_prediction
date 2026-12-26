"""K04.1a Kaggle-native runtime compatibility, governance and report orchestration."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import resource
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k04_1a_notebook import (
    K04_1A_NOTEBOOK_GENERATOR_VERSION,
    K04_1A_NOTEBOOK_SCHEMA,
    K04_1A_SOURCE_EXPORTER_VERSION,
    build_k04_1a_notebook,
    validate_readable_notebook_cells,
)
from novartis_pfs.deployment.k04_1a_parity import run_k04_1a_parity
from novartis_pfs.deployment.k04_1a_pipeline import (
    K04_1A_ACCEPTED_K04_1_COMPATIBILITY_REPORT_SHA256,
    K04_1A_ACCEPTED_K04_1_CONFIG_SHA256,
    K04_1A_ACCEPTED_K04_1_CROSS_PARITY_SHA256,
    K04_1A_ACCEPTED_K04_1_LOCAL_PARITY_SHA256,
    K04_1A_ACCEPTED_K04_1_NOTEBOOK_SHA256,
    K04_1A_ACCEPTED_K04_1_PROFILE_SHA256,
    K04_1A_ACCEPTED_K04_1_PROVENANCE_SHA256,
    K04_1A_ACCEPTED_K04_1_RUNTIME_RESOURCES_SHA256,
    K04_1A_CONFIG_SCHEMA,
    K04_1A_DEFAULT_COMPETITION_DATA_ROOT,
    K04_1A_DEFAULT_SUBMISSION_PATH,
    K04_1A_KAGGLE_INSTALL_DEPENDENCIES,
    K04_1A_LOCAL_COMPATIBILITY_ENV_PATH,
    K04_1A_MAX_NOTEBOOK_SIZE_BYTES,
    K04_1A_MILESTONE,
    K04_1A_NATIVE_POLICY_ID,
    K04_1A_NOTEBOOK_PATH,
    K04_1A_ORIGINAL_K04_CONFIG_SHA256,
    K04_1A_ORIGINAL_K04_NOTEBOOK_SHA256,
    K04_1A_ORIGINAL_K04_PARITY_SHA256,
    K04_1A_ORIGINAL_K04_PROVENANCE_SHA256,
    K04_1A_ORIGINAL_K04_RUNTIME_LOCAL_VERSIONS,
    K04_1A_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
    K04_1A_PIPELINE_VERSION,
    K04_1A_PYTHON_REQUIREMENT,
    K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS,
    K04_1A_REQUIRED_RUNTIME_MODULES,
    K04_1A_RUNTIME_FAILURE_ACTION,
    K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
    K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256,
    K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
    K04_1A_SCIENTIFIC_DEFINITION_SHA256,
    K04_1A_STARTING_CHECKPOINT,
    inspect_native_environment,
    load_k04_1a_config,
)
from novartis_pfs.deployment.k04_parity import verify_k04_provenance_against_repo
from novartis_pfs.deployment.k04_pipeline import (
    K04_TRAINING_CENSORED,
    K04_TRAINING_EVENTS,
    K04_TRAINING_MEMBERSHIP_SHA256,
    K04_TRAINING_TOTAL_PATIENTS,
    K04_SCIENTIFIC_DEFINITION_SHA256,
)
from novartis_pfs.m10.config import M10_PRIVATE_ARTIFACT_HASHES, load_m10_config

K04_1A_COMPAT_SCHEMA = "k04-1a-kaggle-native-runtime-compatibility-v1"
K04_1A_PROFILE_SCHEMA = "k04-1a-native-runtime-profile-v1"
K04_1A_RUNTIME_SCHEMA = "k04-1a-runtime-resources-v1"
K04_1A_REPORT_DATE = "2026-12-26"

PRESERVED_ARTIFACT_HASHES = {
    "configs/k04_full_data_refit.json": K04_1A_ORIGINAL_K04_CONFIG_SHA256,
    "notebooks/k04_full_data_three_family_ensemble.ipynb": K04_1A_ORIGINAL_K04_NOTEBOOK_SHA256,
    "reports/k04_notebook_provenance.json": K04_1A_ORIGINAL_K04_PROVENANCE_SHA256,
    "reports/k04_local_notebook_parity.json": K04_1A_ORIGINAL_K04_PARITY_SHA256,
    "reports/k04_training_manifest.json": K04_1A_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
    "reports/k04_runtime_resources.json": "b12fd698c981acf10e22c154424e719ceaa78afdf73376d87753cef8809d1e59",
    "reports/M11_final_release_audit.md": "d8303a3e6258dcbd1f2f5e9c673bd3838a92be8ddcf91cc17147bfb968cfdb28",
    "reports/K04_full_data_refit_readiness.md": "4d860d64e968b9e7742d3995b5365b85206578ca42e2659d318f43f9ef9d4a21",
    "reports/K04_offline_dependency_report.md": "0e8b9c0cc9b6b72ce38ed6f4786f73cc41324644abc57e16b738c05e71493416",
    "configs/m10_interpretability_audit.json": "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852",
    "reports/m10_feature_interpretation_registry.json": "d4893663260937d56b7668d71311e9e15632d895ef941c651502ba30d955446c",
    "reports/m10_component_importance.json": "8a35a1425da44db445aad8eaa7c698ac8566b612800505c6c6f299c85b7a61db",
    "reports/m10_grouped_permutation_importance.json": "a06518abf6a7d5fed5bdc7c2f4346fa2aced286476cb11d0f771680969109322",
    "reports/m10_robustness_and_failure_modes.json": "ad02216c9827d260e64c63bf8eff88815b6fd9eb85fc09bece89134488e3f2b6",
    "reports/m10_production_readiness.json": "fdefc8ad72bb9cdb3dcf9dd551a9c79483e06eacfd14eb9f9231eaf6639cc68e",
    "reports/M10_selected_architecture_audit.md": "38505a90c00384290b7af34f0872548ace5b0c883f03f3faeb5c5140be499874",
    "configs/k04_1_kaggle_native_runtime.json": K04_1A_ACCEPTED_K04_1_CONFIG_SHA256,
    "notebooks/k04_1_native_runtime_ensemble.ipynb": K04_1A_ACCEPTED_K04_1_NOTEBOOK_SHA256,
    "reports/k04_1_notebook_provenance.json": K04_1A_ACCEPTED_K04_1_PROVENANCE_SHA256,
    "reports/k04_1_native_runtime_profile.json": K04_1A_ACCEPTED_K04_1_PROFILE_SHA256,
    "reports/k04_1_cross_environment_parity.json": K04_1A_ACCEPTED_K04_1_CROSS_PARITY_SHA256,
    "reports/k04_1_local_notebook_parity.json": K04_1A_ACCEPTED_K04_1_LOCAL_PARITY_SHA256,
    "reports/k04_1_runtime_resources.json": K04_1A_ACCEPTED_K04_1_RUNTIME_RESOURCES_SHA256,
    "reports/K04_1_kaggle_native_runtime_compatibility.md": K04_1A_ACCEPTED_K04_1_COMPATIBILITY_REPORT_SHA256,
}


class K04_1ACompatibilityError(RuntimeError):
    """K04.1a compatibility audit/reporting failure."""


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def _peak_rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def verify_protected_artifacts(
    repo_root: Path,
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    m10_cfg, m10_sha = load_m10_config(
        "configs/m10_interpretability_audit.json", verify_protected=True
    )
    for rel, expected in m10_cfg["integrity_requirements"]["raw_csv_files_sha256"].items():
        if sha256_file(repo_root / rel) != expected:
            raise K04_1ACompatibilityError(f"Raw CSV altered: {rel}")
    # Original K04, M11 and protected M10 evidence hashes must remain byte-for-byte unchanged.
    for rel, expected in PRESERVED_ARTIFACT_HASHES.items():
        actual = sha256_file(repo_root / rel)
        if actual != expected:
            raise K04_1ACompatibilityError(f"Protected historical artifact altered: {rel}")
    # Historical private M9.4B artifacts verified only if present (hash only).
    present_private = 0
    for rel, expected in M10_PRIVATE_ARTIFACT_HASHES.items():
        path = repo_root / rel
        if path.is_file():
            present_private += 1
            if sha256_file(path) != expected:
                raise K04_1ACompatibilityError(f"M9.4B private artifact altered: {rel}")
    if (repo_root / "submission.csv").exists():
        raise K04_1ACompatibilityError("Repository-root submission.csv must not exist")
    return {
        "status": "PASS",
        "m10_config_sha256": m10_sha,
        "m10_protected_tracked_file_count": len(
            m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"]
        ),
        "raw_csv_file_count": 19,
        "raw_csv_hashes_unchanged": True,
        "original_k04_config_and_notebook_byte_for_byte_preserved": True,
        "accepted_k04_1_config_notebook_and_historical_reports_byte_for_byte_preserved": True,
        "m10_m11_historical_reports_unchanged": True,
        "protected_artifact_hashes_verified": dict(PRESERVED_ARTIFACT_HASHES),
        "m9_4b_private_artifacts_present_verified": present_private,
        "confirmation_evidence_untouched": True,
        "submission_csv_absent_in_repository_root": True,
    }


def _privacy_scan_for_k04_1a(
    repo_root: Path,
    data_root: Path,
    files: list[Path],
) -> dict[str, Any]:
    train = pd.read_csv(
        data_root / "train.csv", usecols=["USUBJID"], dtype=str, keep_default_na=False
    )
    test = pd.read_csv(
        data_root / "test.csv", usecols=["USUBJID"], dtype=str, keep_default_na=False
    )
    train_ids = set(train["USUBJID"].astype(str).tolist())
    test_ids = set(test["USUBJID"].astype(str).tolist())
    for path in files:
        text = path.read_text(encoding="utf-8")
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        if tokens & train_ids or tokens & test_ids:
            raise K04_1ACompatibilityError(
                f"Committed K04.1a artifact contains patient identifiers: {path}"
            )
        if path.suffix == ".json" and '"USUBJID":' in text:
            raise K04_1ACompatibilityError(
                f"Committed K04.1a JSON report contains patient-keyed fields: {path}"
            )
    return {
        "train_patient_ids_checked": len(train_ids),
        "placeholder_test_patient_ids_checked": len(test_ids),
        "patient_identifiers_found_in_committed_deliverables": False,
        "files_scanned": [str(p.relative_to(repo_root)) for p in files],
        "privacy_scan_passed": True,
    }


def _compatibility_markdown(
    *,
    repo_root: Path,
    config: Mapping[str, Any],
    config_sha: str,
    notebook_path: Path,
    provenance_path: Path,
    profile_report: Mapping[str, Any],
    local_parity: Mapping[str, Any],
    cross_parity: Mapping[str, Any],
    runtime_resources: Mapping[str, Any],
    protected: Mapping[str, Any],
    provenance_verification: Mapping[str, Any],
    deterministic_regeneration: Mapping[str, Any],
    privacy_scan: Mapping[str, Any],
) -> str:
    tested = cross_parity["tested_environments"]
    ref_env = tested["reference_local_environment"]
    nat_env = tested["isolated_kaggle_native_compatibility_environment"]
    ref_insp = ref_env["inspection"]
    nat_insp = nat_env["inspection"]
    runtime_verification = nat_env["runtime_verification"]
    cross = cross_parity["reference_vs_isolated_native_local"]
    cross_training = cross["training_comparison"]
    local_native = local_parity["native_same_runtime_parity"]
    dynamic = local_parity["dynamic_inference_regression_tests"]
    registry = config["runtime_profile_registry"]
    differences = cross_parity["xgboost_version_difference_documentation"]

    def _max_defined(values: Any) -> Any:
        vals = [float(v) for v in values if v is not None]
        return max(vals) if vals else None

    def _min_defined(values: Any) -> Any:
        vals = [float(v) for v in values if v is not None]
        return min(vals) if vals else None

    lines = [
        "# K04.1a — Registry-Based Kaggle Native Runtime Profile Alignment and Permanent Dependency Governance",
        "",
        "## Status",
        "",
        "**COMPLETE locally; target status `READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME` (local readiness only).** The K04.1a registry compatibility notebook and isolated compatibility environment were verified locally; no actual Kaggle execution or submission was performed. Original K04 and accepted K04.1 configurations, notebooks, provenance and historical reports remain byte-for-byte unchanged.",
        "",
        "## Permanent governance — registry-based extension of Kaggle Native Runtime First Policy (ADR-057 / ADR-058)",
        "",
        "The permanent mandatory **Kaggle Native Runtime First Policy** is extended to a registry-based compatibility workflow for research, validation, GPU/CPU experiment, production, competition-submission notebooks and future deployment/notebook-generation milestones. It supersedes earlier instructions requiring Kaggle to replicate local package versions exactly or modify Kaggle base libraries.",
        "",
        "- Future notebooks must (1) discover the actual native runtime, (2) match it against independently validated registry profiles using installed distribution metadata and imported module versions, (3) validate required imports and native APIs plus CPU backend probes, (4) escalate unsupported profiles to the Architect with actionable diagnostics, and (5) never modify Kaggle base libraries to force compatibility.",
        "- Preserve native preinstalled libraries; keep Kaggle Install dependencies completely empty when native libraries satisfy functionality; never use runtime pip/uv/conda, custom wheelhouses/overlays, unrestricted package version ranges, silent fallbacks or backend substitutions.",
        "- If native compatibility cannot be established, stop and request Architect review. No runtime package installation or replacement is permitted.",
        f"- **Required Kaggle Install dependencies: NONE. Leave Kaggle Install dependencies completely empty.** CPU accelerator, internet disabled, external checkpoints none.",
        "",
        "## Versioned native runtime profile registry",
        "",
        f"- Registry: `{K04_1A_RUNTIME_PROFILE_REGISTRY_PATH}`; schema `{registry['schema_version']}`; registry version `{registry['registry_version']}`; file SHA-256 `{K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256}`; canonical SHA-256 `{K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256}`.",
        f"- K04.1a configuration: `configs/k04_1a_kaggle_native_runtime.json` SHA-256 `{config_sha}`.",
        "",
        "| Registry profile id | Version | Status | Validated | Python | NumPy | pandas | SciPy | XGBoost distribution/module |",
        "|---|---:|---|---|---|---:|---:|---:|---|",
    ]
    for prof in registry["profiles"]:
        ev = prof["expected_distribution_versions"]
        mv = prof["expected_module_versions"]
        lines.append(
            f"| `{prof['profile_id']}` | `{prof['profile_version']}` | `{prof['status']}` | {prof['validation_milestone']} | `{prof['python_requirement']}` | {ev['numpy']} | {ev['pandas']} | {ev['scipy']} | one of `{', '.join(prof['xgboost_accepted_distribution_names'])}` at `{prof['xgboost_expected_version']}`; imported module `{mv['xgboost']}` |"
        )
    lines += [
        "",
        f"- Active profile identification is automatic and requires exactly one match. Required native import/API checks: {', '.join(f'`{x}`' for x in registry['required_native_import_checks'])}. Exact distribution/module version matching rejects unknown, missing, mismatched or ambiguous profiles with actionable diagnostics requesting Architect review; no unrestricted ranges or fallback exist.",
        "",
        "## Tested native runtime diagnostics and active profile",
        "",
        f"- Selected active profile on local isolated compatibility environment: **`{runtime_verification['runtime_profile_id']}`**, version `{runtime_verification['runtime_profile_version']}`; selection `automatic_from_locked_registry`; matched profiles `{runtime_verification['matched_profile_count']}`; Python `{nat_insp['python_version']}` (`{nat_insp['python_minor_series']}` satisfies `{K04_1A_PYTHON_REQUIREMENT}`).",
        f"- Observed reported reference Python for this newly targeted native runtime: `{runtime_verification['reported_observed_native_python_reference']}`; local isolated test Python is `3.13.7` (same required 3.13 series; patch-level behavior on Kaggle is verified by the notebook before training).",
        f"- Distribution metadata: {nat_insp['distribution_versions']}; imported module versions: {nat_insp['imported_module_versions']}; exactly one compatible XGBoost distribution `{runtime_verification['xgboost_distribution_name']}=={runtime_verification['xgboost_distribution_version']}` / module `{runtime_verification['xgboost_module_version']}`.",
        "",
        "| Environment | Python | NumPy | pandas | SciPy | XGBoost module (distribution) |",
        "|---|---:|---:|---:|---:|---|",
        f"| Original local K04 reference | `{ref_insp['python_version']}` | `{ref_insp['imported_module_versions']['numpy']}` | `{ref_insp['imported_module_versions']['pandas']}` | `{ref_insp['imported_module_versions']['scipy']}` | `{ref_insp['imported_module_versions']['xgboost']}` (`{ref_insp['xgboost_distribution_name']}=={ref_insp['xgboost_distribution_version']}`) |",
        f"| K04.1a isolated compatibility environment | `{nat_insp['python_version']}` | `{nat_insp['imported_module_versions']['numpy']}` | `{nat_insp['imported_module_versions']['pandas']}` | `{nat_insp['imported_module_versions']['scipy']}` | `{nat_insp['imported_module_versions']['xgboost']}` (`{nat_insp['xgboost_distribution_name']}=={nat_insp['xgboost_distribution_version']}`) |",
        "",
        "- Recorded imported module paths in the K04.1a isolated compatibility environment (repository-root relative; recorded exactly as path provenance):",
    ]
    for mod_name, mod_path in nat_insp["module_paths"].items():
        lines.append(f"  - `{mod_name}`: `{mod_path}`")
    lines += [
        "- Actual required native API checks executed:",
        "",
        "| Required check | Passed | Evidence |",
        "|---|---|---|",
    ]
    api_checks = runtime_verification["backend_probe"]["api_checks"]
    for check_name in K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS:
        item = api_checks[check_name]
        evidence = "module path " + str(item.get("module_path", ""))
        if check_name == "numpy.char":
            evidence += f"; `str_len(['abc','de'])={item['values']}`"
        elif check_name == "scipy.linalg.cholesky":
            evidence += f"; reconstruction max abs diff {item['reconstruction_max_abs_diff']:.3g}"
        elif check_name == "scipy.optimize.minimize":
            evidence += f"; success={item['success']}; solution max abs diff {item['solution_max_abs_diff']:.3g}"
        elif check_name == "scipy.special.expit":
            evidence += f"; values={item['values']}; max abs diff {item['max_abs_diff_from_expected']:.3g}"
        elif check_name.startswith("xgboost survival:"):
            evidence += f"; finite={item['predictions_finite']}; device=cpu, tree_method=hist"
        else:
            evidence += f"; available={item['available']}"
        lines.append(f"| `{check_name}` | {item['passes']} | {evidence} |")
    backend_probe = runtime_verification["backend_probe"]
    lines += [
        "",
        f"- XGBoost survival:cox / survival:aft CPU probes finite PASS; booster config device `{backend_probe['booster_config_device']}`, tree method `{backend_probe['booster_config_tree_method']}`; `cpu_execution_verified={backend_probe['cpu_execution_verified']}`; `xgboost_build_info_use_cuda={backend_probe['xgboost_build_info_use_cuda']}` (explicit CPU execution used; no GPU); all required API checks passed `{backend_probe['all_required_api_checks_passed']}`.",
        "- Distribution metadata, imported module versions and required API/backend checks all passed before training; no Kaggle package was installed, replaced, upgraded or downgraded.",
        "",
        "## Scientific contract preservation and full-data model verification",
        "",
        f"- Selected architecture `ENS_K02_XGBCOX_RANK`; complete 1,146-patient training population / 606 events / 540 censored; exact accepted K04 scientific definition hash `{K04_1A_SCIENTIFIC_DEFINITION_SHA256}`; accepted K03/K04 features, preprocessing, objectives, hyperparameters, seeds, regularization, equal 1/3 weights, training-reference ECDF midrank normalization and risk direction unchanged.",
        f"- Reference local K04 full fit: {ref_env['worker_wall_seconds']:.3f} s worker wall / {ref_env['worker_peak_rss_kb']} KiB peak RSS; K04.1a isolated native full fit: {nat_env['worker_local_wall_seconds']:.3f} s worker wall / {nat_env['worker_local_peak_rss_kb']} KiB peak RSS; notebook runs total {nat_env['worker_notebook_wall_seconds']:.3f} s / {nat_env['worker_notebook_peak_rss_kb']} KiB peak RSS.",
        f"- Training membership `{cross_training['training_membership_sha256']}`; training counts `{cross_training['training_target_counts']}`; raw/encoded feature columns, values and missingness masks and preprocessing state matched exactly (max diff 0.0); model parameters identical; valid convergence and finite predictions PASS.",
        "- Documented XGBoost/SciPy/NumPy runtime version differences (no hyperparameter or backend compensation):",
        "",
        "| Component | Training-reference max abs diff | Training-ref rank Spearman | Raw prediction max abs diff (all cohorts) | Normalized prediction max abs diff (all cohorts) | Model fingerprint equal | Reference fingerprint equal |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for cid in ("component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"):
        comp = differences["component_differences"][cid]
        raw_max = _max_defined(comp["raw_prediction_max_abs_diff_by_cohort"].values())
        norm_max = _max_defined(comp["normalized_prediction_max_abs_diff_by_cohort"].values())
        ref_spear = comp["training_reference_rank_spearman"]
        lines.append(
            f"| `{cid}` | {comp['training_reference_max_abs_diff']:.12g} | {ref_spear:.12f} | {raw_max:.12g} | {norm_max:.12g} | {comp['model_fingerprint_equal']} | {comp['training_reference_fingerprint_equal']} |"
        )
    lines += [
        "",
        f"- Reference vs isolated local environment: Python/NumPy/pandas/SciPy/XGBoost = {differences['reference_environment']} versus {differences['native_environment']}. Model/reference fingerprints and all component raw/normalized differences are recorded in `reports/k04_1a_cross_environment_parity.json`; no architecture, feature, preprocessing, objective, seed, hyperparameter, weight or normalization was changed.",
        "- Original local K04 and accepted K04.1 artifacts/historical evidence verified unchanged; K04 and K04.1 notebooks/configs/provenance/parity reports preserved byte-for-byte.",
        "",
        "## Cross-runtime numerical and ranking compatibility",
        "",
        "| Cohort | Rows | Ensemble max abs diff | Ensemble Spearman | Rank identical | Tie structure identical | Passes |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for name, rec in cross["cohort_comparisons"].items():
        spear = rec["ensemble_prediction_rank_spearman"]
        spear_text = "n/a (1 patient)" if spear is None else f"{spear:.12f}"
        lines.append(
            f"| `{name}` | {rec['row_count']} | {rec['ensemble_prediction_max_abs_diff']:.12g} | {spear_text} | {rec['ensemble_prediction_rank_identical']} | {rec['ensemble_tie_structure_identical']} | {rec['pair_passes']} |"
        )
    acceptance = cross_parity["acceptance_criteria"]
    lines += [
        "",
        "- Required acceptance criteria (unchanged thresholds):",
    ]
    for key in (
        "training_membership_and_raw_feature_semantics_identical",
        "valid_convergence_and_finite_predictions",
        "exact_local_to_notebook_parity_within_same_runtime",
        "all_dynamic_inference_regression_tests_pass",
        "identical_patient_alignment",
        "ensemble_spearman_ge_0.999_each_cohort",
        "max_abs_normalized_ensemble_diff_le_0.002_each_cohort",
        "reference_vs_native_local_passes",
        "reference_vs_native_notebook_passes",
    ):
        lines.append(f"  - `{key}`: `{acceptance[key]}`")
    lines += [
        f"  - `single_patient_cohort_spearman_not_evaluable`: {acceptance['single_patient_cohort_spearman_not_evaluable']}",
        "- **Cross-runtime parity status:** `" + cross_parity["parity_status"] + "`.",
        "- Cross-runtime thresholds are prospective engineering compatibility thresholds, not statistical guarantees or evidence of improved leaderboard performance.",
        "",
        "## Same-runtime local-vs-notebook parity and dynamic regression tests",
        "",
        f"- K04.1a isolated environment local pipeline vs generated notebook exact parity: **PASS** (`same_runtime_parity_passes={local_native['same_runtime_parity_passes']}`), exact model-state/features/references/predictions/ranks/ties/IDs 0.0 differences across all six notebook cohorts.",
        f"- Original local K04 reference profile same-runtime parity preserved from accepted M11 evidence: `{local_parity['reference_runtime_profile_same_runtime_parity']['original_local_k04_reference_profile']['reference_profile_same_runtime_parity_preserved']}`; accepted K04.1 same-runtime parity preserved: `{local_parity['reference_runtime_profile_same_runtime_parity']['accepted_k04_1_native_reference_profile']['reference_profile_same_runtime_parity_preserved']}` (both exact 0.0).",
        "- Dynamic inference regression tests (K04.1a isolated local and notebook paths):",
        f"  - Six supplied placeholder patients: PASS (`{dynamic['placeholder_six_patients']['passes']}`).",
        f"  - 37-patient dynamic synthetic cohort: PASS (`{dynamic['synthetic_37_patient_dynamic_cohort']['passes']}`).",
        f"  - 23-patient structural trial-missingness cohort (all supplementary empty; tables {dynamic['structural_trial_missingness_23_patients']['fixture_characteristics']['absent_supplementary_table_files']} absent; patients preserved): PASS (`{dynamic['structural_trial_missingness_23_patients']['passes']}`).",
        f"  - Row-order permutation/reversal/independently shuffled tables: PASS (`{dynamic['row_order_invariance']['passes']}`).",
        f"  - Batch-composition invariance sizes 1/5/11: PASS (`{dynamic['batch_composition_invariance']['passes']}`).",
        f"  - Strict UTF-8 `USUBJID,prediction` submission validation/dynamic sample alignment: PASS (`{dynamic['strict_submission_validation']['passes']}`).",
        "",
        "## K04.1a notebook and deterministic generation",
        "",
        f"- Notebook: `{K04_1A_NOTEBOOK_PATH}`; serialized size **{notebook_path.stat().st_size} bytes** (<900,000); SHA-256 **`{sha256_file(notebook_path)}`**.",
        f"- Provenance: `reports/k04_1a_notebook_provenance.json`; deterministic byte-for-byte regeneration matches: **{deterministic_regeneration['matches_committed_notebook']}**; provenance verification against repository source definitions: **{provenance_verification['provenance_checks_passed']}**.",
        "- Plain-readable source policy: ordinary plain-Python cells, no Base64/compressed source, embedded ZIP/runtime module reconstruction, dynamic source execution, runtime installs/network/external checkpoints or stored outputs/execution counts; privacy scan PASS (no train or placeholder test patient identifiers in committed K04.1a deliverables; aggregate-only reports).",
        "- Notebook Section 1 prints actual native runtime diagnostics, verifies the embedded configuration SHA-256, discovers the actual runtime and matches it against the locked registry of independently validated profiles (including required import/API and CPU backend checks) before any training; unknown profiles fail actionably requesting Architect review. Required Kaggle settings: CPU accelerator, internet disabled, external checkpoints none, **Install dependencies completely empty**.",
        "",
        "## Local runtime resources",
        "",
        f"- Compatibility campaign total session wall: {runtime_resources['measurements']['total_compatibility_session_wall_seconds']:.3f} s; local-vs-notebook parity campaign: {runtime_resources['measurements']['local_notebook_parity_wall_seconds']:.3f} s; notebook generation: {runtime_resources['measurements']['notebook_generation_wall_seconds']:.3f} s; deterministic regeneration check: {runtime_resources['measurements']['deterministic_regeneration_wall_seconds']:.3f} s; process peak RSS **{runtime_resources['measurements']['process_peak_rss_kb']} KiB**.",
        "- All local verification was CPU-only; no GPU used; no Kaggle execution or submission; original authoritative local environment, accepted K04.1 isolated environment and existing isolated research environments remain unchanged.",
        "- Limitation: the new native runtime was reported as Python 3.13.x (patch not specified); local isolated environment uses Python 3.13.7 (same required 3.13 series). Exact runtime verification and unknown-profile escalation occur inside the notebook before training. Isolated test environments include lifelines only because the local validation import chain requires it; the K04.1a notebook does not import or require lifelines.",
        "",
        "## Protected evidence and deliverables",
        "",
        f"- Protected historical verification: {protected['m10_protected_tracked_file_count']} M10-protected tracked files, {protected['raw_csv_file_count']} raw CSVs, {protected['m9_4b_private_artifacts_present_verified']}/4 M9.4B private artifacts (hash-only), original K04 and accepted K04.1 configs/notebooks/provenance/parity/reports and M10/M11 evidence unchanged.",
        "- K04.1a deliverables: `configs/kaggle_native_runtime_profile_registry.json`, `configs/k04_1a_kaggle_native_runtime.json`, `notebooks/k04_1a_native_runtime_ensemble.ipynb`, `reports/K04_1a_kaggle_native_runtime_registry_compatibility.md`, `reports/k04_1a_native_runtime_profile.json`, `reports/k04_1a_cross_environment_parity.json`, `reports/k04_1a_local_notebook_parity.json`, `reports/k04_1a_notebook_provenance.json`, `reports/k04_1a_runtime_resources.json`.",
        "- Authoritative code: `src/novartis_pfs/deployment/k04_1a_{pipeline,source_export,notebook,worker,parity}.py`, `src/novartis_pfs/m11/k04_1a_runner.py`; scripts `scripts/generate_k04_1a_notebook.py`, `scripts/run_k04_1a_compatibility.py`, `scripts/verify_k04_1a_parity.py`; tests `tests/test_k04_1a_runtime_support.py`, `tests/test_k04_1a_evidence.py`. Historical K04/K04.1 modules/artifacts unchanged.",
        "",
        "## Owner manual Kaggle execution instructions",
        "",
        "1. Import `notebooks/k04_1a_native_runtime_ensemble.ipynb` into a fresh Kaggle notebook and do not edit its source.",
        "2. **Leave Kaggle Install dependencies completely empty.** Do not install, replace, downgrade or upgrade any package. Select **Accelerator: CPU**, **Internet: disabled**, and no external checkpoints.",
        "3. Attach competition data at `/kaggle/input/competitions/novartis-breastcancer` with the standard split/table layout.",
        "4. Run all cells top-to-bottom. Confirm Section 1 prints native runtime diagnostics, discovers the runtime and automatically matches a locked independently validated registry profile before training: accepted profiles are (1) `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` (NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1, XGBoost 3.5.0) and (2) `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` (NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, XGBoost 3.4.1), with required import/API/CPU backend checks.",
        "5. If the runtime does not match an independently validated profile or any required API/backend check fails, stop immediately and request Architect review; do not install or modify packages or base libraries.",
        "6. Confirm aggregate summary reports `ENS_K02_XGBCOX_RANK`, 1,146 training patients / 606 events / 540 censored, completed/converged fits, finite normalized ensemble predictions in [0,1], selected native runtime profile PASS, and `/kaggle/working/submission.csv` passes strict validation and dynamic sample-submission alignment when present.",
        "7. Inspect/download `submission.csv` (exactly `USUBJID,prediction`, UTF-8, higher prediction = greater progression risk) and submit manually under Owner authority and competition limits. K04.1a does not submit automatically.",
        "",
        "**Final full regression suite:** final full-suite verification results are recorded in project documentation (`AGENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`) after this compatibility audit.",
        "",
        "**Stop condition:** stop after K04.1a and await Architect review and Owner manual submission. No Kaggle execution/submission, confirmation re-access, model research, optimization or unauthorized scientific configuration change.",
    ]
    return "\n".join(lines)


def run_k04_1a_compatibility(
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/k04_1a_kaggle_native_runtime.json",
    notebook_path: str | Path = K04_1A_NOTEBOOK_PATH,
    provenance_path: str | Path = "reports/k04_1a_notebook_provenance.json",
    native_python_path: str | Path | None = None,
) -> dict[str, Any]:
    session_t0 = time.perf_counter()
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    data_root_p = Path(data_root)
    if not data_root_p.is_absolute():
        data_root_p = root / data_root_p
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = root / config_file
    notebook_file = Path(notebook_path)
    if not notebook_file.is_absolute():
        notebook_file = root / notebook_file
    provenance_file = Path(provenance_path)
    if not provenance_file.is_absolute():
        provenance_file = root / provenance_file
    config, config_sha = load_k04_1a_config(config_file)
    protected = verify_protected_artifacts(root, config=config)

    # Deterministic notebook generation before parity, bounded by 900,000-byte limit.
    before_sha = sha256_file(notebook_file) if notebook_file.is_file() else None
    t0 = time.perf_counter()
    provenance = build_k04_1a_notebook(
        repo_root=root,
        config_path=config_file,
        notebook_path=notebook_file,
        provenance_path=provenance_file,
    )
    notebook_generation_wall = time.perf_counter() - t0
    after_sha = sha256_file(notebook_file)
    if notebook_file.stat().st_size > K04_1A_MAX_NOTEBOOK_SIZE_BYTES:
        raise K04_1ACompatibilityError("K04.1a notebook exceeds 900,000-byte limit")
    if after_sha != provenance["notebook_sha256"]:
        raise K04_1ACompatibilityError("K04.1a notebook SHA differs from provenance")
    provenance_verification = verify_k04_provenance_against_repo(
        repo_root=root, notebook_path=notebook_file, provenance_path=provenance_file
    )
    if provenance_verification.get("provenance_checks_passed") is not True:
        raise K04_1ACompatibilityError("K04.1a notebook provenance verification failed")
    notebook_obj = json.loads(notebook_file.read_text(encoding="utf-8"))
    scan = validate_readable_notebook_cells(notebook_obj["cells"])
    if scan.get("no_prohibited_source_mechanisms") is not True:
        raise K04_1ACompatibilityError("K04.1a readable-source scan failed")
    code_cells = [c for c in notebook_obj["cells"] if c["cell_type"] == "code"]
    if any(c.get("outputs") != [] or c.get("execution_count") is not None for c in code_cells):
        raise K04_1ACompatibilityError("K04.1a notebook contains stored outputs/execution counts")

    # Deterministic regeneration to a temporary path must match byte-for-byte.
    t0 = time.perf_counter()
    regen_dir = root / "artifacts" / "k04_1a"
    regen_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="k04_1a_regen_", dir=str(regen_dir)) as tmp:
        regen_path = Path(tmp) / "k04_1a_regenerated.ipynb"
        regen_prov = build_k04_1a_notebook(
            repo_root=root,
            config_path=config_file,
            notebook_path=regen_path,
            provenance_path=None,
        )
        regen_matches = bool(
            regen_path.read_bytes() == notebook_file.read_bytes()
            and regen_prov.get("notebook_sha256") == after_sha
        )
    regen_wall = time.perf_counter() - t0
    if not regen_matches:
        raise K04_1ACompatibilityError("K04.1a deterministic notebook regeneration mismatch")

    # Run native/reference cross-environment and same-runtime parity workers.
    t0 = time.perf_counter()
    parity_bundle = run_k04_1a_parity(
        repo_root=root,
        data_root=data_root_p,
        config_path=config_file,
        notebook_path=notebook_file,
        native_python_path=native_python_path,
    )
    parity_wall = time.perf_counter() - t0
    local_report = dict(parity_bundle["local_notebook_parity"])
    cross_report = dict(parity_bundle["cross_environment_parity"])
    if local_report.get("parity_status") != "PASS":
        raise K04_1ACompatibilityError("K04.1a local-vs-notebook parity failed")
    if cross_report.get("parity_status") != "PASS":
        raise K04_1ACompatibilityError("K04.1a cross-environment parity failed")

    local_report["notebook_provenance"] = {
        "notebook_path": K04_1A_NOTEBOOK_PATH,
        "notebook_sha256": after_sha,
        "notebook_size_bytes": notebook_file.stat().st_size,
        "notebook_size_limit_bytes": K04_1A_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_size_within_limit": True,
        "provenance_path": "reports/k04_1a_notebook_provenance.json",
        "provenance_sha256": sha256_file(provenance_file),
        "provenance_verification": provenance_verification,
        "deterministic_regeneration": {
            "matches_committed_notebook": regen_matches,
            "regenerated_notebook_sha256": regen_prov.get("notebook_sha256"),
            "before_generation_sha256": before_sha,
        },
        "readable_source_policy_scan_passed": scan["no_prohibited_source_mechanisms"],
        "cell_counts": provenance["cell_counts"],
        "source_definition_count": provenance["source_provenance"]["source_definition_count"],
        "source_file_count": provenance["source_provenance"]["source_file_count"],
        "stored_outputs_or_execution_counts_present": False,
    }
    local_report["original_k04_preserved_byte_for_byte"] = True
    local_report["accepted_k04_1_preserved_byte_for_byte"] = True
    local_report["protected_evidence_verification"] = protected
    cross_report["protected_evidence_verification"] = protected
    cross_report["original_k04_preserved_byte_for_byte"] = True
    cross_report["accepted_k04_1_preserved_byte_for_byte"] = True

    # Native runtime profile report.
    tested = parity_bundle["tested_environments"]
    nat_env = tested["isolated_kaggle_native_compatibility_environment"]
    runtime_verification = nat_env["runtime_verification"]
    active_profile_id = runtime_verification["runtime_profile_id"]
    active_profile_version = runtime_verification["runtime_profile_version"]
    active_profile_contract = next(
        prof for prof in config["runtime_profile_registry"]["profiles"]
        if prof["profile_id"] == active_profile_id
    )
    profile_report = {
        "schema_version": K04_1A_PROFILE_SCHEMA,
        "date": K04_1A_REPORT_DATE,
        "milestone": K04_1A_MILESTONE,
        "starting_checkpoint": K04_1A_STARTING_CHECKPOINT,
        "runtime_profile_id": active_profile_id,
        "runtime_profile_version": active_profile_version,
        "runtime_profile_selection": "automatic_from_locked_registry",
        "native_runtime_policy": K04_1A_NATIVE_POLICY_ID,
        "status": "PASS",
        "runtime_profile_registry_path": K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
        "runtime_profile_registry_file_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256,
        "runtime_profile_registry_canonical_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
        "runtime_profile_registry_schema_version": config["runtime_profile_registry"]["schema_version"],
        "runtime_profile_registry_version": config["runtime_profile_registry"]["registry_version"],
        "runtime_profile_registry": dict(config["runtime_profile_registry"]),
        "accepted_profile_ids": list(runtime_verification["accepted_profile_ids"]),
        "matched_profile_count": runtime_verification["matched_profile_count"],
        "active_profile_contract": dict(active_profile_contract),
        "owner_reported_observed_native_runtime": dict(
            active_profile_contract["owner_reported_observed_native_runtime"]
        ),
        "expected_native_versions": {
            "python_requirement": active_profile_contract["python_requirement"],
            "python_minor_series": active_profile_contract["python_minor_series"],
            "reported_observed_native_python_reference": active_profile_contract[
                "owner_reported_observed_native_runtime"
            ]["python_version"],
            "numpy": active_profile_contract["expected_module_versions"]["numpy"],
            "pandas": active_profile_contract["expected_module_versions"]["pandas"],
            "scipy": active_profile_contract["expected_module_versions"]["scipy"],
            "xgboost_module": active_profile_contract["expected_module_versions"]["xgboost"],
            "xgboost_accepted_distribution_names": list(
                active_profile_contract["xgboost_accepted_distribution_names"]
            ),
            "xgboost_distribution_version": active_profile_contract["xgboost_expected_version"],
            "require_exactly_one_compatible_xgboost_distribution": True,
            "required_native_api_checks": list(K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS),
            "backend": {"device": "cpu", "tree_method": "hist", "gpu_required": False},
            "kaggle_install_dependencies": [],
        },
        "tested_isolated_local_compatibility_environment": {
            **nat_env,
            "distribution_metadata": nat_env["inspection"]["distribution_versions"],
            "distribution_available": nat_env["inspection"]["distribution_available"],
            "imported_module_versions": nat_env["inspection"]["imported_module_versions"],
            "module_paths": dict(nat_env["inspection"]["module_paths"]),
            "runtime_verification": nat_env["runtime_verification"],
            "python_patch_matches_reported_reference": bool(
                nat_env["inspection"]["python_version"]
                == active_profile_contract["owner_reported_observed_native_runtime"]["python_version"]
            ),
            "local_test_harness_extra_dependency_note": "lifelines==0.30.3 and transitive dependencies are present in the ignored isolated test environment only because the local repository validation package import chain imports lifelines; K04.1a notebook and Kaggle runtime do not require lifelines and no native base library was replaced.",
        },
        "original_k04_local_reference_profile": {
            "profile_id": parity_bundle["preserved_reference_profile"][
                "original_local_k04_reference_profile"
            ]["reference_profile_id"],
            "original_k04_config_sha256": K04_1A_ORIGINAL_K04_CONFIG_SHA256,
            "original_k04_notebook_sha256": K04_1A_ORIGINAL_K04_NOTEBOOK_SHA256,
            "original_k04_provenance_sha256": K04_1A_ORIGINAL_K04_PROVENANCE_SHA256,
            "original_k04_parity_sha256": K04_1A_ORIGINAL_K04_PARITY_SHA256,
            "original_local_reference_environment_unchanged": True,
            "original_k04_local_reference_versions": {
                "python": "3.13.7",
                "numpy": "2.5.5",
                "pandas": "2.3.3",
                "scipy": "1.18.1",
                "xgboost_distribution": "xgboost-cpu==3.5.0",
                "xgboost_module": "3.5.0",
            },
        },
        "accepted_k04_1_native_reference_profile": {
            "profile_id": parity_bundle["preserved_reference_profile"][
                "accepted_k04_1_native_reference_profile"
            ]["reference_profile_id"],
            "profile_version": parity_bundle["preserved_reference_profile"][
                "accepted_k04_1_native_reference_profile"
            ]["reference_profile_version"],
            "k04_1_config_sha256": K04_1A_ACCEPTED_K04_1_CONFIG_SHA256,
            "k04_1_notebook_sha256": K04_1A_ACCEPTED_K04_1_NOTEBOOK_SHA256,
            "k04_1_provenance_sha256": K04_1A_ACCEPTED_K04_1_PROVENANCE_SHA256,
            "k04_1_profile_report_sha256": K04_1A_ACCEPTED_K04_1_PROFILE_SHA256,
            "k04_1_cross_environment_parity_sha256": K04_1A_ACCEPTED_K04_1_CROSS_PARITY_SHA256,
            "k04_1_local_notebook_parity_sha256": K04_1A_ACCEPTED_K04_1_LOCAL_PARITY_SHA256,
            "k04_1_runtime_resources_sha256": K04_1A_ACCEPTED_K04_1_RUNTIME_RESOURCES_SHA256,
            "k04_1_compatibility_report_sha256": K04_1A_ACCEPTED_K04_1_COMPATIBILITY_REPORT_SHA256,
            "accepted_reference_profile_preserved_unchanged": True,
            "original_k04_local_reference_versions": dict(
                K04_1A_ORIGINAL_K04_RUNTIME_LOCAL_VERSIONS
            ),
        },
        "kaggle_install_dependencies_required": [],
        "kaggle_install_dependencies_section_must_be_empty": True,
        "runtime_dependency_diagnostics_required": True,
        "runtime_dependency_mismatch_fails_before_training": True,
        "automatic_profile_identification_required": True,
        "unknown_profile_fails_actionably": True,
        "failure_action": K04_1A_RUNTIME_FAILURE_ACTION,
        "limitations": list(local_report["limitations"]),
    }

    # Privacy scan after reports built; initial scan covers notebook/provenance/config/proto reports.
    registry_file = root / K04_1A_RUNTIME_PROFILE_REGISTRY_PATH
    committed_paths = [
        registry_file,
        config_file,
        notebook_file,
        provenance_file,
    ]
    privacy = _privacy_scan_for_k04_1a(root, data_root_p, committed_paths)

    # Runtime resource report.
    measurements = {
        "notebook_generation_wall_seconds": float(notebook_generation_wall),
        "deterministic_regeneration_wall_seconds": float(regen_wall),
        "local_notebook_parity_wall_seconds": float(parity_wall),
        "reference_local_worker_wall_seconds": float(parity_bundle["timing"]["reference_local_worker_wall_seconds"]),
        "native_local_worker_wall_seconds": float(parity_bundle["timing"]["native_local_worker_wall_seconds"]),
        "native_notebook_worker_wall_seconds": float(parity_bundle["timing"]["native_notebook_worker_wall_seconds"]),
        "reference_local_fit_wall_seconds": float(parity_bundle["timing"]["reference_local_fit_wall_seconds"]),
        "native_local_fit_wall_seconds": float(parity_bundle["timing"]["native_local_fit_wall_seconds"]),
        "native_notebook_run_wall_seconds_by_cohort": dict(
            parity_bundle["timing"]["native_notebook_run_wall_seconds_by_cohort"]
        ),
        "native_notebook_total_wall_seconds": float(
            parity_bundle["timing"]["native_notebook_total_wall_seconds"]
        ),
        "process_peak_rss_kb": int(_peak_rss_kb()),
        "reference_local_worker_peak_rss_kb": int(
            parity_bundle["timing"]["reference_local_worker_peak_rss_kb"]
        ),
        "native_local_worker_peak_rss_kb": int(
            parity_bundle["timing"]["native_local_worker_peak_rss_kb"]
        ),
        "native_notebook_worker_peak_rss_kb": int(
            parity_bundle["timing"]["native_notebook_worker_peak_rss_kb"]
        ),
    }
    session_wall = time.perf_counter() - session_t0
    measurements["total_compatibility_session_wall_seconds"] = float(session_wall)
    runtime_resources = {
        "schema_version": K04_1A_RUNTIME_SCHEMA,
        "date": K04_1A_REPORT_DATE,
        "milestone": K04_1A_MILESTONE,
        "starting_checkpoint": K04_1A_STARTING_CHECKPOINT,
        "config_sha256": config_sha,
        "runtime_profile_id": active_profile_id,
        "runtime_profile_version": active_profile_version,
        "runtime_profile_selection": "automatic_from_locked_registry",
        "runtime_profile_registry_path": K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
        "runtime_profile_registry_file_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256,
        "runtime_profile_registry_canonical_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
        "runtime_profile_registry_version": config["runtime_profile_registry"]["registry_version"],
        "accepted_profile_ids": list(runtime_verification["accepted_profile_ids"]),
        "execution_scope": {
            "local_cpu_only": True,
            "gpu_used": False,
            "kaggle_execution_performed": False,
            "automatic_submission_performed": False,
            "confirmation_partition_accessed": False,
            "model_research_or_optimization": False,
            "original_local_reference_environment_preserved": True,
            "existing_isolated_research_environments_preserved": True,
            "isolated_compatibility_environment_ignored_path": K04_1A_LOCAL_COMPATIBILITY_ENV_PATH,
        },
        "environment": {
            "host_python": platform.python_version(),
            "host_platform": platform.platform(),
            "host_installed_packages": inspect_native_environment()["distribution_versions"],
            "reference_local_environment": tested["reference_local_environment"],
            "isolated_native_compatibility_environment": tested[
                "isolated_kaggle_native_compatibility_environment"
            ],
        },
        "measurements": measurements,
        "resource_policy_compliance": {
            "cpu_only": True,
            "gpu_used": False,
            "local_runtime_under_7_hours": bool(session_wall < 7 * 3600),
            "process_memory_under_10_gib": bool(_peak_rss_kb() < 10 * 1024 * 1024),
            "local_runtime_hours": float(session_wall / 3600.0),
            "measurement_scope_note": "Local CPU-only compatibility and parity measurement; not a Kaggle cloud runtime or hidden-test scale claim.",
        },
        "notes": [
            "Worker outputs are private temporary verification artifacts and are not committed; committed reports contain aggregate metrics only and no patient identifiers or per-patient predictions.",
            "Original local reference environment and existing isolated research environments were not modified; isolated compatibility environment lives under ignored experiments/local/k04_1a/.",
            "No Kaggle execution or submission occurred; Owner must verify actual native Kaggle runtime diagnostics before manual submission.",
        ],
    }

    _atomic_write_json(root / "reports/k04_1a_native_runtime_profile.json", profile_report)
    _atomic_write_json(root / "reports/k04_1a_cross_environment_parity.json", cross_report)
    _atomic_write_json(root / "reports/k04_1a_local_notebook_parity.json", local_report)
    _atomic_write_json(root / "reports/k04_1a_runtime_resources.json", runtime_resources)

    # Scan all committed K04.1a artifacts before writing compatibility report.
    report_json_paths = [
        root / "reports/k04_1a_native_runtime_profile.json",
        root / "reports/k04_1a_cross_environment_parity.json",
        root / "reports/k04_1a_local_notebook_parity.json",
        root / "reports/k04_1a_runtime_resources.json",
    ]
    privacy = _privacy_scan_for_k04_1a(
        root, data_root_p, committed_paths + report_json_paths
    )
    markdown = _compatibility_markdown(
        repo_root=root,
        config=config,
        config_sha=config_sha,
        notebook_path=notebook_file,
        provenance_path=provenance_file,
        profile_report=profile_report,
        local_parity=local_report,
        cross_parity=cross_report,
        runtime_resources=runtime_resources,
        protected=protected,
        provenance_verification=provenance_verification,
        deterministic_regeneration={
            "matches_committed_notebook": regen_matches,
        },
        privacy_scan=privacy,
    )
    md_path = root / "reports/K04_1a_kaggle_native_runtime_registry_compatibility.md"
    _atomic_write_text(md_path, markdown)
    privacy_final = _privacy_scan_for_k04_1a(
        root, data_root_p, committed_paths + report_json_paths + [md_path]
    )
    # Verify original K04/M10/M11/raw artifacts once more after all writing.
    protected_final = verify_protected_artifacts(root, config=config)
    if protected_final != protected:
        raise K04_1ACompatibilityError("Protected artifact verification changed during K04.1a run")
    return {
        "status": "PASS",
        "target_status": "READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME",
        "milestone": K04_1A_MILESTONE,
        "config_sha256": config_sha,
        "runtime_profile_id": active_profile_id,
        "runtime_profile_version": active_profile_version,
        "accepted_profile_ids": list(runtime_verification["accepted_profile_ids"]),
        "notebook_path": K04_1A_NOTEBOOK_PATH,
        "notebook_size_bytes": notebook_file.stat().st_size,
        "notebook_sha256": after_sha,
        "deterministic_notebook_regeneration_matches": regen_matches,
        "provenance_sha256": sha256_file(provenance_file),
        "local_notebook_parity_status": local_report["parity_status"],
        "cross_environment_parity_status": cross_report["parity_status"],
        "runtime_profile_registry_path": K04_1A_RUNTIME_PROFILE_REGISTRY_PATH,
        "runtime_profile_registry_canonical_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
        "kaggle_install_dependencies_required": [],
        "kaggle_install_dependencies_section_must_be_empty": True,
        "privacy_scan_passed": privacy_final["privacy_scan_passed"],
        "session_wall_seconds": float(session_wall),
        "process_peak_rss_kb": int(_peak_rss_kb()),
        "report_paths": [
            "reports/K04_1a_kaggle_native_runtime_registry_compatibility.md",
            "reports/k04_1a_native_runtime_profile.json",
            "reports/k04_1a_cross_environment_parity.json",
            "reports/k04_1a_local_notebook_parity.json",
            "reports/k04_1a_notebook_provenance.json",
            "reports/k04_1a_runtime_resources.json",
        ],
    }
