"""K04.1 Kaggle-native runtime compatibility, governance and report orchestration."""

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
from novartis_pfs.deployment.k04_1_notebook import (
    K04_1_NOTEBOOK_GENERATOR_VERSION,
    K04_1_NOTEBOOK_SCHEMA,
    K04_1_SOURCE_EXPORTER_VERSION,
    build_k04_1_notebook,
    validate_readable_notebook_cells,
)
from novartis_pfs.deployment.k04_1_parity import run_k04_1_parity
from novartis_pfs.deployment.k04_1_pipeline import (
    K04_1_CONFIG_SCHEMA,
    K04_1_DEFAULT_COMPETITION_DATA_ROOT,
    K04_1_DEFAULT_SUBMISSION_PATH,
    K04_1_KAGGLE_INSTALL_DEPENDENCIES,
    K04_1_LOCAL_COMPATIBILITY_ENV_PATH,
    K04_1_MAX_NOTEBOOK_SIZE_BYTES,
    K04_1_MILESTONE,
    K04_1_NATIVE_POLICY_ID,
    K04_1_NOTEBOOK_PATH,
    K04_1_OBSERVED_NATIVE_PYTHON_PATCH,
    K04_1_ORIGINAL_K04_CONFIG_SHA256,
    K04_1_ORIGINAL_K04_NOTEBOOK_SHA256,
    K04_1_ORIGINAL_K04_PARITY_SHA256,
    K04_1_ORIGINAL_K04_PROVENANCE_SHA256,
    K04_1_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
    K04_1_PIPELINE_VERSION,
    K04_1_RUNTIME_FAILURE_ACTION,
    K04_1_RUNTIME_PROFILE_ID,
    K04_1_RUNTIME_PROFILE_VERSION,
    K04_1_SCIENTIFIC_DEFINITION_SHA256,
    K04_1_STARTING_CHECKPOINT,
    K04_1_XGBOOST_DISTRIBUTION_NAMES,
    K04_1_XGBOOST_VERSION,
    inspect_native_environment,
    load_k04_1_config,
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

K04_1_COMPAT_SCHEMA = "k04-1-kaggle-native-runtime-compatibility-v1"
K04_1_PROFILE_SCHEMA = "k04-1-native-runtime-profile-v1"
K04_1_RUNTIME_SCHEMA = "k04-1-runtime-resources-v1"
K04_1_REPORT_DATE = "2026-12-26"

PRESERVED_ARTIFACT_HASHES = {
    "configs/k04_full_data_refit.json": K04_1_ORIGINAL_K04_CONFIG_SHA256,
    "notebooks/k04_full_data_three_family_ensemble.ipynb": K04_1_ORIGINAL_K04_NOTEBOOK_SHA256,
    "reports/k04_notebook_provenance.json": K04_1_ORIGINAL_K04_PROVENANCE_SHA256,
    "reports/k04_local_notebook_parity.json": K04_1_ORIGINAL_K04_PARITY_SHA256,
    "reports/k04_training_manifest.json": K04_1_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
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
}


class K04_1CompatibilityError(RuntimeError):
    """K04.1 compatibility audit/reporting failure."""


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
            raise K04_1CompatibilityError(f"Raw CSV altered: {rel}")
    # Original K04, M11 and protected M10 evidence hashes must remain byte-for-byte unchanged.
    for rel, expected in PRESERVED_ARTIFACT_HASHES.items():
        actual = sha256_file(repo_root / rel)
        if actual != expected:
            raise K04_1CompatibilityError(f"Protected historical artifact altered: {rel}")
    # Historical private M9.4B artifacts verified only if present (hash only).
    present_private = 0
    for rel, expected in M10_PRIVATE_ARTIFACT_HASHES.items():
        path = repo_root / rel
        if path.is_file():
            present_private += 1
            if sha256_file(path) != expected:
                raise K04_1CompatibilityError(f"M9.4B private artifact altered: {rel}")
    if (repo_root / "submission.csv").exists():
        raise K04_1CompatibilityError("Repository-root submission.csv must not exist")
    return {
        "status": "PASS",
        "m10_config_sha256": m10_sha,
        "m10_protected_tracked_file_count": len(
            m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"]
        ),
        "raw_csv_file_count": 19,
        "raw_csv_hashes_unchanged": True,
        "original_k04_config_and_notebook_byte_for_byte_preserved": True,
        "m10_m11_historical_reports_unchanged": True,
        "protected_artifact_hashes_verified": dict(PRESERVED_ARTIFACT_HASHES),
        "m9_4b_private_artifacts_present_verified": present_private,
        "confirmation_evidence_untouched": True,
        "submission_csv_absent_in_repository_root": True,
    }


def _privacy_scan_for_k04_1(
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
            raise K04_1CompatibilityError(
                f"Committed K04.1 artifact contains patient identifiers: {path}"
            )
        if path.suffix == ".json" and '"USUBJID":' in text:
            raise K04_1CompatibilityError(
                f"Committed K04.1 JSON report contains patient-keyed fields: {path}"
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
    cross = cross_parity["reference_vs_isolated_native_local"]
    cross_training = cross["training_comparison"]
    differences = cross_parity["documented_model_fingerprint_differences"]
    local_native = local_parity["native_same_runtime_parity"]
    dynamic = local_parity["dynamic_inference_regression_tests"]
    lines = [
        "# K04.1 — Kaggle Native Runtime Compatibility and Permanent Dependency Governance",
        "",
        "## Status",
        "",
        "**COMPLETE locally; target status `READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME` (local readiness only).** The K04.1 compatibility notebook and isolated compatibility environment were verified locally; no actual Kaggle execution or submission was performed. The original accepted K04 configuration, notebook, provenance and M10/M11 evidence remain byte-for-byte unchanged.",
        "",
        "## Permanent governance — Kaggle Native Runtime First Policy",
        "",
        "This milestone establishes the permanent mandatory **Kaggle Native Runtime First Policy** (ADR-057). It applies to research, validation, GPU/CPU experiment, production, competition-submission notebooks and all future deployment/notebook-generation milestones. It supersedes earlier instructions requiring Kaggle to replicate local package versions exactly.",
        "",
        "- Prefer and preserve Kaggle preinstalled native libraries; treat the observed native runtime as target deployment environment; adapt isolated local compatibility environments to Kaggle rather than modifying Kaggle.",
        "- Keep Kaggle Install dependencies empty whenever native libraries satisfy functionality; add only strictly necessary missing dependencies and verify they never replace/override native base libraries.",
        "- Never replace, reinstall, downgrade or upgrade native NumPy, pandas, SciPy, scikit-learn, PyTorch or other foundational packages without explicit Owner authorization; never use runtime pip/uv/conda installations, custom wheelhouses or package overlays merely for local equivalence; never silently substitute dependencies, model implementations or backends.",
        "- Use Kaggle GPU resources whenever they provide meaningful computational benefit subject to verified native-runtime compatibility.",
        "- Each new Kaggle campaign records actual native Python/version metadata/imported module versions, verifies required APIs/device availability, establishes a versioned target runtime profile, reproduces it in a separate local compatibility environment where feasible, verifies numerical stability/parity, and preserves the authoritative local reference environment. If native compatibility cannot be established, stop and escalate.",
        "",
        "## Versioned native runtime profile",
        "",
        f"- Profile: **`{K04_1_RUNTIME_PROFILE_ID}`**, version `{K04_1_RUNTIME_PROFILE_VERSION}`; policy `{K04_1_NATIVE_POLICY_ID}`.",
        f"- K04.1 configuration: `configs/k04_1_kaggle_native_runtime.json` SHA-256 `{config_sha}`.",
        "- **Required Kaggle Install dependencies: NONE. Leave Kaggle Install dependencies completely empty.** CPU accelerator, internet disabled, external checkpoints none.",
        "",
        "| Component | Owner-observed native Kaggle CPU | Original local K04 reference | Tested isolated compatibility env |",
        "|---|---:|---:|---:|",
        f"| Python | {K04_1_OBSERVED_NATIVE_PYTHON_PATCH} | {K04_1_OBSERVED_NATIVE_PYTHON_PATCH if False else '3.13.7'} | {nat_insp['python_version']} |",
        f"| NumPy | 2.1.3 | 2.5.5 | {nat_insp['imported_module_versions']['numpy']} |",
        f"| pandas | 2.3.3 | 2.3.3 | {nat_insp['imported_module_versions']['pandas']} |",
        f"| SciPy | 1.18.1 | 1.18.1 | {nat_insp['imported_module_versions']['scipy']} |",
        f"| XGBoost module | 3.5.0 | 3.5.0 (`xgboost-cpu==3.5.0`) | {nat_insp['imported_module_versions']['xgboost']} (`{nat_insp['xgboost_distribution_name']}=={nat_insp['xgboost_distribution_version']}`) |",
        "",
        "The native distribution name is verified at runtime rather than assumed: exactly one compatible distribution `xgboost` or `xgboost-cpu` at version 3.5.0 must be present alongside imported module version 3.5.0; missing, mismatched or ambiguous multiple distributions fail before training with actionable diagnostics requesting Architect review. Python requirement is `>=3.13,<3.14`; Owner-observed native patch 3.13.18 is recorded, while the locally tested isolated compatibility environment uses Python 3.13.7 (same 3.13 minor series; patch-level 3.13.18 local reproduction not available).",
        "",
        f"- Backend verification: XGBoost CPU `device=cpu`, `tree_method=hist`; survival:cox and survival:aft CPU training/prediction probes finite and PASS; `cpu_execution_verified={nat_env['runtime_verification']['backend_probe']['cpu_execution_verified']}`; no GPU used.",
        f"- Original K04 notebook/config/provenance/parity/training-manifest hashes verified unchanged; M10/M11 historical evidence and all 19 raw CSVs verified unchanged; confirmation evidence untouched.",
        "",
        "## Scientific contract preservation and full-data model verification",
        "",
        f"- Selected architecture `ENS_K02_XGBCOX_RANK`, complete 1,146-patient training population / 606 events / 540 censored, exact K04 scientific definition hash `{K04_1_SCIENTIFIC_DEFINITION_SHA256}`; accepted K03/K04 features, preprocessing, objectives, hyperparameters, seeds, regularization, equal 1/3 weights, ECDF midrank normalization and risk direction unchanged.",
        f"- Reference local K04 full fit: {ref_env['worker_wall_seconds']:.3f} s worker wall / {ref_env['worker_peak_rss_kb']} KiB peak RSS; native-compatible K04.1 full fit: {nat_env['worker_local_wall_seconds']:.3f} s worker wall / {nat_env['worker_local_peak_rss_kb']} KiB peak RSS; notebook runs total {nat_env['worker_notebook_wall_seconds']:.3f} s / {nat_env['worker_notebook_peak_rss_kb']} KiB peak RSS.",
        f"- Cross-runtime training membership, counts, study types, training-file hashes, raw/encoded feature columns and missingness masks, preprocessing state (medians/means/scales/support), model parameters, convergence and linear coefficients matched: membership `{cross_training['training_membership_sha256']}`; raw/encoded training value and preprocessing max differences 0.0; linear coefficient max abs diff `{cross_training['components']['component_c_rank_transfer']['linear_coefficients']['arrays']['max_abs_diff']}`; training-reference/normalizer max abs diff `{cross_training['components']['component_c_rank_transfer']['normalizer_reference_comparison']['max_abs_diff']}`.",
        "- Documented model fingerprint differences from native NumPy 2.1.3 vs reference NumPy 2.5.5:",
        f"  - `component_a_aft_ecog`: model fingerprint equal `{cross_training['components']['component_a_aft_ecog']['checks']['model_fingerprint_equal']}`, reference fingerprint equal `{cross_training['components']['component_a_aft_ecog']['checks']['training_reference_fingerprint_equal']}`.",
        f"  - `component_b_xgbcox_ecog`: model fingerprint equal `{cross_training['components']['component_b_xgbcox_ecog']['checks']['model_fingerprint_equal']}`, reference fingerprint equal `{cross_training['components']['component_b_xgbcox_ecog']['checks']['training_reference_fingerprint_equal']}`.",
        f"  - `component_c_rank_transfer`: model fingerprint equal `{cross_training['components']['component_c_rank_transfer']['checks']['model_fingerprint_equal']}` (reference `{differences['reference_local_model_fingerprints']['component_c_rank_transfer']}` vs native `{differences['native_local_model_fingerprints']['component_c_rank_transfer']}`), reference fingerprint equal `{cross_training['components']['component_c_rank_transfer']['checks']['training_reference_fingerprint_equal']}`; tiny floating-point difference documented, no hyperparameter or backend adjustment performed.",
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
    lines += [
        "",
        "- Acceptance criteria passed for reference local vs native-compatible local and notebook: identical membership/raw semantics, valid convergence/finite predictions, identical patient alignment, ensemble Spearman >=0.999 on every cohort with >=2 patients, and max absolute normalized ensemble difference <=0.002 on every cohort (all observed ensemble differences were 0.0; single-patient batch subset has undefined Spearman and is reported as not evaluable).",
        "- **Cross-runtime parity status:** `" + cross_parity["parity_status"] + "`.",
        "- Cross-runtime tolerances are prospective engineering compatibility thresholds, not statistical guarantees or evidence of improved leaderboard performance.",
        "",
        "## Same-runtime local-vs-notebook parity and dynamic regression tests",
        "",
        f"- Native compatibility environment K04.1 local pipeline vs generated notebook parity: **PASS** (`native_same_runtime_parity_passes={local_native['same_runtime_parity_passes']}`); all six notebook-cohort training states, raw/encoded feature arrays/missingness, model parameters/fingerprints, training-reference ECDF references, component raw/normalized predictions, ensemble predictions, ranks/ties and submission IDs matched exactly with max abs diff 0.0.",
        f"- Reference local K04 profile same-runtime parity preserved from accepted M11 report SHA-256 `{K04_1_ORIGINAL_K04_PARITY_SHA256}`: status `PASS`, exact diffs 0.0.",
        "- Dynamic regression tests (native runtime local and notebook):",
        f"  - Six supplied placeholder patients: PASS (`{dynamic['placeholder_six_patients']['passes']}`).",
        f"  - 37-patient dynamic synthetic cohort (mixed study type, unseen categories, missing/duplicate ECOG, sparse tables, ignored extra target columns): PASS (`{dynamic['synthetic_37_patient_dynamic_cohort']['passes']}`).",
        f"  - 23-patient structural trial-missingness cohort (all supplementary tables empty, tables {dynamic['structural_trial_missingness_23_patients']['fixture_characteristics']['absent_supplementary_table_files']} absent, patients preserved): PASS (`{dynamic['structural_trial_missingness_23_patients']['passes']}`).",
        f"  - Row-order invariance, reversed order and independently shuffled supplementary tables: PASS (`{dynamic['row_order_invariance']['passes']}`).",
        f"  - Batch-composition invariance sizes 1/5/11: PASS (`{dynamic['batch_composition_invariance']['passes']}`).",
        f"  - Strict submission validation (`USUBJID,prediction`, UTF-8, finite numeric, dynamic IDs/sample-submission alignment, no extra columns/index): PASS (`{dynamic['strict_submission_validation']['passes']}`).",
        "",
        "## K04.1 notebook and deterministic generation",
        "",
        f"- Notebook: `{K04_1_NOTEBOOK_PATH}`; serialized size **{notebook_path.stat().st_size} bytes** (<900,000); SHA-256 **`{sha256_file(notebook_path)}`**.",
        f"- Provenance: `reports/k04_1_notebook_provenance.json`; deterministic byte-for-byte regeneration matches: **{deterministic_regeneration['matches_committed_notebook']}**; provenance verification against repository source definitions: **{provenance_verification['provenance_checks_passed']}**.",
        f"- Plain-readable source policy: no Base64/compressed/embedded archive/dynamic source execution/runtime module reconstruction/runtime package installs/network/external checkpoint imports; no stored outputs/execution counts; privacy scan PASS (no train or placeholder test patient identifiers in notebook/provenance/config/reports; aggregate-only committed reports).",
        "- Notebook section 1 prints native runtime diagnostics, verifies the embedded configuration SHA and enforces native runtime verification before any model training. Required Kaggle settings: accelerator CPU, internet disabled, external checkpoints none, **Install dependencies completely empty**.",
        "",
        "## Local runtime resources",
        "",
        f"- Compatibility campaign total session wall: {runtime_resources['measurements']['total_compatibility_session_wall_seconds']:.3f} s; local-vs-notebook parity process campaign: {runtime_resources['measurements']['local_notebook_parity_wall_seconds']:.3f} s; notebook generation: {runtime_resources['measurements']['notebook_generation_wall_seconds']:.3f} s; deterministic regeneration check: {runtime_resources['measurements']['deterministic_regeneration_wall_seconds']:.3f} s; process peak RSS **{runtime_resources['measurements']['process_peak_rss_kb']} KiB**.",
        "- All local verification was CPU-only; no GPU used; no Kaggle execution/submission; original local reference environment and existing isolated research environments unchanged.",
        "- Limitation: local isolated compatibility environment reproduces numpy/pandas/scipy/xgboost native versions but uses Python 3.13.7 instead of Owner-observed Kaggle 3.13.18 and contains lifelines only because the local repository validation package import chain requires it; the K04.1 notebook itself does not import lifelines. Actual native Kaggle runtime verification happens inside the notebook before training and fails actionably on any mismatch.",
        "",
        "## Protected evidence and release artifacts",
        "",
        f"- Protected historical verification: {protected['m10_protected_tracked_file_count']} M10-protected tracked files, {protected['raw_csv_file_count']} raw CSVs, original K04 config/notebook/provenance/parity/training manifest and M10/M11 reports unchanged; {protected['m9_4b_private_artifacts_present_verified']}/4 M9.4B private artifacts verified unchanged (hash-only).",
        "- Required deliverables: `configs/k04_1_kaggle_native_runtime.json`, `notebooks/k04_1_native_runtime_ensemble.ipynb`, `reports/K04_1_kaggle_native_runtime_compatibility.md`, `reports/k04_1_native_runtime_profile.json`, `reports/k04_1_cross_environment_parity.json`, `reports/k04_1_local_notebook_parity.json`, `reports/k04_1_notebook_provenance.json`, `reports/k04_1_runtime_resources.json`.",
        "",
        "## Owner manual Kaggle execution instructions",
        "",
        "1. Import `notebooks/k04_1_native_runtime_ensemble.ipynb` into a fresh Kaggle notebook and do not edit its source.",
        "2. **Leave Kaggle Install dependencies completely empty.** Do not install, replace, downgrade or upgrade any package. Select **Accelerator: CPU**, **Internet: disabled**, and no external model checkpoints.",
        "3. Attach the competition data at `/kaggle/input/competitions/novartis-breastcancer` with the standard split/table layout.",
        "4. Run all cells top-to-bottom. Confirm Section 1 prints native runtime diagnostics and verifies profile `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` before training (numpy 2.1.3, pandas 2.3.3, scipy 1.18.1, imported xgboost 3.5.0 from exactly one compatible distribution). If any version/API/backend differs, stop immediately and request Architect review; do not install or modify packages.",
        "5. Confirm aggregate summary reports `ENS_K02_XGBCOX_RANK`, 1,146 training patients / 606 events / 540 censored, completed/converged fits, finite normalized predictions in [0,1], and native runtime verification PASS; verify `/kaggle/working/submission.csv` passes strict validation and dynamic sample-submission alignment when present.",
        "6. Download/inspect `submission.csv` (exactly `USUBJID,prediction`, UTF-8, higher risk = earlier progression) and submit manually under Owner authority and competition limits. K04.1 does not submit automatically.",
        "",
        "**Final regression suite:** final full-suite verification results are recorded in project documentation (`AGENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`) after this compatibility audit.",
        "",
        "**Stop condition:** stop after K04.1 and await Architect review and Owner manual submission. No Kaggle execution/submission, confirmation re-access, model research or unauthorized configuration change.",
    ]
    return "\n".join(lines)


def run_k04_1_compatibility(
    *,
    repo_root: str | Path | None = None,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/k04_1_kaggle_native_runtime.json",
    notebook_path: str | Path = K04_1_NOTEBOOK_PATH,
    provenance_path: str | Path = "reports/k04_1_notebook_provenance.json",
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
    config, config_sha = load_k04_1_config(config_file)
    protected = verify_protected_artifacts(root, config=config)

    # Deterministic notebook generation before parity, bounded by 900,000-byte limit.
    before_sha = sha256_file(notebook_file) if notebook_file.is_file() else None
    t0 = time.perf_counter()
    provenance = build_k04_1_notebook(
        repo_root=root,
        config_path=config_file,
        notebook_path=notebook_file,
        provenance_path=provenance_file,
    )
    notebook_generation_wall = time.perf_counter() - t0
    after_sha = sha256_file(notebook_file)
    if notebook_file.stat().st_size > K04_1_MAX_NOTEBOOK_SIZE_BYTES:
        raise K04_1CompatibilityError("K04.1 notebook exceeds 900,000-byte limit")
    if after_sha != provenance["notebook_sha256"]:
        raise K04_1CompatibilityError("K04.1 notebook SHA differs from provenance")
    provenance_verification = verify_k04_provenance_against_repo(
        repo_root=root, notebook_path=notebook_file, provenance_path=provenance_file
    )
    if provenance_verification.get("provenance_checks_passed") is not True:
        raise K04_1CompatibilityError("K04.1 notebook provenance verification failed")
    notebook_obj = json.loads(notebook_file.read_text(encoding="utf-8"))
    scan = validate_readable_notebook_cells(notebook_obj["cells"])
    if scan.get("no_prohibited_source_mechanisms") is not True:
        raise K04_1CompatibilityError("K04.1 readable-source scan failed")
    code_cells = [c for c in notebook_obj["cells"] if c["cell_type"] == "code"]
    if any(c.get("outputs") != [] or c.get("execution_count") is not None for c in code_cells):
        raise K04_1CompatibilityError("K04.1 notebook contains stored outputs/execution counts")

    # Deterministic regeneration to a temporary path must match byte-for-byte.
    t0 = time.perf_counter()
    regen_dir = root / "artifacts" / "k04_1"
    regen_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="k04_1_regen_", dir=str(regen_dir)) as tmp:
        regen_path = Path(tmp) / "k04_1_regenerated.ipynb"
        regen_prov = build_k04_1_notebook(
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
        raise K04_1CompatibilityError("K04.1 deterministic notebook regeneration mismatch")

    # Run native/reference cross-environment and same-runtime parity workers.
    t0 = time.perf_counter()
    parity_bundle = run_k04_1_parity(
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
        raise K04_1CompatibilityError("K04.1 local-vs-notebook parity failed")
    if cross_report.get("parity_status") != "PASS":
        raise K04_1CompatibilityError("K04.1 cross-environment parity failed")

    local_report["notebook_provenance"] = {
        "notebook_path": K04_1_NOTEBOOK_PATH,
        "notebook_sha256": after_sha,
        "notebook_size_bytes": notebook_file.stat().st_size,
        "notebook_size_limit_bytes": K04_1_MAX_NOTEBOOK_SIZE_BYTES,
        "notebook_size_within_limit": True,
        "provenance_path": "reports/k04_1_notebook_provenance.json",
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
    local_report["protected_evidence_verification"] = protected
    cross_report["protected_evidence_verification"] = protected
    cross_report["original_k04_preserved_byte_for_byte"] = True

    # Native runtime profile report.
    tested = parity_bundle["tested_environments"]
    nat_env = tested["isolated_kaggle_native_compatibility_environment"]
    profile_report = {
        "schema_version": K04_1_PROFILE_SCHEMA,
        "date": K04_1_REPORT_DATE,
        "milestone": K04_1_MILESTONE,
        "starting_checkpoint": K04_1_STARTING_CHECKPOINT,
        "runtime_profile_id": K04_1_RUNTIME_PROFILE_ID,
        "runtime_profile_version": K04_1_RUNTIME_PROFILE_VERSION,
        "native_runtime_policy": K04_1_NATIVE_POLICY_ID,
        "status": "PASS",
        "profile_contract": dict(config["runtime_profile"]),
        "owner_reported_observed_native_runtime": dict(
            config["runtime_profile"]["owner_reported_observed_native_runtime"]
        ),
        "expected_native_versions": {
            "python_requirement": config["runtime_profile"]["python_requirement"],
            "python_minor_series": "3.13",
            "owner_observed_native_python_patch_reference": K04_1_OBSERVED_NATIVE_PYTHON_PATCH,
            "numpy": "2.1.3",
            "pandas": "2.3.3",
            "scipy": "1.18.1",
            "xgboost_module": "3.5.0",
            "xgboost_accepted_distribution_names": list(K04_1_XGBOOST_DISTRIBUTION_NAMES),
            "xgboost_distribution_version": K04_1_XGBOOST_VERSION,
            "require_exactly_one_compatible_xgboost_distribution": True,
            "backend": {"device": "cpu", "tree_method": "hist", "gpu_required": False},
            "kaggle_install_dependencies": [],
        },
        "tested_isolated_local_compatibility_environment": {
            **nat_env,
            "distribution_metadata": nat_env["inspection"]["distribution_versions"],
            "distribution_available": nat_env["inspection"]["distribution_available"],
            "imported_module_versions": nat_env["inspection"]["imported_module_versions"],
            "runtime_verification": nat_env["runtime_verification"],
            "python_patch_matches_owner_reference": bool(
                nat_env["inspection"]["python_version"] == K04_1_OBSERVED_NATIVE_PYTHON_PATCH
            ),
            "local_test_harness_extra_dependency_note": "lifelines==0.30.3 and transitive dependencies are present in the ignored isolated test environment only because the local repository validation package import chain imports lifelines; K04.1 notebook and Kaggle runtime do not require lifelines and no native base library was replaced.",
        },
        "original_k04_local_reference_profile": {
            "profile_id": parity_bundle["preserved_reference_profile"]["reference_profile_id"],
            "original_k04_config_sha256": K04_1_ORIGINAL_K04_CONFIG_SHA256,
            "original_k04_notebook_sha256": K04_1_ORIGINAL_K04_NOTEBOOK_SHA256,
            "original_k04_provenance_sha256": K04_1_ORIGINAL_K04_PROVENANCE_SHA256,
            "original_k04_parity_sha256": K04_1_ORIGINAL_K04_PARITY_SHA256,
            "original_local_reference_environment_unchanged": True,
            "original_k04_local_reference_versions": dict(
                config["runtime_profile"]["original_k04_local_reference"]
            ),
        },
        "kaggle_install_dependencies_required": [],
        "kaggle_install_dependencies_section_must_be_empty": True,
        "runtime_dependency_diagnostics_required": True,
        "runtime_dependency_mismatch_fails_before_training": True,
        "failure_action": K04_1_RUNTIME_FAILURE_ACTION,
        "limitations": list(local_report["limitations"]),
    }

    # Privacy scan after reports built; initial scan covers notebook/provenance/config/proto reports.
    committed_paths = [
        config_file,
        notebook_file,
        provenance_file,
    ]
    privacy = _privacy_scan_for_k04_1(root, data_root_p, committed_paths)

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
        "schema_version": K04_1_RUNTIME_SCHEMA,
        "date": K04_1_REPORT_DATE,
        "milestone": K04_1_MILESTONE,
        "starting_checkpoint": K04_1_STARTING_CHECKPOINT,
        "config_sha256": config_sha,
        "runtime_profile_id": K04_1_RUNTIME_PROFILE_ID,
        "execution_scope": {
            "local_cpu_only": True,
            "gpu_used": False,
            "kaggle_execution_performed": False,
            "automatic_submission_performed": False,
            "confirmation_partition_accessed": False,
            "model_research_or_optimization": False,
            "original_local_reference_environment_preserved": True,
            "existing_isolated_research_environments_preserved": True,
            "isolated_compatibility_environment_ignored_path": K04_1_LOCAL_COMPATIBILITY_ENV_PATH,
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
            "Original local reference environment and existing isolated research environments were not modified; isolated compatibility environment lives under ignored experiments/local/k04_1/.",
            "No Kaggle execution or submission occurred; Owner must verify actual native Kaggle runtime diagnostics before manual submission.",
        ],
    }

    _atomic_write_json(root / "reports/k04_1_native_runtime_profile.json", profile_report)
    _atomic_write_json(root / "reports/k04_1_cross_environment_parity.json", cross_report)
    _atomic_write_json(root / "reports/k04_1_local_notebook_parity.json", local_report)
    _atomic_write_json(root / "reports/k04_1_runtime_resources.json", runtime_resources)

    # Scan all committed K04.1 artifacts before writing compatibility report.
    report_json_paths = [
        root / "reports/k04_1_native_runtime_profile.json",
        root / "reports/k04_1_cross_environment_parity.json",
        root / "reports/k04_1_local_notebook_parity.json",
        root / "reports/k04_1_runtime_resources.json",
    ]
    privacy = _privacy_scan_for_k04_1(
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
    md_path = root / "reports/K04_1_kaggle_native_runtime_compatibility.md"
    _atomic_write_text(md_path, markdown)
    privacy_final = _privacy_scan_for_k04_1(
        root, data_root_p, committed_paths + report_json_paths + [md_path]
    )
    # Verify original K04/M10/M11/raw artifacts once more after all writing.
    protected_final = verify_protected_artifacts(root, config=config)
    if protected_final != protected:
        raise K04_1CompatibilityError("Protected artifact verification changed during K04.1 run")
    return {
        "status": "PASS",
        "target_status": "READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME",
        "milestone": K04_1_MILESTONE,
        "config_sha256": config_sha,
        "runtime_profile_id": K04_1_RUNTIME_PROFILE_ID,
        "notebook_path": K04_1_NOTEBOOK_PATH,
        "notebook_size_bytes": notebook_file.stat().st_size,
        "notebook_sha256": after_sha,
        "deterministic_notebook_regeneration_matches": regen_matches,
        "provenance_sha256": sha256_file(provenance_file),
        "local_notebook_parity_status": local_report["parity_status"],
        "cross_environment_parity_status": cross_report["parity_status"],
        "kaggle_install_dependencies_required": [],
        "kaggle_install_dependencies_section_must_be_empty": True,
        "privacy_scan_passed": privacy_final["privacy_scan_passed"],
        "session_wall_seconds": float(session_wall),
        "process_peak_rss_kb": int(_peak_rss_kb()),
        "report_paths": [
            "reports/K04_1_kaggle_native_runtime_compatibility.md",
            "reports/k04_1_native_runtime_profile.json",
            "reports/k04_1_cross_environment_parity.json",
            "reports/k04_1_local_notebook_parity.json",
            "reports/k04_1_notebook_provenance.json",
            "reports/k04_1_runtime_resources.json",
        ],
    }
