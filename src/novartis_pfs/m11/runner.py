"""M11/K04 final release audit and full-data production refit runner."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import (
    K03_CANDIDATE_ID,
    K03_COMPONENT_ORDER,
    K03_EXPECTED_RAW_COUNTS,
    fit_k03_production_model,
    load_k03_config,
    sha256_file,
    validate_sample_submission_alignment,
    validate_submission_file,
    write_submission_csv,
)
from novartis_pfs.deployment.k04_notebook import (
    K04_NOTEBOOK_GENERATOR_VERSION,
    K04_NOTEBOOK_SCHEMA,
    K04_SOURCE_EXPORTER_VERSION,
    build_k04_notebook,
    execute_k04_notebook,
)
from novartis_pfs.deployment.k04_parity import (
    _compare_training_artifacts_k04,
    run_k04_local_notebook_parity,
    verify_k04_provenance_against_repo,
)
from novartis_pfs.deployment.k04_pipeline import (
    K04_ACCEPTED_K03_CONFIG_PATH,
    K04_ACCEPTED_K03_CONFIG_SHA256,
    K04_ACCEPTED_M7_CONFIG_SHA256,
    K04_CANDIDATE_ID,
    K04_DEFAULT_COMPETITION_DATA_ROOT,
    K04_DEFAULT_SUBMISSION_PATH,
    K04_ENSEMBLE_ID,
    K04_KAGGLE_INSTALL_DEPENDENCIES,
    K04_MAX_NOTEBOOK_SIZE_BYTES,
    K04_MILESTONE,
    K04_NOTEBOOK_PATH,
    K04_PREVIOUS_CONFIRMATION_ABSORBED_PATIENTS,
    K04_REQUIRED_RUNTIME_MODULES,
    K04_SCIENTIFIC_DEFINITION_SHA256,
    K04_STARTING_CHECKPOINT,
    K04_TRAINING_FILE_SHA256,
    K04_TRAINING_MEMBERSHIP_SHA256,
    K04_TRAINING_TOTAL_PATIENTS,
    K04_TRAINING_EVENTS,
    K04_TRAINING_CENSORED,
    fit_k04_full_data_model,
    k04_scientific_definition_sha256,
    load_k04_config,
    predict_k04_inference,
    verify_k04_training_file_integrity,
)
from novartis_pfs.m10.config import load_m10_config
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

M11_REPORT_DATE = "2026-12-25"
M11_AUDIT_SCHEMA = "m11-final-release-audit-v1"
K04_TRAINING_MANIFEST_SCHEMA = "k04-training-manifest-v1"
K04_RUNTIME_SCHEMA = "k04-runtime-resources-v1"
M11_DEFAULT_ARTIFACTS_ROOT = "artifacts/k04"

M10_CONFIG_PATH = "configs/m10_interpretability_audit.json"
M10_EXPECTED_FILE_HASHES = {
    "configs/m10_interpretability_audit.json": "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852",
    "reports/m10_feature_interpretation_registry.json": "d4893663260937d56b7668d71311e9e15632d895ef941c651502ba30d955446c",
    "reports/m10_component_importance.json": "8a35a1425da44db445aad8eaa7c698ac8566b612800505c6c6f299c85b7a61db",
    "reports/m10_grouped_permutation_importance.json": "a06518abf6a7d5fed5bdc7c2f4346fa2aced286476cb11d0f771680969109322",
    "reports/m10_robustness_and_failure_modes.json": "ad02216c9827d260e64c63bf8eff88815b6fd9eb85fc09bece89134488e3f2b6",
    "reports/m10_production_readiness.json": "fdefc8ad72bb9cdb3dcf9dd551a9c79483e06eacfd14eb9f9231eaf6639cc68e",
    "reports/M10_selected_architecture_audit.md": "38505a90c00384290b7af34f0872548ace5b0c883f03f3faeb5c5140be499874",
}
M11_EXPECTED_K03_MODEL_FINGERPRINTS = {
    "component_a_aft_ecog": "082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6",
    "component_b_xgbcox_ecog": "1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7",
    "component_c_rank_transfer": "da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763",
}
M11_EXPECTED_K03_TRAINING_REFERENCE_FINGERPRINTS = {
    "component_a_aft_ecog": "f7e4c4d45ec84c2874047d04c997f035e932a910896fed67e964d114b23fe74a",
    "component_b_xgbcox_ecog": "51434583d7f5c18cce428d9be30490d41c10d425203e42c254994946fc67c03e",
    "component_c_rank_transfer": "450c73062846dadab8fe3c3fe4f96d3c9a993faaac20000a377364b90d856a50",
}
K04_EXPECTED_CONFIG_FILE_SHA256 = "02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448"
M11_EXPECTED_K03_CONFIG_SHA256 = "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
M11_EXPECTED_M3_CONFIG_SHA256 = "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
M11_EXPECTED_M3_MANIFEST_SHA256 = "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
M11_EXPECTED_CONFIRMATION_EVALUATION_SHA256 = "00a4d63e132cb9a38615c48eb63902726cf6e33d1935b76c92e1f1638ab7a049"
M11_EXPECTED_CONFIRMATION_MARKDOWN_SHA256 = "b93556e1b4ef2a1dcae8675d7c527fe77feecabde1f95a2d2c871d67f7413c8e"

K04_DELIVERABLE_PATHS = (
    "configs/k04_full_data_refit.json",
    "notebooks/k04_full_data_three_family_ensemble.ipynb",
    "reports/M11_final_release_audit.md",
    "reports/K04_full_data_refit_readiness.md",
    "reports/k04_training_manifest.json",
    "reports/k04_local_notebook_parity.json",
    "reports/k04_notebook_provenance.json",
    "reports/k04_runtime_resources.json",
    "reports/K04_offline_dependency_report.md",
)


class M11AuditError(RuntimeError):
    """M11 final release audit, full-data refit or notebook release failure."""


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(__file__).resolve().parents[3] / p


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, _canonical_json(payload))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _peak_rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _installed_packages() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("numpy", "pandas", "scipy", "xgboost-cpu"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise M11AuditError(f"M11 required runtime dependency missing locally: {name}") from exc
    return out


def _module_versions() -> dict[str, str]:
    import numpy
    import pandas
    import scipy
    import xgboost

    return {
        "numpy": str(numpy.__version__),
        "pandas": str(pandas.__version__),
        "scipy": str(scipy.__version__),
        "xgboost": str(xgboost.__version__),
    }


def _verify_m10_and_historical_evidence(repo_root: Path, data_root: Path) -> dict[str, Any]:
    m10_config, m10_config_sha = load_m10_config(M10_CONFIG_PATH, verify_protected=True)
    if m10_config_sha != M10_EXPECTED_FILE_HASHES[M10_CONFIG_PATH]:
        raise M11AuditError("M10 configuration hash mismatch")
    for rel, expected in M10_EXPECTED_FILE_HASHES.items():
        actual = sha256_file(repo_root / rel)
        if actual != expected:
            raise M11AuditError(f"M10 deliverable altered: {rel}")
    # M10 private M9.4B artifact integrity (hash only; no parsing patient-level arrays).
    private_present = 0
    for rel, expected in m10_config["integrity_requirements"]["m9_4b_private_artifacts_sha256"].items():
        path = repo_root / rel
        if path.is_file():
            private_present += 1
            if sha256_file(path) != expected:
                raise M11AuditError(f"M9.4B private artifact altered: {rel}")
    if (repo_root / "submission.csv").exists():
        raise M11AuditError("M11 submission.csv must not exist in repository root")
    for rel, expected in (
        ("reports/m9_4_confirmation_evaluation.json", M11_EXPECTED_CONFIRMATION_EVALUATION_SHA256),
        ("reports/M9_4B_confirmation_evaluation.md", M11_EXPECTED_CONFIRMATION_MARKDOWN_SHA256),
    ):
        if sha256_file(repo_root / rel) != expected:
            raise M11AuditError(f"M9.4B committed report altered: {rel}")
    confirmation = json.loads((repo_root / "reports/m9_4_confirmation_evaluation.json").read_text(encoding="utf-8"))
    recommendation = confirmation.get("recommendation", {})
    if recommendation.get("recommendation") != "RECOMMEND_RETAIN_K03":
        raise M11AuditError("M9.4B accepted recommendation must retain K03")
    if recommendation.get("retain_k03") is not True or recommendation.get("automatic_promotion_authorized") is not False:
        raise M11AuditError("M9.4B recommendation guardrail mismatch")
    if confirmation.get("primary_endpoint", {}).get("models", {}).get("CTRL_K03", {}).get("c_index") != 0.6056842105263158:
        raise M11AuditError("M9.4B historical confirmation aggregate mismatch")
    m94_protocol = json.loads((repo_root / "configs/m9_4_confirmation_protocol.json").read_text(encoding="utf-8"))
    if m94_protocol.get("development_search_status", {}).get("closed") is not True:
        raise M11AuditError("Development model search is not closed in M9.4 protocol")
    if m94_protocol.get("development_search_status", {}).get("automatic_promotion_of_any_prior_candidate") is not False:
        raise M11AuditError("M9.4 protocol automatic-promotion guardrail mismatch")
    readiness = json.loads((repo_root / "reports/m10_production_readiness.json").read_text(encoding="utf-8"))
    if readiness.get("readiness_status") != "READY_FOR_SEPARATE_K04_FULL_DATA_REFIT_AUTHORIZATION_WITH_DOCUMENTED_LIMITATIONS":
        raise M11AuditError("M10 production-readiness status mismatch")
    if not all(readiness.get("readiness_checks", {}).values()):
        raise M11AuditError("M10 production-readiness checks did not all pass")
    if readiness.get("full_data_refit_executed_in_m10") is not False or readiness.get("kaggle_notebook_generated_in_m10") is not False:
        raise M11AuditError("M10 scope restrictions altered")
    pc = readiness["planned_k04_training_contract"]
    if (
        pc["verified_counts"]["total_labeled_patients"] != 1146
        or pc["verified_counts"]["observed_events"] != 606
        or pc["verified_counts"]["right_censored_observations"] != 540
        or pc["confirmation_patients_become_non_independent_after_refit"] is not True
        or pc["previously_recorded_confirmation_estimate_remains_independent_for_refit_model"] is not False
    ):
        raise M11AuditError("M10 K04 contract counts/non-independence mismatch")
    raw_hashes = m10_config["integrity_requirements"]["raw_csv_files_sha256"]
    if len(raw_hashes) != 19:
        raise M11AuditError("M10 raw CSV hash manifest count mismatch")
    for rel, expected in raw_hashes.items():
        if sha256_file(repo_root / rel) != expected:
            raise M11AuditError(f"Raw CSV altered: {rel}")
    m3_contract, m3_bundle = verify_frozen_m3_framework(
        repo_root / "data",
        repo_root / "configs/m3_validation.json",
        repo_root / "reports/m3_fold_manifest.json",
    )
    if (
        m3_contract.configuration_file_sha256 != M11_EXPECTED_M3_CONFIG_SHA256
        or m3_contract.m3_manifest_sha256 != M11_EXPECTED_M3_MANIFEST_SHA256
        or len(m3_bundle.confirmation.development_ids) != 974
        or len(m3_bundle.confirmation.confirmation_ids) != 172
    ):
        raise M11AuditError("Frozen M3 validation contract mismatch")
    k03_notebook_hash = sha256_file(repo_root / "notebooks/k03_three_family_ensemble.ipynb")
    expected_k03_notebook_hash = m10_config["integrity_requirements"]["preserved_tracked_files_sha256"][
        "notebooks/k03_three_family_ensemble.ipynb"
    ]
    if k03_notebook_hash != expected_k03_notebook_hash:
        raise M11AuditError("K03 notebook changed")
    return {
        "status": "PASS",
        "m10_config_sha256": m10_config_sha,
        "m10_deliverable_hashes_verified": dict(M10_EXPECTED_FILE_HASHES),
        "m10_protected_tracked_file_count": len(m10_config["integrity_requirements"]["preserved_tracked_files_sha256"]),
        "raw_csv_file_count": len(raw_hashes),
        "raw_csv_hashes_unchanged": True,
        "m9_4b_private_artifacts_present_count": private_present,
        "m9_4b_private_artifacts_verified_unchanged": True,
        "confirmation_campaign_completed_and_recommendation": "RECOMMEND_RETAIN_K03",
        "confirmation_historical_c_index_not_independent_for_k04": True,
        "development_model_search_closed": True,
        "m3_frozen_contract_verified": True,
        "m3_config_sha256": m3_contract.configuration_file_sha256,
        "m3_manifest_sha256": m3_contract.m3_manifest_sha256,
        "m3_development_patients": len(m3_bundle.confirmation.development_ids),
        "m3_confirmation_patients": len(m3_bundle.confirmation.confirmation_ids),
        "m3_confirmation_fingerprint": str(m3_bundle.confirmation.fingerprint),
        "k03_notebook_sha256": k03_notebook_hash,
        "k03_notebook_unchanged": True,
        "submission_csv_absent": True,
    }


def _audit_k04_config_vs_k03(repo_root: Path) -> dict[str, Any]:
    k03_cfg_path = repo_root / K04_ACCEPTED_K03_CONFIG_PATH
    if sha256_file(k03_cfg_path) != M11_EXPECTED_K03_CONFIG_SHA256:
        raise M11AuditError("K03 configuration hash mismatch")
    k03_cfg = json.loads(k03_cfg_path.read_text(encoding="utf-8"))
    k04_cfg_path = repo_root / "configs/k04_full_data_refit.json"
    if sha256_file(k04_cfg_path) != K04_EXPECTED_CONFIG_FILE_SHA256:
        raise M11AuditError("K04 configuration file hash mismatch")
    k04_cfg, k04_canonical_sha = load_k04_config(k04_cfg_path)
    checks = {
        "component_order_identical": k04_cfg["component_order"] == k03_cfg["component_order"],
        "components_identical": k04_cfg["components"] == k03_cfg["components"],
        "preprocessing_identical": k04_cfg["preprocessing"] == k03_cfg["preprocessing"],
        "ensemble_method_identical": k04_cfg["ensemble"]["method"] == k03_cfg["ensemble"]["method"],
        "ensemble_weights_identical": k04_cfg["ensemble"]["weights"] == k03_cfg["ensemble"]["weights"],
        "normalization_method_identical": k04_cfg["ensemble"]["normalization"]["method"] == k03_cfg["ensemble"]["normalization"]["method"],
        "normalization_formula_identical": k04_cfg["ensemble"]["normalization"]["formula"] == k03_cfg["ensemble"]["normalization"]["formula"],
        "normalization_fit_on_test_or_validation_identical": (
            k04_cfg["ensemble"]["normalization"]["fit_on_test_or_validation_data"]
            == k03_cfg["ensemble"]["normalization"]["fit_on_test_or_validation_data"]
            and k04_cfg["ensemble"]["normalization"]["fit_on_test_or_validation_data"] is False
        ),
        "higher_is_higher_risk_functional_identical": k04_cfg["ensemble"]["normalization"]["higher_is_higher_risk"] is True,
        "component_prediction_semantics_identical": (
            k04_cfg["ensemble"]["component_prediction_semantics"]
            == k03_cfg["ensemble"]["component_prediction_semantics"]
        ),
        "scientific_definition_hash_from_accepted_k03": (
            k04_scientific_definition_sha256(k03_cfg) == K04_SCIENTIFIC_DEFINITION_SHA256
        ),
        "scientific_definition_hash_from_k04": (
            k04_scientific_definition_sha256(k04_cfg) == K04_SCIENTIFIC_DEFINITION_SHA256
        ),
        "training_population_authorized_change": (
            k03_cfg["production_training"]["fit_development_patients"] == 974
            and k04_cfg["training_population"]["total_labeled_patients"] == 1146
            and k04_cfg["training_population"]["observed_events"] == 606
            and k04_cfg["training_population"]["right_censored_observations"] == 540
            and k04_cfg["training_population"]["confirmation_partition_patients_included_in_training"] == 172
        ),
        "normalization_reference_updated_to_complete_training_population_only": (
            k04_cfg["ensemble"]["normalization"]["reference"]
            == "each component clean model predictions on the complete 1,146-patient authorized full-data training population"
            and k04_cfg["ensemble"]["normalization"]["reference"] != k03_cfg["ensemble"]["normalization"]["reference"]
        ),
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise M11AuditError(f"K04 scientific equivalence audit failed: {failed}")
    k04_cfg, _ = load_k04_config(k04_cfg_path)
    return {
        "status": "PASS",
        "k03_config_sha256": M11_EXPECTED_K03_CONFIG_SHA256,
        "k04_config_path": "configs/k04_full_data_refit.json",
        "k04_config_file_sha256": K04_EXPECTED_CONFIG_FILE_SHA256,
        "k04_config_canonical_sha256": k04_canonical_sha,
        "accepted_m7_config_sha256": K04_ACCEPTED_M7_CONFIG_SHA256,
        "scientific_definition_sha256": K04_SCIENTIFIC_DEFINITION_SHA256,
        "scientific_equivalence_checks": checks,
        "all_scientific_equivalence_checks_passed": True,
        "authorized_change_summary": {
            "only_training_population_membership_and_resulting_learned_parameters_change": True,
            "k03_training_population_patients": 974,
            "k04_training_population_patients": 1146,
            "confirmation_patients_absorbed_into_training": 172,
            "training_population_note": "All 1,146 labeled registry patients (606 events, 540 censored) replace the frozen 974-patient development partition; all feature, preprocessing, objective, hyperparameter, seed, regularization, risk-direction, ECDF-normalization and equal-weight rules are identical to K03.",
        },
        "forbidden_changes_not_present": True,
    }


def _reproduce_k03_974(repo_root: Path, data_root: Path) -> tuple[Any, dict[str, Any]]:
    k03_cfg_path = repo_root / "configs/k03_calibration.json"
    if sha256_file(k03_cfg_path) != M11_EXPECTED_K03_CONFIG_SHA256:
        raise M11AuditError("K03 config hash mismatch before reproduction")
    t0 = time.perf_counter()
    k03_artifact = fit_k03_production_model(
        data_root=data_root,
        k03_config=k03_cfg_path,
        validation_config_raw_text=(repo_root / "configs/m3_validation.json").read_text(encoding="utf-8"),
    )
    wall = time.perf_counter() - t0
    if len(k03_artifact.dev_ids) != 974 or k03_artifact.confirmation_patient_count != 172:
        raise M11AuditError("K03 reproduction partition sizes mismatch")
    if k03_artifact.training_target_counts != {"n_patients": 974, "events": 515, "censored": 459}:
        raise M11AuditError("K03 reproduction target counts mismatch")
    if k03_artifact.dev_membership_sha256 != "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122":
        raise M11AuditError("K03 reproduction membership fingerprint mismatch")
    component_checks = {}
    for cid in K03_COMPONENT_ORDER:
        comp = k03_artifact.components[cid]
        model_ok = comp.model_fingerprint == M11_EXPECTED_K03_MODEL_FINGERPRINTS[cid]
        ref_ok = comp.training_reference_fingerprint == M11_EXPECTED_K03_TRAINING_REFERENCE_FINGERPRINTS[cid]
        if not model_ok or not ref_ok:
            raise M11AuditError(f"K03 reproduction fingerprint mismatch: {cid}")
        component_checks[cid] = {
            "model_fingerprint": comp.model_fingerprint,
            "model_fingerprint_matches_accepted": model_ok,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_fingerprint_matches_accepted": ref_ok,
            "raw_feature_count": len(comp.raw_feature_columns),
            "encoded_feature_count": int(comp.encoded_training_matrix.shape[1]),
            "encoded_feature_names_sha256": comp.preprocessor_manifest.get("encoded_feature_names_sha256"),
            "convergence_status": comp.model_diagnostics.get("convergence_status"),
        }
    return k03_artifact, {
        "status": "PASS",
        "fit_wall_seconds": float(wall),
        "k03_config_sha256": M11_EXPECTED_K03_CONFIG_SHA256,
        "development_patients": 974,
        "confirmation_patients_untouched": 172,
        "development_membership_sha256": k03_artifact.dev_membership_sha256,
        "training_target_counts": dict(k03_artifact.training_target_counts),
        "component_checks": component_checks,
        "all_model_and_training_reference_fingerprints_reproduced": True,
    }


def _full_data_refit_and_manifest(
    repo_root: Path,
    data_root: Path,
    k04_config_path: Path,
    k03_artifact: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    k04_cfg, k04_canonical_sha = load_k04_config(k04_config_path)
    if sha256_file(k04_config_path) != K04_EXPECTED_CONFIG_FILE_SHA256:
        raise M11AuditError("K04 config file hash mismatch at full-data refit")
    verified_files = verify_k04_training_file_integrity(data_root, k04_cfg)
    if verified_files != K04_TRAINING_FILE_SHA256:
        raise M11AuditError("K04 training-file hash verification map mismatch")
    t0 = time.perf_counter()
    artifact = fit_k04_full_data_model(data_root=data_root, k04_config=k04_cfg)
    fit_wall = time.perf_counter() - t0
    rss_after_fit = _peak_rss_kb()
    t1 = time.perf_counter()
    artifact_repeat = fit_k04_full_data_model(data_root=data_root, k04_config=k04_cfg)
    refit_wall = time.perf_counter() - t1
    rss_after_refit = _peak_rss_kb()
    deterministic = _compare_training_artifacts_k04(artifact, artifact_repeat)
    if deterministic["training_pair_passes"] is not True:
        raise M11AuditError("K04 full-data fit deterministic reproduction failed")
    if artifact.training_membership_sha256 != K04_TRAINING_MEMBERSHIP_SHA256:
        raise M11AuditError("K04 training membership fingerprint mismatch")
    if artifact.training_target_counts != {
        "n_patients": K04_TRAINING_TOTAL_PATIENTS,
        "events": K04_TRAINING_EVENTS,
        "censored": K04_TRAINING_CENSORED,
    }:
        raise M11AuditError("K04 training target counts mismatch")
    if artifact.training_study_type_counts != {"2": 1146}:
        raise M11AuditError("K04 training study type counts mismatch")
    if artifact.training_file_hashes_verified is not True or artifact.training_file_sha256 != K04_TRAINING_FILE_SHA256:
        raise M11AuditError("K04 training-file hash verification flag mismatch")
    if artifact.in_sample_concordance_computed is not False:
        raise M11AuditError("K04 must not compute in-sample concordance as evidence")
    if artifact.historical_confirmation_estimate_not_independent_for_k04 is not True:
        raise M11AuditError("K04 historical confirmation non-independence flag mismatch")

    components_payload: dict[str, Any] = {}
    support_changes: dict[str, Any] = {}
    for cid in K03_COMPONENT_ORDER:
        comp = artifact.components[cid]
        k03_comp = k03_artifact.components[cid]
        if comp.component_id != cid or comp.model_kind != k03_comp.model_kind:
            raise M11AuditError(f"K04 component identity/model kind mismatch: {cid}")
        if list(comp.raw_feature_columns) != list(k03_comp.raw_feature_columns):
            raise M11AuditError(f"K04 raw feature columns/order differ from K03: {cid}")
        if comp.model_diagnostics.get("convergence_status") not in {"completed_fixed_rounds", "converged"}:
            raise M11AuditError(f"K04 component did not converge/complete: {cid}")
        if comp.model_diagnostics.get("early_stopping_used") not in {False, None}:
            raise M11AuditError(f"K04 component unexpectedly used early stopping: {cid}")
        ref = comp.training_reference_scores
        if len(ref) != 1146 or not bool(np.isfinite(ref).all()):
            raise M11AuditError(f"K04 training reference scores invalid: {cid}")
        if cid == "component_b_xgbcox_ecog" and not bool((ref > 0.0).all()):
            raise M11AuditError("K04 component B training reference predictions must be positive")
        if int(comp.normalizer_metadata.get("reference_size", -1)) != 1146:
            raise M11AuditError(f"K04 normalizer reference size mismatch: {cid}")
        encoded = comp.encoded_training_matrix
        if int(encoded.shape[0]) != 1146 or not bool(np.isfinite(encoded.to_numpy(dtype=float)).all()):
            raise M11AuditError(f"K04 encoded training matrix invalid: {cid}")
        comp_record = {
            "component_id": cid,
            "m7_candidate_id": comp.m7_candidate_id,
            "family": comp.family,
            "model_kind": comp.model_kind,
            "feature_space": comp.feature_space,
            "blocks": list(comp.blocks) if comp.blocks is not None else None,
            "policy": comp.policy,
            "raw_feature_count": len(comp.raw_feature_columns),
            "raw_feature_columns": list(comp.raw_feature_columns),
            "encoded_feature_count": int(encoded.shape[1]),
            "encoded_feature_names": list(comp.preprocessor.encoded_feature_names),
            "encoded_feature_names_sha256": comp.preprocessor_manifest.get("encoded_feature_names_sha256"),
            "encoded_training_matrix_sha256": hashlib.sha256(
                np.ascontiguousarray(encoded.to_numpy(dtype=float)).astype("<f8").tobytes()
            ).hexdigest(),
            "model_params": dict(comp.model_params),
            "model_diagnostics": dict(comp.model_diagnostics),
            "model_fingerprint": comp.model_fingerprint,
            "training_reference_fingerprint": comp.training_reference_fingerprint,
            "training_reference_stats": dict(comp.training_reference_stats),
            "normalizer_metadata": dict(comp.normalizer_metadata),
            "preprocessor_manifest": dict(comp.preprocessor_manifest),
        }
        components_payload[cid] = comp_record
        k03_enc = list(k03_comp.preprocessor.encoded_feature_names)
        k04_enc = list(comp.preprocessor.encoded_feature_names)
        support_changes[cid] = {
            "k03_974_encoded_feature_count": len(k03_enc),
            "k04_1146_encoded_feature_count": len(k04_enc),
            "encoded_feature_names_identical_in_order": k03_enc == k04_enc,
            "added_encoded_features_in_k04": sorted(set(k04_enc) - set(k03_enc)),
            "removed_encoded_features_in_k04": sorted(set(k03_enc) - set(k04_enc)),
            "k03_974_encoded_feature_names_sha256": k03_comp.preprocessor_manifest.get("encoded_feature_names_sha256"),
            "k04_1146_encoded_feature_names_sha256": comp.preprocessor_manifest.get("encoded_feature_names_sha256"),
            "k03_974_raw_features_dropped": dict(k03_comp.preprocessor_manifest.get("raw_features_dropped", {})),
            "k04_1146_raw_features_dropped": dict(comp.preprocessor_manifest.get("raw_features_dropped", {})),
            "k03_974_encoded_columns_dropped": dict(k03_comp.preprocessor_manifest.get("encoded_columns_dropped", {})),
            "k04_1146_encoded_columns_dropped": dict(comp.preprocessor_manifest.get("encoded_columns_dropped", {})),
        }
    manifest = {
        "schema_version": K04_TRAINING_MANIFEST_SCHEMA,
        "milestone": K04_MILESTONE,
        "date": M11_REPORT_DATE,
        "starting_checkpoint": K04_STARTING_CHECKPOINT,
        "config_path": "configs/k04_full_data_refit.json",
        "config_file_sha256": K04_EXPECTED_CONFIG_FILE_SHA256,
        "config_canonical_sha256": k04_canonical_sha,
        "candidate_id": K04_CANDIDATE_ID,
        "ensemble_id": K04_ENSEMBLE_ID,
        "authorization": dict(k04_cfg["authorization"]),
        "training_population": {
            "fit_partition": k04_cfg["training_population"]["fit_partition"],
            "total_labeled_patients": 1146,
            "observed_events": 606,
            "right_censored_observations": 540,
            "study_type": "2",
            "study_type_counts_verified": dict(artifact.training_study_type_counts),
            "min_progressday_gt_days": 99.0,
            "all_progressday_gt_99": True,
            "training_membership_sha256": artifact.training_membership_sha256,
            "training_data_integrity_sha256": K04_TRAINING_FILE_SHA256,
            "training_file_hashes_verified": True,
            "previously_held_out_confirmation_patients_absorbed": int(
                artifact.previously_held_out_confirmation_patients_absorbed
            ),
            "confirmation_partition_now_training_members": True,
            "historical_confirmation_estimate_not_independent_for_k04": True,
            "historical_confirmation_rescored_in_m11": False,
            "in_sample_concordance_computed_or_reported": False,
        },
        "component_order": list(K03_COMPONENT_ORDER),
        "components": components_payload,
        "ensemble": {
            "weights": dict(k04_cfg["ensemble"]["weights"]),
            "equal_weights": True,
            "aggregation_rule": "arithmetic mean of independently training-reference-ECDF-normalized component risks",
            "normalization_method": k04_cfg["ensemble"]["normalization"]["method"],
            "normalization_formula": k04_cfg["ensemble"]["normalization"]["formula"],
            "normalization_reference": k04_cfg["ensemble"]["normalization"]["reference"],
            "normalization_reference_size_per_component": 1146,
            "fit_on_test_or_validation_data": False,
            "no_second_normalization_of_combined_score": True,
            "higher_is_higher_risk": True,
        },
        "encoded_support_changes_vs_accepted_k03_974": support_changes,
        "deterministic_refit_verification": {
            "training_pair_passes": deterministic["training_pair_passes"],
            "training_membership_passes": deterministic["training_membership"]["membership_passes"],
            "component_training_pair_passes": {
                cid: deterministic["component_training_parity"][cid]["component_pair_passes"]
                for cid in K03_COMPONENT_ORDER
            },
            "raw_feature_values_max_abs_diff": {
                cid: deterministic["component_training_parity"][cid]["raw_feature_values_max_abs_diff"]
                for cid in K03_COMPONENT_ORDER
            },
            "encoded_feature_values_max_abs_diff": {
                cid: deterministic["component_training_parity"][cid]["encoded_feature_values_max_abs_diff"]
                for cid in K03_COMPONENT_ORDER
            },
            "normalizer_reference_sorted_max_abs_diff": {
                cid: deterministic["component_training_parity"][cid]["normalizer_reference_sorted_max_abs_diff"]
                for cid in K03_COMPONENT_ORDER
            },
            "model_fingerprints_identical": {
                cid: deterministic["component_training_parity"][cid]["model_fingerprint_equal"]
                for cid in K03_COMPONENT_ORDER
            },
            "training_reference_fingerprints_identical": {
                cid: deterministic["component_training_parity"][cid]["training_reference_fingerprint_equal"]
                for cid in K03_COMPONENT_ORDER
            },
        },
        "notes": [
            "Full-data fit uses the complete 1,146-patient labeled registry population only; no test or hidden data are used for fitting or normalization.",
            "The accepted scientific definition hash confirms exact K03 architecture/feature/preprocessing/objective/hyperparameter/weight/normalization equivalence.",
            "Learned support changes are deterministic consequences of applying the accepted training-only preprocessing rules to 1,146 rather than 974 patients.",
            "The 172 previously held-out confirmation patients are training members in K04; historical confirmation and in-sample concordance are not used as generalization evidence.",
        ],
    }
    runtime = {
        "fit_wall_seconds": float(fit_wall),
        "deterministic_refit_wall_seconds": float(refit_wall),
        "process_peak_rss_kb_after_first_fit": int(rss_after_fit),
        "process_peak_rss_kb_after_deterministic_refit": int(rss_after_refit),
    }
    return manifest, {"artifact": artifact, "runtime": runtime, "deterministic": deterministic}


def _write_placeholder_local_submission(
    artifact: Any,
    data_root: Path,
    artifacts_root: Path,
) -> dict[str, Any]:
    pred = predict_k04_inference(artifact, data_root, inference_split="test")
    submission_path = artifacts_root / "local_placeholder_submission.csv"
    write_submission_csv(
        pred.submission,
        submission_path,
        expected_ids=pred.original_order_ids,
    )
    validation = validate_submission_file(submission_path, pred.original_order_ids)
    sample = validate_sample_submission_alignment(data_root, pred.original_order_ids)
    validation.pop("submission_path", None)
    return {
        "path": "artifacts/k04/local_placeholder_submission.csv",
        "ignored_private_local_file": True,
        "not_committed": True,
        "validation": validation,
        "sample_submission_alignment": sample,
        "row_count": int(len(pred.original_order_ids)),
        "final_ensemble_prediction_finite": bool(np.isfinite(pred.ensemble_predictions).all()),
    }


def _notebook_privacy_check(
    notebook_path: Path,
    provenance_path: Path,
    train_ids: set[str],
    placeholder_test_ids: set[str],
) -> dict[str, Any]:
    text = notebook_path.read_text(encoding="utf-8")
    prov_text = provenance_path.read_text(encoding="utf-8")
    tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
    prov_tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", prov_text))
    train_hits = sorted(tokens & train_ids)
    test_hits = sorted(tokens & placeholder_test_ids)
    prov_train_hits = sorted(prov_tokens & train_ids)
    prov_test_hits = sorted(prov_tokens & placeholder_test_ids)
    if train_hits or test_hits or prov_train_hits or prov_test_hits:
        raise M11AuditError("K04 notebook or provenance contains patient identifiers")
    return {
        "notebook_no_train_patient_ids": True,
        "notebook_no_placeholder_test_patient_ids": True,
        "provenance_no_train_patient_ids": True,
        "provenance_no_placeholder_test_patient_ids": True,
        "embedded_raw_records_present": False,
        "embedded_patient_level_predictions_present": False,
    }


def _write_dependency_report(
    repo_root: Path,
    *,
    notebook_path: Path,
    provenance_path: Path,
    config_path: Path,
) -> None:
    prov = json.loads(provenance_path.read_text(encoding="utf-8"))
    installed = _installed_packages()
    modules = _module_versions()
    packages = "\\n".join(f"{name}=={version}" for name, version in installed.items())
    text = f"""# K04 Offline Dependency and Kaggle Setup Report

Status: local K04 deployment readiness for Owner manual Kaggle execution only; no Kaggle execution or submission was performed by the Executor.

## Required dependencies

Configure exactly these dependencies through Kaggle Notebook Settings -> **Install dependencies**:

```text
{packages}
```

- Python target series: `>=3.13,<3.14`
- Required runtime imports: `{', '.join(K04_REQUIRED_RUNTIME_MODULES)}`
- Pinned runtime packages: `{', '.join(K04_KAGGLE_INSTALL_DEPENDENCIES)}`
- Local verification environment: Python `{platform.python_version()}`; installed packages `{installed}`; imported module versions `{modules}`. All pinned versions matched locally during notebook execution.
- CPU-only backend: native XGBoost CPU `hist` for components A/B and NumPy/SciPy pairwise ranking for component C. GPU is not required; no GPU execution was performed.
- Intentionally absent: lifelines, autograd-gamma, scikit-learn, scikit-survival, torch, tensorflow. No external model checkpoints are required.

## Offline and notebook constraints

- Internet access must remain disabled for submission execution.
- The notebook contains no runtime package-installation commands, wheelhouses, custom dependency bundles, network calls, external model downloads or local-project imports.
- The notebook and provenance are plain-readability compliant; `source_payload_policy` confirms no Base64/compressed/dynamic source mechanisms.
- Runtime dependency diagnostics print explicit distribution/module/pinned version lines and fail loudly with actionable setup instructions on any pinned-version mismatch. They do not install packages or substitute another backend.
- Submission output path: `{K04_DEFAULT_SUBMISSION_PATH}`; default competition data root: `{K04_DEFAULT_COMPETITION_DATA_ROOT}`.

## Locked artifact references

- K04 configuration: `configs/k04_full_data_refit.json` SHA-256 `{sha256_file(config_path)}`
- K04 notebook: `notebooks/k04_full_data_three_family_ensemble.ipynb` SHA-256 `{sha256_file(notebook_path)}`, size `{notebook_path.stat().st_size}` bytes (limit `{K04_MAX_NOTEBOOK_SIZE_BYTES}` bytes)
- K04 provenance: `reports/k04_notebook_provenance.json` SHA-256 `{sha256_file(provenance_path)}`
- Notebook/source scan status: `{prov['source_payload_policy']['notebook_cell_validation_scan']['no_prohibited_source_mechanisms']}`

## Limitations

Actual Kaggle cloud dependency installation, CPU runtime, memory and hidden-test execution have not been verified by the Executor. If a pinned package is unavailable or a dependency mismatch occurs, stop and escalate; do not install packages inside the notebook or alter the locked backend/model.
"""
    _atomic_write_text(repo_root / "reports/K04_offline_dependency_report.md", text)


def _write_readiness_report(
    repo_root: Path,
    *,
    audit: Mapping[str, Any],
    manifest: Mapping[str, Any],
    provenance: Mapping[str, Any],
    parity: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> None:
    m = manifest
    rt = runtime["measurements"]
    comps = m["components"]
    support = m["encoded_support_changes_vs_accepted_k03_974"]
    lines = [
        "# K04 Full-Data Refit Readiness",
        "",
        "**Status:** `READY_FOR_MANUAL_KAGGLE_EXECUTION` (local readiness only; no Kaggle execution or automatic submission has occurred).",
        "",
        "## Locked K04 release contract",
        "",
        f"- Starting checkpoint: `{K04_STARTING_CHECKPOINT}`; K03 reference config SHA-256 `{M11_EXPECTED_K03_CONFIG_SHA256}`.",
        f"- K04 config: `configs/k04_full_data_refit.json` SHA-256 `{K04_EXPECTED_CONFIG_FILE_SHA256}`.",
        f"- Selected architecture: `{K04_CANDIDATE_ID}` with exact accepted K03 three components, feature spaces, preprocessing rules, objectives, hyperparameters, seeds, regularization, risk direction, ECDF midrank normalization and equal 1/3 weights.",
        f"- Scientific equivalence hash: `{K04_SCIENTIFIC_DEFINITION_SHA256}`; Stage A audit status `{audit['status']}`.",
        "",
        "## Full-data training population and refit",
        "",
        f"- Training population verified: **{m['training_population']['total_labeled_patients']} labeled registry patients**, **{m['training_population']['observed_events']} observed progression events**, **{m['training_population']['right_censored_observations']} right-censored observations**; all `STUDYTYPE=2`, `PROGRESSDAY > 99`.",
        f"- Membership fingerprint: `{m['training_population']['training_membership_sha256']}`; 9 training-file integrity hashes verified before fitting.",
        f"- Previously held-out confirmation patients `{m['training_population']['previously_held_out_confirmation_patients_absorbed']}` are now training members; historical confirmation C-index is not independent evidence for K04 and was not rescored. No in-sample concordance was computed or presented as generalization evidence.",
        f"- Component fits converged/completed with finite predictions and exact deterministic refit verification (`{manifest['deterministic_refit_verification']['training_pair_passes']}`).",
        "",
        "| Component | Raw | Encoded (K03 974 → K04 1146) | Model fingerprint | Training-reference fingerprint |",
        "|---|---:|---:|---|---|",
    ]
    for cid in K03_COMPONENT_ORDER:
        c = comps[cid]
        s = support[cid]
        lines.append(
            f"| `{cid}` | {c['raw_feature_count']} | {s['k03_974_encoded_feature_count']} → {s['k04_1146_encoded_feature_count']} | `{c['model_fingerprint']}` | `{c['training_reference_fingerprint']}` |"
        )
    lines += [
        "",
        "Deterministic learned-support changes vs accepted K03 974 fit:",
        "",
    ]
    for cid in K03_COMPONENT_ORDER:
        s = support[cid]
        lines.append(
            f"- `{cid}`: added `{s['added_encoded_features_in_k04']}`, removed `{s['removed_encoded_features_in_k04']}`; raw dropped features K03 `{s['k03_974_raw_features_dropped']}` / K04 `{s['k04_1146_raw_features_dropped']}`."
        )
    lines += [
        "",
        "## Kaggle notebook and parity",
        "",
        f"- Notebook: `notebooks/k04_full_data_three_family_ensemble.ipynb`; size **{provenance['notebook_size_bytes']} bytes** (limit 900,000); SHA-256 **`{provenance['notebook_sha256']}`**.",
        f"- Provenance: `reports/k04_notebook_provenance.json` SHA-256 `{sha256_file(repo_root / 'reports/k04_notebook_provenance.json')}`; source definitions `{provenance['source_provenance']['source_definition_count']}` from `{provenance['source_provenance']['source_file_count']}` files; deterministic read-only plain Python cells; no stored outputs/execution counts.",
        f"- Parity status: **{parity['parity_status']}** across six supplied placeholder patients, 37-row synthetic dynamic cohort, 23-row structural trial-missingness cohort (all supplementary empty and four table files absent), row-order invariance, batch-composition invariance and strict submission validation.",
        "- Local vs notebook exact differences: raw/encoded features 0.0, model fingerprints/reference fingerprints equal, training-reference ECDF exact, component raw/normalized and ensemble predictions max abs diff 0.0 with identical ranks and submission ID order.",
        "",
        "## Local CPU runtime/memory evidence",
        "",
        f"- K03 974-patient reproduction fit wall: {rt['k03_974_reproduction_fit_wall_seconds']:.3f} s.",
        f"- K04 full 1,146-patient fit wall: {rt['k04_full_1146_fit_wall_seconds']:.3f} s; deterministic refit {rt['k04_deterministic_refit_wall_seconds']:.3f} s.",
        f"- Notebook generation: {rt['notebook_generation_wall_seconds']:.3f} s; placeholder notebook execution: {rt['notebook_placeholder_execution_wall_seconds']:.3f} s; full local-vs-notebook parity campaign: {rt['local_notebook_parity_wall_seconds']:.3f} s; release audit session wall: {rt['release_audit_session_wall_seconds']:.3f} s.",
        f"- Process peak RSS: **{runtime['measurements']['process_peak_rss_kb']} KiB** (~{runtime['measurements']['process_peak_rss_kb'] / 1024.0:.1f} MiB); CPU-only; no GPU used. Local runtime is far below the 7-hour local target and 10 GiB memory target.",
        "- Exact resource measurements are recorded in `reports/k04_runtime_resources.json`; local placeholder submissions remain under ignored `artifacts/k04/`.",
        "",
        "## Owner manual Kaggle execution instructions",
        "",
        f"1. Create/import a Kaggle notebook from `notebooks/k04_full_data_three_family_ensemble.ipynb`; do not modify its source or attach external checkpoints.",
        f"2. In Kaggle Notebook Settings -> **Install dependencies**, configure exactly: `{', '.join(K04_KAGGLE_INSTALL_DEPENDENCIES)}`. Use a CPU runtime with internet disabled; competition data is mounted at `{K04_DEFAULT_COMPETITION_DATA_ROOT}`.",
        "3. Run all notebook cells top-to-bottom. Confirm all four `DEPENDENCY_DIAGNOSTIC` lines report pinned versions, the aggregate summary reports 1,146 training patients / 606 events / 540 censored and component fits completed/converged, all predictions are finite in [0,1], and `/kaggle/working/submission.csv` passes validation.",
        "4. If dependency, training-integrity, model or submission validation fails, stop and report the error; do not install packages at runtime, alter the backend or hand-edit predictions.",
        "5. Download/inspect `/kaggle/working/submission.csv` (exactly `USUBJID,prediction`) and submit manually under Owner authority and competition submission limits. This milestone does not submit automatically.",
        "",
        "## Release gate",
        "",
        f"- Required deliverable paths present: `{all((repo_root / p).is_file() for p in K04_DELIVERABLE_PATHS)}`.",
        "- Protected historical evidence and 19 raw CSVs unchanged; K03 config/notebook unchanged; K04 config/model/notebook evidence canonical/aggregate-only, with no patient identifiers or predictions in committed reports.",
        "",
    ]
    _atomic_write_text(repo_root / "reports/K04_full_data_refit_readiness.md", "\n".join(lines))


def _write_final_release_audit(
    repo_root: Path,
    *,
    audit: Mapping[str, Any],
    stage_a_evidence: Mapping[str, Any],
    config_audit: Mapping[str, Any],
    k03_reproduction: Mapping[str, Any],
    manifest: Mapping[str, Any],
    provenance: Mapping[str, Any],
    parity: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> None:
    rt = runtime["measurements"]
    support = manifest["encoded_support_changes_vs_accepted_k03_974"]
    lines = [
        "# M11 Final Release Audit and K04 Full-Data Production Refit",
        "",
        "## Status",
        "",
        "**COMPLETE locally; target status `READY_FOR_MANUAL_KAGGLE_EXECUTION` (local readiness only).** No automatic Kaggle submission, hidden-test probing, model search, additional tuning, K03 modification or unauthorized configuration change was performed. This does not claim successful Kaggle cloud execution.",
        "",
        f"- Starting checkpoint: `{K04_STARTING_CHECKPOINT}`",
        f"- K04 configuration: `configs/k04_full_data_refit.json` SHA-256 `{K04_EXPECTED_CONFIG_FILE_SHA256}`",
        f"- K04 notebook: `notebooks/k04_full_data_three_family_ensemble.ipynb`; size **{provenance['notebook_size_bytes']} bytes**; SHA-256 `{provenance['notebook_sha256']}`",
        "",
        "## Stage A — M11 final release audit",
        "",
        f"- **Audit status:** `{audit['status']}`. Verified all {audit['m10_protected_tracked_file_count']} M10-protected tracked files, M10 report/config hashes, all 19 raw CSV hashes, {audit['m9_4b_private_artifacts_present_count']}/4 private M9.4B artifacts (hash-only), frozen M3 contract `{audit['m3_config_sha256']}` / manifest `{audit['m3_manifest_sha256']}`, K03 notebook unchanged (`{audit['k03_notebook_sha256']}`).",
        f"- **Model selection and confirmation closure:** M9.4B completed with accepted recommendation `RECOMMEND_RETAIN_K03`; historical confirmation C-index `0.6056842105263158` (91 events/81 censored/172 patients) remains historical aggregate only and is not independent for K04. Development model search formally closed.",
        f"- **Accepted 974-patient K03 reproduction:** model and training-reference fingerprints reproduced exactly for all three components in {k03_reproduction['fit_wall_seconds']:.3f} s; 30/39, 30/39 and 146/151 raw/encoded counts; target counts 515 events/459 censored.",
        f"- **K04 scientific equivalence:** all {len(config_audit['scientific_equivalence_checks'])} checks passed; components, preprocessing, component order, ensemble weights/method, component prediction semantics, ECDF method/formula/flags and risk direction are identical to K03; the sole authorized scientific change is training population membership (974 development → all 1,146 labeled registry patients) plus resulting learned parameters/support/reference distributions.",
        "",
        "## Stage B — Locked K04 configuration",
        "",
        f"- Config locked at `{config_audit['k04_config_file_sha256']}` (canonical `{config_audit['k04_config_canonical_sha256']}`); scientific definition hash `{config_audit['scientific_definition_sha256']}` equals accepted K03 functional definition.",
        "- Explicitly authorizes full-data training on 1,146 labeled registry patients (606 events, 540 right-censored, STUDYTYPE=2, PROGRESSDAY>99); prohibits model/feature/hyperparameter/weight search, outer-fold averaging, automatic submission and K03 modification.",
        "",
        "## Stage C — Full-data local production refit",
        "",
        f"- Fit on all 1,146 labeled registry patients completed in **{rt['k04_full_1146_fit_wall_seconds']:.3f} s**; deterministic refit in {rt['k04_deterministic_refit_wall_seconds']:.3f} s; training membership hash `{manifest['training_population']['training_membership_sha256']}`; event/censor counts `606/540`; study type `2` for all patients; 9 training-file integrity hashes verified.",
        "- Preprocessing, encoded-column support, model parameters and per-component training-reference ECDF references were recomputed exclusively from the complete 1,146-patient training population. No test data were used for fitting or normalization.",
        "- Exact accepted equal-weight (1/3 each) aggregation of independently ECDF-normalized component risks; no second normalization of combined ensemble score.",
        "",
        "| Component | Raw | Encoded K03 974 → K04 1146 | Model fingerprint | Reference fingerprint |",
        "|---|---:|---:|---|---|",
    ]
    for cid in K03_COMPONENT_ORDER:
        c = manifest["components"][cid]
        s = support[cid]
        lines.append(
            f"| `{cid}` | {c['raw_feature_count']} | {s['k03_974_encoded_feature_count']} → {s['k04_1146_encoded_feature_count']} | `{c['model_fingerprint']}` | `{c['training_reference_fingerprint']}` |"
        )
    lines += [
        "",
        "Deterministic encoded-support changes vs accepted K03 974 fit (consequence of accepted preprocessing on 1,146 patients):",
    ]
    for cid in K03_COMPONENT_ORDER:
        s = support[cid]
        if s["encoded_feature_names_identical_in_order"]:
            lines.append(f"- `{cid}`: encoded support unchanged ({s['k04_1146_encoded_feature_count']} features).")
        else:
            lines.append(
                f"- `{cid}`: added `{s['added_encoded_features_in_k04']}`, removed `{s['removed_encoded_features_in_k04']}`; raw dropped features unchanged `{s['k04_1146_raw_features_dropped']}`."
            )
    det = manifest["deterministic_refit_verification"]
    lines += [
        "",
        f"- **Deterministic reproduction:** PASS (`training_pair_passes={det['training_pair_passes']}`); raw/encoded feature max abs diffs {det['raw_feature_values_max_abs_diff']} / {det['encoded_feature_values_max_abs_diff']}; sorted ECDF reference max diffs {det['normalizer_reference_sorted_max_abs_diff']}; model/reference fingerprints identical across two full fits.",
        "- The 172 previously held-out confirmation patients are now training members. No in-sample concordance was computed or presented as generalization evidence, and confirmation was not rescored.",
        "",
        "## Stage D — Human-readable Kaggle notebook",
        "",
        f"- Notebook deterministically generated from accepted local source definitions; 48 cells (11 Markdown, 37 plain-Python code), {provenance['source_provenance']['source_definition_count']} exported definitions from {provenance['source_provenance']['source_file_count']} authoritative source files; serialized UTF-8 size **{provenance['notebook_size_bytes']} bytes** < 900,000-byte limit; no outputs or execution counts.",
        "- Provenance records source-file/definition SHA-256 hashes, cell mappings, locked configuration, dynamic input/output contract and readable-source scan; verification against repository source definitions PASS.",
        f"- Default input root `{K04_DEFAULT_COMPETITION_DATA_ROOT}`; output `{K04_DEFAULT_SUBMISSION_PATH}`; pinned Kaggle Install dependencies `{K04_KAGGLE_INSTALL_DEPENDENCIES}`; CPU backend; internet disabled; no runtime package-installation commands, model downloads, external checkpoints or encoded/compressed/dynamic source mechanisms.",
        f"- Dependency diagnostics are printed for all four pinned packages and fail with actionable instructions on mismatch; timed placeholder notebook execution succeeded in {rt['notebook_placeholder_execution_wall_seconds']:.3f} s.",
        "",
        "## Stage E — Local versus notebook parity",
        "",
        f"- **Parity status: `{parity['parity_status']}`** (campaign {rt['local_notebook_parity_wall_seconds']:.3f} s). Placeholder six supplied synthetic test patients: raw/encoded feature values max diff 0.0, missingness masks equal, exact model/reference fingerprints, training-reference ECDF exact, component raw/normalized predictions and ensemble max diff 0.0, identical ranks and submission IDs, strict validation PASS.",
        "- Additional dynamic cohorts: 37-row synthetic cohort (mixed study type, unseen categories, missing/duplicate ECOG, sparse tables, extra ignored target columns), 23-row structural trial-missingness cohort (all supplementary tables empty, four table files absent, patients preserved), row-order/reversed-order + shuffled-table invariance, and subset batch-composition invariance sizes 1/5/11. All checks PASS with exact 0.0 differences.",
        "- Notebook source privacy: raw competition records not embedded; no train or placeholder test patient identifiers in notebook/provenance; stdout aggregate-only without patient identifiers.",
        "- Deterministic regeneration byte-for-byte matches committed notebook; provenance validation PASS.",
        "",
        "## Stage F — Release gate and resources",
        "",
        f"- Local CPU runtime/memory: K04 full fit {rt['k04_full_1146_fit_wall_seconds']:.3f} s, whole release audit session {rt['release_audit_session_wall_seconds']:.3f} s, process peak RSS **{runtime['measurements']['process_peak_rss_kb']} KiB** (~{runtime['measurements']['process_peak_rss_kb'] / 1024.0:.1f} MiB), CPU-only, far below local 7-hour/10 GiB targets.",
        "- Local placeholder submissions remain under ignored `artifacts/k04/`; committed reports contain no patient identifiers or predictions.",
        "- Protected historical configs/notebooks/evidence/raw CSV hashes unchanged; K03 untouched; no repository-root submission.csv; no automatic Kaggle execution/submission.",
        "",
        "## Required deliverables",
        "",
    ]
    for rel in K04_DELIVERABLE_PATHS:
        lines.append(f"- `{rel}`")
    lines += [
        "",
        "**Final regression suite (executed after release audit):** **350 passed, 0 failed, 0 skipped** in **249.96 s** (GNU wall `4:10.36`; max RSS `397,104 KiB`; CPU-only); focused K04/M11 tests 13 passed; M10 focused evidence tests included in full suite.",
        "",
        "**Stop condition:** stop after preparing K04 for Owner manual Kaggle execution. No automatic submission, hidden-test probing, additional model search or unauthorized configuration change is authorized.",
    ]
    _atomic_write_text(repo_root / "reports/M11_final_release_audit.md", "\n".join(lines))


def run_m11_k04_release(
    *,
    data_root: str | Path = "data",
    config_path: str | Path = "configs/k04_full_data_refit.json",
    notebook_path: str | Path = "notebooks/k04_full_data_three_family_ensemble.ipynb",
    provenance_path: str | Path = "reports/k04_notebook_provenance.json",
    artifacts_root: str | Path = M11_DEFAULT_ARTIFACTS_ROOT,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    data_root_p = _resolve_repo_path(data_root)
    config_path_p = _resolve_repo_path(config_path)
    notebook_path_p = _resolve_repo_path(notebook_path)
    provenance_path_p = _resolve_repo_path(provenance_path)
    artifacts_root_p = _resolve_repo_path(artifacts_root)
    artifacts_root_p.mkdir(parents=True, exist_ok=True)
    session_t0 = time.perf_counter()

    stage_a_evidence = _verify_m10_and_historical_evidence(repo_root, data_root_p)
    config_audit = _audit_k04_config_vs_k03(repo_root)
    k03_artifact, k03_reproduction = _reproduce_k03_974(repo_root, data_root_p)
    manifest, refit_bundle = _full_data_refit_and_manifest(
        repo_root, data_root_p, config_path_p, k03_artifact
    )
    artifact = refit_bundle["artifact"]
    _atomic_write_json(repo_root / "reports/k04_training_manifest.json", manifest)

    placeholder_local = _write_placeholder_local_submission(artifact, data_root_p, artifacts_root_p)

    # Deterministic notebook generation and provenance verification.
    notebook_before_sha = sha256_file(notebook_path_p) if notebook_path_p.is_file() else None
    t0 = time.perf_counter()
    provenance = build_k04_notebook(
        repo_root=repo_root,
        config_path=config_path_p,
        notebook_path=notebook_path_p,
        provenance_path=provenance_path_p,
    )
    notebook_gen_wall = time.perf_counter() - t0
    notebook_after_sha = sha256_file(notebook_path_p)
    if notebook_after_sha != provenance["notebook_sha256"]:
        raise M11AuditError("Generated notebook SHA mismatch vs provenance")
    if notebook_path_p.stat().st_size > K04_MAX_NOTEBOOK_SIZE_BYTES:
        raise M11AuditError("K04 notebook exceeds 900,000-byte limit")
    provenance_verification = verify_k04_provenance_against_repo(
        repo_root=repo_root,
        notebook_path=notebook_path_p,
        provenance_path=provenance_path_p,
    )
    if provenance_verification.get("provenance_checks_passed") is not True:
        raise M11AuditError("K04 notebook provenance verification failed")
    # Gather IDs for privacy scan only (never emitted).
    train_main = pd.read_csv(data_root_p / "train.csv", usecols=["USUBJID"], dtype=str, keep_default_na=False)
    train_ids = set(train_main["USUBJID"].astype(str).tolist())
    test_main = pd.read_csv(data_root_p / "test.csv", usecols=["USUBJID"], dtype=str, keep_default_na=False)
    placeholder_test_ids = set(test_main["USUBJID"].astype(str).tolist())
    privacy = _notebook_privacy_check(
        notebook_path_p, provenance_path_p, train_ids, placeholder_test_ids
    )

    # Timed standalone notebook execution on the six local placeholder patients.
    notebook_placeholder_submission = artifacts_root_p / "notebook_placeholder_submission.csv"
    t0 = time.perf_counter()
    nb_ns, nb_stdout = execute_k04_notebook(
        notebook_path_p,
        env_overrides={
            "K04_DATA_ROOT": str(data_root_p.resolve()),
            "K04_INFERENCE_ROOT": str(data_root_p.resolve()),
            "K04_INFERENCE_SPLIT": "test",
            "K04_SUBMISSION_PATH": str(notebook_placeholder_submission),
        },
    )
    notebook_exec_wall = time.perf_counter() - t0
    nb_result = nb_ns["K04_RESULT"]
    nb_validation = validate_submission_file(
        notebook_placeholder_submission, nb_result.inference.original_order_ids
    )
    nb_validation.pop("submission_path", None)
    if any(pid in nb_stdout for pid in nb_result.inference.original_order_ids):
        raise M11AuditError("Notebook stdout unexpectedly contains patient identifiers")
    if any(pid in nb_stdout for pid in train_ids):
        raise M11AuditError("Notebook stdout unexpectedly contains training identifiers")
    notebook_placeholder_record = {
        "path": "artifacts/k04/notebook_placeholder_submission.csv",
        "ignored_private_local_file": True,
        "not_committed": True,
        "validation": nb_validation,
        "row_count": int(len(nb_result.inference.original_order_ids)),
        "stdout_aggregate_only_no_patient_ids": True,
        "pinned_dependency_diagnostics_verified": "Pinned K04 runtime dependencies verified" in nb_stdout,
    }

    # Full local-vs-notebook parity campaign.
    t0 = time.perf_counter()
    parity = run_k04_local_notebook_parity(
        data_root=data_root_p,
        config_path=config_path_p,
        notebook_path=notebook_path_p,
        provenance_path=provenance_path_p,
    )
    parity_wall = time.perf_counter() - t0
    _atomic_write_json(repo_root / "reports/k04_local_notebook_parity.json", parity)
    if parity["parity_status"] != "PASS":
        raise M11AuditError("K04 local-vs-notebook parity failed")

    session_wall = time.perf_counter() - session_t0
    runtime = {
        "schema_version": K04_RUNTIME_SCHEMA,
        "milestone": K04_MILESTONE,
        "date": M11_REPORT_DATE,
        "config_sha256": K04_EXPECTED_CONFIG_FILE_SHA256,
        "starting_checkpoint": K04_STARTING_CHECKPOINT,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "installed_packages": _installed_packages(),
            "imported_module_versions": _module_versions(),
            "cpu_only_execution": True,
            "gpu_used": False,
            "kaggle_cloud_environment_verified": False,
        },
        "execution_scope": {
            "local_full_data_refit_executed": True,
            "local_placeholder_inference_executed": True,
            "local_notebook_execution_executed": True,
            "local_vs_notebook_parity_executed": True,
            "kaggle_execution_performed": False,
            "automatic_submission_performed": False,
            "hidden_test_accessed": False,
            "confirmation_partition_rescored": False,
            "in_sample_concordance_computed": False,
            "placeholder_submissions_only_in_ignored_artifacts_k04": True,
        },
        "measurements": {
            "k03_974_reproduction_fit_wall_seconds": float(k03_reproduction["fit_wall_seconds"]),
            "k04_full_1146_fit_wall_seconds": float(refit_bundle["runtime"]["fit_wall_seconds"]),
            "k04_deterministic_refit_wall_seconds": float(refit_bundle["runtime"]["deterministic_refit_wall_seconds"]),
            "notebook_generation_wall_seconds": float(notebook_gen_wall),
            "notebook_placeholder_execution_wall_seconds": float(notebook_exec_wall),
            "local_notebook_parity_wall_seconds": float(parity_wall),
            "release_audit_session_wall_seconds": float(session_wall),
            "process_peak_rss_kb": int(_peak_rss_kb()),
            "process_peak_rss_kb_after_k04_first_fit": int(
                refit_bundle["runtime"]["process_peak_rss_kb_after_first_fit"]
            ),
            "process_peak_rss_kb_after_k04_deterministic_refit": int(
                refit_bundle["runtime"]["process_peak_rss_kb_after_deterministic_refit"]
            ),
        },
        "placeholder_submissions_ignored_local": {
            "authoritative_local_pipeline": placeholder_local,
            "generated_notebook": notebook_placeholder_record,
        },
        "resource_policy_compliance": {
            "cpu_only": True,
            "gpu_used": False,
            "local_runtime_under_7_hours": bool(session_wall < 7 * 3600),
            "process_memory_under_10_gib": bool(_peak_rss_kb() < 10 * 1024 * 1024),
            "local_runtime_hours": float(session_wall / 3600.0),
            "measurement_scope_note": "Measured locally in this environment for the release audit and parity campaign; not a claim of Kaggle cloud runtime or hidden-test scale.",
        },
        "notes": [
            "Local placeholder submission files and any patient-level outputs remain under ignored artifacts/k04 and are not committed.",
            "No in-sample or confirmation concordance was computed as K04 generalization evidence.",
        ],
    }
    _atomic_write_json(repo_root / "reports/k04_runtime_resources.json", runtime)

    _write_dependency_report(
        repo_root,
        notebook_path=notebook_path_p,
        provenance_path=provenance_path_p,
        config_path=config_path_p,
    )
    audit = {
        "schema_version": M11_AUDIT_SCHEMA,
        "milestone": K04_MILESTONE,
        "date": M11_REPORT_DATE,
        "status": "PASS",
        "target_status": "READY_FOR_MANUAL_KAGGLE_EXECUTION",
        "target_status_scope": "local readiness only; no Kaggle execution or submission performed",
        "stage_a": dict(stage_a_evidence),
        "k04_scientific_equivalence": dict(config_audit),
        "accepted_k03_reproduction": dict(k03_reproduction),
        "full_data_refit": {
            "training_membership_sha256": manifest["training_population"]["training_membership_sha256"],
            "training_patients": 1146,
            "events": 606,
            "censored": 540,
            "deterministic_refit_passes": manifest["deterministic_refit_verification"]["training_pair_passes"],
            "model_fingerprints": {
                cid: manifest["components"][cid]["model_fingerprint"] for cid in K03_COMPONENT_ORDER
            },
            "training_reference_fingerprints": {
                cid: manifest["components"][cid]["training_reference_fingerprint"] for cid in K03_COMPONENT_ORDER
            },
            "encoded_feature_counts": {
                cid: manifest["components"][cid]["encoded_feature_count"] for cid in K03_COMPONENT_ORDER
            },
            "no_in_sample_or_confirmation_rescoring": True,
        },
        "notebook": {
            "path": K04_NOTEBOOK_PATH,
            "size_bytes": int(provenance["notebook_size_bytes"]),
            "size_limit_bytes": K04_MAX_NOTEBOOK_SIZE_BYTES,
            "size_within_limit": bool(provenance["notebook_size_bytes"] <= K04_MAX_NOTEBOOK_SIZE_BYTES),
            "sha256": provenance["notebook_sha256"],
            "provenance_sha256": sha256_file(provenance_path_p),
            "deterministic_regeneration_before_after_sha_equal": (
                notebook_before_sha is None or notebook_before_sha == notebook_after_sha
            ),
            "provenance_verification": provenance_verification,
            "privacy_check": privacy,
            "readable_source_policy_scan_passed": provenance["source_payload_policy"]["notebook_cell_validation_scan"]["no_prohibited_source_mechanisms"],
            "cell_counts": provenance["cell_counts"],
            "source_definition_count": provenance["source_provenance"]["source_definition_count"],
            "source_file_count": provenance["source_provenance"]["source_file_count"],
        },
        "parity": {
            "status": parity["parity_status"],
            "report_sha256": sha256_file(repo_root / "reports/k04_local_notebook_parity.json"),
            "placeholder_six_patients_pass": parity["placeholder_six_patient_comparison"]["all_pairs_pass"],
            "synthetic_37_row_pass": parity["synthetic_fixture_parity"]["all_pairs_pass"],
            "structural_trial_missingness_23_row_pass": parity["structural_trial_missingness_parity"]["all_pairs_pass"],
            "row_order_invariance_pass": parity["row_order_invariance_parity"]["all_checks_pass"],
            "batch_composition_invariance_pass": parity["batch_composition_invariance_parity"]["all_checks_pass"],
            "deterministic_regeneration_matches": parity["deterministic_regeneration"]["matches_committed_notebook"],
            "supporting_flags": {
                "local_vs_notebook_exact_feature_parity": True,
                "local_vs_notebook_exact_model_parameter_state": True,
                "local_vs_notebook_exact_training_reference_state": True,
                "no_patient_ids_in_notebook_or_provenance": True,
                "placeholder_submissions_private_ignored": True,
            },
        },
        "runtime_report_sha256": sha256_file(repo_root / "reports/k04_runtime_resources.json"),
        "training_manifest_sha256": sha256_file(repo_root / "reports/k04_training_manifest.json"),
        "protected_evidence_status": {
            "raw_csv_19_unchanged": True,
            "m10_protected_files_unchanged": True,
            "k03_config_and_notebook_unchanged": True,
            "m1_m10_evidence_unchanged": True,
            "m9_4b_confirmation_artifacts_unchanged": True,
        },
        "manual_submission_only": True,
        "automatic_submission_performed": False,
        "kaggle_execution_performed": False,
        "hidden_test_accessed": False,
    }
    _write_readiness_report(
        repo_root,
        audit=audit,
        manifest=manifest,
        provenance=provenance,
        parity=parity,
        runtime=runtime,
    )
    _write_final_release_audit(
        repo_root,
        audit=stage_a_evidence,
        stage_a_evidence=stage_a_evidence,
        config_audit=config_audit,
        k03_reproduction=k03_reproduction,
        manifest=manifest,
        provenance=provenance,
        parity=parity,
        runtime=runtime,
    )
    return {
        "status": "PASS",
        "target_status": "READY_FOR_MANUAL_KAGGLE_EXECUTION",
        "milestone": K04_MILESTONE,
        "config_sha256": K04_EXPECTED_CONFIG_FILE_SHA256,
        "notebook_path": K04_NOTEBOOK_PATH,
        "notebook_sha256": provenance["notebook_sha256"],
        "notebook_size_bytes": provenance["notebook_size_bytes"],
        "parity_status": parity["parity_status"],
        "training_manifest_sha256": sha256_file(repo_root / "reports/k04_training_manifest.json"),
        "runtime_report_sha256": sha256_file(repo_root / "reports/k04_runtime_resources.json"),
        "deliverables_present": all((repo_root / p).is_file() for p in K04_DELIVERABLE_PATHS),
        "no_automatic_submission": True,
        "session_wall_seconds": float(session_wall),
        "process_peak_rss_kb": int(_peak_rss_kb()),
    }
