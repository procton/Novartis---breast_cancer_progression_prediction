"""K04.1a registry-based Kaggle-native runtime compatibility pipeline.

Preserves the accepted K04 scientific training/inference pipeline and the
K04.1 native-runtime compatibility reference. Native runtimes are discovered
from installed distribution metadata, imported module versions, required native
API checks and CPU backend probes, then matched against the locked versioned
registry of independently validated profiles. No runtime package installation,
native library modification or backend substitution is permitted.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_ORDER,
    K03PipelineError,
    sha256_bytes,
    sha256_file,
    validate_sample_submission_alignment,
    validate_submission_file,
    write_submission_csv,
)
from novartis_pfs.deployment.k04_pipeline import (
    K04_ACCEPTED_K03_CONFIG_SHA256,
    K04_ACCEPTED_M7_CONFIG_SHA256,
    K04_CANDIDATE_ID,
    K04_ENSEMBLE_ID,
    K04_SCIENTIFIC_DEFINITION_SHA256,
    K04_TRAINING_CENSORED,
    K04_TRAINING_EVENTS,
    K04_TRAINING_FILE_SHA256,
    K04_TRAINING_MEMBERSHIP_SHA256,
    K04_TRAINING_TOTAL_PATIENTS,
    K04InferenceResult,
    K04PipelineError,
    K04RunResult,
    K04TrainingArtifact,
    aggregate_k04_run_summary,
    fit_k04_full_data_model,
    k04_scientific_definition_sha256,
    load_k04_config,
    predict_k04_inference,
)

K04_1A_CONFIG_SCHEMA = "k04-1a-native-runtime-registry-config-v1"
K04_1A_PIPELINE_VERSION = "k04-1a-native-runtime-registry-pipeline-v1"
K04_1A_MILESTONE = "K04.1a"
K04_1A_STARTING_CHECKPOINT = "12daa9893324a8acb9f55a1e794690384c8173ab"
K04_1A_RUNTIME_PROFILE_REGISTRY_PATH = "configs/kaggle_native_runtime_profile_registry.json"
K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256 = "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049"
K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256 = "c2286280e5193200c826cc47aa3c516c5e54ce43e4557568ac98861285da49eb"
K04_1A_NATIVE_POLICY_ID = "kaggle_native_runtime_first"
K04_1A_NOTEBOOK_PATH = "notebooks/k04_1a_native_runtime_ensemble.ipynb"
K04_1A_DEFAULT_COMPETITION_DATA_ROOT = "/kaggle/input/competitions/novartis-breastcancer"
K04_1A_DEFAULT_SUBMISSION_PATH = "/kaggle/working/submission.csv"
K04_1A_MAX_NOTEBOOK_SIZE_BYTES = 900000
K04_1A_KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = ()
K04_1A_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = ("numpy", "pandas", "scipy", "xgboost")
K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS: tuple[str, ...] = (
    "numpy.char",
    "scipy.linalg.cholesky",
    "scipy.optimize.minimize",
    "scipy.special.expit",
    "xgboost.DMatrix",
    "xgboost.train",
    "xgboost survival:cox",
    "xgboost survival:aft",
)
K04_1A_SCIENTIFIC_DEFINITION_SHA256 = K04_SCIENTIFIC_DEFINITION_SHA256
K04_1A_PYTHON_REQUIREMENT = ">=3.13,<3.14"
K04_1A_PYTHON_MINOR_SERIES = "3.13"
K04_1A_XGBOOST_DISTRIBUTION_NAMES = ("xgboost", "xgboost-cpu")
K04_1A_CROSS_TOLERANCE_SPEARMAN_MIN = 0.999
K04_1A_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE = 0.002
K04_1A_LOCAL_COMPATIBILITY_ENV_PATH = (
    "experiments/local/k04_1a/venv_kaggle_native_341/bin/python"
)
K04_1A_RUNTIME_FAILURE_ACTION = (
    "Stop immediately, leave Kaggle Install dependencies completely empty, do not "
    "install, replace, upgrade or downgrade any native package, use only an "
    "independently validated native runtime profile, and request Architect review."
)

K04_1A_ORIGINAL_K04_CONFIG_PATH = "configs/k04_full_data_refit.json"
K04_1A_ORIGINAL_K04_CONFIG_SHA256 = "02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448"
K04_1A_ORIGINAL_K04_CONFIG_CANONICAL_SHA256 = "5faaf7c2a6d162bc2d04826b91b1832bf966a79fc6eed81a3029dfca683af94c"
K04_1A_ORIGINAL_K04_NOTEBOOK_PATH = "notebooks/k04_full_data_three_family_ensemble.ipynb"
K04_1A_ORIGINAL_K04_NOTEBOOK_SHA256 = "b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3"
K04_1A_ORIGINAL_K04_PROVENANCE_SHA256 = "20e8b6bec1f75984fb2e11118db6dca0f68d1668ac6bd2bbb3745af350ed3f01"
K04_1A_ORIGINAL_K04_PARITY_SHA256 = "87a3fa5098322eb39ce616b593605c4206a3fd3d69ff07b73497033f27c654f1"
K04_1A_ORIGINAL_K04_TRAINING_MANIFEST_SHA256 = "6a7ce7c21e7a3c79dceb7acc291930cdf02fd13a717cfe7f12706d17ff567b73"
K04_1A_ORIGINAL_K04_RUNTIME_LOCAL_VERSIONS = {
    "python": "3.13.7",
    "numpy": "2.5.5",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "xgboost_distribution": "xgboost-cpu==3.5.0",
    "xgboost_module": "3.5.0",
}
K04_1A_ACCEPTED_K04_1_CONFIG_PATH = "configs/k04_1_kaggle_native_runtime.json"
K04_1A_ACCEPTED_K04_1_CONFIG_SHA256 = "7ed0aa148164a4c4aa551fb8b7824bb9f95160191d43dadd41679c56bfc829fb"
K04_1A_ACCEPTED_K04_1_NOTEBOOK_PATH = "notebooks/k04_1_native_runtime_ensemble.ipynb"
K04_1A_ACCEPTED_K04_1_NOTEBOOK_SHA256 = "71dbc9a9f01673cda3c93533a38af7e126577d04b61ea4b827b292a365bff81d"
K04_1A_ACCEPTED_K04_1_PROVENANCE_SHA256 = "7167273735ad983b970f0a6f75e7751bd2090773ea29297bbd72c8964c140911"
K04_1A_ACCEPTED_K04_1_PROFILE_SHA256 = "2ff2e1b14545bd67a9de6c5c6aad1196fcdfcefbb7b46db2fd7f98abc5d4b05a"
K04_1A_ACCEPTED_K04_1_CROSS_PARITY_SHA256 = "848169e555baf133a545cdc981079e42443b8ee8db81af7b95ee99263f303a21"
K04_1A_ACCEPTED_K04_1_LOCAL_PARITY_SHA256 = "7518747c3923356f9ce564e116e4fdf51c4eecafd99762e7a75f2e51d7246fec"
K04_1A_ACCEPTED_K04_1_RUNTIME_RESOURCES_SHA256 = "776ea4ab295312d816c76ed17aa42c154e9f2fe7e2c0ad4c0ef5cb1920960af6"
K04_1A_ACCEPTED_K04_1_COMPATIBILITY_REPORT_SHA256 = "56c5daadec629b6da1d8a6025d44fa11d9de59549cc302d2262595afd194495a"

K04_1A_EXPECTED_COMPATIBILITY_REPORTS = (
    "reports/K04_1a_kaggle_native_runtime_registry_compatibility.md",
    "reports/k04_1a_native_runtime_profile.json",
    "reports/k04_1a_cross_environment_parity.json",
    "reports/k04_1a_local_notebook_parity.json",
    "reports/k04_1a_notebook_provenance.json",
    "reports/k04_1a_runtime_resources.json",
)


class K04_1APipelineError(K04PipelineError):
    """K04.1a registry configuration, runtime or inference contract failure."""


class K04_1ARuntimeCompatibilityError(K04_1APipelineError):
    """Actual environment does not match any independently validated native profile."""


def _compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate_runtime_profile_registry(registry: Mapping[str, Any] | Any) -> None:
    if not isinstance(registry, Mapping):
        raise K04_1APipelineError("K04.1a runtime profile registry must be an object")
    canonical_sha = sha256_bytes(_compact_canonical_json(registry).encode("utf-8"))
    if canonical_sha != K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256:
        raise K04_1APipelineError(
            "K04.1a runtime profile registry differs from the locked independently validated registry"
        )
    if registry.get("schema_version") != "kaggle-native-runtime-profile-registry-v1":
        raise K04_1APipelineError("K04.1a runtime profile registry schema mismatch")
    if registry.get("registry_version") != "1":
        raise K04_1APipelineError("K04.1a runtime profile registry version mismatch")
    if registry.get("native_runtime_policy") != K04_1A_NATIVE_POLICY_ID:
        raise K04_1APipelineError("K04.1a runtime profile registry policy mismatch")
    profiles = registry.get("profiles")
    if not isinstance(profiles, list) or len(profiles) != 2:
        raise K04_1APipelineError("K04.1a runtime profile registry must contain exactly two profiles")
    profile_ids = [p.get("profile_id") for p in profiles if isinstance(p, Mapping)]
    if profile_ids != [
        "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1",
        "kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1",
    ]:
        raise K04_1APipelineError("K04.1a runtime profile registry profile ids mismatch")
    for profile in profiles:
        if profile.get("status") != "independently_validated":
            raise K04_1APipelineError("Unvalidated runtime profile rejected")
        if profile.get("python_requirement") != K04_1A_PYTHON_REQUIREMENT:
            raise K04_1APipelineError("Runtime profile Python requirement mismatch")
        if profile.get("kaggle_install_dependencies") not in (None, []):
            raise K04_1APipelineError("Runtime profile Kaggle Install dependencies must be empty")
        if list(profile.get("xgboost_accepted_distribution_names", [])) != list(
            K04_1A_XGBOOST_DISTRIBUTION_NAMES
        ):
            raise K04_1APipelineError("Runtime profile XGBoost distribution contract mismatch")


def _validate_runtime_profile_registry_contract(registry: Mapping[str, Any]) -> None:
    _validate_runtime_profile_registry(registry)
    if tuple(registry.get("required_runtime_modules", ())) != K04_1A_REQUIRED_RUNTIME_MODULES:
        raise K04_1APipelineError("K04.1a registry required runtime modules mismatch")
    if tuple(registry.get("required_native_import_checks", ())) != K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS:
        raise K04_1APipelineError("K04.1a registry required native API checks mismatch")
    rules = registry.get("governance_rules", {})
    for key in (
        "only_independently_validated_profiles_accepted",
        "automatic_profile_identification_required",
        "match_installed_distribution_metadata_and_imported_module_versions",
        "required_import_api_checks_must_pass",
        "unknown_profile_fails_with_actionable_diagnostics",
        "no_unrestricted_package_version_ranges",
        "no_silent_fallback",
        "no_backend_substitution",
        "no_runtime_package_install_commands",
        "kaggle_install_dependencies_must_remain_empty",
        "no_modification_of_kaggle_base_libraries",
        "unsupported_profile_escalates_to_architect",
    ):
        if rules.get(key) is not True:
            raise K04_1APipelineError(f"K04.1a registry governance rule missing: {key}")


def _accepted_references_expected_contract() -> dict[str, Any]:
    return {
        "accepted_k04_reference": {
            "original_k04_config_path": K04_1A_ORIGINAL_K04_CONFIG_PATH,
            "original_k04_config_file_sha256": K04_1A_ORIGINAL_K04_CONFIG_SHA256,
            "original_k04_config_canonical_sha256": K04_1A_ORIGINAL_K04_CONFIG_CANONICAL_SHA256,
            "original_k04_notebook_path": K04_1A_ORIGINAL_K04_NOTEBOOK_PATH,
            "original_k04_notebook_sha256": K04_1A_ORIGINAL_K04_NOTEBOOK_SHA256,
            "original_k04_provenance_sha256": K04_1A_ORIGINAL_K04_PROVENANCE_SHA256,
            "original_k04_parity_report_sha256": K04_1A_ORIGINAL_K04_PARITY_SHA256,
            "original_k04_training_manifest_sha256": K04_1A_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
            "original_k04_scientific_definition_sha256": K04_SCIENTIFIC_DEFINITION_SHA256,
            "accepted_k03_config_sha256": K04_ACCEPTED_K03_CONFIG_SHA256,
            "accepted_m7_config_sha256": K04_ACCEPTED_M7_CONFIG_SHA256,
            "preserve_original_k04_byte_for_byte": True,
        },
        "accepted_k04_1_reference": {
            "config_path": K04_1A_ACCEPTED_K04_1_CONFIG_PATH,
            "config_sha256": K04_1A_ACCEPTED_K04_1_CONFIG_SHA256,
            "notebook_path": K04_1A_ACCEPTED_K04_1_NOTEBOOK_PATH,
            "notebook_sha256": K04_1A_ACCEPTED_K04_1_NOTEBOOK_SHA256,
            "provenance_sha256": K04_1A_ACCEPTED_K04_1_PROVENANCE_SHA256,
            "profile_report_sha256": K04_1A_ACCEPTED_K04_1_PROFILE_SHA256,
            "cross_environment_parity_sha256": K04_1A_ACCEPTED_K04_1_CROSS_PARITY_SHA256,
            "local_notebook_parity_sha256": K04_1A_ACCEPTED_K04_1_LOCAL_PARITY_SHA256,
            "runtime_resources_sha256": K04_1A_ACCEPTED_K04_1_RUNTIME_RESOURCES_SHA256,
            "compatibility_report_sha256": K04_1A_ACCEPTED_K04_1_COMPATIBILITY_REPORT_SHA256,
            "preserve_byte_for_byte": True,
        },
    }


def load_k04_1a_config(
    config_or_path: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Load the K04.1a registry-based native-runtime compatibility configuration."""

    config_file: Path | None = None
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_bytes(_compact_canonical_json(config).encode("utf-8"))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K04_1APipelineError(f"K04.1a configuration not found: {path}")
        config_file = path
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise K04_1APipelineError("K04.1a configuration is not valid UTF-8 JSON") from exc
    if config.get("schema_version") != K04_1A_CONFIG_SCHEMA:
        raise K04_1APipelineError("K04.1a configuration schema_version mismatch")
    if config.get("milestone") != K04_1A_MILESTONE:
        raise K04_1APipelineError("K04.1a configuration milestone mismatch")
    if config.get("starting_checkpoint") != K04_1A_STARTING_CHECKPOINT:
        raise K04_1APipelineError("K04.1a configuration starting_checkpoint mismatch")
    if config.get("candidate_id") != K04_CANDIDATE_ID or config.get("ensemble_id") != K04_ENSEMBLE_ID:
        raise K04_1APipelineError("K04.1a candidate/ensemble identity mismatch")
    if config.get("scientific_definition_sha256") != K04_SCIENTIFIC_DEFINITION_SHA256:
        raise K04_1APipelineError("K04.1a scientific definition hash mismatch")
    for key in (
        "authorization",
        "accepted_references",
        "runtime_profile_registry_path",
        "runtime_profile_registry_file_sha256",
        "runtime_profile_registry_canonical_sha256",
        "runtime_profile_registry",
        "k04_scientific_config",
        "native_runtime_first_policy",
        "deployment",
        "expected_compatibility_reports",
    ):
        if key not in config:
            raise K04_1APipelineError(f"K04.1a configuration missing key: {key}")

    auth = config["authorization"]
    for key in (
        "environment_compatibility_and_governance_only",
        "scientific_architecture_preserved_unchanged",
        "runtime_profile_registry_alignment_only",
        "no_new_model_research",
        "no_optimization",
        "no_kaggle_submission",
        "no_kaggle_execution_by_executor",
        "no_confirmation_reaccess_or_rescoring",
        "no_modification_of_original_k04_config_or_notebook",
        "no_modification_of_k04_1_config_or_notebook_or_evidence",
        "no_modification_of_native_base_libraries",
        "no_runtime_package_installation",
        "modify_kaggle_install_dependencies_never",
    ):
        if auth.get(key) is not True:
            raise K04_1APipelineError(f"K04.1a authorization guard must be true: {key}")
    if auth.get("automatic_submission_authorized") is not False:
        raise K04_1APipelineError("K04.1a automatic submission is not authorized")
    if not str(auth.get("owner_authorization_reference", "")).strip():
        raise K04_1APipelineError("K04.1a Owner authorization reference missing")

    if dict(config["accepted_references"]) != _accepted_references_expected_contract():
        raise K04_1APipelineError("K04.1a accepted references contract mismatch")

    registry = config["runtime_profile_registry"]
    _validate_runtime_profile_registry_contract(registry)
    registry_canonical_sha = sha256_bytes(_compact_canonical_json(registry).encode("utf-8"))
    if registry_canonical_sha != K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256:
        raise K04_1APipelineError("K04.1a embedded runtime profile registry canonical hash mismatch")
    if config["runtime_profile_registry_canonical_sha256"] != registry_canonical_sha:
        raise K04_1APipelineError("K04.1a configuration runtime registry canonical hash mismatch")
    if config["runtime_profile_registry_path"] != K04_1A_RUNTIME_PROFILE_REGISTRY_PATH:
        raise K04_1APipelineError("K04.1a runtime profile registry path mismatch")
    if config["runtime_profile_registry_file_sha256"] != K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256:
        raise K04_1APipelineError("K04.1a runtime profile registry file hash mismatch")
    if config_file is not None:
        root = config_file.resolve().parent.parent
        registry_file = root / K04_1A_RUNTIME_PROFILE_REGISTRY_PATH
        if not registry_file.is_file():
            raise K04_1APipelineError("K04.1a versioned runtime profile registry file missing")
        if sha256_file(registry_file) != K04_1A_RUNTIME_PROFILE_REGISTRY_FILE_SHA256:
            raise K04_1APipelineError("K04.1a versioned runtime profile registry file altered")
        loaded_registry = json.loads(registry_file.read_text(encoding="utf-8"))
        if loaded_registry != registry:
            raise K04_1APipelineError("K04.1a embedded registry differs from versioned registry file")

    nested = config["k04_scientific_config"]
    if not isinstance(nested, Mapping):
        raise K04_1APipelineError("K04.1a embedded K04 scientific config must be an object")
    nested_canonical_sha = sha256_bytes(_compact_canonical_json(nested).encode("utf-8"))
    if nested_canonical_sha != K04_1A_ORIGINAL_K04_CONFIG_CANONICAL_SHA256:
        raise K04_1APipelineError("K04.1a embedded K04 scientific config differs from accepted canonical K04 config")
    try:
        loaded_nested, _nested_sha = load_k04_config(nested)
    except K03PipelineError as exc:
        raise K04_1APipelineError(f"K04.1a embedded scientific config invalid: {exc}") from exc
    if loaded_nested.get("schema_version") != "k04-full-data-refit-config-v1":
        raise K04_1APipelineError("K04.1a embedded scientific config schema mismatch")
    if k04_scientific_definition_sha256(loaded_nested) != K04_SCIENTIFIC_DEFINITION_SHA256:
        raise K04_1APipelineError("K04.1a embedded K04 scientific definition hash mismatch")
    tp = loaded_nested["training_population"]
    if (
        int(tp["total_labeled_patients"]) != K04_TRAINING_TOTAL_PATIENTS
        or int(tp["observed_events"]) != K04_TRAINING_EVENTS
        or int(tp["right_censored_observations"]) != K04_TRAINING_CENSORED
        or tp["training_membership_sha256"] != K04_TRAINING_MEMBERSHIP_SHA256
        or dict(tp["training_data_integrity_sha256"]) != K04_TRAINING_FILE_SHA256
    ):
        raise K04_1APipelineError("K04.1a embedded full-data training population contract mismatch")

    policy = config["native_runtime_first_policy"]
    for key in (
        "prefer_and_preserve_kaggle_preinstalled_native_libraries",
        "observed_native_runtime_is_target_deployment_environment",
        "adapt_isolated_local_compatibility_environment_to_kaggle_not_kaggle_to_local",
        "keep_kaggle_install_dependencies_empty_when_native_satisfies_functionality",
        "add_only_strictly_necessary_missing_dependencies",
        "verify_additional_dependencies_do_not_replace_or_override_native_base_libraries",
        "never_replace_or_reinstall_native_base_libraries_without_owner_authorization",
        "never_use_runtime_package_install_commands",
        "never_use_custom_package_overlays_or_local_equivalence_bundles",
        "never_silently_substitute_dependencies_models_or_backends",
        "use_kaggle_gpu_when_meaningful_computational_benefit_and_verified_compatible",
        "registry_based_native_runtime_compatibility",
        "discover_actual_native_runtime",
        "match_independently_validated_profiles",
        "validate_required_imports_and_apis",
        "unsupported_profiles_escalate_to_architect",
        "never_modify_kaggle_base_libraries_to_force_compatibility",
    ):
        if policy.get(key) is not True:
            raise K04_1APipelineError(f"K04.1a native-runtime governance rule missing: {key}")
    if policy.get("supersedes_earlier_instructions_requiring_kaggle_replicate_local_versions") is not True:
        raise K04_1APipelineError("K04.1a policy supersession rule missing")

    deployment = config["deployment"]
    if (
        deployment.get("notebook_path") != K04_1A_NOTEBOOK_PATH
        or deployment.get("default_kaggle_competition_data_root") != K04_1A_DEFAULT_COMPETITION_DATA_ROOT
        or deployment.get("submission_path") != K04_1A_DEFAULT_SUBMISSION_PATH
        or int(deployment.get("max_notebook_size_bytes", -1)) != K04_1A_MAX_NOTEBOOK_SIZE_BYTES
        or list(deployment.get("kaggle_install_dependencies", ["bad"])) != []
        or list(deployment.get("required_runtime_modules", [])) != list(K04_1A_REQUIRED_RUNTIME_MODULES)
        or list(deployment.get("submission_columns", [])) != ["USUBJID", "prediction"]
        or deployment.get("xgboost_accelerator") != "CPU"
        or deployment.get("local_compatibility_environment_path") != K04_1A_LOCAL_COMPATIBILITY_ENV_PATH
        or list(deployment.get("env_overrides", []))
        != ["K04_1A_DATA_ROOT", "K04_1A_INFERENCE_ROOT", "K04_1A_INFERENCE_SPLIT", "K04_1A_SUBMISSION_PATH"]
    ):
        raise K04_1APipelineError("K04.1a deployment contract mismatch")
    for flag in (
        "readable_plain_python_cells",
        "runtime_dependency_diagnostics_required",
        "native_runtime_must_be_verified_before_training",
        "install_dependencies_section_must_be_empty",
        "internet_disabled_required",
        "no_external_checkpoints",
        "no_embedded_patient_records",
        "dynamic_test_cohort_required",
        "sample_submission_alignment_required",
        "strict_submission_validation_required",
        "local_compatibility_environment_ignored_not_committed",
    ):
        if deployment.get(flag) is not True:
            raise K04_1APipelineError(f"K04.1a deployment guard must be true: {flag}")
    for flag in (
        "runtime_install_commands_allowed",
        "runtime_dependency_bundles_allowed",
        "network_calls_allowed",
        "gpu_required",
        "automatic_submission_allowed",
        "hidden_test_rows_or_ids_hardcoded",
        "original_k04_can_be_modified",
    ):
        if deployment.get(flag) is not False:
            raise K04_1APipelineError(f"K04.1a deployment guard must be false: {flag}")
    if tuple(config["expected_compatibility_reports"]) != K04_1A_EXPECTED_COMPATIBILITY_REPORTS:
        raise K04_1APipelineError("K04.1a expected compatibility report list mismatch")
    return config, config_sha


def inspect_native_environment() -> dict[str, Any]:
    """Discover actual native Python/distribution/module metadata without modification."""

    loaded_modules: dict[str, Any] = {}
    for name in K04_1A_REQUIRED_RUNTIME_MODULES:
        try:
            loaded_modules[name] = importlib.import_module(name)
        except Exception as exc:
            raise K04_1ARuntimeCompatibilityError(
                f"Required native module {name} could not be imported: {type(exc).__name__}: {exc}. "
                + K04_1A_RUNTIME_FAILURE_ACTION
            ) from exc

    distributions: dict[str, str] = {}
    distribution_available: dict[str, bool] = {}
    for name in ("numpy", "pandas", "scipy", "xgboost", "xgboost-cpu"):
        try:
            distributions[name] = str(importlib.metadata.version(name))
            distribution_available[name] = True
        except importlib.metadata.PackageNotFoundError:
            distribution_available[name] = False
    xgb_candidates = [
        name for name in K04_1A_XGBOOST_DISTRIBUTION_NAMES if distribution_available.get(name) is True
    ]
    return {
        "python_version": platform.python_version(),
        "python_version_info": list(sys.version_info[:3]),
        "python_minor_series": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_executable": sys.executable,
        "distribution_available": distribution_available,
        "distribution_versions": distributions,
        "imported_module_versions": {
            "numpy": str(loaded_modules["numpy"].__version__),
            "pandas": str(loaded_modules["pandas"].__version__),
            "scipy": str(loaded_modules["scipy"].__version__),
            "xgboost": str(loaded_modules["xgboost"].__version__),
        },
        "module_paths": {
            "numpy": str(Path(loaded_modules["numpy"].__file__).resolve()),
            "pandas": str(Path(loaded_modules["pandas"].__file__).resolve()),
            "scipy": str(Path(loaded_modules["scipy"].__file__).resolve()),
            "xgboost": str(Path(loaded_modules["xgboost"].__file__).resolve()),
        },
        "xgboost_distribution_candidates_checked": list(K04_1A_XGBOOST_DISTRIBUTION_NAMES),
        "xgboost_distribution_candidates_present": xgb_candidates,
        "xgboost_distribution_name": xgb_candidates[0] if len(xgb_candidates) == 1 else None,
        "xgboost_distribution_version": (
            distributions.get(xgb_candidates[0]) if len(xgb_candidates) == 1 else None
        ),
        "kaggle_install_dependencies_required": [],
    }


def _native_api_probe() -> dict[str, Any]:
    """Exercise required native imports, SciPy APIs and XGBoost CPU survival models."""

    import numpy as np
    import numpy.char as np_char
    import scipy.linalg as scipy_linalg
    import scipy.optimize as scipy_optimize
    import scipy.special as scipy_special
    import xgboost as xgb

    if not all(hasattr(xgb, name) for name in ("DMatrix", "train")):
        raise K04_1ARuntimeCompatibilityError(
            "xgboost module lacks required xgb.DMatrix/xgb.train APIs; "
            + K04_1A_RUNTIME_FAILURE_ACTION
        )
    api_checks: dict[str, dict[str, Any]] = {}

    char_values = np.asarray(np_char.str_len(np.asarray(["abc", "de"])), dtype=int)
    api_checks["numpy.char"] = {
        "available": callable(getattr(np_char, "str_len", None)),
        "module_path": str(Path(np_char.__file__).resolve()),
        "values": [int(v) for v in char_values.reshape(-1)],
        "passes": bool(np.array_equal(char_values, np.asarray([3, 2], dtype=int))),
    }

    covariance_matrix = np.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=float)
    cholesky_factor = np.asarray(scipy_linalg.cholesky(covariance_matrix, lower=True), dtype=float)
    cholesky_error = float(np.max(np.abs(cholesky_factor @ cholesky_factor.T - covariance_matrix)))
    api_checks["scipy.linalg.cholesky"] = {
        "available": callable(getattr(scipy_linalg, "cholesky", None)),
        "module_path": str(Path(scipy_linalg.__file__).resolve()),
        "reconstruction_max_abs_diff": cholesky_error,
        "passes": bool(np.isfinite(cholesky_factor).all() and cholesky_error <= 1e-12),
    }

    minimize_result = scipy_optimize.minimize(
        lambda x: float((x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2),
        np.asarray([0.0, 0.0], dtype=float),
        method="BFGS",
    )
    minimize_error = float(np.max(np.abs(np.asarray(minimize_result.x, dtype=float) - np.asarray([1.0, -2.0]))))
    api_checks["scipy.optimize.minimize"] = {
        "available": callable(getattr(scipy_optimize, "minimize", None)),
        "module_path": str(Path(scipy_optimize.__file__).resolve()),
        "success": bool(minimize_result.success),
        "solution_max_abs_diff": minimize_error,
        "passes": bool(minimize_result.success and np.isfinite(minimize_result.x).all() and minimize_error <= 1e-4),
    }

    expit_values = np.asarray(scipy_special.expit(np.asarray([-1.0, 0.0, 1.0], dtype=float)), dtype=float)
    expit_expected = np.asarray([0.2689414213699951, 0.5, 0.7310585786300049], dtype=float)
    expit_error = float(np.max(np.abs(expit_values - expit_expected)))
    api_checks["scipy.special.expit"] = {
        "available": callable(getattr(scipy_special, "expit", None)),
        "module_path": str(Path(scipy_special.__file__).resolve()),
        "values": [float(v) for v in expit_values],
        "max_abs_diff_from_expected": expit_error,
        "passes": bool(np.isfinite(expit_values).all() and expit_error <= 1e-12),
    }

    X = np.asarray(
        [[i * 0.1, (i % 5) * 0.2, (i % 7) * 0.05] for i in range(24)],
        dtype=float,
    )
    times = np.asarray([100.0 + 12.0 * i for i in range(24)], dtype=float)
    events = np.asarray([1 if i % 2 == 0 else 0 for i in range(24)], dtype=int)
    cox_labels = np.where(events == 1, times, -times).astype(float)
    dcox = xgb.DMatrix(X, label=cox_labels, feature_names=["f1", "f2", "f3"])
    cox_params = {
        "objective": "survival:cox",
        "eval_metric": "cox-nloglik",
        "tree_method": "hist",
        "device": "cpu",
        "seed": 0,
        "nthread": 1,
        "verbosity": 0,
        "max_depth": 2,
        "eta": 0.1,
        "min_child_weight": 1.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
    }
    cox_booster = xgb.train(cox_params, dcox, num_boost_round=2, verbose_eval=False)
    cox_pred = np.asarray(
        cox_booster.predict(xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])),
        dtype=float,
    ).reshape(-1)
    cox_finite = bool(len(cox_pred) == len(X) and np.isfinite(cox_pred).all())
    api_checks["xgboost survival:cox"] = {
        "available": True,
        "module_path": str(Path(xgb.__file__).resolve()),
        "predictions_finite": cox_finite,
        "passes": cox_finite,
    }
    d_aft = xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])
    d_aft.set_float_info("label_lower_bound", times)
    d_aft.set_float_info("label_upper_bound", np.where(events == 1, times, np.inf))
    aft_params = dict(cox_params)
    aft_params.update(
        {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": 1.0,
        }
    )
    aft_booster = xgb.train(aft_params, d_aft, num_boost_round=2, verbose_eval=False)
    aft_pred = np.asarray(
        aft_booster.predict(xgb.DMatrix(X, feature_names=["f1", "f2", "f3"])),
        dtype=float,
    ).reshape(-1)
    aft_finite = bool(len(aft_pred) == len(X) and np.isfinite(aft_pred).all())
    api_checks["xgboost survival:aft"] = {
        "available": True,
        "module_path": str(Path(xgb.__file__).resolve()),
        "predictions_finite": aft_finite,
        "passes": aft_finite,
    }
    api_checks["xgboost.DMatrix"] = {
        "available": callable(getattr(xgb, "DMatrix", None)),
        "module_path": str(Path(xgb.__file__).resolve()),
        "passes": True,
    }
    api_checks["xgboost.train"] = {
        "available": callable(getattr(xgb, "train", None)),
        "module_path": str(Path(xgb.__file__).resolve()),
        "passes": True,
    }
    if not all(item["passes"] for item in api_checks.values()):
        failed = sorted(name for name, item in api_checks.items() if not item["passes"])
        raise K04_1ARuntimeCompatibilityError(
            "Required native API checks failed: " + ", ".join(failed) + "; " + K04_1A_RUNTIME_FAILURE_ACTION
        )
    backend_configs = []
    for booster in (cox_booster, aft_booster):
        try:
            parsed = json.loads(booster.save_config())
            generic_device = str(parsed["learner"]["generic_param"].get("device", ""))
            tree_method = str(
                parsed["learner"]["gradient_booster"]["gbtree_train_param"].get("tree_method", "")
            )
        except Exception as exc:
            raise K04_1ARuntimeCompatibilityError(
                "Could not verify XGBoost CPU backend configuration from booster config; "
                + K04_1A_RUNTIME_FAILURE_ACTION
            ) from exc
        if generic_device != "cpu" or tree_method != "hist":
            raise K04_1ARuntimeCompatibilityError(
                f"XGBoost backend configuration mismatch: device={generic_device!r} tree_method={tree_method!r}; "
                + K04_1A_RUNTIME_FAILURE_ACTION
            )
        backend_configs.append({"generic_device": generic_device, "tree_method": tree_method})
    try:
        build_info = xgb.build_info()
        build_use_cuda = bool(build_info.get("USE_CUDA", False))
    except Exception:
        build_use_cuda = None
    return {
        "required_apis_present": True,
        "api_checks": api_checks,
        "all_required_api_checks_passed": True,
        "survival_cox_cpu_training_and_prediction_passed": cox_finite,
        "survival_aft_cpu_training_and_prediction_passed": aft_finite,
        "predictions_finite": bool(cox_finite and aft_finite),
        "descriptive_predictions_only_not_patient_data": True,
        "booster_config_device": "cpu",
        "booster_config_tree_method": "hist",
        "booster_config_checks": backend_configs,
        "xgboost_build_info_use_cuda": build_use_cuda,
        "cpu_execution_verified": True,
        "gpu_used": False,
    }


def _profile_matches_environment(profile: Mapping[str, Any], env: Mapping[str, Any]) -> bool:
    if profile.get("status") != "independently_validated":
        return False
    if env["python_minor_series"] != K04_1A_PYTHON_MINOR_SERIES:
        return False
    for name, expected in profile["expected_distribution_versions"].items():
        if env["distribution_available"].get(name) is not True:
            return False
        if env["distribution_versions"].get(name) != expected:
            return False
    for name, expected in profile["expected_module_versions"].items():
        if env["imported_module_versions"].get(name) != expected:
            return False
    candidates = env["xgboost_distribution_candidates_present"]
    if len(candidates) != 1:
        return False
    name = candidates[0]
    if name not in profile["xgboost_accepted_distribution_names"]:
        return False
    if env["distribution_versions"].get(name) != profile["xgboost_expected_version"]:
        return False
    return True


def identify_k04_1a_native_runtime_profile(
    registry: Mapping[str, Any],
) -> tuple[dict[str, Any], Mapping[str, Any], dict[str, Any]]:
    """Discover environment and identify exactly one independently validated profile."""

    _validate_runtime_profile_registry_contract(registry)
    env = inspect_native_environment()
    matching = [
        profile
        for profile in registry["profiles"]
        if _profile_matches_environment(profile, env)
    ]
    allowed_summary = "; ".join(
        f"{p['profile_id']} (python {p['python_requirement']}, "
        f"distributions={p['expected_distribution_versions']}, "
        f"modules={p['expected_module_versions']}, "
        f"xgboost_distribution_version={p['xgboost_expected_version']})"
        for p in registry["profiles"]
    )
    if len(matching) != 1:
        observed = (
            f"python={env['python_version']}, python_minor_series={env['python_minor_series']}, "
            f"distributions={env['distribution_versions']}, "
            f"distribution_available={env['distribution_available']}, "
            f"imported_modules={env['imported_module_versions']}, "
            f"xgboost_candidates={env['xgboost_distribution_candidates_present']}"
        )
        if len(matching) == 0:
            raise K04_1ARuntimeCompatibilityError(
                "K04.1a no independently validated native runtime profile matches observed "
                f"runtime ({observed}); allowed profiles: [{allowed_summary}]. "
                + K04_1A_RUNTIME_FAILURE_ACTION
            )
        raise K04_1ARuntimeCompatibilityError(
            "K04.1a ambiguous native runtime profile match for observed runtime "
            f"({observed}); matched profiles: {[p['profile_id'] for p in matching]}. "
            + K04_1A_RUNTIME_FAILURE_ACTION
        )
    return env, matching[0], registry


def verify_k04_1a_native_runtime(
    registry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Discover, match and strictly verify the actual native runtime profile."""

    if registry is None:
        current = Path(K04_1A_RUNTIME_PROFILE_REGISTRY_PATH)
        if not current.is_file():
            raise K04_1ARuntimeCompatibilityError(
                "K04.1a runtime profile registry path unavailable; provide the locked registry. "
                + K04_1A_RUNTIME_FAILURE_ACTION
            )
        registry = json.loads(current.read_text(encoding="utf-8"))
    _validate_runtime_profile_registry_contract(registry)
    env, selected_profile, _ = identify_k04_1a_native_runtime_profile(registry)
    probe = _native_api_probe()
    candidates = env["xgboost_distribution_candidates_present"]
    return {
        "status": "PASS",
        "runtime_profile_id": selected_profile["profile_id"],
        "runtime_profile_version": selected_profile["profile_version"],
        "native_runtime_policy": registry["native_runtime_policy"],
        "runtime_profile_registry_schema_version": registry["schema_version"],
        "runtime_profile_registry_version": registry["registry_version"],
        "runtime_profile_registry_canonical_sha256": K04_1A_RUNTIME_PROFILE_REGISTRY_CANONICAL_SHA256,
        "accepted_profile_ids": [p["profile_id"] for p in registry["profiles"]],
        "automatic_profile_identification": True,
        "matched_profile_count": 1,
        "python_version": env["python_version"],
        "python_minor_series": env["python_minor_series"],
        "python_requirement": selected_profile["python_requirement"],
        "python_minor_series_matches_profile": True,
        "reported_observed_native_python_reference": selected_profile[
            "owner_reported_observed_native_runtime"
        ]["python_version"],
        "distribution_available": env["distribution_available"],
        "distribution_versions": env["distribution_versions"],
        "imported_module_versions": env["imported_module_versions"],
        "module_paths": env["module_paths"],
        "xgboost_distribution_candidates_checked": env["xgboost_distribution_candidates_checked"],
        "xgboost_distribution_candidates_present": candidates,
        "xgboost_distribution_name": candidates[0],
        "xgboost_distribution_version": env["distribution_versions"][candidates[0]],
        "xgboost_module_version": env["imported_module_versions"]["xgboost"],
        "exactly_one_compatible_xgboost_distribution": True,
        "required_native_api_checks": list(K04_1A_REQUIRED_NATIVE_IMPORT_CHECKS),
        "backend_probe": probe,
        "required_native_versions_match_profile": True,
        "kaggle_install_dependencies_required": [],
        "kaggle_install_dependencies_must_remain_empty": True,
        "runtime_dependency_diagnostics_required": True,
        "runtime_dependency_mismatch_fails_before_training": True,
        "internet_required": False,
        "external_checkpoints_required": False,
        "gpu_required": False,
        "gpu_used": False,
        "cpu_only_execution": True,
        "failure_action": K04_1A_RUNTIME_FAILURE_ACTION,
    }


def fit_k04_1a_full_data_model(
    *,
    data_root: str | Path = "data",
    k04_1a_config: Mapping[str, Any] | str | Path,
) -> K04TrainingArtifact:
    """Verify registry-matched native runtime, then run exact accepted K04 training."""

    config, config_sha = load_k04_1a_config(k04_1a_config)
    runtime = verify_k04_1a_native_runtime(config["runtime_profile_registry"])
    artifact = fit_k04_full_data_model(
        data_root=data_root,
        k04_config=config["k04_scientific_config"],
    )
    artifact.runtime_profile_verification = runtime
    artifact.k04_1a_config_sha256 = config_sha
    return artifact


def predict_k04_1a_inference(
    artifact: K04TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
) -> K04InferenceResult:
    """Run exact accepted K04 dynamic inference without test-derived fitting."""

    return predict_k04_inference(artifact, inference_root, inference_split=inference_split)


def run_k04_1a_calibration(
    *,
    data_root: str | Path,
    k04_1a_config: Mapping[str, Any] | str | Path,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
    return_artifacts: bool = True,
) -> K04RunResult:
    config, config_sha = load_k04_1a_config(k04_1a_config)
    runtime = verify_k04_1a_native_runtime(config["runtime_profile_registry"])
    artifact = fit_k04_full_data_model(
        data_root=data_root,
        k04_config=config["k04_scientific_config"],
    )
    artifact.runtime_profile_verification = runtime
    artifact.k04_1a_config_sha256 = config_sha
    inference_source_root = (
        Path(inference_root) if inference_root is not None else Path(data_root)
    )
    inference_result = predict_k04_inference(
        artifact, inference_source_root, inference_split=inference_split
    )
    sample_summary = validate_sample_submission_alignment(
        inference_source_root, inference_result.original_order_ids
    )
    submission_summary: dict[str, Any] = dict(inference_result.validation_summary)
    if output_path is not None:
        written = write_submission_csv(
            inference_result.submission,
            output_path,
            expected_ids=inference_result.original_order_ids,
        )
        submission_summary = validate_submission_file(
            written, inference_result.original_order_ids
        )
        stored_path = written.as_posix()
    else:
        stored_path = None
    submission_summary["validation_only_without_write"] = output_path is None
    return K04RunResult(
        training=artifact,
        inference=inference_result,
        submission_path=stored_path,
        submission_summary=submission_summary,
        sample_submission_summary=sample_summary,
    )


def aggregate_k04_1a_run_summary(result: K04RunResult) -> dict[str, Any]:
    base = dict(aggregate_k04_run_summary(result))
    runtime = getattr(result.training, "runtime_profile_verification", None)
    if runtime is None:
        raise K04_1APipelineError("K04.1a run result missing verified native runtime evidence")
    base["schema_version"] = "k04-1a-native-runtime-execution-summary-v1"
    base["milestone"] = K04_1A_MILESTONE
    base["pipeline_version"] = K04_1A_PIPELINE_VERSION
    base["native_runtime_policy"] = K04_1A_NATIVE_POLICY_ID
    base["runtime_profile_registry_schema_version"] = runtime["runtime_profile_registry_schema_version"]
    base["runtime_profile_registry_version"] = runtime["runtime_profile_registry_version"]
    base["runtime_profile_registry_canonical_sha256"] = runtime[
        "runtime_profile_registry_canonical_sha256"
    ]
    base["runtime_profile_verification"] = dict(runtime)
    base["runtime_profile_id"] = runtime["runtime_profile_id"]
    base["runtime_profile_version"] = runtime["runtime_profile_version"]
    base["automatic_profile_identification"] = True
    base["accepted_profile_ids"] = list(runtime["accepted_profile_ids"])
    base["kaggle_install_dependencies_required"] = []
    base["install_dependencies_section_must_be_empty"] = True
    base["runtime_dependency_mismatch_fails_before_training"] = True
    base["original_k04_scientific_contract_preserved"] = True
    base["k04_1a_config_sha256"] = getattr(result.training, "k04_1a_config_sha256", None)
    base["scientific_artifact_equivalence_except_runtime_numerics"] = {
        "architecture": K04_CANDIDATE_ID,
        "training_patients": K04_TRAINING_TOTAL_PATIENTS,
        "events": K04_TRAINING_EVENTS,
        "censored": K04_TRAINING_CENSORED,
        "component_order": list(K03_COMPONENT_ORDER),
        "equal_component_weights": True,
        "training_reference_ecdf_midrank_normalization": True,
        "no_second_normalization_of_combined_score": True,
        "higher_is_higher_risk": True,
    }
    return base
