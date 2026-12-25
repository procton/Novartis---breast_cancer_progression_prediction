"""K04.1 Kaggle-native runtime compatibility pipeline and verification.

Preserves the accepted K04 scientific training/inference pipeline while adding
the permanent Kaggle Native Runtime First policy: native NumPy/pandas/SciPy/
XGBoost versions are verified and used in place; Kaggle Install dependencies
must remain completely empty. No runtime package installation, replacement,
downgrade or backend substitution is permitted.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    K04_STARTING_CHECKPOINT,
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

K04_1_CONFIG_SCHEMA = "k04-1-kaggle-native-runtime-config-v1"
K04_1_PIPELINE_VERSION = "k04-1-native-runtime-pipeline-v1"
K04_1_MILESTONE = "K04.1"
K04_1_STARTING_CHECKPOINT = "fcfa32e53213d833ce3e60faf7eb0300636033b9"
K04_1_RUNTIME_PROFILE_ID = (
    "kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1"
)
K04_1_RUNTIME_PROFILE_VERSION = "1"
K04_1_NATIVE_POLICY_ID = "kaggle_native_runtime_first"
K04_1_NOTEBOOK_PATH = "notebooks/k04_1_native_runtime_ensemble.ipynb"
K04_1_DEFAULT_COMPETITION_DATA_ROOT = "/kaggle/input/competitions/novartis-breastcancer"
K04_1_DEFAULT_SUBMISSION_PATH = "/kaggle/working/submission.csv"
K04_1_MAX_NOTEBOOK_SIZE_BYTES = 900000
K04_1_KAGGLE_INSTALL_DEPENDENCIES: tuple[str, ...] = ()
K04_1_REQUIRED_RUNTIME_MODULES: tuple[str, ...] = ("numpy", "pandas", "scipy", "xgboost")
K04_1_OBSERVED_NATIVE_PYTHON_PATCH = "3.13.18"
K04_1_PYTHON_REQUIREMENT = ">=3.13,<3.14"
K04_1_EXPECTED_MODULE_VERSIONS = {
    "numpy": "2.1.3",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "xgboost": "3.5.0",
}
K04_1_EXPECTED_DISTRIBUTION_VERSIONS = {
    "numpy": "2.1.3",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
}
K04_1_XGBOOST_DISTRIBUTION_NAMES = ("xgboost", "xgboost-cpu")
K04_1_XGBOOST_VERSION = "3.5.0"
K04_1_SCIENTIFIC_DEFINITION_SHA256 = K04_SCIENTIFIC_DEFINITION_SHA256
k04_1_scientific_definition_sha256 = k04_scientific_definition_sha256
K04_1_ORIGINAL_K04_CONFIG_PATH = "configs/k04_full_data_refit.json"
K04_1_ORIGINAL_K04_CONFIG_SHA256 = "02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448"
K04_1_ORIGINAL_K04_CONFIG_CANONICAL_SHA256 = "5faaf7c2a6d162bc2d04826b91b1832bf966a79fc6eed81a3029dfca683af94c"
K04_1_ORIGINAL_K04_NOTEBOOK_PATH = "notebooks/k04_full_data_three_family_ensemble.ipynb"
K04_1_ORIGINAL_K04_NOTEBOOK_SHA256 = "b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3"
K04_1_ORIGINAL_K04_PROVENANCE_SHA256 = "20e8b6bec1f75984fb2e11118db6dca0f68d1668ac6bd2bbb3745af350ed3f01"
K04_1_ORIGINAL_K04_PARITY_SHA256 = "87a3fa5098322eb39ce616b593605c4206a3fd3d69ff07b73497033f27c654f1"
K04_1_ORIGINAL_K04_TRAINING_MANIFEST_SHA256 = "6a7ce7c21e7a3c79dceb7acc291930cdf02fd13a717cfe7f12706d17ff567b73"
K04_1_ORIGINAL_K04_RUNTIME_LOCAL_VERSIONS = {
    "python": "3.13.7",
    "numpy": "2.5.5",
    "pandas": "2.3.3",
    "scipy": "1.18.1",
    "xgboost_distribution": "xgboost-cpu==3.5.0",
    "xgboost_module": "3.5.0",
}
K04_1_CROSS_TOLERANCE_SPEARMAN_MIN = 0.999
K04_1_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE = 0.002
K04_1_LOCAL_COMPATIBILITY_ENV_PATH = (
    "experiments/local/k04_1/venv_kaggle_native/bin/python"
)
K04_1_RUNTIME_FAILURE_ACTION = (
    "Stop immediately, leave Kaggle Install dependencies completely empty, do not "
    "install, replace, upgrade or downgrade any native package, and request Architect review."
)


class K04_1PipelineError(K04PipelineError):
    """K04.1 compatibility configuration, runtime or inference contract failure."""


class K04_1RuntimeCompatibilityError(K04_1PipelineError):
    """Actual environment does not match the locked Kaggle-native runtime profile."""


def _compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _runtime_profile_expected_contract() -> dict[str, Any]:
    return {
        "profile_id": K04_1_RUNTIME_PROFILE_ID,
        "profile_version": K04_1_RUNTIME_PROFILE_VERSION,
        "native_runtime_policy": K04_1_NATIVE_POLICY_ID,
        "python_requirement": K04_1_PYTHON_REQUIREMENT,
        "python_minor_series": "3.13",
        "owner_reported_observed_native_runtime": {
            "python_version": K04_1_OBSERVED_NATIVE_PYTHON_PATCH,
            "numpy": "2.1.3",
            "pandas": "2.3.3",
            "scipy": "1.18.1",
            "xgboost_module_version": "3.5.0",
            "xgboost_distribution_name": "NOT_REPORTED_REQUIRES_RUNTIME_DIAGNOSTIC_VERIFICATION",
            "kaggle_install_dependencies": [],
            "internet_enabled": False,
            "accelerator": "CPU",
            "external_model_checkpoints": False,
        },
        "expected_module_versions": dict(K04_1_EXPECTED_MODULE_VERSIONS),
        "expected_distribution_versions": dict(K04_1_EXPECTED_DISTRIBUTION_VERSIONS),
        "xgboost_accepted_distribution_names": list(K04_1_XGBOOST_DISTRIBUTION_NAMES),
        "xgboost_expected_version": K04_1_XGBOOST_VERSION,
        "require_exactly_one_compatible_xgboost_distribution": True,
        "backend_requirements": {
            "device": "cpu",
            "tree_method": "hist",
            "cpu_only": True,
            "gpu_required": False,
            "require_xgboost_cpu_training_and_prediction_probe": True,
            "kaggle_install_dependencies_must_be_empty": True,
            "runtime_dependency_diagnostics_required": True,
            "runtime_dependency_mismatch_fails_before_training": True,
            "actionable_failure_requires_architect_review": True,
            "never_install_or_replace_native_packages": True,
            "forbid_runtime_install_commands": True,
        },
        "cross_runtime_tolerances": {
            "same_runtime_deterministic_parity": "exact within established 1e-12 tolerance",
            "ensemble_spearman_min": K04_1_CROSS_TOLERANCE_SPEARMAN_MIN,
            "max_abs_normalized_ensemble_prediction_diff": K04_1_CROSS_TOLERANCE_MAX_ABS_ENSEMBLE,
        },
        "original_k04_local_reference": dict(K04_1_ORIGINAL_K04_RUNTIME_LOCAL_VERSIONS),
    }


def _validate_runtime_profile(profile: Mapping[str, Any]) -> None:
    expected = _runtime_profile_expected_contract()
    if not isinstance(profile, Mapping):
        raise K04_1PipelineError("K04.1 runtime_profile must be an object")
    actual = dict(profile)
    if actual != expected:
        raise K04_1PipelineError("K04.1 locked native runtime profile contract mismatch")
    if actual["owner_reported_observed_native_runtime"]["kaggle_install_dependencies"] != []:
        raise K04_1PipelineError("K04.1 Kaggle Install dependencies must be empty")


def load_k04_1_config(
    config_or_path: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Load the independent K04.1 native-runtime compatibility configuration."""

    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_bytes(_compact_canonical_json(config).encode("utf-8"))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise K04_1PipelineError(f"K04.1 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise K04_1PipelineError("K04.1 configuration is not valid UTF-8 JSON") from exc
    if config.get("schema_version") != K04_1_CONFIG_SCHEMA:
        raise K04_1PipelineError("K04.1 configuration schema_version mismatch")
    if config.get("milestone") != K04_1_MILESTONE:
        raise K04_1PipelineError("K04.1 configuration milestone mismatch")
    if config.get("starting_checkpoint") != K04_1_STARTING_CHECKPOINT:
        raise K04_1PipelineError("K04.1 configuration starting_checkpoint mismatch")
    if config.get("candidate_id") != K04_CANDIDATE_ID or config.get("ensemble_id") != K04_ENSEMBLE_ID:
        raise K04_1PipelineError("K04.1 candidate/ensemble identity mismatch")
    if config.get("scientific_definition_sha256") != K04_SCIENTIFIC_DEFINITION_SHA256:
        raise K04_1PipelineError("K04.1 scientific definition hash mismatch")
    required = (
        "authorization",
        "accepted_k04_reference",
        "runtime_profile",
        "k04_scientific_config",
        "native_runtime_first_policy",
        "deployment",
        "expected_compatibility_reports",
    )
    for key in required:
        if key not in config:
            raise K04_1PipelineError(f"K04.1 configuration missing key: {key}")

    auth = config["authorization"]
    expected_true = (
        "environment_compatibility_and_governance_only",
        "scientific_architecture_preserved_unchanged",
        "runtime_profile_adaptation_only",
        "no_new_model_research",
        "no_optimization",
        "no_kaggle_submission",
        "no_kaggle_execution_by_executor",
        "no_confirmation_reaccess_or_rescoring",
        "no_modification_of_original_k04_config_or_notebook",
        "no_modification_of_native_base_libraries",
        "no_runtime_package_installation",
        "modify_kaggle_install_dependencies_never",
    )
    for key in expected_true:
        if auth.get(key) is not True:
            raise K04_1PipelineError(f"K04.1 authorization guard must be true: {key}")
    if auth.get("automatic_submission_authorized") is not False:
        raise K04_1PipelineError("K04.1 automatic submission is not authorized")
    if not str(auth.get("owner_authorization_reference", "")).strip():
        raise K04_1PipelineError("K04.1 Owner authorization reference missing")

    ref = config["accepted_k04_reference"]
    expected_ref = {
        "original_k04_config_path": K04_1_ORIGINAL_K04_CONFIG_PATH,
        "original_k04_config_file_sha256": K04_1_ORIGINAL_K04_CONFIG_SHA256,
        "original_k04_config_canonical_sha256": K04_1_ORIGINAL_K04_CONFIG_CANONICAL_SHA256,
        "original_k04_notebook_path": K04_1_ORIGINAL_K04_NOTEBOOK_PATH,
        "original_k04_notebook_sha256": K04_1_ORIGINAL_K04_NOTEBOOK_SHA256,
        "original_k04_provenance_sha256": K04_1_ORIGINAL_K04_PROVENANCE_SHA256,
        "original_k04_parity_report_sha256": K04_1_ORIGINAL_K04_PARITY_SHA256,
        "original_k04_training_manifest_sha256": K04_1_ORIGINAL_K04_TRAINING_MANIFEST_SHA256,
        "original_k04_scientific_definition_sha256": K04_SCIENTIFIC_DEFINITION_SHA256,
        "accepted_k03_config_sha256": K04_ACCEPTED_K03_CONFIG_SHA256,
        "accepted_m7_config_sha256": K04_ACCEPTED_M7_CONFIG_SHA256,
        "preserve_original_k04_byte_for_byte": True,
    }
    if dict(ref) != expected_ref:
        raise K04_1PipelineError("K04.1 accepted original K04 reference contract mismatch")

    _validate_runtime_profile(config["runtime_profile"])

    nested = config["k04_scientific_config"]
    if not isinstance(nested, Mapping):
        raise K04_1PipelineError("K04.1 embedded K04 scientific config must be an object")
    nested_canonical_sha = sha256_bytes(_compact_canonical_json(nested).encode("utf-8"))
    if nested_canonical_sha != K04_1_ORIGINAL_K04_CONFIG_CANONICAL_SHA256:
        raise K04_1PipelineError("K04.1 embedded K04 scientific config differs from accepted canonical K04 config")
    try:
        loaded_nested, _nested_sha = load_k04_config(nested)
    except K03PipelineError as exc:
        raise K04_1PipelineError(f"K04.1 embedded scientific config invalid: {exc}") from exc
    if loaded_nested.get("schema_version") != "k04-full-data-refit-config-v1":
        raise K04_1PipelineError("K04.1 embedded scientific config schema mismatch")
    if k04_scientific_definition_sha256(loaded_nested) != K04_SCIENTIFIC_DEFINITION_SHA256:
        raise K04_1PipelineError("K04.1 embedded K04 scientific definition hash mismatch")
    tp = loaded_nested["training_population"]
    if (
        int(tp["total_labeled_patients"]) != K04_TRAINING_TOTAL_PATIENTS
        or int(tp["observed_events"]) != K04_TRAINING_EVENTS
        or int(tp["right_censored_observations"]) != K04_TRAINING_CENSORED
        or tp["training_membership_sha256"] != K04_TRAINING_MEMBERSHIP_SHA256
        or dict(tp["training_data_integrity_sha256"]) != K04_TRAINING_FILE_SHA256
    ):
        raise K04_1PipelineError("K04.1 embedded full-data training population contract mismatch")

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
    ):
        if policy.get(key) is not True:
            raise K04_1PipelineError(f"K04.1 native-runtime governance rule missing: {key}")
    if policy.get("supersedes_earlier_instructions_requiring_kaggle_replicate_local_versions") is not True:
        raise K04_1PipelineError("K04.1 policy supersession rule missing")

    deployment = config["deployment"]
    if (
        deployment.get("notebook_path") != K04_1_NOTEBOOK_PATH
        or deployment.get("default_kaggle_competition_data_root") != K04_1_DEFAULT_COMPETITION_DATA_ROOT
        or deployment.get("submission_path") != K04_1_DEFAULT_SUBMISSION_PATH
        or int(deployment.get("max_notebook_size_bytes", -1)) != K04_1_MAX_NOTEBOOK_SIZE_BYTES
        or list(deployment.get("kaggle_install_dependencies", ["bad"])) != []
        or list(deployment.get("required_runtime_modules", [])) != list(K04_1_REQUIRED_RUNTIME_MODULES)
        or list(deployment.get("submission_columns", [])) != ["USUBJID", "prediction"]
        or deployment.get("xgboost_accelerator") != "CPU"
        or list(deployment.get("env_overrides", []))
        != ["K04_1_DATA_ROOT", "K04_1_INFERENCE_ROOT", "K04_1_INFERENCE_SPLIT", "K04_1_SUBMISSION_PATH"]
    ):
        raise K04_1PipelineError("K04.1 deployment contract mismatch")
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
    ):
        if deployment.get(flag) is not True:
            raise K04_1PipelineError(f"K04.1 deployment guard must be true: {flag}")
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
            raise K04_1PipelineError(f"K04.1 deployment guard must be false: {flag}")

    if tuple(config["expected_compatibility_reports"]) != (
        "reports/K04_1_kaggle_native_runtime_compatibility.md",
        "reports/k04_1_native_runtime_profile.json",
        "reports/k04_1_cross_environment_parity.json",
        "reports/k04_1_local_notebook_parity.json",
        "reports/k04_1_notebook_provenance.json",
        "reports/k04_1_runtime_resources.json",
    ):
        raise K04_1PipelineError("K04.1 expected compatibility report list mismatch")
    return config, config_sha


def inspect_native_environment() -> dict[str, Any]:
    """Inspect current Python/distributions/imported modules without modifying anything."""

    import numpy
    import pandas
    import scipy
    import xgboost

    distributions: dict[str, str] = {}
    distribution_available: dict[str, bool] = {}
    for name in ("numpy", "pandas", "scipy", "xgboost", "xgboost-cpu"):
        try:
            distributions[name] = str(importlib.metadata.version(name))
            distribution_available[name] = True
        except importlib.metadata.PackageNotFoundError:
            distribution_available[name] = False
    xgb_candidates = [
        name for name in K04_1_XGBOOST_DISTRIBUTION_NAMES if distribution_available.get(name) is True
    ]
    return {
        "python_version": platform.python_version(),
        "python_version_info": list(sys.version_info[:3]),
        "python_minor_series": f"{sys.version_info.major}.{sys.version_info.minor}",
        "observed_native_python_patch_reference": K04_1_OBSERVED_NATIVE_PYTHON_PATCH,
        "distribution_available": distribution_available,
        "distribution_versions": distributions,
        "imported_module_versions": {
            "numpy": str(numpy.__version__),
            "pandas": str(pandas.__version__),
            "scipy": str(scipy.__version__),
            "xgboost": str(xgboost.__version__),
        },
        "xgboost_distribution_candidates_checked": list(K04_1_XGBOOST_DISTRIBUTION_NAMES),
        "xgboost_distribution_candidates_present": xgb_candidates,
        "xgboost_distribution_name": xgb_candidates[0] if len(xgb_candidates) == 1 else None,
        "xgboost_distribution_version": (
            distributions.get(xgb_candidates[0]) if len(xgb_candidates) == 1 else None
        ),
        "kaggle_install_dependencies_required": [],
    }


def _xgboost_cpu_probe() -> dict[str, Any]:
    """Run tiny native XGBoost survival:cox and survival:aft CPU training/prediction probes."""

    import xgboost as xgb

    if not all(hasattr(xgb, name) for name in ("DMatrix", "train")):
        raise K04_1RuntimeCompatibilityError(
            "xgboost module lacks required xgb.DMatrix/xgb.train APIs; "
            + K04_1_RUNTIME_FAILURE_ACTION
        )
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
    if len(cox_pred) != len(X) or not bool(np.isfinite(cox_pred).all()):
        raise K04_1RuntimeCompatibilityError(
            "XGBoost survival:cox CPU probe produced non-finite/invalid predictions; "
            + K04_1_RUNTIME_FAILURE_ACTION
        )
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
    if len(aft_pred) != len(X) or not bool(np.isfinite(aft_pred).all()):
        raise K04_1RuntimeCompatibilityError(
            "XGBoost survival:aft CPU probe produced non-finite/invalid predictions; "
            + K04_1_RUNTIME_FAILURE_ACTION
        )
    configs = []
    for booster in (cox_booster, aft_booster):
        try:
            parsed = json.loads(booster.save_config())
            generic_device = str(parsed["learner"]["generic_param"].get("device", ""))
            tree_method = str(
                parsed["learner"]["gradient_booster"]["gbtree_train_param"].get("tree_method", "")
            )
        except Exception as exc:
            raise K04_1RuntimeCompatibilityError(
                "Could not verify XGBoost CPU backend configuration from booster config; "
                + K04_1_RUNTIME_FAILURE_ACTION
            ) from exc
        if generic_device != "cpu" or tree_method != "hist":
            raise K04_1RuntimeCompatibilityError(
                f"XGBoost backend configuration mismatch: device={generic_device!r} tree_method={tree_method!r}; "
                + K04_1_RUNTIME_FAILURE_ACTION
            )
        configs.append({"generic_device": generic_device, "tree_method": tree_method})
    try:
        build_info = xgb.build_info()
        build_use_cuda = bool(build_info.get("USE_CUDA", False))
    except Exception:
        build_use_cuda = None
    return {
        "required_apis_present": True,
        "survival_cox_cpu_training_and_prediction_passed": True,
        "survival_aft_cpu_training_and_prediction_passed": True,
        "predictions_finite": True,
        "descriptive_predictions_only_not_patient_data": True,
        "booster_config_device": "cpu",
        "booster_config_tree_method": "hist",
        "booster_config_checks": configs,
        "xgboost_build_info_use_cuda": build_use_cuda,
        "cpu_execution_verified": True,
        "gpu_used": False,
    }


def verify_k04_1_native_runtime(profile: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verify actual environment against locked K04.1 Kaggle-native runtime profile."""

    if profile is None:
        profile = _runtime_profile_expected_contract()
    _validate_runtime_profile(profile)
    env = inspect_native_environment()
    problems: list[str] = []
    if not (sys.version_info.major == 3 and sys.version_info.minor == 13):
        problems.append(
            f"Python version {env['python_version']} is outside required >=3.13,<3.14"
        )
    for name, expected in K04_1_EXPECTED_DISTRIBUTION_VERSIONS.items():
        if env["distribution_available"].get(name) is not True:
            problems.append(f"Required distribution {name} not installed")
        elif env["distribution_versions"].get(name) != expected:
            problems.append(
                f"Distribution {name} version {env['distribution_versions'].get(name)!r} != pinned {expected!r}"
            )
    for name, expected in K04_1_EXPECTED_MODULE_VERSIONS.items():
        if env["imported_module_versions"].get(name) != expected:
            problems.append(
                f"Imported module {name} version {env['imported_module_versions'].get(name)!r} != pinned {expected!r}"
            )
    xgb_candidates = env["xgboost_distribution_candidates_present"]
    if len(xgb_candidates) != 1:
        if len(xgb_candidates) == 0:
            problems.append("No compatible xgboost/xgboost-cpu distribution found")
        else:
            problems.append(
                "Ambiguous runtime: multiple xgboost distributions present: "
                + ", ".join(xgb_candidates)
            )
    else:
        name = xgb_candidates[0]
        if env["distribution_versions"].get(name) != K04_1_XGBOOST_VERSION:
            problems.append(
                f"Distribution {name} version {env['distribution_versions'].get(name)!r} != pinned {K04_1_XGBOOST_VERSION!r}"
            )
    if problems:
        raise K04_1RuntimeCompatibilityError(
            "K04.1 native runtime profile mismatch: "
            + "; ".join(problems)
            + ". "
            + K04_1_RUNTIME_FAILURE_ACTION
        )
    probe = _xgboost_cpu_probe()
    return {
        "status": "PASS",
        "runtime_profile_id": profile["profile_id"],
        "runtime_profile_version": profile["profile_version"],
        "native_runtime_policy": profile["native_runtime_policy"],
        "python_version": env["python_version"],
        "python_minor_series": env["python_minor_series"],
        "python_requirement": profile["python_requirement"],
        "python_minor_series_matches_profile": True,
        "owner_reported_observed_native_python_patch_reference": profile[
            "owner_reported_observed_native_runtime"
        ]["python_version"],
        "python_patch_matches_owner_reference": env["python_version"] == profile[
            "owner_reported_observed_native_runtime"
        ]["python_version"],
        "distribution_available": env["distribution_available"],
        "distribution_versions": env["distribution_versions"],
        "imported_module_versions": env["imported_module_versions"],
        "xgboost_distribution_candidates_checked": env["xgboost_distribution_candidates_checked"],
        "xgboost_distribution_candidates_present": xgb_candidates,
        "xgboost_distribution_name": xgb_candidates[0],
        "xgboost_distribution_version": env["distribution_versions"][xgb_candidates[0]],
        "xgboost_module_version": env["imported_module_versions"]["xgboost"],
        "exactly_one_compatible_xgboost_distribution": True,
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
        "failure_action": K04_1_RUNTIME_FAILURE_ACTION,
    }


def fit_k04_1_full_data_model(
    *,
    data_root: str | Path = "data",
    k04_1_config: Mapping[str, Any] | str | Path,
) -> K04TrainingArtifact:
    """Verify native runtime, then run exact accepted K04 full-data training pipeline."""

    config, config_sha = load_k04_1_config(k04_1_config)
    runtime = verify_k04_1_native_runtime(config["runtime_profile"])
    artifact = fit_k04_full_data_model(
        data_root=data_root,
        k04_config=config["k04_scientific_config"],
    )
    artifact.runtime_profile_verification = runtime
    artifact.k04_1_config_sha256 = config_sha
    return artifact


def predict_k04_1_inference(
    artifact: K04TrainingArtifact,
    inference_root: str | Path,
    *,
    inference_split: str = "test",
) -> K04InferenceResult:
    """Run exact accepted K04 dynamic inference without test-derived fitting."""

    return predict_k04_inference(
        artifact, inference_root, inference_split=inference_split
    )


def run_k04_1_calibration(
    *,
    data_root: str | Path,
    k04_1_config: Mapping[str, Any] | str | Path,
    inference_root: str | Path | None = None,
    inference_split: str = "test",
    output_path: str | Path | None = None,
    return_artifacts: bool = True,
) -> K04RunResult:
    config, config_sha = load_k04_1_config(k04_1_config)
    runtime = verify_k04_1_native_runtime(config["runtime_profile"])
    artifact = fit_k04_full_data_model(
        data_root=data_root,
        k04_config=config["k04_scientific_config"],
    )
    artifact.runtime_profile_verification = runtime
    artifact.k04_1_config_sha256 = config_sha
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


def aggregate_k04_1_run_summary(result: K04RunResult) -> dict[str, Any]:
    base = dict(aggregate_k04_run_summary(result))
    runtime = getattr(result.training, "runtime_profile_verification", None)
    if runtime is None:
        raise K04_1PipelineError("K04.1 run result missing verified native runtime evidence")
    base["schema_version"] = "k04-1-native-runtime-execution-summary-v1"
    base["milestone"] = K04_1_MILESTONE
    base["pipeline_version"] = K04_1_PIPELINE_VERSION
    base["native_runtime_policy"] = K04_1_NATIVE_POLICY_ID
    base["runtime_profile_verification"] = dict(runtime)
    base["runtime_profile_id"] = runtime["runtime_profile_id"]
    base["runtime_profile_version"] = runtime["runtime_profile_version"]
    base["kaggle_install_dependencies_required"] = []
    base["install_dependencies_section_must_be_empty"] = True
    base["runtime_dependency_mismatch_fails_before_training"] = True
    base["original_k04_scientific_contract_preserved"] = True
    base["k04_1_config_sha256"] = getattr(result.training, "k04_1_config_sha256", None)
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
