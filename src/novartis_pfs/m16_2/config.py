"""Locked configuration contract and constants for M16.2 kernel/multi-view research."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from novartis_pfs.m16.config import (
    CHANNELS,
    FROZEN_ROBUSTNESS_SCENARIOS,
    FROZEN_SCHEDULE_SCENARIOS,
    FEATURE_BLOCK_DROPOUT_STRESSES,
    K03_COMPONENT_M7_IDS,
    K03_COMPONENTS,
)
from novartis_pfs.m16_1.config import (
    ALL_ROBUSTNESS_SCENARIOS,
    ALL_SCENARIOS,
    EXPECTED_K03_REFERENCE,
    FROZEN_ROBUSTNESS as FR_FROZEN,
    FEATURE_BLOCK_STRESSES,
    SCHEDULE_STRESSES,
)

M16_2_CONFIG_SCHEMA = "m16-2-kernel-multiview-survival-config-v1"
M16_2_CONFIG_VERSION = "1"
M16_2_MILESTONE = "M16.2"
M16_2_STARTING_CHECKPOINT = "a1af8ebd5e17903ec195cf71aa3292eaba823b9d"
M16_2_IMPLEMENTATION_VERSION = "m16-2-kernel-multiview-v1"
M16_2_REPORT_SCHEMA = "m16-2-report-v1"
REPORT_DATE = "2026-12-28"

PUBLIC_NOTEBOOK_FILENAME = "day-99-a-second-opinion-beyond-0-73.ipynb"
PUBLIC_NOTEBOOK_SHA256 = "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"

# Panel (16 rows maximum)
REFERENCE_ID = "REF_K03"
CTRL_COX_STD = "CTRL_LINEAR_COX_STANDARD"
CTRL_COX_GAUSS = "CTRL_LINEAR_COX_GAUSSIAN"
CTRL_RANK_STD = "CTRL_LINEAR_RANK_STANDARD"
CTRL_RANK_GAUSS = "CTRL_LINEAR_RANK_GAUSSIAN"
KERNEL_COX = "M16_2_KERNEL_COX"
KERNEL_RANK = "M16_2_KERNEL_RANK"
BALANCED_RANK = "M16_2_BALANCED_RANK"
OPPONENT_COX = "M16_2_OPPONENT_COX"
MULTIVIEW_K03 = "M16_2_MULTIVIEW_K03"
MARTINGALE_XGB = "M16_2_MARTINGALE_XGB"
ENS_KERNEL_COX = "M16_2_ENS_K03_KERNEL_COX"
ENS_KERNEL_RANK = "M16_2_ENS_K03_KERNEL_RANK"
ENS_BALANCED_RANK = "M16_2_ENS_K03_BALANCED_RANK"
ENS_OPPONENT_COX = "M16_2_ENS_K03_OPPONENT_COX"
ENS_MARTINGALE_XGB = "M16_2_ENS_K03_MARTINGALE_XGB"

PANEL_ORDER = (
    REFERENCE_ID,
    CTRL_COX_STD,
    CTRL_COX_GAUSS,
    CTRL_RANK_STD,
    CTRL_RANK_GAUSS,
    KERNEL_COX,
    KERNEL_RANK,
    BALANCED_RANK,
    OPPONENT_COX,
    MULTIVIEW_K03,
    MARTINGALE_XGB,
    ENS_KERNEL_COX,
    ENS_KERNEL_RANK,
    ENS_BALANCED_RANK,
    ENS_OPPONENT_COX,
    ENS_MARTINGALE_XGB,
)
CONTROL_IDS = (CTRL_COX_STD, CTRL_COX_GAUSS, CTRL_RANK_STD, CTRL_RANK_GAUSS)
NEW_STANDALONE_IDS = (KERNEL_COX, KERNEL_RANK, BALANCED_RANK, OPPONENT_COX, MARTINGALE_XGB)
ENSEMBLE_MAP = {
    KERNEL_COX: ENS_KERNEL_COX,
    KERNEL_RANK: ENS_KERNEL_RANK,
    BALANCED_RANK: ENS_BALANCED_RANK,
    OPPONENT_COX: ENS_OPPONENT_COX,
    MARTINGALE_XGB: ENS_MARTINGALE_XGB,
}
ENSEMBLE_IDS = tuple(ENSEMBLE_MAP.values())
PROMOTION_CANDIDATE_IDS = (KERNEL_COX, KERNEL_RANK, BALANCED_RANK, OPPONENT_COX, MULTIVIEW_K03, MARTINGALE_XGB) + ENSEMBLE_IDS
MATCHED_CONTROL = {
    KERNEL_COX: CTRL_COX_GAUSS,
    KERNEL_RANK: CTRL_RANK_GAUSS,
    BALANCED_RANK: CTRL_RANK_STD,
    OPPONENT_COX: CTRL_COX_STD,
    MULTIVIEW_K03: REFERENCE_ID,
    MARTINGALE_XGB: None,
    ENS_KERNEL_COX: KERNEL_COX,
    ENS_KERNEL_RANK: KERNEL_RANK,
    ENS_BALANCED_RANK: BALANCED_RANK,
    ENS_OPPONENT_COX: OPPONENT_COX,
    ENS_MARTINGALE_XGB: MARTINGALE_XGB,
}

FROZEN_ROBUSTNESS = tuple(FR_FROZEN)
FEATURE_BLOCK_STRESSES = tuple(FEATURE_BLOCK_STRESSES)
SCHEDULE_STRESSES = tuple(SCHEDULE_STRESSES)
PRIOR_STRESSES = ("M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE")
COMPONENT_C_SCENARIOS = tuple(SCHEDULE_STRESSES) + PRIOR_STRESSES

MULTIVIEW_VIEWS = (
    {"view_id": "clean", "omitted_table": None, "weight": 0.50},
    {"view_id": "omit_VS", "omitted_table": "VS", "weight": 0.20},
    {"view_id": "omit_ECG", "omitted_table": "ECG", "weight": 0.10},
    {"view_id": "omit_QS1", "omitted_table": "QS1", "weight": 0.10},
    {"view_id": "omit_QS2", "omitted_table": "QS2", "weight": 0.10},
)

# Frozen model / preprocessing parameters
RANK_GAUSSIAN_EPS = 1e-6
DISTINCT_CONTINUOUS_MIN = 10
KERNEL_POLY_COEF = 0.3
KERNEL_EIGEN_THRESHOLD = 1e-8
KERNEL_L2_COX = 0.015
KERNEL_L2_RANK = 0.015
KERNEL_MAX_ITER = 300
KERNEL_FTOL = 1e-12
KERNEL_GTOL = 1e-6
KERNEL_MAXLS = 50
BALANCED_L2 = 1.0
BALANCED_MAX_ITER = 400
BALANCED_FTOL = 1e-13
BALANCED_GTOL = 1e-8
BALANCED_MAXLS = 50
MARTINGALE_PARAMS = {
    "max_depth": 2,
    "eta": 0.05,
    "num_boost_round": 100,
    "min_child_weight": 10.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "reg_alpha": 0.0,
    "tree_method": "hist",
    "device": "cpu",
    "seed": 0,
    "nthread": 2,
    "verbosity": 0,
    "objective": "reg:squarederror",
}
OPTIMIZER_LBFGS_B = {
    "method": "L-BFGS-B",
    "maxiter": KERNEL_MAX_ITER,
    "ftol": KERNEL_FTOL,
    "gtol": KERNEL_GTOL,
    "maxls": KERNEL_MAXLS,
}

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 3201

ALLOWED_STOP_CONDITIONS = (
    "M16_2_NEGATIVE_SCREENING_RESULT",
    "M16_2_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "M16_2_RESEARCH_CANDIDATE_QUALIFIED_PENDING_ARCHITECT_REVIEW",
    "M16_2_PARTIAL_CAMPAIGN_RESUMABLE",
    "M16_2_BLOCKED_NUMERICAL_OR_INTEGRITY_FAILURE",
)
STOP_CONDITION_MAPPING = {
    "stage_a_failure": "M16_2_BLOCKED_NUMERICAL_OR_INTEGRITY_FAILURE",
    "numerical_or_integrity_failure": "M16_2_BLOCKED_NUMERICAL_OR_INTEGRITY_FAILURE",
    "stage_c1_no_qualified_candidate": "M16_2_NEGATIVE_SCREENING_RESULT",
    "stage_c2_activated_no_route": "M16_2_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
    "stage_c2_candidate_meets_route": "M16_2_RESEARCH_CANDIDATE_QUALIFIED_PENDING_ARCHITECT_REVIEW",
    "budget_or_incomplete_resumable": "M16_2_PARTIAL_CAMPAIGN_RESUMABLE",
}

EXPECTED_DELIVERABLES = (
    "configs/m16_2_kernel_multiview_survival.json",
    "reports/m16_2_public_notebook_methodology_audit.json",
    "reports/m16_2_objective_verification.json",
    "reports/m16_2_kernel_diagnostics.json",
    "reports/m16_2_pair_weight_diagnostics.json",
    "reports/m16_2_multiview_diagnostics.json",
    "reports/m16_2_stage_c1_screening.json",
    "reports/m16_2_cv_results.json",
    "reports/m16_2_paired_comparisons.json",
    "reports/m16_2_robustness_results.json",
    "reports/m16_2_complementarity.json",
    "reports/m16_2_candidate_comparison.csv",
    "reports/m16_2_runtime_resources.json",
    "reports/M16_2_kernel_multiview_survival.md",
)


class M16_2ConfigError(ValueError):
    """Raised when locked M16.2 configuration violates contract."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compact_canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise M16_2ConfigError(f"Missing {key!r} in {where}")
    return mapping[key]


def _req_true(mapping: Mapping[str, Any], key: str, where: str) -> None:
    if mapping.get(key) is not True:
        raise M16_2ConfigError(f"{where} flag must be true: {key}")


def _req_eq(mapping: Mapping[str, Any], key: str, value: Any, where: str) -> None:
    if mapping.get(key) != value:
        raise M16_2ConfigError(f"{where} mismatch: {key}")


def validate_m16_2_config(config: Mapping[str, Any]) -> None:
    if not isinstance(config, Mapping):
        raise M16_2ConfigError("M16.2 config must be a JSON object")
    for key, val in (
        ("schema_version", M16_2_CONFIG_SCHEMA), ("config_version", M16_2_CONFIG_VERSION),
        ("milestone", M16_2_MILESTONE), ("starting_checkpoint", M16_2_STARTING_CHECKPOINT),
    ):
        _req_eq(config, key, val, "config")
    if not isinstance(config.get("title"), str) or not config["title"]:
        raise M16_2ConfigError("Missing title")
    if not isinstance(config.get("objective"), str) or not config["objective"]:
        raise M16_2ConfigError("Missing objective")

    scope = _require(config, "scope_and_constraints", "config")
    for flag in (
        "cpu_only", "no_gpu_or_cuda", "no_new_dependencies", "preserve_local_environments",
        "preserve_kaggle_native_runtime_first_policy", "accept_m16_1_negative_screening",
        "joint_and_independent_eb_branches_remain_closed", "m17a_external_asset_qualification_deferred",
        "public_notebook_never_executed", "public_notebook_leaderboard_score_context_only_not_selection_or_tuning",
        "preserve_k03_and_k04_1a", "frozen_974_development_partition_only",
        "no_confirmation_partition_access_or_rescoring", "no_hidden_test_access",
        "no_external_dataset_acquisition", "no_new_foundation_model_experiments",
        "no_full_data_production_refit", "no_notebook_generation_or_kaggle_execution",
        "no_submission_or_automatic_promotion", "no_public_leaderboard_probing",
        "no_leaderboard_derived_weight_optimization", "no_inference_time_fitting_on_validation_or_test",
        "no_unsupported_masked_variable_interpretation", "no_weight_searches",
        "no_alternative_feature_space_searches", "no_kernel_sweeps", "no_seed_optimization",
        "no_panel_expansion_beyond_16_rows", "preserve_all_historical_evidence_raw_csvs_configs_partitions_notebooks",
        "private_patient_level_artifacts_ignored", "aggregate_only_committed_evidence",
    ):
        _req_true(scope, flag, "scope_and_constraints")
    _req_eq(scope, "kaggle_install_dependencies", [], "scope_and_constraints")
    _req_eq(scope, "allowed_packages", ["python_stdlib", "numpy", "pandas", "scipy", "xgboost"], "scope_and_constraints")

    runtime = _require(config, "runtime_policy", "config")
    _req_true(runtime, "new_dependencies_prohibited", "runtime_policy")
    _req_true(runtime, "kaggle_install_dependencies_empty", "runtime_policy")
    if not isinstance(runtime.get("policy_ids"), list) or "ADR-057" not in runtime["policy_ids"] or "ADR-069" not in runtime["policy_ids"]:
        raise M16_2ConfigError("runtime policy ids mismatch")

    resources = _require(config, "resource_policy", "config")
    for flag in ("cpu_only", "measure_first_complete_outer_fold_runtime", "reuse_feature_matrices_encoded_arrays_kernel_bases_fitted_states_checkpoints_where_valid",
                 "resumable_checksum_verified_checkpoints", "budget_stop_safe_resumable_progress",
                 "no_refit_models_per_stress_scenario"):
        _req_true(resources, flag, "resource_policy")
    _req_eq(resources, "no_gpu", True, "resource_policy")
    if int(resources.get("initial_campaign_wall_budget_seconds", -1)) != 3600:
        raise M16_2ConfigError("wall budget must be 3600")
    if int(resources.get("max_total_compute_threads", 99)) != 4:
        raise M16_2ConfigError("thread budget mismatch")
    if int(resources.get("max_workers", 99)) != 1:
        raise M16_2ConfigError("max workers mismatch")
    if float(resources.get("process_tree_memory_target_gib", 99)) != 2.0 or float(resources.get("hard_process_tree_ceiling_gib", 99)) != 10.0:
        raise M16_2ConfigError("memory targets mismatch")
    _req_eq(resources, "private_artifacts_root", "artifacts/m16_2", "resource_policy")

    val = _require(config, "validation", "config")
    _req_eq(val, "m3_config_path", "configs/m3_validation.json", "validation")
    _req_eq(val, "m3_config_sha256", "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502", "validation")
    _req_eq(val, "m3_fold_manifest_path", "reports/m3_fold_manifest.json", "validation")
    _req_eq(val, "m3_fold_manifest_sha256", "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210", "validation")
    _req_eq(val, "m3_robustness_protocol_path", "reports/m3_robustness_protocol.json", "validation")
    _req_eq(val, "m3_robustness_protocol_sha256", "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d", "validation")
    if int(val.get("development_partition_size", -1)) != 974 or int(val.get("confirmation_partition_size", -1)) != 172:
        raise M16_2ConfigError("partition sizes mismatch")
    _req_eq(val, "development_membership_sha256", "f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122", "validation")
    _req_eq(val, "confirmation_partition_access", "PROHIBITED_ALREADY_CONSUMED", "validation")
    _req_eq(val, "confirmation_partition_used_for_modeling", False, "validation")
    _req_eq(val, "stage_c1", {"repeat_seed": 2027, "outer_folds": 5}, "validation")
    _req_eq(val, "stage_c2", {"repeat_seeds": [2027, 2028, 2029], "outer_folds_per_repeat": 5}, "validation")
    _req_eq(val, "stage_c2_activation_rule", "Stage C2 activated only if at least one promotion candidate passes Stage C1", "validation")

    meth = _require(config, "methodology_audit", "config")
    _req_eq(meth, "public_notebook_filename", PUBLIC_NOTEBOOK_FILENAME, "methodology_audit")
    _req_eq(meth, "public_notebook_sha256", PUBLIC_NOTEBOOK_SHA256, "methodology_audit")
    _req_true(meth, "source_notebook_unavailable_locally_use_prompt_method_specifications", "methodology_audit")
    _req_true(meth, "third_party_notebook_not_executed", "methodology_audit")
    _req_true(meth, "leaderboard_score_never_drives_candidate_selection_or_weights", "methodology_audit")
    _req_true(meth, "no_masked_code_identity_or_clinical_interpretation", "methodology_audit")

    prep = _require(config, "preprocessing", "config")
    _req_eq(prep, "primary_feature_space", "F_SHARED_TRANSFER_V2", "preprocessing")
    _req_eq(prep, "accepted_policy", "clinical_value_focused", "preprocessing")
    _req_eq(prep, "min_raw_support", 5, "preprocessing")
    _req_eq(prep, "min_encoded_support", 5, "preprocessing")
    _req_eq(prep, "scale", True, "preprocessing")
    _req_eq(prep, "rank_gaussian", {
        "applied_only_to_supported_continuous_encoded_features": True,
        "continuous_definition": "accepted preprocessor encoded kind numeric and >10 distinct values in current outer-training partition",
        "min_distinct_training_values_exclusive": DISTINCT_CONTINUOUS_MIN,
        "training_reference": "deterministic sorted training-reference empirical midrank",
        "inverse_cdf": "scipy.special.ndtri inverse standard normal CDF",
        "probability_floor": RANK_GAUSSIAN_EPS,
        "probability_ceiling": 1.0 - RANK_GAUSSIAN_EPS,
        "subsequent_scaling_training_only": True,
        "preserve_non_continuous_semantics": True,
        "validation_or_test_reference_forbidden": True,
        "fit_support_imputation_and_distribution_reference_only_on_training_partition": True,
        "constant_sparse_unseen_handling": "deterministic training-reference rank clipping, zero-std scaling guard 1e-8, unseen values via searchsorted clipped to bounds",
    }, "preprocessing.rank_gaussian")
    _req_eq(prep, "fit_on_outer_training_only", True, "preprocessing")
    _req_eq(prep, "validation_raw_features_transformed_with_clean_fitted_preprocessor", True, "preprocessing")
    _req_eq(prep, "s03_input_ablation_encoded_clean_validation_matrix", True, "preprocessing")

    kern = _require(config, "kernel_models", "config")
    _req_eq(kern, "polynomial_kernel", "K(x,z) = L(x,z) + 0.3 * L(x,z)^2 where L(x,z) = dot(x,z)/p and p is encoded feature dimension", "kernel_models")
    _req_eq(kern, "polynomial_coefficient", KERNEL_POLY_COEF, "kernel_models")
    _req_eq(kern, "linear_kernel", "L(x,z) = dot(x,z)/p", "kernel_models")
    _req_eq(kern, "centering", "training-only double centering; out-of-sample cross-kernel centered with same training reference", "kernel_models")
    _req_eq(kern, "decomposition", "deterministic eigendecomposition of centered training kernel with canonical eigenvector sign, retain eigenvalues above fixed threshold", "kernel_models")
    _req_eq(kern, "eigenvalue_threshold", KERNEL_EIGEN_THRESHOLD, "kernel_models")
    _req_eq(kern, "cox_l2", KERNEL_L2_COX, "kernel_models")
    _req_eq(kern, "ranking_l2", KERNEL_L2_RANK, "kernel_models")
    _req_eq(kern, "cox_objective", "negative Breslow partial log-likelihood normalized by observed event count plus 0.5*l2*||beta||^2", "kernel_models")
    _req_eq(kern, "ranking_objective", "mean logaddexp(0, risk_j - risk_i) over officially comparable training pairs plus 0.5*l2*||beta||^2", "kernel_models")
    _req_eq(kern, "optimizer", "scipy.optimize.minimize L-BFGS-B fixed maxiter=300 ftol=1e-12 gtol=1e-6 maxls=50", "kernel_models")
    for flag in ("training_only_kernel_centering", "out_of_sample_centering_training_reference_only",
                 "linear_kernel_controls_identical_preprocessing_loss_regularization_optimizer",
                 "breslow_and_efron_conventions_documented_and_not_conflated",
                 "no_kernel_hyperparameter_sweep", "efficient_pair_accumulation_no_pair_by_feature_materialization"):
        _req_true(kern, flag, "kernel_models")

    bal = _require(config, "balanced_ranking", "config")
    _req_eq(bal, "extends_accepted_k03_linear_transfer_ranking_without_modifying_historical_implementation", True, "balanced_ranking")
    _req_eq(bal, "feature_space", "F_SHARED_TRANSFER_V2", "balanced_ranking")
    _req_eq(bal, "preprocessing", "standard_clinical_value_focused", "balanced_ranking")
    _req_eq(bal, "pair_weight_formula", "weight_ij = 1/sqrt(degree_i*degree_j); normalized sum to one", "balanced_ranking")
    _req_eq(bal, "degree_definition", "number of comparable training pairs involving patient i as earlier event or longer survivor", "balanced_ranking")
    _req_eq(bal, "l2", BALANCED_L2, "balanced_ranking")
    _req_eq(bal, "max_iter", BALANCED_MAX_ITER, "balanced_ranking")
    _req_eq(bal, "optimizer", "L-BFGS-B ftol=1e-13 gtol=1e-8 maxls=50", "balanced_ranking")
    _req_true(bal, "objective_plus_half_l2_norm_squared", "balanced_ranking")
    _req_true(bal, "no_additional_weighting_exponents_or_scheme_search", "balanced_ranking")

    opp = _require(config, "opponent_weighted_cox", "config")
    _req_eq(opp, "feature_space", "F_SHARED_TRANSFER_V2", "opponent_weighted_cox")
    _req_eq(opp, "preprocessing", "standard_clinical_value_focused", "opponent_weighted_cox")
    _req_eq(opp, "event_weight_definition", "observed event weight proportional to number of officially comparable later-surviving opponents; normalized across observed events to sum one; zero for events without opponents", "opponent_weighted_cox")
    _req_eq(opp, "weight_application", "event contributions to Breslow partial likelihood only; risk-set membership unweighted", "opponent_weighted_cox")
    _req_eq(opp, "l2", KERNEL_L2_COX, "opponent_weighted_cox")
    _req_eq(opp, "optimizer", "L-BFGS-B fixed maxiter=300 ftol=1e-12 gtol=1e-6 maxls=50", "opponent_weighted_cox")
    _req_true(opp, "weighted_uniform_constant_weight_objective_parity_verified", "opponent_weighted_cox")

    mv = _require(config, "multiview", "config")
    _req_eq(mv, "view_definitions", list(MULTIVIEW_VIEWS), "multiview")
    _req_eq(mv, "weight_sum", 1.0, "multiview")
    _req_true(mv, "no_ecog_omission_primary_panel", "multiview")
    _req_true(mv, "same_clean_fitted_models_preprocessing_and_training_reference_ecdf_for_all_views", "multiview")
    _req_true(mv, "rebuild_view_features_through_authoritative_feature_factory", "multiview")
    _req_true(mv, "no_observation_invented_retimed_or_moved", "multiview")
    _req_true(mv, "no_validation_rerank_or_renormalization", "multiview")
    _req_true(mv, "stress_transformation_applied_first_then_five_views", "multiview")
    _req_true(mv, "coincident_views_reused", "multiview")
    _req_true(mv, "model_fingerprint_unchanged_after_multiview_inference", "multiview")

    mart = _require(config, "martingale_regression", "config")
    _req_eq(mart, "feature_space", "compact clinical_baseline + ecog (30 raw features)", "martingale_regression")
    _req_eq(mart, "preprocessing", "accepted standard clinical_value_focused fold-local", "martingale_regression")
    _req_eq(mart, "time_definition", "elapsed time from Day-99 landmark = PROGRESSDAY - 99", "martingale_regression")
    _req_eq(mart, "nelson_aalen_H", "sum over event times u <= t of d(u)/Y(u), training partition only", "martingale_regression")
    _req_eq(mart, "target", "event - H(time)", "martingale_regression")
    _req_eq(mart, "model_params", MARTINGALE_PARAMS, "martingale_regression")
    _req_true(mart, "higher_predicted_martingale_residual_is_greater_progression_risk", "martingale_regression")
    _req_true(mart, "validation_residual_targets_never_computed_for_fit_calibration_or_selection", "martingale_regression")
    _req_true(mart, "normalization_reference_training_only", "martingale_regression")

    ens = _require(config, "ensembles", "config")
    _req_eq(ens, "formula", "ensemble = (2/3) * normalized_K03 + (1/3) * normalized_new_model", "ensembles")
    _req_eq(ens, "k03_weight", 2.0 / 3.0, "ensembles")
    _req_eq(ens, "new_model_weight", 1.0 / 3.0, "ensembles")
    _req_eq(ens, "ensemble_candidates", list(ENSEMBLE_MAP.values()), "ensembles")
    _req_eq(ens, "source_map", {v: k for k, v in ENSEMBLE_MAP.items()}, "ensembles")
    _req_true(ens, "reuse_fitted_states_across_standalone_and_ensemble_evaluations", "ensembles")
    _req_true(ens, "all_normalization_references_real_outer_training_only", "ensembles")
    _req_true(ens, "no_weight_search", "ensembles")

    panel = _require(config, "candidate_panel", "config")
    if not isinstance(panel, list) or tuple(r.get("candidate_id") for r in panel) != PANEL_ORDER:
        raise M16_2ConfigError("candidate panel order mismatch")
    if len(panel) != 16:
        raise M16_2ConfigError("panel must contain exactly 16 rows")
    for r in panel:
        cid = r["candidate_id"]
        if cid == REFERENCE_ID:
            if r.get("role") != "reference" or r.get("matched_control") is not None:
                raise M16_2ConfigError("REF row mismatch")
        elif cid in CONTROL_IDS:
            if r.get("role") != "matched_methodological_control" or r.get("matched_control") is not None:
                raise M16_2ConfigError(f"control row mismatch: {cid}")
        else:
            if r.get("role") != "candidate" or r.get("matched_control") != MATCHED_CONTROL[cid]:
                raise M16_2ConfigError(f"candidate row mismatch: {cid}")
    _req_eq(config, "promotion_candidate_ids", list(PROMOTION_CANDIDATE_IDS), "config")

    ev = _require(config, "evaluation", "config")
    c1 = _require(ev, "stage_c1_rules", "evaluation")
    _req_eq(c1, "repeat_seed", 2027, "stage_c1_rules")
    _req_eq(c1, "outer_folds", 5, "stage_c1_rules")
    _req_eq(c1, "nonnegative_fold_delta_tolerance", 1e-12, "stage_c1_rules")
    _req_eq(c1, "clean_route", {
        "clean_delta_vs_k03_min": 0.001,
        "minimum_nonnegative_folds_vs_k03": 4,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "evaluation.stage_c1_rules.clean_route")
    _req_eq(c1, "robustness_route", {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "evaluation.stage_c1_rules.robustness_route")
    _req_eq(c1, "if_no_promotion_candidate_passes", "close after Stage C1; do not activate Stage C2", "stage_c1_rules")
    c2 = _require(ev, "stage_c2_rules", "evaluation")
    _req_eq(c2, "evaluated_rows", ["stage_c1_qualified_candidates", "their_matched_controls", "REF_K03"], "stage_c2_rules")
    _req_eq(c2, "route_a", {
        "clean_delta_vs_k03_min": 0.003,
        "worst_robustness_delta_vs_k03_min": -0.003,
        "mean_robustness_delta_vs_k03_min": -0.001,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "evaluation.stage_c2_rules.route_a")
    _req_eq(c2, "route_b", {
        "worst_frozen_robustness_delta_vs_k03_min": 0.005,
        "clean_delta_vs_k03_min": -0.002,
        "worst_schedule_delta_vs_k03_min": -0.004,
        "mean_schedule_delta_vs_k03_min": -0.001,
    }, "evaluation.stage_c2_rules.route_b")
    _req_true(c2, "no_automatic_promotion", "stage_c2_rules")
    _req_true(c2, "qualified_candidates_only", "stage_c2_rules")
    boot = _require(ev, "bootstrap", "evaluation")
    _req_eq(boot, "n_resamples", BOOTSTRAP_RESAMPLES, "evaluation.bootstrap")
    _req_eq(boot, "seed", BOOTSTRAP_SEED, "evaluation.bootstrap")
    for flag in ("fixed_oof_predictions", "common_patient_weights", "frequencies_not_posterior_probabilities"):
        _req_true(boot, flag, "evaluation.bootstrap")
    for flag in ("exploratory_registry_development_evidence_only", "no_confirmation_rescoring_or_trial_performance_claim",
                 "matched_control_comparisons_diagnostic_not_promotion_candidates",
                 "accepted_stage_c1_progression_rules_copied_exactly_and_verified_before_execution"):
        _req_true(ev, flag, "evaluation")

    sc = _require(config, "scenarios", "config")
    _req_eq(sc, "frozen_robustness", list(FROZEN_ROBUSTNESS_SCENARIOS), "scenarios")
    _req_eq(sc, "feature_block_dropout", list(FEATURE_BLOCK_DROPOUT_STRESSES), "scenarios")
    _req_eq(sc, "schedule", list(FROZEN_SCHEDULE_SCENARIOS), "scenarios")
    for flag in ("outcomes_unchanged", "clean_fitted_states_reused_for_stress", "validation_only_stress_evaluation",
                 "no_fabricated_observations", "no_retraining_during_validation_stress_evaluation"):
        _req_true(sc, flag, "scenarios")

    dec = _require(config, "decision_contract", "config")
    _req_eq(dec, "allowed_stop_conditions", list(ALLOWED_STOP_CONDITIONS), "decision_contract")
    _req_eq(dec, "stop_condition_mapping", STOP_CONDITION_MAPPING, "decision_contract")
    for flag in ("no_automatic_promotion", "no_m17a_expansion_notebook_refit_confirmation_or_submission"):
        _req_true(dec, flag, "decision_contract")

    _req_eq(config, "expected_k03_reference", EXPECTED_K03_REFERENCE, "config")
    _req_eq(config, "expected_deliverables", list(EXPECTED_DELIVERABLES), "config")
    ref = _require(config, "reference_k03", "config")
    _req_eq(ref, "config_path", "configs/k03_calibration.json", "reference_k03")
    _req_eq(ref, "config_sha256", "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4", "reference_k03")
    _req_eq(ref, "component_order", list(K03_COMPONENTS), "reference_k03")
    _req_eq(ref, "component_m7_candidate_ids", K03_COMPONENT_M7_IDS, "reference_k03")
    _req_eq(ref, "m7_checkpoint_root", "artifacts/m7/m7-33d263d3d59c027d", "reference_k03")
    _req_eq(ref, "m7_experiment_fingerprint", "33d263d3d59c027dbdb6e7a5fbdfab517ceeae0d5851f2de7a85a1807dbe2fb5", "reference_k03")
    _req_eq(ref, "m7_checkpoint_schema", "m7-fold-checkpoint-v1", "reference_k03")
    _req_eq(ref, "expected_component_checkpoints", 45, "reference_k03")
    _req_eq(ref, "expected_schedule_caches", 15, "reference_k03")
    _req_eq(ref, "k03_schedule_cache_root", "artifacts/m9_1/k03_schedule", "reference_k03")
    _req_eq(ref, "k03_schedule_schema", "m9-k03-schedule-fold-v1", "reference_k03")
    _req_eq(ref, "m9_reference_config_sha256", "1c78a554e059989dff8b347e7c3f1f2d4dadef93f2552b11383de70b12ce4de4", "reference_k03")

    integ = _require(config, "integrity_requirements", "config")
    if not isinstance(integ.get("preserved_tracked_files_sha256"), dict) or len(integ["preserved_tracked_files_sha256"]) < 650:
        raise M16_2ConfigError("protected tracked baseline incomplete")
    if not isinstance(integ.get("raw_csv_files_sha256"), dict) or len(integ["raw_csv_files_sha256"]) != 19:
        raise M16_2ConfigError("raw csv baseline incomplete")
    if not isinstance(integ.get("m16_1_reports_sha256"), dict) or len(integ["m16_1_reports_sha256"]) < 9:
        raise M16_2ConfigError("M16.1 reports baseline incomplete")
    for key, val in (
        ("m16_1_config_sha256", "cc2e35f688b7d2b20031f8f7db6ce105d549d6d1e75c1c8d3443d7b098ac2fa7"),
        ("m3_config_sha256", "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"),
        ("m8c_config_sha256", "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a"),
    ):
        if integ.get(key) != val:
            raise M16_2ConfigError(f"{key} mismatch")


def load_m16_2_config(config_or_path: str | Path | Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(config_or_path, Mapping):
        config = dict(config_or_path)
        config_sha = sha256_text(compact_canonical_json(config))
    else:
        path = Path(config_or_path)
        if not path.is_file():
            raise M16_2ConfigError(f"M16.2 configuration not found: {path}")
        raw = path.read_bytes()
        config_sha = sha256_bytes(raw)
        try:
            config = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise M16_2ConfigError("M16.2 configuration is not valid JSON") from exc
    validate_m16_2_config(config)
    return config, config_sha
