from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m8b.config import (
    M8B_KAGGLE_ADDITIONAL_DEPENDENCIES,
    M8B_RUNTIME_PROFILE_ID,
    M8BConfigError,
    candidate_by_id,
    load_m8b_config,
    select_stage_candidates,
)
from novartis_pfs.m8b.native_survival import (
    NativeSurvivalError,
    assign_time_bins,
    build_block_layout,
    comparable_pair_mask,
    compute_block_presence_masks,
    discrete_time_negative_log_likelihood_numpy,
    discrete_time_objective_numpy,
    encoded_column_block_map,
    pairwise_ranking_loss_numpy,
    predict_rmst_from_hazards_numpy,
    risk_from_interval_hazards_numpy,
)
from novartis_pfs.m8b.runtime import (
    M8BRuntimeError,
    assert_research_path_allowed,
    parse_version_tuple,
    resolve_competition_data_root,
    run_fresh_process_import_diagnostics,
    sha256_file,
    split_version_local_suffix,
    validate_training_only_data_root,
    verify_checkpoint_file,
    verify_runtime_dependencies,
    verify_torch_cuda_tensor_execution,
    version_satisfies,
)
from novartis_pfs.m8b.targets import (
    M8BTargetError,
    add_one_validation_pseudo_targets,
    build_candidate_pseudo_targets,
    build_partition_local_pseudo_targets,
    cross_fitted_ipcw_rmst_estimator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m8b_gpu_research.json"


def _cfg():
    return load_m8b_config(CONFIG_PATH)


def test_m8b_config_locks_scope_frozen_validation_and_candidates() -> None:
    cfg, sha = _cfg()
    assert len(sha) == 64
    assert cfg["schema_version"] == "m8b-gpu-research-config-v1"
    assert cfg["milestone"] == "M8B.1"
    assert cfg["starting_checkpoint"] == "d4d9b300bf73448ab7defeb9762c6d48b1520081"
    assert "K03" in cfg["scope"]
    ext = cfg["owner_reported_external_evaluation"]
    assert ext["k03_public_score"] == 0.7 and ext["k03_public_leaderboard_position"] == 2068
    assert ext["public_scores_never_used_for_hyperparameter_optimization"] is True
    k03 = cfg["k03_reference"]
    assert k03["config_sha256"] == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert k03["clean_primary_c_index_reference"] == pytest.approx(0.649927529242, abs=1e-12)
    assert k03["worst_stressed_c_index_reference"] == pytest.approx(0.642222758886, abs=1e-12)
    assert k03["mean_stressed_c_index_reference"] == pytest.approx(0.647185483631, abs=1e-12)
    val = cfg["validation"]
    assert val["development_partition_size"] == 974 and val["confirmation_partition_size"] == 172
    assert len(val["outer_fold_sha256"]) == 15
    assert val["confirmation_partition_used_for_modeling"] is False
    assert val["test_data_access_prohibited"] is True
    assert val["stage_b"]["repeat_seed"] == 2027 and val["stage_b"]["outer_folds"] == [0, 1, 2, 3, 4]
    assert val["stage_c"]["repeat_seeds"] == [2027, 2028, 2029]
    assert len(val["stage_d"]["scenarios"]) == 13
    pseudo = cfg["pseudo_observation_adaptation"]
    assert pseudo["horizons_days"] == [365, 730, 1095]
    assert pseudo["priority_horizons_days" if "priority_horizons_days" in pseudo else "prioritized_horizons_days"] == [730, 1095, 365]
    assert "never clip" in pseudo["clipping"]
    assert pseudo["ipcw_alternative"]["adopted_as_default"] is False
    assert "positivity" in pseudo["ipcw_alternative"]

    cands = {c["candidate_id"]: c for c in cfg["candidates"]}
    assert len(cands) == 22
    assert sum(1 for c in cfg["candidates"] if c["included_in_gpu_notebook"]) == 14
    assert sum(1 for c in cfg["candidates"] if not c["included_in_gpu_notebook"]) == 8
    excluded = {c["candidate_id"]: c for c in cfg["excluded_candidate_configurations"]}
    assert set(excluded) == {
        "MITRA_V2_ZEROSHOT_RMST730_COMPACT",
        "MITRA_V2_ZEROSHOT_RMST730_TRANSFER",
        "MITRA_V2_ENSEMBLE_ZS_BAGGED_RMST730_COMPACT",
    }
    assert not (set(excluded) & set(cands))
    for ex in excluded.values():
        assert ex["execution_enabled"] is False and "EXCLUDED" in ex["status"]
        assert ex["investigation_ref"] == "mitra_zero_shot_investigation"
    inv = cfg["mitra_zero_shot_investigation"]
    assert "CONFIRMED_UPSTREAM" in inv["status"]
    assert sorted(inv["excluded_candidate_ids"]) == sorted(excluded)
    assert inv["active_unrelated_candidates_continue"] is True
    assert len(inv["verified_root_cause"]) >= 3
    for cid in (
        "MITRA_V2_FINETUNE_SHORT_RMST730_COMPACT",
        "MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT",
        "TABICL_V2_PSEUDO_RMST730_COMPACT",
        "TABICL_V2_PSEUDO_RMST730_COMPACT_E16",
        "TABICL_V2_PSEUDO_RMST730_COMPACT_E32",
        "TABICL_V2_PSEUDO_RMST730_TRANSFER_E8",
        "TABICL_V2_FINETUNE_RMST730_COMPACT",
        "TABICL_V2_FINETUNE_BAGGED_RMST730_COMPACT",
        "TABICL_V2_FINETUNE_RMST730_TRANSFER",
        "TABICL_V2_PSEUDO_RMST365_COMPACT_E8",
        "TABICL_V2_PSEUDO_RMST1095_COMPACT_E8",
        "TABICL_V2_FINETUNE_RMST1095_COMPACT",
        "NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER",
        "NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER_RANK",
        "CPU_CATBOOST_COX_COMPACT",
        "CPU_CATBOOST_AFT_TRANSFER",
        "CPU_RANDOM_SURVIVAL_FOREST_COMPACT",
        "CPU_EXTRA_SURVIVAL_TREES_TRANSFER",
    ):
        assert cid in cands, cid
    assert cands["TABICL_V2_PSEUDO_RMST730_COMPACT"]["model_config"]["n_estimators"] == 8
    assert cands["TABICL_V2_PSEUDO_RMST730_COMPACT"]["model_config"]["device"] == "cuda"
    assert cands["TABICL_V2_PSEUDO_RMST730_COMPACT"]["m8a_reference_config"] is True
    assert cands["MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT"]["model_config"]["num_bag_folds"] == 8
    assert cands["NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER_RANK"]["model_config"]["pairwise_rank_lambda"] == 0.1
    assert cands["CPU_CATBOOST_COX_COMPACT"]["included_in_gpu_notebook"] is False
    for c in cfg["candidates"]:
        if c["included_in_gpu_notebook"]:
            assert c["device"] == "cuda" and c["model_config"]["allow_auto_download"] is False
        else:
            assert c["device"] == "cpu" and c["execution_scope"] == "local_cpu_isolated"

    for blocked in ("tabpfn_3_5", "tabpfn_3_5_fast", "tabpfn_v2_fallback", "tabfm", "tabdpt"):
        assert "BLOCKED" in cfg["model_compliance"][blocked]["status"]
        assert cfg["model_compliance"][blocked]["execution_enabled"] is False
        assert cfg["model_compliance"][blocked]["owner_approval_required"] is True
    for bc in cfg["blocked_candidate_configurations"]:
        assert bc["execution_enabled"] is False
        assert bc["model_config"]["allow_auto_download"] is False
    assert cfg["asset_pins"]["mitra_v2"]["checkpoint_sha256"] == "8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c"
    assert cfg["asset_pins"]["mitra_v2"]["config_sha256"] == "f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6"
    assert cfg["asset_pins"]["tabicl_v2"]["checkpoint_sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    dep = cfg["gpu_runtime_dependencies"]
    assert dep["runtime_profile_id"] == M8B_RUNTIME_PROFILE_ID
    assert dep["runtime_profile_version"] == "1.0"
    assert dep["python_requires"] == ">=3.13,<3.14"
    assert dep["native_runtime_packages"] == {
        "numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3",
        "scikit-learn": "1.6.1", "torch": "2.11.0+cu130",
    }
    assert dep["additional_packages"] == {
        "mitra-finetune": "0.3.0", "autogluon.tabular": "1.6.4",
        "tabarena": "0.1.0", "tabicl": "2.2.1", "lifelines": "0.30.3",
    }
    assert tuple(dep["additional_kaggle_install_dependencies"]) == M8B_KAGGLE_ADDITIONAL_DEPENDENCIES
    assert "kaggle_install_dependencies" not in dep
    assert dep["pinned_packages"]["torch"] == "2.11.0+cu130"
    assert dep["pinned_packages"]["numpy"] == "2.1.3"
    assert dep["pinned_packages"]["lifelines"] == "0.30.3"
    assert dep["kaggle_native_package_reinstall_prohibited"] is True
    assert dep["torch_cuda_build_policy"]["local_version_suffix"] == "+cu130"
    assert dep["torch_cuda_build_policy"]["allow_base_version_without_suffix"] is False
    assert dep["torch_cuda_build_policy"]["requires_bf16"] is False
    assert dep["target_gpu_hardware"]["name"] == "NVIDIA Tesla T4"
    assert dep["target_gpu_hardware"]["minimum_compute_capability"] == [7, 5]
    assert dep["fresh_process_import_diagnostics"]["enabled"] is True
    assert dep["local_research_environment_preserved"]["packages"]["numpy"] == "2.5.5"
    assert dep["local_research_environment_preserved"]["preserved_unchanged"] is True
    assert dep["compatibility_evidence"]["resolution_status"] == "CLEAN_NO_CONFLICTS"
    assert dep["blocked_packages_not_installed"] == {"tabpfn": None, "tabfm": None, "tabdpt": None}
    assert cfg["gpu_runtime"]["no_submission_output"] is True
    assert cfg["gpu_runtime"]["default_kaggle_competition_data_root"] == "/kaggle/input/competitions/novartis-breastcancer"
    assert cfg["gpu_runtime"]["kaggle_competition_data_root_aliases"] == []
    assert cfg["gpu_runtime"]["default_kaggle_model_source_root"] == "/kaggle/input/datasets/procton/m8b-approved-models"
    assert cfg["gpu_runtime"]["model_source_root_override_env"] == "M8B_MODEL_SOURCE_ROOT"
    assert cfg["gpu_runtime"]["default_kaggle_model_root"] == "/kaggle/working/m8b-approved-models"
    assert cfg["gpu_runtime"]["model_workspace_root_override_env"] == "M8B_MODEL_WORKSPACE_ROOT"
    assert cfg["gpu_runtime"]["model_root_override_env"] == "M8B_MODEL_ROOT"
    assert cfg["gpu_runtime"]["model_asset_resolution_policy"]["symlink_only"] is True
    assert cfg["gpu_runtime"]["model_asset_resolution_policy"]["blocked_models_ignored"] is True
    assert cfg["reports"]["model_asset_resolution"] == "reports/M8B_1c_model_asset_resolution.md"
    gates = cfg["gpu_runtime"]["stage_gates"]
    assert gates["stage_b_screen"]["requires_successful_applicable_gpu_preflight"] is True
    for ph in ("stage_c_validation", "stage_d_robustness"):
        assert gates[ph]["requires_explicit_authorization"] is True
        assert gates[ph]["requires_stage_b_review"] is True
        assert gates[ph]["authorization_reference_env"] == "M8B_AUTHORIZATION_REFERENCE"
    assert cfg["validation"]["stage_d"]["clean_refit_prediction_max_abs_tolerance"] == 1e-3
    assert cfg["validation"]["stage_d"]["clean_refit_ranking_spearman_min"] == 0.999
    assert "deterministic_refit" in cfg["validation"]["stage_d"]["prediction_state_strategy"] or "deterministic per-component refit" in cfg["validation"]["stage_d"]["prediction_state_strategy"]
    assert cfg["gpu_runtime"]["require_cuda_for_research_notebooks"] is True
    assert cfg["result_bundle"]["private_oof_default"] is False
    assert len(select_stage_candidates(cfg, "stage_b_screen")) == 14
    assert len(select_stage_candidates(cfg, "stage_c_validation")) == 8
    assert len(select_stage_candidates(cfg, "stage_d_robustness")) == 7
    assert all(c["candidate_id"] not in excluded for c in select_stage_candidates(cfg, "stage_b_screen"))
    preflight_policy = cfg["gpu_runtime"]["preflight_execution_policy"]
    assert preflight_policy["gpu_only_preflight"] is True
    assert preflight_policy["independent_cpu_foundation_training_removed"] is True
    assert preflight_policy["cpu_gpu_training_parity_status"] == "NOT_EVALUATED_GPU_ONLY"
    assert preflight_policy["candidate_level_results"] is True
    assert preflight_policy["retrain_ensemble_components_solely_for_deterministic_aggregation"] is False
    assert preflight_policy["admit_unverified_blocked_or_failed_candidates"] is False
    accelerated = cfg["gpu_runtime"]["accelerated_screening_policy"]
    assert accelerated["first_frozen_fold_first"] is True
    assert accelerated["persist_first_fold_result_and_resource_measurements"] is True
    assert accelerated["assess_runtime_feasibility_after_first_fold"] is True
    native_policy = cfg["gpu_runtime"]["native_survival_preflight_policy"]
    assert native_policy["standardized_lifecycle_metadata_key"] == "fit_predict_lifecycle"
    assert native_policy["same_fitted_state_cpu_gpu_inference_parity_required"] is True
    assert native_policy["independent_cross_device_training_sensitivity_status"] == "NOT_EVALUATED_GPU_ONLY"
    assert cfg["reports"]["accelerated_gpu_research"] == "reports/M8B_1d_accelerated_gpu_research.md"


def test_m8b_config_rejects_contract_mutations() -> None:
    cfg, _ = _cfg()
    mutations = []
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["k03_reference"]["clean_primary_c_index_reference"] = 0.7; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["development_partition_size"] = 973; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["confirmation_partition_size"] = 171; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["confirmation_partition_used_for_modeling"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["test_data_access_prohibited"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["outer_fold_sha256"].pop("2027:0"); mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_b"]["repeat_seed"] = 2028; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["scenarios"] = c["validation"]["stage_d"]["scenarios"][:-1]; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["preprocessing_refit_on_stress"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["pseudo_observation_adaptation"]["horizons_days"] = [365, 730]; mutations.append(c)
    c = copy.deepcopy(cfg); c["pseudo_observation_adaptation"]["clipping"] = "clip"; mutations.append(c)
    c = copy.deepcopy(cfg); c["pseudo_observation_adaptation"]["ipcw_alternative"]["adopted_as_default"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["model_compliance"]["tabpfn_3_5"]["execution_enabled"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["model_compliance"]["tabfm"]["execution_enabled"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["blocked_candidate_configurations"][0]["execution_enabled"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["asset_pins"]["mitra_v2"]["checkpoint_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["asset_pins"]["tabicl_v2"]["checkpoint_size_bytes"] = 1; mutations.append(c)
    c = copy.deepcopy(cfg); next(x for x in c["candidates"] if x["candidate_id"] == "TABICL_V2_PSEUDO_RMST730_COMPACT")["model_config"]["allow_auto_download"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); next(x for x in c["candidates"] if x["candidate_id"] == "MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT")["device"] = "cpu"; mutations.append(c)
    c = copy.deepcopy(cfg); next(x for x in c["candidates"] if x["candidate_id"] == "NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER")["feature_representation"] = "compact_encoded"; mutations.append(c)
    c = copy.deepcopy(cfg); c["blocked_candidate_configurations"].append(copy.deepcopy(next(x for x in c["candidates"] if x["candidate_id"] == "MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT"))); mutations.append(c)
    c = copy.deepcopy(cfg); c["candidates"].append(copy.deepcopy(c["excluded_candidate_configurations"][0])); next(x for x in c["candidates"] if x["candidate_id"] == "MITRA_V2_ZEROSHOT_RMST730_COMPACT")["execution_enabled"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["excluded_candidate_configurations"][0]["execution_enabled"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["excluded_candidate_configurations"].pop(); mutations.append(c)
    c = copy.deepcopy(cfg); c["mitra_zero_shot_investigation"]["active_unrelated_candidates_continue"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["preflight_execution_policy"]["gpu_only_preflight"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["preflight_execution_policy"]["cpu_gpu_training_parity_status"] = "PASS"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["preflight_execution_policy"]["retrain_ensemble_components_solely_for_deterministic_aggregation"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["accelerated_screening_policy"]["first_frozen_fold_first"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["native_survival_preflight_policy"]["same_fitted_state_cpu_gpu_inference_parity_required"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["no_runtime_pip_install"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["allow_cpu_fallback_for_gpu_notebooks"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["default_kaggle_competition_data_root"] = "/tmp/other"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["default_kaggle_competition_data_root"] = "/kaggle/input/competitions/novartisbreastcancer"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["kaggle_competition_data_root_aliases"] = ["/kaggle/input/competitions/novartisbreastcancer"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["default_kaggle_model_source_root"] = "/kaggle/input/m8b-approved-models"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["model_source_root_override_env"] = "M8B_MODEL_ROOT"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["default_kaggle_model_root"] = "/kaggle/input/datasets/procton/m8b-approved-models"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["model_workspace_root_override_env"] = "M8B_MODEL_ROOT"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["model_root_override_env"] = "M8B_MODEL_SOURCE_ROOT"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["model_asset_resolution_policy"]["symlink_only"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["model_asset_resolution_policy"]["blocked_models_ignored"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["model_asset_resolution_policy"]["reject_conflicting_destinations"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["model_asset_resolution_policy"]["never_modify_source_directory"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"]["stage_b_screen"]["requires_successful_applicable_gpu_preflight"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"]["stage_c_validation"]["requires_explicit_authorization"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"]["stage_d_robustness"]["requires_stage_b_review"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"].pop("stage_a_preflight"); mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["clean_refit_prediction_max_abs_tolerance"] = 0.0; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["clean_refit_ranking_spearman_min"] = 1.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["prediction_state_strategy"] = "checkpoint reuse only"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["additional_kaggle_install_dependencies"] = c["gpu_runtime_dependencies"]["additional_kaggle_install_dependencies"][:-1]; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["additional_kaggle_install_dependencies"].append("torch==2.11.0+cu130"); mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["kaggle_install_dependencies"] = list(c["gpu_runtime_dependencies"]["additional_kaggle_install_dependencies"]); mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["pinned_packages"]["torch"] = "2.16.0"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["pinned_packages"]["torch"] = "2.11.0"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["native_runtime_packages"]["numpy"] = "2.5.5"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["native_runtime_packages"]["scipy"] = "1.18.1"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["runtime_profile_id"] = "other-profile"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["runtime_profile_version"] = "2.0"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["python_requires"] = ">=3.11,<3.14"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["additional_packages"]["mitra-finetune"] = "0.2.0"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["kaggle_native_package_reinstall_prohibited"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["torch_cuda_build_policy"]["local_version_suffix"] = "+cu129"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["torch_cuda_build_policy"]["allow_base_version_without_suffix"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["torch_cuda_build_policy"]["requires_bf16"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["target_gpu_hardware"]["requires_flash_attention"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["fresh_process_import_diagnostics"]["enabled"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["modules_without_exposed_version"] = ["tabicl"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["local_research_environment_preserved"]["preserved_unchanged"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["compatibility_evidence"]["resolution_status"] = "UNRESOLVED"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["blocked_packages_not_installed"] = {}; mutations.append(c)
    c = copy.deepcopy(cfg); c["result_bundle"]["private_oof_default"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["notebooks"]["preflight"]["path"] = "notebooks/preflight.ipynb"; mutations.append(c)
    c = copy.deepcopy(cfg); c["notebooks"]["plain_readable_python_cells"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["reports"]["readiness"] = "reports/other.md"; mutations.append(c)
    for mutated in mutations:
        with pytest.raises(M8BConfigError):
            load_m8b_config(mutated)


def test_runtime_paths_checkpoints_dependencies_and_guard(tmp_path: Path) -> None:
    # Training-only root validation succeeds even when no test files exist at all.
    root = tmp_path / "train_only_root"
    (root / "train").mkdir(parents=True)
    (root / "train.csv").write_text("USUBJID,PROGRESS,PROGRESSDAY\n", encoding="utf-8")
    for table in ("ECG", "ECOG", "VS", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"):
        (root / "train" / f"{table}.csv").write_text("USUBJID\n", encoding="utf-8")
    assert validate_training_only_data_root(root) == root.resolve()
    info = resolve_competition_data_root(environ={"M8B_DATA_ROOT": str(root)})
    assert info["source"] == "environment_override:M8B_DATA_ROOT"
    assert info["test_paths_accessed"] is False
    info_default = resolve_competition_data_root(environ={}, default_root=str(root), alternate_roots=())
    assert info_default["source"] == "explicit_default_root"
    with pytest.raises(M8BRuntimeError):
        resolve_competition_data_root(environ={}, default_root=str(tmp_path / "missing"), alternate_roots=())
    import inspect
    from novartis_pfs.m8b import runtime as runtime_module
    assert inspect.signature(runtime_module.resolve_competition_data_root).parameters["default_root"].default == "/kaggle/input/competitions/novartis-breastcancer"
    with pytest.raises(M8BRuntimeError):
        validate_training_only_data_root(tmp_path / "absent")
    # Guard rejects hidden-test paths without reading them.
    for forbidden in (root / "test.csv", root / "test" / "ECG.csv"):
        with pytest.raises(M8BRuntimeError):
            assert_research_path_allowed(forbidden, root)
    assert assert_research_path_allowed(root / "train.csv", root) == (root / "train.csv").resolve()

    # Version parsing/satisfaction.
    assert parse_version_tuple("3.13.7") == (3, 13, 7)
    assert version_satisfies("3.13.7", ">=3.11,<3.14")
    assert not version_satisfies("3.14.0", ">=3.11,<3.14")
    assert not version_satisfies("3.10.9", ">=3.11,<3.14")
    with pytest.raises(M8BRuntimeError):
        version_satisfies("3.13.7", "~=3.12")

    assert split_version_local_suffix("2.11.0+cu130") == ("2.11.0", "+cu130")
    assert split_version_local_suffix("2.11.0") == ("2.11.0", "")
    assert parse_version_tuple("3.13.7") == (3, 13, 7)
    assert version_satisfies("3.13.7", ">=3.13,<3.14")
    assert not version_satisfies("3.14.0", ">=3.13,<3.14")
    assert not version_satisfies("3.12.12", ">=3.13,<3.14")
    with pytest.raises(M8BRuntimeError):
        version_satisfies("3.13.7", "~=3.12")

    cfg, _cfg_sha = _cfg()
    dep = cfg["gpu_runtime_dependencies"]
    pins = dict(dep["pinned_packages"])
    dist_versions = dict(pins)
    mod_versions = dict(pins)
    for unexposed in dep["modules_without_exposed_version"]:
        mod_versions[unexposed] = None
    tensor_exec = {
        "status": "PASS", "cuda_available": True, "tensor_execution_passed": True,
        "device_name": "Tesla T4", "compute_capability": [7, 5],
        "total_memory_bytes": 16 * 1024**3,
        "torch_version": "2.11.0+cu130", "torch_cuda_version": "13.0",
        "bf16_supported_by_runtime": False,
    }
    fresh_diag = {
        "status": "PASS", "returncode": 0, "python_version": "3.13.7",
        "distribution_metadata_versions": dict(dist_versions),
        "imported_module_versions": dict(mod_versions),
        "module_imports": {m: True for m in dep["required_import_modules"]},
        "module_import_errors": {}, "distribution_metadata_errors": {},
        "cuda_available": True, "torch_cuda_version": "13.0",
        "torch_cuda_tensor_execution": dict(tensor_exec),
        "offline_env_enforced": True, "helper_wall_seconds": 0.25,
    }
    profile_kwargs = dict(
        runtime_profile_id=dep["runtime_profile_id"],
        pinned_packages=pins,
        python_requires=dep["python_requires"],
        python_version="3.13.7",
        distribution_versions=dist_versions,
        module_versions=mod_versions,
        module_version_probes=dep["module_version_probes"],
        modules_without_exposed_version=dep["modules_without_exposed_version"],
        torch_cuda_build_policy=dep["torch_cuda_build_policy"],
        torch_cuda_version="13.0",
        cuda_tensor_execution=tensor_exec,
        fresh_process_diagnostics=fresh_diag,
        target_gpu_hardware=dep["target_gpu_hardware"],
        gpu_compute_capability=[7, 5],
        gpu_total_memory_bytes=16 * 1024**3,
        gpu_bf16_supported_by_runtime=False,
        require_gpu=True,
        torch_cuda_available=True,
        gpu_name="Tesla T4",
    )
    res = verify_runtime_dependencies(**profile_kwargs)
    assert res["status"] == "PASS"
    assert res["distribution_metadata_verified"] is True
    assert res["imported_module_versions_verified"] is True
    assert res["distribution_metadata_versions"] == pins
    assert res["imported_module_versions"]["numpy"] == "2.1.3"
    assert res["imported_module_versions"]["tabicl"] is None
    assert res["module_version_checks"]["tabicl"]["status"] == "NOT_EXPOSED_DISTRIBUTION_METADATA_ONLY"
    assert res["module_version_checks"]["tabarena"]["status"] == "NOT_EXPOSED_DISTRIBUTION_METADATA_ONLY"
    assert res["module_version_checks"]["torch"]["torch_cuda_build_suffix_verified"] is True
    assert res["torch_cuda_build_verification"]["status"] == "CONFIGURED_EXACT_BASE_AND_LOCAL_SUFFIX"
    assert res["gpu_tensor_execution"]["tensor_execution_passed"] is True
    assert res["gpu_compatibility"]["tesla_t4_or_newer_compatible"] is True
    assert res["gpu_compatibility"]["bf16_supported_by_runtime"] is False
    assert res["gpu_compatibility"]["bf16_not_required"] is True
    assert res["fresh_process_diagnostics"]["status"] == "PASS"
    assert res["fresh_process_diagnostics"]["cuda_tensor_execution_passed"] is True
    assert res["runtime_install_commands_present"] is False
    assert res["internet_required"] is False

    # Distribution metadata mismatch is reported separately from imported module version checks.
    bad = copy.deepcopy(profile_kwargs); bad["distribution_versions"]["numpy"] = "2.5.5"
    with pytest.raises(M8BRuntimeError, match="distribution metadata.*numpy"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["module_versions"]["scipy"] = "1.18.1"
    with pytest.raises(M8BRuntimeError, match="imported module __version__.*scipy"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["module_versions"]["numpy"] = None
    with pytest.raises(M8BRuntimeError, match="Missing required imported module __version__"):
        verify_runtime_dependencies(**bad)
    # Distribution mismatch must not be hidden by matching imported module version.
    bad = copy.deepcopy(profile_kwargs); bad["distribution_versions"]["pandas"] = "2.9.9"
    with pytest.raises(M8BRuntimeError, match="distribution metadata.*pandas"):
        verify_runtime_dependencies(**bad)

    # Torch CUDA build suffix/base policy is explicit and strict for metadata and module versions.
    for mutated_versions, match in (
        (("distribution_versions", "torch", "2.11.0"), "Torch CUDA build suffix missing in installed distribution metadata"),
        (("distribution_versions", "torch", "2.11.0+cu129"), "Torch CUDA build suffix mismatch in installed distribution metadata"),
        (("distribution_versions", "torch", "2.10.0+cu130"), "Torch base version mismatch in installed distribution metadata"),
        (("module_versions", "torch", "2.11.0"), "Torch CUDA build suffix missing in in-process imported module __version__"),
        (("module_versions", "torch", "2.11.0+cu128"), "Torch CUDA build suffix mismatch in in-process imported module __version__"),
    ):
        bad = copy.deepcopy(profile_kwargs)
        container = bad[mutated_versions[0]]
        container[mutated_versions[1]] = mutated_versions[2]
        with pytest.raises(M8BRuntimeError, match=match):
            verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["torch_cuda_version"] = "12.8"
    with pytest.raises(M8BRuntimeError, match="Torch CUDA runtime version mismatch"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["torch_cuda_available"] = False
    with pytest.raises(M8BRuntimeError, match="CUDA GPU required"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["cuda_tensor_execution"] = None
    with pytest.raises(M8BRuntimeError, match="CUDA GPU tensor execution verification result is required"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["cuda_tensor_execution"] = {**tensor_exec, "status": "FAILED", "tensor_execution_passed": False}
    with pytest.raises(M8BRuntimeError, match="CUDA GPU tensor execution verification failed"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["gpu_compute_capability"] = [7, 0]
    with pytest.raises(M8BRuntimeError, match="below target minimum"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["python_version"] = "3.12.12"
    with pytest.raises(M8BRuntimeError, match="Python 3.12.12 does not satisfy"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs); bad["fresh_process_diagnostics"] = {**fresh_diag, "status": "FAILED", "error": "numpy import failed"}
    with pytest.raises(M8BRuntimeError, match="Fresh-process import diagnostics failed"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs)
    bad["fresh_process_diagnostics"] = copy.deepcopy(fresh_diag)
    bad["fresh_process_diagnostics"]["distribution_metadata_versions"]["numpy"] = "2.5.5"
    with pytest.raises(M8BRuntimeError, match="fresh-process distribution metadata.*numpy"):
        verify_runtime_dependencies(**bad)
    bad = copy.deepcopy(profile_kwargs)
    bad["fresh_process_diagnostics"] = copy.deepcopy(fresh_diag)
    bad["fresh_process_diagnostics"]["module_import_errors"] = {"tabicl": "ImportError"}
    with pytest.raises(M8BRuntimeError, match="Fresh-process module import"):
        verify_runtime_dependencies(**bad)
    # Non-GPU verification path remains supported for local subset tests.
    local_pins = {"numpy": np.__version__, "pandas": pd.__version__}
    local_res = verify_runtime_dependencies(
        pinned_packages=local_pins, python_requires=">=3.13,<3.14", python_version="3.13.7",
        distribution_versions=dict(local_pins), module_versions=dict(local_pins),
        module_version_probes={"numpy": "numpy", "pandas": "pandas"},
        require_gpu=False, torch_cuda_available=False,
    )
    assert local_res["status"] == "PASS" and local_res["gpu_tensor_execution"] is None
    with pytest.raises(M8BRuntimeError):
        verify_runtime_dependencies(
            pinned_packages={"numpy": "9.9.9"}, python_requires=">=3.13,<3.14", python_version="3.13.7",
            distribution_versions={"numpy": np.__version__}, module_versions={"numpy": np.__version__},
            module_version_probes={"numpy": "numpy"}, require_gpu=False, torch_cuda_available=False,
        )
    with pytest.raises(M8BRuntimeError):
        verify_runtime_dependencies(
            pinned_packages={"definitely_missing_pkg_xyz": "1.0"}, python_requires=">=3.13,<3.14",
            python_version="3.13.7", distribution_versions={"definitely_missing_pkg_xyz": None},
            module_versions={"definitely_missing_pkg_xyz": None}, module_version_probes={"definitely_missing_pkg_xyz": "x"},
            require_gpu=False, torch_cuda_available=False,
        )

    # Fresh-process diagnostics run locally against available packages and distinguish metadata/module versions.
    import scipy as _scipy
    local_modules = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy"}
    local_pins3 = {"numpy": np.__version__, "pandas": pd.__version__, "scipy": _scipy.__version__}
    fresh_local = run_fresh_process_import_diagnostics(
        pinned_packages=local_pins3,
        required_import_modules=list(local_modules.values()),
        module_version_probes=local_modules,
        python_requires=">=3.13,<3.14",
        require_gpu=False,
        timeout_seconds=120.0,
    )
    assert fresh_local["status"] == "PASS"
    assert fresh_local["distribution_metadata_versions"] == local_pins3
    assert fresh_local["imported_module_versions"] == local_pins3
    assert fresh_local["offline_env_enforced"] is True and fresh_local["returncode"] == 0
    assert fresh_local["torch_cuda_tensor_execution"]["status"] == "NOT_RUN"
    fresh_verify = verify_runtime_dependencies(
        pinned_packages=local_pins3, python_requires=">=3.13,<3.14", python_version="3.13.7",
        distribution_versions=dict(local_pins3), module_versions=dict(local_pins3),
        module_version_probes=local_modules, fresh_process_diagnostics=fresh_local,
        require_gpu=False, torch_cuda_available=False,
    )
    assert fresh_verify["fresh_process_diagnostics"]["status"] == "PASS"
    fresh_bad = run_fresh_process_import_diagnostics(
        pinned_packages=local_pins3,
        required_import_modules=[*local_modules.values(), "definitely_missing_m8b_module_xyz"],
        module_version_probes=local_modules,
        python_requires=">=3.13,<3.14",
        require_gpu=False,
        timeout_seconds=120.0,
    )
    assert fresh_bad["status"] == "FAILED"
    assert "definitely_missing_m8b_module_xyz" in fresh_bad["module_import_errors"]

    # Fake T4 torch module exercises actual CUDA tensor op logic without a local GPU.
    class _FakeScalar:
        def __init__(self, value): self.value = value
        def detach(self): return self
        def cpu(self): return self
        def item(self): return self.value
    class _FakeArray:
        def __init__(self, values): self.values = list(values)
        def __mul__(self, other): return _FakeArray([a * b for a, b in zip(self.values, other.values)])
        def sum(self): return _FakeScalar(sum(self.values))
    class _FakeCuda:
        def __init__(self, available=True): self.available = available
        def is_available(self): return self.available
        def get_device_name(self, index): return "Tesla T4"
        def get_device_capability(self, index): return (7, 5)
        def get_device_properties(self, index):
            return type("Props", (), {"total_memory": 16 * 1024**3})()
        def is_bf16_supported(self): return False
        def synchronize(self): pass
    class _FakeTorch:
        float32 = "float32"
        def __init__(self, available=True, ones_value=1.0):
            self.cuda = _FakeCuda(available)
            self.version = type("Version", (), {"cuda": "13.0"})()
            self.__version__ = "2.11.0+cu130"
            self.ones_value = ones_value
        def tensor(self, values, **kwargs): return _FakeArray(values)
        def ones(self, n, **kwargs): return _FakeArray([float(self.ones_value)] * n)
    t4_result = verify_torch_cuda_tensor_execution(torch_module=_FakeTorch())
    assert t4_result["status"] == "PASS"
    assert t4_result["tensor_execution_passed"] is True
    assert t4_result["observed_scalar"] == pytest.approx(6.0)
    assert t4_result["device_name"] == "Tesla T4"
    assert t4_result["compute_capability"] == [7, 5]
    assert t4_result["bf16_supported_by_runtime"] is False
    assert t4_result["bf16_required"] is False and t4_result["flash_attention_required"] is False
    with pytest.raises(M8BRuntimeError, match="GPU tensor execution check failed"):
        verify_torch_cuda_tensor_execution(torch_module=_FakeTorch(ones_value=0.0))
    with pytest.raises(M8BRuntimeError, match="CUDA GPU required"):
        verify_torch_cuda_tensor_execution(torch_module=_FakeTorch(available=False))

    # Checkpoint file verification.
    payload_file = tmp_path / "ckpt.bin"
    payload_file.write_bytes(b"m8b-synthetic-checkpoint")
    digest = sha256_file(payload_file)
    ok = verify_checkpoint_file(payload_file, expected_sha256=digest, expected_size_bytes=payload_file.stat().st_size, label="test")
    assert ok["verified"] is True and ok["sha256"] == digest
    with pytest.raises(M8BRuntimeError):
        verify_checkpoint_file(payload_file, expected_sha256="0" * 64, expected_size_bytes=payload_file.stat().st_size, label="test")
    with pytest.raises(M8BRuntimeError):
        verify_checkpoint_file(payload_file, expected_sha256=digest, expected_size_bytes=1, label="test")
    with pytest.raises(M8BRuntimeError):
        verify_checkpoint_file(tmp_path / "missing.bin", expected_sha256=digest, expected_size_bytes=1, label="test")


def test_censoring_target_contracts_pseudo_and_ipcw_investigation() -> None:
    rng = np.random.default_rng(7)
    n = 80
    t = np.exp(rng.uniform(2, 8, n))
    e = (rng.random(n) < 0.6).astype(int)
    policy = {"min_at_risk_at_horizon": 5, "min_observed_events_at_or_before_horizon": 3, "horizon_must_be_strictly_positive": True}
    built = build_candidate_pseudo_targets(t, e, 730, policy)
    assert built["support"]["supported"] is True
    assert built["pseudo_summary"]["clipped"] is False
    assert built["horizon_days"] == 730.0
    assert len(built["pseudo"]) == n and np.isfinite(built["pseudo"]).all()
    with pytest.raises(M8BTargetError):
        build_candidate_pseudo_targets(t[:4], e[:4], 730, policy)
    with pytest.raises(M8BTargetError):
        build_candidate_pseudo_targets(t, e, 0, policy)
    ipcw = cross_fitted_ipcw_rmst_estimator(t, e, 730, n_folds=3, seed=2027)
    assert ipcw["adopted_as_candidate_target"] is False
    assert ipcw["cross_fitting_training_only"] is True
    assert ipcw["influence_values_clipped"] is False
    assert ipcw["early_censored_labeled_confirmed_non_progressor"] is False
    assert len(ipcw["fold_summaries"]) == 3
    assert all(f["n_held_out"] > 0 for f in ipcw["fold_summaries"])
    with pytest.raises(M8BTargetError):
        cross_fitted_ipcw_rmst_estimator(t, e, 730, weight_stabilization="stabilized_unsupported")
    with pytest.raises(M8BTargetError):
        cross_fitted_ipcw_rmst_estimator([1.0, 1.0, 1.0, 1.0], [0, 0, 0, 0], 2.0, n_folds=2)


def _adversarial_survival_arrays(seed: int = 17, n_train: int = 120, n_val: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Build plenty of at-risk/event support through horizon 730 and a wide event-time range.
    t_train = np.concatenate([rng.uniform(1.0, 420.0, n_train // 3), rng.uniform(420.0, 1600.0, n_train - n_train // 3)])
    e_train = np.ones(n_train, dtype=int)
    e_train[n_train // 3 : n_train // 2] = 0
    t_val = np.concatenate([rng.uniform(5.0, 300.0, n_val // 2), rng.uniform(300.0, 1400.0, n_val - n_val // 2)])
    e_val = (rng.random(n_val) < 0.55).astype(int)
    e_val[:3] = 1
    return t_train, e_train, t_val, e_val


def test_partition_local_pseudo_target_isolation_adversarial() -> None:
    policy = {"min_at_risk_at_horizon": 50, "min_observed_events_at_or_before_horizon": 20, "horizon_must_be_strictly_positive": True}
    horizon = 730.0
    t_train, e_train, t_val, e_val = _adversarial_survival_arrays()
    local = build_partition_local_pseudo_targets(
        outer_time=np.concatenate([t_train, t_val]),
        outer_event=np.concatenate([e_train, e_val]),
        inner_train_time=t_train,
        inner_train_event=e_train,
        inner_val_time=t_val,
        inner_val_event=e_val,
        horizon_days=horizon,
        support_policy=policy,
    )
    outer_pseudo = np.asarray(local["outer"]["pseudo"], dtype=float)
    inner_train_pseudo = np.asarray(local["inner_train"]["pseudo"], dtype=float)
    inner_val_pseudo = np.asarray(local["inner_val"]["pseudo"], dtype=float)
    assert np.isfinite(outer_pseudo).all() and np.isfinite(inner_train_pseudo).all() and np.isfinite(inner_val_pseudo).all()
    assert local["inner_validation_reference_is_frozen_inner_training_only"] is True
    assert local["outer_validation_outcomes_used"] is False

    # Adversarial 1: changing ALL inner-validation outcomes/times must not change outer or inner-training pseudo targets.
    t_val_changed = t_val * 0.31 + 77.0
    e_val_changed = 1 - e_val
    local_changed = build_partition_local_pseudo_targets(
        outer_time=np.concatenate([t_train, t_val_changed]),
        outer_event=np.concatenate([e_train, e_val_changed]),
        inner_train_time=t_train,
        inner_train_event=e_train,
        inner_val_time=t_val_changed,
        inner_val_event=e_val_changed,
        horizon_days=horizon,
        support_policy=policy,
    )
    assert np.array_equal(np.asarray(local_changed["inner_train"]["pseudo"]), inner_train_pseudo)
    # Outer pseudo for inner-training rows is independent of validation rows too (each outer pseudo uses its own outcome + other outer rows;
    # changing validation rows changes the outer reference composition legitimately for outer pseudo, so test inner partition explicitly).
    inner_again = build_candidate_pseudo_targets(t_train, e_train, horizon, policy)
    assert np.array_equal(np.asarray(inner_again["pseudo"]), inner_train_pseudo)

    # Adversarial 2: changing one validation patient's outcome/time must not change any other validation patient's add-one pseudo target.
    index = 4
    t_val_mut = t_val.copy()
    e_val_mut = e_val.copy()
    t_val_mut[index] = 11.0 if t_val[index] > 100.0 else 900.0
    e_val_mut[index] = 1 - e_val[index]
    val_mut = add_one_validation_pseudo_targets(t_train, e_train, t_val_mut, e_val_mut, horizon, policy)
    mutated_pseudo = np.asarray(val_mut["pseudo"], dtype=float)
    assert mutated_pseudo[index] != inner_val_pseudo[index]
    others = [i for i in range(len(t_val)) if i != index]
    assert np.array_equal(mutated_pseudo[others], inner_val_pseudo[others])
    # Changing only index must leave frozen training-reference RMST unchanged.
    assert val_mut["training_reference_rmst_days"] == local["inner_val"]["training_reference_rmst_days"]

    # Brute-force mathematical oracle for add-one estimator.
    from novartis_pfs.m8a.pseudo import kaplan_meier_rmst
    rmst_train = float(kaplan_meier_rmst(t_train, e_train, horizon))
    expected = []
    for i in range(len(t_val)):
        rmst_plus = float(kaplan_meier_rmst(np.append(t_train, t_val[i]), np.append(e_train, e_val[i]), horizon))
        expected.append((len(t_train) + 1) * rmst_plus - len(t_train) * rmst_train)
    assert np.allclose(inner_val_pseudo, np.asarray(expected), atol=1e-12, rtol=0.0)
    assert local["inner_val"]["clipped"] is False
    assert local["inner_val"]["uses_only_own_validation_outcome_plus_frozen_training_reference"] is True
    assert local["inner_val"]["uses_other_validation_outcomes"] is False
    assert local["inner_val"]["uses_outer_validation_outcomes"] is False

    # Support gate failure must raise loudly and never substitute/clip.
    with pytest.raises(M8BTargetError):
        add_one_validation_pseudo_targets(t_train[:10], e_train[:10], t_val, e_val, horizon, policy)
    with pytest.raises(M8BTargetError):
        add_one_validation_pseudo_targets(t_train, e_train, t_val, e_val, 0.0, policy)


def test_native_survival_math_blocks_and_presence_contracts() -> None:
    bins = [0.0, 10.0, 20.0]
    hazards = np.array([[0.1, 0.2], [0.1, 0.2]], dtype=float)
    nll = discrete_time_negative_log_likelihood_numpy(hazards, [5.0, 15.0], [1, 0], bins)
    expected = -(np.log(0.1) + (np.log(0.9) + np.log(0.8))) / 2.0
    assert nll == pytest.approx(expected, abs=1e-12)
    # Censored before horizon is not treated as confirmed non-progressor: interval <= k survival contributes.
    assert discrete_time_negative_log_likelihood_numpy(np.array([[0.0, 0.0]]), [5.0], [0], bins) > 0
    rmst = predict_rmst_from_hazards_numpy(np.array([[0.1, 0.1]]), bins, 15.0)
    assert rmst[0] == pytest.approx(0.5 * (1.0 + 0.9) * 10.0 + 0.5 * (0.9 + 0.9 * (1.0 - 0.1 * 0.5)) * 5.0, abs=1e-12)
    risk = risk_from_interval_hazards_numpy(hazards, bins, 15.0)
    assert np.all(risk <= 0.0) and np.isfinite(risk).all()
    mask = comparable_pair_mask([10.0, 20.0, 10.0, 30.0], [1, 0, 1, 0])
    assert mask.astype(int).tolist() == [[0, 1, 0, 1], [0, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 0]]
    assert pairwise_ranking_loss_numpy([2.0, 1.0, 0.0], [10.0, 20.0, 30.0], [1, 1, 1]) > 0.0
    obj = discrete_time_objective_numpy(hazards, np.array([0.1, 0.2]), [5.0, 15.0], [1, 0], bins, pairwise_lambda=0.1)
    assert obj["total_loss"] == pytest.approx(obj["negative_log_likelihood"] + 0.1 * obj["pairwise_ranking_loss"])
    assert assign_time_bins([0.1, 9.99, 10.0, 19.9, 500.0], bins).tolist() == [0, 0, 1, 1, 1]
    with pytest.raises(NativeSurvivalError):
        assign_time_bins([1.0], [0.0, 0.0])
    with pytest.raises(NativeSurvivalError):
        predict_rmst_from_hazards_numpy(hazards, [0.0, 10.0], 5.0)

    raw_cols = ["age_group", "ecog_baseline", "ecog_latest", "vs_weight_baseline", "vs_weight_latest"]
    blocks = {
        "age_group": "clinical_baseline", "ecog_baseline": "ecog", "ecog_latest": "ecog",
        "vs_weight_baseline": "vitals", "vs_weight_latest": "vitals",
    }
    encoded = ["age_group", "ecog_baseline", "ecog_latest__missing", "vs_weight_baseline", "vs_weight_latest__cat_2"]
    mapping = encoded_column_block_map(encoded, blocks, raw_cols)
    assert mapping["ecog_latest__missing"] == "ecog" and mapping["vs_weight_latest__cat_2"] == "vitals"
    layout = build_block_layout(encoded, blocks, raw_cols)
    assert layout["block_names"] == ["clinical_baseline", "ecog", "vitals"]
    assert layout["block_dims"] == [1, 2, 2]
    frame = pd.DataFrame(
        {
            "age_group": [1.0, np.nan],
            "ecog_baseline": [0.0, np.nan],
            "ecog_latest": [1.0, np.nan],
            "vs_weight_baseline": [60.0, 70.0],
            "vs_weight_latest": [np.nan, 80.0],
        }
    )
    presence = compute_block_presence_masks(frame, blocks, layout["block_names"])
    assert presence.shape == (2, 3)
    assert presence[0].tolist() == [1.0, 1.0, 1.0]
    assert presence[1].tolist() == [0.0, 0.0, 1.0]
    with pytest.raises(NativeSurvivalError):
        encoded_column_block_map(["unknown_feature"], blocks, raw_cols)
