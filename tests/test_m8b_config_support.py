from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m8b.config import (
    M8B_KAGGLE_INSTALL_DEPENDENCIES,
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
    sha256_file,
    validate_training_only_data_root,
    verify_checkpoint_file,
    verify_runtime_dependencies,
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
    assert len(cands) == 25
    for cid in (
        "MITRA_V2_ZEROSHOT_RMST730_COMPACT",
        "MITRA_V2_ZEROSHOT_RMST730_TRANSFER",
        "MITRA_V2_FINETUNE_SHORT_RMST730_COMPACT",
        "MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT",
        "MITRA_V2_ENSEMBLE_ZS_BAGGED_RMST730_COMPACT",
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
    assert tuple(dep["kaggle_install_dependencies"]) == M8B_KAGGLE_INSTALL_DEPENDENCIES
    assert dep["pinned_packages"]["torch"] == "2.13.0"
    assert dep["pinned_packages"]["lifelines"] == "0.30.3"
    assert dep["blocked_packages_not_installed"] == {"tabpfn": None, "tabfm": None, "tabdpt": None}
    assert cfg["gpu_runtime"]["no_submission_output"] is True
    assert cfg["gpu_runtime"]["default_kaggle_competition_data_root"] == "/kaggle/input/competitions/novartis-breastcancer"
    assert cfg["gpu_runtime"]["kaggle_competition_data_root_aliases"] == []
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
    assert len(select_stage_candidates(cfg, "stage_b_screen")) == 17
    assert len(select_stage_candidates(cfg, "stage_c_validation")) == 10
    assert len(select_stage_candidates(cfg, "stage_d_robustness")) == 9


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
    c = copy.deepcopy(cfg); next(x for x in c["candidates"] if x["candidate_id"] == "MITRA_V2_ZEROSHOT_RMST730_COMPACT")["device"] = "cpu"; mutations.append(c)
    c = copy.deepcopy(cfg); next(x for x in c["candidates"] if x["candidate_id"] == "NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER")["feature_representation"] = "compact_encoded"; mutations.append(c)
    c = copy.deepcopy(cfg); c["blocked_candidate_configurations"].append(copy.deepcopy(copy.deepcopy(next(x for x in c["candidates"] if x["candidate_id"] == "MITRA_V2_ZEROSHOT_RMST730_COMPACT")))); mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["no_runtime_pip_install"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["allow_cpu_fallback_for_gpu_notebooks"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["default_kaggle_competition_data_root"] = "/tmp/other"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["default_kaggle_competition_data_root"] = "/kaggle/input/competitions/novartisbreastcancer"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["kaggle_competition_data_root_aliases"] = ["/kaggle/input/competitions/novartisbreastcancer"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"]["stage_b_screen"]["requires_successful_applicable_gpu_preflight"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"]["stage_c_validation"]["requires_explicit_authorization"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"]["stage_d_robustness"]["requires_stage_b_review"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime"]["stage_gates"].pop("stage_a_preflight"); mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["clean_refit_prediction_max_abs_tolerance"] = 0.0; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["clean_refit_ranking_spearman_min"] = 1.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["validation"]["stage_d"]["prediction_state_strategy"] = "checkpoint reuse only"; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["kaggle_install_dependencies"] = c["gpu_runtime_dependencies"]["kaggle_install_dependencies"][:-1]; mutations.append(c)
    c = copy.deepcopy(cfg); c["gpu_runtime_dependencies"]["pinned_packages"]["torch"] = "2.16.0"; mutations.append(c)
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

    # Runtime dependency verification with actually installed local packages.
    res = verify_runtime_dependencies(
        pinned_packages={"numpy": "2.5.5", "pandas": "2.3.3", "scipy": "1.18.1"},
        python_requires=">=3.11,<3.14",
        python_version="3.13.7",
        module_versions={"numpy": np.__version__, "pandas": pd.__version__},
        require_gpu=False,
        torch_cuda_available=False,
    )
    assert res["status"] == "PASS" and res["runtime_install_commands_present"] is False
    with pytest.raises(M8BRuntimeError):
        verify_runtime_dependencies(
            pinned_packages={"numpy": "9.9.9"}, python_requires=">=3.11", python_version="3.13.7",
            module_versions={"numpy": np.__version__}, require_gpu=False, torch_cuda_available=False,
        )
    with pytest.raises(M8BRuntimeError):
        verify_runtime_dependencies(
            pinned_packages={"numpy": "2.5.5"}, python_requires=">=3.11", python_version="3.13.7",
            module_versions={"numpy": None}, require_gpu=False, torch_cuda_available=False,
        )
    with pytest.raises(M8BRuntimeError):
        verify_runtime_dependencies(
            pinned_packages={"numpy": "2.5.5"}, python_requires=">=3.11", python_version="3.13.7",
            module_versions={"numpy": np.__version__}, require_gpu=True, torch_cuda_available=False,
        )
    with pytest.raises(M8BRuntimeError):
        verify_runtime_dependencies(
            pinned_packages={"definitely_missing_pkg_xyz": "1.0"}, python_requires=">=3.11",
            python_version="3.13.7", module_versions={}, require_gpu=False, torch_cuda_available=False,
        )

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
