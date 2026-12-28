from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.deployment.k03_pipeline import (
    K03_COMPONENT_A_PARAMS,
    K03_COMPONENT_B_PARAMS,
    K03_COMPONENT_C_PARAMS,
)
from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k05_pipeline import (
    K05_CANDIDATE_ID,
    K05_COMPONENT_ORDER,
    K05_ENSEMBLE_ID,
    K05_SCIENTIFIC_DEFINITION_SHA256,
    K05PipelineError,
    k05_scientific_definition_sha256,
    load_k05_config,
)
from novartis_pfs.m25.config import K05_CONFIG_PATH
from novartis_pfs.m25.release_inventory import K05_RELEASE_NOTEBOOK_PATH, LEGACY_K05_EMBEDDED_NOTEBOOK_PATH

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / K05_CONFIG_PATH
EXPECTED_CONFIG_SHA = "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
EXPECTED_SCIENTIFIC_SHA = "81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541"


def test_k05_config_lock_hashes_and_scientific_contract() -> None:
    cfg, canonical_sha = load_k05_config(CONFIG_PATH)
    file_sha = sha256_file(CONFIG_PATH)
    assert file_sha == EXPECTED_CONFIG_SHA
    assert sha256_file(REPO_ROOT / "configs/kaggle_native_runtime_profile_registry.json") == "965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049"
    assert canonical_sha == file_sha
    assert hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == "da0b2555748a7700df8f900ded1186e20d718a072a2da8024aa0586d0a4abe2c"
    assert cfg["schema_version"] == "k05-experimental-calibration-config-v1"
    assert cfg["config_version"] == "1"
    assert cfg["milestone"] == "M25A/M25B"
    assert cfg["starting_checkpoint"] == "a78784740e5b55786fe879f0346c4324b0296b56"
    assert cfg["candidate_id"] == K05_CANDIDATE_ID == "K05_ENHANCED_THREE_FAMILY_V4_N07"
    assert cfg["ensemble_id"] == K05_ENSEMBLE_ID
    assert cfg["experimental_calibration_status"] == "K05_EXPERIMENTAL_CALIBRATION_ONLY_NO_AUTOMATIC_PROMOTION"
    assert cfg["scientific_definition_sha256"] == EXPECTED_SCIENTIFIC_SHA == K05_SCIENTIFIC_DEFINITION_SHA256
    assert k05_scientific_definition_sha256(cfg) == EXPECTED_SCIENTIFIC_SHA
    for key in (
        "local_implementation_authorized", "full_data_training_1146_authorized",
        "deterministic_refit_authorized", "notebook_generation_authorized",
        "local_notebook_parity_authorized", "commit_and_push_authorized",
        "experimental_calibration_only", "no_automatic_promotion",
        "no_automatic_kaggle_execution", "no_automatic_kaggle_submission",
        "no_leaderboard_probing", "no_confirmation_rescoring", "no_full_1146_model_selection",
        "no_new_scientific_model_selection", "no_hyperparameter_or_blend_weight_optimization",
        "no_production_studytpe_routing", "no_external_data_acquisition", "no_runtime_install",
        "no_gpu_required",
    ):
        assert cfg["authorization"][key] is True, key
    assert tuple(cfg["component_order"]) == K05_COMPONENT_ORDER == (
        "component_a_aft_ecog", "component_b_xgbcox_burden_ecog", "component_c_projected_pairwise_rank"
    )
    comps = cfg["components"]
    assert comps["component_a_aft_ecog"]["model_params"] == K03_COMPONENT_A_PARAMS
    assert comps["component_b_xgbcox_burden_ecog"]["model_params"] == K03_COMPONENT_B_PARAMS
    assert comps["component_c_projected_pairwise_rank"]["ranker_contract"]["l2"] == K03_COMPONENT_C_PARAMS["l2"]
    assert comps["component_c_projected_pairwise_rank"]["ranker_contract"]["max_iter"] == K03_COMPONENT_C_PARAMS["max_iter"]
    assert comps["component_a_aft_ecog"]["raw_feature_count"] == 30
    assert len(comps["component_a_aft_ecog"]["raw_feature_columns"]) == 30
    assert comps["component_b_xgbcox_burden_ecog"]["raw_feature_count"] == 38
    assert len(comps["component_b_xgbcox_burden_ecog"]["raw_feature_columns"]) == 38
    assert comps["component_b_xgbcox_burden_ecog"]["documented_toxicity_burden_columns"] == [
        "m22_tox_ctc_total", "m22_tox_ctc_log1p", "m22_tox_ctc_positive", "m22_tox_ctc_ge2",
        "m22_tox_sae_total", "m22_tox_sae_log1p", "m22_tox_sae_positive", "m22_tox_sae_ge2",
    ]
    assert comps["component_c_projected_pairwise_rank"]["raw_feature_count"] == 146
    assert len(comps["component_c_projected_pairwise_rank"]["raw_feature_columns"]) == 146
    assert comps["component_a_aft_ecog"]["normalization"] == "training_reference_step_ecdf_midrank"
    assert comps["component_b_xgbcox_burden_ecog"]["normalization"] == "training_reference_step_ecdf_midrank"
    assert comps["component_c_projected_pairwise_rank"]["normalization"] == "none_raw_c7_risk_score_used_directly_in_N07"
    assert comps["component_c_projected_pairwise_rank"]["ranker_contract"]["l2"] == 1.0
    assert comps["component_c_projected_pairwise_rank"]["ranker_contract"]["max_iter"] == 400
    assert cfg["normalization"]["method"] == "N07_raw_c_surrogate_equal_thirds"
    assert cfg["normalization"]["component_c_normalization"] == "none_raw_c7_risk_score"
    assert cfg["normalization"]["clipping"] is False
    assert cfg["normalization"]["second_normalization"] is False
    assert all(abs(v - 1.0 / 3.0) <= 1e-15 for v in cfg["normalization"]["component_weights"].values())
    assert cfg["temporal_policy"]["policy_id"] == "k05_defensive_temporal_validation_v1"
    assert cfg["temporal_policy"]["day_99_included"] is True
    assert cfg["temporal_policy"]["day_100_plus_longitudinal_rejected"] is True
    assert cfg["training_population"]["total_labeled_patients"] == 1146
    assert cfg["training_population"]["observed_events"] == 606
    assert cfg["training_population"]["right_censored_observations"] == 540
    assert cfg["training_population"]["study_type"] == "2"
    assert cfg["training_population"]["training_membership_sha256"] == "628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f"
    assert cfg["deployment"]["kaggle_install_dependencies"] == []
    assert cfg["deployment"]["default_kaggle_competition_data_root"] == "/kaggle/input/competitions/novartis-breastcancer"
    assert cfg["deployment"]["submission_path"] == "/kaggle/working/submission.csv"
    # The locked embedded config keeps the legacy deployment.notebook_path field for exact byte identity;
    # the externally governed release destination is notebooks/releases/.
    assert cfg["deployment"]["notebook_path"] == LEGACY_K05_EMBEDDED_NOTEBOOK_PATH == "notebooks/k05_enhanced_three_family_ensemble.ipynb"
    assert K05_RELEASE_NOTEBOOK_PATH == "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb"
    assert cfg["deployment"]["max_notebook_size_bytes"] == 900000
    assert cfg["deployment"]["preferred_notebook_size_bytes"] == 750000
    assert cfg["deployment"]["env_overrides"] == [
        "K05_DATA_ROOT", "K05_INFERENCE_ROOT", "K05_INFERENCE_SPLIT", "K05_SUBMISSION_PATH"
    ]
    registry = json.loads((REPO_ROOT / "configs/kaggle_native_runtime_profile_registry.json").read_text(encoding="utf-8"))
    assert cfg["deployment"]["runtime_profile_registry"] == registry
    assert cfg["deployment"]["runtime_profile_registry_canonical_sha256"] == "c2286280e5193200c826cc47aa3c516c5e54ce43e4557568ac98861285da49eb"


def test_k05_config_mutations_rejected() -> None:
    cfg, _ = load_k05_config(CONFIG_PATH)
    mutations = []
    c = copy.deepcopy(cfg); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(cfg); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(cfg); c["candidate_id"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(cfg); c["scientific_definition_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["no_automatic_kaggle_execution"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["no_automatic_promotion"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["authorization"]["full_data_training_1146_authorized"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_a_aft_ecog"]["model_params"]["eta"] = 0.1; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_b_xgbcox_burden_ecog"]["model_params"]["max_depth"] = 3; mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_b_xgbcox_burden_ecog"]["raw_feature_columns"].append("m22_tox_ctc_svd2_component_1"); mutations.append(c)
    c = copy.deepcopy(cfg); c["components"]["component_c_projected_pairwise_rank"]["raw_feature_count"] = 145; mutations.append(c)
    c = copy.deepcopy(cfg); c["component_order"] = list(reversed(cfg["component_order"])); mutations.append(c)
    c = copy.deepcopy(cfg); c["normalization"]["component_c_normalization"] = "step_ecdf"; mutations.append(c)
    c = copy.deepcopy(cfg); c["normalization"]["clipping"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["normalization"]["second_normalization"] = True; mutations.append(c)
    c = copy.deepcopy(cfg); c["normalization"]["component_weights"]["component_a_aft_ecog"] = 0.5; mutations.append(c)
    c = copy.deepcopy(cfg); c["temporal_policy"]["day_100_plus_longitudinal_rejected"] = False; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["total_labeled_patients"] = 974; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["observed_events"] = 515; mutations.append(c)
    c = copy.deepcopy(cfg); c["training_population"]["training_membership_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["kaggle_install_dependencies"] = ["numpy==2.1.3"]; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["default_kaggle_competition_data_root"] = "/kaggle/input/other"; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["notebook_path"] = "notebooks/other.ipynb"; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["runtime_profile_registry"]["profiles"][0]["expected_module_versions"]["scipy"] = "1.18.2"; mutations.append(c)
    c = copy.deepcopy(cfg); c["deployment"]["runtime_profile_registry"]["profiles"].append(copy.deepcopy(c["deployment"]["runtime_profile_registry"]["profiles"][1])); mutations.append(c)
    for mutated in mutations:
        with pytest.raises(K05PipelineError):
            load_k05_config(mutated)


def test_k05_scientific_definition_ignores_training_membership_but_binds_architecture() -> None:
    cfg, _ = load_k05_config(CONFIG_PATH)
    c2 = copy.deepcopy(cfg)
    c2["training_population"]["total_labeled_patients"] = 974
    assert k05_scientific_definition_sha256(c2) == EXPECTED_SCIENTIFIC_SHA
    c3 = copy.deepcopy(cfg)
    c3["normalization"]["component_c_normalization"] = "none"
    assert k05_scientific_definition_sha256(c3) != EXPECTED_SCIENTIFIC_SHA
    c4 = copy.deepcopy(cfg)
    c4["components"]["component_a_aft_ecog"]["model_params"]["seed"] = 1
    assert k05_scientific_definition_sha256(c4) != EXPECTED_SCIENTIFIC_SHA


def test_k05_accepted_source_references_unchanged() -> None:
    cfg, _ = load_k05_config(CONFIG_PATH)
    refs = cfg["accepted_source_references"]
    assert refs["accepted_previous_status"] == "M24B_DIAGNOSTIC_IMPROVEMENT_ONLY"
    assert refs["m23_candidate_configuration"] == "V4_N07"
    expected = {
        "configs/m23_score_normalization_integration.json": "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb",
        "configs/m21_1_regularization_decomposition.json": "e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259",
        "configs/m22_prevalence_aware_toxicity.json": "79dbd844286daab185febd9c28bd19fb8a173069696a12205c4d0edaecc6d2a4",
        "configs/k03_calibration.json": "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4",
        "configs/k04_1a_kaggle_native_runtime.json": "552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb",
    }
    for rel, sha in expected.items():
        assert sha256_file(REPO_ROOT / rel) == sha, rel
    assert refs["historical_confirmation_reopened"] is False
    assert refs["historical_confirmation_c_index"] == 0.6056842105263158
