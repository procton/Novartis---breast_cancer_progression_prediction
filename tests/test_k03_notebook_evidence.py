from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k03_notebook import (
    K03_NOTEBOOK_GENERATOR_VERSION,
    K03_NOTEBOOK_SCHEMA,
    K03_SOURCE_EXPORTER_VERSION,
    build_k03_notebook,
    execute_k03_notebook,
)
from novartis_pfs.deployment.k03_parity import (
    _verify_provenance_against_repo,
    run_k03_local_notebook_parity,
)
from novartis_pfs.deployment.k03_pipeline import load_k03_config, validate_submission_file
from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "k03_calibration.json"
M7_CONFIG_PATH = REPO_ROOT / "configs" / "m7_domain_generalization.json"
K02_CONFIG_PATH = REPO_ROOT / "configs" / "k02_calibration.json"
K02_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k02_xgb_aft_ecog.ipynb"
K01_CONFIG_PATH = REPO_ROOT / "configs" / "k01_calibration.json"
K01_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k01_ecog_calibration.ipynb"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k03_three_family_ensemble.ipynb"
PROVENANCE_PATH = REPORTS / "k03_notebook_provenance.json"
PARITY_PATH = REPORTS / "k03_local_notebook_parity.json"
M3_CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"
M3_MANIFEST_PATH = REPORTS / "m3_fold_manifest.json"
RAW_MANIFEST_PATH = REPORTS / "m1_raw_data_manifest.json"
K03_REPORT_FILES = (
    "k03_fixed_config_cv.json",
    "k03_robustness_results.json",
    "k03_notebook_provenance.json",
    "k03_local_notebook_parity.json",
    "K03_calibration_readiness.md",
    "K03_offline_dependency_report.md",
)
FROZEN_M3_MANIFEST_SHA = "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
FROZEN_M7_CONFIG_SHA = "97c0b02f2e11fced0f992d560adb9c31f9ecaf08ab122ff3ecad512c7d33a697"
FROZEN_K01_NOTEBOOK_SHA = "7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f"
FROZEN_K01_CONFIG_SHA = "3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950"
FROZEN_K02_NOTEBOOK_SHA = "589375af9602de014bd8bad66b64fe6989c0cf55200630e818924a38f46184ef"
FROZEN_K02_CONFIG_SHA = "abd2974e01620c549d9ef536d6a8b607a7936a4ee72af597749ae7be6ccc650d"
FROZEN_M7_EVIDENCE_SHAS = {
    "m7_cv_results.json": "455f3eaf373e1a60241240c8cf42b3ee7653a6c2eec60c2241aaccfbc16a9962",
    "m7_ensemble_pilot.json": "d8d73c9cd4b439c5d140844c35c4a5d3a831da350a3a90c9fcba83bcb71bc832",
    "m7_robustness_results.json": "33e5aa6b3ff248a5a80b90003c12f19cbc1eafda48be7f0e987d290b2c48d041",
    "m7_paired_comparisons.json": "70f11b181b5afb5eb2e32ada6efeb8cbf67149211eebb420f20d6ade018038fe",
}
FROZEN_K02_EVIDENCE_SHAS = {
    "k02_fixed_config_cv.json": "f0f1101f76f09c430a4df0a5bf144d938715d5d4c28405e8a75c2e6e6c113698",
    "k02_robustness_results.json": "83e9e29c17ed1ae82aabe759deab95bafb22f7341f5bf8c2649c5e92e5b0a802",
    "k02_notebook_provenance.json": "be7822ba67a388be73191352e2e5cb255e760b8e6683e79933409d53a9ccc8a0",
    "k02_local_notebook_parity.json": "d4cefe68785df02fc611f24a06dad2bbf5f946628ee335eb8a1f3368114da52e",
}

COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)
M7_IDS = {
    "component_a_aft_ecog": "REF_K02_AFT_ECOG_CLEAN",
    "component_b_xgbcox_ecog": "M7_XGBCOX_ECOG_CLEAN",
    "component_c_rank_transfer": "M7_RANK_TRANSFER_CLEAN",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _all_real_ids() -> set[str]:
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    return ids


def test_k03_fixed_config_cv_evidence_reproduces_accepted_m7() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, cfg_sha = load_k03_config(CONFIG_PATH)
    fixed = _load("k03_fixed_config_cv.json")
    assert fixed["schema_version"] == "k03-fixed-config-cv-v1"
    assert fixed["status"] == "PASS"
    assert fixed["starting_checkpoint"] == "ab03bcc2cb661a1e32278737f254800d61f0da33"
    assert fixed["k03_config_sha256"] == cfg_sha
    assert fixed["m7_config_sha256"] == FROZEN_M7_CONFIG_SHA
    assert fixed["m7_experiment_fingerprint"] == (
        "33d263d3d59c027dbdb6e7a5fbdfab517ceeae0d5851f2de7a85a1807dbe2fb5"
    )
    assert fixed["candidate_id"] == fixed["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    comp_verify = fixed["component_config_verification"]
    assert comp_verify["all_components_match_accepted_m7_config"] is True
    for cid in COMPONENT_IDS:
        assert cid in comp_verify["components"]
        assert all(v["match"] is True for v in comp_verify["components"][cid].values())
    assert all(fixed["accepted_m7_reference"]["evidence_consistency_checks"].values())
    expected = cfg["m7_reference"]["expected_results"]
    ens = fixed["reproduced_ensemble"]
    assert ens["clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert ens["fixed_k02_clean_primary_c_index"] == pytest.approx(0.642866029254, abs=1e-12)
    assert ens["delta_versus_fixed_k02"] == pytest.approx(0.007061499988, abs=1e-12)
    assert ens["delta_versus_fixed_k02"] == pytest.approx(
        expected["delta_versus_fixed_k02_exact"], abs=1e-12
    )
    assert ens["fold_count"] == 15
    assert ens["all_15_outer_folds_complete"] is True
    assert len(ens["fold_results"]) == 15
    assert len(ens["repeat_means"]) == 3
    assert ens["fold_min_c_index"] < ens["clean_primary_c_index"] < ens["fold_max_c_index"]
    assert 0.02 < ens["fold_sd_ddof1"] < 0.06
    assert ens["pair_count_weighted_sensitivity"] == pytest.approx(
        0.649927529242, abs=0.002
    )
    keys = set()
    for fold in ens["fold_results"]:
        key = (fold["repeat_seed"], fold["outer_fold"])
        assert key not in keys
        keys.add(key)
        assert 180 <= fold["n_patients"] <= 210
        assert fold["events"] + fold["censored"] == fold["n_patients"]
        assert fold["m7_c_index_abs_diff"] <= 1e-12
        assert fold["checkpoint_ensemble_c_index"] == pytest.approx(fold["c_index"], abs=1e-12)
        assert fold["m7_evidence_c_index"] == pytest.approx(fold["c_index"], abs=1e-12)
        assert fold["m7_c_index_abs_diff"] == 0.0
        assert fold["fresh_vs_checkpoint_prediction_max_abs_diff"] <= 1e-12
        assert set(fold["component_refit_c_indices"]) == set(M7_IDS.values())
    assert keys == {(seed, f) for seed in (2027, 2028, 2029) for f in range(5)}
    comp_repro = ens["component_refit_reproduction"]
    assert set(comp_repro) == set(M7_IDS.values())
    for m7_id, item in comp_repro.items():
        assert item["refit_folds"] == 15
        assert item["prediction_max_abs_diff"] == 0.0
        assert item["train_ref_max_abs_diff"] == 0.0
        assert item["c_index_max_abs_diff"] == 0.0
        assert item["passed"] is True
        assert item["tolerance"] == 1e-12
        assert len(item["fold_details"]) == 15
    diffs = ens["checkpoint_and_evidence_diff"]
    assert diffs["max_ensemble_fold_c_index_diff"] == 0.0
    assert diffs["max_ensemble_scenario_fold_c_index_diff"] == 0.0
    assert diffs["tolerance"] == 1e-12
    boot = fixed["paired_bootstrap_vs_fixed_k02"]
    assert boot["bootstrap_replicates"] == 2000
    assert boot["valid_replicates"] == 2000
    assert boot["skipped_degenerate_replicates"] == 0
    assert boot["seed"] == 3201
    assert boot["common_weights_across_models_and_repeats"] is True
    assert boot["fixed_oof_resampling_not_refitting_or_selection"] is True
    assert boot["status"] == "PASS"
    comp = boot["comparison"]
    assert comp["candidate"] == "ENS_K02_XGBCOX_RANK"
    assert comp["champion"] == "REF_K02_AFT_ECOG_CLEAN"
    assert comp["observed_primary_delta"] == pytest.approx(0.007061499988, abs=1e-12)
    assert comp["bootstrap_delta_ci_95_low"] == pytest.approx(-0.0008208380910566859, abs=1e-12)
    assert comp["bootstrap_delta_ci_95_high"] == pytest.approx(0.01570538387919652, abs=1e-12)
    assert comp["bootstrap_probability_delta_gt_zero"] == pytest.approx(0.962, abs=1e-12)
    assert boot["reproduction_diffs"]["observed_primary_delta"]["abs_diff"] == 0.0
    assert all(v["abs_diff"] == 0.0 for v in boot["reproduction_diffs"].values())
    prod = fixed["production_fit"]
    assert prod["runtime_seconds"] > 0.0
    summary = prod["summary"]
    assert summary["candidate_id"] == summary["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert summary["development_patients"] == 974
    assert summary["development_membership_sha256"] == cfg["validation"]["development_membership_sha256"]
    assert summary["split_fingerprints_verified"] is True
    assert summary["training_target_counts"] == {"n_patients": 974, "events": 515, "censored": 459}
    assert summary["inference_patients"] == 6
    assert summary["component_order"] == list(COMPONENT_IDS)
    assert summary["ensemble"]["equal_weights"] is True
    assert summary["ensemble"]["higher_is_higher_risk"] is True
    assert summary["ensemble"]["weights"] == {
        cid: 1.0 / 3.0 for cid in COMPONENT_IDS
    }
    assert summary["ensemble"]["normalization"]["method"] == (
        "training_reference_empirical_cdf_midrank"
    )
    assert summary["ensemble"]["normalization"]["fit_on_test_or_validation_data"] is False
    ens_stats = summary["ensemble_prediction_stats"]
    assert ens_stats["finite"] is True
    assert ens_stats["normalized_risk_in_unit_interval"] is True
    assert ens_stats["unique_count"] == 6
    assert 0.0 <= ens_stats["min"] <= ens_stats["max"] <= 1.0
    assert summary["submission_summary"]["ids_match_test"] is True
    assert summary["submission_summary"]["predictions_finite_numeric"] is True
    assert summary["submission_summary"]["row_order_matches_input"] is True
    assert summary["sample_submission_summary"]["validated"] is True
    assert summary["sample_submission_summary"]["row_count"] == 6
    expected_fps = {
        "component_a_aft_ecog": "082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6",
        "component_b_xgbcox_ecog": "1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7",
        "component_c_rank_transfer": "da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763",
    }
    expected_ref_fps = {
        "component_a_aft_ecog": "f7e4c4d45ec84c2874047d04c997f035e932a910896fed67e964d114b23fe74a",
        "component_b_xgbcox_ecog": "51434583d7f5c18cce428d9be30490d41c10d425203e42c254994946fc67c03e",
        "component_c_rank_transfer": "450c73062846dadab8fe3c3fe4f96d3c9a993faaac20000a377364b90d856a50",
    }
    expected_counts = {
        "component_a_aft_ecog": (30, 39),
        "component_b_xgbcox_ecog": (30, 39),
        "component_c_rank_transfer": (146, 151),
    }
    for cid in COMPONENT_IDS:
        c = summary["component_summaries"][cid]
        assert c["component_id"] == cid
        assert c["m7_candidate_id"] == M7_IDS[cid]
        assert (c["raw_feature_count"], c["encoded_feature_count"]) == expected_counts[cid]
        assert c["model_fingerprint"] == expected_fps[cid]
        assert c["training_reference_fingerprint"] == expected_ref_fps[cid]
        assert c["normalizer_metadata"]["reference_size"] == 974
        assert c["normalizer_metadata"]["fitted_on_training_only"] is True
        assert c["training_reference_stats"]["count"] == 974
        assert c["policy"] == "clinical_value_focused"
        assert c["model_params"]
        assert c["model_diagnostics"]
        inf_stat = summary["component_inference_stats"][cid]
        assert inf_stat["raw_feature_count"] == expected_counts[cid][0]
        assert inf_stat["encoded_feature_count"] == expected_counts[cid][1]
        assert inf_stat["normalized_predictions_finite"] is True
        assert 0.0 <= inf_stat["normalized_prediction_min"] <= inf_stat["normalized_prediction_max"] <= 1.0
    a_diag = summary["component_summaries"]["component_a_aft_ecog"]["model_diagnostics"]
    assert a_diag["convergence_status"] == "completed_fixed_rounds"
    assert a_diag["objective"] == "survival:aft"
    b_diag = summary["component_summaries"]["component_b_xgbcox_ecog"]["model_diagnostics"]
    assert b_diag["convergence_status"] == "completed_fixed_rounds"
    assert b_diag["objective"] == "survival:cox"
    c_diag = summary["component_summaries"]["component_c_rank_transfer"]["model_diagnostics"]
    assert c_diag["convergence_status"] == "converged"
    assert c_diag["optimizer_success"] is True
    assert fixed["execution"]["wall_seconds"] > 0.0


def test_k03_robustness_evidence_reproduces_all_13_scenarios() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, cfg_sha = load_k03_config(CONFIG_PATH)
    fixed = _load("k03_fixed_config_cv.json")
    rob = _load("k03_robustness_results.json")
    assert rob["schema_version"] == "k03-robustness-results-v1"
    assert rob["status"] == "PASS"
    assert rob["starting_checkpoint"] == "ab03bcc2cb661a1e32278737f254800d61f0da33"
    assert rob["k03_config_sha256"] == cfg_sha
    assert rob["m7_config_sha256"] == FROZEN_M7_CONFIG_SHA
    assert rob["m7_experiment_fingerprint"] == fixed["m7_experiment_fingerprint"]
    assert rob["candidate_id"] == rob["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    scenarios = rob["scenarios_evaluated"]
    assert len(scenarios) == 13
    assert set(scenarios) == {
        "S01", "S02_75pct", "S02_50pct", "S04", "S05a_ecg_absent",
        "S05b_qol_absent", "S05c_ecg_and_qol_absent", "S05d_longitudinal_absent",
        "S05e_prior_history_absent", "S03_input_ablation",
        "K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY",
    }
    scope = rob["scope"]
    assert scope["development_patients_only"] is True
    assert scope["confirmation_partition_accessed"] is False
    assert scope["clean_component_pipelines_and_frozen_normalizers_reused_unchanged"] is True
    assert scope["outcomes_unchanged_in_all_scenarios"] is True
    assert scope["preprocessing_refit_on_stressed_validation"] is False
    assert scope["stress_results_are_registry_robustness_proxies_not_trial_performance"] is True
    assert scope["component_scenario_predictions_loaded_from_checksum_validated_m7_local_checkpoints"] is True
    ens = rob["ensemble_robustness"]
    assert ens["clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert ens["worst_stress_scenario"] == "S05d_longitudinal_absent"
    assert ens["worst_stress_primary"] == pytest.approx(0.642222758886, abs=1e-12)
    assert ens["worst_stress_primary"] == pytest.approx(0.6422227588859797, abs=1e-12)
    assert ens["mean_stressed_primary"] == pytest.approx(0.647185483631, abs=1e-12)
    assert ens["mean_stressed_primary"] == pytest.approx(0.647185483631395, abs=1e-12)
    assert ens["worst_stress_delta"] < 0.0
    assert ens["mean_stressed_delta"] < 0.0
    assert set(ens["scenarios"]) == set(scenarios)
    worst_calc = min(scenarios, key=lambda sid: (ens["scenarios"][sid]["stressed_primary_c_index"], sid))
    assert worst_calc == ens["worst_stress_scenario"]
    mean_calc = float(np.mean([ens["scenarios"][sid]["stressed_primary_c_index"] for sid in scenarios]))
    assert mean_calc == pytest.approx(ens["mean_stressed_primary"], abs=1e-12)
    assert set(ens["scenario_fold_records"]) == set(scenarios)
    for sid in scenarios:
        sc = ens["scenarios"][sid]
        assert sc["scenario_id"] == sid
        assert sc["fold_count"] == 15
        assert len(sc["folds"]) == 15
        assert sc["outcomes_unchanged"] is True
        assert sc["preprocessing_refit_on_stress"] is False
        assert sc["clean_fitted_pipeline_reused"] is True
        assert 0.5 < sc["clean_primary_c_index"] < 0.75
        assert 0.5 < sc["stressed_primary_c_index"] < 0.75
        records = ens["scenario_fold_records"][sid]
        assert len(records) == 15
        for rec in records:
            assert rec["abs_diff"] <= 1e-12
            assert rec["abs_diff"] == 0.0
            assert rec["c_index"] == pytest.approx(rec["m7_evidence_c_index"], abs=1e-12)
            assert rec["delta_stressed_minus_clean"] == pytest.approx(
                rec["c_index"] - rec["clean_c_index"], abs=1e-12
            )
        for fold in sc["folds"]:
            assert fold["outcomes_unchanged"] is True
            assert fold["preprocessing_refit_on_stress"] is False
            assert fold["clean_fitted_pipeline_reused"] is True
            assert fold["delta_stressed_minus_clean"] == pytest.approx(
                fold["stressed_c_index"] - fold["clean_c_index"], abs=1e-12
            )
    assert ens["scenarios"]["S05d_longitudinal_absent"]["stressed_primary_c_index"] == pytest.approx(
        0.642222758886, abs=1e-12
    )
    comp_val = rob["component_robustness_checkpoint_validation"]
    assert set(comp_val) == set(M7_IDS.values())
    for m7_id, item in comp_val.items():
        assert item["scenario_folds_validated"] == 195
        assert item["max_abs_fold_score_diff_vs_m7"] == 0.0
        assert item["component_clean_score_max_abs_diff_vs_m7"] == 0.0
        assert item["all_13_scenarios_checked"] is True
        assert item["all_folds_checked"] is True
    ref = rob["accepted_m7_reference"]
    assert ref["clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert ref["worst_stressed_c_index"] == pytest.approx(0.642222758886, abs=1e-12)
    assert ref["worst_stress_scenario"] == "S05d_longitudinal_absent"
    assert ref["mean_stressed_c_index"] == pytest.approx(0.647185483631, abs=1e-12)
    rep = rob["reproduced_vs_accepted"]
    assert rep["clean_primary_abs_diff"] == 0.0
    assert rep["worst_stressed_abs_diff"] == 0.0
    assert rep["mean_stressed_abs_diff"] == 0.0
    assert rep["worst_scenario_equal"] is True
    assert rep["max_fold_scenario_abs_diff"] == 0.0
    assert rob["execution"]["wall_seconds"] > 0.0


def test_k03_notebook_readable_provenance_policy_and_deterministic_regeneration(
    tmp_path: Path,
) -> None:
    cfg, cfg_sha = load_k03_config(CONFIG_PATH)
    assert _sha(CONFIG_PATH) == cfg_sha
    assert _sha(K02_CONFIG_PATH) == FROZEN_K02_CONFIG_SHA
    assert _sha(K02_NOTEBOOK_PATH) == FROZEN_K02_NOTEBOOK_SHA
    assert _sha(K01_NOTEBOOK_PATH) == FROZEN_K01_NOTEBOOK_SHA
    assert _sha(K01_CONFIG_PATH) == FROZEN_K01_CONFIG_SHA
    assert _sha(M7_CONFIG_PATH) == FROZEN_M7_CONFIG_SHA
    assert _sha(M3_MANIFEST_PATH) == FROZEN_M3_MANIFEST_SHA
    for name, expected_sha in FROZEN_M7_EVIDENCE_SHAS.items():
        assert _sha(REPORTS / name) == expected_sha, name
    for name, expected_sha in FROZEN_K02_EVIDENCE_SHAS.items():
        assert _sha(REPORTS / name) == expected_sha, name
    if (DATA_ROOT / "train.csv").is_file():
        contract, _bundle = verify_frozen_m3_framework(DATA_ROOT, M3_CONFIG_PATH, M3_MANIFEST_PATH)
        assert contract.m3_manifest_sha256 == FROZEN_M3_MANIFEST_SHA
        raw_manifest = json.loads(RAW_MANIFEST_PATH.read_text(encoding="utf-8"))
        assert raw_manifest["file_count"] == 19
        assert len(raw_manifest["files"]) == 19
        for entry in raw_manifest["files"]:
            path = REPO_ROOT / entry["path"]
            assert _sha(path) == entry["sha256"], entry["path"]
            assert path.stat().st_size == entry["size_bytes"]
    prov = _load("k03_notebook_provenance.json")
    assert prov["schema_version"] == K03_NOTEBOOK_SCHEMA == "k03-notebook-provenance-v1"
    assert prov["starting_repository_commit"] == "ab03bcc2cb661a1e32278737f254800d61f0da33"
    assert prov["starting_checkpoint"] == "ab03bcc2cb661a1e32278737f254800d61f0da33"
    assert prov["candidate_id"] == "ENS_K02_XGBCOX_RANK"
    assert prov["generator_version"] == K03_NOTEBOOK_GENERATOR_VERSION
    assert prov["source_exporter_version"] == K03_SOURCE_EXPORTER_VERSION
    assert prov["notebook_path"] == "notebooks/k03_three_family_ensemble.ipynb"
    assert prov["notebook_sha256"] == _sha(NOTEBOOK_PATH)
    assert prov["notebook_size_bytes"] == NOTEBOOK_PATH.stat().st_size
    assert prov["code_only"] is True and prov["notebook_has_outputs"] is False
    assert prov["execution_counts_present"] is False
    assert prov["locked_config_file_sha256"] == cfg_sha
    assert prov["locked_config_canonical_sha256"] == cfg_sha
    assert prov["m3_validation_config_sha256"] == _sha(M3_CONFIG_PATH)
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert all(not c.get("outputs") for c in code_cells)
    assert all(c.get("execution_count") is None for c in code_cells)
    assert len(notebook["cells"]) == 52
    assert len(code_cells) == 41
    sections = prov["notebook_sections"]
    assert len(sections) == 9
    assert [s["section"] for s in sections] == list(range(1, 10))
    all_md = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown")
    expected_titles = [
        "1. Configuration and imports",
        "2. Data loading and validation",
        "3. Feature engineering for three component spaces",
        "4. Frozen development partition reconstruction",
        "5. Training-only preprocessing",
        "6. Three-component ensemble model training",
        "7. Test inference and ECDF normalization",
        "8. Submission generation and validation",
        "9. Aggregate execution summary",
    ]
    for title in expected_titles:
        assert f"## {title}" in all_md
    scan = prov["source_payload_policy"]["notebook_cell_validation_scan"]
    assert scan["code_cell_count"] == 41
    assert scan["all_code_cells_compile"] is True
    assert scan["future_annotations_in_every_code_cell"] is True
    assert scan["plain_python_source_cells"] is True
    assert scan["local_project_import_nodes"] == []
    assert scan["forbidden_import_nodes"] == []
    assert scan["forbidden_dynamic_call_nodes"] == []
    assert scan["forbidden_text_pattern_hits"] == {}
    assert scan["all_section_headings_present"] is True
    assert scan["no_prohibited_source_mechanisms"] is True
    policy = prov["source_payload_policy"]
    assert policy["plain_readable_python_cells"] is True
    for key in (
        "base64_encoded_source_present",
        "compressed_source_payloads_present",
        "embedded_zip_modules_present",
        "runtime_module_extraction_or_reconstruction",
        "dynamic_exec_of_source_strings",
        "obfuscated_python_present",
        "runtime_imports_from_local_project_repository",
    ):
        assert policy[key] is False, key
    full_source = "\n".join("".join(c["source"]) for c in code_cells)
    for forbidden in ("base64", "zlib", "pip install", "wheelhouse", "exec(", "eval("):
        assert forbidden not in full_source.lower()
    import_cell = next("".join(c["source"]) for c in code_cells if c.get("id") == "k03-s01-imports")
    for import_line in (
        "import numpy as np",
        "import pandas as pd",
        "import scipy",
        "import xgboost as xgb",
    ):
        assert import_line in import_cell
    tree = ast.parse(import_cell)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"__import__", "exec", "eval", "compile"}
    diag_cell = next(
        "".join(c["source"]) for c in code_cells if c.get("id") == "k03-s01-dependency-diagnostics"
    )
    for token in (
        "importlib.metadata",
        "importlib.util",
        "find_spec",
        "DEPENDENCY_DIAGNOSTIC",
        "module_available",
        "distribution_available",
        "distribution_version",
        "loaded_module_version",
        "2.5.5",
        "2.3.3",
        "1.18.1",
        "3.5.0",
    ):
        assert token in diag_cell
    assert "pip install" not in diag_cell.lower()
    assert "raise " not in diag_cell
    assert "K03_DATA_ROOT" in full_source and "K03_SUBMISSION_PATH" in full_source
    assert "/kaggle/input/competitions/novartis-breastcancer" in full_source
    assert "/kaggle/working/submission.csv" in full_source
    for token in (
        "ENS_K02_XGBCOX_RANK",
        "REF_K02_AFT_ECOG_CLEAN",
        "M7_XGBCOX_ECOG_CLEAN",
        "M7_RANK_TRANSFER_CLEAN",
        "F_SHARED_TRANSFER_V2",
        "survival:aft",
        "survival:cox",
        "max_iter",
        "pairwise",
        "training_reference_empirical_cdf_midrank",
        "midrank",
    ):
        assert token in full_source
    prov_check = _verify_provenance_against_repo(
        repo_root=REPO_ROOT, notebook_path=NOTEBOOK_PATH, provenance_path=PROVENANCE_PATH
    )
    assert prov_check["provenance_checks_passed"] is True
    assert prov_check["notebook_sha256_matches_file"] is True
    assert prov_check["source_file_hashes_match_repo"] is True
    assert prov_check["source_definition_hashes_match_repo"] is True
    assert prov_check["source_definitions_present_verbatim_in_mapped_cells"] is True
    assert prov_check["source_definition_cell_mappings_valid"] is True
    assert prov_check["readable_source_policy_scan_passed"] is True
    assert prov_check["starting_repository_commit"] == "ab03bcc2cb661a1e32278737f254800d61f0da33"
    src_prov = prov["source_provenance"]
    assert src_prov["source_file_count"] == 12
    assert src_prov["source_definition_count"] == len(prov["source_definitions"]) > 200
    assert src_prov["source_definition_count"] == 231
    assert src_prov["deduplicated_definition_count"] == 1
    assert src_prov["starting_repository_commit"] == "ab03bcc2cb661a1e32278737f254800d61f0da33"
    assert src_prov["source_definition_provenance_inspectable"] is True
    assert "src/novartis_pfs/deployment/k03_pipeline.py" in {x["path"] for x in src_prov["source_files"]}
    assert "src/novartis_pfs/modeling/m7_models.py" in {x["path"] for x in src_prov["source_files"]}
    for defn in prov["source_definitions"]:
        for key in (
            "notebook_cell_index",
            "notebook_cell_id",
            "source_file",
            "symbols",
            "source_line_start",
            "source_line_end",
            "source_file_sha256",
            "source_definition_sha256",
        ):
            assert key in defn
    assert cfg_sha in full_source
    dep_manifest = prov["runtime_dependency_manifest"]
    assert dep_manifest["required_import_modules"] == ["numpy", "pandas", "scipy", "xgboost"]
    assert dep_manifest["pinned_runtime_packages"] == [
        "numpy==2.5.5", "pandas==2.3.3", "scipy==1.18.1", "xgboost-cpu==3.5.0"
    ]
    assert dep_manifest["pinned_versions_reference"]["xgboost-cpu"] == "3.5.0"
    assert dep_manifest["configured_via_kaggle_install_dependencies"] is True
    assert dep_manifest["runtime_dependency_diagnostics_section_present"] is True
    assert dep_manifest["dependency_availability_and_version_diagnostics_present"] is True
    assert dep_manifest["dependency_version_diagnostics_informational_only"] is True
    assert dep_manifest["runtime_dependency_installation_commands_present"] is False
    assert dep_manifest["custom_dependency_bundles_supported"] is False
    assert dep_manifest["xgboost_cpu_backend"] is True
    assert dep_manifest["gpu_required"] is False
    assert dep_manifest["runtime_install_attempted"] is False
    assert dep_manifest["internet_access_required"] is False
    for absent in ("lifelines", "autograd-gamma", "scikit-learn", "scikit-survival"):
        assert absent in dep_manifest["intentionally_absent"]
    embedded = prov["embedded_data_policy"]
    assert all(v is False for v in embedded.values())
    dynamic = prov["dynamic_inference_contract"]
    assert dynamic["default_kaggle_competition_data_root"] == "/kaggle/input/competitions/novartis-breastcancer"
    assert dynamic["output_path"] == "/kaggle/working/submission.csv"
    assert dynamic["test_patient_count_hardcoded"] is False
    assert dynamic["patient_identities_hardcoded"] is False
    assert dynamic["hidden_test_cohort_size_assumed"] is False
    assert dynamic["internet_access_prohibited"] is True
    regen_path = tmp_path / "regen_k03.ipynb"
    regen_prov = build_k03_notebook(
        repo_root=REPO_ROOT,
        config_path=CONFIG_PATH,
        notebook_path=regen_path,
        provenance_path=None,
    )
    assert _sha(regen_path) == _sha(NOTEBOOK_PATH) == regen_prov["notebook_sha256"]


def test_k03_local_notebook_parity_evidence() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, cfg_sha = load_k03_config(CONFIG_PATH)
    parity = _load("k03_local_notebook_parity.json")
    assert parity["schema_version"] == "k03-local-notebook-parity-v1"
    assert parity["parity_status"] == "PASS"
    assert parity["notebook_path"] == "notebooks/k03_three_family_ensemble.ipynb"
    assert parity["notebook_sha256"] == _sha(NOTEBOOK_PATH)
    assert parity["new_notebook_provenance_sha256"] == _sha(PROVENANCE_PATH)
    assert parity["locked_config_file_sha256"] == cfg_sha
    assert parity["m3_validation_config_sha256"] == _sha(M3_CONFIG_PATH)
    prov_check = parity["new_notebook_provenance"]
    assert prov_check["provenance_checks_passed"] is True
    regen = parity["deterministic_regeneration"]
    assert regen["matches_committed_notebook"] is True
    assert regen["regenerated_notebook_sha256"] == _sha(NOTEBOOK_PATH)
    comp = parity["pairwise_comparisons"]["authoritative_local_vs_generated_k03_notebook"]
    assert comp["pair_passes"] is True
    assert comp["tolerance"] == 1e-12
    assert comp["locked_config_equal"] is True
    membership = comp["training_membership"]
    assert membership["development_patients_left"] == 974
    assert membership["development_patients_right"] == 974
    assert membership["development_membership_sha256_equal"] is True
    assert membership["confirmation_patient_count_left"] == 172
    assert membership["confirmation_patient_count_right"] == 172
    assert membership["split_fingerprints_verified_left"] is True
    assert membership["split_fingerprints_verified_right"] is True
    assert membership["training_target_counts_equal"] is True
    assert membership["membership_passes"] is True
    training_parity = comp["component_training_parity"]
    inference_parity = comp["component_inference_parity"]
    assert set(training_parity) == set(COMPONENT_IDS)
    assert set(inference_parity) == set(COMPONENT_IDS)
    expected_counts = {
        "component_a_aft_ecog": 39,
        "component_b_xgbcox_ecog": 39,
        "component_c_rank_transfer": 151,
    }
    expected_fps = {
        "component_a_aft_ecog": "082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6",
        "component_b_xgbcox_ecog": "1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7",
        "component_c_rank_transfer": "da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763",
    }
    for cid in COMPONENT_IDS:
        tp = training_parity[cid]
        assert tp["component_pair_passes"] is True
        assert tp["component_identity_equal"] is True
        assert tp["raw_feature_names_order_equal"] is True
        assert tp["raw_missingness_masks_equal"] is True
        assert tp["raw_feature_values_max_abs_diff"] == 0.0
        assert tp["raw_feature_values_exact"] is True
        assert tp["encoded_feature_names_order_equal"] is True
        assert tp["encoded_missingness_masks_equal"] is True
        assert tp["encoded_feature_values_max_abs_diff"] == 0.0
        assert tp["encoded_feature_count_left"] == expected_counts[cid]
        assert tp["encoded_feature_count_right"] == expected_counts[cid]
        assert tp["model_params_equal"] is True
        assert tp["model_diagnostics_equal"] is True
        assert tp["model_fingerprint_equal"] is True
        assert tp["model_fingerprint_left"] == expected_fps[cid]
        assert tp["training_reference_fingerprint_equal"] is True
        assert tp["training_reference_stats_equal"] is True
        assert tp["normalizer_metadata_equal"] is True
        assert tp["normalizer_reference_sorted_max_abs_diff"] == 0.0
        assert tp["preprocessor_manifest_equal"] is True
        ip = inference_parity[cid]
        assert ip["component_pair_passes"] is True
        assert ip["raw_feature_names_order_equal"] is True
        assert ip["raw_missingness_masks_equal"] is True
        assert ip["raw_feature_values_max_abs_diff"] == 0.0
        assert ip["encoded_feature_names_order_equal"] is True
        assert ip["encoded_missingness_masks_equal"] is True
        assert ip["encoded_feature_values_max_abs_diff"] == 0.0
        assert ip["raw_prediction_max_abs_diff"] == 0.0
        assert ip["raw_prediction_rank_identical"] is True
        assert ip["normalized_prediction_max_abs_diff"] == 0.0
        assert ip["normalized_prediction_rank_identical"] is True
        assert ip["normalized_predictions_finite"] is True
        assert ip["normalized_predictions_in_unit_interval"] is True
        assert ip["normalizer_metadata_equal"] is True
    ens = comp["ensemble_and_submission_parity"]
    assert ens["ensemble_and_submission_passes"] is True
    assert ens["inference_row_count_left"] == ens["inference_row_count_right"] == 6
    assert ens["ids_order_equal"] is True
    assert ens["submission_columns_order_equal"] is True
    assert ens["ensemble_prediction_max_abs_diff"] == 0.0
    assert ens["ensemble_prediction_rank_identical"] is True
    assert ens["ensemble_prediction_rank_spearman"] == pytest.approx(1.0, abs=1e-12)
    assert ens["predictions_finite_numeric"] is True
    assert ens["predictions_normalized_risk_in_unit_interval"] is True
    assert ens["submission_file_row_count_left"] == ens["submission_file_row_count_right"] == 6
    assert ens["submission_file_id_order_equal"] is True
    assert ens["submission_file_prediction_max_abs_diff"] == 0.0
    for key in ("left_submission_validation", "right_submission_validation"):
        val = ens[key]
        assert val["row_count"] == 6
        assert val["ids_match_test"] is True
        assert val["predictions_finite_numeric"] is True
        assert val["file_utf8_valid"] is True
        assert val["row_order_matches_input"] is True
    validations = parity["submission_validation"]
    for key in ("authoritative_local_pipeline", "generated_k03_notebook"):
        v = validations[key]
        assert v["row_count"] == 6
        assert v["ids_match_test"] is True
        assert v["predictions_finite_numeric"] is True
        assert v["file_utf8_valid"] is True
        assert v["row_order_matches_input"] is True
    synth = parity["synthetic_fixture_parity"]
    assert synth["n_rows"] == 37
    assert synth["all_pairs_pass"] is True
    assert all(synth["fixture_characteristics"].values())
    assert synth["training_parity_during_synthetic_notebook_run"]["development_membership_sha256_equal"] is True
    assert all(
        synth["training_parity_during_synthetic_notebook_run"]["component_model_fingerprints_equal"].values()
    )
    assert all(
        synth["training_parity_during_synthetic_notebook_run"]["component_training_reference_fingerprints_equal"].values()
    )
    spair = synth["pairwise_comparisons"]["authoritative_local_vs_generated_k03_notebook"]
    assert spair["pair_passes"] is True
    assert set(spair["component_inference_parity"]) == set(COMPONENT_IDS)
    for cid, ip in spair["component_inference_parity"].items():
        assert ip["component_pair_passes"] is True
        assert ip["raw_feature_values_max_abs_diff"] == 0.0
        assert ip["encoded_feature_values_max_abs_diff"] == 0.0
        assert ip["raw_prediction_max_abs_diff"] == 0.0
        assert ip["normalized_prediction_max_abs_diff"] == 0.0
        assert ip["normalized_prediction_rank_identical"] is True
        assert ip["raw_prediction_rank_identical"] is True
    sens = spair["ensemble_and_submission_parity"]
    assert sens["inference_row_count_left"] == sens["inference_row_count_right"] == 37
    assert sens["ids_order_equal"] is True
    assert sens["submission_columns_order_equal"] is True
    assert sens["ensemble_prediction_max_abs_diff"] == 0.0
    assert sens["ensemble_prediction_rank_identical"] is True
    assert sens["predictions_finite_numeric"] is True
    assert sens["predictions_normalized_risk_in_unit_interval"] is True
    assert sens["submission_file_row_count_left"] == sens["submission_file_row_count_right"] == 37
    assert sens["submission_file_id_order_equal"] is True
    assert sens["submission_file_prediction_max_abs_diff"] == 0.0
    assert sens["right_submission_validation"]["row_order_matches_input"] is True
    assert synth["notebook_sample_submission_summary"]["row_count"] == 37
    assert synth["notebook_sample_submission_summary"]["validated"] is True
    row_order = parity["row_order_invariance_parity"]
    assert row_order["all_checks_pass"] is True
    perm = row_order["permuted_fixture"]
    assert perm["row_count"] == 37
    assert perm["submission_order_matches_permuted_input"] is True
    assert perm["local_vs_notebook"]["pair_passes"] is True
    assert perm["notebook_prediction_max_abs_diff_vs_original_row_order"] == 0.0
    assert perm["local_prediction_max_abs_diff_vs_original_row_order"] == 0.0
    rev = row_order["reverse_order_and_shuffled_tables"]
    assert rev["row_count"] == 37
    assert rev["submission_order_matches_reversed_input"] is True
    assert rev["supplementary_tables_shuffled_independently"] is True
    assert rev["local_vs_notebook"]["pair_passes"] is True
    assert rev["notebook_prediction_max_abs_diff_vs_original_row_order"] == 0.0
    assert rev["local_prediction_max_abs_diff_vs_original_row_order"] == 0.0
    batch = parity["batch_composition_invariance_parity"]
    assert batch["all_checks_pass"] is True
    assert batch["subsets_tested"] == [1, 5, 11]
    assert batch["full_cohort_size"] == 37
    for key, rec in batch["invariance_records"].items():
        assert rec["batch_invariance_passes"] is True
        assert rec["submission_order_matches_input"] is True
        assert rec["prediction_max_abs_diff_vs_full_cohort_same_patients"] == 0.0
        assert all(v == 0.0 for v in rec["component_norm_max_abs_diff_vs_full_cohort"].values())
    nb_subset = batch["notebook_subset_comparison"]
    assert nb_subset["subset_size"] == 11
    assert nb_subset["submission_order_matches_input"] is True
    assert nb_subset["local_vs_notebook"]["pair_passes"] is True
    assert nb_subset["local_vs_notebook"]["ensemble_and_submission_parity"]["ensemble_prediction_max_abs_diff"] == 0.0
    stdout_info = parity["notebook_stdout_aggregate_only"]
    assert stdout_info["stdout_contains_locked_candidate_id"] is True
    assert stdout_info["stdout_contains_patient_id_like_lines"] is False
    assert stdout_info["explicit_dependency_diagnostic_lines_present"] is True
    assert len(stdout_info["dependency_diagnostic_lines"]) == 4
    for line in stdout_info["dependency_diagnostic_lines"]:
        assert line.startswith("DEPENDENCY_DIAGNOSTIC ")
        assert "module_available=True" in line
        assert "distribution_available=True" in line
        assert "pinned_version=" in line


def test_k03_notebook_actual_execution_dynamic_fixture_no_patient_ids_and_preservation(
    tmp_path: Path,
) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    fixture_root = tmp_path / "fixture"
    write_synthetic_inference_fixture(
        DATA_ROOT,
        fixture_root,
        n_rows=5,
        seed_tag="k03_nb_exec",
        mixed_studytpe=True,
        unseen_categories=True,
        missing_ecog_patients=True,
        include_sample_submission=True,
        extra_target_columns=True,
        duplicate_ecog_keys=True,
    )
    output = tmp_path / "submission.csv"
    ns, stdout = execute_k03_notebook(
        NOTEBOOK_PATH,
        env_overrides={
            "K03_DATA_ROOT": str(DATA_ROOT.resolve()),
            "K03_INFERENCE_ROOT": str(fixture_root.resolve()),
            "K03_INFERENCE_SPLIT": "test",
            "K03_SUBMISSION_PATH": str(output),
        },
    )
    result = ns["K03_RESULT"]
    summary = ns["_K03_SUMMARY"]
    test_ids = [str(x) for x in pd.read_csv(fixture_root / "test.csv", dtype=str)["USUBJID"]]
    assert result.submission_path == output.as_posix()
    assert output.is_file()
    val = validate_submission_file(output, test_ids)
    assert val["row_count"] == 5
    assert val["ids_match_test"] is True
    assert val["predictions_finite_numeric"] is True
    assert val["file_utf8_valid"] is True
    assert val["row_order_matches_input"] is True
    frame = pd.read_csv(output, dtype={"USUBJID": str})
    assert frame["USUBJID"].tolist() == test_ids
    assert frame.columns.tolist() == ["USUBJID", "prediction"]
    preds = frame["prediction"].to_numpy(dtype=float)
    assert np.isfinite(preds).all()
    assert np.all(preds >= 0.0) and np.all(preds <= 1.0)
    assert summary["candidate_id"] == summary["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert summary["development_patients"] == 974
    assert summary["inference_patients"] == 5
    assert summary["split_fingerprints_verified"] is True
    assert summary["training_target_counts"] == {"n_patients": 974, "events": 515, "censored": 459}
    assert summary["component_order"] == list(COMPONENT_IDS)
    assert summary["ensemble"]["equal_weights"] is True
    assert summary["ensemble"]["higher_is_higher_risk"] is True
    assert summary["component_summaries"]["component_a_aft_ecog"]["raw_feature_count"] == 30
    assert summary["component_summaries"]["component_a_aft_ecog"]["encoded_feature_count"] == 39
    assert summary["component_summaries"]["component_b_xgbcox_ecog"]["raw_feature_count"] == 30
    assert summary["component_summaries"]["component_b_xgbcox_ecog"]["encoded_feature_count"] == 39
    assert summary["component_summaries"]["component_c_rank_transfer"]["raw_feature_count"] == 146
    assert summary["component_summaries"]["component_c_rank_transfer"]["encoded_feature_count"] == 151
    assert summary["component_summaries"]["component_a_aft_ecog"]["model_diagnostics"]["convergence_status"] == "completed_fixed_rounds"
    assert summary["component_summaries"]["component_b_xgbcox_ecog"]["model_diagnostics"]["convergence_status"] == "completed_fixed_rounds"
    assert summary["component_summaries"]["component_c_rank_transfer"]["model_diagnostics"]["convergence_status"] == "converged"
    assert summary["ensemble_prediction_stats"]["finite"] is True
    assert summary["ensemble_prediction_stats"]["normalized_risk_in_unit_interval"] is True
    assert summary["submission_summary"]["ids_match_test"] is True
    assert summary["sample_submission_summary"]["validated"] is True
    assert summary["sample_submission_summary"]["row_count"] == 5
    # Stdout is aggregate-only and carries explicit dependency diagnostics; no patient IDs.
    for pid in test_ids:
        assert pid not in stdout
    assert "K03_RESULT" not in stdout
    assert "ENS_K02_XGBCOX_RANK" in stdout
    assert stdout.count("DEPENDENCY_DIAGNOSTIC ") == 4
    assert "READY_FOR_MANUAL_SUBMISSION: " in stdout
    # No real patient identifiers in committed K03 notebook/config/reports/docs.
    ids = _all_real_ids()
    assert len(ids) == 1152
    files = [
        NOTEBOOK_PATH,
        CONFIG_PATH,
        REPORTS / "k03_fixed_config_cv.json",
        REPORTS / "k03_robustness_results.json",
        PROVENANCE_PATH,
        PARITY_PATH,
    ]
    for extra in ("K03_calibration_readiness.md", "K03_offline_dependency_report.md"):
        p = REPORTS / extra
        if p.is_file():
            files.append(p)
    for path in files:
        text = path.read_text(encoding="utf-8")
        tokens = set(re.findall(r"\b[0-9a-f]{16}\b", text))
        assert not (tokens & ids), path.name
    notebook_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "PROGRESSDAY" in notebook_text
    assert "train.csv" in notebook_text
    assert "write_submission_csv" in notebook_text
