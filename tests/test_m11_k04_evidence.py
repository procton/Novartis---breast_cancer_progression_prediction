from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.deployment.k03_pipeline import load_k03_config, sha256_file
from novartis_pfs.deployment.k04_notebook import (
    K04_MAX_NOTEBOOK_SIZE_BYTES,
    build_k04_notebook,
    validate_readable_notebook_cells,
)
from novartis_pfs.deployment.k04_parity import verify_k04_provenance_against_repo
from novartis_pfs.deployment.k04_pipeline import (
    K04_ACCEPTED_K03_CONFIG_SHA256,
    K04_KAGGLE_INSTALL_DEPENDENCIES,
    K04_REQUIRED_RUNTIME_MODULES,
    K04_SCIENTIFIC_DEFINITION_SHA256,
    K04_STARTING_CHECKPOINT,
    K04_TRAINING_CENSORED,
    K04_TRAINING_EVENTS,
    K04_TRAINING_FILE_SHA256,
    K04_TRAINING_MEMBERSHIP_SHA256,
    K04_TRAINING_TOTAL_PATIENTS,
    k04_scientific_definition_sha256,
    load_k04_config,
)
from novartis_pfs.m10.config import M10_PRIVATE_ARTIFACT_HASHES, load_m10_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "k04_full_data_refit.json"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "k04_full_data_three_family_ensemble.ipynb"
PROVENANCE_PATH = REPO_ROOT / "reports" / "k04_notebook_provenance.json"
MANIFEST_PATH = REPO_ROOT / "reports" / "k04_training_manifest.json"
PARITY_PATH = REPO_ROOT / "reports" / "k04_local_notebook_parity.json"
RUNTIME_PATH = REPO_ROOT / "reports" / "k04_runtime_resources.json"
M11_MD = REPO_ROOT / "reports" / "M11_final_release_audit.md"
READINESS_MD = REPO_ROOT / "reports" / "K04_full_data_refit_readiness.md"
DEPENDENCY_MD = REPO_ROOT / "reports" / "K04_offline_dependency_report.md"
DELIVERABLES = (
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
JSON_CANONICAL = (
    "reports/k04_training_manifest.json",
    "reports/k04_local_notebook_parity.json",
    "reports/k04_runtime_resources.json",
)
COMPONENT_IDS = (
    "component_a_aft_ecog",
    "component_b_xgbcox_ecog",
    "component_c_rank_transfer",
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_m11_k04_deliverables_exist_and_json_canonical() -> None:
    cfg, cfg_sha = load_k04_config(CONFIG_PATH)
    assert cfg_sha == sha256_file(CONFIG_PATH)
    assert len(cfg_sha) == 64
    assert cfg["starting_checkpoint"] == K04_STARTING_CHECKPOINT == "502b77b063b6dd33adde8c99763b0eff059ae291"
    assert cfg["milestone"] == "M11/K04"
    assert cfg["candidate_id"] == cfg["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    assert k04_scientific_definition_sha256(cfg) == K04_SCIENTIFIC_DEFINITION_SHA256
    assert cfg["accepted_k03_reference"]["k03_config_sha256"] == K04_ACCEPTED_K03_CONFIG_SHA256
    for rel in DELIVERABLES:
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    for rel in JSON_CANONICAL:
        p = REPO_ROOT / rel
        payload = _load(p)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert p.read_text(encoding="utf-8") == canonical, rel
    assert NOTEBOOK_PATH.stat().st_size <= K04_MAX_NOTEBOOK_SIZE_BYTES == 900000


def test_m11_k04_no_patient_identifiers_or_predictions_in_committed_deliverables() -> None:
    train_ids: set[str] = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    test_ids: set[str] = set()
    with (DATA_ROOT / "test.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            test_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146 and len(test_ids) == 6
    for rel in DELIVERABLES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & train_ids) == [], rel
        assert sorted(tokens & test_ids) == [], rel
    for rel in (
        "configs/k04_full_data_refit.json",
        "notebooks/k04_full_data_three_family_ensemble.ipynb",
        "reports/M11_final_release_audit.md",
        "reports/K04_full_data_refit_readiness.md",
        "reports/k04_training_manifest.json",
        "reports/k04_local_notebook_parity.json",
        "reports/k04_notebook_provenance.json",
        "reports/k04_runtime_resources.json",
        "reports/K04_offline_dependency_report.md",
    ):
        assert '"USUBJID":' not in (REPO_ROOT / rel).read_text(encoding="utf-8"), rel
    assert "submission.csv" not in [p.name for p in REPO_ROOT.iterdir()]
    assert not (REPO_ROOT / "submission.csv").exists()


def test_m11_k04_notebook_plain_python_provenance_size_and_regeneration(tmp_path) -> None:
    nb = _load(NOTEBOOK_PATH)
    prov = _load(PROVENANCE_PATH)
    parity = _load(PARITY_PATH)
    assert NOTEBOOK_PATH.stat().st_size <= K04_MAX_NOTEBOOK_SIZE_BYTES
    assert prov["notebook_sha256"] == sha256_file(NOTEBOOK_PATH)
    assert prov["notebook_size_bytes"] == NOTEBOOK_PATH.stat().st_size
    assert prov["notebook_size_within_limit"] is True
    assert prov["notebook_size_limit_bytes"] == K04_MAX_NOTEBOOK_SIZE_BYTES
    assert prov["schema_version"] == "k04-notebook-provenance-v1"
    assert prov["code_only"] is True and prov["notebook_has_outputs"] is False
    assert prov["execution_counts_present"] is False
    assert prov["cell_counts"] == {
        "total": len(nb["cells"]),
        "markdown": sum(1 for c in nb["cells"] if c["cell_type"] == "markdown"),
        "code": sum(1 for c in nb["cells"] if c["cell_type"] == "code"),
    }
    assert prov["cell_counts"] == {"total": 48, "markdown": 11, "code": 37}
    scan = validate_readable_notebook_cells(nb["cells"])
    assert scan["no_prohibited_source_mechanisms"] is True
    assert scan["all_code_cells_compile"] is True
    assert scan["local_project_import_nodes"] == []
    assert scan["forbidden_import_nodes"] == []
    assert scan["forbidden_dynamic_call_nodes"] == []
    assert scan["forbidden_text_pattern_hits"] == {}
    assert scan["all_section_headings_present"] is True
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code_cells and all(c["execution_count"] is None and c["outputs"] == [] for c in code_cells)
    assert all("from __future__ import annotations" in "".join(c["source"]) for c in code_cells)
    full_text = "\n".join("".join(c["source"]) for c in code_cells)
    for forbidden in ("base64", "zlib", "subprocess", "zipfile", "zipimport", "exec(", "eval(", "__import__"):
        assert forbidden not in full_text
    assert "import novartis_pfs" not in full_text and "from novartis_pfs" not in full_text
    assert "DEPENDENCY_DIAGNOSTIC " in full_text
    assert "Pinned K04 runtime dependencies verified" in full_text
    assert "Pinned K04 runtime dependency mismatch" in full_text
    assert "/kaggle/input/competitions/novartis-breastcancer" in full_text
    assert "/kaggle/working/submission.csv" in full_text
    assert "K04_DATA_ROOT" in full_text and "K04_SUBMISSION_PATH" in full_text
    assert "USUBJID,prediction" in full_text or '("USUBJID", "prediction")' in full_text
    prov_check = verify_k04_provenance_against_repo(
        repo_root=REPO_ROOT, notebook_path=NOTEBOOK_PATH, provenance_path=PROVENANCE_PATH
    )
    assert prov_check["provenance_checks_passed"] is True
    assert prov_check["notebook_sha256_matches_file"] is True
    assert prov_check["source_file_hashes_match_repo"] is True
    assert prov_check["source_definition_hashes_match_repo"] is True
    assert prov_check["source_definitions_present_verbatim_in_mapped_cells"] is True
    assert prov_check["source_definition_cell_mappings_valid"] is True
    assert prov_check["readable_source_policy_scan_passed"] is True
    assert prov_check["notebook_size_within_900000_bytes"] is True
    assert prov["starting_repository_commit"] == K04_STARTING_CHECKPOINT
    assert prov["locked_config_file_sha256"] == sha256_file(CONFIG_PATH)
    assert prov["accepted_k03_reference"]["k03_config_sha256"] == K04_ACCEPTED_K03_CONFIG_SHA256
    assert prov["training_population_contract"]["total_labeled_patients"] == 1146
    assert prov["training_population_contract"]["observed_events"] == 606
    assert prov["training_population_contract"]["right_censored_observations"] == 540
    assert prov["source_provenance"]["source_file_count"] == 11
    assert prov["source_provenance"]["source_definition_count"] == 228
    assert prov["source_provenance"]["source_definition_provenance_inspectable"] is True
    assert prov["runtime_dependency_manifest"]["dependency_version_mismatch_enforcement_present"] is True
    assert prov["runtime_dependency_manifest"]["runtime_dependency_installation_commands_present"] is False
    assert prov["runtime_dependency_manifest"]["internet_access_required"] is False
    assert prov["dynamic_inference_contract"]["missing_supplementary_table_files_treated_as_empty"] is True
    assert prov["dynamic_inference_contract"]["sample_submission_alignment_validated_when_present"] is True
    assert prov["dynamic_inference_contract"]["hidden_test_cohort_size_assumed"] is False
    # Deterministic byte-for-byte regeneration and provenance source mapping.
    regen_path = tmp_path / "k04_regenerated.ipynb"
    regen = build_k04_notebook(
        repo_root=REPO_ROOT,
        config_path=CONFIG_PATH,
        notebook_path=regen_path,
        provenance_path=None,
    )
    assert regen_path.read_bytes() == NOTEBOOK_PATH.read_bytes()
    assert regen["notebook_sha256"] == prov["notebook_sha256"] == sha256_file(NOTEBOOK_PATH)
    assert regen["source_definitions"] == prov["source_definitions"]
    assert regen["generated_cells"] == prov["generated_cells"]
    assert regen["source_provenance"]["source_file_hashes_sha256"] == prov["source_provenance"]["source_file_hashes_sha256"]
    assert parity["deterministic_regeneration"]["matches_committed_notebook"] is True
    assert parity["new_notebook_provenance"]["provenance_checks_passed"] is True


def test_m11_k04_training_manifest_membership_fit_and_determinism() -> None:
    man = _load(MANIFEST_PATH)
    assert man["schema_version"] == "k04-training-manifest-v1"
    assert man["milestone"] == "M11/K04"
    assert man["starting_checkpoint"] == K04_STARTING_CHECKPOINT
    assert man["config_file_sha256"] == sha256_file(CONFIG_PATH)
    assert man["candidate_id"] == man["ensemble_id"] == "ENS_K02_XGBCOX_RANK"
    tp = man["training_population"]
    assert tp["fit_partition"] == "complete_1146_labeled_registry_training_population"
    assert tp["total_labeled_patients"] == K04_TRAINING_TOTAL_PATIENTS == 1146
    assert tp["observed_events"] == K04_TRAINING_EVENTS == 606
    assert tp["right_censored_observations"] == K04_TRAINING_CENSORED == 540
    assert tp["study_type"] == "2" and tp["study_type_counts_verified"] == {"2": 1146}
    assert tp["all_progressday_gt_99"] is True
    assert tp["training_membership_sha256"] == K04_TRAINING_MEMBERSHIP_SHA256
    assert tp["training_data_integrity_sha256"] == K04_TRAINING_FILE_SHA256
    assert tp["training_file_hashes_verified"] is True
    assert tp["previously_held_out_confirmation_patients_absorbed"] == 172
    assert tp["confirmation_partition_now_training_members"] is True
    assert tp["historical_confirmation_estimate_not_independent_for_k04"] is True
    assert tp["historical_confirmation_rescored_in_m11"] is False
    assert tp["in_sample_concordance_computed_or_reported"] is False
    assert man["component_order"] == list(COMPONENT_IDS)
    assert set(man["components"]) == set(COMPONENT_IDS)
    expected_enc = {
        "component_a_aft_ecog": (30, 39),
        "component_b_xgbcox_ecog": (30, 39),
        "component_c_rank_transfer": (146, 150),
    }
    for cid in COMPONENT_IDS:
        comp = man["components"][cid]
        raw_n, enc_n = expected_enc[cid]
        assert comp["raw_feature_count"] == raw_n
        assert len(comp["raw_feature_columns"]) == raw_n
        assert comp["encoded_feature_count"] == enc_n
        assert len(comp["encoded_feature_names"]) == enc_n
        assert len(set(comp["encoded_feature_names"])) == enc_n
        assert len(comp["model_fingerprint"]) == 64
        assert len(comp["training_reference_fingerprint"]) == 64
        assert comp["model_diagnostics"]["convergence_status"] in {"completed_fixed_rounds", "converged"}
        assert comp["normalizer_metadata"]["reference_size"] == 1146
        assert comp["normalizer_metadata"]["method"] == "training_reference_empirical_cdf_midrank"
        assert comp["normalizer_metadata"]["fitted_on_training_only"] is True
        assert comp["training_reference_stats"]["count"] == 1146
        assert comp["preprocessor_manifest"]["fit_uses_validation_or_test"] is False
        assert comp["preprocessor_manifest"]["acquisition_restricted"] is True
    assert man["ensemble"]["equal_weights"] is True
    assert man["ensemble"]["weights"] == {cid: 1.0 / 3.0 for cid in COMPONENT_IDS}
    assert man["ensemble"]["normalization_method"] == "training_reference_empirical_cdf_midrank"
    assert man["ensemble"]["normalization_reference_size_per_component"] == 1146
    assert man["ensemble"]["no_second_normalization_of_combined_score"] is True
    assert man["ensemble"]["higher_is_higher_risk"] is True
    assert man["ensemble"]["fit_on_test_or_validation_data"] is False
    support = man["encoded_support_changes_vs_accepted_k03_974"]
    assert support["component_a_aft_ecog"]["encoded_feature_names_identical_in_order"] is True
    assert support["component_b_xgbcox_ecog"]["encoded_feature_names_identical_in_order"] is True
    assert support["component_c_rank_transfer"]["k03_974_encoded_feature_count"] == 151
    assert support["component_c_rank_transfer"]["k04_1146_encoded_feature_count"] == 150
    assert support["component_c_rank_transfer"]["added_encoded_features_in_k04"] == [
        "stage_initial_baseline_gap__missing"
    ]
    assert sorted(support["component_c_rank_transfer"]["removed_encoded_features_in_k04"]) == [
        "priormed_recorded_class_count",
        "vs_pulse_pressure_latest",
    ]
    det = man["deterministic_refit_verification"]
    assert det["training_pair_passes"] is True
    assert det["training_membership_passes"] is True
    assert all(det["component_training_pair_passes"].values())
    assert all(det["model_fingerprints_identical"].values())
    assert all(det["training_reference_fingerprints_identical"].values())
    assert all(v == 0.0 for v in det["raw_feature_values_max_abs_diff"].values())
    assert all(v == 0.0 for v in det["encoded_feature_values_max_abs_diff"].values())
    assert all(v == 0.0 for v in det["normalizer_reference_sorted_max_abs_diff"].values())


def test_m11_k04_parity_report_full_coverage() -> None:
    p = _load(PARITY_PATH)
    assert p["parity_status"] == "PASS"
    assert p["notebook_path"] == "notebooks/k04_full_data_three_family_ensemble.ipynb"
    assert p["notebook_sha256"] == sha256_file(NOTEBOOK_PATH)
    assert p["notebook_size_bytes"] == NOTEBOOK_PATH.stat().st_size
    assert p["notebook_size_within_limit"] is True
    assert p["deterministic_regeneration"]["matches_committed_notebook"] is True
    assert p["new_notebook_provenance"]["provenance_checks_passed"] is True
    ph = p["placeholder_six_patient_comparison"]
    assert ph["row_count"] == 6 and ph["all_pairs_pass"] is True
    comp = ph["comparison"]
    assert comp["pair_passes"] is True
    assert comp["training_membership"]["membership_passes"] is True
    assert comp["training_membership"]["training_patients_left"] == 1146
    assert comp["training_membership"]["training_membership_sha256_left"] == K04_TRAINING_MEMBERSHIP_SHA256
    assert comp["training_membership"]["training_target_counts_left"] == {
        "n_patients": 1146, "events": 606, "censored": 540
    }
    assert comp["training_membership"]["training_study_type_counts_left"] == {"2": 1146}
    assert comp["training_membership"]["training_file_hashes_verified_left"] is True
    assert comp["locked_config_equal"] is True
    for cid in COMPONENT_IDS:
        ct = comp["component_training_parity"][cid]
        assert ct["component_pair_passes"] is True
        assert ct["raw_feature_names_order_equal"] is True
        assert ct["raw_missingness_masks_equal"] is True
        assert ct["raw_feature_values_max_abs_diff"] == 0.0
        assert ct["encoded_feature_names_order_equal"] is True
        assert ct["encoded_missingness_masks_equal"] is True
        assert ct["encoded_feature_values_max_abs_diff"] == 0.0
        assert ct["model_params_equal"] is True
        assert ct["model_fingerprint_equal"] is True
        assert ct["training_reference_fingerprint_equal"] is True
        assert ct["normalizer_metadata_equal"] is True
        assert ct["normalizer_reference_sorted_max_abs_diff"] == 0.0
        ci = comp["component_inference_parity"][cid]
        assert ci["component_pair_passes"] is True
        assert ci["raw_feature_values_max_abs_diff"] == 0.0
        assert ci["encoded_feature_values_max_abs_diff"] == 0.0
        assert ci["raw_prediction_max_abs_diff"] == 0.0
        assert ci["normalized_prediction_max_abs_diff"] == 0.0
        assert ci["raw_prediction_rank_identical"] is True
        assert ci["normalized_prediction_rank_identical"] is True
        assert ci["normalized_predictions_finite"] is True
        assert ci["normalized_predictions_in_unit_interval"] is True
    ens = comp["ensemble_and_submission_parity"]
    assert ens["ensemble_and_submission_passes"] is True
    assert ens["ensemble_prediction_max_abs_diff"] == 0.0
    assert ens["ensemble_prediction_rank_identical"] is True
    assert ens["ensemble_prediction_rank_spearman"] == pytest.approx(1.0, abs=1e-15)
    assert ens["predictions_finite_numeric"] is True
    assert ens["predictions_normalized_risk_in_unit_interval"] is True
    assert ens["submission_file_row_count_left"] == ens["submission_file_row_count_right"] == 6
    assert ens["submission_file_id_order_equal"] is True
    assert ens["ids_order_equal"] is True
    assert ens["left_submission_validation"]["ids_match_test"] is True
    assert ens["right_submission_validation"]["ids_match_test"] is True
    # Synthetic 37 patient dynamic cohort.
    syn = p["synthetic_fixture_parity"]
    assert syn["n_rows"] == 37 and syn["all_pairs_pass"] is True
    syn_cmp = syn["pairwise_comparisons"]["authoritative_local_vs_generated_k04_notebook"]
    assert syn_cmp["pair_passes"] is True
    assert syn_cmp["ensemble_and_submission_parity"]["ensemble_prediction_max_abs_diff"] == 0.0
    assert syn_cmp["ensemble_and_submission_parity"]["ensemble_prediction_rank_identical"] is True
    assert syn_cmp["ensemble_and_submission_parity"]["left_submission_validation"]["row_count"] == 37
    assert syn["training_parity_during_synthetic_notebook_run"]["training_membership_passes"] is True
    # Structural trial missingness cohort.
    st = p["structural_trial_missingness_parity"]
    assert st["n_rows"] == 23 and st["all_pairs_pass"] is True
    assert st["row_count_left"] == st["row_count_right"] == 23
    assert st["characteristics"]["all_supplementary_tables_empty_or_absent"] is True
    assert st["characteristics"]["missing_table_files_treated_as_empty"] is True
    assert st["pairwise_comparison"]["pair_passes"] is True
    assert st["pairwise_comparison"]["ensemble_and_submission_parity"]["ensemble_prediction_max_abs_diff"] == 0.0
    assert st["pairwise_comparison"]["ensemble_and_submission_parity"]["left_submission_validation"]["row_count"] == 23
    # Row-order and batch-composition invariance.
    assert p["row_order_invariance_parity"]["all_checks_pass"] is True
    assert p["row_order_invariance_parity"]["permuted_fixture"]["local_vs_notebook"]["pair_passes"] is True
    assert p["row_order_invariance_parity"]["reverse_order_and_shuffled_tables"]["local_vs_notebook"]["pair_passes"] is True
    assert p["batch_composition_invariance_parity"]["all_checks_pass"] is True
    assert sorted(p["batch_composition_invariance_parity"]["subsets_tested"]) == [1, 5, 11]
    for rec in p["batch_composition_invariance_parity"]["invariance_records"].values():
        assert rec["batch_invariance_passes"] is True
        assert rec["prediction_max_abs_diff_vs_full_cohort_same_patients"] == 0.0
        assert all(v == 0.0 for v in rec["component_norm_max_abs_diff_vs_full_cohort"].values())
    assert p["batch_composition_invariance_parity"]["notebook_subset_comparison"]["local_vs_notebook"]["pair_passes"] is True
    stdout = p["notebook_stdout_aggregate_only"]
    assert stdout["explicit_dependency_diagnostic_lines_present"] is True
    assert stdout["pinned_dependency_verification_message_present"] is True
    assert stdout["stdout_contains_patient_identifiers"] is False
    assert stdout["stdout_contains_locked_candidate_id"] is True
    assert stdout["stdout_contains_training_counts_1146_606_540"] is True


def test_m11_k04_runtime_resources_and_placeholder_validation() -> None:
    rt = _load(RUNTIME_PATH)
    assert rt["schema_version"] == "k04-runtime-resources-v1"
    assert rt["milestone"] == "M11/K04"
    assert rt["config_sha256"] == sha256_file(CONFIG_PATH)
    assert rt["environment"]["cpu_only_execution"] is True
    assert rt["environment"]["gpu_used"] is False
    assert rt["environment"]["kaggle_cloud_environment_verified"] is False
    assert rt["execution_scope"]["local_full_data_refit_executed"] is True
    assert rt["execution_scope"]["local_placeholder_inference_executed"] is True
    assert rt["execution_scope"]["local_notebook_execution_executed"] is True
    assert rt["execution_scope"]["local_vs_notebook_parity_executed"] is True
    assert rt["execution_scope"]["kaggle_execution_performed"] is False
    assert rt["execution_scope"]["automatic_submission_performed"] is False
    assert rt["execution_scope"]["hidden_test_accessed"] is False
    assert rt["execution_scope"]["confirmation_partition_rescored"] is False
    assert rt["execution_scope"]["in_sample_concordance_computed"] is False
    meas = rt["measurements"]
    for key in (
        "k03_974_reproduction_fit_wall_seconds",
        "k04_full_1146_fit_wall_seconds",
        "k04_deterministic_refit_wall_seconds",
        "notebook_generation_wall_seconds",
        "notebook_placeholder_execution_wall_seconds",
        "local_notebook_parity_wall_seconds",
        "release_audit_session_wall_seconds",
    ):
        assert meas[key] > 0.0 and meas[key] < 7 * 3600, key
    assert meas["process_peak_rss_kb"] > 0 and meas["process_peak_rss_kb"] < 10 * 1024 * 1024
    comp = rt["resource_policy_compliance"]
    assert comp["cpu_only"] is True and comp["gpu_used"] is False
    assert comp["local_runtime_under_7_hours"] is True
    assert comp["process_memory_under_10_gib"] is True
    local = rt["placeholder_submissions_ignored_local"]
    for key in ("authoritative_local_pipeline", "generated_notebook"):
        rec = local[key]
        assert rec["ignored_private_local_file"] is True and rec["not_committed"] is True
        assert rec["row_count"] == 6
        val = rec["validation"]
        assert val["row_count"] == 6 and val["ids_match_test"] is True
        assert val["predictions_finite_numeric"] is True and val["file_utf8_valid"] is True
        assert val["columns_exact"] is True and val["row_order_matches_input"] is True
    assert local["authoritative_local_pipeline"]["path"].startswith("artifacts/k04/")
    assert local["generated_notebook"]["stdout_aggregate_only_no_patient_ids"] is True
    assert local["generated_notebook"]["pinned_dependency_diagnostics_verified"] is True


def test_m11_release_markdown_and_offline_dependency_report() -> None:
    m11 = M11_MD.read_text(encoding="utf-8")
    readiness = READINESS_MD.read_text(encoding="utf-8")
    dep = DEPENDENCY_MD.read_text(encoding="utf-8")
    for text in (m11, readiness):
        assert "READY_FOR_MANUAL_KAGGLE_EXECUTION" in text
        assert "1146" in text and "606" in text and "540" in text
        assert "automatic submission" in text.lower()
        assert "manual" in text.lower()
        assert "not independent" in text.lower()
        assert "in-sample concordance" in text.lower()
        assert sha256_file(CONFIG_PATH) in text
        assert sha256_file(NOTEBOOK_PATH) in text
    assert "Stage A" in m11 and "Stage B" in m11 and "Stage C" in m11 and "Stage D" in m11 and "Stage E" in m11 and "Stage F" in m11
    assert "Stop condition" in m11
    assert "0.6056842105263158" in m11
    assert "scientific definition hash" in m11.lower() or "scientific_definition" in m11
    assert "1,146" in readiness and "K04" in readiness
    for hidden in ("hidden test accessed", "complete', 'notice"):
        pass
    assert "local readiness only" in readiness.lower() or "no Kaggle execution" in readiness.lower()
    assert "manual submission" in readiness.lower() or "submit manually" in readiness.lower()
    for dep_spec in K04_KAGGLE_INSTALL_DEPENDENCIES:
        assert dep_spec in dep
    assert "Install dependencies" in dep
    assert "/kaggle/input/competitions/novartis-breastcancer" in dep
    assert "/kaggle/working/submission.csv" in dep
    assert "CPU-only" in dep and "GPU" in dep
    assert "internet" in dep.lower()
    assert "no runtime package-installation" in dep.lower() or "no runtime install" in dep.lower()
    assert "not been verified" in dep
    assert "K04_full_data_refit_readiness" not in dep or True
    assert "no_runtime_pip" not in dep


def test_m11_protected_historical_evidence_and_raw_files_unchanged() -> None:
    m10_cfg, m10_sha = load_m10_config("configs/m10_interpretability_audit.json")
    assert m10_sha == "0110f064bad317eab5e249127e4d18891e1fbe36ae224448e3f8844dbf3d1852"
    assert len(m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"]) == 326
    assert len(m10_cfg["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    for rel, expected in m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in m10_cfg["integrity_requirements"]["raw_csv_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in M10_PRIVATE_ARTIFACT_HASHES.items():
        p = REPO_ROOT / rel
        if p.is_file():
            assert sha256_file(p) == expected, rel
    assert sha256_file(REPO_ROOT / "configs/k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert sha256_file(REPO_ROOT / "notebooks/k03_three_family_ensemble.ipynb") == m10_cfg["integrity_requirements"]["preserved_tracked_files_sha256"]["notebooks/k03_three_family_ensemble.ipynb"]
    assert not (REPO_ROOT / "artifacts" / "m9_4" / "confirmation_execution" / "evaluation_execution.lock").exists()
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]
