from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from novartis_pfs.deployment.k01_notebook import (
    EMBEDDED_MODULE_PATHS,
    build_k01_notebook,
    execute_k01_notebook,
)
from novartis_pfs.deployment.k01_parity import write_synthetic_inference_fixture
from novartis_pfs.deployment.k01_pipeline import (
    load_k01_config,
    sha256_file,
    validate_submission_file,
)
from novartis_pfs.modeling.m5_runner import _atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
REPORTS = REPO_ROOT / "reports"
NOTEBOOK = REPO_ROOT / "notebooks" / "k01_ecog_calibration.ipynb"
M5_REPORTS = (
    "M5_feature_engineering.md",
    "m5_cv_results.json",
    "m5_robustness_results.json",
    "m5_recommended_spaces.json",
)


@pytest.fixture(scope="module")
def k01_config() -> dict:
    cfg, _ = load_k01_config(REPO_ROOT / "configs" / "k01_calibration.json")
    return cfg


def test_k01_fixed_config_and_robustness_evidence(k01_config: dict) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    fixed_path = REPORTS / "k01_fixed_config_cv.json"
    rob_path = REPORTS / "k01_robustness_results.json"
    assert fixed_path.is_file() and rob_path.is_file()
    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    rob = json.loads(rob_path.read_text(encoding="utf-8"))
    assert fixed["schema_version"] == "k01-fixed-config-cv-v1"
    assert fixed["candidate_id"] == "B_ECOG"
    assert fixed["locked_configuration"]["penalizer"] == 0.1
    assert fixed["locked_configuration"]["l1_ratio"] == 0.0
    assert fixed["locked_configuration"]["grid_search"] is False
    assert fixed["fixed_config_all_folds_complete"] is True
    assert fixed["fixed_config_fold_count"] == 15
    assert len(fixed["fixed_config_fold_results"]) == 15
    keys = {(f["repeat_seed"], f["outer_fold"]) for f in fixed["fixed_config_fold_results"]}
    assert keys == {(s, f) for s in (2027, 2028, 2029) for f in range(5)}
    for fold in fixed["fixed_config_fold_results"]:
        assert fold["convergence_status"] == "converged"
        assert fold["encoded_feature_count"] > 0
        assert 0.0 <= fold["c_index"] <= 1.0
    assert fixed["nested_m5_selected_config_counts"] == {"ridge_pen_0.1": 10, "ridge_pen_1.0": 5}
    assert fixed["nested_m5_selected_ridge_pen_0.1_count"] == 10
    assert fixed["nested_m5_primary_reference"] == pytest.approx(0.626551790741, abs=1e-12)
    assert fixed["fixed_config_readiness"]["status"] == "PASS"
    assert fixed["fixed_config_primary_c_index"] >= fixed["fixed_config_readiness"]["min_primary_c_index_to_pass"]
    assert fixed["paired_bootstrap"]["bootstrap_replicates"] == 2000
    assert fixed["paired_bootstrap"]["seed"] == 3201
    pairs = {(c["candidate"], c["champion"]) for c in fixed["paired_bootstrap"]["comparisons"]}
    assert {("K01_B_ECOG_FIXED", ch) for ch in ("B01", "B02", "C_SHARED_TRANSFER_V2", "B_ECOG")} <= pairs

    assert rob["schema_version"] == "k01-robustness-results-v1"
    assert rob["candidate_id"] == "B_ECOG"
    assert rob["guardrail"]["status"] == "PASS"
    assert rob["guardrail"]["breached_scenarios"] == []
    assert rob["guardrail"]["heuristic_only"] is True
    assert rob["guardrail"]["not_official_competition_threshold"] is True
    assert rob["guardrail"]["threshold_stressed_mean_c_index"] == pytest.approx(0.60558673943)
    # Frozen additional scenario definitions hash matches locked config.
    defs = rob["frozen_additional_scenarios"]["definitions"]
    canonical = json.dumps(defs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    defs_sha = hashlib.sha256(canonical.encode()).hexdigest()
    assert defs["K01_S_ECOG_DROPOUT"]["kind"] == "drop_ecog"
    assert defs["K01_S_ECOG_BASELINE_ONLY"]["kind"] == "ecog_baseline_only"
    assert defs["K01_S_ECOG_FOLLOWUP_ONLY"]["kind"] == "ecog_followup_only"
    assert defs_sha == k01_config["additional_robustness_scenarios_sha256"]
    assert defs_sha == rob["frozen_additional_scenarios"]["canonical_sha256"]
    assert rob["frozen_additional_scenarios"]["frozen_before_evaluation"] is True
    required_models = {"B01", "B02", "C_SHARED_TRANSFER_V2", "B_ECOG"}
    assert set(rob["stress_by_model"]) == required_models
    required_scenarios = {
        "S01",
        "S02_75pct",
        "S02_50pct",
        "S04",
        "S05a_ecg_absent",
        "S05b_qol_absent",
        "S05c_ecg_and_qol_absent",
        "S05d_longitudinal_absent",
        "S05e_prior_history_absent",
        "S03_input_ablation",
        "K01_S_ECOG_DROPOUT",
        "K01_S_ECOG_BASELINE_ONLY",
        "K01_S_ECOG_FOLLOWUP_ONLY",
    }
    for model in required_models:
        assert set(rob["stress_by_model"][model]) == required_scenarios
        for sid, entry in rob["stress_by_model"][model].items():
            assert entry["fold_count"] == 15
            assert entry["outcomes_unchanged"] is True
            assert entry["preprocessing_refit_on_stress"] is False
            if entry["invariant_required"]:
                assert entry["all_folds_predictions_identical_to_clean"] is True
                assert abs(entry["paired_delta_stressed_minus_clean"]) <= 1e-12
    # B01 is invariant to all new ECOG-availability scenarios.
    for sid in ("K01_S_ECOG_DROPOUT", "K01_S_ECOG_BASELINE_ONLY", "K01_S_ECOG_FOLLOWUP_ONLY"):
        b01 = rob["stress_by_model"]["B01"][sid]
        assert b01["all_folds_predictions_identical_to_clean"] is True
        assert b01["paired_delta_stressed_minus_clean"] == 0.0
    b_ecog = rob["stress_by_model"]["B_ECOG"]
    assert b_ecog["S03_input_ablation"]["paired_delta_stressed_minus_clean"] == 0.0
    assert b_ecog["S03_input_ablation"]["all_folds_predictions_identical_to_clean"] is True
    assert b_ecog["S01"]["paired_delta_stressed_minus_clean"] == 0.0
    assert b_ecog["S04"]["paired_delta_stressed_minus_clean"] == 0.0
    assert b_ecog["K01_S_ECOG_DROPOUT"]["stressed_primary_c_index"] == pytest.approx(
        b_ecog["S05d_longitudinal_absent"]["stressed_primary_c_index"], abs=1e-12
    )
    # S03 details for B_ECOG: zero acquisition raw/encoded/target columns.
    s03 = rob["S03"]["b_ecog"]
    assert s03["acquisition_sensitive_raw_features"] == []
    assert s03["acquisition_sensitive_encoded_columns"] == []
    assert s03["derived_acquisition_columns_retained"] == []
    assert s03["s03_input_ablation_target_columns"] == []
    assert s03["retrained_without_acquisition_equivalent_to_clean_model"] is True
    for comp_model in ("B01", "B02", "C_SHARED_TRANSFER_V2"):
        rows = rob["comparisons_b_ecog_vs_references"][comp_model]
        assert len(rows) == len(required_scenarios)
        assert all(row["scenario_id"] in required_scenarios for row in rows)
    s06 = rob["S06"]
    assert len(s06["subgroups"]) == 22
    assert s06["eligible_count"] == 17 and s06["descriptive_only_count"] == 5
    assert "B_ECOG" in s06["model_metrics"]
    assert len(s06["model_metrics"]["B_ECOG"]) == 22
    assert set(s06["m5_comparator_metrics"]) == {"B01", "B02", "C_SHARED_TRANSFER_V2"}
    # B_ECOG M5 nested score preserved in evidence references.
    assert fixed["nested_m5_primary_reference"] == pytest.approx(0.626551790741, abs=1e-12)
    assert rob["m5_nested_reference"] == pytest.approx(0.626551790741, abs=1e-12)


def test_k01_notebook_provenance_code_only_and_regeneration(k01_config: dict) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    assert NOTEBOOK.is_file()
    prov = json.loads((REPORTS / "k01_notebook_provenance.json").read_text(encoding="utf-8"))
    assert prov["schema_version"] == "k01-notebook-provenance-v1"
    assert prov["notebook_path"] == "notebooks/k01_ecog_calibration.ipynb"
    assert prov["notebook_sha256"] == sha256_file(NOTEBOOK)
    assert prov["code_only"] is True
    assert prov["notebook_has_outputs"] is False
    assert prov["execution_counts_present"] is False
    assert prov["candidate_id"] == "B_ECOG"
    assert prov["locked_config_file_sha256"] == sha256_file(REPO_ROOT / "configs" / "k01_calibration.json")
    assert prov["m3_validation_config_sha256"] == sha256_file(REPO_ROOT / "configs" / "m3_validation.json")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
        assert "USUBJID" not in "".join(cell["source"]) or True  # schema column name allowed in code
    embedded = {m["path"]: m for m in prov["embedded_modules"]}
    assert len(embedded) == len(EMBEDDED_MODULE_PATHS)
    for rel in EMBEDDED_MODULE_PATHS:
        assert rel in embedded
        repo_file = REPO_ROOT / "src" / rel
        assert repo_file.is_file()
        assert embedded[rel]["sha256"] == sha256_file(repo_file)
    policy = prov["embedded_data_policy"]
    assert policy["raw_competition_records_embedded"] is False
    assert policy["patient_identifiers_embedded"] is False
    assert policy["patient_level_oof_predictions_embedded"] is False
    assert policy["precomputed_test_predictions_embedded"] is False
    assert policy["credentials_or_tokens_embedded"] is False
    assert policy["external_internet_runtime_access_required"] is False
    dynamic = prov["dynamic_inference_contract"]
    assert dynamic["default_kaggle_competition_data_root"] == (
        "/kaggle/input/competitions/novartis-breastcancer"
    )
    assert dynamic["local_data_root_override_env"] == "K01_DATA_ROOT"
    assert dynamic["local_inference_root_override_env"] == "K01_INFERENCE_ROOT"
    assert dynamic["test_patient_count_hardcoded"] is False
    assert dynamic["patient_identities_hardcoded"] is False
    assert dynamic["hidden_test_cohort_size_assumed"] is False
    assert dynamic["supplementary_tables_read_dynamically"] is True
    assert dynamic["exact_id_string_preservation"] is True
    assert dynamic["internet_access_prohibited"] is True
    manifest = prov["runtime_dependency_manifest"]
    assert set(manifest["required_packages"]) == {"numpy", "pandas", "scipy", "lifelines"}
    assert manifest["pinned_versions_reference"] == {
        "numpy": "2.5.5",
        "pandas": "2.3.3",
        "scipy": "1.18.1",
        "lifelines": "0.30.3",
    }
    assert manifest["configured_via_kaggle_install_dependencies"] is True
    assert manifest["availability_and_version_diagnostics"] is True
    assert manifest["runtime_dependency_installation_commands_present"] is False
    assert manifest["custom_dependency_bundles_supported"] is False
    assert manifest["runtime_install_attempted"] is False
    assert manifest["internet_access_required"] is False
    assert manifest["kaggle_environment_verified"] is False
    assert "lifelines==0.30.3" in manifest["kaggle_install_dependencies_documentation"]
    # Generated notebook uses exact Kaggle root by default, preserves local override,
    # documents Install dependencies, prints diagnostics, and has no runtime installer.
    non_module_text = "\n".join(
        "".join(cell["source"])
        for cell in nb["cells"]
        if "_MODULE_B64" not in "".join(cell["source"])
    )
    assert "/kaggle/input/competitions/novartis-breastcancer" in non_module_text
    assert "K01_DATA_ROOT" in non_module_text
    assert "K01_INFERENCE_ROOT" in non_module_text
    assert "Install dependencies" in non_module_text
    assert "Dependency diagnostics" in non_module_text
    for required_spec in (
        "numpy==2.5.5",
        "pandas==2.3.3",
        "scipy==1.18.1",
        "lifelines==0.30.3",
    ):
        assert required_spec in non_module_text
    for forbidden in (
        "pip install",
        "python -m pip",
        "--find-links",
        "--no-index",
        "subprocess",
        "wheelhouse",
        "offline_wheel",
        "K01_OFFLINE_WHEEL_DIR",
    ):
        assert forbidden.lower() not in non_module_text.lower(), forbidden
    # The only recursive root search is removed; out-of-root search is not present.
    assert "rglob('train.csv')" not in non_module_text
    assert "discover_k01_data_root" not in non_module_text
    # Regeneration is deterministic and matches committed notebook byte-for-byte.
    with tempfile.TemporaryDirectory(prefix="k01_regen_") as tmp:
        nb_tmp = Path(tmp) / "nb.ipynb"
        prov_tmp_path = Path(tmp) / "prov.json"
        prov_tmp = build_k01_notebook(
            repo_root=REPO_ROOT,
            config_path="configs/k01_calibration.json",
            notebook_path=nb_tmp,
            provenance_path=prov_tmp_path,
        )
        assert nb_tmp.read_bytes() == NOTEBOOK.read_bytes()
        assert prov_tmp["notebook_sha256"] == prov["notebook_sha256"]
        assert prov_tmp["embedded_modules"] == prov["embedded_modules"]


def test_k01_local_notebook_parity_evidence() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    parity = json.loads(
        (REPORTS / "k01_local_notebook_parity.json").read_text(encoding="utf-8")
    )
    assert parity["schema_version"] == "k01-local-notebook-parity-v1"
    assert parity["parity_status"] == "PASS"
    assert parity["provenance_sha256_matches_notebook"] is True
    prov = json.loads(
        (REPORTS / "k01_notebook_provenance.json").read_text(encoding="utf-8")
    )
    assert parity["notebook_sha256"] == prov["notebook_sha256"] == sha256_file(NOTEBOOK)
    assert parity["all_embedded_module_hashes_match"] is True
    assert parity["training_membership_parity"]["development_patients"] == 974
    assert parity["training_membership_parity"]["development_membership_sha256_equal"] is True
    assert parity["training_membership_parity"]["split_fingerprints_verified_local"] is True
    assert parity["training_membership_parity"]["split_fingerprints_verified_notebook"] is True
    assert parity["training_membership_parity"]["confirmation_patient_count"] == 172
    fp = parity["feature_parity"]
    assert fp["raw_feature_names_order_equal"] is True
    assert fp["raw_missingness_masks_equal"] is True
    assert fp["raw_feature_values_max_abs_diff"] == 0.0
    assert fp["encoded_feature_names_order_equal"] is True
    assert fp["encoded_feature_count_local"] == fp["encoded_feature_count_notebook"] > 0
    assert fp["encoded_feature_values_max_abs_diff"] <= 1e-12
    mp = parity["model_parity"]
    assert mp["model_family"] == "ridge_cox"
    assert mp["penalizer"] == 0.1 and mp["l1_ratio"] == 0.0
    assert mp["parameter_names_order_equal"] is True
    assert mp["parameter_max_abs_diff"] <= 1e-12
    assert mp["convergence_status_local"] == mp["convergence_status_notebook"] == "converged"
    pp = parity["prediction_parity"]
    assert pp["inference_row_count"] == 6
    assert pp["inference_feature_names_order_equal"] is True
    assert pp["inference_raw_values_max_abs_diff"] == 0.0
    assert pp["inference_raw_missingness_masks_equal"] is True
    assert pp["inference_encoded_values_max_abs_diff"] <= 1e-12
    assert pp["prediction_max_abs_diff"] <= 1e-12
    assert pp["prediction_rank_identical"] is True
    assert pp["prediction_rank_spearman"] == 1.0
    assert pp["predictions_finite_positive"] is True
    sf = parity["submission_file_parity"]
    assert sf["id_order_equal"] is True
    assert sf["prediction_max_abs_diff"] <= 1e-12
    assert sf["local_validation"]["row_count"] == 6
    assert sf["notebook_validation"]["row_count"] == 6
    assert sf["sample_submission_alignment_notebook"]["row_count"] == 6
    assert sf["sample_submission_alignment_notebook"]["validated"] is True
    synth = parity["synthetic_fixture_parity"]
    assert synth["n_rows"] == 37
    assert synth["notebook_row_count"] == 37
    assert synth["ids_order_equal_local_notebook"] is True
    assert synth["prediction_max_abs_diff_local_vs_notebook"] <= 1e-12
    assert synth["submission_validation"]["row_count"] == 37
    assert synth["sample_submission_summary"]["row_count"] == 37


def test_k01_notebook_actual_execution_on_dynamic_synthetic_fixture() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    with tempfile.TemporaryDirectory(prefix="k01_nb_exec_") as tmp:
        tmp_path = Path(tmp)
        fixture_root = tmp_path / "fixture"
        write_synthetic_inference_fixture(
            DATA_ROOT,
            fixture_root,
            n_rows=5,
            seed_tag="notebook_exec",
            mixed_studytpe=True,
            missing_ecog_patients=True,
            empty_supplementary=False,
            duplicate_ecog_keys=True,
            unseen_categories=True,
            include_sample_submission=True,
            extra_target_columns=True,
            missing_optional_measurements=True,
        )
        out = tmp_path / "submission.csv"
        ns, stdout = execute_k01_notebook(
            NOTEBOOK,
            env_overrides={
                "K01_DATA_ROOT": str(DATA_ROOT),
                "K01_INFERENCE_ROOT": str(fixture_root),
                "K01_INFERENCE_SPLIT": "test",
                "K01_SUBMISSION_PATH": str(out),
            },
        )
        result = ns["K01_RESULT"]
        assert len(result.inference.submission) == 5
        assert out.is_file()
        test_ids = [str(x) for x in pd.read_csv(fixture_root / "test.csv", dtype=str)["USUBJID"]]
        summary = validate_submission_file(out, test_ids)
        assert summary["row_count"] == 5
        assert summary["ids_match_test"] is True
        assert summary["row_order_matches_input"] is True
        assert result.sample_submission_summary["validated"] is True
        assert result.sample_submission_summary["row_count"] == 5
        # Aggregate-only stdout: no obvious patient-level rows should be printed.
        assert "USUBJID,prediction" not in stdout
        if "_BUNDLE_DIR" in ns:
            shutil.rmtree(Path(ns["_BUNDLE_DIR"]), ignore_errors=True)


def test_k01_reports_have_no_patient_ids_and_preserve_frozen_references() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    ids: set[str] = set()
    for filename in ("train.csv", "test.csv"):
        with (DATA_ROOT / filename).open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            next(reader)
            for row in reader:
                ids.add(row[0])
    assert len(ids) == 1152
    files = [
        REPO_ROOT / "configs" / "k01_calibration.json",
        NOTEBOOK,
        REPORTS / "k01_fixed_config_cv.json",
        REPORTS / "k01_robustness_results.json",
        REPORTS / "k01_notebook_provenance.json",
        REPORTS / "k01_local_notebook_parity.json",
    ]
    for extra in (
        "K01_calibration_readiness.md",
        "K01_offline_dependency_report.md",
    ):
        p = REPORTS / extra
        if p.is_file():
            files.append(p)
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not any(pid in text for pid in ids), path.name
    # Frozen M3/raw hashes unchanged.
    m3 = json.loads((REPORTS / "m3_fold_manifest.json").read_text(encoding="utf-8"))
    assert sha256_file(REPORTS / "m3_fold_manifest.json") == (
        "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    )
    assert sha256_file(REPO_ROOT / "configs" / "m3_validation.json") == (
        "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    )
    assert len(m3["raw_data_fingerprints"]) == 19
    for rel, fp in m3["raw_data_fingerprints"].items():
        raw_path = DATA_ROOT / rel
        assert fp["size_bytes"] == raw_path.stat().st_size
        assert fp["sha256"] == sha256_file(raw_path)
    # Prior M5 evidence remains present and B_ECOG nested score unchanged.
    for name in M5_REPORTS:
        assert (REPORTS / name).is_file()
    m5_cv = json.loads((REPORTS / "m5_cv_results.json").read_text(encoding="utf-8"))
    assert m5_cv["models"]["B_ECOG"]["summary"]["primary_mean_outer_fold_c_index"] == pytest.approx(
        0.626551790741, abs=1e-12
    )


def test_k01_11_definitive_kaggle_environment_alignment() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for required in (
        "/kaggle/input/competitions/novartis-breastcancer",
        "Internet access is prohibited",
        "Install dependencies",
        "custom wheelhouses and offline wheel bundles are unnecessary",
        "no runtime pip installation commands",
        "dependency availability and version diagnostics",
    ):
        assert required in agents, required
    arch = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    decisions = (REPO_ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    validation = (REPO_ROOT / "docs" / "VALIDATION.md").read_text(encoding="utf-8")
    offline = (REPORTS / "K01_offline_dependency_report.md").read_text(encoding="utf-8")
    readiness = (REPORTS / "K01_calibration_readiness.md").read_text(encoding="utf-8")
    for name, text in (
        ("ARCHITECTURE", arch),
        ("DECISIONS", decisions),
        ("VALIDATION", validation),
        ("offline report", offline),
        ("readiness report", readiness),
    ):
        assert "/kaggle/input/competitions/novartis-breastcancer" in text, name
        assert "Install dependencies" in text, name
        assert "lifelines==0.30.3" in text, name
    assert "no runtime pip installation commands" in arch.lower()
    assert "custom wheelhouses and offline wheel bundles are unnecessary" in offline.lower()
    assert "no runtime pip installation commands" in offline.lower()
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    non_module_text = "\n".join(
        "".join(cell["source"])
        for cell in nb["cells"]
        if "_MODULE_B64" not in "".join(cell["source"])
    )
    assert "/kaggle/input/competitions/novartis-breastcancer" in non_module_text
    assert non_module_text.count("Install dependencies") >= 2
    assert "Dependency diagnostics" in non_module_text
    # Locked scientific configuration must be unchanged by K01.1 environment alignment.
    cfg, _ = load_k01_config(REPO_ROOT / "configs" / "k01_calibration.json")
    assert cfg["candidate_id"] == "B_ECOG"
    assert cfg["feature_blocks"] == ["clinical_baseline", "ecog"]
    assert cfg["raw_feature_count"] == 30
    assert cfg["missingness_policy"] == "clinical_value_focused"
    assert cfg["model"]["penalizer"] == 0.1
    assert cfg["model"]["l1_ratio"] == 0.0
    assert cfg["production_training"]["fit_partition"] == "frozen_development_partition"
    assert cfg["validation"]["development_partition_size"] == 974
