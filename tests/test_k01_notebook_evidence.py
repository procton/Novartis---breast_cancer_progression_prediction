from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from novartis_pfs.deployment.k01_notebook import (
    build_k01_notebook,
    execute_k01_notebook,
)
from novartis_pfs.deployment.k01_parity import (
    PREVIOUS_ACCEPTED_REPOSITORY_COMMIT,
    PREVIOUS_NOTEBOOK_SHA256,
    load_previous_accepted_notebook_bytes,
    write_synthetic_inference_fixture,
)
from novartis_pfs.deployment.k01_pipeline import (
    load_k01_config,
    sha256_file,
    validate_submission_file,
)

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


def _notebook_code_cells() -> list[dict]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def _notebook_all_text() -> str:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join("".join(cell["source"]) for cell in notebook["cells"])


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
        for _sid, entry in rob["stress_by_model"][model].items():
            assert entry["fold_count"] == 15
            assert entry["outcomes_unchanged"] is True
            assert entry["preprocessing_refit_on_stress"] is False
            if entry["invariant_required"]:
                assert entry["all_folds_predictions_identical_to_clean"] is True
                assert abs(entry["paired_delta_stressed_minus_clean"]) <= 1e-12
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
    assert fixed["nested_m5_primary_reference"] == pytest.approx(0.626551790741, abs=1e-12)
    assert rob["m5_nested_reference"] == pytest.approx(0.626551790741, abs=1e-12)


def test_k01_notebook_readable_source_provenance_and_regeneration(k01_config: dict) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    assert NOTEBOOK.is_file()
    prov = json.loads((REPORTS / "k01_notebook_provenance.json").read_text(encoding="utf-8"))
    assert prov["schema_version"] == "k01-notebook-provenance-v2"
    assert prov["starting_repository_commit"] == "d1ccfa8f7909054848943346e1c97e21b9986816"
    assert prov["starting_checkpoint"] == "449abfb3bef342ba986bf9b76cce438da8c066f4"
    assert prov["notebook_path"] == "notebooks/k01_ecog_calibration.ipynb"
    assert prov["notebook_sha256"] == sha256_file(NOTEBOOK)
    assert prov["candidate_id"] == "B_ECOG"
    assert prov["code_only"] is True
    assert prov["notebook_has_outputs"] is False
    assert prov["execution_counts_present"] is False
    assert prov["locked_config_file_sha256"] == sha256_file(REPO_ROOT / "configs" / "k01_calibration.json")
    assert prov["m3_validation_config_sha256"] == sha256_file(REPO_ROOT / "configs" / "m3_validation.json")
    assert "embedded_modules" not in prov
    assert prov["source_payload_policy"]["plain_readable_python_cells"] is True
    assert prov["source_payload_policy"]["base64_encoded_source_present"] is False
    assert prov["source_payload_policy"]["compressed_source_payloads_present"] is False
    assert prov["source_payload_policy"]["embedded_zip_modules_present"] is False
    assert prov["source_payload_policy"]["runtime_module_extraction_or_reconstruction"] is False
    assert prov["source_payload_policy"]["dynamic_exec_of_source_strings"] is False
    assert prov["source_payload_policy"]["obfuscated_python_present"] is False
    assert prov["source_payload_policy"]["runtime_imports_from_local_project_repository"] is False
    manifest = prov["runtime_dependency_manifest"]
    assert manifest["runtime_dependency_diagnostics_section_present"] is False
    assert manifest["dependency_version_checks_or_warnings_present"] is False
    scan = prov["source_payload_policy"]["notebook_cell_validation_scan"]
    assert scan["no_prohibited_source_mechanisms"] is True
    assert scan["all_section_headings_present"] is True
    assert scan["future_annotations_in_every_code_cell"] is True
    assert scan["local_project_import_nodes"] == []
    assert scan["forbidden_import_nodes"] == []
    assert scan["forbidden_dynamic_call_nodes"] == []
    assert scan["forbidden_text_pattern_hits"] == {}

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
    assert prov["cell_counts"] == {
        "total": len(nb["cells"]),
        "markdown": sum(1 for c in nb["cells"] if c["cell_type"] == "markdown"),
        "code": sum(1 for c in nb["cells"] if c["cell_type"] == "code"),
    }
    assert prov["cell_counts"]["total"] == 42
    assert prov["cell_counts"]["markdown"] == 11
    assert prov["cell_counts"]["code"] == 31

    # Nine ordered human-readable Markdown section headings.
    markdown_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
    expected_titles = [
        "## 1. Configuration and imports",
        "## 2. Data loading and validation",
        "## 3. Feature engineering",
        "## 4. Frozen development partition reconstruction",
        "## 5. Fold-verified preprocessing",
        "## 6. Ridge Cox model training",
        "## 7. Test inference",
        "## 8. Submission generation and validation",
        "## 9. Aggregate execution summary",
    ]
    headings = [
        "".join(cell["source"]).splitlines()[0]
        for cell in markdown_cells
        if "".join(cell["source"]).startswith("## ")
    ]
    assert headings[:9] == expected_titles
    assert headings[9:] == ["## Owner execution notes"]
    section_payload = prov["notebook_sections"]
    assert [item["section"] for item in section_payload] == list(range(1, 10))
    assert len(section_payload) == 9
    for item in section_payload:
        assert nb["cells"][item["markdown_cell_index"]]["id"] == item["markdown_cell_id"]
        for idx, cell_id in zip(item["code_cell_indices"], item["code_cell_ids"]):
            assert nb["cells"][idx]["id"] == cell_id
            assert nb["cells"][idx]["cell_type"] == "code"

    # Every exported source definition maps to a real code cell and exact source slice.
    source_prov = prov["source_provenance"]
    assert source_prov["starting_repository_commit"] == "d1ccfa8f7909054848943346e1c97e21b9986816"
    assert source_prov["source_file_count"] == 11
    assert source_prov["source_definition_count"] == 184
    assert source_prov["original_source_definition_count"] == 185
    assert source_prov["deduplicated_definition_count"] == 1
    assert source_prov["source_definition_provenance_inspectable"] is True
    assert source_prov["source_file_hashes_sha256"] == hashlib.sha256(
        json.dumps(
            {item["path"]: item["sha256"] for item in source_prov["source_files"]},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert len(prov["source_definitions"]) == 184
    cell_by_id = {cell["id"]: (idx, cell) for idx, cell in enumerate(nb["cells"])}
    seen_symbols = {entry["primary_name"] for entry in prov["source_definitions"]}
    for required_symbol in (
        "K01_CONFIG_SCHEMA",
        "load_k01_config",
        "load_table",
        "load_m5_inference_sources",
        "build_k01_ecog_feature_dataset",
        "build_k01_ecog_inference_features",
        "m5_feature_specs_for_k01_blocks",
        "resolve_development_partition",
        "M5ClinicalPreprocessor",
        "GuardedM5Preprocessor",
        "NUMPY_COX_SOLVER_VERSION",
        "fit_ridge_cox_numpy",
        "_efron_values_batch",
        "fit_k01_production_model",
        "predict_k01_inference",
        "validate_submission_frame",
        "run_k01_calibration",
        "aggregate_run_summary",
    ):
        assert required_symbol in seen_symbols
    for unrelated_symbol in (
        "fit_cox_model",
        "fit_xgboost_cox_model",
        "FittedXGBoostCoxModel",
        "run_m5_campaign",
        "build_m5_feature_dataset",
    ):
        assert unrelated_symbol not in seen_symbols
    for entry in prov["source_definitions"]:
        src_path = REPO_ROOT / entry["source_file"]
        assert src_path.is_file()
        assert entry["source_file_sha256"] == sha256_file(src_path)
        lines = src_path.read_text(encoding="utf-8").splitlines()
        snippet = "\n".join(lines[entry["source_line_start"] - 1 : entry["source_line_end"]])
        assert hashlib.sha256(snippet.encode("utf-8")).hexdigest() == entry["source_definition_sha256"]
        idx = entry["notebook_cell_index"]
        cell = nb["cells"][idx]
        assert cell["id"] == entry["notebook_cell_id"]
        assert cell["cell_type"] == "code"
        assert snippet in "".join(cell["source"])
        for equivalent in entry["equivalent_source_definitions"]:
            eq_path = REPO_ROOT / equivalent["source_file"]
            eq_lines = eq_path.read_text(encoding="utf-8").splitlines()
            eq_snippet = "\n".join(
                eq_lines[
                    equivalent["source_line_start"] - 1 : equivalent["source_line_end"]
                ]
            )
            assert equivalent["source_file_sha256"] == sha256_file(eq_path)
            assert hashlib.sha256(eq_snippet.encode("utf-8")).hexdigest() == equivalent[
                "source_definition_sha256"
            ]
    assert len(source_prov["deduplicated_definitions"]) == 1
    dedup = source_prov["deduplicated_definitions"][0]
    assert dedup["symbols"] == ["ID_PATTERN"]
    assert dedup["source_file"] == "src/novartis_pfs/validation/splits.py"
    assert dedup["canonical_source_file"] == "src/novartis_pfs/modeling/types.py"
    assert source_prov["alias_bindings"] == {"m4_feature_manifest": "feature_manifest"}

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
        assert prov_tmp["source_definitions"] == prov["source_definitions"]
        assert prov_tmp["source_provenance"] == prov["source_provenance"]
        assert prov_tmp["source_payload_policy"] == prov["source_payload_policy"]
        assert prov_tmp["notebook_sections"] == prov["notebook_sections"]
        assert json.loads(prov_tmp_path.read_text(encoding="utf-8"))["notebook_sha256"] == prov["notebook_sha256"]


def test_k01_notebook_no_encoded_payloads_reconstruction_or_runtime_install() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    notebook_text = _notebook_all_text()
    code_cells = _notebook_code_cells()
    assert len(code_cells) == 31
    assert "_MODULE_B64" not in notebook_text
    assert "_BUNDLE_DIR" not in notebook_text
    assert "base64" not in notebook_text.lower()
    assert "zlib" not in notebook_text.lower()
    assert "wheelhouse" not in notebook_text.lower()
    assert "find-links" not in notebook_text.lower()
    assert not re.search(r"pip\s+install", notebook_text, re.IGNORECASE)
    assert not re.search(r"python\s+-m\s+pip", notebook_text, re.IGNORECASE)
    assert "subprocess" not in notebook_text.lower()
    assert "exec_module" not in notebook_text
    assert "spec_from_file_location" not in notebook_text
    # No long base64-like encoded payload literals.
    assert re.search(r"[A-Za-z0-9+/]{500,}={0,2}", notebook_text) is None
    for cell in code_cells:
        source = "".join(cell["source"])
        compile(source, f"<{cell['id']}>", "exec")
        tree = ast.parse(source)
        assert not any(
            isinstance(node, ast.Import)
            and any(
                alias.name.split(".")[0] in {"base64", "zlib", "subprocess", "zipimport", "novartis_pfs"}
                for alias in node.names
            )
            for node in ast.walk(tree)
        )
        assert not any(
            isinstance(node, ast.ImportFrom)
            and (
                node.level > 0
                or (node.module or "").split(".")[0]
                in {"base64", "zlib", "subprocess", "zipimport", "novartis_pfs"}
            )
            for node in ast.walk(tree)
        )
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"exec", "eval", "compile", "__import__"}
            for node in ast.walk(tree)
        )
        # Local-project import prohibition is enforced by the AST import scan above.
    # Required dependencies are documented, diagnostics exist, default root exact.
    for required_spec in (
        "numpy==2.5.5",
        "pandas==2.3.3",
        "scipy==1.18.1",
    ):
        assert required_spec in notebook_text
    assert "lifelines==" not in notebook_text
    assert "import lifelines" not in notebook_text
    assert "/kaggle/input/competitions/novartis-breastcancer" in notebook_text
    assert "K01_DATA_ROOT" in notebook_text
    assert "Install dependencies" in notebook_text
    notebook_doc = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert not any(cell["id"] == "k01-s02-diagnostics" for cell in notebook_doc["cells"])
    assert "Runtime dependency diagnostics" not in notebook_text
    assert "Runtime dependency availability check passed" not in notebook_text
    # Configuration and imports cell imports required libraries directly, without versions.
    imports_cell = next(
        cell for cell in notebook_doc["cells"] if cell["id"] == "k01-s01-imports"
    )
    imports_source = "".join(imports_cell["source"])
    for required_import in (
        "import numpy as np",
        "import pandas as pd",
        "import scipy",
        "from scipy.linalg import solve as _scipy_solve",
    ):
        assert required_import in imports_source
    assert "import lifelines" not in imports_source
    for forbidden_version_term in (
        "__version__",
        "_REFERENCE_VERSIONS",
        "_DEPENDENCY_VERSIONS",
        "versions differ",
        "WARNING: installed dependency versions",
        "Dependency diagnostics",
    ):
        assert forbidden_version_term not in imports_source
    assert "rglob('train.csv')" not in notebook_text
    assert "discover_k01_data_root" not in notebook_text


def test_k01_local_notebook_three_way_parity_evidence() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized data not present")
    parity = json.loads(
        (REPORTS / "k01_local_notebook_parity.json").read_text(encoding="utf-8")
    )
    prov = json.loads(
        (REPORTS / "k01_notebook_provenance.json").read_text(encoding="utf-8")
    )
    assert parity["schema_version"] == "k01-local-notebook-parity-v2"
    assert parity["parity_status"] == "PASS"
    assert parity["notebook_sha256"] == prov["notebook_sha256"] == sha256_file(NOTEBOOK)
    assert parity["new_notebook_provenance_sha256"] == sha256_file(
        REPORTS / "k01_notebook_provenance.json"
    )
    assert parity["locked_config_file_sha256"] == sha256_file(
        REPO_ROOT / "configs" / "k01_calibration.json"
    )
    assert parity["m3_validation_config_sha256"] == sha256_file(
        REPO_ROOT / "configs" / "m3_validation.json"
    )
    prev = parity["previous_accepted_notebook"]
    assert prev["repository_commit"] == PREVIOUS_ACCEPTED_REPOSITORY_COMMIT
    assert prev["notebook_path"] == "notebooks/k01_ecog_calibration.ipynb"
    assert prev["sha256"] == prev["sha256_expected"] == PREVIOUS_NOTEBOOK_SHA256
    assert prev["matches_previous_accepted_sha256"] is True
    assert hashlib.sha256(load_previous_accepted_notebook_bytes(REPO_ROOT)).hexdigest() == PREVIOUS_NOTEBOOK_SHA256
    prov_check = parity["new_notebook_provenance"]
    assert prov_check["schema_version"] == "k01-notebook-provenance-v2"
    assert prov_check["notebook_sha256_matches_file"] is True
    assert prov_check["source_file_hashes_match_repo"] is True
    assert prov_check["source_definition_hashes_match_repo"] is True
    assert prov_check["source_definitions_present_verbatim_in_mapped_cells"] is True
    assert prov_check["source_definition_cell_mappings_valid"] is True
    assert prov_check["readable_source_policy_scan_passed"] is True
    assert prov_check["starting_repository_commit"] == "d1ccfa8f7909054848943346e1c97e21b9986816"
    assert prov_check["provenance_checks_passed"] is True

    comparisons = parity["pairwise_comparisons"]
    assert set(comparisons) == {
        "authoritative_local_vs_new_k01_2",
        "previous_k01_1_vs_new_k01_2",
        "authoritative_local_vs_previous_k01_1",
    }
    for pair_name, comparison in comparisons.items():
        assert comparison["pair_passes"] is True, pair_name
        assert comparison["tolerance"] == 1e-12
        membership = comparison["training_membership"]
        assert membership["development_patients_left"] == 974
        assert membership["development_patients_right"] == 974
        assert membership["development_membership_sha256_equal"] is True
        assert membership["confirmation_patient_count_left"] == 172
        assert membership["confirmation_patient_count_right"] == 172
        assert membership["split_fingerprints_verified_left"] is True
        assert membership["split_fingerprints_verified_right"] is True
        assert membership["training_target_counts_equal"] is True
        fp = comparison["feature_parity"]
        assert fp["raw_feature_names_order_equal"] is True
        assert fp["raw_missingness_masks_equal"] is True
        assert fp["raw_feature_values_max_abs_diff"] == 0.0
        assert fp["raw_feature_values_exact"] is True
        assert fp["encoded_feature_names_order_equal"] is True
        assert fp["encoded_missingness_masks_equal"] is True
        assert fp["encoded_feature_count_left"] == fp["encoded_feature_count_right"] == 39
        assert fp["encoded_feature_values_max_abs_diff"] <= 1e-12
        mp = comparison["model_parity"]
        assert mp["model_family_left"] == mp["model_family_right"] == "ridge_cox"
        assert mp["penalizer_left"] == mp["penalizer_right"] == 0.1
        assert mp["l1_ratio_left"] == mp["l1_ratio_right"] == 0.0
        assert mp["parameter_names_order_equal"] is True
        assert mp["parameter_count_left"] == mp["parameter_count_right"] == 39
        assert mp["parameter_max_abs_diff"] <= 1e-12
        assert mp["convergence_status_left"] == mp["convergence_status_right"] == "converged"
        pp = comparison["prediction_parity"]
        assert pp["inference_row_count_left"] == pp["inference_row_count_right"] == 6
        assert pp["inference_feature_names_order_equal"] is True
        assert pp["inference_raw_values_max_abs_diff"] == 0.0
        assert pp["inference_raw_missingness_masks_equal"] is True
        assert pp["inference_encoded_feature_names_order_equal"] is True
        assert pp["inference_encoded_values_max_abs_diff"] <= 1e-12
        assert pp["prediction_max_abs_diff"] <= 1e-12
        assert pp["prediction_rank_identical"] is True
        assert pp["prediction_rank_spearman"] == pytest.approx(1.0, abs=1e-12)
        assert pp["predictions_finite_positive"] is True
        sf = comparison["submission_file_parity"]
        assert sf["row_count_left"] == sf["row_count_right"] == 6
        assert sf["id_order_equal"] is True
        assert sf["prediction_max_abs_diff"] <= 1e-12

    for name, validation in parity["submission_validation"].items():
        assert validation["row_count"] == 6, name
        assert validation["ids_match_test"] is True, name
        assert validation["ids_exact_string_preserved"] is True, name
        assert validation["predictions_finite_numeric"] is True, name
    for name, summary in parity["sample_submission_summaries"].items():
        assert summary["validated"] is True, name
        assert summary["row_count"] == 6, name
        assert summary["sample_submission_present"] is True, name

    synth = parity["synthetic_fixture_parity"]
    assert synth["n_rows"] == 37
    assert synth["all_pairs_pass"] is True
    assert set(synth["pairwise_comparisons"]) == set(comparisons)
    for pair_name, comparison in synth["pairwise_comparisons"].items():
        assert comparison["pair_passes"] is True, pair_name
        assert comparison["row_count_left"] == comparison["row_count_right"] == 37
        assert comparison["ids_order_equal"] is True
        assert comparison["file_id_order_equal"] is True
        assert comparison["prediction_max_abs_diff"] <= 1e-12
        assert comparison["prediction_rank_identical"] is True
        assert comparison["prediction_rank_spearman"] == pytest.approx(1.0, abs=1e-12)
        assert comparison["file_prediction_max_abs_diff"] <= 1e-12
        assert comparison["predictions_finite_positive"] is True
        assert comparison["left_submission_validation"]["row_count"] == 37
        assert comparison["right_submission_validation"]["row_count"] == 37
    assert synth["new_notebook_sample_submission_summary"]["validated"] is True
    assert synth["new_notebook_sample_submission_summary"]["row_count"] == 37
    for stdout_info in parity["notebook_stdout_aggregate_only"].values():
        assert stdout_info["stdout_contains_id_like_lines"] is False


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
        assert "USUBJID,prediction" not in stdout
        assert "Locked K01 and M3 validation configurations verified." in stdout
        assert "Dependency diagnostics (python" not in stdout
        assert "Runtime dependency availability check passed" not in stdout
        assert "WARNING: installed dependency versions differ" not in stdout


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
        REPORTS / "K01_calibration_readiness.md",
        REPORTS / "K01_offline_dependency_report.md",
        REPORTS / "K01_2_readable_notebook.md",
    ]
    for path in files:
        assert path.is_file(), path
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
        "import required third-party libraries directly",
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
        assert "scipy==1.18.1" in text, name
    assert "no runtime pip installation commands" in arch.lower()
    assert "custom wheelhouses and offline wheel bundles are unnecessary" in offline.lower()
    assert "no runtime pip installation commands" in offline.lower()
    notebook_text = _notebook_all_text()
    assert "/kaggle/input/competitions/novartis-breastcancer" in notebook_text
    assert notebook_text.count("Install dependencies") >= 2
    assert "Runtime dependency diagnostics" not in notebook_text
    assert "Runtime dependency availability check passed" not in notebook_text
    assert "WARNING: installed dependency versions differ" not in notebook_text
    assert "import lifelines" not in notebook_text
    assert "lifelines==" not in notebook_text
    # Locked scientific configuration must be unchanged by deployment architecture changes.
    cfg, _ = load_k01_config(REPO_ROOT / "configs" / "k01_calibration.json")
    assert cfg["candidate_id"] == "B_ECOG"
    assert cfg["model"]["library"] == "numpy_scipy_efron"
    assert cfg["feature_blocks"] == ["clinical_baseline", "ecog"]
    assert cfg["raw_feature_count"] == 30
    assert cfg["missingness_policy"] == "clinical_value_focused"
    assert cfg["model"]["penalizer"] == 0.1
    assert cfg["model"]["l1_ratio"] == 0.0
    assert cfg["production_training"]["fit_partition"] == "frozen_development_partition"
    assert cfg["validation"]["development_partition_size"] == 974


def test_k01_12_human_readable_notebook_permanent_requirements() -> None:
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for required in (
        "All current and future Kaggle notebooks must contain human-readable Python source code organized into ordinary executable notebook cells",
        "Base64-encoded source code",
        "Compressed source-code payloads",
        "Embedded ZIP archives",
        "Runtime extraction or reconstruction of project modules",
        "Dynamic execution of source-code strings through exec()",
        "Obfuscated Python code",
        "Runtime imports from the local project repository",
    ):
        assert required in agents, required
    arch = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    decisions = (REPO_ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    validation = (REPO_ROOT / "docs" / "VALIDATION.md").read_text(encoding="utf-8")
    for name, text in (
        ("ARCHITECTURE", arch),
        ("DECISIONS", decisions),
        ("VALIDATION", validation),
    ):
        assert "human-readable" in text.lower(), name
        assert "k01-source-export" in text or "k01_source_export" in text or "K01.2" in text, name
