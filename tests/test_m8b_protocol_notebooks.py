from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m8b.analysis import aggregate_repeat_means, fold_spearman_complementarity, subgroup_fold_c_index
from novartis_pfs.m8b.config import candidate_by_id, load_m8b_config
from novartis_pfs.m8b.notebook import (
    GENERATOR_VERSION,
    MAX_RESEARCH_NOTEBOOK_SIZE_BYTES,
    NOTEBOOK_SCHEMA,
    SCREENING_SECTIONS,
    PREFLIGHT_SECTIONS,
    STAGE_C_SECTIONS,
    STAGE_D_SECTIONS,
    build_gpu_preflight_notebook,
    build_gpu_screening_notebook,
    build_gpu_stage_c_validation_notebook,
    build_gpu_stage_d_robustness_notebook,
    verify_research_notebook_policy,
    verify_research_notebook_provenance,
)
from novartis_pfs.m8b.research_inputs import (
    RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT,
    RESEARCH_INPUT_PREPARATION_DIR,
    RESEARCH_INPUT_RELATIVE_PATHS,
    RESEARCH_INPUT_ROOT_OVERRIDE_ENV,
    build_research_input_manifest,
    verify_research_input_dataset,
)
from novartis_pfs.m8b.preflight import estimate_campaign_resources_from_preflight
from novartis_pfs.m8b.protocol import (
    CleanReproductionError,
    ResearchProtocolError,
    build_adapter_context_for_fold,
    build_frozen_scenario_specs,
    build_s06_subgroup_records,
    build_stress_queries_for_fold,
    compute_cross_fitted_training_references_for_fold,
    enforce_phase_authorization,
    load_frozen_research_protocol,
    load_training_only_feature_bases,
    prepare_fold_representation,
    run_research_phase,
    run_stage_b_screening_phase,
    run_stage_c_validation_phase,
    run_stage_d_robustness_phase,
    verify_preflight_execution_gate,
)
from novartis_pfs.m8b.results import build_result_bundle_payload, validate_public_payload, verify_result_bundle_file, write_result_bundle
from novartis_pfs.m8b.targets import add_one_validation_pseudo_targets, build_candidate_pseudo_targets

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m8b_gpu_research.json"
PREFLIGHT_NB = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_preflight.ipynb"
SCREENING_NB = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_foundation_screening.ipynb"
STAGE_C_NB = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_stage_c_validation.ipynb"
STAGE_D_NB = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_stage_d_robustness.ipynb"
PREFLIGHT_PROV = REPORTS / "m8b_gpu_preflight_notebook_provenance.json"
SCREENING_PROV = REPORTS / "m8b_gpu_foundation_screening_notebook_provenance.json"
STAGE_C_PROV = REPORTS / "m8b_gpu_stage_c_validation_notebook_provenance.json"
STAGE_D_PROV = REPORTS / "m8b_gpu_stage_d_robustness_notebook_provenance.json"
RESEARCH_INPUT_MANIFEST = REPORTS / "m8b_research_input_dataset_manifest.json"
RESEARCH_INPUT_PREP = REPO_ROOT / RESEARCH_INPUT_PREPARATION_DIR
DATA_ROOT = REPO_ROOT / "data"


class FakeAdapter:
    def __init__(self) -> None:
        self.contexts: list[dict] = []

    def predict_cases(self, context: dict) -> dict:
        self.contexts.append(context)
        preds = {}
        for case_id, qinfo in context["queries"].items():
            arr = np.asarray(qinfo.get("X_inner", qinfo["X"]), dtype=float)
            preds[case_id] = arr[:, 0].copy() if arr.ndim == 2 and arr.shape[1] > 0 else np.zeros(len(arr))
        return {
            "case_predictions": preds,
            "metadata": {"fake_adapter": True, "query_case_count": len(context["queries"])},
            "resources": {"wall_seconds": 0.01, "gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None},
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


def _protocol_inputs() -> dict[str, str]:
    return {
        "m3_config_raw_text": (REPO_ROOT / "configs" / "m3_validation.json").read_text(encoding="utf-8"),
        "m3_manifest_raw_text": (REPORTS / "m8b_locked_m3_validation_reference.json").read_text(encoding="utf-8"),
        "robustness_protocol_raw_text": (REPORTS / "m3_robustness_protocol.json").read_text(encoding="utf-8"),
        "m2_feature_audit_csv_text": (REPORTS / "m2_feature_audit.csv").read_text(encoding="utf-8"),
    }


def _write_test_preflight_bundle(
    tmp_path: Path,
    config: dict,
    config_sha: str,
    *,
    model_kinds: Sequence[str] = ("tabicl_zero_shot",),
    checkpoint_shas: Mapping[str, str] | None = None,
    status_by_candidate: Mapping[str, str] | None = None,
) -> tuple[Path, Path]:
    config_by_kind: dict[str, dict] = {}
    for cand in config["candidates"]:
        if cand.get("included_in_gpu_notebook"):
            config_by_kind.setdefault(str(cand["model_kind"]), cand)
    candidates: dict[str, Any] = {}
    checkpoint_fps: dict[str, Any] = {}
    for kind in model_kinds:
        cand = config_by_kind[kind]
        cid = str(cand["candidate_id"])
        mc = dict(cand.get("model_config", {}))
        if kind == "mitra_ensemble":
            mc = dict(mc.get("components", [{}])[0].get("model_config", {}))
        expected_sha = (
            checkpoint_shas.get(kind)
            if checkpoint_shas is not None
            else mc.get("checkpoint_sha256", "a" * 64 if "mitra" not in kind else "8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c")
        )
        record_status = str((status_by_candidate or {}).get(cid, "PASS"))
        parity = {
            "status": "NOT_EVALUATED_GPU_ONLY",
            "evaluation_status": "NOT_EVALUATED_GPU_ONLY",
            "gpu_only_preflight": True,
            "independent_cpu_foundation_training_performed": False,
        }
        candidates[cid] = {
            "schema_version": "m8b-gpu-preflight-candidate-v2",
            "preflight_implementation_version": "m8b-gpu-preflight-impl-v2-gpu-only-candidate-level",
            "candidate_id": cid,
            "family": cand["family"],
            "model_kind": kind,
            "device": "cuda",
            "synthetic_only": True,
            "uses_real_patient_data": False,
            "status": record_status,
            "cpu_gpu_training_parity": dict(parity),
            "cpu_gpu_parity": dict(parity),
            "checks": {
                "finite_predictions": True,
                "risk_direction_positive_spearman": True,
                "query_order_invariance": True,
                "batch_composition_invariance": True,
                "same_device_reproducibility": True,
                "fit_predict_lifecycle_recorded": True,
                "gpu_memory_measured_if_cuda": True,
                "cpu_gpu_training_parity_not_evaluated_gpu_only": True,
            },
            "resources": {
                "gpu_memory_measurement_status": "MEASURED_IN_PROCESS",
                "gpu_memory_measurement_valid": True,
                "gpu_peak_allocated_bytes": 2048,
                "gpu_peak_reserved_bytes": 4096,
                "wall_seconds": 0.1,
            },
        }
        if record_status != "PASS":
            candidates[cid]["error"] = {"error_type": "SyntheticPreflightFailure", "error": "synthetic test preflight failure"}
        checkpoint_fps[cid] = {
            "external_checkpoint_required": cand["family"] in {"mitra_v2", "tabicl_v2"},
            "checkpoint": {"sha256": expected_sha, "verified": True} if expected_sha else {},
        }
    payload = build_result_bundle_payload(
        {
            "bundle_type": "gpu_preflight",
            "checkpoint_fingerprints": checkpoint_fps,
            "candidates": candidates,
            "failures": {},
            "aggregate_metrics": {"synthetic_only": True, "candidate_count": len(candidates), "all_status_pass": True},
            "resume_status": {"phase": "stage_a_preflight", "budget_stop": False},
            "blocked_models": {},
            "preflight_metrics": {"wall_seconds": 0.1},
        },
        config=config,
        config_sha256=config_sha,
        code_provenance={
            "notebook_name": "m8b_gpu_preflight.ipynb",
            "notebook_sha256": "a" * 64,
            "writer_version": "m8b-result-bundle-writer-v1",
            "starting_checkpoint": config["starting_checkpoint"],
            "library_versions": dict(config["gpu_runtime_dependencies"]["pinned_packages"]),
            "runtime_profile_id": config["gpu_runtime_dependencies"]["runtime_profile_id"],
            "runtime_profile_version": config["gpu_runtime_dependencies"]["runtime_profile_version"],
            "distribution_metadata_versions": dict(config["gpu_runtime_dependencies"]["pinned_packages"]),
            "imported_module_versions": dict(config["gpu_runtime_dependencies"]["pinned_packages"]),
        },
        runtime_environment={
            "python_version": "3.13.7",
            "device": "cuda",
            "runtime_profile_id": config["gpu_runtime_dependencies"]["runtime_profile_id"],
            "runtime_profile_version": config["gpu_runtime_dependencies"]["runtime_profile_version"],
            "distribution_metadata_versions": dict(config["gpu_runtime_dependencies"]["pinned_packages"]),
            "imported_module_versions": dict(config["gpu_runtime_dependencies"]["pinned_packages"]),
            "fresh_process_import_diagnostics": {
                "status": "PASS",
                "distribution_metadata_verified": True,
                "imported_module_versions_verified": True,
                "cuda_tensor_execution_passed": True,
                "offline_env_enforced": True,
            },
            "torch_cuda_tensor_execution": {
                "status": "PASS",
                "tensor_execution_passed": True,
                "cuda_available": True,
                "device_name": "TEST_GPU",
                "compute_capability": [7, 5],
            },
            "model_asset_resolution": {
                "status": "PASS",
                "all_verified": True,
                "symlink_only": True,
                "source_directory_modified": False,
                "blocked_model_assets_discovered_or_loaded": False,
                "file_count": 3,
                "files": [
                    {
                        "asset_id": asset_id,
                        "destination_relative_path": rel,
                        "symlink": True,
                        "verified": True,
                        "action": "created_symlink",
                    }
                    for asset_id, rel in (
                        ("mitra_v2", "mitra-v2/config.json"),
                        ("mitra_v2", "mitra-v2/model.safetensors"),
                        ("tabicl_v2", "tabicl-v2/tabicl-regressor-v2-20260212.ckpt"),
                    )
                ],
            },
            "gpu_environment": {"cuda_available": True, "device_name": "TEST_GPU", "total_memory_bytes": 16 * 1024**3},
        },
    )
    path = tmp_path / "test_preflight_results.json"
    out = write_result_bundle(payload, path)
    return path, Path(out["checksum_path"])


def test_committed_research_notebooks_policy_provenance_and_deterministic_regeneration(tmp_path: Path) -> None:
    assert PREFLIGHT_NB.is_file() and SCREENING_NB.is_file()
    assert STAGE_C_NB.is_file() and STAGE_D_NB.is_file()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb", "k02_xgb_aft_ecog.ipynb", "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb",
        "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    notebook_cases = (
        (PREFLIGHT_NB, PREFLIGHT_PROV, PREFLIGHT_SECTIONS, "preflight"),
        (SCREENING_NB, SCREENING_PROV, SCREENING_SECTIONS, "screening"),
        (STAGE_C_NB, STAGE_C_PROV, STAGE_C_SECTIONS, "stage_c_validation"),
        (STAGE_D_NB, STAGE_D_PROV, STAGE_D_SECTIONS, "stage_d_robustness"),
    )
    for nb, prov, sections, kind in notebook_cases:
        policy = verify_research_notebook_policy(nb)
        assert policy["policy_scan"]["no_prohibited_source_mechanisms"] is True
        assert policy["policy_scan"]["all_code_cells_compile"] is True
        assert policy["policy_scan"]["all_section_headings_present"] is True
        assert policy["policy_scan"]["forbidden_import_nodes"] == []
        assert policy["policy_scan"]["forbidden_dynamic_call_nodes"] == []
        assert policy["policy_scan"]["local_project_import_nodes"] == []
        assert policy["policy_scan"]["stored_outputs_present"] is False
        assert policy["within_size_limit"] is True
        assert policy["serialized_size_bytes"] <= MAX_RESEARCH_NOTEBOOK_SIZE_BYTES
        verified = verify_research_notebook_provenance(nb, prov)
        assert verified["status"] == "PASS"
        assert verified["local_only_no_kaggle_execution_claim"] is True
        provenance = json.loads(prov.read_text(encoding="utf-8"))
        assert provenance["schema_version"] == NOTEBOOK_SCHEMA
        assert provenance["generator_version"] == GENERATOR_VERSION
        assert provenance["notebook_kind"] == kind
        assert provenance["notebook_has_outputs"] is False and provenance["execution_counts_present"] is False
        assert provenance["embedded_data_policy"]["patient_identifiers_embedded"] is False
        assert provenance["source_payload_policy"]["runtime_package_install_commands_present"] is False
        assert provenance["source_payload_policy"]["automatic_model_downloads_present"] is False
        assert provenance["source_payload_policy"]["leaderboard_output_present"] is False
        assert provenance["runtime_dependency_manifest"]["gpu_required"] is True
        assert provenance["execution_defaults"]["test_data_access_prohibited"] is True
        assert provenance["execution_defaults"]["default_research_input_root"] == RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT
        assert provenance["execution_defaults"]["research_input_root_override_env"] == RESEARCH_INPUT_ROOT_OVERRIDE_ENV
        assert provenance["notebook_size_bytes"] == nb.stat().st_size <= MAX_RESEARCH_NOTEBOOK_SIZE_BYTES
        assert provenance["serialized_size_bytes"] == nb.stat().st_size
        assert provenance["code_source_size_bytes"] > 0 and provenance["markdown_source_size_bytes"] > 0
        assert provenance["total_source_size_bytes"] == provenance["code_source_size_bytes"] + provenance["markdown_source_size_bytes"]
        assert provenance["serialized_size_bytes"] > provenance["total_source_size_bytes"]
        assert provenance["max_serialized_size_bytes"] == MAX_RESEARCH_NOTEBOOK_SIZE_BYTES
        assert provenance["size_limit_enforced"] is True and provenance["within_size_limit"] is True
        assert provenance["external_input_policy"]["externalized_static_metadata"] is True
        assert provenance["external_input_policy"]["embedded_static_metadata_text"] is False
        assert provenance["external_inputs"]
        assert len(provenance["external_inputs"]) == len(RESEARCH_INPUT_RELATIVE_PATHS) == 6
        assert "embedded_inputs" not in provenance
        for item in provenance["external_inputs"]:
            source_path = REPO_ROOT / item["path"]
            assert item["size_bytes"] == source_path.stat().st_size
            assert item["sha256"] == _sha(source_path)
            assert (RESEARCH_INPUT_PREP / item["path"]).read_bytes() == source_path.read_bytes()
        notebook = json.loads(nb.read_text(encoding="utf-8"))
        all_code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        full_text = nb.read_text(encoding="utf-8")
        assert "submission.csv" not in full_text.lower()
        assert "import tabpfn" not in all_code and "import tabfm" not in all_code and "import tabdpt" not in all_code
        assert "allow_auto_download=True" not in all_code.replace(" ", "")
        assert "import torch" in all_code and "import tabicl" in all_code and "import mitra_finetune" in all_code
        assert "import autogluon" in all_code and "import lifelines" in all_code and "import tabarena" in all_code
        assert "verify_torch_cuda_tensor_execution" in all_code
        assert "run_fresh_process_import_diagnostics" in all_code
        assert "import subprocess" in all_code
        assert "shell=True" not in all_code.replace(" ", "") and "os.system(" not in all_code.replace(" ", "")
        assert "pip install" not in all_code.lower()
        assert "numpy==2.1.3" in full_text
        assert "torch==2.11.0+cu130" in full_text
        assert "mitra-finetune==0.3.0" in full_text
        assert "/kaggle/input/datasets/procton/m8b-approved-models" in full_text
        assert "/kaggle/working/m8b-approved-models" in full_text
        assert "prepare_model_asset_workspace" in all_code
        assert "NOT_EVALUATED_GPU_ONLY" in all_code
        assert "M8B.1d" in full_text
        assert RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT in full_text
        assert RESEARCH_INPUT_ROOT_OVERRIDE_ENV in full_text
        assert "EXTERNAL_RESEARCH_INPUTS_VERIFIED" in all_code
        assert "EMBEDDED_LOCKED_INPUTS_VERIFIED" not in all_code
        assert "CONFIG_FILE_SHA256 = hashlib.sha256(CONFIG_RAW_TEXT.encode('utf-8')).hexdigest()" in all_code
        if kind == "preflight":
            assert "m8b_preflight_candidates" in all_code
            assert "candidate_evidence_persisted_immediately" in all_code
            assert "run_preflight_suite(" in all_code and "state_dir=_PREFLIGHT_STATE_DIR" in all_code
            execute_marker = "run_preflight_suite("
        elif kind == "screening":
            assert "first_fold_runtime_feasibility" in all_code
            assert "preflight_skipped_candidate_ids" in all_code
            assert "stage_b_requires_candidate_level_verified_preflight" in all_code
            assert "run_stage_b_screening_phase(" in all_code
            assert "run_stage_c_validation_phase(" not in all_code
            assert "run_stage_d_robustness_phase(" not in all_code
            assert "def _run_stage_d(" not in all_code
            assert "build_stress_queries_for_fold(" not in all_code
            assert "M8B_PHASE_OVERRIDE" not in all_code
            assert "verify_preflight_execution_gate(" in all_code
            execute_marker = "run_stage_b_screening_phase("
        elif kind == "stage_c_validation":
            assert "run_stage_c_validation_phase(" in all_code
            assert "run_stage_b_screening_phase(" not in all_code
            assert "run_stage_d_robustness_phase(" not in all_code
            assert "def _run_stage_d(" not in all_code
            assert "enforce_phase_authorization(" in all_code
            assert "M8B_STAGE_C_AUTHORIZED" in full_text
            assert "M8B_PHASE_OVERRIDE" not in all_code
            execute_marker = "run_stage_c_validation_phase("
        else:
            assert "run_stage_d_robustness_phase(" in all_code
            assert "run_stage_b_screening_phase(" not in all_code
            assert "run_stage_c_validation_phase(" not in all_code
            assert "def _run_stage_d(" in all_code
            assert "build_stress_queries_for_fold(" in all_code
            assert "enforce_phase_authorization(" in all_code
            assert "M8B_STAGE_D_AUTHORIZED" in full_text
            assert "M8B_PHASE_OVERRIDE" not in all_code
            execute_marker = "run_stage_d_robustness_phase("
        assert "resolve_model_source_root" in all_code and "resolve_model_workspace_root" in all_code
        assert "M8B_MODEL_SOURCE_ROOT" in all_code and "M8B_MODEL_WORKSPACE_ROOT" in all_code
        assert "os.environ[\"M8B_MODEL_ROOT\"]" in all_code
        assert "MODEL_ROOT = Path(os.environ[\"M8B_MODEL_ROOT\"])" in all_code
        assert "No manual symlinks" in full_text or "No manual path editing or symlink creation is required" in full_text
        # Asset resolution must execute before model inference/stage execution.
        cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        prep_idx = next(i for i, c in enumerate(cells) if "prepare_model_asset_workspace(" in "".join(c["source"]))
        execute_idx = next(
            i for i, c in enumerate(cells)
            if str(c.get("id", "")).endswith("-execute") and execute_marker in "".join(c["source"])
        )
        assert prep_idx < execute_idx
        assert provenance["runtime_dependency_manifest"]["model_asset_resolution_policy"]["symlink_only"] is True
        assert provenance["execution_defaults"]["default_model_source_root"] == "/kaggle/input/datasets/procton/m8b-approved-models"
        assert provenance["execution_defaults"]["default_model_root"] == "/kaggle/working/m8b-approved-models"
        assert provenance["execution_defaults"]["model_source_root_override_env"] == "M8B_MODEL_SOURCE_ROOT"
        assert provenance["execution_defaults"]["model_workspace_root_override_env"] == "M8B_MODEL_WORKSPACE_ROOT"
        assert f"## 1. {sections[0][2]}" in full_text
        assert "novartisbreastcancer" not in full_text
        assert "/kaggle/input/competitions/novartis-breastcancer" in full_text

    # Deterministic regeneration of all four notebooks (byte-exact) into temporary paths.
    tmp1 = tmp_path / "one"
    tmp2 = tmp_path / "two"
    for root_out in (tmp1, tmp2):
        root_out.mkdir(parents=True, exist_ok=True)
    builders = (
        ("preflight", build_gpu_preflight_notebook, PREFLIGHT_NB, PREFLIGHT_PROV),
        ("screening", build_gpu_screening_notebook, SCREENING_NB, SCREENING_PROV),
        ("stage_c", build_gpu_stage_c_validation_notebook, STAGE_C_NB, STAGE_C_PROV),
        ("stage_d", build_gpu_stage_d_robustness_notebook, STAGE_D_NB, STAGE_D_PROV),
    )
    for label, builder, committed_nb, committed_prov in builders:
        first = builder(
            repo_root=REPO_ROOT,
            notebook_path=tmp1 / f"{label}.ipynb",
            provenance_path=tmp1 / f"{label}_prov.json",
        )
        second = builder(
            repo_root=REPO_ROOT,
            notebook_path=tmp2 / f"{label}.ipynb",
            provenance_path=tmp2 / f"{label}_prov.json",
        )
        assert (tmp1 / f"{label}.ipynb").read_bytes() == committed_nb.read_bytes() == (tmp2 / f"{label}.ipynb").read_bytes()
        assert first["notebook_sha256"] == second["notebook_sha256"] == _sha(committed_nb)
        assert verify_research_notebook_provenance(tmp1 / f"{label}.ipynb", tmp1 / f"{label}_prov.json")["status"] == "PASS"
        assert first["external_inputs"] == json.loads(committed_prov.read_text(encoding="utf-8"))["external_inputs"]


def test_m8b_reports_provenance_manifests_privacy_and_preservation() -> None:
    cfg, config_sha = load_m8b_config(CONFIG_PATH)
    prov = _load("m8b_model_provenance_registry.json")
    assert prov["schema_version"] == "m8b-model-provenance-registry-v1"
    assert prov["config_sha256"] == config_sha
    assert prov["gpu_runtime_measured"] is False and prov["local_gpu_absent"] is True
    assert prov["model_families"]["MITRA_V2"]["status"] == "ELIGIBLE_APACHE_2_0_AWAITING_OWNER_ATTACHMENT"
    assert prov["model_families"]["TABICL_V2"]["status"] == "ELIGIBLE_BSD_3_CLAUSE_LOCAL_CHECKPOINT_VERIFIED"
    assert prov["model_families"]["MITRA_V2"]["licensing"]["source_code_license"] == "Apache-2.0"
    assert prov["model_families"]["TABICL_V2"]["licensing"]["checkpoint_license"] == "BSD-3-Clause"
    assert "single-upstream-call" in prov["model_families"]["MITRA_V2"]["architecture_and_usage"]["fit_predict_lifecycle"]
    assert "initialize -> fit exactly once" in prov["model_families"]["TABICL_V2"]["architecture_and_usage"]["fit_predict_lifecycle"]
    assert prov["model_families"]["NATIVE_CENSORING_SURVIVAL"]["execution_enabled"] is True
    assert prov["model_families"]["CPU_SURVIVAL_FOREST"]["status"] == "ELIGIBLE_LOCAL_CPU_RECOVERED_TOOLCHAIN"
    expected_blocked = {"TABPFN_3_5", "TABPFN_V2_FALLBACK", "TABFM", "TABDPT"}
    assert set(prov["blocked_or_disabled_models"]) == expected_blocked
    for label in expected_blocked:
        entry = prov["blocked_or_disabled_models"][label]
        assert "BLOCKED" in entry["status"]
        assert entry["execution_enabled"] is False
        assert entry["download_or_execution_performed"] is False
        assert entry["files"]
    approval_ids = {r["request_id"] for r in prov["owner_approval_requests"]}
    assert approval_ids == {
        "M8B-OWNER-APPROVAL-TABPFN-3.5", "M8B-OWNER-APPROVAL-TABPFN-V2-FALLBACK",
        "M8B-OWNER-APPROVAL-TABFM", "M8B-OWNER-APPROVAL-TABDPT",
    }
    for req in prov["owner_approval_requests"]:
        assert req["specific_questions"]
    for family in prov["model_families"].values():
        if "gpu_requirements_estimate" in family:
            assert family["gpu_requirements_estimate"]["status"] == "UNVERIFIED_ESTIMATE_NO_LOCAL_GPU"

    dep = _load("m8b_gpu_dependency_manifest.json")
    cfg_dep = cfg["gpu_runtime_dependencies"]
    assert dep["schema_version"] == "m8b-gpu-dependency-manifest-v2"
    assert dep["config_sha256"] == config_sha
    assert dep["runtime_profile_id"] == cfg_dep["runtime_profile_id"]
    assert dep["runtime_profile_version"] == cfg_dep["runtime_profile_version"]
    assert dep["pinned_packages"]["torch"] == "2.11.0+cu130"
    assert dep["pinned_packages"]["numpy"] == "2.1.3"
    assert dep["pinned_packages"]["lifelines"] == "0.30.3"
    assert dep["native_runtime_packages"] == cfg_dep["native_runtime_packages"]
    assert dep["additional_packages"] == cfg_dep["additional_packages"]
    assert dep["additional_kaggle_install_dependencies"] == list(cfg_dep["additional_kaggle_install_dependencies"])
    assert "kaggle_install_dependencies" not in dep
    assert all("torch" not in s and "numpy" not in s and "pandas" not in s and "scipy" not in s and "scikit-learn" not in s for s in dep["additional_kaggle_install_dependencies"])
    assert dep["torch_cuda_build_policy"]["local_version_suffix"] == "+cu130"
    assert dep["target_gpu_hardware"]["requires_bf16"] is False and dep["target_gpu_hardware"]["requires_flash_attention"] is False
    assert dep["fresh_process_import_diagnostics"]["enabled"] is True
    assert dep["runtime_verification"]["distinguish_distribution_metadata_from_imported_module_versions"] is True
    assert dep["runtime_verification"]["verify_torch_cuda_build_suffix_explicitly"] is True
    assert dep["runtime_verification"]["verify_actual_gpu_tensor_execution"] is True
    assert dep["runtime_verification"]["run_fresh_process_import_diagnostics_in_preflight"] is True
    assert dep["runtime_verification"]["runtime_pip_install_commands_present"] is False
    assert dep["runtime_verification"]["internet_required_during_execution"] is False
    assert dep["compatibility_evidence"]["resolution_status"] == "CLEAN_NO_CONFLICTS"
    assert dep["compatibility_evidence"]["resolved_package_count"] == 151
    assert dep["compatibility_evidence"]["torch_wheel_metadata"]["version"] == "2.11.0+cu130"
    assert dep["compatibility_evidence"]["external_owner_observed_gpu_evidence"]["status"] == "OWNER_REPORTED_EXTERNAL_OBSERVATION_NOT_LOCAL_EXECUTION"
    assert dep["local_research_environment_preserved"]["packages"]["numpy"] == "2.5.5"
    assert dep["local_research_environment_preserved"]["preserved_unchanged"] is True
    assert dep["kaggle_setup_instructions"]["additional_requirements_list_only"] == list(cfg_dep["additional_kaggle_install_dependencies"])
    assert dep["kaggle_setup_instructions"]["native_packages_do_not_reinstall"] is True
    assert dep["kaggle_environment_contract"]["exact_default_competition_data_root"] == "/kaggle/input/competitions/novartis-breastcancer"
    assert dep["kaggle_environment_contract"]["legacy_alternate_data_root_aliases"] == []
    assert dep["kaggle_environment_contract"]["stage_a_preflight_required_before_stage_b"] is True
    assert dep["kaggle_environment_contract"]["stage_c_and_stage_d_require_explicit_architect_owner_authorization_after_stage_b_review"] is True
    assert dep["kaggle_environment_contract"]["checkpoint_runtime_profile_invalidation"] is True
    assert dep["blocked_or_conditional_packages"]["installed_by_default"] is False
    assert all(v["installed"] is False and v["downloaded"] is False for v in dep["blocked_or_conditional_packages"]["blocked_model_packages"].values())
    assert dep["local_cpu_isolated_environment"]["packages"]["scikit-survival"] == "0.28.0"
    assert dep["verification_status"]["kaggle_gpu_environment_verified"] is False
    assert dep["verification_status"]["profile_compatibility_static_resolution_verified"] is True

    inp = _load("m8b_kaggle_input_manifest.json")
    assert inp["schema_version"] == "m8b-kaggle-input-manifest-v1"
    assert inp["config_sha256"] == config_sha
    assert inp["competition_data_input"]["default_kaggle_competition_data_root"] == "/kaggle/input/competitions/novartis-breastcancer"
    assert inp["competition_data_input"]["exact_default_root_enforced"] is True
    assert inp["competition_data_input"]["legacy_alternate_data_root_aliases"] == []
    assert inp["competition_data_input"]["test_data_access_prohibited"] is True
    assets = {a["attachment_id"]: a for a in inp["model_attachment_input"]["attachment_assets"]}
    assert assets["mitra_v2"]["attachment_enabled"] is True and assets["tabicl_v2"]["attachment_enabled"] is True
    for blocked in ("tabpfn_3_5", "tabpfn_v2_fallback", "tabfm", "tabdpt"):
        assert assets[blocked]["attachment_enabled"] is False
        assert assets[blocked]["do_not_attach_or_load_until_owner_approved"] is True
    mitra_files = {f["filename"]: f for f in assets["mitra_v2"]["files"]}
    assert mitra_files["model.safetensors"]["sha256"] == "8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c"
    assert mitra_files["model.safetensors"]["expected_size_bytes"] == 306776952
    assert mitra_files["config.json"]["sha256"] == "f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6"
    tab_file = assets["tabicl_v2"]["files"][0]
    assert tab_file["sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    assert tab_file["expected_size_bytes"] == 114324594
    assert tab_file["expected_source_mount"] == "/kaggle/input/datasets/procton/m8b-approved-models"
    assert tab_file["expected_source_filename"] == "tabicl-regressor-v2-20260212.ckpt"
    assert tab_file["expected_canonical_workspace_path"] == "/kaggle/working/m8b-approved-models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt"
    assert tab_file["canonical_symlink_only"] is True
    inp_model = inp["model_attachment_input"]
    assert inp_model["model_source_root_default"] == "/kaggle/input/datasets/procton/m8b-approved-models"
    assert inp_model["model_source_root_override_env"] == "M8B_MODEL_SOURCE_ROOT"
    assert inp_model["canonical_model_workspace_root_default"] == "/kaggle/working/m8b-approved-models"
    assert inp_model["model_workspace_root_override_env"] == "M8B_MODEL_WORKSPACE_ROOT"
    assert inp_model["canonical_model_root_env_assignment"] == "M8B_MODEL_ROOT"
    assert inp_model["manual_symlink_creation_required"] is False
    assert inp_model["model_asset_resolution_policy"]["symlink_only"] is True
    assert "flattened" in inp_model["supported_source_layouts"] and "nested" in inp_model["supported_source_layouts"]

    readiness = (REPORTS / "M8B_1_gpu_research_readiness.md").read_text(encoding="utf-8")
    plan = (REPORTS / "m8b_gpu_campaign_plan.md").read_text(encoding="utf-8")
    for token in (
        "COMPLETE LOCALLY", "READY_FOR_ARCHITECT_REVIEW_AND_OWNER_MANUAL_KAGGLE_EXECUTION",
        "0.649927529242", "0.642222758886", "0.647185483631",
        "BLOCKED_PENDING_OWNER_APPROVAL", "BLOCKED_PENDING_APPROVAL",
        "novartis-pfs m8b-import-results", "torch==2.11.0+cu130", "numpy==2.1.3",
        "m8b_gpu_preflight.ipynb", "m8b_gpu_foundation_screening.ipynb", "unverified",
        "K03 reference deployment champion: **unchanged**",
        "/kaggle/input/competitions/novartis-breastcancer", "Stage B requires", "M8B_STAGE_C_AUTHORIZED",
        "M8B_AUTHORIZATION_REFERENCE", "M8B.1a", "M8B_1a_scientific_integrity.md",
        "M8B.1b", "m8b-kaggle-native-python313-torch211-cu130-v1", "fresh-process import diagnostics",
        "mitra-finetune==0.3.0", "lifelines==0.30.3", "M8B_1b_kaggle_native_runtime_alignment.md",
        "M8B.1c", "/kaggle/input/datasets/procton/m8b-approved-models",
        "/kaggle/working/m8b-approved-models", "M8B_MODEL_SOURCE_ROOT", "M8B_MODEL_WORKSPACE_ROOT",
        "automatic approved-model asset resolution", "symbolic links", "M8B_1c_model_asset_resolution.md",
        "M8B.1d", "NOT_EVALUATED_GPU_ONLY", "M8B_1d_accelerated_gpu_research.md",
        "candidate-level", "mitra_zero_shot", "excluded", "first_fold_runtime_feasibility",
        "fit_predict_lifecycle", "same-fitted-state",
        "M8B.1d.2", "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
        "/kaggle/input/datasets/procton/m8b-research-inputs", "M8B_RESEARCH_INPUT_ROOT",
        "34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a",
        "M8B_1d_2_kaggle_kernel_size_hotfix.md", "900,000",
    ):
        assert token in readiness, token
    assert "numpy==2.5.5" not in readiness.split("## 8. Exact Owner manual instructions")[1].split("### 8.3")[0]
    assert "torch==2.13.0" not in readiness
    for token in (
        "Stage A", "Stage B", "Stage C", "Stage D", "13 frozen scenarios",
        "RESUMABLE_BUDGET_STOP", "measured", "M9", "M8B.1b", "runtime profile",
        "mitra-finetune==0.3.0", "torch==2.11.0+cu130", "fresh-process import diagnostics",
        "M8B.1c", "/kaggle/input/datasets/procton/m8b-approved-models",
        "/kaggle/working/m8b-approved-models", "M8B_MODEL_SOURCE_ROOT", "M8B_MODEL_WORKSPACE_ROOT",
        "symlink", "blocked", "M8B.1d", "GPU-only", "NOT_EVALUATED_GPU_ONLY",
        "excluded", "candidate-level", "first frozen fold", "component",
        "M8B.1d.2", "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
        "/kaggle/input/datasets/procton/m8b-research-inputs", "34e4b3c0",
    ):
        assert token in plan, token
    assert "novartisbreastcancer" not in readiness and "novartisbreastcancer" not in plan
    integrity = (REPORTS / "M8B_1a_scientific_integrity.md").read_text(encoding="utf-8")
    assert _sha(REPORTS / "M8B_1a_scientific_integrity.md") == "882cd988b62aebf3b1041a9bb898b28725c154270522126c31f82d3552b93c08"
    for token in (
        "M8B.1a", "Root causes", "pseudo_validation_i", "Fit-once/predict-many",
        "Unresolved upstream API limitation", "torch.cuda.mem_get_info", "Stage B requires",
        "M8B_STAGE_C_AUTHORIZED", "M8B_AUTHORIZATION_REFERENCE", "Unresolved upstream API limitations",
    ):
        assert token in integrity, token
    alignment = (REPORTS / "M8B_1b_kaggle_native_runtime_alignment.md").read_text(encoding="utf-8")
    for token in (
        "M8B.1b", "Observed external issue", "Research dependency version mismatch",
        "m8b-kaggle-native-python313-torch211-cu130-v1", "numpy", "2.1.3", "torch", "2.11.0+cu130",
        "mitra-finetune==0.3.0", "autogluon.tabular[mitra]==1.6.4", "tabarena==0.1.0",
        "tabicl==2.2.1", "lifelines==0.30.3", "151 packages", "CLEAN_NO_CONFLICTS",
        "tabarena", "tabicl", "do not expose `__version__`", "Fresh-process import diagnostics",
        "verify_torch_cuda_tensor_execution", "Tesla T4", "BF16", "FlashAttention",
        "runtime_profile_id", "incompatible", "Exact Owner Kaggle setup instructions",
        "Unresolved GPU risks and limitations",
    ):
        assert token in alignment, token
    alignment_setup = alignment.split("Exact Owner Kaggle setup instructions")[1]
    assert "numpy==2.5.5" not in alignment_setup
    assert "torch==2.13.0" not in alignment_setup
    assert _sha(REPORTS / "M8B_1b_kaggle_native_runtime_alignment.md") == "7ff63c94decdd9fe237b0028161db8f4b2d2219597cc3547e363eaf85f4deef5"
    asset_report = (REPORTS / "M8B_1c_model_asset_resolution.md").read_text(encoding="utf-8")
    for token in (
        "M8B.1c", "Observed Kaggle environment", "/kaggle/input/datasets/procton/m8b-approved-models",
        "/kaggle/working/m8b-approved-models",
        "M8B_MODEL_SOURCE_ROOT", "M8B_MODEL_WORKSPACE_ROOT", "M8B_MODEL_ROOT",
        "model.safetensors", "config.json", "tabicl-regressor-v2-20260212.ckpt",
        "306776952", "114324594", "symbolic links", "flattened", "nested",
        "missing", "size mismatch", "SHA-256", "ambiguous", "conflicting",
        "repeated execution", "source directory is never modified", "blocked",
        "deterministic", "Owner execution instructions",
        "Limitations and unresolved risks",
    ):
        assert token in asset_report, token
    assert "306776952" in asset_report and "8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c" in asset_report
    assert "tabicl" in asset_report.lower()
    assert _sha(REPORTS / "M8B_1c_model_asset_resolution.md") == "099b99394258c4ceef97b22a94d49796caabe7101ee40b8cc8802f3cc0e566a5"
    accelerated = (REPORTS / "M8B_1d_accelerated_gpu_research.md").read_text(encoding="utf-8")
    for token in (
        "M8B.1d", "0e8456c112ecaea882d76104084c44d4e55bd50c", "GPU-only",
        "NOT_EVALUATED_GPU_ONLY", "Mitra zero-shot", "ViewSpec", "max_epochs",
        "fit_predict_lifecycle", "same-fitted-state CPU/GPU inference parity",
        "identical learned parameters", "independent cross-device training sensitivity",
        "historical", "candidate-level", "excluded_candidate_configurations",
        "component evidence", "without retraining", "first frozen fold",
        "first_fold_runtime_feasibility", "/kaggle/input/datasets/procton/m8b-approved-models",
        "/kaggle/working/m8b-approved-models", "M8B_MODEL_SOURCE_ROOT", "M8B_MODEL_WORKSPACE_ROOT",
        "M8B.1b", "m8b-kaggle-native-python313-torch211-cu130-v1",
        "M8B_STAGE_C_AUTHORIZED", "M8B_STAGE_D_AUTHORIZED", "M8B_AUTHORIZATION_REFERENCE",
        "Owner Kaggle execution instructions", "limitations", "Realistic remaining limitations",
        "M8B.1d.2", "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ):
        assert token in accelerated, token
    hotfix_report = (REPORTS / "M8B_1d_2_kaggle_kernel_size_hotfix.md").read_text(encoding="utf-8")
    for token in (
        "M8B.1d.2", "1,501,552", "900,000", "CONFIG_FILE_SHA256",
        "34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a",
        "b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8",
        RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT, RESEARCH_INPUT_ROOT_OVERRIDE_ENV,
        "kaggle_datasets/m8b-research-inputs", "m8b_research_input_dataset_manifest.json",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
        "Owner dataset upload and execution instructions", "Limitations and unresolved items",
        "Stage A re-execution is **not** required", "No Kaggle notebook was executed",
    ):
        assert token in hotfix_report, token
    dataset_manifest = _load("m8b_research_input_dataset_manifest.json")
    assert dataset_manifest["schema_version"] == "m8b-research-input-dataset-v1"
    assert dataset_manifest["preparation_directory"] == RESEARCH_INPUT_PREPARATION_DIR
    assert dataset_manifest["default_kaggle_attachment_root"] == RESEARCH_INPUT_DEFAULT_KAGGLE_ROOT
    assert dataset_manifest["override_env"] == RESEARCH_INPUT_ROOT_OVERRIDE_ENV
    assert dataset_manifest["dataset_file_count"] == len(RESEARCH_INPUT_RELATIVE_PATHS) == 6
    assert [item["relative_path"] for item in dataset_manifest["files"]] == list(RESEARCH_INPUT_RELATIVE_PATHS)
    assert dataset_manifest["safety_policy"]["contains_raw_patient_data"] is False
    assert dataset_manifest["safety_policy"]["contains_patient_identifiers"] is False
    assert dataset_manifest["safety_policy"]["contains_model_weights"] is False
    assert dataset_manifest["safety_policy"]["contains_python_source"] is False
    assert verify_research_input_dataset(REPO_ROOT)["status"] == "PASS"
    assert dataset_manifest == build_research_input_manifest(REPO_ROOT)

    ref = _load("m8b_locked_m3_validation_reference.json")
    src_manifest = _load("m3_fold_manifest.json")
    assert ref["source_m3_manifest_sha256"] == _sha(REPORTS / "m3_fold_manifest.json")
    assert ref["repeats"] == src_manifest["repeats"]
    assert ref["split_fingerprints"] == src_manifest["split_fingerprints"]
    assert ref["confirmation_partition"] == src_manifest["confirmation_partition"]
    assert "raw_data_fingerprints" not in ref

    # Accepted K03/raw/M3 preservation.
    assert _sha(REPO_ROOT / "configs" / "k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert _sha(REPO_ROOT / "notebooks" / "k03_three_family_ensemble.ipynb") == "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421"
    assert _sha(REPO_ROOT / "configs" / "m3_validation.json") == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    assert _sha(REPORTS / "m3_fold_manifest.json") == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert not (REPO_ROOT / "submission.csv").exists()

    # No real patient IDs in any committed M8B artifact/docs.
    m8b_files = [
        CONFIG_PATH,
        REPO_ROOT / "AGENTS.md",
        REPO_ROOT / "README.md",
        *[REPO_ROOT / "docs" / name for name in ("ARCHITECTURE.md", "STATUS.md", "DECISIONS.md", "EXPERIMENTS.md", "VALIDATION.md", "ROADMAP.md")],
        REPORTS / "M8B_1_gpu_research_readiness.md",
        REPORTS / "m8b_gpu_campaign_plan.md",
        REPORTS / "m8b_model_provenance_registry.json",
        REPORTS / "m8b_gpu_dependency_manifest.json",
        REPORTS / "m8b_kaggle_input_manifest.json",
        REPORTS / "m8b_locked_m3_validation_reference.json",
        REPORTS / "M8B_1a_scientific_integrity.md",
        REPORTS / "M8B_1b_kaggle_native_runtime_alignment.md",
        REPORTS / "M8B_1c_model_asset_resolution.md",
        REPORTS / "M8B_1d_accelerated_gpu_research.md",
        REPORTS / "M8B_1d_2_kaggle_kernel_size_hotfix.md",
        RESEARCH_INPUT_MANIFEST,
        PREFLIGHT_NB, SCREENING_NB, STAGE_C_NB, STAGE_D_NB,
        PREFLIGHT_PROV, SCREENING_PROV, STAGE_C_PROV, STAGE_D_PROV,
        *[RESEARCH_INPUT_PREP / rel for rel in RESEARCH_INPUT_RELATIVE_PATHS],
    ]
    if (DATA_ROOT / "train.csv").is_file() and (DATA_ROOT / "test.csv").is_file():
        ids = _all_real_ids()
        assert len(ids) == 1152
        for path in m8b_files:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            tokens = set(re.findall(r"\b[0-9a-f]{16}\b", text))
            assert not (tokens & ids), path.name


def _make_train_only_root(tmp_path: Path) -> Path:
    root = tmp_path / "train_only_data"
    (root / "train").mkdir(parents=True)
    shutil.copy2(DATA_ROOT / "train.csv", root / "train.csv")
    for table in ("ECG", "ECOG", "VS", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"):
        shutil.copy2(DATA_ROOT / "train" / f"{table}.csv", root / "train" / f"{table}.csv")
    return root


def test_frozen_protocol_reconstructs_from_train_only_without_test_inputs(tmp_path: Path) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    train_only = _make_train_only_root(tmp_path)
    assert not (train_only / "test.csv").exists() and not (train_only / "test").exists()
    cfg, sha = load_m8b_config(CONFIG_PATH)
    inputs = _protocol_inputs()
    protocol = load_frozen_research_protocol(data_root=train_only, config=cfg, config_sha=sha, **inputs)
    assert len(protocol.dev_ids) == 974 and len(protocol.confirm_ids) == 172
    assert not (set(protocol.dev_ids) & set(protocol.confirm_ids))
    assert len(protocol.expected_folds) == 15 and len(protocol.fold_objects) == 15
    assert len(protocol.scenario_specs) == 13
    assert len(protocol.zero_support_columns) == 60
    assert set(protocol.scenario_specs) == set(cfg["validation"]["stage_d"]["scenarios"])
    for repeat_seed in (2027, 2028, 2029):
        for fold in range(5):
            key = (repeat_seed, fold)
            assert protocol.fold_objects[key].fingerprint == cfg["validation"]["outer_fold_sha256"][f"{repeat_seed}:{fold}"]
            assert protocol.expected_folds[key]["fingerprint"] == protocol.fold_objects[key].fingerprint
            assert set(str(v) for v in protocol.fold_objects[key].validation_ids).issubset(set(protocol.dev_ids))
    bases = load_training_only_feature_bases(protocol, train_only)
    assert len(bases["compact"]["dataset"].X.columns) == 30
    assert len(bases["transfer"]["dataset"].X.columns) == 146
    assert set(protocol.confirm_ids) & set(str(v) for v in bases["sources"].alignment.patient_ids) == set()

    # Tampering locked reference identity fails loudly.
    bad_ref = json.loads(inputs["m3_manifest_raw_text"])
    bad_ref["source_m3_manifest_sha256"] = "0" * 64
    bad_inputs = dict(inputs)
    bad_inputs["m3_manifest_raw_text"] = json.dumps(bad_ref)
    with pytest.raises(ResearchProtocolError):
        load_frozen_research_protocol(data_root=train_only, config=cfg, config_sha=sha, **bad_inputs)


def test_stage_b_resume_tamper_budget_stop_and_finetune_context(tmp_path: Path) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, sha = load_m8b_config(CONFIG_PATH)
    inputs = _protocol_inputs()
    adapter = FakeAdapter()
    cid = "TABICL_V2_PSEUDO_RMST730_COMPACT"
    ckpt_root = tmp_path / "ckpt"
    preflight_path, preflight_checksum = _write_test_preflight_bundle(tmp_path, cfg, sha, model_kinds=("tabicl_zero_shot",))
    # Stage B without preflight gate fails loudly before any fitting.
    with pytest.raises(ResearchProtocolError):
        run_research_phase(
            data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
            checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=[cid],
            adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True, **inputs,
        )
    result = run_research_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
        checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=[cid],
        adapter_factory=lambda c: adapter, skip_asset_verification=True,
        preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum, **inputs,
    )
    assert result["phase_status"] == "PASS"
    assert result["candidates"][cid]["status"] == "PASS"
    assert len(result["candidates"][cid]["folds"]) == 5
    assert result["resume_status"]["computed_new_folds"] == 5
    assert result["resume_status"]["reused_checkpoints"] == 0
    assert result["candidates"][cid]["aggregate_metrics"]["fold_count"] == 5
    assert result["candidates"][cid]["resources_summary"]["fold_count_with_resource_telemetry"] == 5
    assert result["candidates"][cid]["resources_summary"]["total_wall_seconds_sum"] == pytest.approx(0.05)
    assert result["candidates"][cid]["folds"][0]["total_wall_seconds"] == pytest.approx(0.01)
    assert result["candidates"][cid]["folds"][0]["checkpoint_reused"] is False
    assert result["resume_status"]["test_data_accessed"] is False
    assert not result["failures"]
    # Check the bundle payload schema validates with aggregate-only metrics.
    payload = build_result_bundle_payload(
        result, config=cfg, config_sha256=sha,
        code_provenance={
            "notebook_name": "m8b_gpu_foundation_screening.ipynb",
            "notebook_sha256": "verified_by_committed_provenance_report",
            "writer_version": "m8b-result-bundle-writer-v1",
            "starting_checkpoint": cfg["starting_checkpoint"],
            "library_versions": {"numpy": "2.5.5"},
        },
        runtime_environment={"python_version": "3.13.7"},
    )
    validate_public_payload(payload)

    # Resume reuses all five valid checkpoints without invoking adapter.
    adapter2 = FakeAdapter()
    resumed = run_research_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
        checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=[cid],
        adapter_factory=lambda c: adapter2, skip_asset_verification=True,
        preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum, **inputs,
    )
    assert resumed["phase_status"] == "PASS"
    assert resumed["resume_status"]["reused_checkpoints"] == 5
    assert resumed["resume_status"]["computed_new_folds"] == 0
    assert resumed["candidates"][cid]["resources_summary"]["total_wall_seconds_sum"] == pytest.approx(0.05)
    assert all(f["checkpoint_reused"] is True for f in resumed["candidates"][cid]["folds"])
    assert len(adapter2.contexts) == 0

    # Tampered checkpoint prediction/score fails loudly on resume (never silently reused/recomputed).
    ckpt_file = ckpt_root / "checkpoints" / "clean" / cid / "fold_2027_0.json"
    original = json.loads(ckpt_file.read_text(encoding="utf-8"))
    tampered = json.loads(json.dumps(original))
    tampered["fold_score"]["c_index"] = float(tampered["fold_score"]["c_index"]) + 0.1
    ckpt_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ResearchProtocolError):
        run_research_phase(
            data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
            checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=[cid],
            adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True, **inputs,
        )
    ckpt_file.write_text(json.dumps(original), encoding="utf-8")

    # Incompatible runtime profile checkpoint is rejected loudly (M8B.1b invalidation).
    wrong_profile = json.loads(json.dumps(original))
    wrong_profile["runtime_profile_id"] = "old-incompatible-profile"
    ckpt_file.write_text(json.dumps(wrong_profile), encoding="utf-8")
    with pytest.raises(ResearchProtocolError, match="Incompatible research checkpoint runtime profile"):
        run_research_phase(
            data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
            checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=[cid],
            adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True,
            preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum, **inputs,
        )
    missing_profile = json.loads(json.dumps(original))
    missing_profile.pop("runtime_profile_version", None)
    ckpt_file.write_text(json.dumps(missing_profile), encoding="utf-8")
    with pytest.raises(ResearchProtocolError, match="Incompatible research checkpoint runtime profile"):
        run_research_phase(
            data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
            checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=[cid],
            adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True,
            preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum, **inputs,
        )
    ckpt_file.write_text(json.dumps(original), encoding="utf-8")

    # Tiny budget stops before fitting and reports resumable status; larger budget then resumes.
    budget_root = tmp_path / "budget_ckpt"
    stopped = run_research_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
        checkpoint_root=budget_root, model_root=None, device="cpu", candidate_ids=[cid],
        adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True,
        preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum,
        time_budget_seconds=0.0, **inputs,
    )
    assert stopped["phase_status"] == "RESUMABLE_BUDGET_STOP"
    assert stopped["resume_status"]["budget_stop"] is True
    assert stopped["resume_status"]["computed_new_folds"] == 0
    assert stopped["resume_status"]["pending_fold_count"] == 5
    assert stopped["candidates"][cid]["status"] == "RESUMABLE_BUDGET_STOP"
    resumed_after_budget = run_research_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
        checkpoint_root=budget_root, model_root=None, device="cpu", candidate_ids=[cid],
        adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True,
        preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum,
        time_budget_seconds=600.0, **inputs,
    )
    assert resumed_after_budget["phase_status"] == "PASS"
    assert resumed_after_budget["resume_status"]["computed_new_folds"] == 5

    # One fold context for a fine-tune candidate proves strict inner partition use.
    protocol = load_frozen_research_protocol(data_root=DATA_ROOT, config=cfg, config_sha=sha, **inputs)
    bases = load_training_only_feature_bases(protocol, DATA_ROOT)
    ft_cand = candidate_by_id(cfg, "MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT")
    raw_cache: dict = {}
    rep = prepare_fold_representation(protocol, bases, ft_cand, 2027, 0, raw_cache)
    context, feature_meta = build_adapter_context_for_fold(protocol, ft_cand, rep)
    assert len(rep["train_ids"]) == 774
    assert context["full_train"]["X"] is None
    assert 0 < context["inner_train"]["X"].shape[0] < 774
    assert context["inner_val"]["X"].shape[0] > 0
    assert context["queries"]["clean"]["X"].shape[0] == len(rep["val_ids"]) == 200
    assert context["queries"]["clean"]["X_inner"].shape == context["queries"]["clean"]["X"].shape
    assert feature_meta["preprocessing_fit_on_training_partition_only"] is True
    assert feature_meta["pseudo_target"]["applied"] is True
    assert feature_meta["pseudo_target"]["horizon_days"] == 730.0
    assert feature_meta["pseudo_target"]["inner_training_source"] == "inner_training_outcomes_only"
    assert feature_meta["pseudo_target"]["inner_val_training_reference_source"] == "frozen_inner_training_only_add_one"
    assert feature_meta["pseudo_target"]["outer_validation_outcomes_used"] is False
    # Verify strict partition-local pseudo-target construction in the actual fold context.
    inner = rep["inner"]
    policy = cfg["pseudo_observation_adaptation"]["support_policy"]
    inner_train_tau = np.asarray(inner["inner_train"].targets.time, dtype=float) - 99.0
    inner_train_event = np.asarray(inner["inner_train"].targets.event, dtype=int)
    inner_val_tau = np.asarray(inner["inner_val"].targets.time, dtype=float) - 99.0
    inner_val_event = np.asarray(inner["inner_val"].targets.event, dtype=int)
    expected_inner_train = build_candidate_pseudo_targets(inner_train_tau, inner_train_event, 730.0, policy)["pseudo"]
    expected_inner_val = add_one_validation_pseudo_targets(
        inner_train_tau, inner_train_event, inner_val_tau, inner_val_event, 730.0, policy
    )["pseudo"]
    assert np.allclose(context["inner_train"]["y_pseudo"], expected_inner_train, atol=0.0, rtol=0.0)
    assert np.allclose(context["inner_val"]["y_pseudo"], expected_inner_val, atol=0.0, rtol=0.0)
    # Outer training and validation partitions are disjoint and confirmation not used.
    assert set(rep["train_ids"]) & set(rep["val_ids"]) == set()
    assert set(rep["val_ids"]) & set(protocol.confirm_ids) == set()


def test_stage_d_not_ready_stress_queries_s06_and_cross_fitted_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, sha = load_m8b_config(CONFIG_PATH)
    inputs = _protocol_inputs()
    cid = "NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER"
    # Stage D requires explicit authorization env + reference after Stage B review.
    monkeypatch.delenv("M8B_STAGE_D_AUTHORIZED", raising=False)
    monkeypatch.delenv("M8B_AUTHORIZATION_REFERENCE", raising=False)
    with pytest.raises(ResearchProtocolError):
        run_research_phase(
            data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_d_robustness",
            checkpoint_root=tmp_path / "no_ckpt", model_root=None, device="cpu", candidate_ids=[cid],
            adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True, **inputs,
        )
    monkeypatch.setenv("M8B_STAGE_D_AUTHORIZED", "1")
    monkeypatch.setenv("M8B_AUTHORIZATION_REFERENCE", "ARCHITECT-OWNER-TEST-APPROVAL")
    # Stage D with no clean checkpoints explicitly reports NOT_READY without fitting.
    not_ready = run_research_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_d_robustness",
        checkpoint_root=tmp_path / "no_ckpt", model_root=None, device="cpu", candidate_ids=[cid],
        adapter_factory=lambda c: FakeAdapter(), skip_asset_verification=True, **inputs,
    )
    assert not_ready["candidates"][cid]["status"] == "NOT_READY_FOR_ROBUSTNESS"
    assert not_ready["candidates"][cid]["scenarios"] == {}
    assert not_ready["phase_status"] == "PARTIAL"
    validate_public_payload(
        build_result_bundle_payload(
            not_ready, config=cfg, config_sha256=sha,
            code_provenance={
                "notebook_name": "m8b_gpu_foundation_screening.ipynb",
                "notebook_sha256": "verified_by_committed_provenance_report",
                "writer_version": "m8b-result-bundle-writer-v1",
                "starting_checkpoint": cfg["starting_checkpoint"],
                "library_versions": {"numpy": "2.5.5"},
            },
            runtime_environment={"python_version": "3.13.7"},
        )
    )

    protocol = load_frozen_research_protocol(data_root=DATA_ROOT, config=cfg, config_sha=sha, **inputs)
    bases = load_training_only_feature_bases(protocol, DATA_ROOT)
    raw_cache: dict = {}
    native_cand = candidate_by_id(cfg, cid)
    rep = prepare_fold_representation(protocol, bases, native_cand, 2027, 0, raw_cache)
    stress_queries, scenario_meta, summary = build_stress_queries_for_fold(bases["sources"], protocol, native_cand, rep)
    assert len(scenario_meta) == 13
    assert set(scenario_meta) == set(cfg["validation"]["stage_d"]["scenarios"])
    assert scenario_meta["S01"]["uses_clean_predictions"] is True
    assert scenario_meta["S04"]["uses_clean_predictions"] is True
    assert scenario_meta["S04"]["extra"]["zero_support_columns_excluded_count"] == 60
    assert summary["scenario_count"] == 13
    assert summary["nonclean_case_count"] == len(stress_queries)
    n_blocks = len(build_adapter_context_for_fold(protocol, native_cand, rep)[0]["feature_block_layout"]["block_names"])
    for sid, meta in scenario_meta.items():
        if meta["uses_clean_predictions"]:
            assert sid not in stress_queries
        else:
            assert sid in stress_queries
            assert np.isfinite(np.asarray(stress_queries[sid]["X"], dtype=float)).all()
            assert stress_queries[sid]["presence"].shape[1] == n_blocks
    # All stressed query matrices finite and no outcome leakage inputs in context.
    context, _meta = build_adapter_context_for_fold(protocol, native_cand, rep)
    assert context["feature_block_layout"]["block_dims"]
    assert context["full_train"]["presence"].shape[1] == len(context["feature_block_layout"]["block_names"])
    assert context["queries"]["clean"]["presence"].shape == (len(rep["val_ids"]), len(context["feature_block_layout"]["block_names"]))

    # Cross-fitted training references never use the query fold outcomes in context.
    zero_cand = candidate_by_id(cfg, "TABICL_V2_PSEUDO_RMST730_COMPACT")
    zero_adapter = FakeAdapter()
    cross = compute_cross_fitted_training_references_for_fold(
        protocol=protocol, base_store=bases, candidate=zero_cand, seed=2027, fold=0,
        model_root=None, device="cpu", adapter_factory=lambda c: zero_adapter, skip_asset_verification=True,
    )
    assert cross["metadata"]["query_own_outcome_in_context"] is False
    assert cross["metadata"]["inner_fold_count"] == 3
    assert len(cross["predictions_by_id"]) == len(protocol.fold_objects[(2027, 0)].training_ids)
    assert all(np.isfinite(v) for v in cross["predictions_by_id"].values())
    assert len(zero_adapter.contexts) == 3


def test_stage_gates_authorization_and_posture_measurements(tmp_path: Path) -> None:
    cfg, sha = load_m8b_config(CONFIG_PATH)
    # Direct authorization enforcement for C/D.
    for phase in ("stage_c_validation", "stage_d_robustness"):
        with pytest.raises(ResearchProtocolError):
            enforce_phase_authorization(phase, config=cfg, environ={})
        auth_env = cfg["gpu_runtime"]["stage_gates"][phase]["authorization_env"]
        with pytest.raises(ResearchProtocolError):
            enforce_phase_authorization(phase, config=cfg, environ={auth_env: "1"})
        ok = enforce_phase_authorization(
            phase,
            config=cfg,
            environ={auth_env: "1", "M8B_AUTHORIZATION_REFERENCE": "OWNER-ARCHITECT-REVIEW-REF"},
        )
        assert ok["authorized"] is True and ok["requires_stage_b_review"] is True
    # Preflight gate rejects missing bundle / wrong model kind / wrong GPU evidence; accepts valid bundle.
    with pytest.raises(ResearchProtocolError):
        verify_preflight_execution_gate(config=cfg, config_sha=sha, preflight_bundle_path=None)
    gate_path, gate_checksum = _write_test_preflight_bundle(tmp_path, cfg, sha, model_kinds=("tabicl_zero_shot",))
    ok_gate = verify_preflight_execution_gate(
        config=cfg,
        config_sha=sha,
        preflight_bundle_path=gate_path,
        preflight_checksum_path=gate_checksum,
        phase="stage_b_screen",
        candidate_ids=["TABICL_V2_PSEUDO_RMST730_COMPACT"],
    )
    assert ok_gate["verified"] is True and ok_gate["applicable_model_kinds"] == ["tabicl_zero_shot"]
    with pytest.raises(ResearchProtocolError):
        verify_preflight_execution_gate(
            config=cfg,
            config_sha=sha,
            preflight_bundle_path=gate_path,
            preflight_checksum_path=gate_checksum,
            phase="stage_b_screen",
            candidate_ids=["MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT"],
        )
    # Tampered checksum rejected.
    with pytest.raises(ResearchProtocolError):
        verify_preflight_execution_gate(
            config=cfg,
            config_sha=sha,
            preflight_bundle_path=gate_path,
            preflight_checksum_path=gate_path.with_name("missing.sha256"),
            phase="stage_b_screen",
            candidate_ids=["TABICL_V2_PSEUDO_RMST730_COMPACT"],
        )
    # Incompatible bundle runtime profile / missing fresh diagnostics / missing GPU tensor proof rejected.
    import novartis_pfs.m8b.protocol as protocol_mod
    original_payload = verify_result_bundle_file(gate_path, checksum_path=gate_checksum)
    for mutator, match in (
        (lambda p: p["runtime_environment"].update({"runtime_profile_id": "old-profile"}), "incompatible runtime profile"),
        (lambda p: p["runtime_environment"].pop("fresh_process_import_diagnostics", None), "fresh-process import/version/CUDA diagnostics"),
        (lambda p: p["runtime_environment"].update({"fresh_process_import_diagnostics": {"status": "FAILED"}}), "fresh-process import/version/CUDA diagnostics"),
        (lambda p: p["runtime_environment"].pop("torch_cuda_tensor_execution", None), "actual CUDA GPU tensor execution"),
        (lambda p: p["runtime_environment"].pop("model_asset_resolution", None), "automatically verified symbolic-link model asset resolution"),
        (lambda p: p["runtime_environment"].update({"model_asset_resolution": {"status": "PASS", "all_verified": True, "symlink_only": True, "source_directory_modified": False, "blocked_model_assets_discovered_or_loaded": False, "file_count": 2, "files": []}}), "automatically verified symbolic-link model asset resolution"),
        (lambda p: p["runtime_environment"].update({"model_asset_resolution": {"status": "PASS", "all_verified": True, "symlink_only": True, "source_directory_modified": True, "blocked_model_assets_discovered_or_loaded": False, "file_count": 3, "files": p["runtime_environment"].get("model_asset_resolution", {}).get("files", [])}}), "automatically verified symbolic-link model asset resolution"),
    ):
        mutated_payload = json.loads(json.dumps(original_payload))
        mutator(mutated_payload)
        mutated_path = tmp_path / f"mutated_{match[:6].replace(' ', '_')}.json"
        out = write_result_bundle(mutated_payload, mutated_path)
        with pytest.raises(ResearchProtocolError, match=match):
            verify_preflight_execution_gate(
                config=cfg,
                config_sha=sha,
                preflight_bundle_path=mutated_path,
                preflight_checksum_path=out["checksum_path"],
                phase="stage_b_screen",
                candidate_ids=["TABICL_V2_PSEUDO_RMST730_COMPACT"],
            )
    # Fake preflight estimate derives measured-anchored estimates from preflight resources.
    def _fake_rec(kind: str, wall: float, mem_status: str) -> dict:
        res = {
            "wall_seconds": wall,
            "model_loading_seconds": None,
            "fit_seconds": None,
            "inference_seconds": None,
            "gpu_memory_measurement_status": mem_status,
        }
        if "POLLING" in mem_status:
            res["gpu_peak_device_used_delta_bytes"] = 1024
        else:
            res["gpu_peak_allocated_bytes"] = 2048
            res["gpu_peak_reserved_bytes"] = 4096
        return {
            "status": "PASS",
            "model_kind": kind,
            "checks": {"finite_predictions": True},
            "synthetic_only": True,
            "uses_real_patient_data": False,
            "cpu_gpu_training_parity": {"status": "NOT_EVALUATED_GPU_ONLY"},
            "resources": res,
        }

    fake_run = {
        "status": "PASS",
        "preflight_candidates": {
            "MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT": _fake_rec("mitra_finetune", 3.0, "MEASURED_DEVICE_GLOBAL_POLLING"),
            "TABICL_V2_PSEUDO_RMST730_COMPACT": _fake_rec("tabicl_zero_shot", 1.0, "MEASURED_IN_PROCESS"),
            "TABICL_V2_FINETUNE_RMST730_COMPACT": _fake_rec("tabicl_finetune", 1.5, "MEASURED_IN_PROCESS"),
            "NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER": _fake_rec("native_discrete_time", 0.5, "MEASURED_IN_PROCESS"),
        },
    }
    est = estimate_campaign_resources_from_preflight(fake_run, cfg)
    assert est["status"].startswith("ESTIMATE_FROM_MEASURED_PREFLIGHT")
    assert "stage_b_screen" in est["phase_estimates"]
    assert est["phase_estimates"]["stage_b_screen"]["measured_anchor_wall_seconds"] is not None
    assert est["phase_estimates"]["stage_b_screen"]["candidate_count"] == 14
    assert "mitra_zero_shot" not in est["measured_by_model_kind"]
    assert est["candidate_level_estimates_preferred"] is True
    assert est["scaling_assumptions"]["context_scale_ratio"] > 1.0
    # Missing model kinds make estimate explicitly incomplete, not silently substituted.
    est_missing = estimate_campaign_resources_from_preflight({"status": "PASS", "preflight_candidates": {}}, cfg)
    assert est_missing["phase_estimates"]["stage_b_screen"]["measured_anchor_wall_seconds"] is None
    assert est_missing["phase_estimates"]["stage_b_screen"]["missing_preflight_model_kinds"]


def test_analysis_helpers_and_local_k03_reference_if_available(tmp_path: Path) -> None:
    folds = [(2027, f) for f in range(5)] + [(2028, f) for f in range(5)] + [(2029, f) for f in range(5)]
    scores = {key: 0.6 + 0.01 * (i % 5) for i, key in enumerate(folds)}
    summary = aggregate_repeat_means(scores, folds)
    assert summary["fold_count"] == 15 and summary["repeat_count"] == 3
    manual = np.mean([np.mean([scores[k] for k in folds if k[0] == seed]) for seed in (2027, 2028, 2029)])
    assert summary["primary_mean_outer_fold_c_index"] == pytest.approx(manual)
    with pytest.raises(Exception):
        aggregate_repeat_means({folds[0]: 0.5}, folds)
    a = {(i, j): np.array([0.1, 0.2, 0.3, 0.4]) + i + j for i in range(3) for j in range(5)}
    b = {(i, j): np.array([0.1, 0.2, 0.3, 0.4]) + i + j for i in range(3) for j in range(5)}
    comp = fold_spearman_complementarity(a, b)
    assert comp["fold_count"] == 15 and comp["mean_spearman_rho"] == pytest.approx(1.0)
    b_rev = {k: -v for k, v in b.items()}
    assert fold_spearman_complementarity(a, b_rev)["mean_spearman_rho"] == pytest.approx(-1.0)
    diag = subgroup_fold_c_index([2.0, 1.0, 0.0], [110.0, 120.0, 130.0], [1, 1, 1], [True, True, False])
    assert diag["status"] == "computed" and diag["c_index"] == pytest.approx(1.0)
    assert subgroup_fold_c_index([2.0, 1.0], [110.0, 120.0], [1, 1], [False, False])["status"] == "no_subgroup_patients_in_fold"

    # Accepted local K03 reconstruction/complementarity if ignored artifacts are available.
    if (REPO_ROOT / "artifacts" / "m7" / "m7-33d263d3d59c027d").is_dir() and (DATA_ROOT / "train.csv").is_file():
        from novartis_pfs.m8b.local_analysis import (
            foldwise_complementarity_against_k03,
            load_accepted_k03_reference,
        )

        ref = load_accepted_k03_reference(REPO_ROOT)
        assert len(ref) == 15
        candidate = {k: v["ensemble_predictions"] for k, v in ref.items()}
        comp = foldwise_complementarity_against_k03(candidate, ref, candidate_id="K03_ENS_K02_XGBCOX_RANK")
        assert comp["k03_ensemble_mean_spearman"] == pytest.approx(1.0)
        assert set(comp["references"]) == {
            "k03_ensemble", "component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer",
        }
        from novartis_pfs.m8b.local_analysis import paired_bootstrap_vs_k03

        boot = paired_bootstrap_vs_k03(
            candidate_id="K03_ENS_K02_XGBCOX_RANK",
            candidate_predictions_by_fold=candidate,
            k03_reference=ref,
            repo_root=REPO_ROOT,
            n_resamples=20,
            seed=3201,
        )
        assert boot["aggregate_only"] is True and boot["patient_level_predictions_included"] is False
        assert boot["candidate_primary_mean_outer_fold_c_index"] == pytest.approx(0.6499275292421289, abs=1e-12)
        assert boot["paired_bootstrap"]["valid_replicates"] == 20


def test_m8b1d_candidate_level_preflight_gate_partial_skip_and_parity_requirement(tmp_path: Path) -> None:
    cfg, sha = load_m8b_config(CONFIG_PATH)
    tab_cid = next(c["candidate_id"] for c in cfg["candidates"] if c["model_kind"] == "tabicl_zero_shot")
    mitra_cid = next(c["candidate_id"] for c in cfg["candidates"] if c["model_kind"] == "mitra_finetune")
    gate_path, gate_checksum = _write_test_preflight_bundle(
        tmp_path,
        cfg,
        sha,
        model_kinds=("tabicl_zero_shot", "mitra_finetune"),
        status_by_candidate={mitra_cid: "FAILED"},
    )
    gate = verify_preflight_execution_gate(
        config=cfg,
        config_sha=sha,
        preflight_bundle_path=gate_path,
        preflight_checksum_path=gate_checksum,
        phase="stage_b_screen",
    )
    assert gate["verified"] is True
    assert tab_cid in gate["eligible_candidate_ids"]
    assert mitra_cid in gate["skipped_unverified_candidate_ids"]
    assert gate["partial_candidate_eligibility"] is True
    assert gate["candidate_level_preflight_required"] is True
    assert gate["candidate_eligibility"][mitra_cid]["eligible"] is False
    assert gate["candidate_eligibility"][mitra_cid]["reason"] == "candidate_preflight_status_FAILED"
    # Explicitly requesting a failed/unverified candidate is rejected loudly.
    with pytest.raises(ResearchProtocolError, match="never admitted"):
        verify_preflight_execution_gate(
            config=cfg,
            config_sha=sha,
            preflight_bundle_path=gate_path,
            preflight_checksum_path=gate_checksum,
            phase="stage_b_screen",
            candidate_ids=[mitra_cid],
        )
    explicit = verify_preflight_execution_gate(
        config=cfg,
        config_sha=sha,
        preflight_bundle_path=gate_path,
        preflight_checksum_path=gate_checksum,
        phase="stage_b_screen",
        candidate_ids=[tab_cid],
    )
    assert explicit["eligible_candidate_ids"] == [tab_cid]
    assert explicit["partial_candidate_eligibility"] is False

    # Passing record without explicit NOT_EVALUATED_GPU_ONLY training parity is invalid at export/import.
    from novartis_pfs.m8b.results import ResultBundleError, payload_digest
    payload = verify_result_bundle_file(gate_path, checksum_path=gate_checksum)
    mutated = json.loads(json.dumps(payload))
    mutated["candidates"][tab_cid]["cpu_gpu_training_parity"]["status"] = "PASS"
    mutated["candidates"][tab_cid]["cpu_gpu_parity"]["status"] = "PASS"
    with pytest.raises(ResultBundleError, match="NOT_EVALUATED_GPU_ONLY"):
        write_result_bundle(mutated, tmp_path / "should_not_write.json")
    # Even a manually written unvalidated envelope is rejected by the gate's checksum/schema verification.
    import hashlib
    mut_path = tmp_path / "missing_gpu_only_parity.json"
    envelope = {
        "schema_version": "m8b-research-result-bundle-v1",
        "payload_sha256": payload_digest(mutated),
        "payload": mutated,
        "envelope_metadata": {},
    }
    raw = (json.dumps(envelope, indent=2, sort_keys=True) + "\n").encode("utf-8")
    mut_path.write_bytes(raw)
    mut_sha = hashlib.sha256(raw).hexdigest()
    mut_checksum = mut_path.with_name(mut_path.name + ".sha256")
    mut_checksum.write_text(f"{mut_sha}  {mut_path.name}\n", encoding="utf-8")
    with pytest.raises(ResearchProtocolError, match="verification failed"):
        verify_preflight_execution_gate(
            config=cfg,
            config_sha=sha,
            preflight_bundle_path=mut_path,
            preflight_checksum_path=mut_checksum,
            phase="stage_b_screen",
            candidate_ids=[tab_cid],
        )

    # Stage B default selection executes only the eligible candidate and records failed one as SKIPPED.
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    inputs = _protocol_inputs()
    adapter = FakeAdapter()
    ckpt_root = tmp_path / "partial_ckpt"
    result = run_research_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
        checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=None,
        adapter_factory=lambda c: adapter, skip_asset_verification=True,
        preflight_bundle_path=gate_path, preflight_checksum_path=gate_checksum, **inputs,
    )
    assert result["phase_status"] == "PARTIAL"
    assert result["phase_status_reason"] == "all_eligible_candidates_complete_unverified_candidates_skipped"
    assert result["candidates"][tab_cid]["status"] == "PASS"
    assert result["candidates"][mitra_cid]["status"] == "SKIPPED"
    assert result["candidates"][mitra_cid]["preflight_ineligibility_reason"] == "candidate_preflight_status_FAILED"
    assert len(adapter.contexts) == 5
    assert set(result["preflight_skipped_candidate_ids"]) >= {mitra_cid}
    assert all(k not in result["candidates"][mitra_cid] for k in ("aggregate_metrics",))
    payload2 = build_result_bundle_payload(
        result, config=cfg, config_sha256=sha,
        code_provenance={
            "notebook_name": "m8b_gpu_foundation_screening.ipynb",
            "notebook_sha256": "verified_by_committed_provenance_report",
            "writer_version": "m8b-result-bundle-writer-v1",
            "starting_checkpoint": cfg["starting_checkpoint"],
            "library_versions": {"numpy": "2.5.5"},
        },
        runtime_environment={"python_version": "3.13.7"},
    )
    validate_public_payload(payload2)


def test_m8b1d_stage_b_first_fold_persisted_and_runtime_feasibility_before_failure(tmp_path: Path) -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg, sha = load_m8b_config(CONFIG_PATH)
    inputs = _protocol_inputs()
    tab_cid = next(c["candidate_id"] for c in cfg["candidates"] if c["model_kind"] == "tabicl_zero_shot")
    preflight_path, preflight_checksum = _write_test_preflight_bundle(tmp_path, cfg, sha, model_kinds=("tabicl_zero_shot",))

    class FailOnSecondFoldAdapter(FakeAdapter):
        def predict_cases(self, context: dict) -> dict:
            if len(self.contexts) == 1:
                raise RuntimeError("synthetic failure on second frozen fold")
            return super().predict_cases(context)

    adapter = FailOnSecondFoldAdapter()
    ckpt_root = tmp_path / "first_fold_ckpt"
    result = run_research_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=sha, phase="stage_b_screen",
        checkpoint_root=ckpt_root, model_root=None, device="cpu", candidate_ids=[tab_cid],
        adapter_factory=lambda c: adapter, skip_asset_verification=True,
        preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum, **inputs,
    )
    rec = result["candidates"][tab_cid]
    assert rec["status"] == "FAILED"
    assert rec["fold_count_completed"] == 1
    assert rec["first_fold_result_persisted_before_remaining_folds"] is True
    assert rec["first_fold_first_persistence_policy"] is True
    assert rec["first_fold_runtime_feasibility"]["assessed_after_first_fold_result_and_resources_persisted"] is True
    assert rec["first_fold_runtime_feasibility"]["continue_remaining_folds_until_actual_budget_exhausted"] is True
    assert rec["first_fold_runtime_feasibility"]["first_fold_wall_seconds"] == pytest.approx(0.01)
    assert rec["first_fold_runtime_feasibility"]["projected_total_five_fold_wall_seconds"] == pytest.approx(0.05)
    assert len(adapter.contexts) == 1  # second fold attempted through base call (raises before appending context? see below)
    ckpt_file = ckpt_root / "checkpoints" / "clean" / tab_cid / "fold_2027_0.json"
    assert ckpt_file.is_file()
    progress_file = ckpt_root / "progress" / "stage_b_screen" / f"{tab_cid}.json"
    assert progress_file.is_file()
    progress = json.loads(progress_file.read_text(encoding="utf-8"))
    assert progress["completed_fold_count"] == 1
    assert progress["first_fold_result_and_resources_persisted_immediately"] is True
    assert progress["first_fold_runtime_feasibility"]["status"].startswith(("FEASIBLE", "PROJECTED"))
    assert result["resume_status"]["first_fold_first_persistence_enabled"] is True
    assert result["resume_status"]["first_fold_result_and_resources_persisted_immediately"] is True


def _loader_cell_source(notebook_path: Path) -> str:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    found = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code" and "EXTERNAL_RESEARCH_INPUTS_VERIFIED" in "".join(cell["source"])
    ]
    assert len(found) == 1
    return found[0]


def _compile_loader_for_test(notebook_path: Path):
    source = _loader_cell_source(notebook_path)
    body = source.replace("from __future__ import annotations\n", "", 1)
    wrapped = (
        "from __future__ import annotations\n"
        "from pathlib import Path\n"
        "import hashlib\n"
        "import json\n"
        "import os\n"
        + body
    )
    return compile(wrapped, f"<{notebook_path.name}:loader>", "exec")


def test_m8b1d2_external_metadata_dataset_bytes_errors_and_verified_config_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg, config_sha = load_m8b_config(CONFIG_PATH)
    assert config_sha == "b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8"
    assert verify_research_input_dataset(REPO_ROOT)["status"] == "PASS"
    manifest = _load("m8b_research_input_dataset_manifest.json")
    expected_paths = list(RESEARCH_INPUT_RELATIVE_PATHS)
    assert len(expected_paths) == 6
    assert manifest["files"] == build_research_input_manifest(REPO_ROOT)["files"]
    actual_prep_files = sorted(p.relative_to(RESEARCH_INPUT_PREP).as_posix() for p in RESEARCH_INPUT_PREP.rglob("*") if p.is_file())
    assert actual_prep_files == sorted(expected_paths)
    for rel, item in zip(expected_paths, manifest["files"]):
        assert item["relative_path"] == rel
        src = REPO_ROOT / rel
        dst = RESEARCH_INPUT_PREP / rel
        assert dst.read_bytes() == src.read_bytes()
        assert item["size_bytes"] == src.stat().st_size == dst.stat().st_size
        assert item["sha256"] == _sha(src) == _sha(dst)
        assert item["contains_raw_patient_data"] is False
        assert item["contains_patient_identifiers"] is False
        assert item["contains_model_weights"] is False
        assert item["contains_python_source"] is False
        assert not rel.endswith((".py", ".safetensors", ".ckpt", ".csv.gz"))
    assert (RESEARCH_INPUT_PREP / "configs" / "m8b_gpu_research.json").read_bytes() == CONFIG_PATH.read_bytes()

    copy_root = tmp_path / "m8b-research-inputs"
    shutil.copytree(RESEARCH_INPUT_PREP, copy_root)
    monkeypatch.setenv(RESEARCH_INPUT_ROOT_OVERRIDE_ENV, str(copy_root))
    expected_texts = {
        "configs/m8b_gpu_research.json": (CONFIG_PATH).read_text(encoding="utf-8"),
        "reports/m8b_kaggle_input_manifest.json": (REPORTS / "m8b_kaggle_input_manifest.json").read_text(encoding="utf-8"),
        "configs/m3_validation.json": (REPO_ROOT / "configs" / "m3_validation.json").read_text(encoding="utf-8"),
        "reports/m8b_locked_m3_validation_reference.json": (REPORTS / "m8b_locked_m3_validation_reference.json").read_text(encoding="utf-8"),
        "reports/m3_robustness_protocol.json": (REPORTS / "m3_robustness_protocol.json").read_text(encoding="utf-8"),
        "reports/m2_feature_audit.csv": (REPORTS / "m2_feature_audit.csv").read_text(encoding="utf-8"),
    }
    for nb in (PREFLIGHT_NB, SCREENING_NB, STAGE_C_NB, STAGE_D_NB):
        ns: dict[str, object] = {}
        exec(_compile_loader_for_test(nb), ns)
        assert ns["CONFIG_FILE_SHA256"] == config_sha
        assert ns["CONFIG_RAW_TEXT"] == expected_texts["configs/m8b_gpu_research.json"]
        assert str(ns["RESEARCH_INPUT_ROOT"]) == str(copy_root)
        assert ns["_M8B_RESEARCH_INPUT_VERIFIED"]["configs/m8b_gpu_research.json"]["sha256"] == config_sha
        assert ns["M3_CONFIG_RAW_TEXT"] == expected_texts["configs/m3_validation.json"]
        assert ns["ROBUSTNESS_PROTOCOL_RAW_TEXT"] == expected_texts["reports/m3_robustness_protocol.json"]
        assert ns["M2_FEATURE_AUDIT_CSV_TEXT"] == expected_texts["reports/m2_feature_audit.csv"]

    # Missing metadata fails loudly.
    protocol_rel = "reports/m3_robustness_protocol.json"
    protocol_copy = copy_root / protocol_rel
    original_protocol_bytes = protocol_copy.read_bytes()
    protocol_copy.unlink()
    with pytest.raises(RuntimeError, match="Missing required M8B research input file"):
        exec(_compile_loader_for_test(SCREENING_NB), {})
    protocol_copy.write_bytes(original_protocol_bytes)
    # Wrong size fails loudly.
    protocol_copy.write_bytes(original_protocol_bytes[:-1])
    with pytest.raises(RuntimeError, match="size mismatch"):
        exec(_compile_loader_for_test(SCREENING_NB), {})
    protocol_copy.write_bytes(original_protocol_bytes)
    # Same-size corrupted content fails loudly on pinned SHA-256.
    corrupted = bytearray(original_protocol_bytes)
    corrupted[len(corrupted) // 2] ^= 0x01
    protocol_copy.write_bytes(bytes(corrupted))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        exec(_compile_loader_for_test(SCREENING_NB), {})
    protocol_copy.write_bytes(original_protocol_bytes)
    # Missing root directory fails loudly.
    monkeypatch.setenv(RESEARCH_INPUT_ROOT_OVERRIDE_ENV, str(tmp_path / "absent-dataset"))
    with pytest.raises(RuntimeError, match="research input dataset directory not found"):
        exec(_compile_loader_for_test(SCREENING_NB), {})


def test_m8b1d2_size_limit_enforcement_and_baseline_reductions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import novartis_pfs.m8b.notebook as notebook_module

    baseline = {
        PREFLIGHT_NB: 589758,
        SCREENING_NB: 1501552,
    }
    expected_counts = {
        "preflight": 176,
        "screening": 364,
        "stage_c_validation": 360,
        "stage_d_robustness": 377,
    }
    for nb, prov_path in (
        (PREFLIGHT_NB, PREFLIGHT_PROV),
        (SCREENING_NB, SCREENING_PROV),
        (STAGE_C_NB, STAGE_C_PROV),
        (STAGE_D_NB, STAGE_D_PROV),
    ):
        prov = json.loads(prov_path.read_text(encoding="utf-8"))
        actual = nb.stat().st_size
        assert actual <= MAX_RESEARCH_NOTEBOOK_SIZE_BYTES == 900000
        assert prov["notebook_size_bytes"] == prov["serialized_size_bytes"] == actual
        assert prov["max_serialized_size_bytes"] == 900000
        assert prov["size_limit_enforced"] is True and prov["within_size_limit"] is True
        assert prov["code_source_size_bytes"] > 0
        assert prov["markdown_source_size_bytes"] > 0
        assert prov["total_source_size_bytes"] == prov["code_source_size_bytes"] + prov["markdown_source_size_bytes"]
        assert prov["serialized_size_bytes"] > prov["total_source_size_bytes"]
        assert prov["notebook_json_envelope_bytes"] == actual - prov["total_source_size_bytes"]
        if nb in baseline:
            assert actual < baseline[nb]
        if nb == SCREENING_NB:
            assert baseline[nb] > 1_000_000 and actual <= MAX_RESEARCH_NOTEBOOK_SIZE_BYTES
        assert prov["source_provenance"]["source_definition_count"] == expected_counts[prov["notebook_kind"]]
        policy = verify_research_notebook_policy(nb)
        assert policy["serialized_size_bytes"] == actual
        assert policy["code_source_size_bytes"] == prov["code_source_size_bytes"]
        assert policy["markdown_source_size_bytes"] == prov["markdown_source_size_bytes"]

    # Generator must reject oversized outputs before writing either notebook or provenance.
    monkeypatch.setattr(notebook_module, "MAX_RESEARCH_NOTEBOOK_SIZE_BYTES", 50000)
    out_nb = tmp_path / "oversized.ipynb"
    out_prov = tmp_path / "oversized_prov.json"
    with pytest.raises(RuntimeError, match="exceeds maximum allowed 50000 bytes"):
        build_gpu_preflight_notebook(repo_root=REPO_ROOT, notebook_path=out_nb, provenance_path=out_prov)
    assert not out_nb.exists() and not out_prov.exists()


def test_m8b1d2_preserved_preflight_bundle_compatibility_and_config_sha(tmp_path: Path) -> None:
    cfg, config_sha = load_m8b_config(CONFIG_PATH)
    assert config_sha == "b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8"
    assert _sha(CONFIG_PATH) == config_sha
    assert cfg["gpu_runtime"]["stage_gates"]["stage_b_screen"]["requires_successful_applicable_gpu_preflight"] is True
    gate_path, gate_checksum = _write_test_preflight_bundle(tmp_path, cfg, config_sha, model_kinds=("tabicl_zero_shot",))
    gate = verify_preflight_execution_gate(
        config=cfg,
        config_sha=config_sha,
        preflight_bundle_path=gate_path,
        preflight_checksum_path=gate_checksum,
        phase="stage_b_screen",
    )
    assert gate["verified"] is True and gate["eligible_candidate_ids"]
    # Simulate the already accepted legacy preflight bundle's legacy code_provenance
    # fields; unchanged checksum-verified gate accepts the same config/split/runtime evidence.
    legacy_payload = verify_result_bundle_file(gate_path, checksum_path=gate_checksum)
    legacy_payload["code_provenance"] = {
        **dict(legacy_payload["code_provenance"]),
        "notebook_name": "m8b_gpu_preflight.ipynb",
        "embedded_config_sha256": config_sha,
    }
    legacy_path = tmp_path / "legacy_preflight_results.json"
    legacy_out = write_result_bundle(legacy_payload, legacy_path)
    legacy_checksum = Path(legacy_out["checksum_path"])
    legacy_gate = verify_preflight_execution_gate(
        config=cfg,
        config_sha=config_sha,
        preflight_bundle_path=legacy_path,
        preflight_checksum_path=legacy_checksum,
        phase="stage_b_screen",
    )
    assert legacy_gate["verified"] is True
    assert legacy_gate["eligible_candidate_ids"] == gate["eligible_candidate_ids"]
    assert legacy_gate["preflight_bundle_file_sha256"] == legacy_out["bundle_file_sha256"]
    # Publication metadata changes and notebook size limit do not modify the config identity.
    assert _sha(CONFIG_PATH) == "b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8"
    assert _sha(REPORTS / "M8B_1a_scientific_integrity.md") == "882cd988b62aebf3b1041a9bb898b28725c154270522126c31f82d3552b93c08"
    assert _sha(REPORTS / "M8B_1b_kaggle_native_runtime_alignment.md") == "7ff63c94decdd9fe237b0028161db8f4b2d2219597cc3547e363eaf85f4deef5"
    assert _sha(REPORTS / "M8B_1c_model_asset_resolution.md") == "099b99394258c4ceef97b22a94d49796caabe7101ee40b8cc8802f3cc0e566a5"
    assert _sha(REPO_ROOT / "notebooks" / "k03_three_family_ensemble.ipynb") == "94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421"


def test_m8b1d2_stage_specific_runners_gates_and_stage_b_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import novartis_pfs.m8b.protocol as protocol_module

    cfg, config_sha = load_m8b_config(CONFIG_PATH)
    inputs = _protocol_inputs()
    for env_key in ("M8B_STAGE_C_AUTHORIZED", "M8B_STAGE_D_AUTHORIZED", "M8B_AUTHORIZATION_REFERENCE"):
        monkeypatch.delenv(env_key, raising=False)
    for runner in (run_stage_c_validation_phase, run_stage_d_robustness_phase):
        with pytest.raises(ResearchProtocolError, match="requires explicit Architect/Owner authorization"):
            runner(
                data_root=tmp_path, config=cfg, config_sha=config_sha,
                checkpoint_root=tmp_path / "ckpt", model_root=None, device="cpu",
                **inputs,
            )
    with pytest.raises(ResearchProtocolError, match="Stage B requires a successful applicable Stage A GPU preflight bundle"):
        run_stage_b_screening_phase(
            data_root=tmp_path, config=cfg, config_sha=config_sha,
            checkpoint_root=tmp_path / "ckpt", model_root=None, device="cpu",
            preflight_bundle_path=None, preflight_checksum_path=None,
            **inputs,
        )

    # Unit-test stage C/D gate acceptance and payload shape without running scientific fits.
    fake_resume = {
        "resume_status": {"phase": "test", "fold_order": [], "budget_stop": False},
        "aggregate": {"stage": "X"},
    }
    with monkeypatch.context() as mp:
        mp.setattr(protocol_module, "_run_stage_bc", lambda **kwargs: ({}, {}, dict(fake_resume)))
        mp.setattr(protocol_module, "_run_stage_d", lambda **kwargs: ({}, {}, dict(fake_resume)))
        mp.setattr(protocol_module, "load_frozen_research_protocol", lambda **kwargs: object())
        mp.setattr(protocol_module, "load_training_only_feature_bases", lambda protocol, data_root: {})
        mp.setattr(protocol_module, "_verify_candidate_checkpoints", lambda *a, **k: {})
        for runner, phase in ((run_stage_c_validation_phase, "stage_c_validation"), (run_stage_d_robustness_phase, "stage_d_robustness")):
            auth_env = cfg["gpu_runtime"]["stage_gates"][phase]["authorization_env"]
            mp.setenv("M8B_AUTHORIZATION_REFERENCE", "TEST-APPROVAL-REF")
            mp.setenv(auth_env, "1")
            result = runner(
                data_root=tmp_path, config=cfg, config_sha=config_sha,
                checkpoint_root=tmp_path / "ckpt_unit", model_root=None, device="cpu",
                candidate_ids=None,
                **inputs,
            )
            assert result["campaign_phase"] == phase
            assert result["preflight_gate"] is None
            assert result["phase_authorization"]["authorized"] is True
            assert result["phase_authorization"]["authorization_reference"] == "TEST-APPROVAL-REF"
            assert result["phase_status"] == "PASS"
            mp.delenv(auth_env, raising=False)

    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    # Dedicated Stage B runner behaves identically to the accepted gate path on a CPU fake adapter.
    cid = "TABICL_V2_PSEUDO_RMST730_COMPACT"
    preflight_path, preflight_checksum = _write_test_preflight_bundle(tmp_path, cfg, config_sha, model_kinds=("tabicl_zero_shot",))
    adapter = FakeAdapter()
    result = run_stage_b_screening_phase(
        data_root=DATA_ROOT, config=cfg, config_sha=config_sha,
        checkpoint_root=tmp_path / "stage_b_ckpt", model_root=None, device="cpu",
        candidate_ids=[cid], adapter_factory=lambda c: adapter,
        skip_asset_verification=True,
        preflight_bundle_path=preflight_path, preflight_checksum_path=preflight_checksum,
        **inputs,
    )
    assert result["campaign_phase"] == "stage_b_screen"
    assert result["phase_status"] == "PASS"
    assert result["phase_authorization"] is None
    assert result["preflight_gate"]["verified"] is True
    assert result["candidates"][cid]["status"] == "PASS"
    assert len(result["candidates"][cid]["folds"]) == 5
    assert len(adapter.contexts) == 5
    payload = build_result_bundle_payload(
        result, config=cfg, config_sha256=config_sha,
        code_provenance={
            "notebook_name": "m8b_gpu_foundation_screening.ipynb",
            "notebook_sha256": "verified_by_committed_provenance_report",
            "writer_version": "m8b-result-bundle-writer-v1",
            "starting_checkpoint": cfg["starting_checkpoint"],
            "library_versions": {"numpy": "2.5.5"},
        },
        runtime_environment={"python_version": "3.13.7"},
    )
    validate_public_payload(payload)
