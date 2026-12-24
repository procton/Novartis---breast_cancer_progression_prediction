from __future__ import annotations

import ast
import csv
import hashlib
import json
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
    NOTEBOOK_SCHEMA,
    SCREENING_SECTIONS,
    PREFLIGHT_SECTIONS,
    build_gpu_preflight_notebook,
    build_gpu_screening_notebook,
    verify_research_notebook_policy,
    verify_research_notebook_provenance,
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
    verify_preflight_execution_gate,
)
from novartis_pfs.m8b.results import build_result_bundle_payload, validate_public_payload, verify_result_bundle_file, write_result_bundle
from novartis_pfs.m8b.targets import add_one_validation_pseudo_targets, build_candidate_pseudo_targets

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m8b_gpu_research.json"
PREFLIGHT_NB = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_preflight.ipynb"
SCREENING_NB = REPO_ROOT / "notebooks" / "research" / "m8b_gpu_foundation_screening.ipynb"
PREFLIGHT_PROV = REPORTS / "m8b_gpu_preflight_notebook_provenance.json"
SCREENING_PROV = REPORTS / "m8b_gpu_foundation_screening_notebook_provenance.json"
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
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb", "k02_xgb_aft_ecog.ipynb", "k03_three_family_ensemble.ipynb",
    ]
    for nb, prov, sections in (
        (PREFLIGHT_NB, PREFLIGHT_PROV, PREFLIGHT_SECTIONS),
        (SCREENING_NB, SCREENING_PROV, SCREENING_SECTIONS),
    ):
        policy = verify_research_notebook_policy(nb)
        assert policy["policy_scan"]["no_prohibited_source_mechanisms"] is True
        assert policy["policy_scan"]["all_code_cells_compile"] is True
        assert policy["policy_scan"]["all_section_headings_present"] is True
        assert policy["policy_scan"]["forbidden_import_nodes"] == []
        assert policy["policy_scan"]["forbidden_dynamic_call_nodes"] == []
        assert policy["policy_scan"]["local_project_import_nodes"] == []
        assert policy["policy_scan"]["stored_outputs_present"] is False
        verified = verify_research_notebook_provenance(nb, prov)
        assert verified["status"] == "PASS"
        assert verified["local_only_no_kaggle_execution_claim"] is True
        provenance = json.loads(prov.read_text(encoding="utf-8"))
        assert provenance["schema_version"] == NOTEBOOK_SCHEMA
        assert provenance["generator_version"] == GENERATOR_VERSION
        assert provenance["notebook_has_outputs"] is False and provenance["execution_counts_present"] is False
        assert provenance["embedded_data_policy"]["patient_identifiers_embedded"] is False
        assert provenance["source_payload_policy"]["runtime_package_install_commands_present"] is False
        assert provenance["source_payload_policy"]["automatic_model_downloads_present"] is False
        assert provenance["source_payload_policy"]["leaderboard_output_present"] is False
        assert provenance["runtime_dependency_manifest"]["gpu_required"] is True
        assert provenance["execution_defaults"]["test_data_access_prohibited"] is True
        notebook = json.loads(nb.read_text(encoding="utf-8"))
        all_code = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        assert "submission.csv" not in nb.read_text(encoding="utf-8").lower()
        assert "import tabpfn" not in all_code and "import tabfm" not in all_code and "import tabdpt" not in all_code
        assert "allow_auto_download=True" not in all_code.replace(" ", "")
        assert "import torch" in all_code and "import tabicl" in all_code and "import mitra_finetune" in all_code
        assert "import autogluon" in all_code and "import lifelines" in all_code and "import tabarena" in all_code
        assert "verify_torch_cuda_tensor_execution" in all_code
        assert "run_fresh_process_import_diagnostics" in all_code
        assert "import subprocess" in all_code
        assert "shell=True" not in all_code.replace(" ", "") and "os.system(" not in all_code.replace(" ", "")
        assert "pip install" not in all_code.lower()
        assert "numpy==2.1.3" in nb.read_text(encoding="utf-8")
        assert "torch==2.11.0+cu130" in nb.read_text(encoding="utf-8")
        assert "mitra-finetune==0.3.0" in nb.read_text(encoding="utf-8")
        assert "/kaggle/input/datasets/procton/m8b-approved-models" in nb.read_text(encoding="utf-8")
        assert "/kaggle/working/m8b-approved-models" in nb.read_text(encoding="utf-8")
        assert "prepare_model_asset_workspace" in all_code
        assert "NOT_EVALUATED_GPU_ONLY" in all_code
        assert "M8B.1d" in nb.read_text(encoding="utf-8")
        if nb == PREFLIGHT_NB:
            assert "m8b_preflight_candidates" in all_code
            assert "candidate_evidence_persisted_immediately" in all_code
            assert "run_preflight_suite(" in all_code and "state_dir=_PREFLIGHT_STATE_DIR" in all_code
        else:
            assert "first_fold_runtime_feasibility" in all_code
            assert "preflight_skipped_candidate_ids" in all_code
            assert "stage_b_requires_candidate_level_verified_preflight" in all_code
        assert "resolve_model_source_root" in all_code and "resolve_model_workspace_root" in all_code
        assert "M8B_MODEL_SOURCE_ROOT" in all_code and "M8B_MODEL_WORKSPACE_ROOT" in all_code
        assert "os.environ[\"M8B_MODEL_ROOT\"]" in all_code
        assert "MODEL_ROOT = Path(os.environ[\"M8B_MODEL_ROOT\"])" in all_code
        assert "No manual symlinks" in nb.read_text(encoding="utf-8") or "No manual path editing or symlink creation is required" in nb.read_text(encoding="utf-8")
        # Asset resolution must execute before model inference/preflight execution.
        cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        prep_idx = next(i for i, c in enumerate(cells) if "prepare_model_asset_workspace(" in "".join(c["source"]))
        execute_marker = "run_preflight_suite(" if nb == PREFLIGHT_NB else "run_research_phase("
        execute_idx = next(i for i, c in enumerate(cells) if execute_marker in "".join(c["source"]) and "def " not in "".join(c["source"]).split(execute_marker)[0][-40:])
        assert prep_idx < execute_idx
        provenance = json.loads(prov.read_text(encoding="utf-8"))
        assert provenance["runtime_dependency_manifest"]["model_asset_resolution_policy"]["symlink_only"] is True
        assert provenance["execution_defaults"]["default_model_source_root"] == "/kaggle/input/datasets/procton/m8b-approved-models"
        assert provenance["execution_defaults"]["default_model_root"] == "/kaggle/working/m8b-approved-models"
        assert provenance["execution_defaults"]["model_source_root_override_env"] == "M8B_MODEL_SOURCE_ROOT"
        assert provenance["execution_defaults"]["model_workspace_root_override_env"] == "M8B_MODEL_WORKSPACE_ROOT"
        assert f"## 1. {sections[0][2]}" in nb.read_text(encoding="utf-8")
        assert "novartisbreastcancer" not in nb.read_text(encoding="utf-8")
        assert "/kaggle/input/competitions/novartis-breastcancer" in nb.read_text(encoding="utf-8")

    # Deterministic regeneration of both notebooks (byte-exact) into temporary paths.
    tmp1 = tmp_path / "one"
    tmp2 = tmp_path / "two"
    for root_out in (tmp1, tmp2):
        root_out.mkdir(parents=True, exist_ok=True)
    p1 = build_gpu_preflight_notebook(
        repo_root=REPO_ROOT,
        notebook_path=tmp1 / "preflight.ipynb",
        provenance_path=tmp1 / "preflight_prov.json",
    )
    p2 = build_gpu_preflight_notebook(
        repo_root=REPO_ROOT,
        notebook_path=tmp2 / "preflight.ipynb",
        provenance_path=tmp2 / "preflight_prov.json",
    )
    assert (tmp1 / "preflight.ipynb").read_bytes() == PREFLIGHT_NB.read_bytes() == (tmp2 / "preflight.ipynb").read_bytes()
    s1 = build_gpu_screening_notebook(
        repo_root=REPO_ROOT,
        notebook_path=tmp1 / "screening.ipynb",
        provenance_path=tmp1 / "screening_prov.json",
    )
    s2 = build_gpu_screening_notebook(
        repo_root=REPO_ROOT,
        notebook_path=tmp2 / "screening.ipynb",
        provenance_path=tmp2 / "screening_prov.json",
    )
    assert (tmp1 / "screening.ipynb").read_bytes() == SCREENING_NB.read_bytes() == (tmp2 / "screening.ipynb").read_bytes()
    assert p1["notebook_sha256"] == p2["notebook_sha256"] == _sha(PREFLIGHT_NB)
    assert s1["notebook_sha256"] == s2["notebook_sha256"] == _sha(SCREENING_NB)
    assert verify_research_notebook_provenance(tmp1 / "preflight.ipynb", tmp1 / "preflight_prov.json")["status"] == "PASS"
    assert verify_research_notebook_provenance(tmp1 / "screening.ipynb", tmp1 / "screening_prov.json")["status"] == "PASS"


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
    ):
        assert token in accelerated, token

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
        PREFLIGHT_NB, SCREENING_NB, PREFLIGHT_PROV, SCREENING_PROV,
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
