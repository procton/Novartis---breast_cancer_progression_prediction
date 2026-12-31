from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.deployment.k05_notebook import build_k05_notebook
from novartis_pfs.m25.release_inventory import (
    HISTORICAL_ROOT_NOTEBOOKS,
    K05_ACCEPTED_STATUS,
    K05_EXPECTED_CONFIG_SHA256,
    K05_EXPECTED_NOTEBOOK_SHA256,
    K05_EXPECTED_NOTEBOOK_SIZE_BYTES,
    K05_EXPECTED_PROVENANCE_PATH,
    K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256,
    K05_RELEASE_NOTEBOOK_PATH,
    LEGACY_K05_EMBEDDED_NOTEBOOK_PATH,
    RELEASE_INVENTORY_PATH,
    RESEARCH_NOTEBOOKS,
    ReleaseInventoryError,
    load_release_inventory,
    verify_release_inventory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTING_CHECKPOINT = "67106d28325d2278708874966f08eb3d9eded47c"
PRE_M25_CHECKPOINT = "a78784740e5b55786fe879f0346c4324b0296b56"
RESTORED_TESTS = [
    "tests/test_m7_evidence.py", "tests/test_m8a_evidence.py", "tests/test_m8b_protocol_notebooks.py",
    "tests/test_m12a_evidence.py", "tests/test_m12b_evidence.py", "tests/test_m12c_evidence.py",
    "tests/test_m13_config_support.py", "tests/test_m13_evidence.py", "tests/test_m14a_config_support.py",
    "tests/test_m14b_evidence.py", "tests/test_m15_evidence.py", "tests/test_m16_1_evidence.py",
    "tests/test_m16_2_evidence.py", "tests/test_m16_evidence.py",
]


def _load(name: str) -> dict:
    return json.loads((REPO_ROOT / name).read_text(encoding="utf-8"))


def _git_show(rev: str, rel: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{rev}:{rel}"],
        capture_output=True, check=True,
    ).stdout


def test_release_notebook_directory_and_inventory_exact() -> None:
    inventory_path = REPO_ROOT / RELEASE_INVENTORY_PATH
    inventory, inv_sha = load_release_inventory(inventory_path)
    assert inv_sha == sha256_file(inventory_path)
    assert inventory["schema_version"] == "release-notebook-inventory-v1"
    assert inventory["inventory_version"] == "1"
    assert inventory["release_directory"] == "notebooks/releases"
    assert inventory["policy"]["historical_root_notebooks_frozen"] is True
    assert inventory["policy"]["future_k06_plus_must_use_release_directory"] is True
    assert inventory["policy"]["historical_test_inventories_must_not_be_edited_for_new_releases"] is True
    assert len(inventory["entries"]) == 1
    e = inventory["entries"][0]
    assert e["candidate_id"] == "K05_ENHANCED_THREE_FAMILY_V4_N07"
    assert e["relative_path"] == K05_RELEASE_NOTEBOOK_PATH == "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb"
    assert e["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256 == "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
    assert e["notebook_size_bytes"] == K05_EXPECTED_NOTEBOOK_SIZE_BYTES == 608894
    assert e["scientific_definition_sha256"] == K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256 == "81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541"
    assert e["config_path"] == "configs/k05_experimental_calibration.json"
    assert e["config_sha256"] == K05_EXPECTED_CONFIG_SHA256 == "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
    assert e["provenance_path"] == K05_EXPECTED_PROVENANCE_PATH
    assert e["provenance_sha256"] == sha256_file(REPO_ROOT / K05_EXPECTED_PROVENANCE_PATH)
    assert e["accepted_status"] == K05_ACCEPTED_STATUS
    assert e["legacy_embedded_config_notebook_path"] == LEGACY_K05_EMBEDDED_NOTEBOOK_PATH
    # Immutable bytes and location.
    nb = REPO_ROOT / K05_RELEASE_NOTEBOOK_PATH
    assert nb.is_file()
    assert sha256_file(nb) == K05_EXPECTED_NOTEBOOK_SHA256
    assert nb.stat().st_size == K05_EXPECTED_NOTEBOOK_SIZE_BYTES
    assert not (REPO_ROOT / "notebooks/k05_enhanced_three_family_ensemble.ipynb").exists()
    assert not (REPO_ROOT / "notebooks" / "k05_enhanced_three_family_ensemble.ipynb").exists()
    # Directory separation.
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == sorted(HISTORICAL_ROOT_NOTEBOOKS) == [
        "k01_ecog_calibration.ipynb", "k02_xgb_aft_ecog.ipynb", "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb", "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == sorted(RESEARCH_NOTEBOOKS) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]
    assert sorted(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "notebooks/releases").glob("*.ipynb")) == [
        K05_RELEASE_NOTEBOOK_PATH,
        "notebooks/releases/k06_treatment_neutral_ensemble.ipynb",
        "notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb",
    ]
    verification = verify_release_inventory(REPO_ROOT)
    assert verification["status"] == "PASS" and verification["all_checks_passed"] is True
    assert verification["legacy_k05_root_duplicate_absent"] is True
    assert verification["root_historical_inventory_exact"] is True
    assert verification["research_inventory_exact"] is True
    assert verification["release_directory_exact"] is True
    assert verification["entries"]["K05_ENHANCED_THREE_FAMILY_V4_N07"]["pass"] is True
    assert verification["live_registry_future_release_notebook_paths"] == [
        "notebooks/releases/k06_treatment_neutral_ensemble.ipynb",
        "notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb",
    ]


def test_release_inventory_mutations_rejected_and_release_policy_documented() -> None:
    inv, _ = load_release_inventory(REPO_ROOT / RELEASE_INVENTORY_PATH)
    mutations = []
    c = copy.deepcopy(inv); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(inv); c["inventory_version"] = "2"; mutations.append(c)
    c = copy.deepcopy(inv); c["release_directory"] = "notebooks"; mutations.append(c)
    c = copy.deepcopy(inv); c["entries"] = []; mutations.append(c)
    c = copy.deepcopy(inv); c["entries"][0]["relative_path"] = "notebooks/k05_enhanced_three_family_ensemble.ipynb"; mutations.append(c)
    c = copy.deepcopy(inv); c["entries"][0]["relative_path"] = "../k05.ipynb"; mutations.append(c)
    c = copy.deepcopy(inv); c["entries"][0]["notebook_sha256"] = "short"; mutations.append(c)
    c = copy.deepcopy(inv); del c["entries"][0]["provenance_sha256"]; mutations.append(c)
    c = copy.deepcopy(inv); c["entries"].append(copy.deepcopy(c["entries"][0])); mutations.append(c)
    for mutated in mutations:
        with pytest.raises(ReleaseInventoryError):
            load_release_inventory(mutated)
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "notebooks/releases/" in agents
    assert "ADR-090" in agents
    assert "M25B.1" in agents
    for rel in ("docs/STATUS.md", "docs/EXPERIMENTS.md", "docs/ROADMAP.md", "docs/DECISIONS.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "notebooks/releases/" in text, rel
        assert "ADR-090" in text, rel
        assert "M25B.1" in text, rel
    # Historical tests must remain byte-identical to pre-M25 accepted checkpoint.
    for rel in RESTORED_TESTS:
        pre = _git_show(PRE_M25_CHECKPOINT, rel)
        cur = (REPO_ROOT / rel).read_bytes()
        assert cur == pre, rel
        parent = _git_show(STARTING_CHECKPOINT, rel)
        # Parent differed only by the single authorized inventory line now removed.
        assert parent.count(b"k05_enhanced_three_family_ensemble.ipynb") == cur.count(b"k05_enhanced_three_family_ensemble.ipynb") + 1, rel


def test_k05_immutable_identity_deterministic_regeneration_and_existing_evidence() -> None:
    nb = REPO_ROOT / K05_RELEASE_NOTEBOOK_PATH
    parent_bytes = _git_show(STARTING_CHECKPOINT, "notebooks/k05_enhanced_three_family_ensemble.ipynb")
    assert nb.read_bytes() == parent_bytes
    assert sha256_file(nb) == K05_EXPECTED_NOTEBOOK_SHA256
    assert nb.stat().st_size == K05_EXPECTED_NOTEBOOK_SIZE_BYTES
    # Config/notebook embedded configuration identity preserved (legacy path field untouched).
    assert sha256_file(REPO_ROOT / "configs/k05_experimental_calibration.json") == K05_EXPECTED_CONFIG_SHA256
    cfg = _load("configs/k05_experimental_calibration.json")
    assert cfg["scientific_definition_sha256"] == K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256
    assert cfg["deployment"]["notebook_path"] == LEGACY_K05_EMBEDDED_NOTEBOOK_PATH
    # Deterministic regeneration at the new path reproduces exact accepted notebook bytes.
    tmp_dir = Path("/tmp/opencode")
    tmp_nb = (tmp_dir if tmp_dir.is_dir() else REPO_ROOT) / "k05_m25b1_regen_test.ipynb"
    tmp_prov = (tmp_dir if tmp_dir.is_dir() else REPO_ROOT) / "k05_m25b1_regen_prov_test.json"
    regen = build_k05_notebook(
        repo_root=REPO_ROOT,
        config_path=REPO_ROOT / "configs/k05_experimental_calibration.json",
        notebook_path=tmp_nb,
        provenance_path=tmp_prov,
    )
    assert tmp_nb.read_bytes() == nb.read_bytes()
    assert regen["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256
    assert regen["notebook_size_bytes"] == K05_EXPECTED_NOTEBOOK_SIZE_BYTES
    assert regen["notebook_path"].endswith(".ipynb")
    tmp_nb.unlink(missing_ok=True); tmp_prov.unlink(missing_ok=True)
    # Provenance and generation path refs updated; source parity preserved.
    prov = _load(K05_EXPECTED_PROVENANCE_PATH)
    assert prov["notebook_path"] == K05_RELEASE_NOTEBOOK_PATH
    assert prov["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256
    assert prov["source_provenance"]["source_definition_count"] == 304
    gen = _load("reports/k05_notebook_generation.json")
    assert gen["status"] == "PASS" and gen["notebook_path"] == K05_RELEASE_NOTEBOOK_PATH
    assert gen["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256
    assert gen["notebook_size_bytes"] == K05_EXPECTED_NOTEBOOK_SIZE_BYTES
    assert gen["deterministic_regeneration_byte_identical"] is True
    # Existing scientific development/parity evidence values unchanged.
    assert _load("reports/k05_development_reference_reconstruction.json")["aggregate_clean"]["primary_c_index"] == 0.6524739556571552
    assert _load("reports/k05_local_notebook_parity.json")["notebook_path"] == K05_RELEASE_NOTEBOOK_PATH
    assert _load("reports/k05_local_notebook_parity.json")["status"] == "PASS"
    assert _load("reports/k05_cross_environment_parity.json")["status"] == "PASS"
    assert _load("reports/k05_dynamic_inference_validation.json")["status"] == "PASS"
    # Historical protected manifests unchanged vs parent; restored 14 tests exact.
    manifest_configs = [
        "configs/m12a_data_centric_research.json", "configs/m12b_survival_augmentation.json",
        "configs/m12c_clinical_information_recovery.json", "configs/m13_multihorizon_survival.json",
        "configs/m14a_external_transfer_feasibility.json", "configs/m14b_external_survival_transfer.json",
        "configs/m15_concordance_stacking.json", "configs/m16_joint_longitudinal_modeling.json",
        "configs/m16_1_independent_eb_survival.json", "configs/m16_2_kernel_multiview_survival.json",
        "configs/m17a_targeted_cdk46_external_qualification.json", "configs/m19_asymmetric_residual_survival.json",
        "configs/m24b_distributionally_robust_survival.json", "configs/kaggle_native_runtime_profile_registry.json",
    ]
    for rel in manifest_configs:
        assert sha256_file(REPO_ROOT / rel) == hashlib.sha256(_git_show(STARTING_CHECKPOINT, rel)).hexdigest(), rel
    audit = _load("reports/k05_release_inventory_audit.json")
    assert audit["status"] == "PASS" and audit["all_checks_passed"] is True
    assert audit["historical_test_restoration_summary"]["restored_file_count"] == 14
    assert audit["historical_test_restoration_summary"]["exact_byte_identical_count"] == 14
    assert audit["historical_test_restoration_summary"]["all_exact"] is True
    assert audit["release_inventory"]["status"] == "PASS"
    assert audit["historical_evidence_and_manifests"]["historical_tracked_files_changed_vs_parent"] == []
    assert audit["k05_identity_verification"]["byte_identical_to_starting_checkpoint_notebook"] is True
    assert audit["k05_identity_verification"]["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256
    assert audit["k05_identity_verification"]["notebook_size_bytes"] == K05_EXPECTED_NOTEBOOK_SIZE_BYTES
    assert all(v["unchanged"] for v in audit["k05_identity_verification"]["model_definition_files_unchanged_vs_parent"].values())
    md = (REPO_ROOT / "reports/M25B_1_release_inventory_integrity.md").read_text(encoding="utf-8")
    assert "M25B_1_BLOCKED_REGRESSION_INTEGRITY" in md
    assert "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb" in md
