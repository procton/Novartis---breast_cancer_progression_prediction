#!/usr/bin/env python3
"""M25B.1 release inventory isolation and historical test restoration audit."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.deployment.k03_pipeline import sha256_file
from novartis_pfs.m25.release_inventory import (
    K05_ACCEPTED_STATUS,
    K05_EXPECTED_CONFIG_SHA256,
    K05_EXPECTED_NOTEBOOK_SHA256,
    K05_EXPECTED_NOTEBOOK_SIZE_BYTES,
    K05_EXPECTED_PROVENANCE_PATH,
    K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256,
    K05_RELEASE_NOTEBOOK_PATH,
    RELEASE_INVENTORY_PATH,
    verify_release_inventory,
)

STARTING_CHECKPOINT = "67106d28325d2278708874966f08eb3d9eded47c"
PRE_M25_CHECKPOINT = "a78784740e5b55786fe879f0346c4324b0296b56"
ALLOWED_CURRENT_DOCS = {"AGENTS.md", "docs/STATUS.md", "docs/EXPERIMENTS.md", "docs/DECISIONS.md", "docs/ROADMAP.md"}
RESTORED_TEST_FILES = [
    "tests/test_m7_evidence.py",
    "tests/test_m8a_evidence.py",
    "tests/test_m8b_protocol_notebooks.py",
    "tests/test_m12a_evidence.py",
    "tests/test_m12b_evidence.py",
    "tests/test_m12c_evidence.py",
    "tests/test_m13_config_support.py",
    "tests/test_m13_evidence.py",
    "tests/test_m14a_config_support.py",
    "tests/test_m14b_evidence.py",
    "tests/test_m15_evidence.py",
    "tests/test_m16_1_evidence.py",
    "tests/test_m16_2_evidence.py",
    "tests/test_m16_evidence.py",
]
MODEL_DEFINITION_FILES = [
    "src/novartis_pfs/deployment/k05_pipeline.py",
    "src/novartis_pfs/deployment/k05_source_export.py",
    "src/novartis_pfs/deployment/k05_notebook.py",
    "src/novartis_pfs/m22/config.py",
    "src/novartis_pfs/m22/features.py",
    "src/novartis_pfs/m22/toxicity.py",
    "src/novartis_pfs/m21_1/math_core.py",
    "src/novartis_pfs/m21/categorical.py",
    "src/novartis_pfs/m21/common.py",
    "src/novartis_pfs/modeling/m6_models.py",
    "src/novartis_pfs/modeling/m7_models.py",
    "src/novartis_pfs/modeling/models.py",
    "src/novartis_pfs/modeling/preprocessing_m5.py",
    "src/novartis_pfs/features/m5_factory.py",
    "configs/k05_experimental_calibration.json",
]
GIT_SHOW_CACHE: dict[str, bytes] = {}


def _git_show(rev: str, rel: str) -> bytes:
    key = f"{rev}:{rel}"
    if key not in GIT_SHOW_CACHE:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "show", key],
            capture_output=True, check=True,
        )
        GIT_SHOW_CACHE[key] = proc.stdout
    return GIT_SHOW_CACHE[key]


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lines_added_removed(parent: bytes, current: bytes) -> tuple[list[str], list[str]]:
    import difflib
    added: list[str] = []
    removed: list[str] = []
    for line in difflib.unified_diff(parent.decode().splitlines(), current.decode().splitlines(), lineterm=""):
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added.append(line[1:].strip())
        elif line.startswith("-"):
            removed.append(line[1:].strip())
    return added, removed


def main() -> int:
    root = ROOT
    release_verify = verify_release_inventory(root)
    # Restored test files exact byte-identical to pre-M25 accepted checkpoint.
    restored = {}
    all_restored_exact = True
    all_parent_diff_only_authorized_line = True
    for rel in RESTORED_TEST_FILES:
        pre_bytes = _git_show(PRE_M25_CHECKPOINT, rel)
        parent_bytes = _git_show(STARTING_CHECKPOINT, rel)
        current_bytes = (root / rel).read_bytes()
        exact = current_bytes == pre_bytes
        added, removed = _lines_added_removed(parent_bytes, current_bytes)
        parent_diff_ok = bool(removed) and all(r == '"k05_enhanced_three_family_ensemble.ipynb",' for r in removed) and not added
        restored[rel] = {
            "restored_sha256": _sha_bytes(current_bytes),
            "accepted_pre_m25_sha256": _sha_bytes(pre_bytes),
            "byte_identical_to_pre_m25": exact,
            "parent_67106d2_sha256": _sha_bytes(parent_bytes),
            "parent_diff_removed_lines": removed,
            "parent_diff_added_lines": added,
            "parent_diff_solely_authorized_inventory_line_removed": parent_diff_ok,
        }
        if not exact:
            all_restored_exact = False
        if not parent_diff_ok:
            all_parent_diff_only_authorized_line = False
    # All historical tracked files at pre-M25 checkpoint unchanged vs parent 67106d2 except authorized docs and restored tests.
    tree = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", PRE_M25_CHECKPOINT],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    historical_changed = []
    historical_verified = 0
    manifest_files_verified = 0
    for rel in tree:
        if rel in ALLOWED_CURRENT_DOCS or rel in RESTORED_TEST_FILES:
            continue
        parent_hash = _sha_bytes(_git_show(STARTING_CHECKPOINT, rel))
        if not (root / rel).is_file() or sha256_file(root / rel) != parent_hash:
            historical_changed.append(rel)
        else:
            historical_verified += 1
            if rel.startswith("configs/") or rel.startswith("reports/") or rel.startswith("notebooks/") or rel.startswith("src/") or rel.startswith("data/"):
                manifest_files_verified += 1
    # K05 immutable identity / notebook byte identity / model definitions unchanged.
    current_notebook_bytes = (root / K05_RELEASE_NOTEBOOK_PATH).read_bytes()
    parent_notebook_bytes = _git_show(STARTING_CHECKPOINT, "notebooks/k05_enhanced_three_family_ensemble.ipynb")
    k05_identity = {
        "final_notebook_path": K05_RELEASE_NOTEBOOK_PATH,
        "notebook_sha256": _sha_bytes(current_notebook_bytes),
        "expected_notebook_sha256": K05_EXPECTED_NOTEBOOK_SHA256,
        "notebook_size_bytes": len(current_notebook_bytes),
        "expected_notebook_size_bytes": K05_EXPECTED_NOTEBOOK_SIZE_BYTES,
        "byte_identical_to_starting_checkpoint_notebook": current_notebook_bytes == parent_notebook_bytes,
        "parent_notebook_path": "notebooks/k05_enhanced_three_family_ensemble.ipynb",
        "legacy_root_notebook_absent": not (root / "notebooks/k05_enhanced_three_family_ensemble.ipynb").exists(),
        "config_sha256": sha256_file(root / "configs/k05_experimental_calibration.json"),
        "expected_config_sha256": K05_EXPECTED_CONFIG_SHA256,
        "scientific_definition_sha256": json.loads((root / "configs/k05_experimental_calibration.json").read_text(encoding="utf-8"))["scientific_definition_sha256"],
        "expected_scientific_definition_sha256": K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256,
        "provenance_path": K05_EXPECTED_PROVENANCE_PATH,
        "provenance_sha256": sha256_file(root / K05_EXPECTED_PROVENANCE_PATH),
        "accepted_status": K05_ACCEPTED_STATUS,
        "model_definition_files_unchanged_vs_parent": {},
    }
    for rel in MODEL_DEFINITION_FILES:
        current_sha = sha256_file(root / rel)
        parent_sha = _sha_bytes(_git_show(STARTING_CHECKPOINT, rel))
        k05_identity["model_definition_files_unchanged_vs_parent"][rel] = {
            "sha256": current_sha,
            "parent_sha256": parent_sha,
            "unchanged": current_sha == parent_sha,
        }
    models_unchanged = all(v["unchanged"] for v in k05_identity["model_definition_files_unchanged_vs_parent"].values())
    config_identity_ok = (
        k05_identity["config_sha256"] == K05_EXPECTED_CONFIG_SHA256
        and k05_identity["scientific_definition_sha256"] == K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256
        and models_unchanged
    )
    # Existing scientific/development parity evidence files unchanged vs parent where path migration does not require change.
    unchanged_evidence_files = [
        "reports/k05_development_reference_reconstruction.json",
        "reports/k05_component_equivalence.json",
        "reports/k05_temporal_integrity.json",
        "reports/k05_feature_contract.json",
        "reports/k05_score_geometry.json",
        "reports/k05_numerical_readiness.json",
        "reports/k05_scientific_contract.json",
        "reports/k05_training_manifest.json",
        "reports/k05_full_data_refit.json",
        "reports/k05_deterministic_reproduction.json",
        "reports/k05_cross_environment_parity.json",
        "reports/k05_native_runtime_profile.json",
        "reports/k05_dynamic_inference_validation.json",
        "reports/k05_runtime_resources.json",
        "reports/k05_notebook_execution_measurements.json",
    ]
    evidence_unchanged = {}
    for rel in unchanged_evidence_files:
        cur = sha256_file(root / rel)
        par = _sha_bytes(_git_show(STARTING_CHECKPOINT, rel))
        evidence_unchanged[rel] = {"sha256": cur, "parent_sha256": par, "unchanged": cur == par}
    parity_local = json.loads((root / "reports/k05_local_notebook_parity.json").read_text(encoding="utf-8"))
    provenance = json.loads((root / K05_EXPECTED_PROVENANCE_PATH).read_text(encoding="utf-8"))
    generation = json.loads((root / "reports/k05_notebook_generation.json").read_text(encoding="utf-8"))
    protected = json.loads((root / "reports/k05_protected_evidence_audit.json").read_text(encoding="utf-8"))
    checks = {
        "release_inventory_status_pass": release_verify["status"] == "PASS",
        "restored_historical_file_count": len(RESTORED_TEST_FILES),
        "restored_historical_files_exact_count": sum(1 for v in restored.values() if v["byte_identical_to_pre_m25"]),
        "all_restored_tests_byte_identical_to_pre_m25": bool(all_restored_exact),
        "all_restored_tests_parent_diff_only_authorized_line_removed": bool(all_parent_diff_only_authorized_line),
        "historical_tracked_files_unchanged_vs_parent_count": historical_verified,
        "historical_tracked_files_changed_vs_parent": historical_changed,
        "historical_manifests_and_evidence_files_unchanged_count": manifest_files_verified,
        "notebook_byte_identity_to_parent": k05_identity["byte_identical_to_starting_checkpoint_notebook"],
        "notebook_sha_matches_expected": k05_identity["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256,
        "notebook_size_matches_expected": k05_identity["notebook_size_bytes"] == K05_EXPECTED_NOTEBOOK_SIZE_BYTES,
        "scientific_config_and_model_definitions_unchanged": bool(config_identity_ok),
        "provenance_path_is_release_path": provenance.get("notebook_path") == K05_RELEASE_NOTEBOOK_PATH and generation.get("notebook_path") == K05_RELEASE_NOTEBOOK_PATH,
        "provenance_notebook_identity_matches": provenance.get("notebook_sha256") == K05_EXPECTED_NOTEBOOK_SHA256 and provenance.get("notebook_size_bytes") == K05_EXPECTED_NOTEBOOK_SIZE_BYTES,
        "parity_local_notebook_path_is_release_path": parity_local.get("notebook_path") == K05_RELEASE_NOTEBOOK_PATH,
        "deterministic_regeneration_byte_identical": generation.get("deterministic_regeneration_byte_identical") is True,
        "existing_evidence_files_unchanged_vs_parent": all(v["unchanged"] for v in evidence_unchanged.values()),
        "protected_evidence_audit_pass": protected.get("status") == "PASS" and not protected.get("protected_tracked_files_changed") and not protected.get("protected_tracked_files_missing"),
        "no_authorized_test_inventory_exception_remaining": protected.get("authorized_test_inventory_extension_files") == [],
        "raw_csv_count_19": protected.get("raw_csv_files_verified") == 19,
        "private_m9_4b_hash_only_count_4": protected.get("private_m9_4b_artifacts_verified_hash_only") == 4,
        "m23_private_checkpoints_15": protected.get("m23_private_checkpoints_verified") == 15,
        "no_root_submission_csv": not (root / "submission.csv").exists(),
    }
    status_ok = all([
        checks["release_inventory_status_pass"],
        checks["all_restored_tests_byte_identical_to_pre_m25"],
        checks["all_restored_tests_parent_diff_only_authorized_line_removed"],
        not historical_changed,
        checks["notebook_byte_identity_to_parent"],
        checks["notebook_sha_matches_expected"],
        checks["notebook_size_matches_expected"],
        checks["scientific_config_and_model_definitions_unchanged"],
        checks["provenance_path_is_release_path"],
        checks["provenance_notebook_identity_matches"],
        checks["parity_local_notebook_path_is_release_path"],
        checks["deterministic_regeneration_byte_identical"],
        checks["existing_evidence_files_unchanged_vs_parent"],
        checks["protected_evidence_audit_pass"],
        checks["no_authorized_test_inventory_exception_remaining"],
        checks["raw_csv_count_19"],
        checks["private_m9_4b_hash_only_count_4"],
        checks["m23_private_checkpoints_15"],
        checks["no_root_submission_csv"],
    ])
    report = {
        "schema_version": "k05-release-inventory-audit-v1",
        "milestone": "M25B.1",
        "date": "2026-12-28",
        "status": "PASS" if status_ok else "FAIL",
        "starting_checkpoint": STARTING_CHECKPOINT,
        "pre_m25_checkpoint": PRE_M25_CHECKPOINT,
        "release_inventory": release_verify,
        "historical_test_restoration": restored,
        "historical_test_restoration_summary": {
            "restored_file_count": len(RESTORED_TEST_FILES),
            "exact_byte_identical_count": checks["restored_historical_files_exact_count"],
            "all_exact": bool(all_restored_exact),
            "parent_diff_only_authorized_inventory_line_removed": bool(all_parent_diff_only_authorized_line),
            "historical_manifests_modified": False,
        },
        "historical_evidence_and_manifests": {
            "historical_tracked_files_verified_unchanged_vs_parent": historical_verified,
            "historical_tracked_files_changed_vs_parent": historical_changed,
            "manifest_and_evidence_files_verified_count": manifest_files_verified,
            "existing_k05_evidence_files": evidence_unchanged,
            "protected_evidence_audit_summary": {
                "status": protected.get("status"),
                "protected_tracked_files_verified": protected.get("protected_tracked_files_verified"),
                "raw_csv_files_verified": protected.get("raw_csv_files_verified"),
                "m3_frozen_files_verified": protected.get("m3_frozen_files_verified"),
                "private_m9_4b_artifacts_verified_hash_only": protected.get("private_m9_4b_artifacts_verified_hash_only"),
                "m23_private_checkpoints_verified": protected.get("m23_private_checkpoints_verified"),
                "third_party_notebook_unchanged": protected.get("third_party_notebook_unchanged"),
                "hash_locked_readme_architecture_validation_unchanged": protected.get("hash_locked_readme_architecture_validation_unchanged"),
            },
        },
        "k05_identity_verification": k05_identity,
        "provenance_path": K05_EXPECTED_PROVENANCE_PATH,
        "provenance_sha256": sha256_file(root / K05_EXPECTED_PROVENANCE_PATH),
        "notebook_generation_report_path": "reports/k05_notebook_generation.json",
        "notebook_generation_report_sha256": sha256_file(root / "reports/k05_notebook_generation.json"),
        "notebook_generation_status": generation.get("status"),
        "release_inventory_path": RELEASE_INVENTORY_PATH,
        "release_inventory_sha256": release_verify.get("inventory_sha256"),
        "checks": checks,
        "all_checks_passed": bool(status_ok),
        "no_new_training_performed": True,
        "no_kaggle_execution_or_submission": True,
        "aggregate_only_no_patient_identifiers": True,
    }
    out = root / "reports/k05_release_inventory_audit.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "restored_files": checks["restored_historical_files_exact_count"],
        "historical_files_unchanged": historical_verified,
        "notebook_sha": k05_identity["notebook_sha256"],
        "notebook_size": k05_identity["notebook_size_bytes"],
        "release_inventory": release_verify["status"],
    }, sort_keys=True))
    return 0 if status_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
