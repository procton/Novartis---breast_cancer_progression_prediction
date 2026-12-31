"""Protected historical evidence and repository integrity verification for M25R.2."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from novartis_pfs.governance.historical_inventory import (
    HistoricalMigrationError,
    historical_file_matches,
    load_migration_registry,
    sha256_bytes,
)
from novartis_pfs.governance.m26x_artifacts import verify_m26x_artifacts
from novartis_pfs.governance.m27a_artifacts import verify_m27a_deliverables
from novartis_pfs.governance.m27ar_artifacts import MANIFEST_PATH as M27AR_MANIFEST_PATH, verify_m27ar_artifacts
from novartis_pfs.governance.m27b_artifacts import (
    M27B_AUTHORIZED_EXACT as M27B_AUTHORIZED_EXACT,
    M27B_AUTHORIZED_NEW_PREFIXES as M27B_AUTHORIZED_NEW_PREFIXES,
    M27B_ALLOWED_NEW_CSV as M27B_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m28_artifacts import (
    M28_AUTHORIZED_EXACT as M28_AUTHORIZED_EXACT,
    M28_AUTHORIZED_NEW_PREFIXES as M28_AUTHORIZED_NEW_PREFIXES,
    M28_ALLOWED_NEW_CSV as M28_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m29_artifacts import (
    M29_AUTHORIZED_EXACT as M29_AUTHORIZED_EXACT,
    M29_AUTHORIZED_NEW_PREFIXES as M29_AUTHORIZED_NEW_PREFIXES,
    M29_ALLOWED_NEW_CSV as M29_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m29_1_artifacts import (
    M29_1_AUTHORIZED_EXACT as M29_1_AUTHORIZED_EXACT,
    M29_1_AUTHORIZED_NEW_PREFIXES as M29_1_AUTHORIZED_NEW_PREFIXES,
    M29_1_ALLOWED_NEW_CSV as M29_1_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.k06_artifacts import (
    K06_AUTHORIZED_EXACT as K06_AUTHORIZED_EXACT,
    K06_AUTHORIZED_NEW_PREFIXES as K06_AUTHORIZED_NEW_PREFIXES,
    K06_AUTHORIZED_NOTEBOOK_PATH as K06_AUTHORIZED_NOTEBOOK_PATH,
    K06_ALLOWED_NEW_CSV as K06_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m30_artifacts import (
    M30_AUTHORIZED_EXACT as M30_AUTHORIZED_EXACT,
    M30_AUTHORIZED_NEW_PREFIXES as M30_AUTHORIZED_NEW_PREFIXES,
    M30_ALLOWED_NEW_CSV as M30_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m30_1_artifacts import (
    M30_1_AUTHORIZED_EXACT as M30_1_AUTHORIZED_EXACT,
    M30_1_AUTHORIZED_NEW_PREFIXES as M30_1_AUTHORIZED_NEW_PREFIXES,
    M30_1_ALLOWED_NEW_CSV as M30_1_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m31a_artifacts import (
    M31A_AUTHORIZED_EXACT as M31A_AUTHORIZED_EXACT,
    M31A_AUTHORIZED_NEW_PREFIXES as M31A_AUTHORIZED_NEW_PREFIXES,
    M31A_ALLOWED_NEW_CSV as M31A_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m31b_artifacts import (
    M31B_AUTHORIZED_EXACT as M31B_AUTHORIZED_EXACT,
    M31B_AUTHORIZED_NEW_PREFIXES as M31B_AUTHORIZED_NEW_PREFIXES,
    M31B_ALLOWED_NEW_CSV as M31B_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m32a_artifacts import (
    M32A_AUTHORIZED_EXACT as M32A_AUTHORIZED_EXACT,
    M32A_AUTHORIZED_NEW_PREFIXES as M32A_AUTHORIZED_NEW_PREFIXES,
    M32A_ALLOWED_NEW_CSV as M32A_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m32b_artifacts import (
    M32B_AUTHORIZED_EXACT as M32B_AUTHORIZED_EXACT,
    M32B_AUTHORIZED_NEW_PREFIXES as M32B_AUTHORIZED_NEW_PREFIXES,
    M32B_ALLOWED_NEW_CSV as M32B_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m33a_artifacts import (
    M33A_AUTHORIZED_EXACT as M33A_AUTHORIZED_EXACT,
    M33A_AUTHORIZED_NEW_PREFIXES as M33A_AUTHORIZED_NEW_PREFIXES,
    M33A_ALLOWED_NEW_CSV as M33A_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m33b_artifacts import (
    M33B_AUTHORIZED_EXACT as M33B_AUTHORIZED_EXACT,
    M33B_AUTHORIZED_NEW_PREFIXES as M33B_AUTHORIZED_NEW_PREFIXES,
    M33B_ALLOWED_NEW_CSV as M33B_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m34a_artifacts import (
    M34A_AUTHORIZED_EXACT as M34A_AUTHORIZED_EXACT,
    M34A_AUTHORIZED_NEW_PREFIXES as M34A_AUTHORIZED_NEW_PREFIXES,
    M34A_ALLOWED_NEW_CSV as M34A_ALLOWED_NEW_CSV,
)
from novartis_pfs.governance.m34a_1_artifacts import (
    M34A_1_AUTHORIZED_EXACT as M34A_1_AUTHORIZED_EXACT,
    M34A_1_AUTHORIZED_NEW_PREFIXES as M34A_1_AUTHORIZED_NEW_PREFIXES,
    M34A_1_ALLOWED_NEW_CSV as M34A_1_ALLOWED_NEW_CSV,
    M34A_1_NOTEBOOK_PATH as M34A_1_NOTEBOOK_PATH,
)

from .config import (
    M23_CONFIG_SHA256,
    M23_FINGERPRINT,
    M25R_PHASE1_PATH,
    M25R_PHASE1_SHA256,
    M25R2_STARTING_CHECKPOINT,
    M3_CONFIG_PATH,
    M3_CONFIG_SHA256,
    M3_FOLD_MANIFEST_PATH,
    M3_FOLD_MANIFEST_SHA256,
    M3_ROBUSTNESS_PROTOCOL_PATH,
    M3_ROBUSTNESS_PROTOCOL_SHA256,
    K05_CONFIG_PATH,
    K05_CONFIG_SHA256,
    K05_SCIENTIFIC_DEFINITION_SHA256,
    EXPECTED_DELIVERABLES,
    sha256_file,
    sha256_text,
)

ALLOWED_CURRENT_DOCS = {
    "AGENTS.md",
    "docs/STATUS.md",
    "docs/EXPERIMENTS.md",
    "docs/DECISIONS.md",
    "docs/ROADMAP.md",
}
M25R3_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/governance/",
    "tests/test_governance_",
    "tests/test_notebook_release_registry.py",
    "tests/test_historical_inventory_compatibility.py",
    "reports/m25r_3_",
    "reports/M25R_3_",
    "docs/governance/",
)
M25R3_AUTHORIZED_NEW_EXACT = {
    "README.md",
    "docs/GOVERNANCE.md",
    "docs/PROJECT_MAP.md",
    "configs/notebook_release_registry.json",
    "configs/m25r_3_historical_migration.json",
    "scripts/verify_project_governance.py",
    "reports/m25r_3_governance_traceability.csv",
}
M25R3_ALLOWED_NEW_CSV = {"reports/m25r_3_governance_traceability.csv"}
M26_AUTHORIZED_NEW_PREFIXES = (
    "src/novartis_pfs/m26/",
    "tests/test_m26_",
    "reports/m26_",
    "reports/M26_",
)
M26_AUTHORIZED_NEW_EXACT = {
    "configs/m26_time_dependent_pairwise_survival.json",
    "scripts/run_m26_campaign.py",
    "reports/m26_candidate_comparison.csv",
}
M26_ALLOWED_NEW_CSV = {"reports/m26_candidate_comparison.csv"}


def _git_show_bytes(root: Path, revision: str, rel: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), "show", f"{revision}:{rel}"],
        capture_output=True,
        check=True,
    ).stdout


def _load_migration_entries(root: Path) -> dict[str, Any]:
    try:
        return {e["path"]: e for e in load_migration_registry(root)["entries"]}
    except HistoricalMigrationError:
        return {}
EXPECTED_M9_4B_PRIVATE_HASHES = {
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
}
EXPECTED_RELEASE_NOTEBOOK_PATH = "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb"
EXPECTED_RELEASE_NOTEBOOK_SHA256 = "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
EXPECTED_RELEASE_NOTEBOOK_SIZE = 608894
EXPECTED_K05_PROVENANCE_SHA256 = "382df82908e85e9ff4f85f23923be6f59a3d5d7b73f27d634c36a9aaad734c98"
PROHIBITED_NEW_SUFFIXES = (".ipynb", ".xlsx", ".joblib", ".pkl", ".parquet", ".feather", ".csv")


def _git(root: Path, args: list[str]) -> str:
    proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True)
    return proc.stdout


def _starting_tree(root: Path) -> list[str]:
    out = _git(root, ["ls-tree", "-r", "--name-only", M25R2_STARTING_CHECKPOINT])
    return [line for line in out.splitlines() if line]


def verify_protected_evidence(repo_root: str | Path = ".", *, include_new_deliverables: bool = True) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    starting = _starting_tree(root)
    starting_set = set(starting)
    raw_diff = [x for x in _git(root, ["diff", "--name-only", M25R2_STARTING_CHECKPOINT, "--", "."]).splitlines() if x]
    changed = [x for x in raw_diff if x in starting_set]
    added_new_tracked = sorted(x for x in raw_diff if x not in starting_set)
    deleted = [x for x in _git(root, ["diff", "--name-only", "--diff-filter=D", M25R2_STARTING_CHECKPOINT, "--", "."]).splitlines() if x]
    migration_entries = _load_migration_entries(root)
    m26x_result = verify_m26x_artifacts(root)
    m26x_ok = bool(m26x_result.get("status") == "PASS" and m26x_result.get("all_checks_passed") is True)
    m26x_registered_paths = set(m26x_result.get("registered_paths", [])) if m26x_ok else set()
    m26x_csv_paths = set(m26x_result.get("registered_csv_paths", [])) if m26x_ok else set()
    m27a_result = verify_m27a_deliverables(root, require_complete=True)
    m27a_ok = bool(m27a_result.get("status") == "PASS" and m27a_result.get("all_checks_passed") is True)
    allowed_changes = []
    migration_authorized_changes = []
    unauthorized_changes = []
    for x in changed:
        if x in ALLOWED_CURRENT_DOCS:
            allowed_changes.append(x)
            continue
        try:
            old_sha = sha256_bytes(_git_show_bytes(root, M25R2_STARTING_CHECKPOINT, x))
        except Exception:
            old_sha = ""
        if historical_file_matches(root, x, old_sha, entries=migration_entries):
            migration_authorized_changes.append(x)
        else:
            unauthorized_changes.append(x)
    m27ar_result = verify_m27ar_artifacts(root)
    m27ar_ok = m27ar_result["status"] == "PASS"
    allowed_changes = sorted(allowed_changes)
    migration_authorized_changes = sorted(migration_authorized_changes)
    unauthorized_changes = sorted(unauthorized_changes)
    # Untracked or newly-tracked paths expected only from M25R.2/M25R.3/M26 authorized deliverables and docs;
    # prohibit data/notebooks/binaries/submission and any unexpected newly-added path.
    untracked = [x for x in _git(root, ["ls-files", "--others", "--exclude-standard"]).splitlines() if x]
    allowed_new_csv = (
        {rel for rel in EXPECTED_DELIVERABLES if rel.endswith(".csv")}
        | set(M25R3_ALLOWED_NEW_CSV)
        | set(M26_ALLOWED_NEW_CSV)
        | set(m26x_csv_paths)
        | {"reports/m27a_method_comparison.csv"}
        | set(M27B_ALLOWED_NEW_CSV)
        | set(M28_ALLOWED_NEW_CSV)
        | set(M29_ALLOWED_NEW_CSV)
        | set(M29_1_ALLOWED_NEW_CSV)
        | set(K06_ALLOWED_NEW_CSV)
        | set(M30_ALLOWED_NEW_CSV)
        | set(M30_1_ALLOWED_NEW_CSV)
        | set(M31A_ALLOWED_NEW_CSV)
        | set(M31B_ALLOWED_NEW_CSV)
        | set(M32A_ALLOWED_NEW_CSV)
        | set(M32B_ALLOWED_NEW_CSV)
        | set(M33A_ALLOWED_NEW_CSV)
        | set(M33B_ALLOWED_NEW_CSV)
        | set(M34A_ALLOWED_NEW_CSV)
        | set(M34A_1_ALLOWED_NEW_CSV)
    )
    allowed_new_roots = (
        "src/novartis_pfs/m25r_2/",
        "tests/test_m25r_2_",
        "reports/m25r_2_",
        "reports/M25R_2_",
        *M25R3_AUTHORIZED_NEW_PREFIXES,
        *M26_AUTHORIZED_NEW_PREFIXES,
        "src/novartis_pfs/m27a/",
        "tests/test_m27a_",
        *M27B_AUTHORIZED_NEW_PREFIXES,
        *M28_AUTHORIZED_NEW_PREFIXES,
        *M29_AUTHORIZED_NEW_PREFIXES,
        *M29_1_AUTHORIZED_NEW_PREFIXES,
        *K06_AUTHORIZED_NEW_PREFIXES,
        *M30_AUTHORIZED_NEW_PREFIXES,
        *M30_1_AUTHORIZED_NEW_PREFIXES,
        *M31A_AUTHORIZED_NEW_PREFIXES,
        *M31B_AUTHORIZED_NEW_PREFIXES,
        *M32A_AUTHORIZED_NEW_PREFIXES,
        *M32B_AUTHORIZED_NEW_PREFIXES,
        *M33A_AUTHORIZED_NEW_PREFIXES,
        *M33B_AUTHORIZED_NEW_PREFIXES,
        *M34A_AUTHORIZED_NEW_PREFIXES,
        *M34A_1_AUTHORIZED_NEW_PREFIXES,
    )
    allowed_new_exact = (
        set(EXPECTED_DELIVERABLES)
        | set(ALLOWED_CURRENT_DOCS)
        | set(M25R3_AUTHORIZED_NEW_EXACT)
        | set(M26_AUTHORIZED_NEW_EXACT)
        | set(m26x_registered_paths)
        | set(m27ar_result["registered_paths"])
        | set(M27B_AUTHORIZED_EXACT)
        | set(M28_AUTHORIZED_EXACT)
        | set(M29_AUTHORIZED_EXACT)
        | set(M29_1_AUTHORIZED_EXACT)
        | set(K06_AUTHORIZED_EXACT)
        | set(M30_AUTHORIZED_EXACT)
        | set(M30_1_AUTHORIZED_EXACT)
        | set(M31A_AUTHORIZED_EXACT)
        | set(M31B_AUTHORIZED_EXACT)
        | set(M32A_AUTHORIZED_EXACT)
        | set(M32B_AUTHORIZED_EXACT)
        | set(M33A_AUTHORIZED_EXACT)
        | set(M33B_AUTHORIZED_EXACT)
        | set(M34A_AUTHORIZED_EXACT)
        | set(M34A_1_AUTHORIZED_EXACT)
        | {M27AR_MANIFEST_PATH, "src/novartis_pfs/governance/m27ar_artifacts.py"}
        | {
            "configs/m25r_2_temporal_integrity.json",
            "scripts/run_m25r_2_campaign.py",
            "configs/m27a_birs_statistical_engine.json",
            "scripts/run_m27a_calibration.py",
            *[
                "reports/m27a_statistical_specification.md",
                "reports/m27a_claude_proposal_reassessment.md",
                "reports/m27a_numerical_verification.json",
                "reports/m27a_simulation_registry.json",
                "reports/m27a_null_calibration.json",
                "reports/m27a_crossfit_calibration.json",
                "reports/m27a_permutation_diagnostics.json",
                "reports/m27a_power_analysis.json",
                "reports/m27a_multiple_testing.json",
                "reports/m27a_equivalence_assessment.json",
                "reports/m27a_likelihood_vs_concordance.json",
                "reports/m27a_method_comparison.csv",
                "reports/m27a_proposed_m27b_protocol.md",
                "reports/m27a_runtime_resources.json",
                "reports/m27a_protected_evidence.json",
                "reports/M27A_statistical_engine_and_calibration.md",
            ],
        }
    )
    def _is_authorized_new(rel: str) -> bool:
        return rel in allowed_new_exact or any(rel.startswith(pref) for pref in allowed_new_roots)
    new_candidates = sorted(set(untracked) | set(added_new_tracked))
    untracked_prohibited = sorted(
        x for x in new_candidates
        if not _is_authorized_new(x)
        or x.startswith("data/")
        or (x.startswith("notebooks/") and x not in {K06_AUTHORIZED_NOTEBOOK_PATH, M34A_1_NOTEBOOK_PATH})
        or (x.endswith(PROHIBITED_NEW_SUFFIXES) and x not in allowed_new_csv and x not in {K06_AUTHORIZED_NOTEBOOK_PATH, M34A_1_NOTEBOOK_PATH})
        or x == "submission.csv"
        or x.startswith("artifacts/")
    )
    untracked = [x for x in untracked]
    raw_csvs = sorted(x for x in starting if x.startswith("data/") and x.endswith(".csv"))
    raw_current_ok = all((root / x).is_file() for x in raw_csvs)
    raw_hashes = {x: sha256_file(root / x) for x in raw_csvs} if raw_current_ok else {}
    # Explicit checkpoints/hashes.
    explicit_hashes = {
        K05_CONFIG_PATH: (K05_CONFIG_SHA256, sha256_file(root / K05_CONFIG_PATH)),
        M3_CONFIG_PATH: (M3_CONFIG_SHA256, sha256_file(root / M3_CONFIG_PATH)),
        M3_FOLD_MANIFEST_PATH: (M3_FOLD_MANIFEST_SHA256, sha256_file(root / M3_FOLD_MANIFEST_PATH)),
        M3_ROBUSTNESS_PROTOCOL_PATH: (M3_ROBUSTNESS_PROTOCOL_SHA256, sha256_file(root / M3_ROBUSTNESS_PROTOCOL_PATH)),
        "configs/m23_score_normalization_integration.json": (M23_CONFIG_SHA256, sha256_file(root / "configs/m23_score_normalization_integration.json")),
        EXPECTED_RELEASE_NOTEBOOK_PATH: (EXPECTED_RELEASE_NOTEBOOK_SHA256, sha256_file(root / EXPECTED_RELEASE_NOTEBOOK_PATH)),
        "reports/k05_notebook_provenance.json": (EXPECTED_K05_PROVENANCE_SHA256, sha256_file(root / "reports/k05_notebook_provenance.json")),
        M25R_PHASE1_PATH: (M25R_PHASE1_SHA256, sha256_file(root / M25R_PHASE1_PATH)),
    }
    explicit_checks = {k: {"expected_sha256": e, "actual_sha256": a, "match": bool(e == a)} for k, (e, a) in explicit_hashes.items()}
    # M25R artifacts unchanged and count.
    m25r_paths = sorted(x for x in starting if x.startswith("reports/m25r/") or x.startswith("reports/M25R_"))
    m25r_changed = [x for x in changed if x.startswith("reports/m25r/") or x.startswith("reports/M25R_")]
    m25r_phase1_sha = sha256_file(root / M25R_PHASE1_PATH)
    # 19 raw CSVs unchanged (checked via git diff no data/ changes and actual file presence).
    raw_sha_ok = all(v == sha256_file(root / k) for k, v in raw_hashes.items()) if raw_hashes else False
    # K01-K04/K05 config/notebook/provenance receipts and historical M23-M25 evidence tracked files checked via git diff.
    historical_prefixes = ("configs/", "notebooks/", "reports/", "src/", "scripts/", "data/", "tests/", "kaggle_datasets/")
    historical_files = [x for x in starting if x.startswith(historical_prefixes) or x in {"README.md", "docs/ARCHITECTURE.md", "docs/VALIDATION.md", ".gitignore", "pyproject.toml"}]
    historical_changed = [
        x for x in changed
        if x in set(historical_files) and x not in set(ALLOWED_CURRENT_DOCS) and x not in set(migration_authorized_changes)
    ]
    # Private M9.4B artifacts verified hash-only (no content parsed); M23 private checkpoint metadata.
    private_ok = 0
    private_hashes = {}
    for rel, expected in sorted(EXPECTED_M9_4B_PRIVATE_HASHES.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        private_hashes[rel] = actual
        if actual == expected:
            private_ok += 1
    m23_files = sorted((root / "artifacts/m23").glob("m23-*/fold_*.json"))
    m23_meta_ok = len(m23_files) == 15
    m23_metadata_hashes = []
    for p in m23_files:
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if payload.get("config_sha256") != "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb" or payload.get("experiment_fingerprint") != M23_FINGERPRINT:
                m23_meta_ok = False
        except Exception:
            m23_meta_ok = False
        m23_metadata_hashes.append(sha256_file(p))
    third_party = root / "other/day-99-a-second-opinion-beyond-0-73.ipynb"
    third_party_sha = sha256_file(third_party) if third_party.is_file() else None
    third_party_ok = third_party_sha == "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"
    new_deliverables_ok = True
    missing_deliverables = []
    if include_new_deliverables:
        for rel in EXPECTED_DELIVERABLES:
            if rel == "reports/m25r_2_protected_evidence.json":
                continue
            if not (root / rel).is_file():
                missing_deliverables.append(rel)
        new_deliverables_ok = not missing_deliverables
    no_root_submission = not (root / "submission.csv").exists()
    protected_tracked_count = len(historical_files)
    status_ok = bool(
        not unauthorized_changes
        and not deleted
        and not untracked_prohibited
        and raw_current_ok
        and raw_sha_ok
        and all(v["match"] for v in explicit_checks.values())
        and not m25r_changed
        and m25r_phase1_sha == M25R_PHASE1_SHA256
        and not historical_changed
        and private_ok == 4
        and m23_meta_ok
        and third_party_ok
        and no_root_submission
        and new_deliverables_ok
        and m26x_ok
        and m27a_ok
        and m27ar_ok
    )
    return {
        "schema_version": "m25r-2-protected-evidence-v1",
        "milestone": "M25R.2",
        "date": "2026-12-28",
        "status": "PASS" if status_ok else "FAIL",
        "starting_checkpoint": M25R2_STARTING_CHECKPOINT,
        "aggregate_only_no_patient_identifiers": True,
        "historical_tracked_files_verified": protected_tracked_count,
        "changed_tracked_files": changed,
        "allowed_current_doc_changes": allowed_changes,
        "authorized_historical_migration_changes": migration_authorized_changes,
        "unauthorized_tracked_changes": unauthorized_changes,
        "deleted_tracked_files": deleted,
        "untracked_new_files": untracked,
        "added_new_tracked_files": added_new_tracked,
        "new_files_not_in_starting_checkpoint": new_candidates,
        "prohibited_untracked_files": untracked_prohibited,
        "raw_csv_files_verified": len(raw_csvs) if raw_current_ok else 0,
        "raw_csv_hashes_sha256_aggregate": sha256_text("\n".join(f"{k}:{raw_hashes[k]}" for k in sorted(raw_hashes))) if raw_hashes else None,
        "m3_frozen_files_verified": 3 if all(explicit_checks[k]["match"] for k in (M3_CONFIG_PATH, M3_FOLD_MANIFEST_PATH, M3_ROBUSTNESS_PROTOCOL_PATH)) else 0,
        "explicit_protected_hashes": explicit_checks,
        "k05_scientific_definition_sha256": K05_SCIENTIFIC_DEFINITION_SHA256,
        "release_notebook_path": EXPECTED_RELEASE_NOTEBOOK_PATH,
        "release_notebook_size_bytes": (root / EXPECTED_RELEASE_NOTEBOOK_PATH).stat().st_size if (root / EXPECTED_RELEASE_NOTEBOOK_PATH).is_file() else None,
        "m25r_artifacts_tracked_count": len(m25r_paths),
        "m25r_artifacts_changed": sorted(m25r_changed),
        "m25r_phase1_sha256": m25r_phase1_sha,
        "m25r_phase1_matches_required_hash": bool(m25r_phase1_sha == M25R_PHASE1_SHA256),
        "historical_evidence_prefixes_changed": sorted(historical_changed),
        "historical_tracked_files_unchanged_count": protected_tracked_count - len(set(historical_changed) & set(historical_files)),
        "private_m9_4b_artifacts_verified_hash_only": private_ok,
        "private_m9_4b_hashes": private_hashes,
        "private_m9_4b_contents_parsed": False,
        "m23_private_checkpoints_verified_metadata_only": len(m23_files) if m23_meta_ok else 0,
        "m23_private_checkpoints_aggregate_sha256": sha256_text("\n".join(sorted(m23_metadata_hashes))) if m23_metadata_hashes else None,
        "third_party_notebook_present": third_party.is_file(),
        "third_party_notebook_sha256": third_party_sha,
        "third_party_notebook_unchanged": bool(third_party_ok),
        "no_root_submission_csv": no_root_submission,
        "no_new_notebook_untracked": not any(x.endswith(".ipynb") and x != K06_AUTHORIZED_NOTEBOOK_PATH for x in new_candidates),
        "no_new_raw_or_binary_assets_untracked": not any((x.endswith(PROHIBITED_NEW_SUFFIXES) and x not in allowed_new_csv and x != K06_AUTHORIZED_NOTEBOOK_PATH) for x in new_candidates),
        "m25r2_deliverables_present_excluding_self_report": bool(new_deliverables_ok),
        "missing_m25r2_deliverables_excluding_self_report": missing_deliverables,
        "m26x_authorized_artifacts_status": m26x_result.get("status"),
        "m26x_authorized_artifacts_verified_count": int(m26x_result.get("verified_count", 0)),
        "m26x_authorized_artifacts_registered_count": int(m26x_result.get("registered_count", 0)),
        "m26x_authorized_artifacts_manifest_sha256": m26x_result.get("manifest_sha256"),
        "m26x_authorized_artifacts_exact_paths_only": True,
        "m27ar_artifact_status": m27ar_result["status"],
        "m27ar_artifact_verified_count": m27ar_result["verified_count"],
        "m27ar_artifact_failures": m27ar_result["failures"],
        "m27a_deliverables_status": m27a_result.get("status"),
        "m27a_verified_count": int(m27a_result.get("verified_count", 0)),
        "m27a_registered_exact_count": int(m27a_result.get("registered_exact_count", 0)),
        "m27a_exact_paths_only_no_arbitrary_future_report_directory": True,
        "all_checks_passed": bool(status_ok),
    }
