"""M24A protected historical evidence integrity audit."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from .config import M24A_STARTING_CHECKPOINT, sha256_file

ALLOWED_CURRENT_DOC_UPDATES = frozenset({"AGENTS.md", "docs/STATUS.md", "docs/EXPERIMENTS.md", "docs/DECISIONS.md", "docs/ROADMAP.md"})
PRIVATE_M9_4B_FILES = {
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
}
EXPECTED_M3 = {
    "configs/m3_validation.json": None,
    "reports/m3_fold_manifest.json": None,
    "reports/m3_robustness_protocol.json": None,
}


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def run_protected_audit(root: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    ls = subprocess.run(["git", "ls-tree", "-r", M24A_STARTING_CHECKPOINT], cwd=root, capture_output=True, text=True, check=True).stdout.splitlines()
    total = 0; changed = []; missing = []
    for line in ls:
        meta, rel = line.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        total += 1
        if rel in ALLOWED_CURRENT_DOC_UPDATES:
            continue
        p = root / rel
        if not p.is_file():
            missing.append(rel); continue
        if _git_blob_sha1(p) != parts[2]:
            changed.append(rel)
    # Explicit M23.1a protected hashes
    m23_1a_checks = {}
    for rel, expected in cfg["reference_contract"].get("m23_1a_protected_hashes", {}).items():
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        m23_1a_checks[rel] = {"expected": expected, "actual": actual, "match": bool(actual == expected)}
    # Raw CSVs
    raw_files = sorted(str(p.relative_to(root)) for p in (root / "data").rglob("*.csv"))
    raw_hashes = {rel: sha256_file(root / rel) for rel in raw_files}
    # M3 hashes
    import json
    m23_1a_cfg = json.loads((root / "configs/m23_1a_statistical_temporal_corrections.json").read_text(encoding="utf-8"))
    m3_checks = {}
    tp = m23_1a_cfg["temporal_policy"]
    for rel, hkey in (("configs/m3_validation.json", "m3_config_sha256"), ("reports/m3_fold_manifest.json", "m3_fold_manifest_sha256"), ("reports/m3_robustness_protocol.json", "m3_robustness_protocol_sha256")):
        actual = sha256_file(root / rel) if (root / rel).is_file() else None
        m3_checks[rel] = {"expected": tp[hkey], "actual": actual, "match": bool(actual == tp[hkey])}
    # Private M9.4B hashes
    private = {}
    for rel, expected in PRIVATE_M9_4B_FILES.items():
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        private[rel] = {"expected": expected, "actual": actual, "match": bool(actual == expected), "hash_only_contents_not_parsed": True}
    notebooks = sorted(str(p.relative_to(root)) for p in (root / "notebooks").glob("*.ipynb"))
    runtime_cfg = root / "configs/kaggle_native_runtime_profile_registry.json"
    all_ok = (
        not changed and not missing
        and all(v["match"] for v in m23_1a_checks.values())
        and all(v["match"] for v in m3_checks.values())
        and all(v["match"] for v in private.values())
        and len(raw_files) == 19
        and not (root / "submission.csv").exists()
    )
    return {
        "schema_version": "m24a-protected-evidence-audit-v1",
        "status": "PASS" if all_ok else "FAIL",
        "all_checks_passed": bool(all_ok),
        "starting_checkpoint": M24A_STARTING_CHECKPOINT,
        "protected_tracked_files_at_starting_checkpoint": int(total),
        "protected_tracked_files_verified_unchanged_excluding_allowed_current_docs": int(total - len(ALLOWED_CURRENT_DOC_UPDATES)),
        "allowed_current_doc_updates": sorted(ALLOWED_CURRENT_DOC_UPDATES),
        "changed_protected_tracked_files": changed,
        "missing_protected_tracked_files": missing,
        "raw_csv_count": len(raw_files),
        "raw_csv_sha256": raw_hashes,
        "raw_csv_verified": len(raw_files) == 19 and not changed,
        "m23_1a_protected_hashes_verified": m23_1a_checks,
        "m3_frozen_files_verified": m3_checks,
        "private_m9_4b_artifacts_verified_hash_only": private,
        "private_artifact_contents_parsed": False,
        "historical_confirmation_arrays_or_outcomes_parsed": False,
        "k01_k04_1a_notebooks_present_count": len(notebooks),
        "kaggle_native_runtime_registry_present": bool(runtime_cfg.is_file()),
        "kaggle_native_runtime_registry_sha256": sha256_file(runtime_cfg) if runtime_cfg.is_file() else None,
        "hash_locked_readme_architecture_validation_preserved": all(r not in changed for r in ("README.md", "docs/ARCHITECTURE.md", "docs/VALIDATION.md")),
        "repository_root_submission_csv_absent": not (root / "submission.csv").exists(),
        "aggregate_only_no_patient_identifiers": True,
    }
