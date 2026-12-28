"""M25B protected historical evidence and raw competition data audit."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

STARTING_CHECKPOINT = "a78784740e5b55786fe879f0346c4324b0296b56"
ALLOWED_CURRENT_DOCS = {
    "AGENTS.md",
    "docs/STATUS.md",
    "docs/EXPERIMENTS.md",
    "docs/DECISIONS.md",
    "docs/ROADMAP.md",
}
AUTHORIZED_TEST_INVENTORY_EXTENSIONS = {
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
}
EXPECTED_M9_4B_PRIVATE_HASHES = {
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
}
EXPECTED_M3_HASHES = {
    "configs/m3_validation.json": "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502",
    "reports/m3_fold_manifest.json": "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210",
    "reports/m3_robustness_protocol.json": "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d",
}
EXPECTED_THIRD_PARTY_SHA = "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"
M23_FOLD_CONFIG_SHA = "8e22ad3c095460a2df9a7bfcb311987ddbe81a38aa1d828b939802cde6a8f0eb"
M23_FINGERPRINT = "bd93c7ed3d7d9e3b21be35b6c14247ac2207a546d04f3e41435d797516d97a16"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git_show(repo_root: Path, rev_path: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", rev_path],
        capture_output=True, check=True,
    )
    return proc.stdout


def _git_tree_paths(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only", STARTING_CHECKPOINT],
        capture_output=True, text=True, check=True,
    )
    return [line for line in proc.stdout.splitlines() if line]


def _diff_added_removed(start_text: str, current_text: str) -> tuple[list[str], list[str]]:
    import difflib
    added: list[str] = []
    removed: list[str] = []
    for line in difflib.unified_diff(start_text.splitlines(), current_text.splitlines(), lineterm=""):
        if line.startswith("+++") or line.startswith("---") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added.append(line[1:].strip())
        elif line.startswith("-"):
            removed.append(line[1:].strip())
    return added, removed


def run_protected_audit(repo_root: str | Path = ".") -> dict[str, Any]:
    root = Path(repo_root).resolve()
    starting_paths = _git_tree_paths(root)
    protected_prefixes = ("configs/", "notebooks/", "reports/", "data/", "src/", "scripts/", "kaggle_datasets/", "other" )
    frozen_single = {
        "README.md", "docs/ARCHITECTURE.md", "docs/VALIDATION.md", ".gitignore", "pyproject.toml",
    }
    changed_protected: list[str] = []
    missing_protected: list[str] = []
    changed_allowed_docs: list[str] = []
    changed_authorized_test_extensions: list[str] = []
    unauthorized_test_changes: list[str] = []
    verified_count = 0
    verified_by_prefix: dict[str, int] = {}
    test_extension_validation: dict[str, Any] = {}
    for rel in starting_paths:
        if rel in ALLOWED_CURRENT_DOCS:
            old = _git_show(root, f"{STARTING_CHECKPOINT}:{rel}")
            if _sha256_bytes(old) != _sha256_file(root / rel):
                changed_allowed_docs.append(rel)
            continue
        if rel.startswith("tests/"):
            if rel in AUTHORIZED_TEST_INVENTORY_EXTENSIONS:
                old = _git_show(root, f"{STARTING_CHECKPOINT}:{rel}").decode("utf-8")
                cur = (root / rel).read_text(encoding="utf-8")
                added, removed = _diff_added_removed(old, cur)
                ok = bool(added) and all(a == '"k05_enhanced_three_family_ensemble.ipynb",' for a in added) and not removed
                test_extension_validation[rel] = {"only_authorized_inventory_line_added": ok, "added_lines": added, "removed_lines": removed}
                if ok:
                    changed_authorized_test_extensions.append(rel)
                else:
                    unauthorized_test_changes.append(rel)
            else:
                # Historical tests outside the authorized inventory extension must remain byte-identical.
                p = root / rel
                if not p.is_file():
                    missing_protected.append(rel)
                elif _sha256_file(p) != _sha256_bytes(_git_show(root, f"{STARTING_CHECKPOINT}:{rel}")):
                    changed_protected.append(rel)
            continue
        is_protected = rel.startswith(protected_prefixes) or rel in frozen_single
        if not is_protected:
            continue
        p = root / rel
        if not p.is_file():
            missing_protected.append(rel)
            continue
        old_sha = _sha256_bytes(_git_show(root, f"{STARTING_CHECKPOINT}:{rel}"))
        now_sha = _sha256_file(p)
        if now_sha != old_sha:
            changed_protected.append(rel)
        else:
            verified_count += 1
            prefix = rel.split("/")[0] + "/" if "/" in rel else rel
            verified_by_prefix[prefix] = verified_by_prefix.get(prefix, 0) + 1
    # Explicit protected sets / counts.
    raw_paths = [r for r in starting_paths if r.startswith("data/") and r.endswith(".csv")]
    raw_ok = all((root / r).is_file() and _sha256_file(root / r) == _sha256_bytes(_git_show(root, f"{STARTING_CHECKPOINT}:{r}")) for r in raw_paths)
    m3_ok = all((root / rel).is_file() and _sha256_file(root / rel) == expected for rel, expected in EXPECTED_M3_HASHES.items())
    m9_hashes = {}
    m9b_ok = True
    for rel, expected in sorted(EXPECTED_M9_4B_PRIVATE_HASHES.items()):
        p = root / rel
        if not p.is_file():
            m9b_ok = False
            m9_hashes[rel] = None
        else:
            actual = _sha256_file(p)
            m9_hashes[rel] = actual
            if actual != expected:
                m9b_ok = False
    # M23 private checkpoints: metadata-only verification (no private patient contents recorded).
    m23_files = sorted((root / "artifacts/m23").glob("m23-*/fold_*.json"))
    m23_ok = len(m23_files) == 15
    m23_hashes = []
    for p in m23_files:
        payload = json.loads(p.read_text(encoding="utf-8"))
        if payload.get("config_sha256") != M23_FOLD_CONFIG_SHA or payload.get("experiment_fingerprint") != M23_FINGERPRINT or payload.get("repeat_seed") is None or payload.get("outer_fold") is None:
            m23_ok = False
        m23_hashes.append(_sha256_file(p))
    m23_aggregate_sha = _sha256_bytes("\n".join(sorted(m23_hashes)).encode("utf-8")) if m23_hashes else None
    third_party = root / "other/day-99-a-second-opinion-beyond-0-73.ipynb"
    third_party_present = third_party.is_file()
    third_party_sha = _sha256_file(third_party) if third_party_present else None
    third_party_ok = third_party_present and third_party_sha == EXPECTED_THIRD_PARTY_SHA
    # Historical K01-K04.1a notebook/config/provenance/parity hashes are within tracked protected files above.
    explicit_historical = [
        r for r in starting_paths
        if (r.startswith("notebooks/") or r.startswith("configs/") or r.startswith("reports/")) and any(
            tag in r for tag in ("k01_", "k02_", "k03_", "k04", "K01_", "K02_", "K03_", "K04", "m3_", "M3_", "m9_4", "M9_4", "m10_", "M10_", "m11_", "M11_", "m12", "M12", "m13", "M13", "m14", "M14", "m15", "M15", "m16", "M16", "m17", "M17", "m18", "M18", "m19", "M19", "m20", "M20", "m21", "M21", "m22", "M22", "m23", "M23", "m24", "M24", "m25", "M25")
        )
    ]
    explicit_verified = sum(1 for r in explicit_historical if (root / r).is_file() and _sha256_file(root / r) == _sha256_bytes(_git_show(root, f"{STARTING_CHECKPOINT}:{r}")))
    no_root_submission = not (root / "submission.csv").exists()
    # Report m22/m23/m24 protected chain counts already verified through exact starting-tree hashes.
    m24_reports_count = sum(1 for r in starting_paths if r.startswith("reports/") and (r.startswith("m24a") or r.startswith("m24b") or r.startswith("M24")))
    m23_1_count = sum(1 for r in starting_paths if r.startswith("reports/") and (r.startswith("m23_1") or r.startswith("M23_1")))
    k01_k04_count = sum(1 for r in starting_paths if (r.startswith("notebooks/") or r.startswith("configs/") or r.startswith("reports/")) and any(tag in r for tag in ("k01_", "k02_", "k03_", "k04", "K01_", "K02_", "K03_", "K04")))
    status_ok = (
        not changed_protected
        and not missing_protected
        and not unauthorized_test_changes
        and all(v["only_authorized_inventory_line_added"] for v in test_extension_validation.values())
        and raw_ok and m3_ok and m9b_ok and m23_ok and third_party_ok and no_root_submission
    )
    report = {
        "schema_version": "k05-protected-evidence-audit-v1",
        "milestone": "M25B",
        "date": "2026-12-28",
        "status": "PASS" if status_ok else "FAIL",
        "starting_checkpoint": STARTING_CHECKPOINT,
        "protected_tracked_files_verified": verified_count,
        "protected_tracked_files_by_prefix": dict(sorted(verified_by_prefix.items())),
        "protected_tracked_files_changed": sorted(changed_protected),
        "protected_tracked_files_missing": sorted(missing_protected),
        "allowed_current_docs_modified": sorted(changed_allowed_docs),
        "authorized_test_inventory_extension_files": sorted(changed_authorized_test_extensions),
        "authorized_test_inventory_extension_validation": test_extension_validation,
        "unauthorized_test_changes": sorted(unauthorized_test_changes),
        "raw_csv_files_verified": len(raw_paths) if raw_ok else 0,
        "raw_csv_files_expected": 19,
        "raw_csv_hashes_unchanged": bool(raw_ok),
        "m3_frozen_files_verified": len(EXPECTED_M3_HASHES) if m3_ok else 0,
        "m3_hashes_unchanged": bool(m3_ok),
        "private_m9_4b_artifacts_verified_hash_only": 4 if m9b_ok else 0,
        "private_m9_4b_hashes": m9_hashes,
        "private_m9_4b_contents_parsed": False,
        "m23_private_checkpoints_verified": len(m23_files) if m23_ok else 0,
        "m23_private_checkpoints_config_fingerprint_verified": bool(m23_ok),
        "m23_private_checkpoints_aggregate_sha256": m23_aggregate_sha,
        "m23_private_checkpoint_contents_reported": False,
        "explicit_historical_k01_k04_m03_m09_m25_files_verified": explicit_verified,
        "historical_k01_k04_related_files_count": k01_k04_count,
        "m24a_m24b_protected_files_verified": m24_reports_count,
        "m23_1_m23_1a_protected_files_verified": m23_1_count,
        "hash_locked_readme_architecture_validation_unchanged": not any(r in changed_protected for r in ("README.md", "docs/ARCHITECTURE.md", "docs/VALIDATION.md")),
        "third_party_notebook_present": third_party_present,
        "third_party_notebook_unchanged": bool(third_party_ok),
        "third_party_notebook_sha256": third_party_sha,
        "repository_root_submission_csv_absent": no_root_submission,
        "historical_notebooks_k01_k04_1a_unchanged": not any(r.startswith("notebooks/") for r in changed_protected),
        "all_checks_passed": bool(status_ok),
        "aggregate_only_no_patient_identifiers": True,
    }
    return report
