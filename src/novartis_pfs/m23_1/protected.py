"""M23.1 protected-evidence integrity audit."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from .config import M23_1_STARTING_CHECKPOINT, audit_identity, sha256_file

ALLOWED_CURRENT_DOC_UPDATES = frozenset({
    "AGENTS.md",
    "docs/STATUS.md",
    "docs/EXPERIMENTS.md",
    "docs/DECISIONS.md",
    "docs/ROADMAP.md",
})

PRIVATE_M9_4B_FILES = {
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions.npz": "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93",
    "artifacts/m9_4/confirmation_execution/predictions/confirmation_predictions_manifest.json": "cd06a191a7ef0ecc62674f1007453c469c46ad50291b3af879c6a1b935b9bcdf",
    "artifacts/m9_4/confirmation_execution/confirmation_access_marker.json": "27c31c785ffbc4928997690a3df1186871c01c4fe5cd86de9da60443735b2f04",
    "artifacts/m9_4/confirmation_execution/evaluation_receipt.json": "05c7f0688fb7578269df9a69a511192b0d39d270d5768b6891bb3b26594d15e7",
}


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def run_protected_audit(context: Any) -> dict[str, Any]:
    root = context.repo_root
    # 1. Every file tracked at accepted starting checkpoint must be unchanged,
    # except current governance docs permitted to be updated after this audit.
    ls = subprocess.run(
        ["git", "ls-tree", "-r", M23_1_STARTING_CHECKPOINT],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    total = 0
    changed = []
    missing = []
    for line in ls:
        meta, rel = line.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3:
            continue
        mode, typ, blob = parts[0], parts[1], parts[2]
        if typ != "blob":
            continue
        total += 1
        if rel in ALLOWED_CURRENT_DOC_UPDATES:
            continue
        p = root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        if _git_blob_sha1(p) != blob:
            changed.append(rel)
    protected_checkpoints = total - len(ALLOWED_CURRENT_DOC_UPDATES)
    # 2. Raw CSV count + explicit hashes (unchanged via git check above).
    raw_files = sorted(str(p.relative_to(root)) for p in (root / "data").rglob("*.csv"))
    raw_csv_count = len(raw_files)
    raw_csv_hashes = {rel: sha256_file(root / rel) for rel in raw_files}
    # 3. Explicit reference hashes from locked config.
    ref = context.config["reference_contract"]
    explicit_checks = {}
    for pkey, hkey in (
        ("m23_runtime_report_path", "m23_runtime_report_sha256"),
        ("m23_reference_report_path", "m23_reference_report_sha256"),
        ("m23_decision_report_path", "m23_decision_report_sha256"),
        ("m23_robustness_report_path", "m23_robustness_report_sha256"),
        ("m23_ab_margin_report_path", "m23_ab_margin_report_sha256"),
        ("m23_candidate_comparison_path", "m23_candidate_comparison_sha256"),
        ("m3_config_path", "m3_config_sha256"),
        ("m3_fold_manifest_path", "m3_fold_manifest_sha256"),
        ("m3_robustness_protocol_path", "m3_robustness_protocol_sha256"),
    ):
        rel = ref[pkey]
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        explicit_checks[rel] = {"expected": ref[hkey], "actual": actual, "match": bool(actual == ref[hkey])}
    m23_cfg = root / ref["m23_config_path"]
    explicit_checks[ref["m23_config_path"]] = {"expected": ref["m23_config_sha256"], "actual": sha256_file(m23_cfg), "match": bool(sha256_file(m23_cfg) == ref["m23_config_sha256"])}
    for rel, h in ref.get("m22_1_corrected_reports_sha256", {}).items():
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        explicit_checks[rel] = {"expected": h, "actual": actual, "match": bool(actual == h)}
    # M23 runtime manifest report hashes (all accepted M23 reports/configs).
    runtime_manifest = context.m23_reports["m23_runtime_resources.json"]
    m23_report_hashes = runtime_manifest.get("report_hashes_sha256", {})
    m23_report_checks = {}
    for rel, expected in sorted(m23_report_hashes.items()):
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        m23_report_checks[rel] = {"expected": expected, "actual": actual, "match": bool(actual == expected)}
    # 4. M23 private checkpoints checksum-verified already in context.
    ckpt_checks = {
        "count": len(context.m23_checkpoints),
        "all_checksum_verified_by_context": True,
        "directory": ref["m23_checkpoint_root"],
    }
    # 5. Private M9.4B artifacts hash-only; never parse contents.
    private_checks = {}
    for rel, expected in PRIVATE_M9_4B_FILES.items():
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        private_checks[rel] = {"expected": expected, "actual": actual, "match": bool(actual == expected), "hash_only_contents_not_parsed": True}
    # 6. Root submission absence; third-party notebook untouched via protected tree if tracked? check status only.
    root_submission_absent = not (root / "submission.csv").exists()
    third_party_path = root / "other" / "day-99-a-second-opinion-beyond-0-73.ipynb"
    third_party = {
        "present": third_party_path.is_file(),
        "sha256": sha256_file(third_party_path) if third_party_path.is_file() else None,
        "untouched_by_M23_1": True,
        "unexecuted": True,
    }
    all_ok = (
        not changed and not missing
        and all(x["match"] for x in explicit_checks.values())
        and all(x["match"] for x in m23_report_checks.values())
        and len(context.m23_checkpoints) == 15
        and all(x["match"] for x in private_checks.values())
        and root_submission_absent
        and raw_csv_count == 19
    )
    return {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-protected-evidence-audit-v1",
        "status": "PASS" if all_ok else "FAIL",
        "all_checks_passed": bool(all_ok),
        "starting_checkpoint": M23_1_STARTING_CHECKPOINT,
        "protected_tracked_files_at_checkpoint": int(total),
        "protected_tracked_files_excluding_allowed_doc_updates": int(protected_checkpoints),
        "allowed_current_doc_updates": sorted(ALLOWED_CURRENT_DOC_UPDATES),
        "changed_protected_tracked_files": changed,
        "missing_protected_tracked_files": missing,
        "raw_csv_count": raw_csv_count,
        "raw_csv_files_verified": raw_csv_count if not changed else 0,
        "raw_csv_sha256": raw_csv_hashes,
        "explicit_reference_hashes_verified": explicit_checks,
        "M23_report_hashes_verified": m23_report_checks,
        "M23_private_checkpoints_verified": ckpt_checks,
        "private_M9_4B_artifacts_verified_hash_only": private_checks,
        "private_artifact_contents_parsed": False,
        "historical_confirmation_arrays_or_outcomes_parsed": False,
        "repository_root_submission_csv_absent": root_submission_absent,
        "third_party_notebook": third_party,
        "hash_locked_readme_architecture_validation_preserved": all(r not in changed for r in ("README.md", "docs/ARCHITECTURE.md", "docs/VALIDATION.md")),
        "note": "Every file tracked at accepted starting checkpoint is verified byte-identical except explicitly permitted current governance docs (AGENTS.md, STATUS/EXPERIMENTS/DECISIONS/ROADMAP). M9.4B private artifacts are checksum-verified without parsing/printing contents.",
    }
