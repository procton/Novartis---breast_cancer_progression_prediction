"""Versioned historical-snapshot verification and explicit migration ledger.

Historical manifests remain byte-immutable. This module separates two concepts:

* a historical manifest verifies the exact historical snapshot of its milestone;
* current repository files may evolve only through exact, explicit, documented
  migration entries recording old SHA-256, new SHA-256, category and rationale.

Old bytes are independently verified from the pinned Git commit
``MIGRATION_STARTING_CHECKPOINT``. There is no wildcard, prefix, directory-wide or
path-pattern acceptance.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

MIGRATION_STARTING_CHECKPOINT = "12961eab33c3e03a5dece59d91950e1f9dab9ade"
HISTORICAL_MIGRATION_PATH = "configs/m25r_3_historical_migration.json"
MIGRATION_SCHEMA = "m25r-3-historical-migration-v1"
MIGRATION_VERSION = "1"
MIGRATION_CATEGORIES = (
    "AUTHORIZED_DOCUMENT_UPDATE",
    "AUTHORIZED_VERIFICATION_SOURCE_MIGRATION",
    "AUTHORIZED_VERIFICATION_TEST_MIGRATION",
)
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_PATH_PREFIXES_BY_CATEGORY = {
    "AUTHORIZED_DOCUMENT_UPDATE": (
        "AGENTS.md",
        "README.md",
        "docs/",
    ),
    "AUTHORIZED_VERIFICATION_SOURCE_MIGRATION": (
        "src/novartis_pfs/",
        "scripts/",
    ),
    "AUTHORIZED_VERIFICATION_TEST_MIGRATION": (
        "tests/",
    ),
}
# Historical scientific/config/notebook/report/raw data bytes are never migratable here.
_FORBIDDEN_PREFIXES = (
    "data/",
    "configs/",
    "notebooks/",
    "reports/",
    "artifacts/",
    "kaggle_datasets/",
    "other/",
    ".git/",
    ".venv/",
)


class HistoricalMigrationError(ValueError):
    """Invalid or unauthorized historical verification migration."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _git_show_bytes(root: Path, revision: str, rel_path: str) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(root), "show", f"{revision}:{rel_path}"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise HistoricalMigrationError(
            f"Historical blob unavailable at {revision}:{rel_path} ({proc.stderr.decode('utf-8', 'replace').strip()[:160]})"
        )
    return proc.stdout


def _validate_relative_path(rel_path: Any, *, field: str = "path", forbid_protected: bool = False) -> str:
    if not isinstance(rel_path, str) or not rel_path:
        raise HistoricalMigrationError(f"{field} must be a non-empty string")
    if "\\" in rel_path or rel_path.startswith("/") or rel_path.strip() != rel_path:
        raise HistoricalMigrationError(f"Invalid relative path: {rel_path!r}")
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise HistoricalMigrationError(f"Unsafe relative path: {rel_path!r}")
    if rel_path.endswith("/"):
        raise HistoricalMigrationError(f"Directory-like path not allowed: {rel_path!r}")
    if forbid_protected and any(rel_path.startswith(prefix) for prefix in _FORBIDDEN_PREFIXES):
        raise HistoricalMigrationError(f"Protected path cannot be migrated: {rel_path}")
    return rel_path


def _validate_sha(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not _SHA_RE.fullmatch(value):
        raise HistoricalMigrationError(f"{field} must be a 64-character lowercase SHA-256")
    return value


def validate_migration_document(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise HistoricalMigrationError("Migration ledger must be a JSON object")
    if payload.get("schema_version") != MIGRATION_SCHEMA:
        raise HistoricalMigrationError("Unexpected migration schema_version")
    if str(payload.get("migration_version")) != MIGRATION_VERSION:
        raise HistoricalMigrationError("Unexpected migration_version")
    if payload.get("starting_checkpoint") != MIGRATION_STARTING_CHECKPOINT:
        raise HistoricalMigrationError("Unexpected pinned starting checkpoint")
    if payload.get("wildcard_acceptance") is not False:
        raise HistoricalMigrationError("wildcard_acceptance must be False")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise HistoricalMigrationError("Migration ledger requires a non-empty explicit entries list")
    seen: set[str] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise HistoricalMigrationError(f"Migration entry {idx} is not an object")
        required = {
            "path", "old_sha256", "new_sha256", "category", "rationale",
            "old_bytes_git_reference", "migration_record",
        }
        missing = sorted(required - set(entry))
        if missing:
            raise HistoricalMigrationError(f"Migration entry {idx} missing fields: {missing}")
        extra = sorted(set(entry) - required)
        if extra:
            raise HistoricalMigrationError(f"Migration entry {idx} has unexpected fields: {extra}")
        rel = _validate_relative_path(entry["path"], forbid_protected=True)
        if rel in seen:
            raise HistoricalMigrationError(f"Duplicate migration entry path: {rel}")
        seen.add(rel)
        old = _validate_sha(entry["old_sha256"], field=f"{rel}.old_sha256")
        new = _validate_sha(entry["new_sha256"], field=f"{rel}.new_sha256")
        if old == new:
            raise HistoricalMigrationError(f"Migration entry has identical old/new hashes: {rel}")
        category = entry["category"]
        if category not in MIGRATION_CATEGORIES:
            raise HistoricalMigrationError(f"Invalid migration category for {rel}: {category!r}")
        allowed_prefixes = _ALLOWED_PATH_PREFIXES_BY_CATEGORY[category]
        if not any(rel == pref or rel.startswith(pref) for pref in allowed_prefixes):
            raise HistoricalMigrationError(f"Path {rel} not allowed for migration category {category}")
        rationale = entry["rationale"]
        if not isinstance(rationale, str) or len(rationale.strip()) < 20:
            raise HistoricalMigrationError(f"Migration rationale missing/too short for {rel}")
        if not isinstance(entry["old_bytes_git_reference"], str) or entry["old_bytes_git_reference"] != f"{MIGRATION_STARTING_CHECKPOINT}:{rel}":
            raise HistoricalMigrationError(f"old_bytes_git_reference must pin the starting checkpoint path for {rel}")
        if entry["migration_record"] != "reports/m25r_3_historical_inventory_migration.json":
            raise HistoricalMigrationError(f"migration_record must reference the M25R.3 migration report for {rel}")
    return dict(payload)


def load_migration_registry(
    repo_root: str | Path = ".",
    migration_path: str | Path = HISTORICAL_MIGRATION_PATH,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    path = Path(migration_path)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise HistoricalMigrationError(f"Migration ledger missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HistoricalMigrationError(f"Invalid migration ledger JSON: {exc}") from exc
    return validate_migration_document(payload)


def migration_entries_by_path(repo_root: str | Path = ".") -> dict[str, dict[str, Any]]:
    payload = load_migration_registry(repo_root)
    return {e["path"]: e for e in payload["entries"]}


def verify_migration_registry(
    repo_root: str | Path = ".",
    *,
    verify_old_git_bytes: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    payload = load_migration_registry(root)
    records = []
    mismatches = []
    for entry in payload["entries"]:
        rel = entry["path"]
        p = root / rel
        live_sha = sha256_file(p) if p.is_file() and not p.is_symlink() else None
        old_ok = None
        if verify_old_git_bytes:
            try:
                old_bytes = _git_show_bytes(root, MIGRATION_STARTING_CHECKPOINT, rel)
                old_ok = sha256_bytes(old_bytes) == entry["old_sha256"]
            except HistoricalMigrationError:
                old_ok = False
        live_ok = live_sha == entry["new_sha256"]
        if old_ok is False or not live_ok:
            mismatches.append(rel)
        records.append({
            "path": rel,
            "category": entry["category"],
            "old_sha256": entry["old_sha256"],
            "new_sha256": entry["new_sha256"],
            "old_bytes_recoverable_from_pinned_git": old_ok,
            "live_new_sha256_matches": bool(live_ok),
            "rationale": entry["rationale"],
        })
    if mismatches:
        raise HistoricalMigrationError(
            f"Migration ledger verification failed for {len(mismatches)} entries: {mismatches[:5]}"
        )
    return {
        "schema_version": "m25r-3-migration-verification-v1",
        "status": "PASS",
        "starting_checkpoint": MIGRATION_STARTING_CHECKPOINT,
        "entry_count": len(records),
        "counts_by_category": {
            cat: sum(1 for r in records if r["category"] == cat) for cat in MIGRATION_CATEGORIES
        },
        "entries": records,
        "all_entries_within_allowlist": True,
        "wildcard_acceptance": False,
        "protected_scientific_evidence_modified_by_migration": False,
        "all_checks_passed": True,
    }


def historical_file_matches(
    repo_root: str | Path,
    rel_path: str,
    expected_sha256: str,
    *,
    entries: Mapping[str, Mapping[str, Any]] | None = None,
    verify_old_git_bytes: bool = True,
) -> bool:
    """Return True iff live bytes match historical expectation or exact migration.

    An exact migration requires: unchanged historical expected hash equals entry old
    hash, live current hash equals entry new hash, and (by default) old bytes
    independently recovered from the pinned Git checkpoint match the historical hash.
    """
    root = Path(repo_root).resolve()
    rel = _validate_relative_path(rel_path)
    expected = _validate_sha(expected_sha256, field=f"{rel}.expected_sha256")
    p = root / rel
    if not p.is_file() or p.is_symlink():
        return False
    actual = sha256_file(p)
    if actual == expected:
        return True
    if entries is None:
        entries = migration_entries_by_path(root)
    entry = entries.get(rel)
    if entry is None:
        return False
    if entry.get("old_sha256") != expected or entry.get("new_sha256") != actual:
        return False
    if verify_old_git_bytes:
        try:
            old_bytes = _git_show_bytes(root, MIGRATION_STARTING_CHECKPOINT, rel)
        except HistoricalMigrationError:
            return False
        if sha256_bytes(old_bytes) != expected:
            return False
    return True


def historical_manifest_matches(
    repo_root: str | Path,
    manifest: Mapping[str, str],
    *,
    entries: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    if entries is None:
        entries = migration_entries_by_path(root)
    mismatches: list[str] = []
    migrated: list[str] = []
    for rel, expected in manifest.items():
        if historical_file_matches(root, str(rel), str(expected), entries=entries):
            if sha256_file(root / str(rel)) != expected:
                migrated.append(str(rel))
        else:
            mismatches.append(str(rel))
    return {
        "verified_count": len(manifest),
        "mismatches": mismatches,
        "migrated_paths": sorted(migrated),
        "all_match": not mismatches,
    }


def verify_implementation_snapshot(
    repo_root: str | Path,
    frozen_files_sha256: Mapping[str, str],
    *,
    expected_combined_sha256: str | None = None,
    combined_sha256_from_old_files: str | None = None,
    entries: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[bool, list[str]]:
    """Verify a frozen implementation file map with explicit migration allowance."""
    root = Path(repo_root).resolve()
    if entries is None:
        entries = migration_entries_by_path(root)
    mismatches: list[str] = []
    for rel, expected in frozen_files_sha256.items():
        if not historical_file_matches(root, rel, expected, entries=entries):
            mismatches.append(rel)
    if expected_combined_sha256 is not None and combined_sha256_from_old_files is not None:
        if expected_combined_sha256 != combined_sha256_from_old_files:
            mismatches.append("<implementation_combined_sha256>")
    return not mismatches, mismatches


def historical_file_map_for_frozen_snapshot(
    repo_root: str | Path,
    current_files: Mapping[str, str],
    *,
    entries: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, str]:
    """Map current implementation file hashes to frozen historical hashes.

    Only files with an exact verified migration entry are mapped back to their
    recorded old hash; all other files must equal their current hash. Old bytes are
    independently verified from the pinned Git checkpoint by historical_file_matches.
    """
    root = Path(repo_root).resolve()
    if entries is None:
        entries = migration_entries_by_path(root)
    out: dict[str, str] = {}
    for rel, current_sha in current_files.items():
        entry = entries.get(rel)
        if entry is not None and entry.get("new_sha256") == current_sha:
            if not historical_file_matches(root, rel, entry["old_sha256"], entries=entries):
                raise HistoricalMigrationError(f"Migrated implementation file does not verify: {rel}")
            out[rel] = entry["old_sha256"]
        else:
            if not (root / rel).is_file() or sha256_file(root / rel) != current_sha:
                raise HistoricalMigrationError(f"Current implementation file hash mismatch: {rel}")
            out[rel] = current_sha
    return out


def historical_notebook_snapshot_from_checkpoint(
    repo_root: str | Path = ".",
    revision: str = "40d29ff05230d0acde62aa72571475976b098729",
    prefix: str = "notebooks/",
) -> list[str]:
    """Return sorted notebook paths present in a pinned historical Git revision."""
    root = Path(repo_root).resolve()
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", revision, "--", prefix],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise HistoricalMigrationError(
            f"Cannot read historical notebook snapshot at {revision}: {proc.stderr.strip()[:160]}"
        )
    return sorted(p for p in proc.stdout.splitlines() if p.endswith(".ipynb"))


def git_sha256_at_revision(repo_root: str | Path, revision: str, rel_path: str) -> str:
    root = Path(repo_root).resolve()
    return sha256_bytes(_git_show_bytes(root, revision, rel_path))
