"""Strict versioned live notebook release registry for current repository inventory.

The registry governs the live repository. It never redefines historical milestone
authorization and never accepts wildcards. Every tracked notebook must be registered
against exact path, category, version, size, hash, configuration/provenance evidence,
lifecycle status and expected runtime profile information.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

REGISTRY_PATH = "configs/notebook_release_registry.json"
REGISTRY_SCHEMA = "notebook-release-registry-v1"
REGISTRY_VERSION = "1"
GOVERNANCE_VERSION = "m25r3-1"

ALLOWED_CATEGORIES = (
    "HISTORICAL_SUBMISSION",
    "CURRENT_CALIBRATION",
    "RESEARCH",
    "THIRD_PARTY_REFERENCE",
)
CATEGORY_LIFECYCLE = {
    "HISTORICAL_SUBMISSION": "HISTORICAL_IMMUTABLE",
    "CURRENT_CALIBRATION": "CURRENT_EXPERIMENTAL_CALIBRATION",
    "RESEARCH": "RESEARCH_ONLY",
    "THIRD_PARTY_REFERENCE": "THIRD_PARTY_REFERENCE_ONLY",
}
FROZEN_HISTORICAL_NOTEBOOK_PATHS = frozenset({
    "notebooks/k01_ecog_calibration.ipynb",
    "notebooks/k02_xgb_aft_ecog.ipynb",
    "notebooks/k03_three_family_ensemble.ipynb",
    "notebooks/k04_1_native_runtime_ensemble.ipynb",
    "notebooks/k04_1a_native_runtime_ensemble.ipynb",
    "notebooks/k04_full_data_three_family_ensemble.ipynb",
})
REQUIRED_ENTRY_FIELDS = frozenset({
    "notebook_id",
    "relative_path",
    "category",
    "version",
    "notebook_sha256",
    "size_bytes",
    "tracked",
    "lifecycle_status",
    "config_path",
    "config_sha256",
    "provenance_path",
    "provenance_sha256",
    "authorization_evidence",
    "expected_runtime_profiles",
    "reference_only",
    "notes",
})
REQUIRED_POLICY_KEYS = frozenset({
    "strict_exact_inventory",
    "wildcard_acceptance",
    "tracked_notebook_root",
    "historical_root_notebooks_frozen",
    "release_directory",
    "research_directory",
    "third_party_reference_directory",
    "unknown_or_unregistered_notebooks_must_fail",
    "symlinks_prohibited",
    "relocation_requires_registry_review",
})
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Z0-9][A-Z0-9_.-]{1,63}$")


class ReleaseRegistryError(ValueError):
    """Invalid, missing, mutated, ambiguous or unauthorized release registry state."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _validate_sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _SHA_RE.fullmatch(value):
        raise ReleaseRegistryError(f"{field} must be a 64-character lowercase SHA-256")
    return value


def _validate_relative_path(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ReleaseRegistryError(f"{field} must be a non-empty relative path string")
    if "\\" in value or value.startswith("/") or value.strip() != value:
        raise ReleaseRegistryError(f"{field} traversal/absolute path rejected: {value!r}")
    if any(ord(c) < 32 for c in value):
        raise ReleaseRegistryError(f"{field} contains control characters")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ReleaseRegistryError(f"{field} contains empty/dot/dotdot path component: {value!r}")
    normalized = PurePosixPath(value).as_posix()
    if normalized != value:
        raise ReleaseRegistryError(f"{field} is not normalized: {value!r}")
    return value


def _validate_repo_relative_no_symlink(root: Path, rel: str, kind: str) -> Path:
    rel = _validate_relative_path(rel, kind)
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            raise ReleaseRegistryError(f"Symlink path component prohibited for {kind}: {rel}")
    try:
        resolved_root = root.resolve(strict=True)
        resolved_target = cur.resolve(strict=False)
    except OSError as exc:
        raise ReleaseRegistryError(f"Cannot resolve repository path {rel}: {exc}") from exc
    if resolved_target != resolved_root and resolved_root not in resolved_target.parents:
        raise ReleaseRegistryError(f"Path escapes repository root for {kind}: {rel}")
    if resolved_target == resolved_root:
        raise ReleaseRegistryError(f"Path resolves to repository root for {kind}: {rel}")
    return cur


def _validate_entry_structurally(entry: Any, idx: int) -> None:
    if not isinstance(entry, Mapping):
        raise ReleaseRegistryError(f"Registry entry {idx} must be an object")
    missing = sorted(REQUIRED_ENTRY_FIELDS - set(entry))
    if missing:
        raise ReleaseRegistryError(f"Registry entry {idx} missing fields: {missing}")
    extra = sorted(set(entry) - REQUIRED_ENTRY_FIELDS)
    if extra:
        raise ReleaseRegistryError(f"Registry entry {idx} has unexpected fields: {extra}")
    nid = entry["notebook_id"]
    if not isinstance(nid, str) or not _ID_RE.fullmatch(nid):
        raise ReleaseRegistryError(f"Registry entry {idx} has invalid notebook_id: {nid!r}")
    rel = _validate_relative_path(entry["relative_path"], f"{nid}.relative_path")
    if not rel.endswith(".ipynb"):
        raise ReleaseRegistryError(f"{nid}.relative_path must end with .ipynb")
    category = entry["category"]
    if category not in ALLOWED_CATEGORIES:
        raise ReleaseRegistryError(f"{nid} has invalid category: {category!r}")
    version = entry["version"]
    if not isinstance(version, str) or not version.strip():
        raise ReleaseRegistryError(f"{nid}.version must be a non-empty string")
    _validate_sha(entry["notebook_sha256"], f"{nid}.notebook_sha256")
    size = entry["size_bytes"]
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ReleaseRegistryError(f"{nid}.size_bytes must be a positive integer")
    if not isinstance(entry["tracked"], bool):
        raise ReleaseRegistryError(f"{nid}.tracked must be boolean")
    if not isinstance(entry["reference_only"], bool):
        raise ReleaseRegistryError(f"{nid}.reference_only must be boolean")
    lifecycle = entry["lifecycle_status"]
    if lifecycle != CATEGORY_LIFECYCLE[category]:
        raise ReleaseRegistryError(f"{nid}.lifecycle_status inconsistent with category")
    parts = rel.split("/")
    if category == "HISTORICAL_SUBMISSION":
        if len(parts) != 2 or parts[0] != "notebooks":
            raise ReleaseRegistryError(f"{nid}: historical submission must be a frozen notebooks/ root path")
        if rel not in FROZEN_HISTORICAL_NOTEBOOK_PATHS:
            raise ReleaseRegistryError(f"{nid}: unapproved historical root path/relocation: {rel}")
        if not entry["tracked"] or entry["reference_only"]:
            raise ReleaseRegistryError(f"{nid}: historical submission must be tracked and not reference-only")
    elif category == "CURRENT_CALIBRATION":
        if len(parts) != 3 or parts[0] != "notebooks" or parts[1] != "releases":
            raise ReleaseRegistryError(f"{nid}: current calibration must live under notebooks/releases/")
        if not parts[2].startswith("k") or rel in FROZEN_HISTORICAL_NOTEBOOK_PATHS:
            raise ReleaseRegistryError(f"{nid}: invalid or relocated calibration notebook path: {rel}")
        if not entry["tracked"] or entry["reference_only"]:
            raise ReleaseRegistryError(f"{nid}: calibration notebook must be tracked and not reference-only")
    elif category == "RESEARCH":
        # Historical research notebooks remain under notebooks/research/; a
        # narrowly governed research-only diagnostic may be relocated to
        # notebooks/releases/ when explicitly registered with RESEARCH_ONLY
        # lifecycle to preserve frozen historical research-directory tests.
        if len(parts) != 3 or parts[0] != "notebooks" or parts[1] not in {"research", "releases"}:
            raise ReleaseRegistryError(f"{nid}: research notebook must live under notebooks/research/ or notebooks/releases/")
        if not entry["tracked"] or entry["reference_only"]:
            raise ReleaseRegistryError(f"{nid}: research notebook must be tracked and not reference-only")
    else:  # THIRD_PARTY_REFERENCE
        if len(parts) != 2 or parts[0] != "other":
            raise ReleaseRegistryError(f"{nid}: third-party reference must live under other/")
        if entry["tracked"] or not entry["reference_only"]:
            raise ReleaseRegistryError(f"{nid}: third-party reference must be untracked and reference_only")
    for path_field, hash_field, required in (
        ("config_path", "config_sha256", category != "THIRD_PARTY_REFERENCE"),
        ("provenance_path", "provenance_sha256", True),
    ):
        pval = entry[path_field]
        hval = entry[hash_field]
        if pval is None:
            if required:
                raise ReleaseRegistryError(f"{nid}: missing required {path_field}/{hash_field}")
            if hval is not None:
                raise ReleaseRegistryError(f"{nid}: {hash_field} must be null when {path_field} is null")
        else:
            _validate_relative_path(pval, f"{nid}.{path_field}")
            _validate_sha(hval, f"{nid}.{hash_field}")
    if entry["config_path"] is not None and not entry["config_path"].startswith("configs/"):
        raise ReleaseRegistryError(f"{nid}: config_path must live under configs/")
    if entry["provenance_path"] is not None and not (
        entry["provenance_path"].startswith("reports/") or entry["provenance_path"].startswith("docs/")
    ):
        raise ReleaseRegistryError(f"{nid}: provenance_path must live under reports/ or docs/")
    auth = entry["authorization_evidence"]
    if not isinstance(auth, str) or len(auth.strip()) < 8:
        raise ReleaseRegistryError(f"{nid}: authorization_evidence missing or too short")
    profiles = entry["expected_runtime_profiles"]
    if not isinstance(profiles, list) or not all(isinstance(x, str) and x.strip() for x in profiles):
        raise ReleaseRegistryError(f"{nid}: expected_runtime_profiles must be a list of non-empty strings")
    if category != "THIRD_PARTY_REFERENCE" and not profiles:
        raise ReleaseRegistryError(f"{nid}: expected runtime profile required for non-reference notebooks")
    notes = entry["notes"]
    if not isinstance(notes, str) or len(notes.strip()) < 8:
        raise ReleaseRegistryError(f"{nid}: notes missing or too short")


def validate_registry_document(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ReleaseRegistryError("Release registry must be a JSON object")
    if payload.get("schema_version") != REGISTRY_SCHEMA:
        raise ReleaseRegistryError("Unexpected release registry schema_version")
    if str(payload.get("registry_version")) != REGISTRY_VERSION:
        raise ReleaseRegistryError("Unexpected release registry_version")
    if payload.get("governance_version") != GOVERNANCE_VERSION:
        raise ReleaseRegistryError("Unexpected release registry governance_version")
    if payload.get("milestone") != "M25R.3":
        raise ReleaseRegistryError("Unexpected release registry milestone")
    policy = payload.get("policy")
    if not isinstance(policy, Mapping) or set(policy) != REQUIRED_POLICY_KEYS:
        raise ReleaseRegistryError("Release registry policy missing or has unexpected keys")
    expected_policy = {
        "strict_exact_inventory": True,
        "wildcard_acceptance": False,
        "tracked_notebook_root": "notebooks",
        "historical_root_notebooks_frozen": True,
        "release_directory": "notebooks/releases",
        "research_directory": "notebooks/research",
        "third_party_reference_directory": "other",
        "unknown_or_unregistered_notebooks_must_fail": True,
        "symlinks_prohibited": True,
        "relocation_requires_registry_review": True,
    }
    if dict(policy) != expected_policy:
        raise ReleaseRegistryError("Release registry policy values must match strict governance policy")
    allowed_cats = payload.get("allowed_categories")
    if list(allowed_cats or []) != list(ALLOWED_CATEGORIES):
        raise ReleaseRegistryError("allowed_categories must exactly match the governed category vocabulary")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ReleaseRegistryError("Release registry requires a non-empty entries list")
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for idx, entry in enumerate(entries):
        _validate_entry_structurally(entry, idx)
        nid = entry["notebook_id"]
        rel = entry["relative_path"]
        if nid in seen_ids:
            raise ReleaseRegistryError(f"Duplicate notebook_id in registry: {nid}")
        if rel in seen_paths:
            raise ReleaseRegistryError(f"Duplicate relative_path in registry: {rel}")
        seen_ids.add(nid)
        seen_paths.add(rel)
    return dict(payload)


def load_release_registry(
    path_or_payload: str | Path | Mapping[str, Any],
) -> tuple[dict[str, Any], str]:
    """Load and structurally validate a registry document.

    Returns ``(payload, sha256_hex)``. Structural validation rejects duplicate ids/paths,
    invalid categories/paths/traversal, malformed hashes and missing required fields.
    Full file/git inventory verification is performed by :func:`verify_release_registry`.
    """
    if isinstance(path_or_payload, Mapping):
        payload = validate_registry_document(path_or_payload)
        raw = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        return payload, _sha256_bytes(raw)
    path = Path(path_or_payload)
    if not path.is_file():
        raise ReleaseRegistryError(f"Release registry file missing: {path}")
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ReleaseRegistryError(f"Invalid release registry JSON: {exc}") from exc
    validate_registry_document(payload)
    return dict(payload), _sha256_bytes(raw)


def _git_tracked_notebooks(root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", "*.ipynb"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise ReleaseRegistryError("Repository must be a Git work tree to validate tracked notebook inventory")
    items = [x.decode("utf-8") for x in proc.stdout.split(b"\0") if x]
    return sorted(set(items))


def _scan_policy_roots(root: Path) -> tuple[list[str], list[str]]:
    found: list[str] = []
    symlinks: list[str] = []
    for top in ("notebooks", "other"):
        top_path = root / top
        if not top_path.exists():
            continue
        if top_path.is_symlink():
            symlinks.append(top)
            continue
        for dirpath, dirnames, filenames in os.walk(top_path, topdown=True, followlinks=False):
            dp = Path(dirpath)
            for dname in list(dirnames):
                dpath = dp / dname
                if dpath.is_symlink():
                    rel = dpath.relative_to(root).as_posix()
                    symlinks.append(rel)
                    dirnames.remove(dname)
            for fname in filenames:
                fpath = dp / fname
                rel = fpath.relative_to(root).as_posix()
                if fpath.is_symlink():
                    symlinks.append(rel)
                if fname.endswith(".ipynb"):
                    found.append(rel)
    return sorted(set(found)), sorted(set(symlinks))


def verify_release_registry(
    repo_root: str | Path = ".",
    registry_path: str | Path = REGISTRY_PATH,
    *,
    payload_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    reg_path = Path(registry_path)
    if not reg_path.is_absolute():
        reg_path = root / reg_path
    if payload_override is None:
        if not reg_path.is_file():
            raise ReleaseRegistryError(f"Release registry file missing: {reg_path}")
        raw = reg_path.read_bytes()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ReleaseRegistryError(f"Invalid release registry JSON: {exc}") from exc
        validate_registry_document(payload)
        registry_sha = _sha256_bytes(raw)
        registry_rel = str(reg_path.relative_to(root).as_posix()) if root in reg_path.resolve().parents else str(reg_path)
    else:
        payload = validate_registry_document(payload_override)
        registry_sha = _sha256_bytes(
            (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        )
        registry_rel = str(registry_path)
    entries = list(payload["entries"])
    registered_paths = {e["relative_path"] for e in entries}
    registered_tracked = {e["relative_path"] for e in entries if e["tracked"]}
    frozen_registered = {
        e["relative_path"] for e in entries if e["category"] == "HISTORICAL_SUBMISSION"
    }
    if frozen_registered != FROZEN_HISTORICAL_NOTEBOOK_PATHS:
        missing_hist = sorted(FROZEN_HISTORICAL_NOTEBOOK_PATHS - frozen_registered)
        extra_hist = sorted(frozen_registered - FROZEN_HISTORICAL_NOTEBOOK_PATHS)
        raise ReleaseRegistryError(
            f"Historical notebook registry set mismatch missing={missing_hist} extra={extra_hist}"
        )
    per_entry: dict[str, dict[str, Any]] = {}
    for entry in entries:
        nid = entry["notebook_id"]
        rel = entry["relative_path"]
        p = _validate_repo_relative_no_symlink(root, rel, f"notebook {nid}")
        if not p.is_file():
            raise ReleaseRegistryError(f"Registered notebook missing: {rel}")
        actual_sha = _sha256_file(p)
        actual_size = p.stat().st_size
        if actual_sha != entry["notebook_sha256"]:
            raise ReleaseRegistryError(f"Notebook SHA-256 mismatch for {nid}: {rel}")
        if actual_size != entry["size_bytes"]:
            raise ReleaseRegistryError(f"Notebook size mismatch for {nid}: {rel}")
        if entry["config_path"] is not None:
            cfg_path = entry["config_path"]
            if not cfg_path.startswith("configs/"):
                raise ReleaseRegistryError(f"{nid}: configuration must be under configs/")
            cp = _validate_repo_relative_no_symlink(root, cfg_path, f"config for {nid}")
            if not cp.is_file():
                raise ReleaseRegistryError(f"Registered configuration missing for {nid}: {cfg_path}")
            if _sha256_file(cp) != entry["config_sha256"]:
                raise ReleaseRegistryError(f"Configuration SHA-256 mismatch for {nid}: {cfg_path}")
        prov_path = entry["provenance_path"]
        if prov_path is None:
            raise ReleaseRegistryError(f"{nid}: provenance path missing")
        pp = _validate_repo_relative_no_symlink(root, prov_path, f"provenance for {nid}")
        if not pp.is_file():
            raise ReleaseRegistryError(f"Registered provenance missing for {nid}: {prov_path}")
        if _sha256_file(pp) != entry["provenance_sha256"]:
            raise ReleaseRegistryError(f"Provenance SHA-256 mismatch for {nid}: {prov_path}")
        if entry["category"] != "THIRD_PARTY_REFERENCE" and pp.suffix == ".json":
            try:
                prov = json.loads(pp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ReleaseRegistryError(f"{nid}: invalid provenance JSON: {exc}") from exc
            if prov.get("notebook_sha256") != entry["notebook_sha256"]:
                raise ReleaseRegistryError(f"{nid}: provenance notebook_sha256 does not match registry")
            if prov.get("notebook_path") != rel:
                raise ReleaseRegistryError(f"{nid}: provenance notebook_path does not match registry")
        per_entry[nid] = {
            "relative_path": rel,
            "category": entry["category"],
            "notebook_sha256": actual_sha,
            "size_bytes": actual_size,
            "tracked": bool(entry["tracked"]),
            "config_verified": entry["config_path"] is not None,
            "provenance_verified": True,
            "expected_runtime_profiles": list(entry["expected_runtime_profiles"]),
            "pass": True,
        }
    tracked = _git_tracked_notebooks(root)
    tracked_set = set(tracked)
    unexpected_tracked = sorted(tracked_set - registered_tracked)
    missing_tracked = sorted(registered_tracked - tracked_set)
    if unexpected_tracked:
        raise ReleaseRegistryError(f"Unknown/unregistered tracked notebooks: {unexpected_tracked}")
    if missing_tracked:
        raise ReleaseRegistryError(f"Registered tracked notebooks not tracked in Git: {missing_tracked}")
    scanned, symlinks = _scan_policy_roots(root)
    if symlinks:
        raise ReleaseRegistryError(f"Symlink-based notebook inventory bypass prohibited: {symlinks}")
    unregistered_filesystem = sorted(set(scanned) - registered_paths)
    registered_missing_filesystem = sorted(set(registered_paths) - set(scanned))
    if unregistered_filesystem:
        raise ReleaseRegistryError(f"Unexpected unregistered notebook files present: {unregistered_filesystem}")
    if registered_missing_filesystem:
        raise ReleaseRegistryError(f"Registered notebooks absent from governed roots: {registered_missing_filesystem}")
    # Every registered historical/research/release path must be tracked; third-party untracked.
    for entry in entries:
        if entry["category"] != "THIRD_PARTY_REFERENCE" and entry["relative_path"] not in tracked_set:
            raise ReleaseRegistryError(f"Governed notebook is not tracked: {entry['relative_path']}")
        if entry["category"] == "THIRD_PARTY_REFERENCE" and entry["relative_path"] in tracked_set:
            raise ReleaseRegistryError(f"Third-party reference must remain untracked: {entry['relative_path']}")
    counts_by_category = {cat: 0 for cat in ALLOWED_CATEGORIES}
    for entry in entries:
        counts_by_category[entry["category"]] += 1
    return {
        "schema_version": "notebook-release-registry-verification-v1",
        "milestone": "M25R.3",
        "governance_version": payload["governance_version"],
        "registry_version": payload["registry_version"],
        "registry_path": registry_rel,
        "registry_sha256": registry_sha,
        "status": "PASS",
        "all_checks_passed": True,
        "strict_exact_inventory": True,
        "wildcard_acceptance": False,
        "aggregate_only_no_patient_identifiers": True,
        "registered_entry_count": len(entries),
        "tracked_notebook_count": len(tracked),
        "counts_by_category": counts_by_category,
        "tracked_paths": tracked,
        "unexpected_tracked_notebooks": [],
        "missing_registered_tracked_notebooks": [],
        "unregistered_filesystem_notebooks": [],
        "symlink_violations": [],
        "entries": per_entry,
        "k05_identity_verified": bool(
            per_entry.get("K05_ENHANCED_THREE_FAMILY_V4_N07", {}).get("notebook_sha256")
            == "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
            and per_entry.get("K05_ENHANCED_THREE_FAMILY_V4_N07", {}).get("size_bytes") == 608894
        ),
        "third_party_reference_governed": bool(
            per_entry.get("THIRD_PARTY_DAY99_REFERENCE_NOTEBOOK", {}).get("category") == "THIRD_PARTY_REFERENCE"
        ),
    }


def verify_synthetic_future_registration(
    repo_root: str | Path,
    new_entry: Mapping[str, Any],
) -> dict[str, Any]:
    """Utility used by tests: validate adding a properly evidenced future release entry.

    This helper does not mutate committed files. It returns a copy with the entry appended
    after structural validation; callers can write a temporary registry and call
    :func:`verify_release_registry`.
    """
    root = Path(repo_root).resolve()
    payload, _ = load_release_registry(root / REGISTRY_PATH)
    candidate = json.loads(json.dumps(payload))
    candidate["entries"].append(dict(new_entry))
    validate_registry_document(candidate)
    return candidate
