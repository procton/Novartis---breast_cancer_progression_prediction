"""Exact-path authorization and integrity verification for the M26X independent audit.

The Owner-authorized M26X.1 publication scope preserves the 37 original independent
review artifacts byte-for-byte. This module intentionally authorizes only the exact
registered paths in the authoritative manifest; it never accepts arbitrary paths by
prefix, wildcard, symlink, relocated copy, or unregistered extension.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

M26X_AUDIT_IDENTIFIER = "M26X"
M26X_AUTHORIZED_MANIFEST_PATH = "docs/governance/m26x_authorized_artifacts.json"
M26X_MANIFEST_SCHEMA = "m26x-authorized-artifacts-v1"
M26X_STARTING_GIT_SHA = "1e619bcdaa8fe322e160eb54a17885f44cfcbf02"
M26X_EXPECTED_ARTIFACT_COUNT = 37
M26X_FROZEN_PHASE1_PATH = "reports/m26x/01_independent_first_principles.md"
M26X_FROZEN_PHASE1_SHA256 = "a6e0097019c578a5f1c9556b900215019c0cea08afdf69e0c4b94797a59781ca"
M26X_PRINCIPAL_REPORT_PATH = "reports/M26X_independent_grand_challenge_review.md"
M26X_PRINCIPAL_REPORT_SHA256 = "284a08f6805f499a8407f6d7c003a8b4c2dc28725138dbdde00efde6340059ae"
M26X_RECOMMENDED_EXPERIMENT_PATH = "reports/m26x/RECOMMENDED_NEXT_EXPERIMENT.md"
M26X_RECOMMENDED_EXPERIMENT_SHA256 = "11716046e25e32ca08282a7214836ec1577afb312ecbbeb87929e25ab814ce7a"
M26X_CHECKSUM_METADATA_PATH = "reports/m26x/01_independent_first_principles.sha256"
M26X_AGGREGATE_CSV_PATHS = ("reports/m26x/03_historical_experiment_reassessment.csv",)

CATEGORY_ALLOWED_SUFFIX = {
    "principal_review_report": ".md",
    "frozen_phase1_report": ".md",
    "checksum_metadata": ".sha256",
    "aggregate_csv": ".csv",
    "independent_numerical_evidence": ".json",
    "diagnostic_registration": ".json",
    "audit_registry_json": ".json",
    "diagnostic_source_code": ".py",
    "recommended_experiment_proposal": ".md",
    "audit_markdown_report": ".md",
}
PROHIBITED_ARTIFACT_SUFFIXES = (
    ".ipynb", ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".parquet",
    ".feather", ".zip", ".gz", ".tar", ".bin", ".so", ".dll", ".exe",
    ".pyc", ".npz", ".npy", ".onnx", ".pt", ".pth", ".safetensors",
)
# Historical raw/private locations are never valid M26X audit artifact paths.
FORBIDDEN_PATH_PREFIXES = (
    "data/", "notebooks/", "artifacts/", "experiments/", "kaggle_datasets/",
    "other/", ".git/", ".venv/", "submissions/",
)
_REQUIRED_TOP_LEVEL_FIELDS = frozenset({
    "schema_version",
    "audit_identifier",
    "starting_git_sha",
    "expected_artifact_count",
    "frozen_phase1",
    "principal_report",
    "recommended_next_experiment",
    "owner_authorization_scope",
    "artifacts",
})
_REQUIRED_ARTIFACT_FIELDS = frozenset({
    "relative_path",
    "sha256",
    "size_bytes",
    "category",
})
_SHA_HEX = frozenset("0123456789abcdef")


class M26XAuthorizationError(ValueError):
    """Invalid M26X manifest or artifact authorization input."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_sha(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in _SHA_HEX for c in value):
        raise M26XAuthorizationError(f"{field} must be a 64-character lowercase SHA-256")
    return value


def _validate_relative_path(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise M26XAuthorizationError(f"{field} must be a non-empty relative path")
    if "\\" in value or value.startswith("/") or value.strip() != value:
        raise M26XAuthorizationError(f"{field} contains traversal, absolute or padded path: {value!r}")
    if any(ord(c) < 32 for c in value):
        raise M26XAuthorizationError(f"{field} contains control characters: {value!r}")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise M26XAuthorizationError(f"{field} contains unsafe path component: {value!r}")
    if value.endswith("/"):
        raise M26XAuthorizationError(f"{field} must name a file: {value!r}")
    if any(value.startswith(prefix) for prefix in FORBIDDEN_PATH_PREFIXES):
        raise M26XAuthorizationError(f"{field} targets forbidden location: {value!r}")
    if not (value == M26X_PRINCIPAL_REPORT_PATH or value.startswith("reports/m26x/")):
        raise M26XAuthorizationError(f"{field} is outside the authorized M26X audit locations: {value!r}")
    if value.lower().endswith(PROHIBITED_ARTIFACT_SUFFIXES):
        raise M26XAuthorizationError(f"{field} uses prohibited binary/notebook suffix: {value!r}")
    return value


def _validate_reference_block(payload: Any, field: str) -> dict[str, str]:
    if not isinstance(payload, Mapping) or set(payload) != {"path", "sha256"}:
        raise M26XAuthorizationError(f"{field} must contain exactly path and sha256")
    return {
        "path": _validate_relative_path(payload["path"], f"{field}.path"),
        "sha256": _validate_sha(payload["sha256"], f"{field}.sha256"),
    }


def validate_m26x_manifest(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise M26XAuthorizationError("M26X manifest must be a JSON object")
    keys = set(payload)
    if keys != _REQUIRED_TOP_LEVEL_FIELDS:
        missing = sorted(_REQUIRED_TOP_LEVEL_FIELDS - keys)
        extra = sorted(keys - _REQUIRED_TOP_LEVEL_FIELDS)
        raise M26XAuthorizationError(f"M26X manifest fields mismatch: missing={missing}, extra={extra}")
    if payload["schema_version"] != M26X_MANIFEST_SCHEMA:
        raise M26XAuthorizationError("M26X manifest schema_version mismatch")
    if payload["audit_identifier"] != M26X_AUDIT_IDENTIFIER:
        raise M26XAuthorizationError("M26X manifest audit_identifier mismatch")
    if payload["starting_git_sha"] != M26X_STARTING_GIT_SHA:
        raise M26XAuthorizationError("M26X manifest starting_git_sha mismatch")
    count = payload["expected_artifact_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count != M26X_EXPECTED_ARTIFACT_COUNT:
        raise M26XAuthorizationError("M26X manifest expected_artifact_count must be 37")
    scope = payload["owner_authorization_scope"]
    if not isinstance(scope, str) or len(scope.strip()) < 80:
        raise M26XAuthorizationError("M26X manifest owner_authorization_scope missing or too short")
    phase1 = _validate_reference_block(payload["frozen_phase1"], "frozen_phase1")
    principal = _validate_reference_block(payload["principal_report"], "principal_report")
    recommended = _validate_reference_block(payload["recommended_next_experiment"], "recommended_next_experiment")
    if phase1 != {"path": M26X_FROZEN_PHASE1_PATH, "sha256": M26X_FROZEN_PHASE1_SHA256}:
        raise M26XAuthorizationError("M26X frozen Phase I reference mismatch")
    if principal != {"path": M26X_PRINCIPAL_REPORT_PATH, "sha256": M26X_PRINCIPAL_REPORT_SHA256}:
        raise M26XAuthorizationError("M26X principal report reference mismatch")
    if recommended != {"path": M26X_RECOMMENDED_EXPERIMENT_PATH, "sha256": M26X_RECOMMENDED_EXPERIMENT_SHA256}:
        raise M26XAuthorizationError("M26X recommended experiment reference mismatch")
    artifacts = payload["artifacts"]
    if not isinstance(artifacts, list) or len(artifacts) != M26X_EXPECTED_ARTIFACT_COUNT:
        raise M26XAuthorizationError("M26X manifest artifacts must contain exactly 37 entries")
    seen_paths: set[str] = set()
    normalized = []
    for idx, entry in enumerate(artifacts):
        if not isinstance(entry, Mapping) or set(entry) != _REQUIRED_ARTIFACT_FIELDS:
            raise M26XAuthorizationError(f"M26X artifact entry {idx} fields mismatch")
        rel = _validate_relative_path(entry["relative_path"], f"artifacts[{idx}].relative_path")
        if rel in seen_paths:
            raise M26XAuthorizationError(f"Duplicate M26X artifact path: {rel}")
        seen_paths.add(rel)
        sha = _validate_sha(entry["sha256"], f"{rel}.sha256")
        size = entry["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise M26XAuthorizationError(f"{rel}.size_bytes must be a positive integer")
        category = entry["category"]
        if category not in CATEGORY_ALLOWED_SUFFIX:
            raise M26XAuthorizationError(f"{rel} has unknown artifact category: {category!r}")
        suffix = Path(rel).suffix
        if suffix != CATEGORY_ALLOWED_SUFFIX[category]:
            raise M26XAuthorizationError(f"{rel} suffix {suffix!r} incompatible with category {category!r}")
        if category == "aggregate_csv" and rel not in M26X_AGGREGATE_CSV_PATHS:
            raise M26XAuthorizationError(f"Unregistered aggregate CSV path: {rel}")
        if category == "diagnostic_source_code" and not rel.startswith("reports/m26x/diagnostics/"):
            raise M26XAuthorizationError(f"Diagnostic source outside authorized diagnostics directory: {rel}")
        normalized.append({
            "relative_path": rel,
            "sha256": sha,
            "size_bytes": int(size),
            "category": str(category),
        })
    by_path = {item["relative_path"]: item for item in normalized}
    for field, block in (("frozen_phase1", phase1), ("principal_report", principal), ("recommended_next_experiment", recommended)):
        item = by_path.get(block["path"])
        if item is None or item["sha256"] != block["sha256"]:
            raise M26XAuthorizationError(f"{field} path/hash must match an artifact entry")
    if M26X_CHECKSUM_METADATA_PATH not in by_path or by_path[M26X_CHECKSUM_METADATA_PATH]["category"] != "checksum_metadata":
        raise M26XAuthorizationError("M26X checksum metadata artifact missing or wrong category")
    if by_path[M26X_PRINCIPAL_REPORT_PATH]["category"] != "principal_review_report":
        raise M26XAuthorizationError("M26X principal report category mismatch")
    if by_path[M26X_FROZEN_PHASE1_PATH]["category"] != "frozen_phase1_report":
        raise M26XAuthorizationError("M26X frozen Phase I category mismatch")
    if by_path[M26X_RECOMMENDED_EXPERIMENT_PATH]["category"] != "recommended_experiment_proposal":
        raise M26XAuthorizationError("M26X recommended experiment category mismatch")
    csv_paths = sorted(item["relative_path"] for item in normalized if item["category"] == "aggregate_csv")
    if tuple(csv_paths) != M26X_AGGREGATE_CSV_PATHS:
        raise M26XAuthorizationError("M26X aggregate CSV registration mismatch")
    out = dict(payload)
    out["frozen_phase1"] = phase1
    out["principal_report"] = principal
    out["recommended_next_experiment"] = recommended
    out["artifacts"] = sorted(normalized, key=lambda item: item["relative_path"])
    return out


def load_m26x_manifest(
    repo_root: str | Path = ".",
    manifest_path: str | Path = M26X_AUTHORIZED_MANIFEST_PATH,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    path = Path(manifest_path)
    if not path.is_absolute():
        path = root / path
    if not path.is_file() or path.is_symlink():
        raise M26XAuthorizationError(f"M26X manifest missing or symlink: {manifest_path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise M26XAuthorizationError(f"Invalid M26X manifest JSON: {exc}") from exc
    return validate_m26x_manifest(payload)


def _has_symlink_component(root: Path, rel: str) -> bool:
    cur = root
    for part in rel.split("/"):
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def verify_m26x_artifacts(
    repo_root: str | Path = ".",
    manifest_path: str | Path = M26X_AUTHORIZED_MANIFEST_PATH,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    failures: list[str] = []
    unexpected: list[str] = []
    manifest_sha256: str | None = None
    try:
        manifest = load_m26x_manifest(root, manifest_path)
        mpath = Path(manifest_path)
        if not mpath.is_absolute():
            mpath = root / mpath
        manifest_sha256 = _sha256_file(mpath)
        artifacts = manifest["artifacts"]
    except Exception as exc:
        return {
            "schema_version": "m26x-artifact-verification-v1",
            "audit_identifier": M26X_AUDIT_IDENTIFIER,
            "status": "FAIL",
            "all_checks_passed": False,
            "failures": [f"manifest_error: {type(exc).__name__}: {exc}"],
            "unexpected_paths": [],
            "registered_paths": [],
            "registered_csv_paths": [],
            "verified_count": 0,
            "registered_count": 0,
            "manifest_sha256": None,
            "frozen_phase1_sha256": None,
            "principal_report_sha256": None,
            "recommended_next_experiment_sha256": None,
            "total_bytes_verified": 0,
        }
    registered = {art["relative_path"] for art in artifacts}
    csv_paths = sorted(art["relative_path"] for art in artifacts if art["category"] == "aggregate_csv")
    verified_count = 0
    total_bytes = 0
    verified_records = []
    for art in artifacts:
        rel = art["relative_path"]
        p = root / rel
        if _has_symlink_component(root, rel) or p.is_symlink():
            failures.append(f"symlink_rejected:{rel}")
            continue
        if not p.is_file():
            failures.append(f"missing_artifact:{rel}")
            continue
        actual_size = p.stat().st_size
        actual_sha = _sha256_file(p)
        if actual_size != int(art["size_bytes"]):
            failures.append(f"size_mismatch:{rel}:{actual_size}!={art['size_bytes']}")
        if actual_sha != art["sha256"]:
            failures.append(f"sha256_mismatch:{rel}")
        if actual_size == int(art["size_bytes"]) and actual_sha == art["sha256"]:
            verified_count += 1
            total_bytes += actual_size
        verified_records.append({
            "relative_path": rel,
            "sha256": actual_sha,
            "size_bytes": int(actual_size),
            "category": art["category"],
            "verified": bool(actual_sha == art["sha256"] and actual_size == int(art["size_bytes"])),
        })
    # Reject unknown extra paths in the M26X locations (files and symlinks) and unexpected
    # files directly under reports whose name begins with M26X.
    for base in (root / "reports/m26x",):
        if base.exists() and not base.is_symlink():
            for p in sorted(base.rglob("*")):
                if p.is_dir() and not p.is_symlink():
                    continue
                rel = p.relative_to(root).as_posix()
                if rel not in registered:
                    unexpected.append(rel)
        # A symlinked M26X directory itself is rejected below.
    reports_dir = root / "reports"
    if reports_dir.is_dir():
        for p in sorted(reports_dir.iterdir()):
            if p.name.startswith("M26X"):
                rel = p.relative_to(root).as_posix()
                if not (p.is_file() and not p.is_symlink() and rel in registered):
                    unexpected.append(rel)
    for rel in sorted(set(unexpected)):
        failures.append(f"unexpected_artifact_path:{rel}")
    # Verify the frozen Phase I checksum metadata line without modifying it.
    checksum_file = root / M26X_CHECKSUM_METADATA_PATH
    if checksum_file.is_file() and not _has_symlink_component(root, M26X_CHECKSUM_METADATA_PATH):
        try:
            checksum_text = checksum_file.read_text(encoding="utf-8").strip()
            expected_line = f"{M26X_FROZEN_PHASE1_SHA256}  {M26X_FROZEN_PHASE1_PATH}"
            if checksum_text != expected_line:
                failures.append("checksum_metadata_content_mismatch")
        except Exception as exc:
            failures.append(f"checksum_metadata_unreadable:{exc}")
    else:
        failures.append("checksum_metadata_missing")
    passed = not failures and verified_count == M26X_EXPECTED_ARTIFACT_COUNT
    return {
        "schema_version": "m26x-artifact-verification-v1",
        "audit_identifier": M26X_AUDIT_IDENTIFIER,
        "status": "PASS" if passed else "FAIL",
        "all_checks_passed": bool(passed),
        "failures": sorted(failures),
        "unexpected_paths": sorted(set(unexpected)),
        "registered_paths": sorted(registered),
        "registered_csv_paths": csv_paths,
        "verified_count": int(verified_count),
        "registered_count": int(len(artifacts)),
        "total_bytes_verified": int(total_bytes),
        "manifest_path": M26X_AUTHORIZED_MANIFEST_PATH,
        "manifest_sha256": manifest_sha256,
        "frozen_phase1_sha256": manifest["frozen_phase1"]["sha256"],
        "principal_report_sha256": manifest["principal_report"]["sha256"],
        "recommended_next_experiment_sha256": manifest["recommended_next_experiment"]["sha256"],
        "starting_git_sha": manifest["starting_git_sha"],
        "owner_authorization_scope": manifest["owner_authorization_scope"],
        "artifacts": verified_records,
        "exact_paths_only_no_prefix_wildcard": True,
    }


def authorized_m26x_path_sets(repo_root: str | Path = ".") -> dict[str, Any]:
    """Return exact registered path sets and CSV paths only when integrity verifies."""
    result = verify_m26x_artifacts(repo_root)
    if result["status"] != "PASS":
        return {"status": "FAIL", "paths": set(), "csv_paths": set(), "failures": result["failures"]}
    return {
        "status": "PASS",
        "paths": set(result["registered_paths"]),
        "csv_paths": set(result["registered_csv_paths"]),
        "failures": [],
        "verification": result,
    }
