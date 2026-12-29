"""Versioned release notebook inventory and directory-governance validation.

Release notebooks live under ``notebooks/releases/``. The historical
``notebooks/`` root remains frozen at K01–K04.1a and ``notebooks/research/``
contains research-only notebooks. Future release notebooks (K06+) must be
registered here without editing frozen historical test inventories.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

RELEASE_NOTEBOOK_DIRECTORY = "notebooks/releases"
RELEASE_INVENTORY_PATH = "configs/release_notebook_inventory.json"
RELEASE_INVENTORY_SCHEMA = "release-notebook-inventory-v1"
RELEASE_INVENTORY_VERSION = "1"
K05_RELEASE_NOTEBOOK_PATH = "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb"
LEGACY_K05_EMBEDDED_NOTEBOOK_PATH = "notebooks/k05_enhanced_three_family_ensemble.ipynb"
K05_EXPECTED_NOTEBOOK_SHA256 = "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
K05_EXPECTED_NOTEBOOK_SIZE_BYTES = 608894
K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256 = "81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541"
K05_EXPECTED_CONFIG_PATH = "configs/k05_experimental_calibration.json"
K05_EXPECTED_CONFIG_SHA256 = "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
K05_EXPECTED_PROVENANCE_PATH = "reports/k05_notebook_provenance.json"
K05_ACCEPTED_STATUS = "K05_READY_FOR_MANUAL_KAGGLE_EXPERIMENTAL_CALIBRATION"

HISTORICAL_ROOT_NOTEBOOKS = (
    "k01_ecog_calibration.ipynb",
    "k02_xgb_aft_ecog.ipynb",
    "k03_three_family_ensemble.ipynb",
    "k04_1_native_runtime_ensemble.ipynb",
    "k04_1a_native_runtime_ensemble.ipynb",
    "k04_full_data_three_family_ensemble.ipynb",
)
RESEARCH_NOTEBOOKS = (
    "m8b_gpu_foundation_screening.ipynb",
    "m8b_gpu_preflight.ipynb",
    "m8b_gpu_stage_c_validation.ipynb",
    "m8b_gpu_stage_d_robustness.ipynb",
)


class ReleaseInventoryError(RuntimeError):
    """Invalid release notebook inventory or directory governance violation."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def load_release_inventory(
    path_or_mapping: str | Path | Mapping[str, Any] = RELEASE_INVENTORY_PATH,
) -> tuple[dict[str, Any], str]:
    if isinstance(path_or_mapping, Mapping):
        payload = json.loads(json.dumps(path_or_mapping, sort_keys=True, allow_nan=False))
        canonical_sha = _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    else:
        path = Path(path_or_mapping)
        if not path.is_file():
            raise ReleaseInventoryError(f"Release notebook inventory missing: {path}")
        raw = path.read_bytes()
        canonical_sha = _sha256_file(path)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ReleaseInventoryError("Release notebook inventory is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict):
        raise ReleaseInventoryError("Release notebook inventory must be a JSON object")
    if payload.get("schema_version") != RELEASE_INVENTORY_SCHEMA:
        raise ReleaseInventoryError("Release notebook inventory schema mismatch")
    if str(payload.get("inventory_version")) != RELEASE_INVENTORY_VERSION:
        raise ReleaseInventoryError("Release notebook inventory version mismatch")
    if payload.get("release_directory") != RELEASE_NOTEBOOK_DIRECTORY:
        raise ReleaseInventoryError("Release notebook inventory directory mismatch")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ReleaseInventoryError("Release notebook inventory must contain a non-empty entries list")
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ReleaseInventoryError("Release notebook inventory entry must be an object")
        for key in (
            "candidate_id", "relative_path", "notebook_sha256", "notebook_size_bytes",
            "scientific_definition_sha256", "provenance_path", "provenance_sha256",
            "accepted_status", "config_path", "config_sha256",
        ):
            if key not in entry or entry[key] in (None, ""):
                raise ReleaseInventoryError(f"Release notebook inventory entry missing {key}")
        cid = str(entry["candidate_id"])
        rel = str(entry["relative_path"])
        if cid in seen_ids or rel in seen_paths:
            raise ReleaseInventoryError("Duplicate candidate_id or relative_path in release inventory")
        seen_ids.add(cid)
        seen_paths.add(rel)
        if not rel.startswith(RELEASE_NOTEBOOK_DIRECTORY + "/") or ".." in rel.split("/") or Path(rel).is_absolute():
            raise ReleaseInventoryError(f"Release notebook path outside release directory: {rel}")
        if not rel.endswith(".ipynb"):
            raise ReleaseInventoryError(f"Release notebook path must end .ipynb: {rel}")
        if len(str(entry["notebook_sha256"])) != 64 or len(str(entry["scientific_definition_sha256"])) != 64 or len(str(entry["provenance_sha256"])) != 64 or len(str(entry["config_sha256"])) != 64:
            raise ReleaseInventoryError("Release inventory digest must be 64-character SHA-256 hex")
    if not any(str(e["candidate_id"]) == "K05_ENHANCED_THREE_FAMILY_V4_N07" for e in entries):
        raise ReleaseInventoryError("Release notebook inventory missing accepted K05 entry")
    return payload, canonical_sha


def _verify_provenance_sources(repo_root: Path, prov: Mapping[str, Any], notebook_path: Path) -> dict[str, Any]:
    issues: list[str] = []
    if prov.get("notebook_sha256") != _sha256_file(notebook_path):
        issues.append("provenance notebook_sha256 mismatch")
    if int(prov.get("notebook_size_bytes", -1)) != notebook_path.stat().st_size:
        issues.append("provenance notebook_size_bytes mismatch")
    expected_rel = notebook_path.relative_to(repo_root).as_posix()
    if prov.get("notebook_path") != expected_rel:
        issues.append("provenance notebook_path mismatch")
    files_ok = True
    defs_ok = True
    cells_ok = True
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = {c.get("id"): (i, c) for i, c in enumerate(notebook.get("cells", []))}
    for entry in prov.get("source_definitions", []):
        src = repo_root / entry["source_file"]
        if not src.is_file() or _sha256_file(src) != entry["source_file_sha256"]:
            files_ok = False
        lines = src.read_text(encoding="utf-8").splitlines()
        snippet = "\n".join(lines[entry["source_line_start"] - 1 : entry["source_line_end"]])
        if _sha256_bytes(snippet.encode("utf-8")) != entry["source_definition_sha256"]:
            defs_ok = False
        mapping = cells.get(entry["notebook_cell_id"])
        if mapping is None or mapping[0] != entry["notebook_cell_index"] or mapping[1].get("cell_type") != "code" or snippet not in "".join(mapping[1].get("source", [])):
            cells_ok = False
    if not files_ok:
        issues.append("provenance source file hashes mismatch")
    if not defs_ok:
        issues.append("provenance source definition hashes mismatch")
    if not cells_ok:
        issues.append("provenance notebook cell mappings mismatch")
    return {
        "source_files_verified": bool(files_ok),
        "source_definitions_verified": bool(defs_ok),
        "cell_mappings_verified": bool(cells_ok),
        "issues": issues,
        "pass": not issues,
    }


def verify_release_inventory(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    inventory, inventory_sha = load_release_inventory(root / RELEASE_INVENTORY_PATH)
    issues: list[str] = []
    entry_results: dict[str, Any] = {}
    listed_paths = set()
    for entry in inventory["entries"]:
        cid = str(entry["candidate_id"])
        rel = str(entry["relative_path"])
        listed_paths.add(rel)
        path = root / rel
        rec: dict[str, Any] = {"relative_path": rel, "issues": []}
        if not path.is_file():
            rec["issues"].append("notebook file missing")
            rec["pass"] = False
            entry_results[cid] = rec
            issues.append(f"{cid}: notebook missing")
            continue
        actual_sha = _sha256_file(path)
        actual_size = path.stat().st_size
        rec["notebook_sha256"] = actual_sha
        rec["notebook_size_bytes"] = actual_size
        rec["notebook_sha256_exact"] = actual_sha == entry["notebook_sha256"]
        rec["notebook_size_exact"] = actual_size == int(entry["notebook_size_bytes"])
        if not rec["notebook_sha256_exact"]:
            rec["issues"].append("notebook SHA-256 mismatch")
        if not rec["notebook_size_exact"]:
            rec["issues"].append("notebook size mismatch")
        prov_path = root / str(entry["provenance_path"])
        rec["provenance_exists"] = prov_path.is_file()
        rec["provenance_sha256_exact"] = bool(prov_path.is_file() and _sha256_file(prov_path) == entry["provenance_sha256"])
        if not rec["provenance_exists"]:
            rec["issues"].append("provenance missing")
        elif not rec["provenance_sha256_exact"]:
            rec["issues"].append("provenance SHA-256 mismatch")
        else:
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov_check = _verify_provenance_sources(root, prov, path)
            rec["provenance_validation"] = prov_check
            if not prov_check["pass"]:
                rec["issues"].extend(prov_check["issues"])
            if prov.get("scientific_definition_sha256") != entry["scientific_definition_sha256"]:
                rec["issues"].append("scientific definition hash mismatch in provenance")
        cfg_path = root / str(entry["config_path"])
        rec["config_sha256_exact"] = bool(cfg_path.is_file() and _sha256_file(cfg_path) == entry["config_sha256"])
        if not rec["config_sha256_exact"]:
            rec["issues"].append("config SHA-256 mismatch")
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            rec["scientific_definition_sha256_exact"] = cfg.get("scientific_definition_sha256") == entry["scientific_definition_sha256"]
            if not rec["scientific_definition_sha256_exact"]:
                rec["issues"].append("scientific definition hash mismatch in config")
        rec["pass"] = not rec["issues"]
        if not rec["pass"]:
            issues.append(f"{cid}: " + "; ".join(rec["issues"]))
        entry_results[cid] = rec
    # Directory separation and exclusions.
    root_dir = root / "notebooks"
    root_notebooks = sorted(p.name for p in root_dir.glob("*.ipynb"))
    research_notebooks = sorted(p.name for p in (root_dir / "research").glob("*.ipynb"))
    release_notebooks = sorted(p.relative_to(root).as_posix() for p in (root_dir / "releases").glob("*.ipynb"))
    historical_ok = root_notebooks == sorted(HISTORICAL_ROOT_NOTEBOOKS)
    research_ok = research_notebooks == sorted(RESEARCH_NOTEBOOKS)
    live_release_paths = set(listed_paths)
    live_registry_path = root / "configs/notebook_release_registry.json"
    live_registry_extra_paths: list[str] = []
    if live_registry_path.is_file():
        try:
            live_payload = json.loads(live_registry_path.read_text(encoding="utf-8"))
            for live_entry in live_payload.get("entries", []):
                rel_live = str(live_entry.get("relative_path", ""))
                if rel_live.startswith(RELEASE_NOTEBOOK_DIRECTORY + "/") and rel_live.endswith(".ipynb"):
                    live_release_paths.add(rel_live)
                    if rel_live not in listed_paths:
                        live_registry_extra_paths.append(rel_live)
        except Exception as exc:
            issues.append(f"live release registry unreadable for future-release compatibility: {type(exc).__name__}")
    releases_ok = (
        listed_paths.issubset(set(release_notebooks))
        and sorted(release_notebooks) == sorted(live_release_paths)
    )
    duplicate_absent = not (root_dir / "k05_enhanced_three_family_ensemble.ipynb").exists()
    unexpected = sorted(set(release_notebooks) - live_release_paths)
    if not historical_ok:
        issues.append("historical root notebook inventory unexpected")
    if not research_ok:
        issues.append("research notebook inventory unexpected")
    if not releases_ok:
        issues.append("release notebook directory contains unexpected or missing notebooks")
    if not duplicate_absent:
        issues.append("duplicate K05 notebook present in notebooks/ root")
    # K05 exact required identity checks.
    k05_entry = next(e for e in inventory["entries"] if e["candidate_id"] == "K05_ENHANCED_THREE_FAMILY_V4_N07")
    k05_ok = (
        k05_entry["relative_path"] == K05_RELEASE_NOTEBOOK_PATH
        and k05_entry["notebook_sha256"] == K05_EXPECTED_NOTEBOOK_SHA256
        and int(k05_entry["notebook_size_bytes"]) == K05_EXPECTED_NOTEBOOK_SIZE_BYTES
        and k05_entry["scientific_definition_sha256"] == K05_EXPECTED_SCIENTIFIC_DEFINITION_SHA256
        and k05_entry["config_path"] == K05_EXPECTED_CONFIG_PATH
        and k05_entry["config_sha256"] == K05_EXPECTED_CONFIG_SHA256
        and k05_entry["provenance_path"] == K05_EXPECTED_PROVENANCE_PATH
        and k05_entry["accepted_status"] == K05_ACCEPTED_STATUS
        and entry_results.get("K05_ENHANCED_THREE_FAMILY_V4_N07", {}).get("pass") is True
    )
    if not k05_ok:
        issues.append("K05 release identity/status contract mismatch")
    status_ok = not issues
    return {
        "schema_version": "k05-release-inventory-audit-v1",
        "date": "2026-12-28",
        "status": "PASS" if status_ok else "FAIL",
        "inventory_path": RELEASE_INVENTORY_PATH,
        "inventory_sha256": inventory_sha,
        "release_directory": RELEASE_NOTEBOOK_DIRECTORY,
        "entries": entry_results,
        "root_historical_notebooks": root_notebooks,
        "root_historical_inventory_exact": bool(historical_ok),
        "research_notebooks": research_notebooks,
        "research_inventory_exact": bool(research_ok),
        "release_notebook_paths": release_notebooks,
        "release_directory_exact": bool(releases_ok),
        "live_registry_future_release_notebook_paths": sorted(live_registry_extra_paths),
        "unexpected_release_notebooks": unexpected,
        "legacy_k05_root_duplicate_absent": bool(duplicate_absent),
        "legacy_k05_embedded_path_in_locked_config": LEGACY_K05_EMBEDDED_NOTEBOOK_PATH,
        "legacy_embedded_path_note": "The locked config/notebook bytes retain the legacy deployment.notebook_path field embedded before M25B.1 to preserve exact notebook SHA-256 d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45 and scientific definition SHA-256 81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541. Actual release destination is governed externally by this inventory.",
        "k05_release_identity_contract_pass": bool(k05_ok),
        "issues": issues,
        "all_checks_passed": bool(status_ok),
        "aggregate_only_no_patient_identifiers": True,
    }
