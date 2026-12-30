from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.governance.release_registry import (
    ALLOWED_CATEGORIES,
    FROZEN_HISTORICAL_NOTEBOOK_PATHS,
    REGISTRY_PATH,
    ReleaseRegistryError,
    load_release_registry,
    validate_registry_document,
    verify_release_registry,
    verify_synthetic_future_registration,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _entry(root: Path, idx: int, rel: str, category: str, lifecycle: str, version: str = "v1") -> dict:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(f"synthetic notebook {idx} {rel}\n", encoding="utf-8")
    nb_sha = _sha(p)
    is_ref = category == "THIRD_PARTY_REFERENCE"
    cfg_path = None if is_ref else f"configs/cfg_{idx}.json"
    cfg_sha = None
    if cfg_path:
        cp = root / cfg_path
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps({"synthetic_config": idx}) + "\n", encoding="utf-8")
        cfg_sha = _sha(cp)
    prov_rel = f"reports/prov_{idx}.json"
    _write_json(root / prov_rel, {"notebook_path": rel, "notebook_sha256": nb_sha, "synthetic": True})
    prov_sha = _sha(root / prov_rel)
    return {
        "notebook_id": f"SYNTH_{idx:02d}",
        "relative_path": rel,
        "category": category,
        "version": version,
        "notebook_sha256": nb_sha,
        "size_bytes": p.stat().st_size,
        "tracked": not is_ref,
        "lifecycle_status": lifecycle,
        "config_path": cfg_path,
        "config_sha256": cfg_sha,
        "provenance_path": prov_rel,
        "provenance_sha256": prov_sha,
        "authorization_evidence": f"synthetic test authorization for entry {idx}",
        "expected_runtime_profiles": [] if is_ref else ["synthetic-runtime-profile-v1"],
        "reference_only": is_ref,
        "notes": f"Synthetic fixture entry {idx} for strict registry validation tests.",
    }


def _make_synthetic_repo(tmp_path: Path, *, include_calibration: bool = True) -> tuple[Path, dict]:
    root = tmp_path / "synthetic_repo"
    (root / "notebooks").mkdir(parents=True)
    (root / "configs").mkdir(parents=True)
    (root / "reports").mkdir(parents=True)
    entries = []
    for i, rel in enumerate(sorted(FROZEN_HISTORICAL_NOTEBOOK_PATHS)):
        entries.append(_entry(root, i, rel, "HISTORICAL_SUBMISSION", "HISTORICAL_IMMUTABLE", version=f"K-test-{i}"))
    nxt = len(entries)
    if include_calibration:
        entries.append(_entry(root, nxt, "notebooks/releases/k99_demo.ipynb", "CURRENT_CALIBRATION", "CURRENT_EXPERIMENTAL_CALIBRATION", version="K99-demo"))
        nxt += 1
    payload = {
        "schema_version": "notebook-release-registry-v1",
        "registry_version": "1",
        "governance_version": "m25r3-1",
        "milestone": "M25R.3",
        "policy": {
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
        },
        "allowed_categories": list(ALLOWED_CATEGORIES),
        "entries": entries,
    }
    _write_json(root / REGISTRY_PATH, payload)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    return root, payload


def test_actual_release_registry_passes_all_strict_checks() -> None:
    payload, sha = load_release_registry(REPO_ROOT / REGISTRY_PATH)
    assert sha == _sha(REPO_ROOT / REGISTRY_PATH)
    assert payload["schema_version"] == "notebook-release-registry-v1"
    assert payload["registry_version"] == "1"
    assert payload["policy"]["strict_exact_inventory"] is True
    assert payload["policy"]["wildcard_acceptance"] is False
    assert len(payload["entries"]) == 15
    verification = verify_release_registry(REPO_ROOT)
    assert verification["status"] == "PASS" and verification["all_checks_passed"] is True
    assert verification["registered_entry_count"] == 15
    assert verification["tracked_notebook_count"] == 12
    assert verification["counts_by_category"] == {
        "HISTORICAL_SUBMISSION": 6,
        "CURRENT_CALIBRATION": 2,
        "RESEARCH": 4,
        "THIRD_PARTY_REFERENCE": 3,
    }
    assert verification["k05_identity_verified"] is True
    assert verification["third_party_reference_governed"] is True
    k05 = verification["entries"]["K05_ENHANCED_THREE_FAMILY_V4_N07"]
    assert k05["relative_path"] == "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb"
    assert k05["notebook_sha256"] == "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
    assert k05["size_bytes"] == 608894
    assert k05["category"] == "CURRENT_CALIBRATION" and k05["tracked"] is True
    k06 = verification["entries"]["K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE"]
    assert k06["relative_path"] == "notebooks/releases/k06_treatment_neutral_ensemble.ipynb"
    assert k06["category"] == "CURRENT_CALIBRATION" and k06["tracked"] is True
    assert _sha(REPO_ROOT / "notebooks/releases/k06_treatment_neutral_ensemble.ipynb") == k06["notebook_sha256"]
    assert k06["notebook_sha256"] != k05["notebook_sha256"]
    third = verification["entries"]["THIRD_PARTY_DAY99_REFERENCE_NOTEBOOK"]
    assert third["category"] == "THIRD_PARTY_REFERENCE"
    assert third["notebook_sha256"] == "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"
    assert third["tracked"] is False
    # Actual K05 bytes and location unchanged; legacy M25B.1 inventory still PASS.
    assert _sha(REPO_ROOT / "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb") == k05["notebook_sha256"]
    assert not (REPO_ROOT / "notebooks/k05_enhanced_three_family_ensemble.ipynb").exists()
    from novartis_pfs.m25.release_inventory import verify_release_inventory
    legacy = verify_release_inventory(REPO_ROOT)
    assert legacy["status"] == "PASS" and legacy["all_checks_passed"] is True


def test_structural_mutations_rejected_by_loader() -> None:
    inv, _ = load_release_registry(REPO_ROOT / REGISTRY_PATH)
    mutations = []

    def add(label: str, fn) -> None:
        c = copy.deepcopy(inv)
        fn(c)
        mutations.append((label, c))

    add("schema", lambda c: c.__setitem__("schema_version", "bad"))
    add("registry_version", lambda c: c.__setitem__("registry_version", "2"))
    add("governance_version", lambda c: c.__setitem__("governance_version", "old"))
    add("wildcard_policy", lambda c: c["policy"].__setitem__("wildcard_acceptance", True))
    add("missing_policy_key", lambda c: c["policy"].pop("strict_exact_inventory"))
    add("empty_entries", lambda c: c.__setitem__("entries", []))
    add("duplicate_id", lambda c: c["entries"].append(copy.deepcopy(c["entries"][0])))
    dup_path = copy.deepcopy(inv)
    dup_path["entries"][1]["relative_path"] = dup_path["entries"][0]["relative_path"]
    mutations.append(("duplicate_path", dup_path))
    add("missing_required_field", lambda c: c["entries"][0].pop("notebook_sha256"))
    add("extra_field", lambda c: c["entries"][0].__setitem__("wildcard", "*"))
    add("bad_category", lambda c: c["entries"][0].__setitem__("category", "ARBITRARY"))
    add("bad_lifecycle", lambda c: c["entries"][0].__setitem__("lifecycle_status", "CURRENT"))
    add("bad_hash", lambda c: c["entries"][0].__setitem__("notebook_sha256", "short"))
    add("bad_size_bool", lambda c: c["entries"][0].__setitem__("size_bytes", True))
    add("missing_provenance", lambda c: c["entries"][0].__setitem__("provenance_path", None))
    add("missing_provenance_hash", lambda c: c["entries"][0].pop("provenance_sha256"))
    add("missing_config", lambda c: (c["entries"][0].__setitem__("config_path", None), c["entries"][0].__setitem__("config_sha256", None)))
    add("k05_relocation_notebooks_root", lambda c: [e.__setitem__("relative_path", "notebooks/k05_enhanced_three_family_ensemble.ipynb") for e in c["entries"] if e["notebook_id"] == "K05_ENHANCED_THREE_FAMILY_V4_N07"])
    add("k05_relocation_subdir", lambda c: [e.__setitem__("relative_path", "notebooks/other/k05_enhanced_three_family_ensemble.ipynb") for e in c["entries"] if e["notebook_id"] == "K05_ENHANCED_THREE_FAMILY_V4_N07"])
    add("traversal_path", lambda c: c["entries"][0].__setitem__("relative_path", "../escape.ipynb"))
    add("absolute_path", lambda c: c["entries"][0].__setitem__("relative_path", "/tmp/escape.ipynb"))
    add("third_party_tracked", lambda c: [e.__setitem__("tracked", True) for e in c["entries"] if e["category"] == "THIRD_PARTY_REFERENCE"])
    add("third_party_reference_only_false", lambda c: [e.__setitem__("reference_only", False) for e in c["entries"] if e["category"] == "THIRD_PARTY_REFERENCE"])
    add("unapproved_historical_extra", lambda c: c["entries"][0].__setitem__("relative_path", "notebooks/k06_fake.ipynb"))
    add("research_bad_dir", lambda c: [e.__setitem__("relative_path", "notebooks/m8b_wrong.ipynb") for e in c["entries"] if e["category"] == "RESEARCH"])
    for label, mutated in mutations:
        with pytest.raises(ReleaseRegistryError):
            load_release_registry(mutated)
    # Actual third-party hash mutation fails full repo verification (no file modification).
    c = copy.deepcopy(inv)
    for e in c["entries"]:
        if e["category"] == "THIRD_PARTY_REFERENCE":
            e["notebook_sha256"] = "0" * 64
    with pytest.raises(ReleaseRegistryError):
        verify_release_registry(REPO_ROOT, payload_override=c)


def test_synthetic_repo_accepts_valid_inventory_and_authorized_future_registration(tmp_path: Path) -> None:
    root, payload = _make_synthetic_repo(tmp_path)
    res = verify_release_registry(root)
    assert res["status"] == "PASS" and res["all_checks_passed"] is True
    assert res["registered_entry_count"] == 7 and res["tracked_notebook_count"] == 7
    # Authorized future release simulation through versioned registration mechanism.
    new_entry = _entry(root, 99, "notebooks/releases/k100_next.ipynb", "CURRENT_CALIBRATION", "CURRENT_EXPERIMENTAL_CALIBRATION", version="K100-next")
    candidate = verify_synthetic_future_registration(root, new_entry)
    assert len(candidate["entries"]) == 8
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    res2 = verify_release_registry(root, payload_override=candidate)
    assert res2["status"] == "PASS" and res2["registered_entry_count"] == 8
    # Unregistered future-release simulation fails (file exists/tracked but not registered).
    (root / "notebooks/releases/k101_unregistered.ipynb").write_text("unregistered future\n", encoding="utf-8")
    (root / "configs/cfg_101.json").write_text("{}\n", encoding="utf-8")
    _write_json(root / "reports/prov_101.json", {"synthetic": True})
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    with pytest.raises(ReleaseRegistryError, match="Unknown/unregistered tracked notebooks"):
        verify_release_registry(root)


def test_synthetic_repo_detects_missing_modified_unknown_relocated_and_provenance_tamper(tmp_path: Path) -> None:
    # Missing registered notebook.
    root, payload = _make_synthetic_repo(tmp_path / "missing")
    (root / "notebooks/releases/k99_demo.ipynb").unlink()
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    with pytest.raises(ReleaseRegistryError):
        verify_release_registry(root)
    # Modified notebook hash.
    root, payload = _make_synthetic_repo(tmp_path / "modified")
    p = root / "notebooks/releases/k99_demo.ipynb"
    p.write_text(p.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    with pytest.raises(ReleaseRegistryError, match="SHA-256 mismatch"):
        verify_release_registry(root)
    # Unknown tracked notebook.
    root, payload = _make_synthetic_repo(tmp_path / "unknown")
    (root / "notebooks/releases/k100_unknown.ipynb").write_text("unknown\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    with pytest.raises(ReleaseRegistryError):
        verify_release_registry(root)
    # Unknown untracked filesystem notebook under governed root.
    root, payload = _make_synthetic_repo(tmp_path / "unknown_untracked")
    (root / "notebooks/releases/k101_untracked.ipynb").write_text("unknown untracked\n", encoding="utf-8")
    with pytest.raises(ReleaseRegistryError):
        verify_release_registry(root)
    # Unauthorized physical relocation (registry still expects original path).
    root, payload = _make_synthetic_repo(tmp_path / "relocated")
    (root / "notebooks/releases/k99_demo.ipynb").rename(root / "notebooks/k99_demo.ipynb")
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    with pytest.raises(ReleaseRegistryError):
        verify_release_registry(root)
    # Missing provenance file and tampered provenance hash.
    root, payload = _make_synthetic_repo(tmp_path / "prov_missing")
    (root / "reports/prov_0.json").unlink()
    with pytest.raises(ReleaseRegistryError, match="provenance"):
        verify_release_registry(root)
    root, payload = _make_synthetic_repo(tmp_path / "prov_tamper")
    (root / "reports/prov_0.json").write_text('{"notebook_path": "wrong", "notebook_sha256": "0"}\n', encoding="utf-8")
    with pytest.raises(ReleaseRegistryError):
        verify_release_registry(root)
    # Duplicate entries fail.
    root, payload = _make_synthetic_repo(tmp_path / "duplicate")
    bad = copy.deepcopy(payload)
    bad["entries"].append(copy.deepcopy(bad["entries"][0]))
    _write_json(root / REGISTRY_PATH, bad)
    with pytest.raises(ReleaseRegistryError):
        verify_release_registry(root)
    # Missing config file fails.
    root, payload = _make_synthetic_repo(tmp_path / "config_missing")
    (root / "configs/cfg_0.json").unlink()
    with pytest.raises(ReleaseRegistryError, match="configuration"):
        verify_release_registry(root)
    # Symlink-based inventory bypass fails (even when symlink target has matching bytes).
    root, payload = _make_synthetic_repo(tmp_path / "symlink")
    target = root / "notebooks/releases/k99_demo.ipynb"
    external = tmp_path / "external_target.ipynb"
    external.write_bytes(target.read_bytes())
    target.unlink()
    os.symlink(external, target)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    with pytest.raises(ReleaseRegistryError, match="Symlink|symlink"):
        verify_release_registry(root)
