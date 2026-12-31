from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.governance.historical_inventory import (
    MIGRATION_STARTING_CHECKPOINT,
    historical_file_matches,
    historical_manifest_matches,
    historical_notebook_snapshot_from_checkpoint,
    load_migration_registry,
    migration_entries_by_path,
)
from novartis_pfs.governance.release_registry import verify_release_registry
from novartis_pfs.m17a.config import load_m17a_config
from novartis_pfs.m17a.runner import M17AProtectedEvidenceError, verify_protected_evidence

ROOT = Path(__file__).resolve().parents[1]


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_show(rev: str, rel: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{rev}:{rel}"], capture_output=True, check=True
    ).stdout


def test_m17a_both_regressions_recovered_and_historical_snapshot_independent() -> None:
    config, _ = load_m17a_config(ROOT / "configs/m17a_targeted_cdk46_external_qualification.json")
    counts = verify_protected_evidence(ROOT, config)
    assert counts == {
        "protected_tracked_files_verified": 701,
        "raw_csv_files_verified": 19,
        "m16_2_deliverables_verified": 14,
        "private_reference_artifacts_verified": 4,
        "m16_2_config_and_markdown_verified": True,
        "no_raw_external_patient_files_tracked": True,
        "submission_csv_absent": True,
    }
    # Tampered historical manifest hash still fails loudly (no suppression).
    bad = json.loads(json.dumps(config))
    first = next(iter(bad["integrity_requirements"]["preserved_tracked_files_sha256"]))
    bad["integrity_requirements"]["preserved_tracked_files_sha256"][first] = "0" * 64
    with pytest.raises(M17AProtectedEvidenceError):
        verify_protected_evidence(ROOT, bad)
    # Historical snapshot is anchored to pinned M17A revision: exactly 10 notebooks, no K05.
    snapshot = historical_notebook_snapshot_from_checkpoint(
        ROOT, revision="40d29ff05230d0acde62aa72571475976b098729", prefix="notebooks/"
    )
    assert len(snapshot) == 10
    assert "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb" not in snapshot
    manifest_notebooks = sorted(
        rel for rel in config["integrity_requirements"]["preserved_tracked_files_sha256"] if rel.endswith(".ipynb")
    )
    assert snapshot == manifest_notebooks
    for rel in snapshot:
        old = _git_show("40d29ff05230d0acde62aa72571475976b098729", rel)
        assert _sha_bytes(old) == config["integrity_requirements"]["preserved_tracked_files_sha256"][rel]
    # Live registry is a separate strict concept and includes accepted K05.
    live = verify_release_registry(ROOT)
    assert live["status"] == "PASS" and live["all_checks_passed"] is True
    assert "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb" in live["entries"]["K05_ENHANCED_THREE_FAMILY_V4_N07"]["relative_path"]
    assert live["tracked_notebook_count"] == 13
    assert live["k05_identity_verified"] is True
    # Current live derived notebook list differs from historical snapshot only by registered accepts.
    current = sorted(
        subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--", "*.ipynb"],
            capture_output=True, text=True, check=True,
        ).stdout.splitlines()
    )
    assert set(current) - set(snapshot) == {
        "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb",
        "notebooks/releases/k06_treatment_neutral_ensemble.ipynb",
        "notebooks/releases/m34a_1_kaggle_runtime_preflight.ipynb",
    }
    assert set(live["tracked_paths"]) == set(current)


def test_historical_manifest_verification_and_explicit_migration_behavior() -> None:
    config = json.loads((ROOT / "configs/m19_asymmetric_residual_survival.json").read_text(encoding="utf-8"))
    manifest = config["integrity_requirements"]["preserved_tracked_files_sha256"]
    assert len(manifest) == 760
    result = historical_manifest_matches(ROOT, manifest)
    assert result["all_match"] is True
    assert result["mismatches"] == []
    assert "README.md" in result["migrated_paths"]
    assert "src/novartis_pfs/m17a/runner.py" in result["migrated_paths"]
    # Unchanged files are not called migrated.
    assert "configs/m3_validation.json" not in result["migrated_paths"]
    # Without explicit migration ledger, historical README hash does not match updated live file.
    entries = migration_entries_by_path(ROOT)
    assert historical_file_matches(ROOT, "README.md", manifest["README.md"], entries={}) is False
    assert historical_file_matches(ROOT, "README.md", manifest["README.md"], entries=entries) is True
    # Old bytes remain recoverable from pinned Git checkpoint and match recorded old hash.
    for rel in ("README.md", "docs/ARCHITECTURE.md", "docs/VALIDATION.md"):
        entry = entries[rel]
        assert _sha_bytes(_git_show(MIGRATION_STARTING_CHECKPOINT, rel)) == entry["old_sha256"]
        assert _sha_bytes((ROOT / rel).read_bytes()) == entry["new_sha256"]
    # Corrupted expected hash is never accepted even for a migrated path.
    fake = dict(manifest)
    fake["README.md"] = "0" * 64
    bad = historical_manifest_matches(ROOT, fake)
    assert bad["all_match"] is False and "README.md" in bad["mismatches"]
    # Protected scientific evidence remains byte-identical to starting checkpoint.
    for rel in (
        "configs/k05_experimental_calibration.json",
        "configs/m25r_2_temporal_integrity.json",
        "configs/m17a_targeted_cdk46_external_qualification.json",
        "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb",
        "notebooks/k03_three_family_ensemble.ipynb",
        "reports/M25R_2_K05_temporal_integrity.md",
        "reports/m25r_2_temporal_contract.json",
    ):
        assert (ROOT / rel).read_bytes() == _git_show(MIGRATION_STARTING_CHECKPOINT, rel), rel
    third_party = ROOT / "other/day-99-a-second-opinion-beyond-0-73.ipynb"
    assert third_party.is_file()
    assert _sha_bytes(third_party.read_bytes()) == "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"


def test_m17a_source_separates_historical_snapshot_from_live_registry_not_shortcut() -> None:
    src = (ROOT / "src/novartis_pfs/m17a/runner.py").read_text(encoding="utf-8")
    # Historical hardcoded live allowlist is removed; separation helpers are used explicitly.
    assert "allowed_notebooks = {" not in src
    assert "historical_notebook_snapshot_from_checkpoint" in src
    assert "verify_release_registry" in src
    assert "M17A_STARTING_CHECKPOINT" in src
    assert ".venv/bin/python" not in src  # no test-specific environment branching
    assert "pytest" not in src.lower()
    # Historical snapshot verifies exactly 10 manifest notebooks; live registry K05 passes separately.
    assert (ROOT / "configs/notebook_release_registry.json").is_file()
    assert (ROOT / "docs/governance/archive/AGENTS_pre_M25R_3.md").is_file()
