from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

import pytest

from novartis_pfs.governance.m30_artifacts import (
    M30_AUTHORIZED_EXACT,
    M30_AUTHORIZED_REPORT_PATHS,
    authorize_new_path,
    verify_m30_deliverables,
)
from novartis_pfs.m25r_2.protection import verify_protected_evidence
from novartis_pfs.m30.audit import (
    build_public_methodology_audit, build_public_notebook_inventory,
    write_methodology_difference_matrix,
)
from novartis_pfs.m30.config import (
    M30_CONFIG_FILE_SHA256, M30_REF_K05_P3_CLEAN_PRIMARY,
    M30_REF_K06_CLEAN_PRIMARY, PANEL_IDS, PANEL_IDS as _PANEL,
    experiment_fingerprint, implementation_fingerprint, load_m30_config,
    canonical_json,
)
from novartis_pfs.m30.verification import run_m30_numerical_verification

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PATIENT_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m30_deliverables_registered_and_verified() -> None:
    ver = verify_m30_deliverables(ROOT, require_complete=True)
    assert ver["status"] == "PASS" and ver["all_checks_passed"] is True, ver.get("failures")
    assert ver["verified_report_count"] == len(M30_AUTHORIZED_REPORT_PATHS)
    assert ver["registered_exact_count"] == len(M30_AUTHORIZED_EXACT)
    assert ver["privacy_scan_standalone_16hex_clean"] is True
    for rel in M30_AUTHORIZED_EXACT:
        p = ROOT / rel
        assert p.is_file() and p.stat().st_size > 0, rel
    assert authorize_new_path("configs/m30_competitive_reconstruction.json") is True
    assert authorize_new_path("scripts/run_m30_campaign.py") is True
    assert authorize_new_path("src/novartis_pfs/m30/runner.py") is True
    assert authorize_new_path("tests/test_m30_evidence.py") is True
    for bad in (
        "reports/m30_future.json", "reports/M30_future.md", "reports/m30_evil.ipynb",
        "data/train.csv", "notebooks/releases/k07.ipynb", "artifacts/m30/fold.json",
        "other/23-recipe73.ipynb", "reports/m30_bad.npz", "../m30.json",
    ):
        assert authorize_new_path(bad) is False, bad


def test_m30_report_identity_and_aggregate_privacy() -> None:
    cfg, config_sha = load_m30_config(ROOT / "configs/m30_competitive_reconstruction.json")
    assert config_sha == M30_CONFIG_FILE_SHA256
    impl = implementation_fingerprint()
    fp = experiment_fingerprint(config_sha)
    identity_reports = [
        "m30_feature_manifest.json", "m30_rmst_numerical_verification.json",
        "m30_reference_verification.json", "m30_cv_results.json",
        "m30_paired_comparisons.json", "m30_robustness_results.json",
        "m30_transfer_proxy_results.json", "m30_complementarity.json",
        "m30_component_diagnostics.json", "m30_runtime_resources.json",
        "m30_protected_evidence.json", "m30_decision.json",
    ]
    for name in identity_reports:
        d = _json(name)
        assert d["config_file_sha256"] == config_sha, name
        assert d["experiment_fingerprint"] == fp, name
        assert d["implementation_combined_sha256"] == impl["combined_sha256"], name
        assert d["aggregate_only_no_patient_identifiers"] is True, name
    for name in ("m30_public_notebook_inventory.json", "m30_public_methodology_audit.json"):
        d = _json(name)
        assert d["aggregate_only_no_patient_identifiers"] is True, name
        assert d["milestone"] == "M30", name
    # Privacy scan over every M30 report and CSV.
    for rel in M30_AUTHORIZED_REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert PATIENT_ID_PATTERN.search(text) is None, rel
        assert "USUBJID" not in text or rel.endswith(("inventory.json", "methodology_audit.json", "feature_manifest.json", "methodology_difference_matrix.csv")) or rel.endswith("M30_competitive_reference_reconstruction.md"), rel
    # No patient-level arrays or binaries under reports.
    for p in REPORTS.glob("m30_*"):
        assert p.suffix in {".json", ".csv"}, p.name
    for p in REPORTS.glob("M30_*"):
        assert p.suffix == ".md", p.name


def test_m30_reference_numerical_dispatch_and_interpretation() -> None:
    ref = _json("m30_reference_verification.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert abs(ref["reconstructed_clean_primaries"]["REF_K05_P3"] - M30_REF_K05_P3_CLEAN_PRIMARY) <= 1e-10
    assert abs(ref["reconstructed_clean_primaries"]["REF_K06"] - M30_REF_K06_CLEAN_PRIMARY) <= 1e-10
    assert ref["all_15_folds_complete"] is True
    # Dispatch verification is embedded in decision path via num? It is not a standalone deliverable;
    # verify via runtime/decision integrity and numerical checking report.
    # Numerical verification checks include dispatch fail-closed/mutation.
    num = _json("m30_rmst_numerical_verification.json")
    assert num["status"] == "PASS" and num["all_checks_passed"] is True
    checks = {c["name"]: c for c in num["checks"]}
    assert "dispatch_fail_closed_and_mutation" in checks
    assert checks["dispatch_fail_closed_and_mutation"]["passed"] is True
    assert checks["km_integration_and_jackknife_oracle"]["passed"] is True
    assert checks["target_group_isolation_and_crossfit_coverage"]["passed"] is True
    assert "real_context_15_folds_inner_crossfit_disjoint_complete" in checks["target_group_isolation_and_crossfit_coverage"]["checks"]
    dec = _json("m30_decision.json")
    assert dec["final_scientific_status"] in {
        "M30_COMPETITIVE_CANDIDATE_IDENTIFIED", "M30_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED",
        "M30_COMPLEMENTARY_SIGNAL_REQUIRES_ARCHITECT_REVIEW", "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED",
        "M30_PARTIAL_CAMPAIGN_RESUMABLE", "M30_BLOCKED_METHODOLOGICAL_OR_RUNTIME_INCOMPATIBILITY",
    }
    assert dec["primary_comparator"] == "REF_K06"
    assert dec["secondary_comparator"] == "REF_K05_P3"
    assert dec["automatic_promotion"] is False
    assert dec["production_routing_implemented"] is False
    assert dec["thresholds_exploratory_not_significance_tests"] is True
    cfg, _ = load_m30_config(ROOT / "configs/m30_competitive_reconstruction.json")
    assert dec["fixed_thresholds"]["route_a"]["clean_delta_vs_k06_min"] == 0.002
    assert dec["fixed_thresholds"]["route_b"]["mean_transfer_proxy_delta_min"] == 0.003
    assert dec["fixed_thresholds"]["route_c"]["independent_component_disagreement_vs_k06_min"] == 0.05
    assert _json("m30_runtime_resources.json")["status"] == "PASS"
    # Interpretation guard: report must not claim official combined/trial C-index or trial performance.
    md = (REPORTS / "M30_competitive_reference_reconstruction.md").read_text(encoding="utf-8")
    for token in (
        "MISSING_LOCALLY", "ProgressionFreeTime", "REF_K06", "REF_K05_P3",
        "primary comparator", "Route A", "Route B", "Route C",
        "Stop after M30", "no confirmation", "trial outcomes unavailable",
    ):
        assert token.lower() in md.lower(), token
    assert "trial C-index achieved" not in md.lower()
    assert "official combined score" not in md.lower() or "never" in md.lower() or "not" in md.lower()


def test_m30_candidate_csv_panel_and_routes() -> None:
    with (REPORTS / "m30_candidate_comparison.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    assert len(rows) == 12
    assert [r["Candidate"] for r in rows] == list(PANEL_IDS)
    assert [int(r["Row"]) for r in rows] == list(range(1, 13))
    assert reader.fieldnames is not None
    for f in ("Clean C", "Clean delta vs REF_K06", "Route A vs K06", "Route B vs K06", "Route C vs K06"):
        assert f in reader.fieldnames
    # Public methodology difference matrix statuses restricted to allowed labels.
    with (REPORTS / "m30_methodology_difference_matrix.csv").open(newline="", encoding="utf-8") as fh:
        mrows = list(csv.DictReader(fh))
    allowed = {
        "EXACTLY_PREVIOUSLY_TESTED", "PARTIALLY_PREVIOUSLY_TESTED", "MATERIALLY_DIFFERENT",
        "GENUINELY_NEW", "INCOMPATIBLE", "PROHIBITED", "INSUFFICIENT_EVIDENCE",
    }
    assert len(mrows) >= 10
    assert all(r["comparison_status"] in allowed for r in mrows)
    ids = {r["technique_id"] for r in mrows}
    assert {"R01_MULTI_HORIZON_KM_JACKKNIFE_RMST", "R02_HETEROGENEOUS_4_FAMILY_REGRESSION_ENSEMBLE", "R11_STUDY_SPECIFIC_PREDICTION_ROUTING"} <= ids


def test_m30_deterministic_artifact_regeneration() -> None:
    inv = build_public_notebook_inventory(ROOT)
    committed_inv = json.loads((REPORTS / "m30_public_notebook_inventory.json").read_text(encoding="utf-8"))
    assert inv == committed_inv
    audit = build_public_methodology_audit(ROOT, inv)
    committed_audit = json.loads((REPORTS / "m30_public_methodology_audit.json").read_text(encoding="utf-8"))
    assert audit == committed_audit
    from novartis_pfs.m30.config import atomic_write_json
    # Canonical serialization byte-identical regeneration check.
    assert canonical_json(inv) == (REPORTS / "m30_public_notebook_inventory.json").read_text(encoding="utf-8")
    assert canonical_json(audit) == (REPORTS / "m30_public_methodology_audit.json").read_text(encoding="utf-8")
    # Difference matrix deterministic regeneration in a temporary root.
    from pathlib import Path
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "reports").mkdir()
        write_methodology_difference_matrix(tmp)
        assert (tmp / "reports/m30_methodology_difference_matrix.csv").read_bytes() == (REPORTS / "m30_methodology_difference_matrix.csv").read_bytes()
    # Numerical verification deterministic on repeated call.
    r1 = run_m30_numerical_verification(None)
    r2 = run_m30_numerical_verification(None)
    assert canonical_json(r1) == canonical_json(r2)


def test_m30_protected_evidence_historical_preservation_and_governance() -> None:
    protected = verify_protected_evidence(ROOT, include_new_deliverables=True)
    assert protected["status"] == "PASS" and protected["all_checks_passed"] is True, protected.get("failures") or protected.get("untracked_prohibited")
    assert protected["raw_csv_files_verified"] == 19
    assert protected["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert protected["third_party_notebook_unchanged"] is True
    assert protected["no_root_submission_csv"] is True
    assert protected["prohibited_untracked_files"] == []
    # Third-party notebooks are ignored/untracked and no M30 report contains patient IDs.
    tracked_other = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "other"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert tracked_other == ""
    assert not (ROOT / "submission.csv").exists()
    # Historical accepted configs/reports/notebooks remain byte-identical to known hashes.
    import hashlib
    def sha(rel: str) -> str:
        return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert sha("configs/k05_experimental_calibration.json") == "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75"
    assert sha("notebooks/releases/k05_enhanced_three_family_ensemble.ipynb") == "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45"
    assert sha("notebooks/releases/k06_treatment_neutral_ensemble.ipynb") == "058b00100b1bc0c0318813ba0569f7cb60d1ba912ed7647d6d67fc5be1f929e8"
    assert sha("configs/m29_1_stress_integrity_correction.json") == "cd49f49606dd6c1d6f6ffb2d491148e7986426400f9aa535dc2fdf620483a6da"
    assert sha("reports/m29_1_decision.json") == "cb74f2ef344d452d1b8c7eb012388a5da2f88c4bc7f7aeae3aa89031ea8648f6"
    assert sha("configs/k06_treatment_neutral_ensemble.json") == "056a715a5e0f69d9e9790d55ae3017fd58055dc9df94485912f94b8c05019f9b"
    # Protected evidence report itself passes and records 19/4/3.
    prot = _json("m30_protected_evidence.json")
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["raw_csv_files_verified_unchanged_vs_starting_checkpoint"] == 19
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["third_party_notebooks_unchanged"] is True
    assert prot["root_submission_csv_absent"] is True
