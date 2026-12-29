from __future__ import annotations

import csv
import json
import os
import re
import shutil
from pathlib import Path

from novartis_pfs.governance.m27b_artifacts import (
    M27B_ALLOWED_NEW_CSV,
    M27B_AUTHORIZED_EXACT,
    M27B_AUTHORIZED_NEW_PREFIXES,
    M27B_AUTHORIZED_REPORT_PATHS,
    authorize_new_path,
    verify_m27b_deliverables,
)
from novartis_pfs.m25r_2.protection import verify_protected_evidence
from novartis_pfs.m27b.config import (
    M27B_CONFIG_CANONICAL_SHA256,
    M27B_CONFIG_FILE_SHA256,
    experiment_fingerprint,
    implementation_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PATIENT_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_required_m27b_deliverables_exist_and_identity_matches() -> None:
    for rel in M27B_AUTHORIZED_EXACT:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel
    for rel in M27B_AUTHORIZED_REPORT_PATHS:
        assert (ROOT / rel).is_file(), rel
    for rel in M27B_ALLOWED_NEW_CSV:
        assert (ROOT / rel).is_file()
    impl = implementation_fingerprint()
    # JSON reports parse and carry aggregate-only identity where applicable.
    for name in (
        "m27b_reference_verification.json",
        "m27b_ecog_novelty_audit.json",
        "m27b_ecog_support.json",
        "m27b_crossfit_integrity.json",
        "m27b_numerical_verification.json",
        "m27b_coefficient_diagnostics.json",
        "m27b_cv_results.json",
        "m27b_paired_comparisons.json",
        "m27b_partial_likelihood.json",
        "m27b_robustness_results.json",
        "m27b_complementarity.json",
        "m27b_runtime_resources.json",
        "m27b_decision.json",
        "m27b_protected_evidence.json",
    ):
        payload = _json(name)
        assert isinstance(payload, dict)
        if name not in ("m27b_protected_evidence.json",):
            assert payload.get("config_file_sha256") == M27B_CONFIG_FILE_SHA256 or payload.get("config_sha256") == M27B_CONFIG_FILE_SHA256, name
        if name not in ("m27b_reference_verification.json", "m27b_ecog_novelty_audit.json",
                        "m27b_ecog_support.json", "m27b_numerical_verification.json",
                        "m27b_protected_evidence.json"):
            assert payload.get("experiment_fingerprint") == experiment_fingerprint(M27B_CONFIG_FILE_SHA256), name
            assert (
                payload.get("implementation_combined_sha256") == impl["combined_sha256"]
                or payload.get("implementation", {}).get("combined_sha256") == impl["combined_sha256"]
            ), name
    # Reference exact reconstruction.
    ref = _json("m27b_reference_verification.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert abs(ref["reconstructed_clean_primary"] - 0.6521840059161509) <= 1e-10
    assert ref["primary_abs_diff"] <= 1e-10
    # Numerical verification.
    num = _json("m27b_numerical_verification.json")
    assert num["status"] == "PASS" and num["all_checks_passed"] is True and num["failed_checks"] == []
    # Novelty audit contrast-only relationship must not falsely equal an existing feature.
    nov = _json("m27b_ecog_novelty_audit.json")
    assert nov["outcomes_used"] is False
    assert nov["relationship_assessment"]["identical_to_existing_feature"] is False
    assert nov["relationship_assessment"]["deterministic_transformation_of_existing_features"] is False
    assert nov["inventory_counts_by_system"]["K05_P3"] >= 7
    assert nov["inventory_counts_by_system"]["M8C.4"] >= 12
    # Support and cross-fitting integrity.
    sup = _json("m27b_ecog_support.json")
    assert sup["clean_availability"]["n_patients"] == 974
    assert sup["clean_availability"]["both_observations_count"] > 0
    assert sup["outer_training_fold_support"]["all_folds_all_arms_supported"] is True
    assert sup["outer_training_fold_support"]["support_failures"] == []
    cf = _json("m27b_crossfit_integrity.json")
    assert cf["status"] == "PASS"
    assert cf["outer_folds_complete"] == 15 and cf["inner_folds_total"] == 45
    assert cf["all_inner_partitions_disjoint_and_cover_outer_training"] is True
    assert cf["all_inner_oof_complete_one_to_one"] is True
    assert cf["outer_validation_contamination_detected"] is False
    # CV / paired / decision structure and consistency.
    cv = _json("m27b_cv_results.json")
    assert len(cv["rows"]) == 4
    assert cv["reference_primary_abs_diff"] <= 1e-10
    assert abs(cv["rows"][0]["clean_primary"] - 0.6521840059161509) <= 1e-10
    paired = _json("m27b_paired_comparisons.json")
    assert len(paired["comparisons"]) == 5
    assert paired["bootstrap"]["replicates"] == 2000
    assert paired["bootstrap"]["seed"] == 3201
    assert paired["bootstrap"]["valid_replicates"] > 0
    for comp in paired["comparisons"]:
        b = comp["bootstrap"]
        assert b["bootstrap_95ci_low"] <= b["bootstrap_90ci_low"] <= b["bootstrap_90ci_high"] <= b["bootstrap_95ci_high"]
        assert "tie_adjusted_recovered_equivalent_pairs" in comp
        assert "net_equivalent_pair_improvement" in comp
    dec = _json("m27b_decision.json")
    assert dec["final_scientific_status"] in (
        "M27B_COMPETITIVE_CANDIDATE_FOR_REVIEW",
        "M27B_COMPETITIVE_PRIORITY_UNRESOLVED",
        "M27B_COMPETITIVE_PRIORITY_NOT_SUPPORTED",
    )
    assert dec["eligible_candidate"] == "M27B_ECOG_CHANGE"
    assert len(dec["point_conditions"]) == 8
    assert dec["automatic_promotion"] is False
    # Robustness complete dropout invariant true.
    rob = _json("m27b_robustness_results.json")
    assert rob["complete_dropout_invariance"]["all_exact"] is True
    assert rob["complete_dropout_invariance"]["violation_count"] == 0
    pl = _json("m27b_partial_likelihood.json")
    assert pl["no_pooled_oof_likelihood_ratio_test"] is True
    assert pl["no_chi_square_significance"] is True
    assert pl["no_discovery_p_values"] is True
    cal = _json("m27b_coefficient_diagnostics.json")
    for arm in ("M27B_ECOG_CHANGE", "M27B_ECOG_LATEST_CONTROL", "M27B_ECOG_NOISE_CONTROL"):
        st = cal["stability_by_arm"][arm]
        assert st["all_folds_converged"] and st["all_folds_kkt_satisfied"]
        assert st["max_kkt_violation"] <= 1e-6
    # CSV exact four rows.
    with (REPORTS / "m27b_candidate_comparison.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert [r["candidate_id"] for r in rows] == [
        "REF_K05_P3", "M27B_ECOG_CHANGE",
        "M27B_ECOG_LATEST_CONTROL", "M27B_ECOG_NOISE_CONTROL",
    ]
    # All committed M27B reports aggregate-only and privacy-clean.
    for rel in M27B_AUTHORIZED_REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert PATIENT_ID_PATTERN.search(text) is None, rel
    # Markdown includes required high-level content and governance acceptance statements.
    md = (REPORTS / "M27B_ecog_incremental_risk_correction.md").read_text(encoding="utf-8")
    for token in (
        "M27AR_COMPLETE_FORMAL_SCREENING_NOT_RECOMMENDED",
        "formal real-patient BIRS screening is discontinued",
        "Method D is not qualified",
        "K05 remains immutable",
        "REF_K05_P3",
        "complete ECOG dropout",
        "No automatic promotion",
        "stop after M27B",
    ):
        assert token.lower() in md.lower(), token
    assert not (ROOT / "submission.csv").exists()


def test_m27b_evidence_references_and_protected_status() -> None:
    protected = _json("m27b_protected_evidence.json")
    assert protected["aggregate_only_no_patient_identifiers"] is True
    assert protected["no_root_submission_csv"] is True
    assert protected["confirmation_partition_accessed"] is False
    hp = protected["historical_protection_verifier"]
    assert hp["status"] == "PASS" and hp["all_checks_passed"] is True
    current = verify_protected_evidence(ROOT, include_new_deliverables=True)
    assert current["status"] == "PASS" and current["all_checks_passed"] is True
    assert current["raw_csv_files_verified"] == 19
    assert current["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert current["private_m9_4b_contents_parsed"] is False
    assert current["third_party_notebook_unchanged"] is True
    ver = verify_m27b_deliverables(ROOT, require_complete=True)
    assert ver["status"] == "PASS" and ver["all_checks_passed"] is True
    assert ver["verified_report_count"] == len(M27B_AUTHORIZED_REPORT_PATHS)
    assert ver["privacy_scan_standalone_16hex_clean"] is True


def test_m27b_governance_path_authorization_and_tamper_rejection(tmp_path: Path) -> None:
    assert authorize_new_path("configs/m27b_ecog_incremental_risk.json") is True
    assert authorize_new_path("src/novartis_pfs/m27b/ecog.py") is True
    assert authorize_new_path("tests/test_m27b_support.py") is True
    assert authorize_new_path("reports/m27b_candidate_comparison.csv") is True
    for bad in (
        "reports/m27b_unknown.md", "reports/m27b_future/result.json",
        "reports/M27B_future.md", "reports/m28b_future.md",
        "notebooks/releases/k06.ipynb", "data/train.csv",
        "artifacts/m27b/checkpoint.json", "reports/m27b_evil.ipynb",
        "reports/m27b_evil.bin", "../m27b_evil.md", "/tmp/m27b_evil.md",
        "reports/m27b_extra.csv",
    ):
        assert authorize_new_path(bad) is False, bad
    fixture = tmp_path / "repo"
    fixture.mkdir()
    for rel in M27B_AUTHORIZED_EXACT:
        src = ROOT / rel
        dst = fixture / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    assert verify_m27b_deliverables(fixture, require_complete=True)["status"] == "PASS"
    extra = fixture / "reports/m27b_unknown.md"
    extra.write_text("unknown\n", encoding="utf-8")
    res = verify_m27b_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert "unexpected_m27b_report_path:reports/m27b_unknown.md" in res["failures"]
    extra.unlink()
    target = fixture / "reports/m27b_decision.json"
    backup = target.read_bytes()
    target.unlink()
    res = verify_m27b_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert "missing_m27b_deliverable:reports/m27b_decision.json" in res["failures"]
    target.write_bytes(backup)
    victim = fixture / "reports/m27b_reference_verification.json"
    victim_backup = victim.read_bytes()
    victim.unlink()
    os.symlink(ROOT / "reports/m27b_reference_verification.json", victim)
    res = verify_m27b_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert any(x.startswith("symlink_rejected:reports/m27b_reference_verification.json") for x in res["failures"])
    victim.unlink()
    victim.write_bytes(victim_backup)
    # Privacy standalone 16-hex pattern rejected.
    dummy = "01234567" + "89abcdef"
    priv = fixture / "reports/m27b_numerical_verification.json"
    priv_backup = priv.read_bytes()
    priv.write_text('{"id":"' + dummy + '"}\n', encoding="utf-8")
    res = verify_m27b_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert "patient_identifier_pattern_in_m27b_report:reports/m27b_numerical_verification.json" in res["failures"]
    priv.write_bytes(priv_backup)
    assert verify_m27b_deliverables(fixture)["status"] == "PASS"
