from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from novartis_pfs.governance.m28_artifacts import (
    M28_ALLOWED_NEW_CSV,
    M28_AUTHORIZED_EXACT,
    M28_AUTHORIZED_NEW_PREFIXES,
    M28_AUTHORIZED_REPORT_PATHS,
    authorize_new_path,
    verify_m28_deliverables,
)
from novartis_pfs.m25r_2.protection import verify_protected_evidence
from novartis_pfs.m28.config import (
    M28_CONFIG_CANONICAL_SHA256,
    M28_CONFIG_FILE_SHA256,
    experiment_fingerprint,
    implementation_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PATIENT_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m28_deliverables_identities_and_reports() -> None:
    for rel in M28_AUTHORIZED_EXACT:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel
    for rel in M28_AUTHORIZED_REPORT_PATHS:
        assert (REPORTS / Path(rel).name).is_file(), rel
    impl = implementation_fingerprint()
    fp = experiment_fingerprint(M28_CONFIG_FILE_SHA256)
    for name in (
        "m28_novelty_audit.json", "m28_reference_verification.json",
        "m28_teacher_crossfit.json", "m28_feature_contract.json",
        "m28_student_fidelity.json", "m28_numerical_verification.json",
        "m28_cv_results.json", "m28_paired_comparisons.json",
        "m28_robustness_results.json", "m28_transfer_proxy_results.json",
        "m28_complementarity.json", "m28_runtime_resources.json",
        "m28_decision.json", "m28_protected_evidence.json",
    ):
        d = _json(name)
        assert isinstance(d, dict), name
        if name != "m28_protected_evidence.json":
            assert d.get("config_file_sha256") == M28_CONFIG_FILE_SHA256 or d.get("config_sha256") == M28_CONFIG_FILE_SHA256, name
        if name in ("m28_cv_results.json", "m28_paired_comparisons.json", "m28_robustness_results.json",
                    "m28_transfer_proxy_results.json", "m28_complementarity.json",
                    "m28_student_fidelity.json", "m28_teacher_crossfit.json"):
            assert d.get("experiment_fingerprint") == fp, name
            assert d.get("implementation_combined_sha256") == impl["combined_sha256"], name
    num = _json("m28_numerical_verification.json")
    assert num["status"] == "PASS" and num["all_checks_passed"] is True and num["failed_checks"] == []
    ref = _json("m28_reference_verification.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert abs(ref["reconstructed_clean_primary"] - 0.6521840059161509) <= 1e-10
    assert ref["primary_abs_diff"] <= 1e-10
    assert ref["all_44_scenarios_predicted"] is True
    tc = _json("m28_teacher_crossfit.json")
    assert tc["status"] == "PASS" and tc["outer_folds_complete"] == 15 and tc["inner_folds_complete"] == 45
    assert tc["one_to_one_coverage_and_finite_targets"] is True
    assert tc["no_self_target_exposure"] is True
    assert tc["m27b_reused_cache_validation"]["all_matched_exact"] is True
    fc = _json("m28_feature_contract.json")
    assert fc["student_feature_space"]["raw_count"] == 30
    assert fc["prohibited_features_absent"] is True
    assert fc["teacher_exclusive_features"]["transfer_only_count"] > 0
    nov = _json("m28_novelty_audit.json")
    assert nov["direct_previous_knowledge_distillation_implementation_found"] is False
    assert nov["teacher_information_scope"]["student_uses_only_compact_30"] is True
    cv = _json("m28_cv_results.json")
    assert len(cv["rows"]) == 7
    assert cv["reference_primary_abs_diff"] <= 1e-10
    assert abs(cv["rows"][0]["clean_primary"] - 0.6521840059161509) <= 1e-10
    pair = _json("m28_paired_comparisons.json")
    assert pair["bootstrap"]["replicates"] == 2000 and pair["bootstrap"]["seed"] == 3201
    assert pair["bootstrap"]["valid_replicates"] > 0
    # Required matched and reference comparisons present.
    pair_keys = {f"{r['candidate']}__vs__{r['comparator']}" for r in pair["comparisons"]}
    for required in (
        "M28_D1_PURE_DISTILLATION__vs__CTRL_COMPACT_SUPERVISED",
        "M28_D2_HYBRID_STUDENT__vs__CTRL_COMPACT_SUPERVISED",
        "M28_D3_TEACHER_DISTILLED__vs__CTRL_CONVENTIONAL_ENSEMBLE",
        "M28_D4_TEACHER_HYBRID__vs__CTRL_CONVENTIONAL_ENSEMBLE",
        "M28_D1_PURE_DISTILLATION__vs__REF_K05_P3",
        "M28_D2_HYBRID_STUDENT__vs__REF_K05_P3",
        "M28_D3_TEACHER_DISTILLED__vs__REF_K05_P3",
        "M28_D4_TEACHER_HYBRID__vs__REF_K05_P3",
        "M28_D1_PURE_DISTILLATION__vs__M28_D2_HYBRID_STUDENT",
        "M28_D3_TEACHER_DISTILLED__vs__M28_D4_TEACHER_HYBRID",
        "NORMALIZED_TEACHER_DIAGNOSTIC__vs__REF_K05_P3",
    ):
        assert required in pair_keys, required
    rob = _json("m28_robustness_results.json")
    assert rob["all_45_evaluated_states"][0] == "clean" and len(rob["all_45_evaluated_states"]) == 45
    assert rob["representation_noop"]["compact_noop_invariance_all_passed"] is True
    assert all(c["D1_exact_prediction_invariance"] and c["D2_exact_prediction_invariance"]
               for c in rob["representation_noop"]["compact_noop_D1_D2_invariance_checks"])
    tr = _json("m28_transfer_proxy_results.json")
    assert len(tr["transfer_proxy_scenarios"]) == 8
    assert tr["pseudo_domain_diagnostics"]["eligible_domains"]
    assert all(
        len(r["scenario_primaries"]) == 8
        for r in tr["rows"].values() if "scenario_primaries" in r
    )
    fid = _json("m28_student_fidelity.json")
    assert "pearson" in fid["primary_summary"]
    assert "comparable_pair_teacher_student_disagreement_fraction" in fid["primary_summary"]
    dec = _json("m28_decision.json")
    assert dec["final_scientific_status"] in (
        "M28_CLEAN_COMPETITIVE_CANDIDATE_IDENTIFIED",
        "M28_TRANSFER_ROBUST_CANDIDATE_IDENTIFIED",
        "M28_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED",
        "M28_DIAGNOSTIC_IMPROVEMENT_ONLY",
        "M28_NO_COMPETITIVE_CANDIDATE_IDENTIFIED",
    )
    assert dec["automatic_promotion"] is False
    assert set(dec["route_results"]) == {
        "M28_D1_PURE_DISTILLATION", "M28_D2_HYBRID_STUDENT",
        "M28_D3_TEACHER_DISTILLED", "M28_D4_TEACHER_HYBRID",
    }
    with (REPORTS / "m28_candidate_comparison.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 7
    assert [r["Candidate"] for r in rows] == [
        "REF_K05_P3", "CTRL_COMPACT_SUPERVISED", "CTRL_CONVENTIONAL_ENSEMBLE",
        "M28_D1_PURE_DISTILLATION", "M28_D2_HYBRID_STUDENT",
        "M28_D3_TEACHER_DISTILLED", "M28_D4_TEACHER_HYBRID",
    ]
    for rel in M28_AUTHORIZED_REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert PATIENT_ID_PATTERN.search(text) is None, rel
    md = (REPORTS / "M28_knowledge_distillation_survival.md").read_text(encoding="utf-8")
    for token in (
        "REF_K05_P3", "CTRL_COMPACT_SUPERVISED", "CTRL_CONVENTIONAL_ENSEMBLE",
        "M28_D1_PURE_DISTILLATION", "M28_D4_TEACHER_HYBRID", "44",
        "matched", "Route A", "Route B", "stop", "not proof", "no automatic",
    ):
        assert token.lower() in md.lower(), token
    assert not (ROOT / "submission.csv").exists()


def test_m28_protected_evidence_and_governance_paths(tmp_path: Path) -> None:
    protected = _json("m28_protected_evidence.json")
    assert protected["status"] == "PASS" and protected["all_checks_passed"] is True
    hp = protected["historical_protection_verifier"]
    assert hp["status"] == "PASS" and hp["all_checks_passed"] is True
    assert hp["raw_csv_files_verified"] == 19
    assert hp["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert hp["third_party_notebook_unchanged"] is True
    current = verify_protected_evidence(ROOT, include_new_deliverables=True)
    assert current["status"] == "PASS" and current["all_checks_passed"] is True
    ver = verify_m28_deliverables(ROOT, require_complete=True)
    assert ver["status"] == "PASS" and ver["all_checks_passed"] is True
    assert ver["verified_report_count"] == len(M28_AUTHORIZED_REPORT_PATHS)
    assert ver["privacy_scan_standalone_16hex_clean"] is True
    assert authorize_new_path("configs/m28_knowledge_distillation.json") is True
    assert authorize_new_path("src/novartis_pfs/m28/students.py") is True
    assert authorize_new_path("tests/test_m28_support.py") is True
    for bad in (
        "reports/m28_unknown.md", "reports/m28_future/result.json",
        "reports/M28_future.md", "notebooks/releases/k06.ipynb",
        "data/train.csv", "artifacts/m28/checkpoint.json",
        "reports/m28_evil.ipynb", "reports/m28_evil.bin",
        "../m28_evil.md", "/tmp/m28_evil.md", "reports/m28_extra.csv",
    ):
        assert authorize_new_path(bad) is False, bad
    fixture = tmp_path / "repo"
    fixture.mkdir()
    for rel in M28_AUTHORIZED_EXACT:
        src = ROOT / rel
        dst = fixture / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    assert verify_m28_deliverables(fixture, require_complete=True)["status"] == "PASS"
    extra = fixture / "reports/m28_unknown.md"
    extra.write_text("unknown\n", encoding="utf-8")
    res = verify_m28_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert "unexpected_m28_report_path:reports/m28_unknown.md" in res["failures"]
    extra.unlink()
    victim = fixture / "reports/m28_decision.json"
    backup = victim.read_bytes(); victim.unlink()
    res = verify_m28_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert "missing_m28_deliverable:reports/m28_decision.json" in res["failures"]
    victim.write_bytes(backup)
    victim.unlink(); os.symlink(ROOT / "reports/m28_decision.json", victim)
    res = verify_m28_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert any(x.startswith("symlink_rejected:reports/m28_decision.json") for x in res["failures"])
    victim.unlink(); victim.write_bytes(backup)
    priv = fixture / "reports/m28_numerical_verification.json"
    priv_backup = priv.read_bytes()
    synthetic_id = "0123456789" + "abcdef"
    priv.write_text(json.dumps({"id": synthetic_id}) + "\n", encoding="utf-8")
    res = verify_m28_deliverables(fixture)
    assert res["status"] == "FAIL"
    assert "patient_identifier_pattern_in_m28_report:reports/m28_numerical_verification.json" in res["failures"]
    priv.write_bytes(priv_backup)
    assert verify_m28_deliverables(fixture)["status"] == "PASS"
