"""M22.1 comparator-role integrity and correction regression tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.m22.config import E_TO_B, B_TO_E, load_m22_config, config_fingerprint
from novartis_pfs.m22_1.correction import (
    EXPECTED_HISTORICAL_M22_REPORT_SHA256,
    EXPECTED_M22_DECISION_SHA256,
    M22_1CorrectionError,
    _corresponding_ids,
    run_m22_1_correction,
)

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_m22_1_historical_bytes_preserved_and_outputs_exist() -> None:
    hist = ROOT / "reports/m22_documentation_sensitivity.json"
    dec = ROOT / "reports/m22_decision_assessment.json"
    assert hashlib.sha256(hist.read_bytes()).hexdigest() == EXPECTED_HISTORICAL_M22_REPORT_SHA256
    assert hashlib.sha256(dec.read_bytes()).hexdigest() == EXPECTED_M22_DECISION_SHA256
    for rel in (
        "reports/M22_1_documentation_comparator_erratum.md",
        "reports/m22_1_documentation_sensitivity.json",
        "reports/m22_1_comparator_integrity.json",
        "reports/m22_1_scientific_payload_comparison.json",
    ):
        assert (ROOT / rel).is_file(), rel
    cfg, sha = load_m22_config(ROOT / "configs/m22_prevalence_aware_toxicity.json")
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    corr = _load("m22_1_documentation_sensitivity.json")
    integ = _load("m22_1_comparator_integrity.json")
    comp = _load("m22_1_scientific_payload_comparison.json")
    for rec in (corr, integ, comp):
        assert rec["config_sha256"] == sha
        assert rec["experiment_fingerprint"] == fp
        assert rec["aggregate_only_no_patient_identifiers"] is True


def test_m22_1_exact_corrected_homogeneous_fields_and_heterogeneous_label() -> None:
    corr = _load("m22_1_documentation_sensitivity.json")
    b02 = corr["per_candidate"]["B02_BURDEN"]
    assert abs(b02["standalone_diagnostic_minus_standalone_candidate"] - (-0.0014060258808663)) <= 1e-12
    assert abs(b02["ensemble_diagnostic_minus_ensemble_candidate"] - (-0.0000522028394354)) <= 1e-12
    comp = b02["diagnostic_documentation_only_comparison"]
    assert comp["candidate_kind"] == "standalone"
    assert comp["homogeneous_diagnostic_comparator"] == "D01_DOCUMENTATION_ONLY"
    assert comp["standalone_diagnostic_minus_standalone_candidate"] == b02["standalone_diagnostic_minus_standalone_candidate"]
    assert comp["ensemble_diagnostic_minus_ensemble_candidate"] == b02["ensemble_diagnostic_minus_ensemble_candidate"]
    het = comp["heterogeneous_descriptive_cross_panel_comparisons"]
    assert "HETEROGENEOUS" in het["label"]
    assert abs(het["standalone_diagnostic_minus_ensemble_candidate"] - (-0.007237710092615979)) <= 1e-12
    hist = comp["historical_m22_field_preserved_for_audit"]
    assert hist["field_name"] == "diagnostic_minus_ensemble_primary"
    assert abs(hist["historical_value"] - (-0.007237710092615979)) <= 1e-12
    assert hist["exact_code_path_match"] is True
    assert hist["historical_condition_3_triggered_unchanged"] is True
    e02 = corr["per_candidate"]["E02"]
    assert e02["diagnostic_documentation_only_comparison"]["candidate_kind"] == "ensemble"
    assert e02["diagnostic_documentation_only_comparison"]["homogeneous_diagnostic_comparator"] == "ED01"
    assert abs(e02["ensemble_diagnostic_minus_ensemble_candidate"] - (-0.0000522028394354)) <= 1e-12


def test_m22_1_every_candidate_comparator_role_and_warning_integrity() -> None:
    hist = _load("m22_documentation_sensitivity.json")
    corr = _load("m22_1_documentation_sensitivity.json")
    integ = _load("m22_1_comparator_integrity.json")
    dec = _load("m22_decision_assessment.json")
    prim = {k: float(v) for k, v in dec["candidate_clean_primaries"].items()}
    d01 = float(hist["diagnostic_documentation_only_models"]["D01_standalone_primary"])
    ed01 = float(hist["diagnostic_documentation_only_models"]["ED01_ensemble_primary"])
    for mid, old in hist["per_candidate"].items():
        kind, b_id, e_id = _corresponding_ids(mid)
        assert kind in ("standalone", "ensemble")
        rec = corr["per_candidate"][mid]
        assert rec["documentation_specialization_warning"] == old["documentation_specialization_warning"]
        assert rec["warning_conditions_triggered"] == old["warning_conditions_triggered"]
        assert abs(rec["standalone_diagnostic_minus_standalone_candidate"] - (d01 - prim[b_id])) <= 1e-14
        assert abs(rec["ensemble_diagnostic_minus_ensemble_candidate"] - (ed01 - prim[e_id])) <= 1e-14
        matched_comp = rec["diagnostic_documentation_only_comparison"]["homogeneous_diagnostic_comparator"]
        matched_value = rec["diagnostic_documentation_only_comparison"]["homogeneous_candidate_primary"]
        if kind == "standalone":
            assert matched_comp == "D01_DOCUMENTATION_ONLY"
            assert matched_value == prim[mid]
            assert rec["diagnostic_documentation_only_comparison"]["homogeneous_diagnostic_minus_candidate"] == pytest.approx(d01 - prim[mid], abs=1e-14)
        else:
            assert matched_comp == "ED01"
            assert matched_value == prim[mid]
            assert rec["diagnostic_documentation_only_comparison"]["homogeneous_diagnostic_minus_candidate"] == pytest.approx(ed01 - prim[mid], abs=1e-14)
        expected_cond3 = bool((d01 if kind == "standalone" else ed01) >= prim[mid] - 0.0005)
        assert rec["diagnostic_documentation_only_comparison"]["condition_3_triggered_within_0.0005"] == expected_cond3
        assert expected_cond3 == old["diagnostic_documentation_only_comparison"]["condition_3_triggered_within_0.0005"]
    assert integ["status"] == "PASS" and integ["all_checks_passed"] is True
    assert integ["qualification_decisions_changed"] is False
    assert integ["counts"]["historical_field_code_path_matches"] == integ["counts"]["candidates_checked"]
    assert integ["counts"]["condition_3_comparator_matches"] == integ["counts"]["candidates_checked"]
    assert sorted(dec["documentation_specialization_warnings"]) == sorted(
        k for k, v in corr["per_candidate"].items() if v["documentation_specialization_warning"]
    )


def test_m22_1_payload_comparison_confirms_no_scientific_or_decision_change() -> None:
    comp = _load("m22_1_scientific_payload_comparison.json")
    assert comp["status"] == "PASS"
    assert comp["scientific_results_and_decisions_unchanged"] is True
    assert comp["all_historical_non_comparator_fields_unchanged"] is True
    assert comp["intentional_corrections"]["changed_scientific_payload_fields"] == []
    assert comp["intentional_corrections"]["qualification_decisions_changed"] is False
    assert comp["historical_m22_report_modified"] is False
    assert comp["decision_file_modified"] is False
    assert all(comp["unchanged_checks"].values())


def test_m22_1_detector_rejects_tampered_historical_report(tmp_path: Path) -> None:
    # Copy only minimal paths and confirm fail-closed on modified evidence.
    (tmp_path / "reports").mkdir(parents=True)
    (tmp_path / "src/novartis_pfs/m22").mkdir(parents=True)
    (tmp_path / "configs").mkdir(parents=True)
    for rel in (
        "reports/m22_documentation_sensitivity.json",
        "reports/m22_decision_assessment.json",
        "src/novartis_pfs/m22/pair_diagnostics.py",
        "configs/m22_prevalence_aware_toxicity.json",
        "configs/m3_validation.json",
        "reports/m3_fold_manifest.json",
        "reports/m3_robustness_protocol.json",
    ):
        src = ROOT / rel
        if src.is_file():
            dst = tmp_path / rel
            dst.write_bytes(src.read_bytes())
    p = tmp_path / "reports/m22_documentation_sensitivity.json"
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(M22_1CorrectionError):
        run_m22_1_correction(tmp_path)
