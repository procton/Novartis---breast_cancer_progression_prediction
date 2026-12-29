from __future__ import annotations

import csv
import json
import os
import re
import shutil
from pathlib import Path

from novartis_pfs.governance.m29_1_artifacts import (
    M29_1_AUTHORIZED_EXACT,
    M29_1_AUTHORIZED_REPORT_PATHS,
    authorize_new_path,
    verify_m29_1_deliverables,
)
from novartis_pfs.m25r_2.protection import verify_protected_evidence
from novartis_pfs.m29_1.config import (
    EXPECTED_CLEAN_PRIMARIES,
    M29_1_CONFIG_FILE_SHA256,
    experiment_fingerprint,
    implementation_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PATIENT_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m29_1_reports_clean_parity_oracle_dispatch_and_decision() -> None:
    for rel in M29_1_AUTHORIZED_EXACT:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel
    assert len(M29_1_AUTHORIZED_REPORT_PATHS) == 12
    assert len(M29_1_AUTHORIZED_EXACT) == 14
    impl = implementation_fingerprint()
    fp = experiment_fingerprint(M29_1_CONFIG_FILE_SHA256)
    json_reports = [
        "m29_1_root_cause.json", "m29_1_scenario_dispatch_verification.json",
        "m29_1_independent_oracle.json", "m29_1_clean_parity.json",
        "m29_1_robustness_results.json", "m29_1_transfer_proxy_results.json",
        "m29_1_paired_comparisons.json", "m29_1_decision.json",
        "m29_1_retrospective_scope.json", "m29_1_runtime_resources.json",
    ]
    for name in json_reports:
        d = _json(name)
        assert d["config_file_sha256"] == M29_1_CONFIG_FILE_SHA256, name
        assert d["experiment_fingerprint"] == fp, name
        assert d["implementation_combined_sha256"] == impl["combined_sha256"], name
        assert d["aggregate_only_no_patient_identifiers"] is True, name
        assert d["original_m29_config_file_sha256"] == "8a13de225847b15404646e2ed57b8949b25dd0c59ad4a65b4a66f5f5592145ef", name
    rc = _json("m29_1_root_cause.json")
    assert rc["confirmed_source_defect"] is True
    assert rc["affected_scientific_outputs"]["original_m29_files_preserved_byte_for_byte"] is True
    assert rc["corroborating_historical_evidence"]["historical_m29_noop_counts_out_of_45"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"] == 44
    assert rc["corroborating_historical_evidence"]["historical_m29_noop_counts_out_of_45"]["T02_COMPLETE_BASELINE_THERAPY_ABLATION"] == 44
    assert rc["corroborating_historical_evidence"]["historical_m29_noop_counts_out_of_45"]["T03_TREATMENT_STRATIFIED_COX"] == 45
    assert rc["corroborating_historical_evidence"]["historical_m29_noop_counts_out_of_45"]["REF_K05_P3"] == 13
    disp = _json("m29_1_scenario_dispatch_verification.json")
    assert disp["status"] == "PASS" and disp["all_checks_passed"] is True
    assert disp["total_scenario_fold_provenance_records_checked"] == 675
    assert disp["fail_closed_interface_probes"]["all_probes_passed"] is True
    assert disp["historical_vs_corrected_noop_counts"]["historical_m29"]["T01_DIRECT_BASELINE_THERAPY_ABLATION"] == 44
    assumed_hist = disp["historical_vs_corrected_noop_counts"]["historical_m29"]
    corrected_noop = disp["historical_vs_corrected_noop_counts"]["corrected_m29_1"]
    assert not all(corrected_noop[rid] == assumed_hist[rid] for rid in assumed_hist)
    assert any(not v for v in disp["historical_vs_corrected_transfer_equals_clean"]["corrected_m29_1"].values()) or all(
        corrected_noop[rid] != assumed_hist[rid] for rid in corrected_noop
    )
    oracle = _json("m29_1_independent_oracle.json")
    assert oracle["status"] == "PASS" and oracle["all_checks_passed"] is True
    assert oracle["scenario_fold_checks"] >= 20
    assert "T05_RARE_DETAIL_PRUNED" in oracle["sentinel_scenarios"]
    assert "HO07_TOXICITY_LONGITUDINAL_REDUCTION" in oracle["sentinel_scenarios"]
    assert all(not f for f in oracle["failures"])
    cp = _json("m29_1_clean_parity.json")
    assert cp["status"] == "PASS" and cp["all_checks_passed"] is True
    assert cp["max_clean_primary_abs_diff"] <= 1e-10
    assert len(cp["clean_primary_parity_rows"]) == len(EXPECTED_CLEAN_PRIMARIES)
    assert cp["original_private_m29_clean_parity"]["folds_compared"] == 15
    for rid, d in cp["original_private_m29_clean_parity"]["clean_panel_prediction_max_abs_diff_by_row"].items():
        assert d <= 1e-12, (rid, d)
    assert cp["leave_one_regime_out_parity"]["status"] == "PASS"
    assert cp["leave_one_regime_out_parity"]["target_ids_identical"] is True
    robust = _json("m29_1_robustness_results.json")
    assert len(robust["all_45_evaluated_states"]) == 45
    assert robust["historical_m29_superseded"]["historical_files_unmodified"] is True
    transfer = _json("m29_1_transfer_proxy_results.json")
    assert len(transfer["transfer_proxy_scenarios"]) == 8
    assert set(transfer["rows"]) == {
        "REF_K05_P3", "T01_DIRECT_BASELINE_THERAPY_ABLATION",
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING", "T05_TEACHER_NEUTRAL_ENSEMBLE",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE", "CTRL_UNSTRATIFIED_NEUTRAL_COX",
    }
    paired = _json("m29_1_paired_comparisons.json")
    assert paired["bootstrap"]["replicates"] == 2000 and paired["bootstrap"]["seed"] == 3201
    assert paired["bootstrap"]["valid_replicates"] > 0
    assert paired["historical_m29_superseded"]["corrected_bootstrap_intervals_recomputed"] is True
    assert len(paired["comparisons"]) >= 12
    dec = _json("m29_1_decision.json")
    assert dec["final_scientific_status"] in {
        "M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED",
        "M29_1_CORRECTED_COMPETITIVE_CANDIDATE_IDENTIFIED",
        "M29_1_CORRECTED_NO_COMPETITIVE_CANDIDATE",
    }
    assert dec["thresholds_unchanged"] is True
    assert dec["candidate_panel_unchanged"] is True
    assert dec["clean_rankings_unchanged"] is True
    assert dec["leave_one_regime_out_unchanged"] is True
    assert dec["historical_m29_comparison"]["historical_files_unmodified"] is True
    assert dec["historical_m29_comparison"]["historical_final_status"] == "M29_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED"
    assert dec["automatic_promotion"] is False
    assert dec["production_routing_implemented"] is False
    assert dec["clean_parity_status"] == "PASS"
    assert dec["dispatch_verification_status"] == "PASS"
    assert dec["independent_oracle_status"] == "PASS"
    assert "leave_one_regime_out_summary" in dec
    assert dec["protected_evidence_check"]["status"] == "PASS"
    retro = _json("m29_1_retrospective_scope.json")
    assert retro["findings"]["M28"]["same_defect_pattern_found"] is False
    assert retro["findings"]["M27B"]["same_defect_pattern_found"] is False
    assert retro["findings"]["M29_original"]["same_defect_pattern_found"] is True
    assert retro["other_affected_historical_milestone_identified"] is False
    rt = _json("m29_1_runtime_resources.json")
    assert rt["status"] == "PASS" and rt["cpu_only"] is True and rt["gpu_used"] is False
    assert rt["fresh_folds_computed"] == 15 and rt["cached_folds_reused"] == 0
    assert rt["historical_m29_paths_unchanged"] is True
    assert rt["protected_evidence_check"]["status"] == "PASS"
    with (REPORTS / "m29_1_candidate_comparison.csv").open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    assert reader.fieldnames == [
        "Candidate", "Clean C", "Clean delta", "Historical transfer mean",
        "Corrected transfer mean", "Corrected transfer delta",
        "Historical worst frozen delta", "Corrected worst frozen delta",
        "Corrected mean schedule delta", "Prediction no-op count",
        "Route A", "Route B", "Route C",
    ]
    assert len(rows) == 8
    assert [r["Candidate"] for r in rows] == [
        "REF_K05_P3", "T01_DIRECT_BASELINE_THERAPY_ABLATION",
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING", "T05_TEACHER_NEUTRAL_ENSEMBLE",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE", "CTRL_UNSTRATIFIED_NEUTRAL_COX",
    ]
    assert abs(float(rows[0]["Clean C"]) - EXPECTED_CLEAN_PRIMARIES["REF_K05_P3"]) <= 1e-10
    for rel in M29_1_AUTHORIZED_REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert PATIENT_ID_PATTERN.search(text) is None, rel
    md = (REPORTS / "M29_1_stress_inference_integrity_correction.md").read_text(encoding="utf-8")
    for token in ("root cause", "Corrected transfer mean", "Route A", "Route B", "Route C", "independent direct oracle", "clean parity", "lorO", "Stop after M29.1"):
        assert token.lower() in md.lower(), token
    # Historical M29 config and key reports remain byte-identical.
    import hashlib
    def sha(p): return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    assert sha("configs/m29_treatment_conditional_survival.json") == "8a13de225847b15404646e2ed57b8949b25dd0c59ad4a65b4a66f5f5592145ef"
    assert sha("reports/m29_decision.json") == "7669fcb132deea349d25b562ae8ed6c93fa241bef73af57be82a4557fa4824a5"
    assert sha("reports/m29_robustness_results.json") == "152f75b9ab65c354308181937526c1afb69f66a0a887547374709b7cd418b030"
    assert sha("reports/m29_cv_results.json") == "2699f987eb32dbc71845b96923f6f0ee2c5dc29bec59f3e9a709bc2e6307c484"
    assert not (ROOT / "submission.csv").exists()


def test_m29_1_protected_evidence_and_governance_paths(tmp_path: Path) -> None:
    current = verify_protected_evidence(ROOT, include_new_deliverables=True)
    assert current["status"] == "PASS" and current["all_checks_passed"] is True
    ver = verify_m29_1_deliverables(ROOT, require_complete=True)
    assert ver["status"] == "PASS" and ver["all_checks_passed"] is True
    assert ver["verified_report_count"] == len(M29_1_AUTHORIZED_REPORT_PATHS)
    assert ver["registered_exact_count"] == len(M29_1_AUTHORIZED_EXACT)
    assert ver["privacy_scan_standalone_16hex_clean"] is True
    assert authorize_new_path("configs/m29_1_stress_integrity_correction.json") is True
    assert authorize_new_path("src/novartis_pfs/m29_1/dispatch.py") is True
    assert authorize_new_path("tests/test_m29_1_support.py") is True
    for bad in ("reports/m29_1_unknown.md", "reports/m29_1_future/x.json", "reports/M29_1_future.md", "notebooks/releases/k06.ipynb", "data/train.csv", "artifacts/m29_1/fold.json", "reports/m29_1_evil.bin", "../m29_1.md"):
        assert authorize_new_path(bad) is False, bad
    fixture = tmp_path / "repo"
    fixture.mkdir()
    for rel in M29_1_AUTHORIZED_EXACT:
        src = ROOT / rel
        dst = fixture / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    assert verify_m29_1_deliverables(fixture, require_complete=True)["status"] == "PASS"
    extra = fixture / "reports/m29_1_unknown.md"
    extra.write_text("unknown\n", encoding="utf-8")
    res = verify_m29_1_deliverables(fixture)
    assert res["status"] == "FAIL" and "unexpected_m29_1_report_path:reports/m29_1_unknown.md" in res["failures"]
    extra.unlink()
    victim = fixture / "reports/m29_1_decision.json"
    backup = victim.read_bytes(); victim.unlink()
    res = verify_m29_1_deliverables(fixture)
    assert res["status"] == "FAIL" and "missing_m29_1_deliverable:reports/m29_1_decision.json" in res["failures"]
    victim.write_bytes(backup)
    victim.unlink(); os.symlink(ROOT / "reports/m29_1_decision.json", victim)
    res = verify_m29_1_deliverables(fixture)
    assert res["status"] == "FAIL" and any(x.startswith("symlink_rejected:reports/m29_1_decision.json") for x in res["failures"])
    victim.unlink(); victim.write_bytes(backup)
    priv = fixture / "reports/m29_1_root_cause.json"
    pb = priv.read_bytes()
    priv.write_text('{"id":"' + ("0123456789" + "abcdef") + '"}\n', encoding="utf-8")
    res = verify_m29_1_deliverables(fixture)
    assert res["status"] == "FAIL" and "patient_identifier_pattern_in_m29_1_report:reports/m29_1_root_cause.json" in res["failures"]
    priv.write_bytes(pb)
    assert verify_m29_1_deliverables(fixture)["status"] == "PASS"
