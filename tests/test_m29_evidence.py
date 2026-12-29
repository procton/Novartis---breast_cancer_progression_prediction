from __future__ import annotations

import csv
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from novartis_pfs.governance.m29_artifacts import (
    M29_ALLOWED_NEW_CSV,
    M29_AUTHORIZED_EXACT,
    M29_AUTHORIZED_NEW_PREFIXES,
    M29_AUTHORIZED_REPORT_PATHS,
    authorize_new_path,
    verify_m29_deliverables,
)
from novartis_pfs.m25r_2.protection import verify_protected_evidence
from novartis_pfs.m29.config import (
    M29_CONFIG_CANONICAL_SHA256,
    M29_CONFIG_FILE_SHA256,
    experiment_fingerprint,
    implementation_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PATIENT_ID_PATTERN = re.compile(r"(?<![0-9A-Za-z._-])[0-9a-f]{16}(?![0-9A-Za-z._-])")


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m29_deliverables_identities_reports_and_content() -> None:
    for rel in M29_AUTHORIZED_EXACT:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel
    assert len(M29_AUTHORIZED_REPORT_PATHS) == 19
    assert len(M29_AUTHORIZED_EXACT) == 21
    impl = implementation_fingerprint()
    fp = experiment_fingerprint(M29_CONFIG_FILE_SHA256)
    json_reports = [
        "m29_novelty_audit.json", "m29_treatment_lineage.json", "m29_treatment_support.json",
        "m29_reference_verification.json", "m29_pair_decomposition.json", "m29_treatment_sensitivity.json",
        "m29_progression_decision.json", "m29_numerical_verification.json", "m29_cv_results.json",
        "m29_regime_transfer.json", "m29_robustness_results.json", "m29_paired_comparisons.json",
        "m29_complementarity.json", "m29_k06_feasibility.json", "m29_runtime_resources.json",
        "m29_decision.json",
    ]
    for name in json_reports:
        d = _json(name)
        assert isinstance(d, dict), name
        assert d.get("config_file_sha256") == M29_CONFIG_FILE_SHA256, name
        assert d.get("experiment_fingerprint") == fp, name
        assert d.get("implementation_combined_sha256") == impl["combined_sha256"], name
        assert d.get("aggregate_only_no_patient_identifiers") is True, name
    num = _json("m29_numerical_verification.json")
    assert num["status"] == "PASS" and num["all_checks_passed"] is True and num["failed_checks"] == []
    nov = _json("m29_novelty_audit.json")
    assert nov["complete_removal_of_baseline_therapy_indicators_previously_evaluated"] is False
    assert nov["treatment_stratified_cox_previously_evaluated"] is False
    lin = _json("m29_treatment_lineage.json")
    assert lin["treatment_consumed_by_REF_K05_P3"] is True
    assert lin["raw_treatment_columns"]["THERAPY5"]["nonzero_training_support_count"] == 0
    assert lin["component_lineage"]["C7"]["direct_paths"] == [
        "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai",
        "therapy_class_chemotherapy", "therapy_class_count",
    ]
    assert lin["historical_treatment_information_separate"]["preserved_under_T02_and_P3"] is True
    sup = _json("m29_treatment_support.json")
    assert sup["adequate_regime_count"] == 2
    assert sup["adequate_regimes"] == ["0100", "1000"]
    assert sup["within_regime_training_pairs_every_fold"] is True
    assert sup["incomplete_tuple_count"] == 0
    ref = _json("m29_reference_verification.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert abs(ref["reconstructed_clean_primary"] - 0.6521840059161509) <= 1e-10
    assert ref["primary_abs_diff"] <= 1e-10
    assert ref["all_45_states_predicted"] is True
    pair = _json("m29_pair_decomposition.json")
    assert set(pair["components_analyzed"]) == {"A0", "B2", "C7", "REF_K05_P3"}
    assert all(c["reconstruction_exact_tolerance_1e-12"] for f in pair["per_fold"] for c in f["components"].values())
    sens = _json("m29_treatment_sensitivity.json")
    assert sens["coherent_treatment_block_permutation_9_1"]["aggregate_summary"]["permutations_evaluated"] == 150
    assert sens["clinically_constrained_permutation_9_2"]["aggregate_summary"]["permutations_evaluated"] == 150
    assert "primary_heldout_c_index_mean" in sens["treatment_only_cox_diagnostic_9_3"]
    assert "primary_heldout_c_index_mean" in sens["regime_only_shrinkage_diagnostic_9_4"]
    prog = _json("m29_progression_decision.json")
    assert prog["m29a_progression_passed"] is True
    assert prog["decision"] == "PROCEED_TO_M29B"
    cv = _json("m29_cv_results.json")
    assert cv["reference_reconstructed_clean_primary"] <= 0.6521840059161509 + 1e-10
    assert len(cv["rows"]) == 9
    selectable = [r for r in cv["rows"] if r["selectable_panel_row"]]
    assert len(selectable) == 8
    assert [r["candidate_id"] for r in selectable] == [
        "REF_K05_P3", "T01_DIRECT_BASELINE_THERAPY_ABLATION",
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING", "T05_TEACHER_NEUTRAL_ENSEMBLE",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE", "CTRL_UNSTRATIFIED_NEUTRAL_COX",
    ]
    assert abs(selectable[0]["clean_primary"] - 0.6521840059161509) <= 1e-10
    regime = _json("m29_regime_transfer.json")
    assert regime["adequately_evaluated_target_regimes_all_15_folds"] == ["1000"]
    assert regime["adequately_evaluated_target_regime_count"] == 1
    assert regime["route_c_requires_at_least_two_regimes"] is False
    assert "1000" in regime["per_regime"]
    assert "0100" in regime["unsupported_target_regimes"]
    rob = _json("m29_robustness_results.json")
    assert len(rob["all_45_evaluated_states"]) == 45
    assert rob["all_45_evaluated_states"][0] == "clean"
    add = rob["additional_treatment_specific_diagnostics"]
    assert add["coherent_treatment_block_permutation"]["neutral_models_exact_input_invariance_all_folds_and_permutations"] is True
    assert all(add["coherent_treatment_block_permutation"]["neutral_models_baseline_unavailable_exact_invariance_all_folds"].values())
    paired = _json("m29_paired_comparisons.json")
    assert paired["bootstrap"]["replicates"] == 2000 and paired["bootstrap"]["seed"] == 3201
    assert paired["bootstrap"]["valid_replicates"] > 0
    keys = {f"{r['candidate']}__vs__{r['comparator']}" for r in paired["comparisons"]}
    for req in (
        "T01_DIRECT_BASELINE_THERAPY_ABLATION__vs__REF_K05_P3",
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION__vs__T01_DIRECT_BASELINE_THERAPY_ABLATION",
        "T03_TREATMENT_STRATIFIED_COX__vs__CTRL_UNSTRATIFIED_NEUTRAL_COX",
        "T04_WITHIN_TREATMENT_RANKING__vs__T02_C7_NEUTRAL_COMPONENT",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE__vs__T02_COMPLETE_BASELINE_THERAPY_ABLATION",
    ):
        assert req in keys, req
    comp = _json("m29_complementarity.json")
    assert len(comp["direct_comparisons"]) >= 12
    k06 = _json("m29_k06_feasibility.json")
    assert k06["all_synthetic_checks_passed"] is True
    assert k06["production_routing_implemented"] is False and k06["notebook_generated"] is False
    dec = _json("m29_decision.json")
    assert dec["final_scientific_status"] in {
        "M29_CLEAN_COMPETITIVE_CANDIDATE_IDENTIFIED", "M29_ROBUSTNESS_CANDIDATE_IDENTIFIED",
        "M29_TREATMENT_TRANSFER_CANDIDATE_IDENTIFIED", "M29_MULTIPLE_COMPETITIVE_CANDIDATES_IDENTIFIED",
        "M29_DIAGNOSTIC_IMPROVEMENT_ONLY", "M29_NO_COMPETITIVE_CANDIDATE_IDENTIFIED",
    }
    assert dec["automatic_promotion"] is False and dec["production_routing_implemented"] is False
    assert set(dec["route_results"]) == {
        "T01_DIRECT_BASELINE_THERAPY_ABLATION", "T02_COMPLETE_BASELINE_THERAPY_ABLATION",
        "T03_TREATMENT_STRATIFIED_COX", "T04_WITHIN_TREATMENT_RANKING",
        "T05_TEACHER_NEUTRAL_ENSEMBLE", "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
    }
    assert all("route_a" in v and "route_b" in v for v in dec["route_results"].values())
    assert all("route_c" in dec["route_results"][c] for c in (
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING", "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
    ))
    rt = _json("m29_runtime_resources.json")
    assert rt["status"] == "PASS" and rt["cpu_only"] is True and rt["gpu_used"] is False
    with (REPORTS / "m29_candidate_comparison.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 8
    assert [r["Candidate"] for r in rows] == [
        "REF_K05_P3", "T01_DIRECT_BASELINE_THERAPY_ABLATION",
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING", "T05_TEACHER_NEUTRAL_ENSEMBLE",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE", "CTRL_UNSTRATIFIED_NEUTRAL_COX",
    ]
    for rel in M29_AUTHORIZED_REPORT_PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert PATIENT_ID_PATTERN.search(text) is None, rel
    md = (REPORTS / "M29_treatment_conditional_survival.md").read_text(encoding="utf-8")
    for token in ("REF_K05_P3", "T02_COMPLETE_BASELINE_THERAPY_ABLATION", "T04_WITHIN_TREATMENT_RANKING", "Route A", "Route B", "Route C", "no automatic", "stop"):
        assert token.lower() in md.lower(), token
    assert not (ROOT / "submission.csv").exists()


def test_m29_protected_evidence_and_governance_paths(tmp_path: Path) -> None:
    protected = _json("m29_protected_evidence.json")
    assert protected["status"] == "PASS" and protected["all_checks_passed"] is True
    hp = protected["historical_protection_verifier"]
    assert hp["status"] == "PASS" and hp["all_checks_passed"] is True
    assert hp["raw_csv_files_verified"] == 19
    assert hp["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert hp["third_party_notebook_unchanged"] is True
    current = verify_protected_evidence(ROOT, include_new_deliverables=True)
    assert current["status"] == "PASS" and current["all_checks_passed"] is True
    ver = verify_m29_deliverables(ROOT, require_complete=True)
    assert ver["status"] == "PASS" and ver["all_checks_passed"] is True
    assert ver["verified_report_count"] == len(M29_AUTHORIZED_REPORT_PATHS)
    assert ver["registered_exact_count"] == len(M29_AUTHORIZED_EXACT)
    assert ver["privacy_scan_standalone_16hex_clean"] is True
    assert authorize_new_path("configs/m29_treatment_conditional_survival.json") is True
    assert authorize_new_path("src/novartis_pfs/m29/models.py") is True
    assert authorize_new_path("tests/test_m29_evidence.py") is True
    for bad in ("reports/m29_unknown.md", "reports/m29_future/report.json", "reports/M29_future.md", "notebooks/releases/k06.ipynb", "data/train.csv", "artifacts/m29/fold.json", "reports/m29_evil.bin", "../m29.md"):
        assert authorize_new_path(bad) is False, bad
    fixture = tmp_path / "repo"
    fixture.mkdir()
    for rel in M29_AUTHORIZED_EXACT:
        src = ROOT / rel
        dst = fixture / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    assert verify_m29_deliverables(fixture, require_complete=True)["status"] == "PASS"
    extra = fixture / "reports/m29_unknown.md"
    extra.write_text("unknown\n", encoding="utf-8")
    res = verify_m29_deliverables(fixture)
    assert res["status"] == "FAIL" and "unexpected_m29_report_path:reports/m29_unknown.md" in res["failures"]
    extra.unlink()
    victim = fixture / "reports/m29_decision.json"
    backup = victim.read_bytes(); victim.unlink()
    res = verify_m29_deliverables(fixture)
    assert res["status"] == "FAIL" and "missing_m29_deliverable:reports/m29_decision.json" in res["failures"]
    victim.write_bytes(backup)
    victim.unlink(); os.symlink(ROOT / "reports/m29_decision.json", victim)
    res = verify_m29_deliverables(fixture)
    assert res["status"] == "FAIL" and any(x.startswith("symlink_rejected:reports/m29_decision.json") for x in res["failures"])
    victim.unlink(); victim.write_bytes(backup)
    priv = fixture / "reports/m29_numerical_verification.json"
    pb = priv.read_bytes()
    priv.write_text('{"id":"' + ("0123456789" + "abcdef") + '"}\n', encoding="utf-8")
    res = verify_m29_deliverables(fixture)
    assert res["status"] == "FAIL" and "patient_identifier_pattern_in_m29_report:reports/m29_numerical_verification.json" in res["failures"]
    priv.write_bytes(pb)
    assert verify_m29_deliverables(fixture)["status"] == "PASS"
