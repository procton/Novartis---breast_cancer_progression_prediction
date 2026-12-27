"""M22 aggregate evidence consistency, identity, privacy and completion checks."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from novartis_pfs.m22.config import (
    ALL_MODEL_IDS,
    EXPECTED_DELIVERABLES,
    M22_CONFIG_PATH,
    PRINCIPAL_STATUSES,
    TOXICITY_SPECIFIC_SCENARIOS,
    config_fingerprint,
    load_m22_config,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m22_required_deliverables_exist_and_config_identity_everywhere() -> None:
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    for rel in EXPECTED_DELIVERABLES:
        assert (ROOT / rel).is_file(), f"missing deliverable {rel}"
    json_reports = [
        rel for rel in EXPECTED_DELIVERABLES
        if rel.startswith("reports/") and rel.endswith(".json")
    ]
    assert len(json_reports) == 27
    for rel in json_reports:
        data = _load(Path(rel).name)
        assert data.get("config_sha256") == sha, f"config SHA mismatch in {rel}"
        assert data.get("experiment_fingerprint") == fp, f"fingerprint mismatch in {rel}"
        assert data.get("aggregate_only_no_patient_identifiers") is True, f"aggregate flag missing {rel}"


def test_m22_no_patient_identifiers_in_committed_m22_reports() -> None:
    import pandas as pd
    ids = set()
    for name in ("train.csv", "test.csv"):
        p = ROOT / "data" / name
        if p.is_file():
            ids.update(str(v) for v in pd.read_csv(p, usecols=["USUBJID"], dtype=str)["USUBJID"])
    assert len(ids) > 1000
    for rel in EXPECTED_DELIVERABLES:
        if rel == M22_CONFIG_PATH:
            continue
        p = ROOT / rel
        text = p.read_text(encoding="utf-8", errors="ignore")
        if p.suffix == ".json":
            text = json.dumps(json.loads(text), sort_keys=True)
        for pid in ids:
            assert pid not in text, f"patient identifier leaked in {rel}"
    assert not (ROOT / "submission.csv").exists()


def test_m22_reference_reconstruction_and_verification_pass() -> None:
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    ref = _load("m22_reference_reconstruction.json")
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert abs(ref["reference_primaries"]["E00"] - 0.6499275292421289) <= 1e-12
    assert abs(ref["reference_primaries"]["B00_norm"] - 0.6411423820917677) <= 1e-12
    assert abs(ref["reference_primaries"]["C_raw"] - 0.6298508369705311) <= 1e-12
    assert abs(ref["reference_primaries"]["C_norm"] - 0.6299027104698656) <= 1e-12
    assert abs(ref["reference_primaries"]["M19_A02"] - 0.6499620379019949) <= 1e-12
    assert abs(ref["reference_primaries"]["M12C_CODED"] - 0.6503979090345414) <= 1e-12
    hist_compact = ref["historical_references"]["M12C_TOXICITY_COMPACT"]
    assert len(hist_compact["fold_keys"]) == 5
    assert all(k.startswith("2027:") for k in hist_compact["fold_keys"])
    ver = _load("m22_representation_verification.json")
    assert ver["status"] == "PASS" and ver["all_checks_passed"] is True
    assert ver["synthetic_verification"]["all_checks_passed"] is True
    assert ver["real_fold_adversarial_isolation"]["all_checks_passed"] is True
    assert ver["historical_B01_E01_parity_across_folds"]["all_within_1e-9"] is True
    assert ver["failed_count"] == 0
    assert ver["all_mandatory_checks_passed_before_interpretation"] is True


def test_m22_information_audit_and_support_audit_semantics() -> None:
    audit = _load("m22_toxicity_information_audit.json")
    assert audit["scope"]["uses_outcomes"] is False
    assert audit["documented_totals"]["CTC"]["positive_patients"] == 317
    assert audit["documented_totals"]["SAE"]["positive_patients"] == 149
    assert audit["total_detail_coherence"]["SAE"]["positive_total_with_incomplete_detail"] == 14
    assert audit["semantic_schema_verification"]["absent_schema_slots_never_fabricated"] == ["SAEHLG_13", "SAEHLG_22"]
    for g in ("CTCSOC", "CTCHLG", "SAESOC", "SAEHLG"):
        assert g in audit["detail_views"]
        assert "slot_positive_supports" in audit["detail_views"][g]
        assert "patient_composition_entropy_mean" in audit["detail_views"][g]
    sup = _load("m22_positive_support_audit.json")
    assert sup["fixed_positive_patient_support_threshold"] == 10
    assert sup["rare_positive_support_1_to_4_columns_count_development"] == 35
    for c in ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37"):
        assert c in sup["views"]["SAEHLG"]["full_development_zero_positive_slots"]
    assert "SAEHLG_13" not in sup["views"]["SAEHLG"]["schema_slot_indices"]
    assert "SAEHLG_22" not in sup["views"]["SAEHLG"]["schema_slot_indices"]
    for g in ("CTCSOC", "CTCHLG", "SAESOC", "SAEHLG"):
        assert len(sup["views"][g]["per_fold_training_support_audit"]) == 15
    fm = _load("m22_feature_manifest.json")
    assert fm["base_compact_columns_count"] == 30
    assert fm["feature_definitions"]
    # AEACNRIB never enters M22 new factory feature names.
    names = {d["name"] for d in fm["feature_definitions"]}
    assert not any("aeacnrib" in n.lower() for n in names)
    # conditional residual provenance lists exactly the 24 baseline covariates plus source total
    cr = [d for d in fm["feature_definitions"] if d["block"] == "conditional_burden"]
    assert len(cr) == 2
    for rec in cr:
        assert len(rec["source_columns"]) == 25


def test_m22_candidate_comparison_and_decision_consistency() -> None:
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    comp = _load("m22_component_cv_results.json")
    ens = _load("m22_ensemble_cv_results.json")
    decision = _load("m22_decision_assessment.json")
    paired = _load("m22_paired_comparisons.json")
    matched = _load("m22_matched_comparisons.json")
    assert decision["principal_status"] in PRINCIPAL_STATUSES
    assert decision["execution_status"] == "COMPLETE"
    assert decision["thresholds_frozen_before_survival_results"] is True
    assert decision["thresholds_unchanged_after_results"] is True
    assert decision["automatic_promotion"] is False
    assert set(comp["candidates"]) == {m for m in ALL_MODEL_IDS if not m.startswith("E")}
    assert set(ens["candidates"]) == {m for m in ALL_MODEL_IDS if m.startswith("E")}
    assert paired["resamples"] == 2000 and paired["seed"] == 3201
    assert paired["valid_replicates"] == 2000 and paired["invalid_or_skipped_replicates"] == 0
    # All mandatory comparisons and descriptive D01/ED01 comparisons present.
    pairs = {(r["candidate"], r["comparator"]) for r in matched["comparisons"]}
    for a, b in cfg["panel"]["required_standalone_comparisons"]:
        assert (a, b) in pairs
    for a, b in cfg["panel"]["required_ensemble_comparisons"]:
        assert (a, b) in pairs
    assert matched["scope"]["required_standalone_comparisons_all_present"] is True
    assert matched["scope"]["required_ensemble_comparisons_all_present"] is True
    assert matched["scope"]["all_eligible_candidates_reported_descriptively_against_D01_ED01"] is True
    # Candidate CSV consistency.
    with (REPORTS / "m22_candidate_comparison.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 24
    by_id = {r["candidate_id"]: r for r in rows}
    assert set(by_id) == set(ALL_MODEL_IDS)
    for mid, r in by_id.items():
        assert r["config_sha256"] == sha
        assert r["experiment_fingerprint"] == fp
        assert abs(float(r["clean_primary"]) - float(decision["candidate_clean_primaries"][mid])) <= 1e-12
        assert r["principal_status"] == decision["principal_status"]
    # Decision thresholds boundaries and qualification consistency.
    for b, rec in decision["mechanism_qualification"].items():
        assert rec["qualified_for_mechanism_interpretation"] == (rec["base_gates_passed"] and rec["direct_control_passed"])
    for e, rec in decision["ensemble_routes"].items():
        assert rec["route_a_pass"] == (len(rec["route_a_failed_gates"]) == 0)
        assert rec["route_b_pass"] == (len(rec["route_b_failed_gates"]) == 0)
    h3 = decision["h3_original_m19r_assessment"]
    assert h3["h3_assessment_passed"] == (len(h3["unsupported_conditions_met"]) == 0)


def test_m22_robustness_complementarity_and_documentation_reports_consistent() -> None:
    rob = _load("m22_robustness_results.json")
    tox = _load("m22_toxicity_robustness.json")
    sched = _load("m22_schedule_results.json")
    ac = _load("m22_ac_complementarity.json")
    margin = _load("m22_ac_margin_decomposition.json")
    clinical = _load("m22_clinical_domain_diagnostics.json")
    docs = _load("m22_documentation_sensitivity.json")
    assert tox["toxicity_specific_scenarios"] == list(TOXICITY_SPECIFIC_SCENARIOS)
    assert len(tox["per_model"]) == 24
    assert len(rob["per_model"]) == 24
    assert len(sched["per_model"]) == 24
    assert set(ac["per_model"]) == set(ALL_MODEL_IDS)
    assert set(margin["per_model"]) == set(ALL_MODEL_IDS)
    assert set(clinical["per_model"]) == set(ALL_MODEL_IDS)
    # AC margin bins sum to total pair instances for every model/comparison mode.
    total_pairs = ac["total_pair_instances_15fold"]
    assert total_pairs == 183536
    for mid, modes in margin["per_model"].items():
        for mode, rec in modes.items():
            assert rec["bin_pair_support_sum"] == total_pairs
            assert sum(b["pair_count"] for b in rec["bins"]) == total_pairs
    # Invariant scenarios verified from actual predictions; no invariant counted as independent evidence.
    for mid, rec in rob["per_model"].items():
        inv = rec["prediction_changes"]["invariant_scenarios_actual_predictions"]
        assert set(inv).issubset(set(rob["groups"]["all_36_stresses"]))
        assert rec["prediction_changes"]["invariant_scenarios_not_counted_as_independent_robustness_evidence"] is True
    # Documentation strata partition development patients and warning consistency.
    strata_counts = docs["documentation_strata"]["patient_counts"]
    assert sum(strata_counts.values()) == 974
    assert set(strata_counts) == {
        "unknown_or_missing_total", "documented_zero_no_positive_detail",
        "positive_complete_detail", "positive_incomplete_detail",
    }
    for mid, rec in docs["per_candidate"].items():
        conds = [rec["documentation_pair_decomposition"]["condition_1_triggered_gt_0.75"],
                 rec["detail_removal"]["condition_2_triggered_gt_0.005"],
                 rec["diagnostic_documentation_only_comparison"]["condition_3_triggered_within_0.0005"]]
        assert rec["warning_conditions_triggered"] == [i + 1 for i, x in enumerate(conds) if x]
        assert rec["documentation_specialization_warning"] == bool(rec["apparent_positive_clean_improvement"] and any(conds))


def test_m22_runtime_report_and_report_hashes() -> None:
    runtime = _load("m22_runtime_resources.json")
    decision = _load("m22_decision_assessment.json")
    assert runtime["execution_status"] == "COMPLETE"
    assert runtime["cpu_only"] is True and runtime["gpu_or_cuda_used"] is False
    assert runtime["torch_or_tensorflow_used"] is False
    assert runtime["new_dependencies_installed"] is False
    assert runtime["kaggle_install_dependencies"] == []
    assert runtime["principal_status"] == decision["principal_status"]
    assert runtime["budget_seconds"] == 3600
    assert runtime["resource_limits_satisfied"] is True
    assert runtime["peak_rss_kib"] <= 10 * 1024 * 1024
    hashes = runtime["report_hashes_sha256"]
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    assert runtime["config_sha256"] == sha and runtime["experiment_fingerprint"] == fp
    # Every scientific report/csv/markdown hash matches on-disk file; runtime report itself excluded.
    required_reports = [p for p in EXPECTED_DELIVERABLES if p.startswith("reports/")]
    expected_hashed = {Path(p).name for p in required_reports if Path(p).name != "m22_runtime_resources.json"}
    assert set(hashes) == expected_hashed
    for name, expected in hashes.items():
        assert sha256_file(REPORTS / name) == expected, f"report hash mismatch: {name}"


def test_m22_markdown_completion_report_sections_and_answers() -> None:
    md = (REPORTS / "M22_prevalence_aware_toxicity.md").read_text(encoding="utf-8")
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    fp = config_fingerprint(sha, cfg["starting_checkpoint"])
    assert sha in md and fp in md
    for n in range(1, 30):
        assert re.search(rf"^## {n}\. ", md, flags=re.M), f"missing section {n}"
    for q in range(1, 13):
        assert f"**Q{q}." in md
    # Every section 1..29 exists in order.
    headings = [int(m.group(1)) for m in re.finditer(r"^## (\d+)\. ", md, flags=re.M)]
    assert headings == list(range(1, 30))
    assert "M22_TOXICITY_REPRESENTATION_PROMISING" in md or any(s in md for s in PRINCIPAL_STATUSES)
    assert "Stop after M22" in md


def test_m22_disclosure_and_preservation_checks() -> None:
    cfg, sha = load_m22_config(ROOT / M22_CONFIG_PATH)
    dec = _load("m22_decision_assessment.json")
    # No automatic deployment / promotion claim and no hidden trial or confirmation claims.
    assert dec["deployment_authorized"] is False
    assert dec["no_automatic_deployment_or_next_milestone"] is True
    # Decision assessment records no automatic promotion/deployment; matched report is descriptive only.
    assert dec["automatic_promotion"] is False
    assert dec["deployment_authorized"] is False
    assert dec["no_automatic_deployment_or_next_milestone"] is True
    matched = _load("m22_matched_comparisons.json")
    assert matched["aggregate_only_no_patient_identifiers"] is True
    assert "all_eligible_candidates_reported_descriptively_against_D01_ED01" in matched["scope"]
    # Ensure no M22 checkpoint arrays are tracked under reports/.
    assert not list(REPORTS.glob("*.npz"))
