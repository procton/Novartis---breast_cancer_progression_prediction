"""M19 complete evidence deliverable, integrity and reporting-contract tests."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m19.config import (
    ALL_SCENARIOS,
    ALLOWED_STOP_CONDITIONS,
    EXPECTED_DELIVERABLES,
    PRIMARY_IMPROVEMENT_CANDIDATES,
    M19_STARTING_CHECKPOINT,
    canonical_json,
    load_m19_config,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CONFIG_PATH = ROOT / "configs/m19_asymmetric_residual_survival.json"
JSON_REPORTS = (
    "m19_reference_verification.json",
    "m19_novelty_audit.json",
    "m19_protected_evidence_audit.json",
    "m19a_factorial_results.json",
    "m19a_component_diversity.json",
    "m19a_toxicity_dependence.json",
    "m19b_objective_verification.json",
    "m19b_crossfit_integrity.json",
    "m19b_incremental_feature_manifest.json",
    "m19b_residual_diagnostics.json",
    "m19_cv_results.json",
    "m19_paired_comparisons.json",
    "m19_robustness_results.json",
    "m19_domain_results.json",
    "m19_complementarity.json",
    "m19_runtime_resources.json",
)


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_all_m19_deliverables_exist_and_are_canonical_aggregate_only() -> None:
    config, config_sha = load_m19_config(CONFIG_PATH)
    expected_paths = list(EXPECTED_DELIVERABLES) + [
        "src/novartis_pfs/m19/config.py",
        "src/novartis_pfs/m19/reference.py",
        "src/novartis_pfs/m19/asymmetric.py",
        "src/novartis_pfs/m19/residual.py",
        "src/novartis_pfs/m19/crossfit.py",
        "src/novartis_pfs/m19/features.py",
        "src/novartis_pfs/m19/objectives.py",
        "src/novartis_pfs/m19/verification.py",
        "src/novartis_pfs/m19/diagnostics.py",
        "src/novartis_pfs/m19/store.py",
        "src/novartis_pfs/m19/reporting.py",
        "src/novartis_pfs/m19/runner.py",
        "scripts/run_m19_campaign.py",
        "tests/test_m19_reference.py",
        "tests/test_m19_asymmetric.py",
        "tests/test_m19_residual_objectives.py",
        "tests/test_m19_crossfit.py",
        "tests/test_m19_evidence.py",
    ]
    for rel in expected_paths:
        assert (ROOT / rel).is_file(), rel
    for name in JSON_REPORTS:
        path = REPORTS / name
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        assert raw == canonical_json(data), f"not canonical JSON: {name}"
        assert data.get("aggregate_only_no_patient_identifiers") is True or name in (
            "m19b_objective_verification.json",
        )
        assert re.search(r'"[0-9a-f]{16}"', raw) is None, name
        assert '"USUBJID"' not in raw, name
    # Config hash consistent across reports.
    for name in ("m19_cv_results.json", "m19_robustness_results.json", "m19_runtime_resources.json"):
        assert _load(name)["config_sha256"] == config_sha
    assert _load("m19_cv_results.json")["starting_checkpoint"] == M19_STARTING_CHECKPOINT
    md = (REPORTS / "M19_asymmetric_and_residual_survival.md").read_text(encoding="utf-8")
    assert len(md) > 1000 and "M19" in md
    assert re.search(r'"[0-9a-f]{16}"', md) is None
    # Candidate CSV contract.
    with (REPORTS / "m19_candidate_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert [r["candidate_id"] for r in rows] == list(
        ("REF_K03", "M19_A01_BOTH_TOX_CONTROL", "M19_A02_COX_TOX_ONLY", "M19_A03_AFT_TOX_ONLY", "M19_B01_LINEAR_TOX", "M19_B02_LINEAR_PRIOR", "M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL")
    )
    assert all("USUBJID" not in k for k in rows[0])


def test_primary_status_declarations_and_no_automatic_promotion() -> None:
    config, _ = load_m19_config(CONFIG_PATH)
    cv = _load("m19_cv_results.json")
    decision = cv["qualification_decision"]
    assert decision["principal_status"] in ALLOWED_STOP_CONDITIONS
    assert decision["principal_status"] == "M19_NEGATIVE_RESEARCH_RESULT"
    assert decision["passing_primary_candidates"] == []
    assert decision["m19a_qualification_status"] == "NO_PREDECLARED_ROUTE_PASSED"
    assert decision["m19b_qualification_status"] == "NO_PREDECLARED_ROUTE_PASSED"
    assert config["decision_contract"]["no_automatic_promotion"] is True
    assert config["decision_contract"]["no_third_route"] is True
    for cid in PRIMARY_IMPROVEMENT_CANDIDATES:
        q = decision["candidate_qualification"][cid]
        assert q["route_a_general_discrimination"]["passed"] is False
        assert q["route_b_population_shift_robustness"]["passed"] is False
        assert q["passes_either_route"] is False
        assert q["route_a_general_discrimination"]["failed_checks"]
        assert q["route_b_population_shift_robustness"]["failed_checks"]
    for cid in ("M19_A01_BOTH_TOX_CONTROL", "M19_A03_AFT_TOX_ONLY"):
        assert decision["candidate_qualification"][cid]["role_status"] == "FACTORIAL_CONTROL_NOT_ROUTE_ELIGIBLE"
    assert decision["candidate_qualification"]["M19_B04_PERMUTED_TOX_CONTROL"]["role_status"] == "NEGATIVE_CONTROL_NOT_PROMOTABLE"
    neg = decision["negative_control_assessment"]
    assert neg["promotable"] is False
    assert neg["b03_route_a_b04_check_passed"] is False
    assert decision["feature_acquisition_sensitivity"]["all_candidate_feature_integrity_passed"] is True
    assert decision["feature_acquisition_sensitivity"]["all_unresolved_acquisition_failures_false"] is True
    assert decision["population_shift_proxy_assessment"]["all_domains_eligible"] is True


def test_cv_robustness_domains_bootstrap_and_diagnostics_consistency() -> None:
    cv = _load("m19_cv_results.json")
    rows = cv["candidate_rows"]
    deltas = cv["deltas_vs_k03"]
    assert cv["candidate_order"] == [
        "REF_K03", "M19_A01_BOTH_TOX_CONTROL", "M19_A02_COX_TOX_ONLY", "M19_A03_AFT_TOX_ONLY",
        "M19_B01_LINEAR_TOX", "M19_B02_LINEAR_PRIOR", "M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL",
    ]
    assert set(rows) == set(cv["candidate_order"])
    assert abs(rows["REF_K03"]["primary_c_index"] - 0.6499275292421289) <= 1e-12
    for cid in rows:
        assert rows[cid]["fold_count"] == 15
        assert set(rows[cid]["fold_scores"]) and len(rows[cid]["fold_scores"]) == 15
        assert len(rows[cid]["repeat_means"]) == 3
        assert rows[cid]["pair_count_weighted_sensitivity"] is not None
        if cid != "REF_K03":
            d = deltas[cid]
            assert d["fold_wins"] + d["fold_losses"] + d["fold_ties"] == 15
            assert abs(
                d["observed_primary_delta"]
                - (rows[cid]["primary_c_index"] - rows["REF_K03"]["primary_c_index"])
            ) <= 1e-12
            assert abs(
                d["fold_delta_mean"]
                - sum(d["fold_deltas"].values()) / 15
            ) <= 1e-12
    # Objective verification embedded and committed.
    ver = _load("m19b_objective_verification.json")
    assert ver["all_checks_passed"] is True and ver["checks_total"] == 22
    # Robustness complete 26 scenarios per candidate and group summaries.
    rob = _load("m19_robustness_results.json")
    assert len(ALL_SCENARIOS) == 26
    for cid in rows:
        entry = rob["by_candidate"][cid]
        assert set(entry["scenario_primaries"]) == set(ALL_SCENARIOS)
        for g in ("frozen_robustness_13", "m12c_feature_block_6", "combined_robustness_19", "schedule_7"):
            summary = entry["groups"][g]
            assert summary["worst_paired_delta"] <= summary["mean_paired_delta"] + 1e-12 or summary["scenario_count"] > 1
            assert "separate_worst_score_difference_candidate_minus_k03" in summary
        if cid == "REF_K03":
            assert all(abs(v) <= 1e-12 for v in entry["scenario_deltas_vs_k03"].values())
    # Domain diagnostics 10 eligible environments and macro bootstrap.
    dom = _load("m19_domain_results.json")
    assert len(dom["domain_support"]) == 10
    assert all(v["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic" for v in dom["domain_support"].values())
    for cid in rows:
        dc = dom["per_candidate"][cid]
        assert len(dc["domain_c_index"]) == 10
        assert len(dc["domain_deltas_vs_k03"]) == 10
        assert dc["positive_repeat_macro_deltas"] in (0, 1, 2, 3)
        assert dc["leave_one_domain_out_macro_delta_min"] <= dc["leave_one_domain_out_macro_delta_max"]
    macro_cmp = dom["paired_domain_macro_bootstrap"]["comparisons"]
    pairs = {(c["candidate"], c["comparator"]) for c in macro_cmp}
    for cid in rows:
        if cid != "REF_K03":
            assert (cid, "REF_K03") in pairs
    assert ("M19_A02_COX_TOX_ONLY", "M19_A01_BOTH_TOX_CONTROL") in pairs
    assert ("M19_A02_COX_TOX_ONLY", "M19_A03_AFT_TOX_ONLY") in pairs
    assert ("M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL") in pairs
    assert ("M19_B01_LINEAR_TOX", "M19_B03_XGB_TOX") in pairs
    assert all(c["valid_replicates"] == 2000 for c in macro_cmp)
    # Primary paired bootstrap.
    boot = _load("m19_paired_comparisons.json")
    pb = boot["primary_bootstrap"]
    assert pb["valid_replicates"] == 2000 and pb["bootstrap_replicates"] == 2000
    assert pb["seed"] == 3201
    comp_pairs = {(c["candidate"], c["comparator"]) for c in pb["comparisons"]}
    for required in (
        ("M19_A01_BOTH_TOX_CONTROL", "REF_K03"),
        ("M19_A02_COX_TOX_ONLY", "REF_K03"),
        ("M19_A03_AFT_TOX_ONLY", "REF_K03"),
        ("M19_B01_LINEAR_TOX", "REF_K03"),
        ("M19_B02_LINEAR_PRIOR", "REF_K03"),
        ("M19_B03_XGB_TOX", "REF_K03"),
        ("M19_B04_PERMUTED_TOX_CONTROL", "REF_K03"),
        ("M19_A02_COX_TOX_ONLY", "M19_A01_BOTH_TOX_CONTROL"),
        ("M19_A02_COX_TOX_ONLY", "M19_A03_AFT_TOX_ONLY"),
        ("M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL"),
        ("M19_B01_LINEAR_TOX", "M19_B03_XGB_TOX"),
    ):
        assert required in comp_pairs
    contrasts = {c["contrast_id"]: c for c in pb["contrasts"]}
    assert "M19_FACTORIAL_INTERACTION" in contrasts
    assert boot["implementation_parity_vs_accepted_m4_bootstrap"]["passed"] is True
    assert boot["implementation_parity_vs_accepted_m4_bootstrap"]["max_abs_diff_summary_fields"] < 1e-12
    # Residual diagnostics requirements.
    diag = _load("m19b_residual_diagnostics.json")
    assert diag["all_structural_unavailability_fallbacks_passed"] is True
    for cid in ("M19_B01_LINEAR_TOX", "M19_B02_LINEAR_PRIOR", "M19_B03_XGB_TOX", "M19_B04_PERMUTED_TOX_CONTROL"):
        c = diag["per_candidate"][cid]
        st = c["pooled_validation_fold_predictions_descriptive"]
        assert st["final_corrected_prediction_range"]["min"] == min(st["final_corrected_prediction_range"]["min"], 1.1)
        assert "raw_correction_quantiles" in st and "final_correction_quantiles" in st
        assert st["saturation_at_cap_counts"]["total_fold_patient_entries"] == sum(
            int(f["n_patients"])
            for r in json.loads((REPORTS / "m3_fold_manifest.json").read_text(encoding="utf-8"))["repeats"]
            for f in r["folds"]
        )
        pr = c["pair_reordering_vs_k03"]
        assert abs(pr["net_benefit_equivalent_pairs_total"] - (pr["recovered_equivalent_pairs_total"] - pr["lost_equivalent_pairs_total"])) < 1e-9
        assert c["correlations_pooled_descriptive"]["spearman_final_correction_with_k03_risk"] is not None
        for comp in ("component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"):
            assert f"spearman_final_correction_with_{comp}" in c["correlations_pooled_descriptive"]
        assert len(c["improvement_by_k03_margin_bands"]["bands"]) == 5
        assert "interpretation" in diag["concentration_assessment"][cid]
    neg = diag["negative_control_b03_vs_b04"]
    assert neg["negative_control_never_promotable"] is True
    assert neg["b03_vs_b04_bootstrap_primary"]["valid_replicates"] == 2000
    # Incremental feature manifest.
    fm = _load("m19b_incremental_feature_manifest.json")
    assert fm["feature_sets"]["Z_TOX"]["included_count"] == 112
    assert len(fm["feature_sets"]["Z_TOX"]["excluded_columns"]) == 4
    assert fm["feature_sets"]["Z_PRIOR"]["included_count"] == 62
    assert fm["feature_sets"]["Z_PRIOR"]["b02_eligible"] is True
    assert len(fm["feature_sets"]["Z_PRIOR"]["exact_duplicates_of_component_c"]) == 7
    assert len(fm["feature_sets"]["Z_PRIOR"]["acquisition_proxy_columns"]) == 14
    assert fm["source_feature_manifest_sha256"] == "6aed214528c5f3deaa5a0d51d37bc07049fe455e96be4d91fde7d604c2c5a9a7"


def test_runtime_and_evidence_protection_contracts() -> None:
    rt = _load("m19_runtime_resources.json")
    assert rt["cpu_only"] is True and rt["gpu_or_cuda_used"] is False
    assert rt["new_dependencies_installed"] is False
    assert rt["kaggle_install_dependencies"] == []
    assert rt["environment"]["numpy"] == "2.5.5"
    assert rt["environment"]["pandas"] == "2.3.3"
    assert rt["environment"]["scipy"] == "1.18.1"
    assert rt["environment"]["xgboost"] == "3.5.0"
    assert rt["peak_rss_kib"] < 10 * 1024 * 1024
    assert rt["budget_seconds"] == 5400
    assert rt["private_checkpoints"]["outer_folds"] == 15
    # Repository-root submission contract.
    assert not (ROOT / "submission.csv").exists()
    assert not (ROOT / "notebooks/k04_2_full_data_three_family_ensemble.ipynb").exists()
    # Protected manifest all verify and raw CSV hashes unchanged.
    from novartis_pfs.governance.historical_inventory import historical_manifest_matches
    config, _ = load_m19_config(CONFIG_PATH)
    res = historical_manifest_matches(ROOT, config["integrity_requirements"]["preserved_tracked_files_sha256"])
    assert res["all_match"], res["mismatches"][:5]
    for rel in (
        "notebooks/k01_ecog_calibration.ipynb",
        "notebooks/k02_xgb_aft_ecog.ipynb",
        "notebooks/k03_three_family_ensemble.ipynb",
        "notebooks/k04_full_data_three_family_ensemble.ipynb",
        "notebooks/k04_1_native_runtime_ensemble.ipynb",
        "notebooks/k04_1a_native_runtime_ensemble.ipynb",
        "configs/kaggle_native_runtime_profile_registry.json",
        "configs/m3_validation.json",
        "reports/m3_fold_manifest.json",
    ):
        assert (ROOT / rel).is_file()
    # Documentation updated with ADR and M19 record.
    dec = (ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "ADR-073" in dec and "M19" in dec
    for doc in ("docs/STATUS.md", "docs/EXPERIMENTS.md", "docs/ROADMAP.md", "AGENTS.md"):
        assert "M19" in (ROOT / doc).read_text(encoding="utf-8"), doc
