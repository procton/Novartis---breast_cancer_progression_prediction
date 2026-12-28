from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m12c.config import (
    CANDIDATE_ORDER,
    EXPECTED_DELIVERABLES,
    load_m12c_config,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m12c_clinical_information_recovery.json"

EXPECTED_HASHES = {
    "configs/m12c_clinical_information_recovery.json": "81cc9e82f2facb592606adefafcca5fbb04ecff446f8e8f1fde541bc3830cb40",
    "reports/m12c_external_asset_qualification.json": "6d8384818ad83d892a7515f9977313cb0ec041131f0dfc77fa2498073cd3350d",
    "reports/m12c_external_schema_compatibility.json": "939abf721c476c975ce1d0395c94c2540188b5fd12feadbedf9e34c93e254beb",
    "reports/m12c_feature_manifest.json": "6aed214528c5f3deaa5a0d51d37bc07049fe455e96be4d91fde7d604c2c5a9a7",
    "reports/m12c_feature_support_audit.json": "b99758720c906af53758548f03b37ae35633f39f0821ac4b616004439c85af70",
    "reports/m12c_stage_b_screening.json": "67160b7ce1298036a36be9702574026dd49e794a8a45fcb93754f53820be7097",
    "reports/m12c_cv_results.json": "67ef8bc477b989f676ad16929eac512d73e4ea20cb1e7571a851ce5d982634a6",
    "reports/m12c_robustness_results.json": "5c5d6c4ede7471ddc4bd1fd12d59d4749fd9ce9f8d9973b13c19b90031ced2c6",
    "reports/m12c_domain_specialization_assessment.json": "609502a13e7ab81c802d17adfb362779feba3fab360dca8e5950de31719fc0ca",
    "reports/m12c_complementarity.json": "0f7fabfcf6a616487a2feebd04ba38f53b72ed79ebe8c722d1d1be4d690c4c72",
    "reports/m12c_candidate_comparison.csv": "930a6b437ba70361b8b8173b542450d10896756c14f5559b3ebbd9b034663209",
    "reports/m12c_runtime_resources.json": "41b7d166712e01701cdcd8ee7455b8a4d079025d8ec69f642ec2ffa15de90660",
    "reports/M12C_clinical_information_recovery.md": "658645e08bc22c9a18a89b0d8e88e6b2686056fd722ba54f0b49a27a4abcaedb",
}
JSON_REPORTS = (
    "reports/m12c_external_asset_qualification.json",
    "reports/m12c_external_schema_compatibility.json",
    "reports/m12c_feature_manifest.json",
    "reports/m12c_feature_support_audit.json",
    "reports/m12c_stage_b_screening.json",
    "reports/m12c_cv_results.json",
    "reports/m12c_robustness_results.json",
    "reports/m12c_domain_specialization_assessment.json",
    "reports/m12c_complementarity.json",
    "reports/m12c_runtime_resources.json",
)


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m12c_deliverables_hashes_canonical_and_csv() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
        assert (REPO_ROOT / rel).is_file()
    config, sha = load_m12c_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m12c_clinical_information_recovery.json"]
    for rel in JSON_REPORTS:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        payload = json.loads(raw)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
    raw_csv = (REPO_ROOT / "reports/m12c_candidate_comparison.csv").read_bytes()
    assert b"\r\n" not in raw_csv
    rows = list(csv.DictReader(raw_csv.decode("utf-8").splitlines()))
    assert len(rows) == 7
    assert [r["candidate_id"] for r in rows] == list(CANDIDATE_ORDER)
    assert list(rows[0]) == [
        "candidate_id", "role", "blocks", "raw_feature_count",
        "shared_clinical_value_feature_count", "registry_supported_documented_clinical_feature_count",
        "explicit_acquisition_or_documentation_sensitive_feature_count",
        "stage_b_clean_primary", "stage_b_clean_delta_vs_k03", "stage_b_nonnegative_folds",
        "stage_b_worst_robustness_delta", "stage_b_mean_robustness_delta",
        "stage_b_worst_existing_frozen_delta", "stage_b_mean_existing_frozen_delta",
        "stage_b_worst_new_feature_block_delta", "stage_b_mean_new_feature_block_delta",
        "stage_b_worst_schedule_delta", "stage_b_mean_schedule_delta",
        "stage_b_clean_route_pass", "stage_b_robustness_route_pass", "stage_b_passed",
        "stage_c_activated", "stage_c_clean_primary", "stage_c_clean_delta_vs_k03",
        "stage_c_worst_robustness_delta", "stage_c_mean_robustness_delta",
        "stage_c_worst_schedule_delta", "stage_c_mean_schedule_delta",
        "stage_c_pseudo_domain_mean_delta_vs_k03",
        "stage_c_route_a_pass", "stage_c_route_b_pass", "stage_c_recommended_exploratory_improvement",
    ]
    row_map = {r["candidate_id"]: r for r in rows}
    assert row_map["M12C_TOXICITY_CODED"]["stage_b_passed"] == "True"
    assert row_map["M12C_TOXICITY_CODED"]["stage_b_clean_route_pass"] == "True"
    assert row_map["M12C_TOXICITY_CODED"]["stage_b_robustness_route_pass"] == "False"
    assert row_map["M12C_TOXICITY_CODED"]["stage_c_route_a_pass"] == "False"
    assert row_map["M12C_TOXICITY_CODED"]["stage_c_route_b_pass"] == "False"
    assert row_map["M12C_TOXICITY_CODED"]["stage_c_activated"] == "True"
    assert row_map["M12C_PRIOR_SEQUENCE"]["stage_b_passed"] == "False"
    assert row_map["M12C_PRIOR_SEQUENCE"]["stage_c_clean_primary"] == ""
    # No forbidden notebooks or root submission.
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks").glob("*.ipynb")) == [
        "k01_ecog_calibration.ipynb",
        "k02_xgb_aft_ecog.ipynb",
        "k03_three_family_ensemble.ipynb",
        "k04_1_native_runtime_ensemble.ipynb",
        "k04_1a_native_runtime_ensemble.ipynb",
        "k04_full_data_three_family_ensemble.ipynb",
        "k05_enhanced_three_family_ensemble.ipynb",
    ]
    assert sorted(p.name for p in (REPO_ROOT / "notebooks/research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb",
        "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb",
        "m8b_gpu_stage_d_robustness.ipynb",
    ]


def test_m12c_reports_aggregate_only_no_patient_identifiers() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in EXPECTED_DELIVERABLES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        assert '"synthetic_ids"' not in text, rel
        toks = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(toks & train_ids) == [], rel
        # external workbook subject keys must never be emitted
        assert not re.search(r"CDK\d{2,}\b", text), rel
    ext = _load("reports/m12c_external_asset_qualification.json")
    assert ext["acquisition"]["local_storage_ignored_path"].startswith("experiments/local/m12c/e03/")
    assert ext["decision"]["no_outcome_driven_model_selection_or_training"] is True


def test_m12c_external_qualification_status_and_compatibility() -> None:
    ext = _load("reports/m12c_external_asset_qualification.json")
    comp = _load("reports/m12c_external_schema_compatibility.json")
    assert ext["source_verification"]["all_metadata_checks_passed"] is True
    assert ext["source_verification"]["license"] == {"name": "CC0", "url": "https://creativecommons.org/publicdomain/zero/1.0/"}
    assert ext["acquisition"]["size_bytes"] == 44532
    assert ext["acquisition"]["sha256"] == "43b4a60c2c2f8d17769eabdb81e1d9c3f54d3d283b6f574cd238e8f7228b03d3"
    assert ext["acquisition"]["md5"] == "9c2efba220e4fc4e5d1a1679f13aa256"
    assert ext["acquisition"]["restricted_companion_accessed"] is False
    assert ext["acquisition"]["outside_tracked_git"] is True
    assert ext["eligibility_assessment"]["provider_or_organizer_contact_performed"] is False
    assert ext["eligibility_assessment"]["additional_agreements_accepted"] is False
    assert ext["decision"]["lifecycle_status"] == "EXTERNAL_FEASIBILITY_COMPLETE_NOT_COMPATIBLE_FOR_COMPETITION_TRAINING_OR_VALIDATION"
    assert ext["decision"]["eligible_for_m12c_training"] is False
    assert ext["decision"]["eligible_for_m12c_external_validation"] is False
    assert ext["decision"]["eligible_for_bounded_feasibility_audit_completed"] is True
    assert ext["decision"]["other_external_datasets_remain_blocked_until_independently_cleared"] is True
    insp = ext["inspected_content_aggregate_only"]
    assert insp["clinical_population"]["clinical_subject_rows"] == 45
    assert insp["clinical_population"]["events_combined_pfs"] == 29
    assert insp["clinical_population"]["censored"] == 16
    assert insp["progression_and_death_distinction"]["can_distinguish_documented_progression_from_death"] is False
    assert insp["treatment_start"]["per_patient_treatment_start_date_present"] is False
    assert insp["day99_landmark_eligibility"]["verified_day99_landmark_patients"] == 0
    assert insp["suitability_counts"]["verified_suitable_for_competition_documented_progression_endpoint_training"] == 0
    assert insp["suitability_counts"]["verified_suitable_for_competition_documented_progression_endpoint_external_validation"] == 0
    assert comp["conclusion"]["qualification_status"] == "PUBLIC_AND_CC0_VERIFIED_BUT_ENDPOINT_AND_SCHEMA_INCOMPATIBLE_FOR_COMPETITION_USE"
    assert comp["endpoint_semantics"]["equivalent"] is False
    assert comp["endpoint_semantics"]["death_recoding_prohibited"] is True
    assert comp["landmark_compatibility"]["day99_landmark_constructible"] is False
    assert len(comp["compatibility_matrix"]) >= 8
    assert comp["conclusion"]["approved_use"] == "bounded feasibility inspection only (completed)"


def test_m12c_feature_manifest_and_stage_a_evidence() -> None:
    manifest = _load("reports/m12c_feature_manifest.json")
    assert manifest["feature_version"] == "m12c-features-v1"
    assert manifest["aggregate_counts"]["total_feature_columns_overall"] == 362
    assert manifest["aggregate_counts"]["base_compact_columns"] == 30
    assert manifest["aggregate_counts"]["new_feature_columns"] == 332
    assert manifest["aggregate_counts"]["block_counts"] == {
        "BASE_COMPACT": 30, "H_HISTORY_MEDICATION": 119, "I_INTERACTIONS": 10,
        "P_PRIOR_SEQUENCE": 87, "T_TOXICITY_CODED": 95, "T_TOXICITY_COMPACT": 21,
    }
    assert manifest["aggregate_counts"]["category_counts"] == {
        "explicit_acquisition_or_documentation_sensitive": 6,
        "registry_supported_documented_clinical_uncertain_trial_portability": 326,
        "shared_clinical_value": 30,
    }
    assert len(manifest["features"]) == 362
    assert manifest["semantic_corrections"]["erratum_version"] == "m12a1-semantic-erratum-v1"
    assert "CTCAE Grade >= 3" in manifest["semantic_corrections"]["ctc_definition"]
    assert manifest["semantic_corrections"]["radioloc_categories"]["5"] == "Abdomen"
    assert all("M12C" not in str(e["name"]) or e["version"] == "m12c-features-v1" for e in manifest["features"])
    audit = _load("reports/m12c_feature_support_audit.json")
    assert audit["all_candidates_have_encoded_features"] is True
    assert audit["folds_checked"] == 5
    sa = audit["stage_a_verification"]
    assert sa["status"] == "PASS" and sa["all_checks_passed"] is True
    ch = sa["checks"]
    assert ch["feature_builder_deterministic"] is True
    assert ch["row_order_invariance"] is True
    assert ch["leakage_checks"]["no_forbidden_feature_use"] is True
    assert ch["leakage_checks"]["dev_confirmation_overlap_count"] == 0
    assert ch["corrected_ctc_semantics_verified"] is True
    assert ch["documented_radioloc_categories_verified"] is True
    assert ch["day99_temporal_eligibility_enforced"] is True
    assert ch["no_masked_future_reconstruction"] is True
    assert ch["no_feature_identity_inference"] is True
    assert ch["no_outcome_dependent_feature_search"] is True
    assert ch["quality_leakage_gate_checks"]["fold_local_support_filtering"] is True
    ref = ch["k03_reference"]
    assert ref["all_reference_checks_passed"] is True
    assert ref["reconstructed_clean_primary"] == pytest.approx(0.649927529242, abs=1e-9)
    assert ref["reconstructed_repeat_means"]["2027"] == pytest.approx(0.656512461210, abs=1e-9)
    assert ref["reconstructed_worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert ref["reconstructed_worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert ref["reconstructed_mean_frozen_primary"] == pytest.approx(0.647185483631, abs=1e-9)
    assert ref["reconstructed_worst_schedule_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert ref["reconstructed_worst_schedule_primary"] == pytest.approx(0.645894920163, abs=1e-9)
    assert ref["reconstructed_mean_schedule_primary"] == pytest.approx(0.6481294850005804, abs=1e-9)
    assert ref["m7_component_checkpoints_verified"] == 45 and ref["k03_schedule_caches_verified"] == 15
    ff = ch["first_outer_fold"]
    assert ff["fold_key"] == [2027, 0]
    assert ff["wall_seconds_all_candidates"] > 1.0
    assert ff["peak_rss_kib_after_first_fold"] > 0
    assert ff["target_2gib_exceeded"] is False and ff["hard_ceiling_exceeded"] is False
    assert len(ff["per_candidate_runtime_seconds"]) == 7
    for item in audit["candidate_support_summary"]:
        assert item["encoded_feature_count_min"] > 0
        assert len(item["per_fold"]) == 5
        assert all(f["raw_feature_count"] == item["raw_feature_count"] for f in item["per_fold"])


def test_m12c_stage_b_and_stage_c_scientific_evidence() -> None:
    sb = _load("reports/m12c_stage_b_screening.json")
    assert sb["stage_c_activated"] is True
    assert sb["passed_candidates"] == ["M12C_TOXICITY_CODED"]
    assert sb["reference_k03_same_folds_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert len(sb["folds"]) == 5
    assert set(sb["candidates"]) == set(CANDIDATE_ORDER)
    expected_clean = {
        "M12C_CONSTRAINED": None,
        "M12C_TOXICITY_COMPACT": 0.656641750969,
        "M12C_TOXICITY_CODED": 0.658547211080,
        "M12C_PRIOR_SEQUENCE": 0.655674033266,
        "M12C_HISTORY_MEDICATION": 0.646434364247,
        "M12C_COMBINED_CLINICAL": 0.649783484155,
        "M12C_COMBINED_INTERACTIONS": 0.649507076517,
    }
    for cid, val in expected_clean.items():
        if val is not None:
            assert sb["candidates"][cid]["clean_primary_c_index"] == pytest.approx(val, abs=1e-9), cid
    tox = sb["candidates"]["M12C_TOXICITY_CODED"]
    assert tox["delta_vs_k03_clean"] == pytest.approx(0.002034749870, abs=1e-9)
    assert tox["nonnegative_fold_count_vs_k03"] == 4
    assert tox["clean_route_pass"] is True and tox["robustness_route_pass"] is False and tox["passed_stage_b"] is True
    assert tox["clean_route_reasons"] == []
    assert "worst_robustness_improvement_below_+0.005" in tox["robustness_route_reasons"]
    assert tox["worst_robustness_delta"] == pytest.approx(0.000191576545, abs=1e-9)
    assert tox["mean_robustness_delta"] == pytest.approx(0.002577076328, abs=1e-9)
    assert tox["worst_existing_frozen_delta"] == pytest.approx(0.001200015051, abs=1e-9)
    assert tox["worst_new_feature_block_delta"] == pytest.approx(0.000191576545, abs=1e-9)
    assert tox["worst_schedule_delta"] == pytest.approx(0.002098373920, abs=1e-9)
    assert tox["mean_schedule_delta"] == pytest.approx(0.002743702717, abs=1e-9)
    assert set(sb["new_feature_block_stress_summary"]["M12C_TOXICITY_CODED"]["scenarios"]) == {
        "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT",
        "M12C_S_CM_DETAIL_ABSENT", "M12C_S_PRIOR_SEQUENCE_DEGRADED", "M12C_S_PRIOR_MODALITIES_UNAVAILABLE",
    }
    assert sb["candidates"]["M12C_TOXICITY_COMPACT"]["clean_primary_c_index"] == pytest.approx(0.656641750969, abs=1e-9)
    assert sb["candidates"]["M12C_TOXICITY_COMPACT"]["clean_route_pass"] is False
    assert sb["candidates"]["M12C_TOXICITY_COMPACT"]["nonnegative_fold_count_vs_k03"] == 1
    for cid in ("M12C_PRIOR_SEQUENCE", "M12C_HISTORY_MEDICATION", "M12C_COMBINED_CLINICAL", "M12C_COMBINED_INTERACTIONS"):
        assert sb["candidates"][cid]["passed_stage_b"] is False
    bp = sb["paired_bootstrap"]
    assert bp["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert bp["bootstrap_protocol"]["seed"] == 3201
    assert bp["bootstrap_protocol"]["valid_replicates"] == 2000
    comps = {(c["candidate"], c["champion"]): c for c in bp["comparisons"]}
    tx = comps[("M12C_TOXICITY_CODED", "REF_K03_CLEAN")]
    assert tx["observed_primary_delta"] == pytest.approx(0.002034749870, abs=1e-9)
    assert tx["bootstrap_delta_ci_95_low"] < 0 < tx["bootstrap_delta_ci_95_high"]

    cv = _load("reports/m12c_cv_results.json")
    assert cv["stage_c_activated"] is True
    assert cv["stage_b_passed_candidates"] == ["M12C_TOXICITY_CODED"]
    assert cv["stop_condition"] == "M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE"
    ca = cv["candidate_assessments"]["M12C_TOXICITY_CODED"]
    assert ca["clean_primary_c_index"] == pytest.approx(0.650397909035, abs=1e-9)
    assert ca["delta_vs_k03_clean"] == pytest.approx(0.000470379792, abs=1e-9)
    assert ca["worst_robustness_scenario"] == "M12C_S_TOXICITY_ABSENT"
    assert ca["worst_robustness_delta"] == pytest.approx(-0.000840838030, abs=1e-9)
    assert ca["mean_robustness_delta"] == pytest.approx(0.000735136065, abs=1e-9)
    assert ca["worst_schedule_delta"] == pytest.approx(0.000313488385, abs=1e-9)
    assert ca["mean_schedule_delta"] == pytest.approx(0.000799809340, abs=1e-9)
    assert ca["pseudo_domain_mean_delta_vs_k03"] == pytest.approx(0.001203602714, abs=1e-9)
    assert ca["meets_route_a"] is False and ca["meets_route_b"] is False and ca["meets_either_route"] is False
    assert ca["recommended_exploratory_improvement"] is False
    assert ca["route_assessment"]["route_a_reasons"][0] == "clean_delta_below_+0.003"
    bc = ca["bootstrap_comparison_vs_k03"]
    assert bc["observed_primary_delta"] == pytest.approx(0.000470379792, abs=1e-9)
    assert bc["bootstrap_delta_ci_95_low"] == pytest.approx(-0.003842303434, abs=1e-8)
    assert bc["bootstrap_delta_ci_95_high"] == pytest.approx(0.004830148413, abs=1e-8)
    assert ca["pseudo_domain_delta_domain_count"] == 15
    pd = cv["pseudo_domain_diagnostics"]
    assert pd["status"] == "evaluated_descriptively_on_development_partition"
    assert pd["model_metrics"]["M12C_TOXICITY_CODED"]["chemotherapy_class_yes"]["metric_status"] == "descriptive_only_insufficient_support"
    assert sum(1 for r in pd["domain_support"] if r["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic") == 15
    comp_imp = ca["component_importance_and_contribution"]
    assert set(comp_imp) == {"component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"}
    assert comp_imp["component_a_aft_ecog"]["standalone_clean_primary_c_index"] == pytest.approx(0.641689224494, abs=1e-9)
    assert comp_imp["component_b_xgbcox_ecog"]["standalone_clean_primary_c_index"] == pytest.approx(0.643417613560, abs=1e-9)
    assert comp_imp["component_c_rank_transfer"]["standalone_clean_primary_c_index"] == pytest.approx(0.629902710470, abs=1e-9)
    assert comp_imp["component_a_aft_ecog"]["top_features"][0]["feature"] == "m12c_tox_ctcsoc_slot_06"
    assert ca["component_importance_and_contribution"]["component_c_rank_transfer"]["top_features"][0]["feature"] == "metastatic_location_slot_4"

    rob = _load("reports/m12c_robustness_results.json")
    assert rob["stage_c_activated"] is True
    assert rob["stage_b_passed_candidates"] == ["M12C_TOXICITY_CODED"]
    assert set(rob["stage_c_candidates"]) == {"M12C_TOXICITY_CODED"}
    assert rob["stage_c_candidates"]["M12C_TOXICITY_CODED"]["worst_robustness_delta"] == pytest.approx(-0.000840838030, abs=1e-9)
    assert len(rob["stage_c_candidates"]["M12C_TOXICITY_CODED"]["scenario_deltas_vs_k03"]) == 26
    assert set(rob["stage_b_new_feature_block_stress"]) == set(CANDIDATE_ORDER)

    comp = _load("reports/m12c_complementarity.json")
    assert comp["stage_c_activated"] is True
    sc = comp["stage_c_full_validation"]["by_candidate"]
    assert set(sc) == {"REF_K03_CLEAN", "M12C_TOXICITY_CODED"}
    tcomp = sc["M12C_TOXICITY_CODED"]
    assert tcomp["mean_within_fold_spearman_vs_reference"] == pytest.approx(0.981102280943, abs=1e-9)
    assert tcomp["fraction_comparable_pairs_with_rank_disagreement"] == pytest.approx(0.047859820417, abs=1e-9)
    assert tcomp["net_concordance_change_equivalent_pairs_total"] == pytest.approx(93.5, abs=1e-9)
    assert tcomp["candidate_concordance_on_reference_disagreement_pairs_pooled"] == pytest.approx(0.505407559199, abs=1e-9)
    assert tcomp["reference_concordance_on_disagreement_pairs_pooled"] == pytest.approx(0.494763205829, abs=1e-9)
    assert len(comp["stage_b_repeat_2027_exploratory"]["by_candidate"]) == 7


def test_m12c_domain_report_runtime_and_docs() -> None:
    dom = _load("reports/m12c_domain_specialization_assessment.json")
    assert dom["stage_c_activated"] is True
    assert dom["prospective_routing_hypothesis"]["status"] == "PROSPECTIVE_HYPOTHESIS_ONLY_NOT_VALIDATED"
    assert dom["prospective_routing_hypothesis"]["no_trial_performance_claim_from_local_registry"] is True
    assert dom["prospective_routing_hypothesis"]["no_routing_notebook_authorized_in_m12c"] is True
    for cid in CANDIDATE_ORDER:
        prof = dom["candidate_feature_profiles"][cid]
        assert prof["prohibited_technical_identifier_or_leakage_proxy_feature_count"] == 0
        assert prof["registry_supported_documented_clinical_feature_count"] + prof["shared_clinical_value_feature_count"] + prof["explicit_acquisition_or_documentation_sensitive_feature_count"] == prof["raw_feature_count"]
    assert dom["candidate_feature_profiles"]["M12C_TOXICITY_CODED"]["explicit_acquisition_or_documentation_sensitive_feature_count"] == 4
    assert dom["stage_b_domain_and_documentation_sensitivity"]["M12C_TOXICITY_CODED"]["registry_specific_documentation_specialization_risk_flag"] is False
    assert dom["stage_b_domain_and_documentation_sensitivity"]["M12C_TOXICITY_COMPACT"]["registry_specific_documentation_specialization_risk_flag"] is True
    assert dom["pseudo_domain_summary"]["eligible_domain_count"] == 15
    assert dom["pseudo_domain_summary"]["inadequate_domain_count"] == 1
    rt = _load("reports/m12c_runtime_resources.json")
    assert rt["cpu_only"] is True and rt["no_cuda_or_gpu"] is True and rt["no_gpu_or_cuda_execution"] is True
    assert rt["stage_c_activated"] is True
    assert rt["preparation_wall_seconds"] > 10 and rt["stage_b_wall_seconds"] > 30 and rt["stage_c_wall_seconds"] > 5
    assert rt["total_campaign_wall_seconds"] > 100
    assert rt["peak_rss_kib"] < 2 * 1024 * 1024 and rt["hard_ceiling_exceeded"] is False and rt["target_2gib_exceeded"] is False
    assert rt["first_fold_probe"]["wall_seconds_all_candidates"] > 1
    assert len(rt["first_fold_probe"]["per_candidate_runtime_seconds"]) == 7
    assert rt["library_versions"]["numpy"] == "2.5.5" and rt["library_versions"]["xgboost"] == "3.5.0"
    md = (REPO_ROOT / "reports/M12C_clinical_information_recovery.md").read_text(encoding="utf-8")
    for needle in (
        "M12C.0", "E03", "CC0", "45 clinical subjects", "29 combined PFS events",
        "combined PFS including death", "M12C.1", "Stage A", "Stage B",
        "M12C_TOXICITY_CODED", "Stage C", "domain", "M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE",
        "Runtime", "limitations", "Deliverables",
    ):
        assert needle.lower() in md.lower(), needle
    # Docs and ADR updated with M12C.
    for rel in ("AGENTS.md", "README.md", "docs/ARCHITECTURE.md", "docs/DATA_SCHEMA.md", "docs/DECISIONS.md", "docs/EXPERIMENTS.md", "docs/ROADMAP.md", "docs/STATUS.md", "docs/VALIDATION.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "M12C" in text, rel
    dec = (REPO_ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "ADR-062" in dec and "EXTERNAL_FEASIBILITY_COMPLETE_NOT_COMPATIBLE_FOR_COMPETITION_TRAINING_OR_VALIDATION" in dec
    assert "M12C_NO_CANDIDATE_MEETS_RESEARCH_ROUTE" in dec


def test_m12c_protected_artifacts_and_historical_evidence_unchanged() -> None:
    cfg = _load("configs/m12c_clinical_information_recovery.json")
    integ = cfg["integrity_requirements"]
    for rel, expected in integ["preserved_tracked_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in integ["raw_csv_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in integ["m12b_reports_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    assert sha256_file(REPO_ROOT / "configs/m12b_survival_augmentation.json") == integ["m12b_config_sha256"]
    assert sha256_file(REPO_ROOT / "reports/M12B_survival_aware_augmentation.md") == integ["m12b_markdown_sha256"]
    assert sha256_file(REPO_ROOT / "reports/M12A_1_semantic_corrections.md") == integ["semantic_erratum_sha256"]
    assert sha256_file(REPO_ROOT / "configs/k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert sha256_file(REPO_ROOT / "configs/m3_validation.json") == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    assert sha256_file(REPO_ROOT / "reports/m3_fold_manifest.json") == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert sha256_file(REPO_ROOT / "reports/m9_4_confirmation_evaluation.json") == "00a4d63e132cb9a38615c48eb63902726cf6e33d1935b76c92e1f1638ab7a049"
    assert len(integ["preserved_tracked_files_sha256"]) >= 518
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert (REPO_ROOT / "configs/kaggle_native_runtime_profile_registry.json").is_file()
    assert (REPO_ROOT / "artifacts/m9_4/confirmation_execution").exists()
