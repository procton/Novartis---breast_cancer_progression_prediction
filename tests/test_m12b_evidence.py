from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m12b.config import (
    CANDIDATE_ORDER,
    EXPECTED_DELIVERABLES,
    load_m12b_config,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs/m12b_survival_augmentation.json"
EXPECTED_HASHES = {
    "configs/m12b_survival_augmentation.json": "363a3fbdd5679a6b7f6b17a6c193b53714d2acb0da8d7e1b7a7cb42a42f39432",
    "reports/M12A_1_semantic_corrections.md": "9e690c4c4a7fcdbad979c13990f01210b2dcabc8c790f67cf7f658d680c07397",
    "reports/m12b_generator_registry.json": "1d99d4e7fabaa870225a0dbdb4a9bff8b5fcdf81bc0fd9bd9c8b0b233035fd44",
    "reports/m12b_synthetic_quality.json": "067d2ed5e722903ea2160d5afe02d21faaf81fbe3fe4788e5b9690972e09efb3",
    "reports/m12b_weighting_and_duplication_controls.json": "6772bcd52db9b3eba429548a0ca7550a04fa47f907b1078ccff978cbb2f97f88",
    "reports/m12b_stage_b_screening.json": "9ac84e608999e1bef1acd60f68d6b313fbcdb2e10db5f00cef2bc3718031a0ac",
    "reports/m12b_cv_results.json": "9896c6958f63d85dbb9db1bf6b4bfc70ea88c224afca0ab021b36125f0993bbd",
    "reports/m12b_robustness_results.json": "129ba3ef2c4c8903ce70d1c0ff00b29afdcc2781edc1269ffec6d45f877c74b2",
    "reports/m12b_schedule_results.json": "82cd87738383d3ded1e4403d35826261ccc4a1e00fb9e886b9f129dbfa410564",
    "reports/m12b_candidate_comparison.csv": "92124960c5f5ea90f947f10c246626a22c09ab121205c393731077168e77e0a1",
    "reports/m12b_runtime_resources.json": "66d9e61557a700a427d82a5f9ca230af2c07cabcc0e8e29ea7d7a0c7a3f52ce0",
    "reports/M12B_survival_aware_augmentation.md": "7818b307c4be4f66642bec6525720ef2203ef42c0c83b61cf5551bf758f703e5",
}
JSON_REPORTS = (
    "reports/m12b_generator_registry.json",
    "reports/m12b_synthetic_quality.json",
    "reports/m12b_weighting_and_duplication_controls.json",
    "reports/m12b_stage_b_screening.json",
    "reports/m12b_cv_results.json",
    "reports/m12b_robustness_results.json",
    "reports/m12b_schedule_results.json",
    "reports/m12b_runtime_resources.json",
)


def _load(rel: str) -> dict:
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_m12b_deliverables_hashes_canonical_json_and_csv() -> None:
    assert set(EXPECTED_HASHES) == set(EXPECTED_DELIVERABLES)
    for rel, expected in EXPECTED_HASHES.items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    config, sha = load_m12b_config(CONFIG_PATH)
    assert sha == EXPECTED_HASHES["configs/m12b_survival_augmentation.json"]
    for rel in JSON_REPORTS:
        raw = (REPO_ROOT / rel).read_text(encoding="utf-8")
        payload = json.loads(raw)
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert raw == canonical, rel
        assert payload["schema_version"] == "m12b-report-v1"
        assert payload["milestone"] == "M12B"
        assert payload["config_sha256"] == sha
    raw_csv = (REPO_ROOT / "reports/m12b_candidate_comparison.csv").read_bytes()
    assert b"\r\n" not in raw_csv
    rows = list(csv.DictReader(raw_csv.decode("utf-8").splitlines()))
    assert len(rows) == 9
    assert [r["candidate_id"] for r in rows] == list(CANDIDATE_ORDER)
    assert list(rows[0]) == [
        "candidate_id", "role", "method", "ratio", "matched_control",
        "stage_b_clean_primary", "stage_b_clean_delta_vs_k03",
        "stage_b_worst_frozen_delta", "stage_b_mean_frozen_delta",
        "stage_b_worst_schedule_delta", "stage_b_mean_schedule_delta",
        "stage_b_delta_vs_matched_control", "stage_b_clean_route_pass",
        "stage_b_robustness_route_pass", "stage_b_passed",
        "stage_c_activated", "stage_c_clean_primary", "stage_c_clean_delta_vs_k03",
        "stage_c_worst_frozen_delta", "stage_c_mean_frozen_delta",
        "stage_c_worst_schedule_delta", "stage_c_mean_schedule_delta",
        "stage_c_route_a_pass", "stage_c_route_b_pass",
    ]
    assert all(r["stage_c_activated"] == "False" for r in rows)
    assert all(r["stage_b_passed"] == "False" for r in rows)
    # No forbidden root submission/no new notebooks.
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


def test_m12b_aggregate_only_no_patient_identifiers() -> None:
    train_ids = set()
    with (REPO_ROOT / "data/train.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    files = list(EXPECTED_DELIVERABLES) + [
        "reports/m12b_external_registry_governance_update.json",
    ]
    for rel in files:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text, rel
        assert '"PROGRESSDAY":' not in text, rel
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        assert sorted(tokens & train_ids) == [], rel
        assert '"prognosis' not in text and "patient_id=" not in text.lower()


def test_m12b_stage_a_reference_and_quality_evidence() -> None:
    gen = _load("reports/m12b_generator_registry.json")
    sa = gen["stage_a_verification"]
    assert sa["status"] == "PASS" and sa["all_checks_passed"] is True
    ref = sa["checks"]["k03_reference"]
    assert ref["status"] == "PASS" and ref["all_reference_checks_passed"] is True
    assert ref["reconstructed_clean_primary"] == pytest.approx(0.649927529242, abs=1e-9)
    assert ref["reconstructed_repeat_means"]["2027"] == pytest.approx(0.656512461210, abs=1e-9)
    assert ref["reconstructed_worst_frozen_scenario"] == "S05d_longitudinal_absent"
    assert ref["reconstructed_worst_frozen_primary"] == pytest.approx(0.642222758886, abs=1e-9)
    assert ref["reconstructed_mean_frozen_primary"] == pytest.approx(0.647185483631, abs=1e-9)
    assert ref["reconstructed_worst_schedule_scenario"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert ref["reconstructed_worst_schedule_primary"] == pytest.approx(0.645894920163, abs=1e-9)
    assert ref["reconstructed_mean_schedule_primary"] == pytest.approx(0.6481294850005804, abs=1e-9)
    assert ref["m7_component_checkpoints_verified"] == 45
    assert ref["k03_schedule_caches_verified"] == 15
    assert sa["checks"]["generator_determinism"]
    for cid, rec in sa["checks"]["generator_determinism"].items():
        assert rec["frame_exact_equal"] is True and rec["event_equal"] is True
        assert rec["time_equal"] is True and rec["provenance_equal"] is True
    assert sa["checks"]["method_d_determinism"]["components_exact_equal"] is True
    assert sa["checks"]["method_d_determinism"]["outcomes_used_in_fit"] is False
    assert sa["checks"]["row_order_invariance_method_a"] is True
    assert sa["checks"]["quality_preflight"]["all_hard_gates_passed"] is True
    assert sa["first_outer_fold"]["fold_key"] == [2027, 0]
    assert sa["first_outer_fold"]["wall_seconds_all_nine_candidates"] > 0
    assert sa["first_outer_fold"]["peak_rss_kib_after_first_fold"] > 0
    assert sa["first_outer_fold"]["target_2gib_exceeded"] is False
    assert sa["first_outer_fold"]["hard_ceiling_exceeded"] is False
    assert len(gen["locked_candidate_panel"]) == 9
    assert gen["semantic_corrections_reference"]["version"] == "m12a1-semantic-erratum-v1"
    assert gen["semantic_corrections_reference"]["no_toxicity_or_treatment_sequence_experiment_in_m12b"] is True
    quality = _load("reports/m12b_synthetic_quality.json")
    assert quality["all_hard_gates_passed"] is True
    assert quality["stage"] == "quality_preflight_before_predictive_evaluation"
    assert quality["folds_checked"] == 5
    assert quality["hard_gate_failures"] == []
    assert len(quality["candidate_space_summary"]) == 14
    for item in quality["candidate_space_summary"]:
        assert item["all_hard_constraints_zero"] is True
        assert sum(item["max_constraint_violation_counts"].values()) == 0
        if item["candidate_id"].startswith("M12B_DUPLICATION_CONTROL"):
            assert item["synthetic_exact_duplicate_rate_max"] == pytest.approx(1.0)
            assert item["discriminator_pooled_auc_mean"] == pytest.approx(0.5, abs=1e-9)
        else:
            assert item["synthetic_exact_duplicate_rate_max"] == 0.0
        assert item["missingness_pattern_match_fraction_mean"] >= 0.9997
    # No synthetic records or per-patient lists in reports.
    text = (REPO_ROOT / "reports/m12b_synthetic_quality.json").read_text(encoding="utf-8")
    for forbidden_key in ('"synthetic_ids"', '"clean_predictions"', '"prediction":'):
        assert forbidden_key not in text


def test_m12b_stage_b_negative_screening_and_routes() -> None:
    sb = _load("reports/m12b_stage_b_screening.json")
    assert sb["stage_c_activated"] is False
    assert sb["stage_c_activation_rule"].startswith("Stage C activates iff")
    assert sb["passed_candidates"] == []
    assert sb["quality_preflight_passed"] is True
    assert sb["reference_k03_same_folds_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    assert len(sb["folds"]) == 5
    cands = sb["candidates"]
    assert set(cands) == set(CANDIDATE_ORDER)
    assert cands["REF_K03_CLEAN"]["clean_primary_c_index"] == pytest.approx(0.656512461210, abs=1e-9)
    expected = {
        "M12B_CONSTRAINED_1X": 0.654619792196,
        "M12B_CONSTRAINED_3X": 0.654365663395,
        "M12B_COPULA_1X": 0.643738689935,
        "M12B_COPULA_3X": 0.641450406899,
        "M12B_LOCAL_INTERP_1X": 0.654072467604,
        "M12B_MASKED_REPRESENTATION": 0.658169001065,
        "M12B_DUPLICATION_CONTROL_1X": 0.656110763404,
        "M12B_DUPLICATION_CONTROL_3X": 0.657264752937,
    }
    for cid, val in expected.items():
        assert cands[cid]["clean_primary_c_index"] == pytest.approx(val, abs=1e-9), cid
        assert cands[cid]["passed_stage_b"] is False
        assert cands[cid]["clean_route_pass"] is False
        assert cands[cid]["robustness_route_pass"] is False
    best = cands["M12B_MASKED_REPRESENTATION"]
    assert best["delta_vs_k03_clean"] == pytest.approx(0.001656539855, abs=1e-9)
    assert best["nonnegative_fold_count_vs_k03"] == 2
    assert "fewer_than_4_nonnegative_folds" in best["clean_route_reasons"]
    assert best["worst_frozen_delta"] == pytest.approx(-0.000115310044, abs=1e-9)
    assert any("worst_frozen_improvement_below_+0.005" in r for r in best["robustness_route_reasons"])
    # Controls diagnostic only and matched deltas present.
    assert cands["M12B_DUPLICATION_CONTROL_1X"]["eligible_candidate"] is False
    assert cands["M12B_DUPLICATION_CONTROL_3X"]["eligible_candidate"] is False
    assert cands["M12B_CONSTRAINED_1X"]["matched_control"] == "M12B_DUPLICATION_CONTROL_1X"
    assert cands["M12B_CONSTRAINED_1X"]["delta_vs_matched_control_clean"] is not None
    assert len(sb["paired_bootstrap"]["comparisons"]) >= 8
    assert sb["paired_bootstrap"]["bootstrap_protocol"]["bootstrap_replicates"] == 2000
    assert sb["paired_bootstrap"]["bootstrap_protocol"]["seed"] == 3201
    assert sb["paired_bootstrap"]["bootstrap_protocol"]["valid_replicates"] == 2000
    assert len(sb["robustness_summary"]) == 9
    assert len(sb["schedule_summary"]) == 9
    # Stage C explicitly inactive in all corresponding reports.
    cv = _load("reports/m12b_cv_results.json")
    rob = _load("reports/m12b_robustness_results.json")
    sch = _load("reports/m12b_schedule_results.json")
    for payload in (cv, rob, sch):
        assert payload["stage_c_activated"] is False
        assert "stage_c_inactivation_reason" in payload and payload["stage_c_inactivation_reason"]
    assert cv["candidate_assessments"] == {}
    assert rob["stage_b_robustness"]["M12B_MASKED_REPRESENTATION"]
    assert sch["stage_b_schedule"]["M12B_MASKED_REPRESENTATION"]


def test_m12b_weighting_controls_runtime_and_markdown() -> None:
    w = _load("reports/m12b_weighting_and_duplication_controls.json")
    assert w["locked_weighting_policy"]["total_row_weight_equals_real_train_count"] is True
    assert w["locked_weighting_policy"]["clean_row_weight"] == 1.0
    assert w["locked_weighting_policy"]["augmented_row_weight_formula"] == "1/(1+ratio)"
    assert w["locked_weighting_policy"]["ecdf_reference_uses_real_outer_training_rows_only"] is True
    for cid in CANDIDATE_ORDER:
        if cid == "REF_K03_CLEAN":
            continue
        assert cid in w["candidate_weight_and_pair_summary"]
        comps = w["candidate_weight_and_pair_summary"][cid]
        assert set(comps) == {"component_a_aft_ecog", "component_b_xgbcox_ecog", "component_c_rank_transfer"}
        for cid_comp, rec in comps.items():
            assert rec["equals_real_train_count"] is True
            assert rec["real_only_ecdf_reference_equals_n_real"] is True
    assert w["duplication_control_measurements"]["M12B_DUPLICATION_CONTROL_1X"]["semantic_role"] == "diagnostic_reference_only_not_deployment_candidate"
    assert w["duplication_control_measurements"]["M12B_DUPLICATION_CONTROL_3X"]["semantic_role"] == "diagnostic_reference_only_not_deployment_candidate"
    runtime = _load("reports/m12b_runtime_resources.json")
    assert runtime["cpu_only"] is True
    assert runtime["stage_c_activated"] is False
    assert runtime["total_campaign_wall_seconds"] > 0
    assert runtime["peak_rss_kib"] > 0
    assert runtime["hard_ceiling_exceeded"] is False
    assert runtime["target_2gib_exceeded"] is False
    assert runtime["peak_rss_gib"] < 2.0
    assert runtime["stage_a_first_fold_wall_seconds"] > 0
    assert runtime["first_fold_peak_rss_kib"] > 0
    assert len(runtime["per_candidate_first_fold_runtime_seconds"]) == 9
    assert runtime["library_versions"]["numpy"] and runtime["library_versions"]["xgboost"]
    md = (REPO_ROOT / "reports/M12B_survival_aware_augmentation.md").read_text(encoding="utf-8")
    for needle in (
        "M12A.1 erratum", "Stage A verification", "Synthetic-data quality",
        "Stage B exploratory screening", "Stage C was NOT activated",
        "M12B_NEGATIVE_SCREENING_RESULT", "Competitive confidentiality",
        "Runtime and resources", "Matched duplication controls",
        "Stage C full validation status",
    ):
        assert needle in md, needle


def test_m12b_governance_docs_and_security_compliance() -> None:
    cfg = _load("configs/m12b_survival_augmentation.json")
    assert cfg["confidentiality_and_external_data_policy"]["no_public_forum_disclosure"] is True
    assert cfg["confidentiality_and_external_data_policy"]["no_contact_dataset_providers_or_organizers_in_m12b"] is True
    assert cfg["confidentiality_and_external_data_policy"]["no_external_patient_data_acquisition_in_m12b"] is True
    assert cfg["confidentiality_and_external_data_policy"]["no_individualized_public_organizer_authorization_required_when_rules_and_license_clearly_permit"] is True
    gov = _load("reports/m12b_external_registry_governance_update.json")
    assert gov["preserved_registry_sha256"] == sha256_file(REPO_ROOT / "reports/m12a_external_dataset_registry.json")
    assert gov["policy"]["no_public_forum_disclosure"] is True
    assert gov["policy"]["controlled_access_sources_remain_blocked"] is True
    assert gov["policy"]["ambiguous_license_sources_remain_unresolved"] is True
    assert gov["policy"]["no_external_patient_level_download_or_acquisition_in_m12b"] is True
    dec = (REPO_ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    assert "ADR-060" in dec and "ADR-061" in dec
    assert "no additional dataset-specific" in dec
    assert "competitive confidentiality" in dec.lower()
    for rel in ("AGENTS.md", "README.md", "docs/ARCHITECTURE.md", "docs/DATA_SCHEMA.md", "docs/DECISIONS.md", "docs/EXPERIMENTS.md", "docs/ROADMAP.md", "docs/STATUS.md", "docs/VALIDATION.md"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "M12B" in text, rel
        assert "M12A.1" in text, rel
    # Confirmation/test/full-data refit prohibited and no evidence of access.
    for rel in ("reports/m12b_cv_results.json", "reports/m12b_stage_b_screening.json", "reports/m12b_runtime_resources.json"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "CONFIRMATION_PREDICTION" not in text
    assert cfg["frozen_m3"]["confirmation_outcomes_must_not_be_reopened"] is True


def test_m12b_protected_artifacts_and_historical_evidence_unchanged() -> None:
    cfg = _load("configs/m12b_survival_augmentation.json")
    integrity = cfg["integrity_requirements"]
    for rel, expected in integrity["preserved_tracked_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    for rel, expected in integrity["raw_csv_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected, rel
    assert sha256_file(REPO_ROOT / "reports/M12A_1_semantic_corrections.md") == integrity["semantic_erratum_sha256"]
    assert sha256_file(REPO_ROOT / "configs/k03_calibration.json") == "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4"
    assert sha256_file(REPO_ROOT / "configs/m3_validation.json") == "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
    assert sha256_file(REPO_ROOT / "reports/m3_fold_manifest.json") == "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210"
    assert sha256_file(REPO_ROOT / "reports/m9_4_confirmation_evaluation.json") == "00a4d63e132cb9a38615c48eb63902726cf6e33d1935b76c92e1f1638ab7a049"
    assert not (REPO_ROOT / "artifacts/m9_4/confirmation_execution/evaluation_execution.lock").exists()
    assert len(integrity["preserved_tracked_files_sha256"]) == 491
    assert len(integrity["raw_csv_files_sha256"]) == 19
