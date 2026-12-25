from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from novartis_pfs.m9_4.config import (
    M94_CHALLENGER_ID,
    M94_CONFIRM_FINGERPRINT,
    M94_CTRL_ID,
    M94_DEV_MEMBERSHIP_SHA256,
    M94_FROZEN_SCENARIOS,
    M94_PANEL_IDS,
    M94_SCHEDULE_SCENARIOS,
    load_m9_4_config,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
CONFIG_PATH = REPO_ROOT / "configs" / "m9_4_confirmation_protocol.json"
DATA_ROOT = REPO_ROOT / "data"
DELIVERABLES = (
    "configs/m9_4_confirmation_protocol.json",
    "reports/m9_4_candidate_lock.json",
    "reports/m9_4_reference_split_manifest.json",
    "reports/m9_4_confirmation_readiness.json",
    "reports/M9_4A_independent_confirmation_protocol.md",
)
JSON_FILES = (
    "reports/m9_4_candidate_lock.json",
    "reports/m9_4_reference_split_manifest.json",
    "reports/m9_4_confirmation_readiness.json",
)


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_m9_4a_deliverables_protocol_lock_and_canonical_serialization() -> None:
    config, sha, specs = load_m9_4_config(CONFIG_PATH)
    assert sha == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
    assert sha == sha256_file(CONFIG_PATH)
    assert config["milestone"] == "M9.4A"
    assert config["starting_checkpoint"] == "49f6bd1803a7195dd2b1582f7f1d4869ca697c56"
    assert tuple(specs) == M94_PANEL_IDS == ("CTRL_K03", "CHALLENGER_M9_1_W10")
    for rel in DELIVERABLES:
        p = REPO_ROOT / rel
        assert p.is_file() and p.stat().st_size > 0
    for rel in JSON_FILES:
        p = REPO_ROOT / rel
        payload = json.loads(p.read_text(encoding="utf-8"))
        canonical = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        assert p.read_text(encoding="utf-8") == canonical, rel
    assert (REPO_ROOT / "reports" / "m9_4_confirmation_evaluation.json").is_file()
    assert (REPO_ROOT / "reports" / "M9_4B_confirmation_evaluation.md").is_file()
    assert not (REPO_ROOT / "submission.csv").exists()
    assert sorted(p.name for p in (REPO_ROOT / "notebooks" / "research").glob("*.ipynb")) == [
        "m8b_gpu_foundation_screening.ipynb", "m8b_gpu_preflight.ipynb",
        "m8b_gpu_stage_c_validation.ipynb", "m8b_gpu_stage_d_robustness.ipynb",
    ]
    assert not (REPO_ROOT / "artifacts" / "m9_4" / "confirmation_execution" / "evaluation_execution.lock").exists()


def test_candidate_lock_hashes_panel_and_prohibited_members() -> None:
    lock = _load("m9_4_candidate_lock.json")
    assert lock["schema_version"] == "m9-4-candidate-lock-v1"
    assert lock["milestone"] == "M9.4A"
    assert lock["protocol_config_sha256"] == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
    assert lock["locked_confirmation_panel"] == list(M94_PANEL_IDS)
    assert lock["development_search_closed"] is True
    assert lock["challenger_passed_original_m9_1_screening_thresholds"] is False
    assert lock["preserved_negative_screening_decisions"] == {
        "M9.1": "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE",
        "M9.2": "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE",
        "M9.3": "RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE",
    }
    expected_hashes = {
        "CHALLENGER_M9_1_W10": "75b8494530563271d52240e3912ef144cabd29c073233a8d2e9e9aa08f25420f",
        "CTRL_K03": "10977e1550ba6d847b4660cde92b08992709b6fb73036a4eedc952a618eac452",
        "CTRL_K03__component_locks": {
            "component_a_aft_ecog": "717722541ed66701d4debec92dedaa60203c828b2da2705034af5bc56afd3361",
            "component_b_xgbcox_ecog": "fd9098620d70e8ff4857bfbc491824f8cf4d81f1d50947250efc1594cdaa8411",
            "component_c_rank_transfer": "55ffea8d4e455f265fee1da73bb55c9cc4cd32d2063fa7ee9f8f46c59f9f4000",
        },
        "TABICL_V2_PSEUDO_RMST730_COMPACT": "a4611e98fa92e2e0bb637b7bf782a069a6778d39239f93396f65c9b45003d5e4",
    }
    assert lock["candidate_lock_hashes"] == expected_hashes
    assert lock["panel_lock_sha256"] == "71548ff542889bb72dc692201d0784b067b0da0f41cf5d4b09615a1f03fb8557"
    assert all(len(v) == 64 for k, v in lock["candidate_lock_hashes"].items() if isinstance(v, str))
    assert len(lock["candidates"]["CTRL_K03"]["source_config_sha256"]) == 64
    assert lock["candidates"]["CTRL_K03"]["component_locks"]["component_a_aft_ecog"]["model_fingerprint"] == "082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6"
    assert lock["candidates"]["CTRL_K03"]["component_locks"]["component_b_xgbcox_ecog"]["model_fingerprint"] == "1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7"
    assert lock["candidates"]["CTRL_K03"]["component_locks"]["component_c_rank_transfer"]["model_fingerprint"] == "da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763"
    tab = lock["challenger_component_lock"]["tabicl_component"]
    assert tab["candidate_id"] == "TABICL_V2_PSEUDO_RMST730_COMPACT"
    assert tab["checkpoint_sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    assert tab["pseudo_horizon_days"] == 730.0
    assert tab["clipping"] == "never_clip_pseudo_observations"
    assert tab["reference_split_fingerprint"] == "4dea4a9b5d3fa7d876e342e97853801738806b63daf08be39703851271e77d90"
    assert tab["frozen_reference_size"] == 974
    assert tab["confirmation_distribution_used_for_normalization"] is False
    assert lock["prohibited_panel_members"] and any("M9.3" in s for s in lock["prohibited_panel_members"])
    assert lock["k03_production_fit_verified"] is True and lock["reference_normalization_frozen_verified"] is True
    assert lock["all_checks_passed"] is True
    # Exact panel content has only two candidates; no M9.3/M9.2 candidate IDs as panel keys.
    assert set(lock["candidates"]) == {M94_CTRL_ID, M94_CHALLENGER_ID}
    assert lock["candidates"][M94_CHALLENGER_ID]["formula"] == "0.90 * K03 + 0.10 * T730"
    assert lock["candidates"][M94_CHALLENGER_ID]["k03_weight"] == 0.90
    assert lock["candidates"][M94_CHALLENGER_ID]["t730_weight"] == 0.10


def test_reference_split_manifest_and_frozen_development_normalization_evidence() -> None:
    ref = _load("m9_4_reference_split_manifest.json")
    assert ref["schema_version"] == "m9-4-reference-split-manifest-v1"
    assert ref["protocol_config_sha256"] == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
    assert ref["development_membership_sha256"] == M94_DEV_MEMBERSHIP_SHA256
    assert ref["confirmation_membership_fingerprint"] == M94_CONFIRM_FINGERPRINT
    assert ref["confirmation_partition_unmodified"] is True and ref["m3_validation_configuration_unmodified"] is True
    rs = ref["reference_split"]
    assert rs["seed"] == 2031 and rs["folds"] == 3
    assert rs["partition"] == "complete frozen 974-patient development partition"
    assert rs["stratify_by"] == "event_status_x_time_strata"
    assert rs["ranking_template"] == "{reference_seed}:reference:{USUBJID}"
    assert rs["assignment_method"] == "within_stratum_sha256_rank_round_robin"
    assert rs["stratum_strategy_used"] == "event_status_x_time_strata"
    assert rs["fallback_applied"] is False
    assert rs["overall_fingerprint"] == "4dea4a9b5d3fa7d876e342e97853801738806b63daf08be39703851271e77d90"
    assert [f["validation_fingerprint"] for f in rs["fold_fingerprints"]] == [
        "8e7503564205ab65175c29695e46f5ce1a19bf95675417f237a05c958df91a94",
        "bbe24bb7e4ae328477a085c9142a5234e809184e58935a022bef296e607ee88f",
        "e1baaa829f4fb48ccde50496186cf3f1d14d7deec607a53f1e271177d3a9b0e3",
    ]
    assert rs["coverage_exactly_once"] is True and rs["training_validation_disjoint"] is True
    assert rs["development_only"] is True and rs["confirmation_ids_excluded"] is True
    assert rs["all_checks_passed"] is True and rs["patient_level_membership_committed"] is False
    rows = rs["fold_summaries"]
    assert len(rows) == 3
    assert sum(r["validation_patient_count"] for r in rows) == 974
    assert sum(r["training_patient_count"] for r in rows) == 2 * 974  # each fold trains on complement
    assert [(r["fold_index"], r["validation_patient_count"], r["training_patient_count"], r["validation_events"], r["validation_censored"], r["validation_comparable_pairs"]) for r in rows] == [
        (0, 328, 646, 174, 154, 34872),
        (1, 325, 649, 172, 153, 34073),
        (2, 321, 653, 169, 152, 33164),
    ]
    fr = ref["frozen_reference_normalization"]
    assert fr["candidate_id"] == "TABICL_V2_PSEUDO_RMST730_COMPACT"
    assert fr["method"] == "training_reference_empirical_cdf_midrank"
    assert fr["reference_size"] == 974
    assert fr["reference_scores_sha256"] == "37a0370294f0a3dac302a1862a1fb25c70556fec1a18654a0db68d00ee106531"
    assert fr["checkpoint_sha256"] == "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"
    assert fr["exactly_one_reference_prediction_per_development_patient"] is True
    assert fr["heldout_reference_patient_context_exclusion"] is True
    assert fr["self_target_exposure_prohibited"] is True
    assert fr["confirmation_patients_excluded"] is True
    assert fr["preprocessing_training_only_per_fold"] is True
    assert fr["all_folds_rmst730_supported_unclipped"] is True
    assert fr["all_checks_passed"] is True
    assert fr["confirmation_prediction_distribution_used_for_normalization"] is False
    assert fr["reference_frozen_before_confirmation_inference"] is True
    diag = fr["reference_diagnostics"]
    assert diag["finite"] is True and diag["unique_count"] == 973
    assert diag["exact_tie_entry_count_n_minus_unique"] == 1
    assert diag["exact_tie_fraction_of_reference_entries"] == pytest.approx(1.0 / 974.0, abs=1e-15)
    assert diag["monotonic_nondecreasing_fit_verified"] is True and diag["all_finite"] is True
    assert fr["normalized_reference_summary"]["finite"] is True
    assert fr["normalized_reference_summary"]["within_unit_interval"] is True
    assert fr["normalized_reference_summary"]["monotonic_nondecreasing_fit_verified"] is True
    assert fr["normalized_reference_summary"]["mean"] == pytest.approx(0.5, abs=1e-12)
    assert fr["normalized_reference_summary"]["min"] >= 0.0 and fr["normalized_reference_summary"]["max"] <= 1.0
    assert len(fr["folds"]) == 3
    assert [(f["fold_index"], f["context_patient_count"], f["validation_patient_count"]) for f in fr["folds"]] == [
        (0, 646, 328), (1, 649, 325), (2, 653, 321)
    ]
    for f in fr["folds"]:
        assert f["pseudo_horizon_days"] == 730.0
        assert f["pseudo_support"]["supported"] is True
        assert f["pseudo_summary"]["clipped"] is False
        assert f["pseudo_summary"]["count"] == f["context_patient_count"]
        assert f["context_validation_disjoint"] is True
        assert f["confirmation_excluded_from_fit_and_context"] is True
        assert f["self_target_exposure_excluded"] is True
        assert f["preprocessing_fit_on_reference_training_only"] is True
        assert f["encoded_feature_count"] > 0
    assert ref["all_checks_passed"] is True
    assert ref["private_reference_artifacts"]["not_committed_ignored_private"] is True


def test_readiness_report_gate_command_and_scope_restrictions() -> None:
    ready = _load("m9_4_confirmation_readiness.json")
    lock = _load("m9_4_candidate_lock.json")
    assert ready["schema_version"] == "m9-4-confirmation-readiness-v1"
    assert ready["status"] == "PASS" and ready["all_checks_passed"] is True
    assert ready["protocol_config_sha256"] == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
    assert ready["candidate_lock_sha256"] == lock["panel_lock_sha256"] == "71548ff542889bb72dc692201d0784b067b0da0f41cf5d4b09615a1f03fb8557"
    assert ready["candidate_lock_hashes"] == lock["candidate_lock_hashes"]
    assert ready["candidate_lock_file_sha256"] == sha256_file(REPORTS / "m9_4_candidate_lock.json") == "ad69286418d5fbddc70dc4bbe097128f62085938ace324d588a09d5d11fcf918"
    assert ready["reference_split_manifest_file_sha256"] == sha256_file(REPORTS / "m9_4_reference_split_manifest.json") == "97ec08a5c54ac04061424b824120cb0fa1523e12e784efc1b42fe51efa9e9b72"
    assert ready["development_search_closed"] is True
    assert ready["locked_panel"] == list(M94_PANEL_IDS) and ready["locked_challenger"] == M94_CHALLENGER_ID
    assert ready["partition_verification"]["status"] == "PASS"
    assert ready["partition_verification"]["confirmation_partition_size"] == 172
    assert ready["partition_verification"]["confirmation_events"] == 91 and ready["partition_verification"]["confirmation_censored"] == 81
    assert ready["partition_verification"]["development_partition_size"] == 974
    assert ready["partition_verification"]["protected_artifact_count"] == 38
    assert ready["partition_verification"]["raw_csv_file_count"] == 19
    assert ready["k03_reference_reconstruction"]["status"] == "PASS"
    assert ready["k03_reference_reconstruction"]["clean_primary_c_index"] == pytest.approx(0.649927529242, abs=1e-12)
    assert ready["k03_production_fit_verification"]["accepted_k03_fixed_cv_production_fit_reproduced"] is True
    assert ready["reference_split_verification"]["overall_fingerprint"] == "4dea4a9b5d3fa7d876e342e97853801738806b63daf08be39703851271e77d90"
    assert ready["frozen_reference_normalization"]["all_checks_passed"] is True
    assert ready["frozen_reference_normalization"]["reference_scores_sha256"] == "37a0370294f0a3dac302a1862a1fb25c70556fec1a18654a0db68d00ee106531"
    assert ready["predeclared_recommendation_rule"]["confirmation_clean_c_index_delta_vs_k03_min"] == 0.003
    assert ready["predeclared_recommendation_rule"]["worst_frozen_robustness_delta_vs_k03_min"] == -0.002
    assert ready["predeclared_recommendation_rule"]["mean_frozen_robustness_delta_vs_k03_min"] == -0.002
    assert ready["predeclared_recommendation_rule"]["mean_schedule_stress_delta_vs_k03_min"] == -0.002
    assert ready["predeclared_recommendation_rule"]["worst_schedule_stress_delta_vs_k03_min"] == -0.003
    assert ready["predeclared_recommendation_rule"]["no_automatic_promotion"] is True
    gate = ready["irreversible_access_gate"]
    assert gate["prepare_executed_authorized"] is True
    assert gate["execute_confirmation_authorized_in_m9_4a"] is False
    assert gate["requires_explicit_owner_authorization"] is True
    assert gate["required_env_vars"]["M9_4_CONFIRMATION_AUTHORIZED"] == "1"
    assert gate["required_env_vars"]["M9_4_AUTHORIZATION_REFERENCE"] == "<non-empty owner authorization reference>"
    assert gate["required_env_vars"]["M9_4_LOCKED_PROTOCOL_SHA256"] == ready["protocol_config_sha256"]
    cmd = gate["expected_command"]
    assert "scripts/run_m9_4_execute_confirmation.py" in cmd
    assert "--protocol configs/m9_4_confirmation_protocol.json" in cmd
    assert f"--expected-protocol-sha256 {ready['protocol_config_sha256']}" in cmd
    assert "M9_4_CONFIRMATION_AUTHORIZED=1" in cmd and "M9_4_AUTHORIZATION_REFERENCE=" in cmd and "M9_4_LOCKED_PROTOCOL_SHA256=" in cmd
    assert gate["prediction_artifact_freeze_before_targets_opened"] is True
    assert gate["immutable_receipt_required"] is True
    assert gate["subsequent_exact_reproduction_verification_only"] is True
    assert gate["no_modified_candidate_or_confirmation_tuning"] is True
    access = ready["confirmation_partition_access_status"]
    assert access["confirmation_partition_identity_verified"] is True
    assert access["confirmation_features_loaded_for_fitting"] is False
    assert access["confirmation_features_loaded_for_prediction_in_m9_4a"] is False
    assert access["confirmation_outcomes_opened_for_metric_scoring_in_m9_4a"] is False
    assert access["confirmation_partition_marked_accessed_for_evaluation"] is False
    assert access["confirmation_partition_untouched"] is True
    assert ready["synthetic_and_development_verification"]["confirmation_scoring_executed_in_m9_4a"] is False
    assert ready["synthetic_and_development_verification"]["confirmation_performance_estimates_generated_in_m9_4a"] is False
    scope = ready["scope_restrictions"]
    for flag in (
        "no_kaggle_notebook_generation", "no_kaggle_submission", "no_gpu_execution",
        "no_full_1146_data_refit", "no_deployment_promotion", "no_additional_model_search_or_tuning",
        "future_full_data_refit_requires_separate_milestone_authorization",
        "preserved_historical_artifacts_and_k01_k02_k03_notebooks",
    ):
        assert scope[flag] is True
    # Readiness includes no confirmation performance metrics/scores.
    assert "primary_endpoint" not in ready
    assert "challenger_c_index" not in json.dumps(ready)


def test_markdown_and_committed_reports_aggregate_privacy_no_patient_ids() -> None:
    md = (REPORTS / "M9_4A_independent_confirmation_protocol.md").read_text(encoding="utf-8")
    for phrase in (
        "# M9.4A — Independent Confirmation Protocol and Candidate Lock",
        "Development-set model search formally closed",
        "CTRL_K03", "CHALLENGER_M9_1_W10", "0.90 × K03 + 0.10 × T730",
        "EXECUTE_CONFIRMATION", "not authorized", "seed `2031`", "Frozen ECDF reference",
        "0.003", "recommend retaining K03", "scripts/run_m9_4_execute_confirmation.py",
        "No confirmation performance metric was computed in M9.4A",
    ):
        assert phrase in md, phrase
    # No patient identifiers from train.csv in any committed M9.4A report.
    train_ids: set[str] = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    assert len(train_ids) == 1146
    for rel in DELIVERABLES:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", text))
        leaked = sorted(tokens & train_ids)
        assert leaked == [], f"patient identifier leak in {rel}: {leaked[:3]}"
    for rel in ("reports/m9_4_candidate_lock.json", "reports/m9_4_reference_split_manifest.json", "reports/m9_4_confirmation_readiness.json"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert '"USUBJID":' not in text
        assert '"PROGRESSDAY":' not in text


def test_preserved_raw_csv_and_submission_absence() -> None:
    raw = sorted(p for p in DATA_ROOT.rglob("*.csv"))
    assert len(raw) == 19
    assert not (REPO_ROOT / "submission.csv").exists()


def test_m9_4b_authorized_confirmation_aggregate_evidence_privacy_and_recommendation() -> None:
    ev_path = REPORTS / "m9_4_confirmation_evaluation.json"
    md_path = REPORTS / "M9_4B_confirmation_evaluation.md"
    assert ev_path.is_file() and md_path.is_file()
    assert sha256_file(ev_path) == "00a4d63e132cb9a38615c48eb63902726cf6e33d1935b76c92e1f1638ab7a049"
    assert sha256_file(md_path) == "b93556e1b4ef2a1dcae8675d7c527fe77feecabde1f95a2d2c871d67f7413c8e"
    text = ev_path.read_text(encoding="utf-8")
    ev = json.loads(text)
    canonical = json.dumps(ev, indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert text == canonical
    assert ev["schema_version"] == "m9-4-confirmation-scoring-v1"
    assert ev["milestone"] == "M9.4B"
    assert ev["protocol_shas"]["protocol_config_sha256"] == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
    assert ev["total_config_sha256"] == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
    assert ev["panel_models"] == list(M94_PANEL_IDS) == ["CTRL_K03", "CHALLENGER_M9_1_W10"]
    assert ev["confirmation_target_contract"] == {
        "n_patients": 172, "events": 91, "censored": 81, "exactly_locked_172_91_81": True
    }
    prim = ev["primary_endpoint"]
    assert prim["models"]["CTRL_K03"] == {
        "c_index": pytest.approx(0.6056842105263158, abs=1e-15), "n_patients": 172,
        "events": 91, "censored": 81, "comparable_pairs": 9500,
    }
    assert prim["models"]["CHALLENGER_M9_1_W10"] == {
        "c_index": pytest.approx(0.6041052631578947, abs=1e-15), "n_patients": 172,
        "events": 91, "censored": 81, "comparable_pairs": 9500,
    }
    assert prim["delta_challenger_minus_k03"] == pytest.approx(-0.0015789473684211242, abs=1e-15)
    assert ev["comparable_pair_counts"] == 9500
    boot = ev["paired_confidence_interval"]
    assert boot["bootstrap_replicates"] == 2000 and boot["valid_replicates"] == 2000
    assert boot["skipped_degenerate_replicates"] == 0 and boot["seed"] == 3201
    assert boot["bootstrap_delta_ci_95_low"] == pytest.approx(-0.006700755447038386, abs=1e-15)
    assert boot["bootstrap_delta_ci_95_high"] == pytest.approx(0.0032634692993456066, abs=1e-15)
    assert boot["bootstrap_delta_mean"] == pytest.approx(-0.0016457293240795155, abs=1e-15)
    comp = ev["pair_complementarity_challenger_vs_k03"]
    assert comp["total_comparable_pairs"] == 9500
    assert comp["pair_ranking_disagreement_count"] == 157
    assert comp["concordant_pairs_recovered_equivalent"] == pytest.approx(70.5, abs=1e-12)
    assert comp["concordant_pairs_lost_equivalent"] == pytest.approx(85.5, abs=1e-12)
    assert comp["net_concordance_change_equivalent_pairs"] == pytest.approx(-15.0, abs=1e-12)
    assert ev["prediction_rank_agreement"]["spearman"] == pytest.approx(0.9983715486803043, abs=1e-12)
    assert ev["prediction_rank_agreement"]["kendall_tau_b"] == pytest.approx(0.9693301620509489, abs=1e-12)
    rob = ev["frozen_robustness_summary"]
    assert rob["k03_worst"] == {"scenario_id": "S05d_longitudinal_absent", "c_index": pytest.approx(0.59, abs=1e-15)}
    assert rob["challenger_worst"] == {"scenario_id": "S05d_longitudinal_absent", "c_index": pytest.approx(0.590421052631579, abs=1e-15)}
    assert rob["worst_delta_challenger_minus_k03"] == pytest.approx(0.00042105263157898865, abs=1e-15)
    assert rob["mean_delta_challenger_minus_k03"] == pytest.approx(-0.00048582995951429453, abs=1e-15)
    sch = ev["schedule_stress_summary"]
    assert sch["k03_worst"]["scenario_id"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert sch["challenger_worst"]["scenario_id"] == "SCHED_EARLY_FOLLOWUP_RETAINED"
    assert sch["mean_delta_challenger_minus_k03"] == pytest.approx(-0.001045112781954849, abs=1e-15)
    assert sch["worst_delta_challenger_minus_k03"] == pytest.approx(-0.000526315789473597, abs=1e-15)
    assert set(ev["stress_scenarios_detail"]) == (
        {f"frozen__{s}" for s in M94_FROZEN_SCENARIOS} | {f"schedule__{s}" for s in M94_SCHEDULE_SCENARIOS}
    )
    for case_key, row in ev["stress_scenarios_detail"].items():
        assert row["delta_challenger_minus_k03"] == pytest.approx(row["challenger_c_index"] - row["k03_c_index"], abs=1e-15)
        assert row["k03_counts"]["n_patients"] == 172 and row["challenger_counts"]["n_patients"] == 172
    rec = ev["recommendation"]
    assert rec["recommendation"] == "RECOMMEND_RETAIN_K03"
    assert rec["criteria_met"] is False and rec["retain_k03"] is True and rec["recommend_challenger"] is False
    assert rec["inconclusive"] is True and rec["paired_ci_includes_zero"] is True
    assert rec["paired_ci_upper_exceeds_0.003"] is True
    assert rec["material_contradictory_schedule_pattern"] is False
    assert rec["automatic_promotion_authorized"] is False
    assert rec["criteria_checks"] == {
        "clean_delta_ge_0.003": False,
        "worst_frozen_delta_ge_-0.002": True,
        "mean_frozen_delta_ge_-0.002": True,
        "mean_schedule_delta_ge_-0.002": True,
        "worst_schedule_delta_ge_-0.003": True,
    }
    assert "no statistical significance claim is permitted" in " ".join(rec["uncertainty_notes"])
    assert "inconclusive" in " ".join(rec["uncertainty_notes"])
    assert all(s["adequacy_status"] == "inadequate_descriptive_only" for s in ev["subgroup_adequacy"]["strata"])
    summary = ev["evaluation_receipt_summary"]
    assert summary["access_marker_sha256"] == "89cbd5c9c775b882e68958441092c29a70a78a0111a58555095f69796232cd51"
    assert summary["prediction_artifact_checksum_sha256"] == "b1cf7fa476ba894982cd20fab66153afac7afa4652bdd8b4c9668107e44b3651"
    assert summary["confirmation_partition_accessed"] is True
    md = md_path.read_text(encoding="utf-8")
    assert "RECOMMEND_RETAIN_K03" in md and "0.605684" in md and "0.604105" in md
    assert "inconclusive: `True`" in md and "no statistical significance claim is permitted" in md
    # No patient identifiers or patient-keyed fields leaked into aggregate reports.
    train_ids: set[str] = set()
    with (DATA_ROOT / "train.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            train_ids.add(str(row["USUBJID"]))
    for blob in (text, md):
        assert '"USUBJID":' not in blob
        assert '"PROGRESSDAY":' not in blob
        tokens = set(re.findall(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])", blob))
        assert sorted(tokens & train_ids) == []
    # If private authorized artifacts are present locally, verify their integrity and linkage.
    receipt_path = REPO_ROOT / "artifacts" / "m9_4" / "confirmation_execution" / "evaluation_receipt.json"
    marker_path = REPO_ROOT / "artifacts" / "m9_4" / "confirmation_execution" / "confirmation_access_marker.json"
    npz_path = REPO_ROOT / "artifacts" / "m9_4" / "confirmation_execution" / "predictions" / "confirmation_predictions.npz"
    if receipt_path.is_file():
        from novartis_pfs.m9_4.evaluation import verify_evaluation_receipt
        receipt = verify_evaluation_receipt(receipt_path)
        assert receipt["protocol_config_sha256"] == "3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6"
        assert receipt["authorization_reference"] == "OWNER_AUTHORIZED_M9_4B_LOCKED_CONFIRMATION"
        assert receipt["confirmation_partition_accessed"] is True
        assert receipt["access_intent_marker_persisted_before_target_loader"] is True
        assert receipt["prediction_artifact_checksum_sha256"] == summary["prediction_artifact_checksum_sha256"]
        assert receipt["access_marker_sha256"] == summary["access_marker_sha256"]
        assert receipt["aggregate_reports"]["evaluation_json_sha256"] == sha256_file(ev_path)
        assert receipt["aggregate_reports"]["evaluation_markdown_sha256"] == sha256_file(md_path)
        assert receipt["receipt_checksum_sha256"] == "f7a468f8758a545abb63533ada13a5e98ed620a12e59bb806fef9a56bf8ed1cd"
        assert marker_path.is_file() and npz_path.is_file()
        assert sha256_file(npz_path) == receipt["prediction_npz_sha256"] == "d492752164c82f5aa6188912ebb81d5090b4032cdca58cc86c37944a2d3f7f93"
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        assert marker["artifact_checksum_sha256"] == receipt["access_marker_sha256"]
        assert marker["schema_version"] == "m9-4-confirmation-access-intent-v1"
        assert marker["access_intent_persisted_before_target_loader"] is True
        assert marker["confirmation_partition_access_intent"] is True
        assert not (receipt_path.parent / "evaluation_execution.lock").exists()
