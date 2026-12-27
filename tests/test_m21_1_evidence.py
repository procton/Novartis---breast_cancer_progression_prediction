from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m21_1.config import ALL_MODEL_IDS, ENSEMBLE_IDS, RANKER_IDS, load_m21_1_config

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CONFIG = ROOT / "configs/m21_1_regularization_decomposition.json"

REQUIRED = [
    "configs/m21_1_regularization_decomposition.json",
    "reports/m21_1_reference_reconstruction.json",
    "reports/m21_1_matrix_redundancy_audit.json",
    "reports/m21_1_duplicate_equivalence_classes.json",
    "reports/m21_1_projection_diagnostics.json",
    "reports/m21_1_mathematical_verification.json",
    "reports/m21_1_ranker_cv_results.json",
    "reports/m21_1_ensemble_cv_results.json",
    "reports/m21_1_mechanism_comparisons.json",
    "reports/m21_1_effective_regularization.json",
    "reports/m21_1_coefficient_stability.json",
    "reports/m21_1_ab_complementarity.json",
    "reports/m21_1_ab_margin_decomposition.json",
    "reports/m21_1_targeted_pair_results.json",
    "reports/m21_1_paired_comparisons.json",
    "reports/m21_1_robustness_results.json",
    "reports/m21_1_schedule_results.json",
    "reports/m21_1_decision_assessment.json",
    "reports/m21_1_candidate_comparison.csv",
    "reports/m21_1_runtime_resources.json",
    "reports/m21_1_protected_evidence_audit.json",
    "reports/M21_1_effective_regularization_decomposition.md",
]


def _sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def test_required_deliverables_exist_and_nonempty() -> None:
    cfg, _ = load_m21_1_config(CONFIG)
    assert cfg["expected_deliverables"] == REQUIRED
    for rel in REQUIRED:
        p = ROOT / rel
        assert p.is_file(), rel
        assert p.stat().st_size > 0, rel


def test_run_summary_config_freeze_and_hashes_consistent() -> None:
    cfg_sha = _sha("configs/m21_1_regularization_decomposition.json")
    freeze = json.loads((REPORTS / "m21_1_config_freeze.json").read_text(encoding="utf-8"))
    run = json.loads((REPORTS / "m21_1_run_summary.json").read_text(encoding="utf-8"))
    assert cfg_sha == "e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259"
    assert freeze["config_sha256"] == cfg_sha == run["config_sha256"]
    assert run["experiment_fingerprint"] == freeze["experiment_fingerprint"] == "acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38"
    assert freeze["frozen_before_survival_campaign"] is True
    assert freeze["synthetic_verification_passed_before_survival"] is True
    assert freeze["synthetic_check_count"] == 33
    assert run["principal_status"] == "M21_1_REGULARIZATION_MECHANISM_PROMISING"
    assert run["execution_status"] == "COMPLETE"
    assert run["no_automatic_deployment_or_next_milestone"] is True
    assert run["no_threshold_weakening_after_results"] is True
    for k, h in run["report_hashes"].items():
        assert _sha("reports/" + k) == h, k
    assert _sha("reports/m21_1_runtime_resources.json") == run["runtime_report_sha256"]
    assert _sha("reports/m21_1_config_freeze.json") == run["config_freeze_sha256"]
    assert _sha("reports/m21_1_synthetic_verification_pre_survival.json") == run["synthetic_pre_survival_sha256"]
    assert _sha("reports/m21_1_reference_core_pre_survival.json") == run["reference_core_pre_survival_sha256"]
    assert _sha("reports/m21_1_protected_evidence_audit.json") == run["protected_evidence_audit_sha256"]
    rt = json.loads((REPORTS / "m21_1_runtime_resources.json").read_text(encoding="utf-8"))
    assert rt["report_hashes_sha256"] == run["report_hashes"]
    assert rt["fresh_folds_completed"] == 15 and rt["cached_folds_reused"] == 0
    assert rt["cpu_only"] is True and rt["gpu_or_cuda_used"] is False
    assert rt["torch_or_tensorflow_used"] is False and rt["new_dependencies_installed"] is False
    assert rt["environment"]["kaggle_install_dependencies"] == []
    assert rt["scope"]["confirmation_partition_accessed"] is False
    assert rt["scope"]["hidden_test_accessed"] is False and rt["scope"]["full_1146_refit"] is False
    assert rt["scope"]["notebook_generated"] is False and rt["scope"]["submission_created"] is False
    assert rt["budget_seconds"] == 3600
    assert rt["peak_rss_kib"] < 10 * 1024 * 1024
    assert rt["timing_seconds"]["total_campaign_session_seconds"] > 0
    assert rt["first_complete_outer_fold_probe"]["fold_key"] == [2027, 0]


def test_18_row_candidate_comparison_and_decision_rules() -> None:
    with (REPORTS / "m21_1_candidate_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 18
    ids = [r["candidate_id"] for r in rows]
    assert ids == list(RANKER_IDS) + list(ENSEMBLE_IDS)
    assert len(set(ids)) == 18
    assert sum(1 for r in rows if r["panel_type"] == "ranker") == 9
    assert sum(1 for r in rows if r["panel_type"] == "ensemble") == 9
    by_id = {r["candidate_id"]: r for r in rows}
    assert by_id["R00_ORIGINAL"]["role"] == "reference"
    assert by_id["R01_CATEGORICAL_FULL"]["role"] == "historical_reproduction"
    assert by_id["E00"]["role"] == "reference_unchanged_K03"
    assert by_id["E01"]["role"] == "historical_reproduction"
    for rid in ("R04_RANK_COMPRESSED_EQUIVALENT", "R05_GENERALIZED_RIDGE_EQUIVALENT"):
        assert by_id[rid]["role"] == "equivalence_control"
    for eid in ("E04", "E05"):
        assert by_id[eid]["role"] == "equivalence_control"
    ran = json.loads((REPORTS / "m21_1_ranker_cv_results.json").read_text(encoding="utf-8"))
    ens = json.loads((REPORTS / "m21_1_ensemble_cv_results.json").read_text(encoding="utf-8"))
    for rid in RANKER_IDS:
        assert len(ran["candidates"][rid]["raw_standalone_primary"]["fold_scores"]) == 15
        assert len(ran["candidates"][rid]["normalized_standalone_primary"]["fold_scores"]) == 15
    for eid in ENSEMBLE_IDS:
        assert len(ens["candidates"][eid]["fold_scores"]) == 15
    dec = json.loads((REPORTS / "m21_1_decision_assessment.json").read_text(encoding="utf-8"))
    assert dec["principal_status"] == "M21_1_REGULARIZATION_MECHANISM_PROMISING"
    assert dec["execution_completeness"]["status"] == "COMPLETE"
    assert dec["qualifying_regularization_mechanisms"] == ["R03_DUPLICATION_ONLY", "R07_PROJECTED_GEOMETRY_ONLY", "R08_CLINICAL_BLOCK_RIDGE"]
    assert dec["mechanisms"]["R02_EXACT_DEDUPLICATED"]["qualifies"] is False
    assert dec["mechanisms"]["R06_RESIDUAL_CATEGORICAL"]["qualifies"] is False
    for rid in ("R03_DUPLICATION_ONLY", "R07_PROJECTED_GEOMETRY_ONLY", "R08_CLINICAL_BLOCK_RIDGE"):
        assert dec["mechanisms"][rid]["qualifies"] is True
        assert all(dec["mechanisms"][rid]["checks"].values())
    for eid in ("E02", "E03", "E06", "E07", "E08"):
        assert dec["ensembles"][eid]["ensemble_research_route_pass"] is False
        assert dec["ensembles"][eid]["route_a_pass"] is False
        assert dec["ensembles"][eid]["route_b_pass"] is False
    # Independently re-check qualification thresholds from canonical JSON.
    mq = json.loads(CONFIG.read_text(encoding="utf-8"))["decision_rules"]["mechanism_qualification"]
    rob = json.loads((REPORTS / "m21_1_robustness_results.json").read_text(encoding="utf-8"))
    for rid in ("R02_EXACT_DEDUPLICATED", "R03_DUPLICATION_ONLY", "R06_RESIDUAL_CATEGORICAL", "R07_PROJECTED_GEOMETRY_ONLY", "R08_CLINICAL_BLOCK_RIDGE"):
        d = dec["mechanisms"][rid]
        delta = ran["candidates"][rid]["paired_delta_raw_vs_primary_comparator"]
        g = rob["by_model"][rid]["groups"]
        exp = (
            delta["observed_primary_delta"] >= mq["clean_raw_delta_min"] - 1e-12
            and delta["nonnegative_fold_count"] >= mq["minimum_nonnegative_folds"]
            and delta["positive_repeat_delta_count"] >= mq["minimum_positive_repeat_deltas"]
            and g["frozen_robustness_13"]["worst_score_delta"] >= mq["worst_frozen_score_delta_min"] - 1e-12
            and g["frozen_robustness_13"]["mean_matched_scenario_delta"] >= mq["mean_frozen_score_delta_min"] - 1e-12
            and g["schedule_7"]["mean_matched_scenario_delta"] >= mq["mean_schedule_score_delta_min"] - 1e-12
        )
        assert d["qualifies"] is exp
    assert by_id["R03_DUPLICATION_ONLY"]["mechanism_qualifies"] == "True"
    assert by_id["R07_PROJECTED_GEOMETRY_ONLY"]["mechanism_qualifies"] == "True"
    assert by_id["R08_CLINICAL_BLOCK_RIDGE"]["mechanism_qualifies"] == "True"
    assert by_id["R02_EXACT_DEDUPLICATED"]["mechanism_qualifies"] == "False"
    assert by_id["R06_RESIDUAL_CATEGORICAL"]["mechanism_qualifies"] == "False"


def test_mechanism_ab_margin_bootstrap_and_robustness_consistency() -> None:
    mech = json.loads((REPORTS / "m21_1_mechanism_comparisons.json").read_text(encoding="utf-8"))
    assert len(mech["mandatory_standalone_comparisons"]) == 13
    assert len(mech["mandatory_ensemble_comparisons"]) == 11
    for key in (
        "R03_DUPLICATION_ONLY__minus__R00_ORIGINAL",
        "R07_PROJECTED_GEOMETRY_ONLY__minus__R00_ORIGINAL",
        "R08_CLINICAL_BLOCK_RIDGE__minus__R00_ORIGINAL",
        "E08__minus__E00",
    ):
        assert key in mech["mandatory_standalone_comparisons"] or key in mech["mandatory_ensemble_comparisons"]
    for q in ("Q1_exact_deduplication", "Q2_duplication_only", "Q3_residual_categorical_information", "Q4_projected_geometry", "Q5_clinical_block_ridge", "Q6_complementarity_with_AB", "Q7_ecdf_normalization", "Q8_coefficient_redistribution_stability"):
        assert q in mech["questions"] and mech["questions"][q]["assessment"]
    ab = json.loads((REPORTS / "m21_1_ab_complementarity.json").read_text(encoding="utf-8"))
    assert len(ab["rankers"]) == 9
    assert ab["total_pair_instances_15fold"] == 183536
    for rid in RANKER_IDS:
        rec = ab["rankers"][rid]
        assert rec["raw_standalone_primary_c_index"] == pytest.approx(
            json.loads((REPORTS / "m21_1_ranker_cv_results.json").read_text(encoding="utf-8"))["candidates"][rid]["raw_standalone_primary"]["primary_c_index"], abs=1e-12
        )
        assert rec["ensemble_primary_c_index"] == pytest.approx(
            json.loads((REPORTS / "m21_1_ensemble_cv_results.json").read_text(encoding="utf-8"))["candidates"][rec["corresponding_ensemble_id"]]["primary_c_index"], abs=1e-12
        )
        assert set(rec["strata"]) == {
            "all", "event_event", "event_censor", "within_initial_stage_iv",
            "within_initial_stage_below_iv", "cross_initial_stage_supported",
            "short_observed_gap_le_365", "long_observed_gap_gt_365",
        }
        assert rec["strata"]["all"]["pair_count"] == 183536
        assert rec["strata"]["event_event"]["pair_count"] + rec["strata"]["event_censor"]["pair_count"] == 183536
    margins = json.loads((REPORTS / "m21_1_ab_margin_decomposition.json").read_text(encoding="utf-8"))
    assert len(margins["by_ranker"]) == 9
    for rid in RANKER_IDS:
        mrec = margins["by_ranker"][rid]
        assert mrec["total_pair_instances"] == 183536
        assert mrec["bin_pair_support_sum"] == 183536
        assert [b["bin_label"] for b in mrec["bins"]] == ["[0,0.025)", "[0.025,0.05)", "[0.05,0.10)", "[0.10,0.20)", "[0.20,1.00]"]
    paired = json.loads((REPORTS / "m21_1_paired_comparisons.json").read_text(encoding="utf-8"))
    assert paired["valid_replicates"] == 2000 and paired["skipped_degenerate_replicates"] == 0
    assert paired["bootstrap_replicates"] == 2000 and paired["seed"] == 3201
    prim_sci = [c for c in paired["comparisons"] if c["is_primary_scientific_contrast"]]
    prim_dep = [c for c in paired["comparisons"] if c["is_primary_deployment_contrast"]]
    assert {(c["candidate"], c["champion"]) for c in prim_sci} == {
        ("R03_DUPLICATION_ONLY", "R00_ORIGINAL"),
        ("R06_RESIDUAL_CATEGORICAL", "R00_ORIGINAL"),
        ("R07_PROJECTED_GEOMETRY_ONLY", "R00_ORIGINAL"),
    }
    assert [(c["candidate"], c["champion"]) for c in prim_dep] == [("E08", "E00")]
    for c in paired["comparisons"]:
        assert c["valid_replicates"] == 2000
        assert c["bootstrap_delta_ci_95_low"] <= c["bootstrap_delta_mean"] <= c["bootstrap_delta_ci_95_high"]
        assert 0.0 <= c["bootstrap_probability_delta_gt_zero"] <= 1.0
    # Primary observed deltas match canonical CV results.
    for c in prim_sci:
        rid = c["candidate"]
        expected = json.loads((REPORTS / "m21_1_ranker_cv_results.json").read_text(encoding="utf-8"))["candidates"][rid]["paired_delta_raw_vs_primary_comparator"]["observed_primary_delta"]
        assert c["observed_primary_delta"] == pytest.approx(expected, abs=1e-12)
    for c in prim_dep:
        expected = json.loads((REPORTS / "m21_1_ensemble_cv_results.json").read_text(encoding="utf-8"))["candidates"]["E08"]["paired_delta_vs_primary_comparator"]["observed_primary_delta"]
        assert c["observed_primary_delta"] == pytest.approx(expected, abs=1e-12)
    rob = json.loads((REPORTS / "m21_1_robustness_results.json").read_text(encoding="utf-8"))
    assert len(rob["by_model"]) == 18
    expected_inv = {"S01", "S04", "M12C_S_TOX_DETAIL_UNAVAILABLE", "M12C_S_TOXICITY_ABSENT", "M12C_S_MH_DETAIL_ABSENT", "M12C_S_CM_DETAIL_ABSENT"}
    for mid in ("R00_ORIGINAL", "R01_CATEGORICAL_FULL", "E00", "E01"):
        assert set(rob["by_model"][mid]["representation_invariant_scenarios_exact_prediction_equality_to_clean"]) == expected_inv
    assert all(rob["m20_m21_invariant_classification_verification"][m]["match"] is True for m in ("R00_ORIGINAL", "R01_CATEGORICAL_FULL", "E00", "E01"))
    for mid in ALL_MODEL_IDS:
        assert set(rob["by_model"][mid]["scenario_primaries"]) == set(rob["scope"]["groups"]["all_30"])
    assert set(rob["m21_representation_stress_reference_k03"]["scenarios"]) == {
        "M21_S_RECEPTOR_UNKNOWN", "M21_S_METASTATIC_UNKNOWN", "M21_S_THERAPY_UNKNOWN", "M21_S_STAGE_HISTORY_UNKNOWN"
    }
    sched = json.loads((REPORTS / "m21_1_schedule_results.json").read_text(encoding="utf-8"))
    assert len(sched["by_model"]) == 18
    for mid in ALL_MODEL_IDS:
        assert len(sched["by_model"][mid]["scenarios"]) == 7


def test_effective_regularization_coefficient_stability_and_projection_reports() -> None:
    eff = json.loads((REPORTS / "m21_1_effective_regularization.json").read_text(encoding="utf-8"))
    assert len(eff["by_ranker"]) == 9
    r01 = eff["by_ranker"]["R01_CATEGORICAL_FULL"]["summary"]
    assert r01["duplicate_group_effective_lambda_histogram"]
    assert r01["duplicate_group_empirical_min_norm_max_deviation"]["max"] <= 1e-12
    r03 = eff["by_ranker"]["R03_DUPLICATION_ONLY"]["summary"]
    assert r03["copies_appended"]["min"] == 30 and r03["copies_appended"]["max"] == 31
    r08 = eff["by_ranker"]["R08_CLINICAL_BLOCK_RIDGE"]["summary"]
    assert r08["lambda_values"] == [0.5, 1.0]
    assert r08["clinical_column_count"]["min"] in (26, 27)
    assert eff["by_ranker"]["R08_CLINICAL_BLOCK_RIDGE"]["per_fold"]["2027:0"]["penalty_info"]["no_penalty_optimization"] is True
    assert "age_group" in r08["clinical_columns_by_fold"]["2027:0"]
    assert "age_group_x_metastatic" not in r08["clinical_columns_by_fold"]["2027:0"]
    r07 = eff["by_ranker"]["R07_PROJECTED_GEOMETRY_ONLY"]["summary"]
    assert r07["equivalent_penalty_min_eigenvalue"]["min"] > 0.0
    assert r07["equivalent_penalty_max_eigenvalue"]["max"] <= 1.0 + 1e-12
    reg = json.loads((REPORTS / "m21_1_mathematical_verification.json").read_text(encoding="utf-8"))
    assert reg["synthetic_verification"]["checks"]["r08_fixed_group_diagonal_penalty_fit_and_positive_definite"]["passed"] is True
    coef = json.loads((REPORTS / "m21_1_coefficient_stability.json").read_text(encoding="utf-8"))
    assert len(coef["rankers"]) == 9
    for rid in RANKER_IDS:
        rec = coef["rankers"][rid]
        assert rec["fold_to_fold_signed_class_merged_direction_cosine_common_features"]["mean"] is not None
        assert -1.0 <= rec["fold_to_fold_signed_class_merged_direction_cosine_common_features"]["min"] <= 1.0
        assert rec["raw_parameter_coef_l2_norm"]["mean"] > 0
        assert rec["equivalent_original_space_beta_l2_norm"]["mean"] > 0
    # Tie-excess diagnostic must be well-behaved after fix (not inverted).
    for mid in ALL_MODEL_IDS:
        rec = coef["models_validation_score_distribution"][mid]
        if rec["tie_excess_normalized_minus_raw_fraction"]["mean"] is not None:
            assert -0.01 <= rec["tie_excess_normalized_minus_raw_fraction"]["mean"] <= 1.0
    proj = json.loads((REPORTS / "m21_1_projection_diagnostics.json").read_text(encoding="utf-8"))
    assert proj["summary"]["rank_stats"]["rank_increment"]["mean"] > 13.0
    assert 0.80 <= proj["summary"]["rank_stats"]["parallel_energy_fraction"]["mean"] <= 0.85
    assert 0.15 <= proj["summary"]["rank_stats"]["residual_energy_fraction"]["mean"] <= 0.20
    assert proj["summary"]["rank_stats"]["orthogonality_XT_Zresidual_max_abs"]["max"] <= 1e-8
    # Duplicate classes report historical counter vs unordered pairs counting conventions.
    dup = json.loads((REPORTS / "m21_1_duplicate_equivalence_classes.json").read_text(encoding="utf-8"))
    assert "historical_m21_exact_duplicate_column_pairs" in dup["counting_conventions"]
    assert "unordered_duplicate_pairs" in dup["counting_conventions"]
    assert len(dup["by_fold"]) == 15


def test_no_patient_identifiers_in_committed_m21_1_artifacts_and_markdown() -> None:
    ids = set(pd.read_csv(ROOT / "data/train.csv", usecols=["USUBJID"], dtype=str)["USUBJID"].tolist())
    paths = list(REPORTS.glob("m21_1*")) + list(REPORTS.glob("M21_1*")) + [CONFIG]
    hits = []
    for p in paths:
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for token in set(re.findall(r"[0-9a-f]{16}", text)):
            if token in ids:
                hits.append((p.name, "patient_id_token"))
    assert hits == []
    md = (REPORTS / "M21_1_effective_regularization_decomposition.md").read_text(encoding="utf-8")
    assert "M21_1_REGULARIZATION_MECHANISM_PROMISING" in md
    assert "R03_DUPLICATION_ONLY" in md and "R07_PROJECTED_GEOMETRY_ONLY" in md and "R08_CLINICAL_BLOCK_RIDGE" in md
    assert "Q1 Exact deduplication" in md and "Q8 Coefficient redistribution/stability" in md
    assert "18-row clean validation comparison" in md
    assert "no automatic" in md.lower() or "No status authorizes automatic" in md
