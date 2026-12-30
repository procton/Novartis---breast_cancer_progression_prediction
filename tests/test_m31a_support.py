from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from novartis_pfs.m31a.config import (
    EXPECTED_NOTEBOOKS,
    M31A_CONFIG_FILE_SHA256,
    M31A_STATUS,
    M31AConfigError,
    load_m31a_config,
)
from novartis_pfs.m31a.curated import BRANCH_COLUMNS, BRANCHES
from novartis_pfs.m31a.curated_arch import ARCHITECTURES, M31B_PROTOCOL, RUBRIC_SCORES, compute_rubric_rankings
from novartis_pfs.m31a.curated_coverage import COVERAGE_CLASSES, COVERAGE_ROWS
from novartis_pfs.m31a.curated_features import FEATURE_COLUMNS, FEATURE_ROWS
from novartis_pfs.m31a.curated_restrictions import RESTRICTION_COLUMNS, RESTRICTIONS
from novartis_pfs.m31a.notebook_audit import build_notebook_inventory
from novartis_pfs.m31a.study_math import run_synthetic_study_math_diagnostics


def test_config_loader_and_static_curated_schema():
    cfg, sha = load_m31a_config()
    assert sha == M31A_CONFIG_FILE_SHA256
    assert cfg["status_token"] == M31A_STATUS
    assert cfg["scope"]["real_patient_training_authorized"] is False
    assert cfg["scope"]["notebook_execution_authorized"] is False
    assert cfg["scope"]["cpu_only"] is True
    mutated = copy.deepcopy(cfg)
    mutated["scope"]["cpu_only"] = False
    from novartis_pfs.m31a.config import canonical_json
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mutated.json"
        p.write_text(canonical_json(mutated), encoding="utf-8")
        with pytest.raises(M31AConfigError):
            load_m31a_config(p)
    # Curated structured data schema completeness.
    for row in BRANCHES:
        assert set(BRANCH_COLUMNS) <= set(row)
        assert row["branch_id"] and row["notebook"] and row["branch_name"]
    for row in FEATURE_ROWS:
        assert set(FEATURE_COLUMNS) <= set(row)
        assert row["canonical_feature"]
    for row in RESTRICTIONS:
        assert set(RESTRICTION_COLUMNS) <= set(row)
        assert row["classification_R1_to_R7"] in {"R1", "R2", "R3", "R4", "R5", "R6", "R7"}
    allowed = set(COVERAGE_CLASSES)
    for row in COVERAGE_ROWS:
        assert row["coverage_classification"] in allowed
    for a in ("A", "B", "C"):
        for field in (
            "scientific_hypothesis", "exact_feature_blocks", "exact_model_families",
            "target_definitions", "preprocessing", "censoring_treatment", "normalization",
            "aggregation", "study_behavior", "matched_controls", "validation_design",
            "falsification_criteria", "why_it_could_outperform_k06", "why_it_could_fail",
        ):
            assert ARCHITECTURES[a][field]
    assert M31B_PROTOCOL["status"] == "PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED"
    assert M31B_PROTOCOL["authorization"]["requires_architect_review"] is True
    assert M31B_PROTOCOL["authorization"]["requires_owner_authorization"] is True


def test_notebook_inventory_hashes_static_checks_and_missing_source():
    inv = build_notebook_inventory(ROOT)
    assert inv["available_notebook_count"] == 3
    assert inv["missing_expected_notebook"]["availability"] == "MISSING_LOCALLY"
    assert inv["missing_expected_notebook"]["expected_filename"].endswith("lb-0-71.ipynb")
    assert set(EXPECTED_NOTEBOOKS) == {e["relative_path"] for e in inv["notebooks"]}
    by = {e["relative_path"]: e for e in inv["notebooks"]}
    for rel, e in by.items():
        assert e["sha256"] == EXPECTED_NOTEBOOKS[rel]
        assert e["sha256_matches_expected"] is True
        assert e["executed_or_imported_by_project"] is False
        assert e["third_party_source_committed"] is False
        assert e["cell_counts"]["total"] == e["cell_counts"]["code"] + e["cell_counts"]["markdown"]
    lb = by["other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb"]
    assert lb["static_behavior_checks"]["uses_tabpfn_regressor"] is True
    assert lb["static_behavior_checks"]["uses_survivalpfn"] is True
    assert lb["static_behavior_checks"]["runtime_pip_install"] is True
    assert lb["static_behavior_checks"]["test_row_fit_student_defined"] is True
    assert "h081_student" in lb["active_execution_path"]["dead_or_unreachable_symbols"]
    assert "prior_records" in lb["active_execution_path"]["dead_or_unreachable_symbols"]
    r73 = by["other/23-recipe73.ipynb"]
    assert r73["static_ast_summary"]["embedded_python_modules_or_blocks"] == 1
    assert "public_recipe73.answer" in r73["active_execution_path"]["entrypoint"]


def test_study_specific_math_synthetic_diagnostics_invariants():
    d = run_synthetic_study_math_diagnostics()
    assert d["synthetic_only_not_real_patient_training"] is True
    inv = d["metric_invariance_to_within_study_monotone_transform"]
    for name, v in inv.items():
        if name == "risk_sign_reversal_negative_control":
            continue
        assert v["max_abs_diff"] <= 1e-12, name
        assert v["strictly_monotone_preserves_within_study_ranking"] is True
    assert inv["risk_sign_reversal_negative_control"]["delta_vs_identity_a"] < 0
    sep = d["separate_vs_pooled_models_synthetic"]
    assert sep["separate_holdout_mean_c"] > sep["pooled_holdout_mean_c"]
    assert sep["local_project_training_data_available_for_trial_outcomes"] is False
    br = d["batch_rank_vs_post_ensemble_monotone"]
    assert br["post_ensemble_monotone_transform_preserves_subset_pair_order"] is True
    assert br["full_batch_pre_ensemble_pair_order_flips_on_subset"] >= 0
    qb = d["query_batch_preprocessing_dependence"]
    assert qb["max_abs_change_in_existing_query_features_after_adding_other_batch_rows"] > 0.1
    ops = {x["operation"].split("_")[0]: x for x in d["operations_comparison"]}
    assert set(ops) == {"A", "B", "C", "D", "E"}


def test_rubric_arithmetic_baseline_and_sensitivity():
    r = compute_rubric_rankings()
    assert r["baseline_rank_order"] == ["B", "C", "A"]
    assert r["baseline"]["B"]["weighted_score_1_to_5"] == pytest.approx(4.05)
    assert r["baseline"]["C"]["weighted_score_1_to_5"] == pytest.approx(3.90)
    assert r["baseline"]["A"]["weighted_score_1_to_5"] == pytest.approx(3.10)
    assert r["sensitivity"]["compliance_risk_weight_x2"]["rank_order"] == ["C", "B", "A"]
    # Arithmetic identity for all scenarios.
    for s in r["sensitivity"].values():
        w = s["normalized_weights"]
        assert abs(sum(w.values()) - 1.0) <= 1e-12
        for a in ("A", "B", "C"):
            expected = sum(w[k] * RUBRIC_SCORES[a][k] for k in w)
            assert s["weighted_scores_1_to_5"][a] == pytest.approx(expected)
