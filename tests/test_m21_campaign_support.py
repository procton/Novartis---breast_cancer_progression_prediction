from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import pytest

from novartis_pfs.m21.config import M21ConfigError, load_m21_config, RANKER_ORDER, ENSEMBLE_ORDER, TREE_CONTROL_IDS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_locked_m21_config_and_tamper_rejection(tmp_path: Path) -> None:
    config, sha = load_m21_config(ROOT / "configs/m21_anonymous_phenotype_learning.json")
    assert sha == "3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a"
    assert config["starting_checkpoint"] == "2198ddbe40d217a60e6f8c733f0975b2f16d672c"
    assert config["scope_and_constraints"]["cpu_only"] is True
    assert config["scope_and_constraints"]["no_gpu_or_cuda"] is True
    assert config["scope_and_constraints"]["no_torch_or_tensorflow"] is True
    assert config["scope_and_constraints"]["kaggle_install_dependencies_empty"] is True
    assert len(config["panel"]["ranker_ids"]) == 11
    assert len(config["panel"]["ensemble_ids"]) == 12
    assert config["panel"]["total_evaluation_rows"] == 25
    bad = copy.deepcopy(config)
    bad["decision_rules"]["mechanism_qualification"]["clean_primary_delta_min"] = 0.0001
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(M21ConfigError):
        load_m21_config(p)
    bad2 = copy.deepcopy(config)
    bad2["representation_specifications"]["nmf"]["factors"] = 8
    p2 = tmp_path / "bad2.json"
    p2.write_text(json.dumps(bad2), encoding="utf-8")
    with pytest.raises(M21ConfigError):
        load_m21_config(p2)


def test_categorical_information_audit_and_feature_manifest() -> None:
    audit = json.loads((REPORTS / "m21_categorical_information_audit.json").read_text(encoding="utf-8"))
    assert audit["field_count"] == 19
    groups = audit["joint_patterns"]["groups"]
    assert groups["R"]["distinct_all_raw_patterns"] == 15
    assert groups["R"]["distinct_complete_patterns"] == 7
    assert groups["R"]["distinct_incomplete_patterns"] == 8
    assert groups["M"]["distinct_all_raw_patterns"] == 37
    assert groups["T"]["distinct_all_raw_patterns"] == 9
    for g in ("R", "M", "T", "S"):
        assert "rare_pattern_count" in groups[g]
        assert "complete_pattern_entropy_nats" in groups[g]
        assert "frequency_bins" in groups[g]
    assert audit["pairwise_associations"]["pair_count"] == 19 * 18 // 2
    assert "fold_local_support_audit" in audit
    assert audit["fold_local_support_audit"]["field_unseen_rate_summary"]["age_group"]["mean"] == 0.0
    manifest = json.loads((REPORTS / "m21_feature_manifest.json").read_text(encoding="utf-8"))
    assert manifest["field_count"] == 19
    features = {f["representation_input_field"]: f for f in manifest["features"]}
    assert "age_group" in features and "ecog_baseline" in features
    assert all(f["masked_code_identity_inference_permitted"] is False for f in features.values())
    assert features["histologic_grade"]["documented_unknown_values"] == ["99"]
    assert features["histologic_grade"]["cardinality_development_all_values"] is not None
    assert features["histologic_grade"]["training_fold_support"] is not None
    # No STUDYTYPE/outcomes/post-Day-99 source columns.
    src = {tuple(s["source_columns"]) for s in manifest["features"]}
    for bad in ("STUDYTYPE", "USUBJID", "PROGRESS", "PROGRESSDAY"):
        assert all(bad not in cols for cols in src)


def test_reference_reconstruction_and_protected_evidence() -> None:
    ref = json.loads((REPORTS / "m21_reference_reconstruction.json").read_text(encoding="utf-8"))
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert ref["reconstructed"]["clean_primary"] == pytest.approx(0.6499275292421289, abs=1e-12)
    assert ref["component_c_raw_standalone_reference"]["raw_primary"] == pytest.approx(0.6298508369705311, abs=1e-12)
    assert ref["component_c_raw_standalone_reference"]["normalized_primary"] == pytest.approx(0.6299027104698656, abs=1e-12)
    assert ref["training_reference_ecdf_verification"]["max_abs_reconstruction_diff_vs_accepted_normalized"] == 0.0
    assert ref["training_reference_ecdf_verification"]["all_sizes_equal_outer_training_fold_sizes"] is True
    prot = json.loads((REPORTS / "m21_protected_evidence_audit.json").read_text(encoding="utf-8"))
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["m19_protected_tracked_files_verified"] == 760
    assert prot["raw_csv_files_verified"] == 19
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["private_artifact_contents_parsed"] is False
    assert prot["m20_scientific_files_verified"] >= 40
    assert prot["explicit_k03_k04_runtime_hashes_verified"] == 7
    assert prot["repository_root_submission_csv_absent"] is True


def test_complete_25_row_panel_and_decision_consistency() -> None:
    with (REPORTS / "m21_candidate_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 25
    assert len({r["candidate_id"] for r in rows}) == 25
    ids = [r["candidate_id"] for r in rows]
    assert set(ids) == set(RANKER_ORDER) | set(ENSEMBLE_ORDER) | set(TREE_CONTROL_IDS)
    assert sum(1 for r in rows if r["panel_type"] == "ranker") == 11
    assert sum(1 for r in rows if r["panel_type"] == "ensemble") == 12
    assert sum(1 for r in rows if r["panel_type"] == "tree_control") == 2
    ran = json.loads((REPORTS / "m21_ranker_cv_results.json").read_text(encoding="utf-8"))
    ens = json.loads((REPORTS / "m21_ensemble_cv_results.json").read_text(encoding="utf-8"))
    for cid in RANKER_ORDER:
        assert len(ran["candidates"][cid]["raw_standalone_primary"]["fold_scores"]) == 15
        assert len(ran["candidates"][cid]["normalized_standalone_primary"]["fold_scores"]) == 15
    for eid in ENSEMBLE_ORDER:
        assert len(ens["candidates"][eid]["fold_scores"]) == 15
    dec = json.loads((REPORTS / "m21_decision_assessment.json").read_text(encoding="utf-8"))
    assert dec["principal_status"] == "M21_NEGATIVE_SCREENING_RESULT"
    assert dec["any_mechanism_promising"] is False
    assert dec["any_ensemble_route_passed"] is False
    assert dec["targeted_h2_passed"] is False
    assert dec["automatic_deployment_authorized"] is False
    for cid, rec in dec["mechanisms"].items():
        assert rec["mechanism_promising"] is all(rec["checks"].values())
    for eid, rec in dec["ensembles"].items():
        assert rec["route_a_pass"] is all(rec["route_a_checks"].values())
        assert rec["route_b_pass"] is all(rec["route_b_checks"].values())
        assert rec["ensemble_research_route_pass"] is (rec["route_a_pass"] or rec["route_b_pass"])
    # H2 assessment numbers match targeted pair JSON.
    targeted = json.loads((REPORTS / "m21_targeted_pair_results.json").read_text(encoding="utf-8"))
    c04 = targeted["comparison_diagnostics"]["C04_JOINT_REPLACE__minus__C00_CTRL_ORIGINAL"]["within_initial_stage_supported"]
    assert dec["targeted_h2_assessment"]["within_initial_stage_supported_aggregate_delta"] == pytest.approx(c04["absolute_concordance_delta"], abs=1e-12)
    assert targeted["total_pair_instances_15fold"] == 183536
    # Bootstrap primary comparisons valid and explicitly identified.
    paired = json.loads((REPORTS / "m21_paired_comparisons.json").read_text(encoding="utf-8"))
    assert paired["valid_replicates"] == 2000 and paired["skipped_degenerate_replicates"] == 0
    flags = [c for c in paired["comparisons"] if c["is_primary_scientific_comparison"] or c["is_primary_deployment_comparison"]]
    assert {f"{c['candidate']}__{c['champion']}" for c in flags} == {
        "C04_JOINT_REPLACE__C00_CTRL_ORIGINAL", "ENS_04__ENS_00",
    }
    for c in paired["comparisons"]:
        assert c["bootstrap_delta_ci_95_low"] <= c["bootstrap_delta_ci_95_high"]
        assert 0.0 <= c["bootstrap_probability_delta_gt_zero"] <= 1.0
        assert c["valid_replicates"] == 2000
