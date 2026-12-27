from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.m21_1.config import (
    ALL_MODEL_IDS,
    ENSEMBLE_IDS,
    M21_1ConfigError,
    RANKER_IDS,
    load_m21_1_config,
)
from novartis_pfs.m21_1.protected import verify_protected_evidence
from novartis_pfs.m21_1.store import M21_1CheckpointError, M21_1Store, compute_implementation_fingerprint, load_json

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_locked_config_and_tamper_rejection(tmp_path: Path) -> None:
    cfg, sha = load_m21_1_config(ROOT / "configs/m21_1_regularization_decomposition.json")
    assert sha == "e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259"
    assert cfg["starting_checkpoint"] == "114652cddaf28df54a8d5b2046d36a03562301e8"
    assert len(cfg["panel"]["ranker_ids"]) == 9
    assert len(cfg["panel"]["ensemble_ids"]) == 9
    assert cfg["panel"]["total_evaluation_rows"] == 18
    assert cfg["scope_and_constraints"]["cpu_only"] is True
    assert cfg["scope_and_constraints"]["no_hyperparameter_or_regularization_sweep"] is True
    assert cfg["scope_and_constraints"]["no_m21_learned_representation_retraining"] is True
    assert cfg["r08_group_penalty"]["lambda_clinical"] == 0.5
    assert cfg["r08_group_penalty"]["lambda_other"] == 1.0
    assert cfg["scope_and_constraints"]["kaggle_install_dependencies_empty"] is True
    for mutate in (
        lambda c: c["decision_rules"]["mechanism_qualification"].__setitem__("clean_raw_delta_min", 0.001),
        lambda c: c["r08_group_penalty"].__setitem__("lambda_clinical", 0.4),
        lambda c: c["panel"].__setitem__("total_evaluation_rows", 19),
        lambda c: c["numerical_tolerances"].__setitem__("signed_equivalence_abs_tol", 1e-8),
    ):
        bad = copy.deepcopy(cfg)
        mutate(bad)
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(M21_1ConfigError):
            load_m21_1_config(p)


def test_protected_evidence_recomputed_and_core_checks() -> None:
    cfg, sha = load_m21_1_config(ROOT / "configs/m21_1_regularization_decomposition.json")
    prot = verify_protected_evidence(ROOT, cfg, config_sha256=sha)
    committed = json.loads((REPORTS / "m21_1_protected_evidence_audit.json").read_text(encoding="utf-8"))
    assert prot == committed
    assert prot["status"] == "PASS" and prot["all_checks_passed"] is True
    assert prot["m21_config_sha256"] == "3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a"
    assert prot["m21_experimental_files_verified"] == 55
    assert prot["raw_csv_files_verified"] == 19
    assert prot["private_m9_4b_artifacts_verified_hash_only"] == 4
    assert prot["private_artifact_contents_parsed"] is False
    assert prot["explicit_k03_k04_runtime_hashes_verified"] == 7
    assert prot["repository_root_submission_csv_absent"] is True
    assert prot["third_party_notebook_modified"] is False
    assert not (ROOT / "submission.csv").exists()


def test_reference_math_and_matrix_reports_consistency() -> None:
    ref = json.loads((REPORTS / "m21_1_reference_reconstruction.json").read_text(encoding="utf-8"))
    assert ref["status"] == "PASS" and ref["all_checks_passed"] is True
    assert ref["reconstructed"]["m21_c00_raw"]["primary_c_index"] == pytest.approx(0.6298508369705311, abs=1e-12)
    assert ref["reconstructed"]["m21_c01_raw"]["primary_c_index"] == pytest.approx(0.6360532698839201, abs=1e-12)
    assert ref["reconstructed"]["m21_ens00"]["primary_c_index"] == pytest.approx(0.6499275292421289, abs=1e-12)
    assert all(v["all_folds_within_tolerance"] is True for v in ref["fold_reference_parity_summary"].values())
    math = json.loads((REPORTS / "m21_1_mathematical_verification.json").read_text(encoding="utf-8"))
    assert math["status"] == "PASS" and math["all_checks_passed"] is True
    assert math["synthetic_check_count"] == 33
    for comp in ("R01_vs_R04", "R01_vs_R05", "R03_vs_direct_multiplicity_ridge", "R07_vs_direct_generalized_X"):
        rec = math["real_fold_equivalence_summary"][comp]
        assert rec["all_folds_equivalence_checks_pass"] is True
        assert rec["all_31_scenarios_raw_prediction_max_abs_diff"]["max"] <= 1e-5
        assert rec["objective_absolute_difference"]["max"] <= 1e-8
        assert rec["all_31_scenarios_normalized_ecdf_prediction_max_abs_diff"]["max"] == 0.0
        assert rec["validation_c_index_raw_abs_difference"]["max"] == 0.0
    mat = json.loads((REPORTS / "m21_1_matrix_redundancy_audit.json").read_text(encoding="utf-8"))
    s = mat["summary"]
    assert s["feature_count"]["Z"]["min"] == s["feature_count"]["Z"]["max"] == 59
    assert s["numerical_rank"]["Z"]["min"] == s["numerical_rank"]["Z"]["max"] == 40
    assert s["duplicate_redundancy"]["X"]["signed_redundant_columns"]["max"] == 0
    assert s["duplicate_redundancy"]["Z"]["signed_redundant_columns"]["min"] == 10
    assert s["duplicate_redundancy"]["W"]["byte_historical_counter"]["min"] in (20, 21)
    assert s["duplicate_redundancy"]["W"]["signed_redundant_columns"]["min"] >= 30
    assert s["duplicate_redundancy"]["W"]["signed_unordered_pairs"]["min"] >= 40
    assert s["near_duplicate_correlation"]["X"]["pair_counts_ge_threshold"]["0.999"]["max"] == 0
    assert s["near_duplicate_correlation"]["Z"]["pair_counts_ge_threshold"]["0.999"]["min"] == 10
    # Rank increment and projection consistency per fold.
    dup = json.loads((REPORTS / "m21_1_duplicate_equivalence_classes.json").read_text(encoding="utf-8"))
    proj = json.loads((REPORTS / "m21_1_projection_diagnostics.json").read_text(encoding="utf-8"))
    assert len(mat["by_fold"]) == len(dup["by_fold"]) == len(proj["by_fold"]) == 15
    for fk, rec in proj["by_fold"].items():
        assert rec["rank_x"] + rec["rank_increment_rank_w_minus_rank_x"] == rec["rank_w"]
        assert rec["rank_x"] + rec["rank_z_residual"] == rec["rank_w"]
        assert rec["orthogonality_XT_Zresidual_max_abs"] <= 1e-8
        assert rec["decomposition_reconstruction_max_abs_error"] <= 1e-10
    clean = mat["summary"]["query_relationship_validity_by_scenario"]["clean"]
    assert clean["folds_with_any_violation"] == 0
    violated = mat["validation_relationship_summary"]["scenarios_with_any_relation_violation_across_folds"]
    assert set(violated) == {"M21_S_METASTATIC_UNKNOWN", "M21_S_THERAPY_UNKNOWN"}


def test_checkpoint_store_atomic_checksum_and_stale_rejection(tmp_path: Path) -> None:
    cfg, sha = load_m21_1_config(ROOT / "configs/m21_1_regularization_decomposition.json")
    fp = "testfingerprint0000000000000000000000000000000000000000000000000000"
    impl = compute_implementation_fingerprint(ROOT)
    store = M21_1Store(tmp_path, fp, sha, impl)
    payload = {
        "fold_key": [2027, 0], "outer_train_n": 10, "validation_n": 5,
        "reference_parity": {
            "R00_vs_M21_C00": {"all_within_tolerance": True},
            "R01_vs_M21_C01": {"all_within_tolerance": True},
            "E00_vs_M21_ENS_00": {"all_within_tolerance": True},
            "E01_vs_M21_ENS_01": {"all_within_tolerance": True},
            "component_ab_norm_clean_reference": {"all_within_tolerance": True},
        },
        "real_fold_equivalence": {
            k: {"real_fold_equivalence_checks": {"raw_prediction": True, "objective": True, "coef_l2": True}}
            for k in ("R01_vs_R04", "R01_vs_R05", "R03_vs_direct_multiplicity_ridge", "R07_vs_direct_generalized_X")
        },
        "ranker_predictions": {
            "raw": {rid: {"clean": [0.0, 1.0]} for rid in RANKER_IDS},
            "normalized": {rid: {"clean": [0.0, 1.0]} for rid in RANKER_IDS},
        },
        "ensemble_predictions": {"E00": {"clean": [0.0, 1.0]}},
    }
    ck = store.save_fold((2027, 0), "splitfp", payload)
    assert "checkpoint_sha256" in ck
    loaded = store.load_fold((2027, 0), "splitfp")
    assert loaded is not None and loaded["checkpoint_sha256"] == ck["checkpoint_sha256"]
    with pytest.raises(M21_1CheckpointError):
        store.load_fold((2027, 0), "different_split")
    p = store.fold_path((2027, 0))
    data = json.loads(p.read_text())
    data["outer_train_n"] = 11
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(M21_1CheckpointError):
        store.load_fold((2027, 0), "splitfp")
