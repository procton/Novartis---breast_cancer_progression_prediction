from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m29.config import (
    M29_CONFIG_CANONICAL_SHA256,
    M29_CONFIG_FILE_SHA256,
    M29ConfigError,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m29_config,
)
from novartis_pfs.m29.verification import (
    _check_checkpoint_tamper_privacy_and_no_confirmation,
    _check_config_and_mutation_guard,
    _check_ecdf_and_ensemble_arithmetic,
    _check_loro_isolation_and_support,
    _check_pair_decomposition_exact,
    _check_prediction_batch_determinism_and_convergence,
    _check_stratified_efron_oracle_and_fit,
    _check_training_only_preprocessing_and_day99_p3,
    _check_treatment_neutral_removal_and_invariance,
    _check_treatment_tuple_and_lineage,
    _check_within_regime_ranking_gradient_and_parity,
    run_numerical_verification,
)

ROOT = Path(__file__).resolve().parents[1]


def test_m29_config_locked_and_mutation_guard(tmp_path: Path) -> None:
    cfg, sha = load_m29_config(ROOT / "configs/m29_treatment_conditional_survival.json")
    assert sha == M29_CONFIG_FILE_SHA256
    assert M29_CONFIG_CANONICAL_SHA256 == "4d65ab35896b3609a5e154a4e3defdc48d9fcb97be1492f6b32083fc8ea0aebe"
    assert cfg["starting_checkpoint"] == "6956e0660b2f495fb458391b8ec719f096624bc4"
    assert len(cfg["panel"]) == 8 and len(cfg["panel_ids"]) == 8
    assert cfg["panel_ids"] == [
        "REF_K05_P3",
        "T01_DIRECT_BASELINE_THERAPY_ABLATION",
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION",
        "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING",
        "T05_TEACHER_NEUTRAL_ENSEMBLE",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
        "CTRL_UNSTRATIFIED_NEUTRAL_COX",
    ]
    assert len(cfg["robustness_protocol"]["scenario_groups"]["all_44_stresses"]) == 44
    assert len(cfg["robustness_protocol"]["scenario_groups"]["transfer_proxy_primary_8"]) == 8
    assert cfg["decision_rules"]["route_c_treatment_transfer_opportunity"]["eligible_ids"] == [
        "T02_COMPLETE_BASELINE_THERAPY_ABLATION",
        "T03_TREATMENT_STRATIFIED_COX",
        "T04_WITHIN_TREATMENT_RANKING",
        "T06_NEUTRAL_CONDITIONAL_ENSEMBLE",
    ]
    assert len(experiment_fingerprint(sha)) == 64
    assert len(implementation_fingerprint()["combined_sha256"]) == 64
    mutated = copy.deepcopy(cfg)
    mutated["decision_rules"]["route_a_clean_improvement"]["clean_delta_vs_ref_min"] = 0.0
    bad = tmp_path / "m29_mutated.json"
    bad.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(M29ConfigError):
        load_m29_config(bad)
    bad.write_bytes((ROOT / "configs/m29_treatment_conditional_survival.json").read_bytes() + b"\n")
    with pytest.raises(M29ConfigError):
        load_m29_config(bad)


def test_m29_mandatory_numerical_verification_all_pass() -> None:
    rep = run_numerical_verification()
    assert rep["status"] == "PASS" and rep["all_checks_passed"] is True
    assert rep["failed_checks"] == []
    assert rep["check_count"] >= 11
    for key in (
        "01_config_mutation_guard", "02_treatment_tuple_lineage", "03_neutral_removal_invariance",
        "04_pair_decomposition_exact", "05_stratified_efron_oracle_cox_parity",
        "06_within_regime_ranking_gradient_parity", "07_loro_isolation_support",
        "08_training_only_preprocess_day99_p3", "09_ecdf_ensemble_arithmetic",
        "10_prediction_batch_determinism_convergence", "11_checkpoint_tamper_privacy_confirmation",
    ):
        assert rep["checks"][key]["passed"] is True, key


def test_m29_treatment_tuple_lineage_and_neutral_invariance() -> None:
    assert _check_config_and_mutation_guard()["passed"] is True
    assert _check_treatment_tuple_and_lineage()["passed"] is True
    assert _check_treatment_neutral_removal_and_invariance()["passed"] is True


def test_m29_stratified_and_within_regime_ranking_math() -> None:
    r = _check_stratified_efron_oracle_and_fit()
    assert r["passed"] is True
    w = _check_within_regime_ranking_gradient_and_parity()
    assert w["passed"] is True
    assert w["gradient_max_abs_diff"] <= 1e-5


def test_m29_pair_preprocess_ecdf_loro_checkpoint_privacy() -> None:
    assert _check_pair_decomposition_exact()["passed"] is True
    assert _check_loro_isolation_and_support()["passed"] is True
    assert _check_training_only_preprocessing_and_day99_p3()["passed"] is True
    assert _check_ecdf_and_ensemble_arithmetic()["passed"] is True
    assert _check_prediction_batch_determinism_and_convergence()["passed"] is True
    assert _check_checkpoint_tamper_privacy_and_no_confirmation()["passed"] is True
