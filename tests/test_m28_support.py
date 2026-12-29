from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m28.config import (
    M28_CONFIG_CANONICAL_SHA256,
    M28_CONFIG_FILE_SHA256,
    M28ConfigError,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m28_config,
)
from novartis_pfs.m28.students import (
    M28StudentError,
    combine_panel_predictions,
    fit_reference_ecdf,
    standardize_teacher_targets,
)
from novartis_pfs.m28.verification import (
    _check_cox_label_semantics_and_risk_direction,
    _check_ecdf_correctness_ties_order,
    _check_ensemble_arithmetic_and_combination,
    _check_student_feature_contract,
    _check_teacher_targets_and_synthetic_recovery,
    run_numerical_verification,
)

ROOT = Path(__file__).resolve().parents[1]


def test_config_locked_and_mutation_guard(tmp_path: Path) -> None:
    cfg, sha = load_m28_config(ROOT / "configs/m28_knowledge_distillation.json")
    assert sha == M28_CONFIG_FILE_SHA256
    assert M28_CONFIG_CANONICAL_SHA256 == "056839dae36f954d1ce927699a18d2720a6a011ca642783a8447a5f052ee2af8"
    assert len(cfg["panel"]) == 7
    assert [p["id"] for p in cfg["panel"]] == [
        "REF_K05_P3", "CTRL_COMPACT_SUPERVISED", "CTRL_CONVENTIONAL_ENSEMBLE",
        "M28_D1_PURE_DISTILLATION", "M28_D2_HYBRID_STUDENT",
        "M28_D3_TEACHER_DISTILLED", "M28_D4_TEACHER_HYBRID",
    ]
    assert len(cfg["scenario_groups"]["all_44_stresses"]) == 44
    assert len(cfg["scenario_groups"]["transfer_proxy_primary_8"]) == 8
    assert len(experiment_fingerprint(sha)) == 64
    assert len(implementation_fingerprint()["combined_sha256"]) == 64
    mutated = copy.deepcopy(cfg)
    mutated["decision_rules"]["route_a_clean_predictive_improvement"]["clean_delta_vs_ref_min"] = 0.0
    bad = tmp_path / "m28_mutated.json"
    bad.write_text(json.dumps(mutated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(M28ConfigError):
        load_m28_config(bad)
    bad.write_bytes((ROOT / "configs/m28_knowledge_distillation.json").read_bytes() + b"\n")
    with pytest.raises(M28ConfigError):
        load_m28_config(bad)


def test_student_feature_contract_service_exclusivity_and_ecdf() -> None:
    assert _check_student_feature_contract()["passed"] is True
    assert _check_ecdf_correctness_ties_order()["passed"] is True
    assert _check_ensemble_arithmetic_and_combination()["passed"] is True


def test_cox_labels_risk_direction_and_synthetic_recovery() -> None:
    cox = _check_cox_label_semantics_and_risk_direction()
    assert cox["passed"] is True
    rec = _check_teacher_targets_and_synthetic_recovery()
    assert rec["passed"] is True
    assert rec["compact_recovery_pearson"] > 0.4
    assert abs(rec["privileged_recovery_pearson"]) < 0.25


def test_target_standardization_no_clipping_and_finite() -> None:
    raw = np.asarray([1.0, 2.0, 3.0, 1000.0])
    y, info = standardize_teacher_targets(raw)
    assert np.isfinite(y).all()
    assert abs(float(y.mean())) < 1e-12
    assert abs(float(y.std(ddof=0)) - 1.0) < 1e-12
    assert info["no_clipping"] is True
    with pytest.raises(M28StudentError):
        standardize_teacher_targets(np.ones(10))


def test_mandatory_m28_numerical_verification_all_pass() -> None:
    rep = run_numerical_verification()
    assert rep["status"] == "PASS" and rep["all_checks_passed"] is True
    assert rep["failed_checks"] == []
    assert rep["check_count"] >= 9
