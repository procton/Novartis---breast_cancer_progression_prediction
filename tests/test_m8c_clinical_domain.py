from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.modeling.cox_numpy import fit_ridge_cox_numpy
from novartis_pfs.modeling.cox_prior_numpy import (
    fit_clinically_regularized_cox_numpy,
    fit_directional_constraint_cox_numpy,
    fit_prior_centered_ridge_cox_numpy,
    regularized_cox_objective_gradient_hessian,
)
from novartis_pfs.modeling.m8c_clinical import (
    build_clinical_evidence_registry,
    build_clinical_feature_audit,
    build_clinical_pseudo_domains,
    build_pseudo_domain_protocol,
    build_prior_spec,
    resolve_clinical_priors,
)
from novartis_pfs.modeling.m8c_runner import (
    _deterministic_control_ids,
    _prepare_campaign_context,
    _run_stage_a_solver_parity_check,
    load_m8c_config,
)
from novartis_pfs.modeling.types import SurvivalTargets

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m8c_clinical_domain_generalization.json"
DATA_ROOT = REPO_ROOT / "data"


def _synthetic_targets(n: int = 140, seed: int = 7101) -> tuple[pd.DataFrame, SurvivalTargets]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "risk_feature": rng.normal(size=n),
            "protective_feature": rng.normal(size=n),
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        }
    )
    lp = 0.8 * X["risk_feature"].to_numpy() - 0.6 * X["protective_feature"].to_numpy()
    u = rng.random(n)
    time = np.round(100.0 + 60.0 * (-np.log(np.clip(u, 1e-6, 1.0))) / np.exp(np.clip(lp, -2, 2)), 0)
    # Deliberately introduce tied event times and right censoring.
    time[:20] = np.round(time[:20] / 10.0) * 10.0
    event = (rng.random(n) < 0.62).astype(int)
    event[:12] = 1
    return X, SurvivalTargets(event=event, time=time)


def test_m8c_config_and_metadata_are_locked_and_preservation_phrases_present() -> None:
    assert CONFIG_PATH.is_file()
    raw = CONFIG_PATH.read_bytes()
    config, config_sha, specs = load_m8c_config(CONFIG_PATH)
    assert config_sha == hashlib.sha256(raw).hexdigest()
    assert config_sha == "20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a"
    assert config["schema_version"] == "m8c-clinical-domain-generalization-config-v1"
    assert config["starting_checkpoint"].startswith("7d6c5b7")
    assert len(config["candidates"]) == 9
    assert set(specs) == {
        "REF_K01_ECOG_FIXED",
        "REF_K02_AFT_XGB_ECOG_FIXED",
        "REF_K03_THREE_FAMILY_ENSEMBLE",
        "M8C_COMPACT_RIDGE_NO_PRIOR",
        "M8C_COMPACT_RIDGE_LITERATURE_PRIOR",
        "M8C_EXTENDED_RIDGE_NO_PRIOR",
        "M8C_EXTENDED_RIDGE_LITERATURE_PRIOR",
        "M8C_EXTENDED_SOFT_DIRECTION_COX",
        "M8C_XGBCOX_EXTENDED_STRONG",
    }
    assert config["frozen_m3"]["development_partition_size"] == 974
    assert config["frozen_m3"]["confirmation_partition_size"] == 172
    assert config["frozen_m3"]["confirmation_partition_untouched"] is True
    assert len(config["robustness"]["scenarios_evaluated"]) == 13
    assert config["soft_directional_constraints"]["hard_monotonicity_constraints"]["enabled_in_active_panel"] is False
    assert config["clinical_prior_spec"]["no_direct_hazard_ratio_transfer"] is True
    # Prior/no-prior matched representation and config grids.
    assert specs["M8C_COMPACT_RIDGE_LITERATURE_PRIOR"].feature_representation == specs["M8C_COMPACT_RIDGE_NO_PRIOR"].feature_representation
    assert specs["M8C_EXTENDED_RIDGE_LITERATURE_PRIOR"].feature_representation == specs["M8C_EXTENDED_RIDGE_NO_PRIOR"].feature_representation
    assert config["research_references"] and len(config["research_references"]) == 7
    assert config["stage_b_screening"]["repeat_seed"] == 2027
    assert config["stage_c_validation"]["expected_outer_fold_count"] == 15
    assert config["bootstrap"]["n_resamples"] == 2000 and config["bootstrap"]["seed"] == 3201


def test_m8c_clinical_evidence_registry_and_prior_scope() -> None:
    registry = build_clinical_evidence_registry()
    assert registry["schema_version"] == "m8c-clinical-evidence-registry-v1"
    assert len(registry["research_references"]) == 7
    factors = registry["factors"]
    assert len(factors) >= 10
    required_fields = {
        "prognostic_factor", "supporting_publications", "reported_association_and_uncertainty",
        "population_and_endpoint", "corresponding_kaggle_feature", "semantic_compatibility",
        "proposed_prior_direction", "confidence_in_direction", "limitations_and_confounding",
        "eligibility_for_model_integration", "claim_status",
    }
    for item in factors:
        assert required_fields.issubset(item)
        assert item["supporting_publications"]
        assert item["supporting_citations"]
        assert item["semantic_compatibility"]
    as_text = json.dumps(registry, sort_keys=True)
    assert "METALOC" in as_text and "RECSTATUS" in as_text and "PriorMED" in as_text
    assert "never interpreted as confirmed time to relapse" in as_text

    spec = build_prior_spec()
    assert spec["schema_version"] == "m8c-clinical-prior-spec-v1"
    assert spec["coefficient_space"].startswith("fold-local training-standardized")
    assert spec["zero_prior_default"] is True
    fp = spec["feature_priors"]
    assert fp["histologic_grade_ordinal"]["proposed_direction_sign"] == 1
    assert fp["histologic_grade_ordinal"]["confidence"] == "moderate"
    assert fp["qs1_global_health_baseline"]["proposed_direction_sign"] == -1
    assert fp["qs1_symptom_burden_baseline"]["proposed_direction_sign"] == 1
    assert fp["qs2_symptoms_worst"]["proposed_direction_sign"] == 1
    assert fp["ecog_worsened"]["proposed_direction_sign"] == 1
    for zero_feature in (
        "age_group", "menopausal_status", "time_since_initial_diagnosis_days",
        "therapy_class_serd", "therapy_class_nsai", "therapy_class_chemotherapy",
        "metastatic_location_slot_1", "receptor_status_slot_1",
    ):
        assert zero_feature not in fp
        assert zero_feature in spec["zero_prior_explicitly_documented"]
    # Encoded missingness/categorical levels never receive a prior.
    cols = [
        "histologic_grade_ordinal", "histologic_grade_ordinal__missing",
        "menopausal_status__cat_2", "time_since_initial_diagnosis_days",
        "qs1_global_health_baseline", "qs1_global_health_baseline__missing",
        "metastatic_location_slot_1", "unexpected_feature",
    ]
    resolved = resolve_clinical_priors(cols, prior_mode="literature")
    assert resolved["prior_center"]["histologic_grade_ordinal"] == pytest.approx(0.05)
    assert resolved["prior_weights"]["histologic_grade_ordinal"] == pytest.approx(1.0)
    assert resolved["prior_center"]["qs1_global_health_baseline"] == pytest.approx(-0.05)
    assert resolved["prior_center"]["histologic_grade_ordinal__missing"] == 0.0
    assert resolved["prior_center"]["menopausal_status__cat_2"] == 0.0
    assert resolved["prior_center"]["time_since_initial_diagnosis_days"] == 0.0
    assert resolved["prior_center"]["metastatic_location_slot_1"] == 0.0
    assert resolved["prior_center"]["unexpected_feature"] == 0.0
    assert resolved["direction_constraints"]["histologic_grade_ordinal"] == 1.0
    assert resolved["direction_constraints"]["qs1_global_health_baseline"] == -1.0
    assert "histologic_grade_ordinal__missing" not in resolved["direction_constraints"]
    none_res = resolve_clinical_priors(cols, prior_mode="none")
    assert all(v == 0.0 for v in none_res["prior_center"].values())
    assert all(v == 1.0 for v in none_res["prior_weights"].values())
    assert none_res["direction_constraints"] == {}


def test_m8c_feature_audit_reuses_m5_and_flags_missing_or_maskable_factors() -> None:
    audit = build_clinical_feature_audit()
    assert audit["schema_version"] == "m8c-clinical-feature-audit-v1"
    assert audit["m8c_feature_representations"]["compact_clinical"]["raw_feature_count"] == 30
    assert audit["m8c_feature_representations"]["extended_clinical"]["raw_feature_count"] == 59
    assert audit["summary"]["new_features_added"] == 0
    assert audit["summary"]["masked_slot_code_mapping_performed"] is False
    rows = {r["feature_name"]: r for r in audit["feature_level_audit"]}
    assert "histologic_grade_ordinal" in rows
    assert rows["histologic_grade_ordinal"]["directional_prior_direction"] == 1
    assert rows["qs1_symptom_burden_baseline"]["directional_prior_direction"] == 1
    assert rows["qs2_function_baseline"]["directional_prior_direction"] == -1
    assert rows["time_since_initial_diagnosis_days"]["directional_prior_direction"] == 0
    assert rows["metastatic_location_slot_1"]["directional_prior_direction"] == 0
    assert rows["receptor_status_slot_1"]["directional_prior_direction"] == 0
    assert rows["therapy_class_chemotherapy"]["directional_prior_direction"] == 0
    assert audit["missing_clinically_motivated_features_review"]
    missing_text = json.dumps(audit["missing_clinically_motivated_features_review"])
    assert "METALOC" in missing_text and "RECSTATUS" in missing_text and "PriorMED" in missing_text
    assert "confirmation_partition_accessed" not in json.dumps(audit)


def test_m8c_custom_cox_objective_gradient_hessian_and_prior_behavior() -> None:
    X, targets = _synthetic_targets()
    X_raw = X.to_numpy(dtype=float)
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0, ddof=1)
    X_norm = (X_raw - mean) / std
    beta = np.array([0.18, -0.12, 0.03, -0.04])
    mu = np.array([0.05, -0.025, 0.0, 0.0])
    w = np.array([1.0, 0.5, 1.0, 1.0])
    dirs = np.array([1.0, -1.0, 0.0, 0.0])
    eps = 1e-6
    for kwargs in (
        {},
        {"prior_center": mu, "prior_weights": w},
        {"directional_constraints": dirs, "direction_penalty": 0.35},
        {"prior_center": mu, "prior_weights": w, "directional_constraints": dirs, "direction_penalty": 0.2},
    ):
        obj, grad, hess = regularized_cox_objective_gradient_hessian(
            X_norm, targets.time, targets.event, beta, penalizer=0.1, **kwargs
        )
        grad_fd = np.zeros(4)
        hess_fd = np.zeros((4, 4))
        for j in range(4):
            bp = beta.copy(); bm = beta.copy()
            bp[j] += eps; bm[j] -= eps
            op, gp, _ = regularized_cox_objective_gradient_hessian(
                X_norm, targets.time, targets.event, bp, penalizer=0.1, **kwargs
            )
            om, gm, _ = regularized_cox_objective_gradient_hessian(
                X_norm, targets.time, targets.event, bm, penalizer=0.1, **kwargs
            )
            grad_fd[j] = (op - om) / (2 * eps)
            hess_fd[:, j] = (gp - gm) / (2 * eps)
        assert np.isfinite(obj)
        assert np.max(np.abs(grad - grad_fd)) < 1e-6
        assert np.max(np.abs(hess - hess_fd)) < 1e-6
        # Hessian of minimized objective is positive semi-definite at this point.
        eigvals = np.linalg.eigvalsh(hess)
        assert float(np.min(eigvals)) > -1e-8

    # Exact zero-prior parity with accepted Ridge Cox.
    old = fit_ridge_cox_numpy(X, targets, model_id="old", config_id="c", penalizer=0.1)
    new = fit_clinically_regularized_cox_numpy(X, targets, model_id="new", config_id="c", penalizer=0.1)
    assert np.max(np.abs(old.estimator.params_.to_numpy() - new.estimator.params_.to_numpy())) <= 1e-12
    assert abs(float(old.diagnostics["log_likelihood"]) - float(new.diagnostics["log_likelihood_penalized"])) <= 1e-12
    assert np.max(np.abs(old.predict(X) - new.predict(X))) <= 1e-12

    # Strong prior centers pull standardized coefficients toward prior direction/magnitude.
    base = fit_prior_centered_ridge_cox_numpy(
        X, targets, model_id="base", config_id="c", penalizer=2.0,
        prior_center={c: 0.0 for c in X.columns},
        prior_weights={c: 1.0 for c in X.columns},
    )
    prior = fit_prior_centered_ridge_cox_numpy(
        X, targets, model_id="prior", config_id="c", penalizer=2.0,
        prior_center={"risk_feature": 0.2, "protective_feature": -0.2, "noise_a": 0.0, "noise_b": 0.0},
        prior_weights={"risk_feature": 1.0, "protective_feature": 1.0, "noise_a": 1.0, "noise_b": 1.0},
    )
    b0 = base.diagnostics["standardized_beta"]
    b1 = prior.diagnostics["standardized_beta"]
    assert b1["risk_feature"] > b0["risk_feature"]
    assert b1["protective_feature"] < b0["protective_feature"]
    assert abs(b1["risk_feature"] - 0.2) < abs(b0["risk_feature"] - 0.2)

    # Soft direction constraint reduces a wrong-sign violation without fixing magnitude to a target.
    wrong_unconstrained = fit_prior_centered_ridge_cox_numpy(
        X, targets, model_id="uncon", config_id="c", penalizer=0.01,
        prior_center={c: 0.0 for c in X.columns},
        prior_weights={c: 1.0 for c in X.columns},
    )
    # Choose a direction opposite to the observed unconstrained sign for risk_feature.
    observed_sign = 1.0 if wrong_unconstrained.diagnostics["standardized_beta"]["risk_feature"] >= 0 else -1.0
    constrained = fit_directional_constraint_cox_numpy(
        X, targets, model_id="dir", config_id="c", penalizer=0.01,
        directional_constraints={"risk_feature": -observed_sign},
        direction_penalty=5.0,
    )
    assert abs(constrained.diagnostics["standardized_beta"]["risk_feature"]) < abs(wrong_unconstrained.diagnostics["standardized_beta"]["risk_feature"])
    assert constrained.diagnostics["directional_constraints"] == {"risk_feature": -observed_sign}

    # Optional hard constraint is supported and keeps the coefficient on the allowed side.
    hard = fit_clinically_regularized_cox_numpy(
        X, targets, model_id="hard", config_id="c", penalizer=0.01,
        hard_directional_constraints={"risk_feature": -observed_sign},
    )
    assert hard.diagnostics["hard_directional_constraints"] == {"risk_feature": -observed_sign}
    assert hard.diagnostics["standardized_beta"]["risk_feature"] * (-observed_sign) >= -1e-10


def test_m8c_stage_a_reference_and_solver_parity_and_pseudo_domain_support() -> None:
    if not (DATA_ROOT / "train.csv").is_file() or not (REPO_ROOT / "artifacts" / "m7" / "m7-33d263d3d59c027d").is_dir():
        pytest.skip("local authorized training data and accepted M7 checkpoints not present")
    parity = _run_stage_a_solver_parity_check()
    assert parity["status"] == "PASS"
    assert parity["zero_prior_special_case_parameter_max_abs_diff"] == 0.0
    config, _sha, specs = load_m8c_config(CONFIG_PATH)
    context = _prepare_campaign_context(data_root=DATA_ROOT, config=config)
    assert len(context["dev_ids"]) == 974 and len(context["confirmation_ids"]) == 172
    records, masks, notes = build_clinical_pseudo_domains(dev_sources=context["dev_sources"], config=config)
    assert len(records) == len(masks) == 16
    for rec in records:
        assert rec["definition_uses_outcome"] is False
        assert rec["n_patients"] == int(masks[rec["domain"]].sum())
        assert rec["events"] == int(np.sum(np.asarray(context["dev_sources"].targets.event)[masks[rec["domain"]]] == 1))
    by_domain = {r["domain"]: r for r in records}
    assert by_domain["chemotherapy_class_yes"]["adequacy_status"].startswith("inadequate")
    assert by_domain["chemotherapy_class_no"]["adequacy_status"] == "eligible_for_pseudo_domain_diagnostic"
    # Missing/unknown values are excluded, not treated as confirmed absence or healthy.
    assert "missing_exclusions" in notes
    assert "baseline_ecog_missing" in notes["missing_exclusions"]
    # Deterministic size-matched control selection is independent of outcomes and reproducible.
    outer = [f"p{i:016x}" for i in range(40)]
    source = outer[:12]
    a = _deterministic_control_ids(outer_train_ids=outer, source_train_ids=source, pair_id="x", repeat_seed=2027, outer_fold=0, seed=6201)
    b = _deterministic_control_ids(outer_train_ids=list(reversed(outer)), source_train_ids=list(reversed(source)), pair_id="x", repeat_seed=2027, outer_fold=0, seed=6201)
    assert a == b and len(a) == len(source) and len(set(a)) == len(a)
    # Predeclared protocol has both directions and stable prior spec.
    proto = build_pseudo_domain_protocol()
    assert len(proto["transfer_ordered_pairs"]) == 16
    assert all(proto["definitions"])
