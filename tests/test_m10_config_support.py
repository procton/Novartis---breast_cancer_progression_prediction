from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.m5_factory import m5_feature_specs
from novartis_pfs.m10.config import (
    M10_COMPONENT_ORDER,
    M10_CONFIG_SCHEMA,
    M10_EXPECTED_PERMUTATION_SEEDS,
    M10_FEATURE_GROUPS,
    M10_GROUP_BLOCKS,
    M10_GROUP_LABELS,
    M10_MILESTONE,
    M10_STARTING_CHECKPOINT,
    M10ConfigError,
    load_m10_config,
    sha256_file,
)
from novartis_pfs.m10.support import (
    M10SupportError,
    apply_group_permutation,
    build_lineage,
    classify_feature_spec,
    coefficient_stability_summary,
    extract_linear_coefficients,
    extract_xgboost_importance,
    normalized_shares,
    numeric_summary,
    permutation_for,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m10_interpretability_audit.json"


@pytest.fixture(scope="module")
def m10_bundle():
    config, sha = load_m10_config(CONFIG_PATH)
    return config, sha


def test_m10_config_lock_and_contract(m10_bundle) -> None:
    config, sha = m10_bundle
    assert sha == sha256_file(CONFIG_PATH)
    assert config["schema_version"] == M10_CONFIG_SCHEMA
    assert config["milestone"] == M10_MILESTONE
    assert config["starting_checkpoint"] == M10_STARTING_CHECKPOINT
    arch = config["selected_architecture"]
    assert arch["candidate_id"] == "ENS_K02_XGBCOX_RANK"
    assert tuple(arch["component_order"]) == M10_COMPONENT_ORDER
    assert arch["ensemble_weight_rule"] == "equal_one_third_each_component"
    assert abs(sum(arch["ensemble_weights"].values()) - 1.0) < 1e-12
    assert all(abs(v - 1.0 / 3.0) < 1e-15 for v in arch["ensemble_weights"].values())
    assert arch["normalization"]["fit_on_validation_or_test_data"] is False
    assert config["stage_a_reference_contract"]["confirmation_partition_accessed_in_m10"] is False
    assert config["stage_a_reference_contract"]["accepted_reference_values"]["development_clean_primary_c_index"] == 0.649927529242
    assert config["stage_a_reference_contract"]["accepted_reference_values"]["previously_recorded_confirmation_c_index"] == 0.6056842105263158
    assert len(config["feature_groups"]) == 8
    assert tuple(g["group_id"] for g in config["feature_groups"]) == M10_FEATURE_GROUPS
    for g in config["feature_groups"]:
        assert tuple(g["accepted_raw_blocks"]) == M10_GROUP_BLOCKS[g["group_id"]]
        assert g["label"] == M10_GROUP_LABELS[g["group_id"]]
    perm = config["permutation_importance_design"]
    assert perm["frozen_development_outer_fold_count"] == 15
    assert perm["replicates_per_eligible_group_per_fold"] == 10
    all_seeds = []
    for gid in M10_FEATURE_GROUPS:
        assert perm["seeds_by_group"][gid] == M10_EXPECTED_PERMUTATION_SEEDS[gid]
        assert len(perm["seeds_by_group"][gid]) == 10
        all_seeds.extend(perm["seeds_by_group"][gid])
    assert len(all_seeds) == len(set(all_seeds)) == 80
    prod = config["production_readiness_contract"]
    assert prod["planned_k04_training_population"]["total_labeled_patients"] == 1146
    assert prod["planned_k04_training_population"]["observed_events"] == 606
    assert prod["planned_k04_training_population"]["right_censored_observations"] == 540
    assert prod["confirmation_patients_become_non_independent_after_refit"] is True
    assert prod["full_data_refit_executed_in_m10"] is False
    assert len(config["integrity_requirements"]["preserved_tracked_files_sha256"]) >= 300
    assert len(config["integrity_requirements"]["raw_csv_files_sha256"]) == 19
    assert len(config["integrity_requirements"]["m9_4b_private_artifacts_sha256"]) == 4
    assert all(v is True for k, v in config["scope_restrictions"].items() if k.startswith("no_"))


def test_m10_config_mutations_fail_loudly(m10_bundle, tmp_path) -> None:
    config, _ = m10_bundle
    mutations = []
    c = copy.deepcopy(config); c["schema_version"] = "bad"; mutations.append(c)
    c = copy.deepcopy(config); c["milestone"] = "M11"; mutations.append(c)
    c = copy.deepcopy(config); c["starting_checkpoint"] = "0" * 40; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["candidate_id"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["k03_config_sha256"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["component_order"] = list(reversed(M10_COMPONENT_ORDER)); mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["component_m7_ids"]["component_a_aft_ecog"] = "OTHER"; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["component_model_kinds"]["component_c_rank_transfer"] = "cox"; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["component_feature_specs"]["component_a_aft_ecog"]["raw_feature_count"] = 31; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["ensemble_weights"]["component_a_aft_ecog"] = 0.4; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["normalization"]["fit_on_validation_or_test_data"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["risk_direction"] = "lower_is_higher_risk"; mutations.append(c)
    c = copy.deepcopy(config); c["selected_architecture"]["production_model_fingerprints"]["component_a_aft_ecog"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["stage_a_reference_contract"]["accepted_reference_values"]["development_clean_primary_c_index"] = 0.65; mutations.append(c)
    c = copy.deepcopy(config); c["stage_a_reference_contract"]["confirmation_partition_accessed_in_m10"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["stage_a_reference_contract"]["no_additional_confirmation_inference_scoring_or_subgroup_exploration"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["feature_groups"][0]["accepted_raw_blocks"] = ["clinical_baseline"]; mutations.append(c)
    c = copy.deepcopy(config); c["feature_groups"][0]["label"] = "Other"; mutations.append(c)
    c = copy.deepcopy(config); c["permutation_importance_design"]["replicates_per_eligible_group_per_fold"] = 5; mutations.append(c)
    c = copy.deepcopy(config); c["permutation_importance_design"]["seeds_by_group"]["ecog"][0] = 1; mutations.append(c)
    c = copy.deepcopy(config); c["permutation_importance_design"]["no_refit_preprocessing_model_or_normalizer_on_permuted_data"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["permutation_importance_design"]["no_feature_removal_or_model_modification"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["robustness_audit_sources"]["expected_frozen_scenario_ids"] = ["S01"]; mutations.append(c)
    c = copy.deepcopy(config); c["robustness_audit_sources"]["expected_pseudo_domain_count"] = 15; mutations.append(c)
    c = copy.deepcopy(config); c["robustness_audit_sources"]["no_new_stress_optimization"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["production_readiness_contract"]["planned_k04_training_population"]["observed_events"] = 607; mutations.append(c)
    c = copy.deepcopy(config); c["production_readiness_contract"]["confirmation_patients_become_non_independent_after_refit"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["production_readiness_contract"]["full_data_refit_executed_in_m10"] = True; mutations.append(c)
    c = copy.deepcopy(config); c["production_readiness_contract"]["deployment_dependencies"]["required_packages"]["numpy"] = "9.9.9"; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["preserved_tracked_files_sha256"]["configs/k03_calibration.json"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["raw_csv_files_sha256"]["data/train.csv"] = "0" * 64; mutations.append(c)
    c = copy.deepcopy(config); c["integrity_requirements"]["submission_csv_must_be_absent"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["scope_restrictions"]["no_full_data_refit"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["scope_restrictions"]["no_kaggle_notebook_generation"] = False; mutations.append(c)
    c = copy.deepcopy(config); c["expected_deliverables"] = c["expected_deliverables"][:-1]; mutations.append(c)
    for i, mutated in enumerate(mutations):
        p = tmp_path / f"mutated_{i}.json"
        p.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(M10ConfigError):
            load_m10_config(p)


def test_numeric_summary_and_normalized_shares() -> None:
    s = numeric_summary([1.0, 2.0, 3.0, 4.0])
    assert s["count"] == 4
    assert s["mean"] == pytest.approx(2.5)
    assert s["sd_ddof1"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert s["min"] == 1.0 and s["max"] == 4.0
    assert s["median"] == 2.5
    assert numeric_summary([])["count"] == 0
    with pytest.raises(M10SupportError):
        numeric_summary([1.0, float("nan")])
    assert normalized_shares({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}
    shares = normalized_shares({"a": 2.0, "b": 6.0})
    assert shares == {"a": 0.25, "b": 0.75}
    with pytest.raises(M10SupportError):
        normalized_shares({"a": -1.0})


def test_permutation_generation_and_coherent_block_application() -> None:
    p1 = permutation_for(104100, 2027, 0, 12)
    p2 = permutation_for(104100, 2027, 0, 12)
    p3 = permutation_for(104101, 2027, 0, 12)
    p4 = permutation_for(104100, 2028, 0, 12)
    assert np.array_equal(p1, p2)
    assert not np.array_equal(p1, p3)
    assert not np.array_equal(p1, p4)
    assert len(p1) == 12 and sorted(p1.tolist()) == list(range(12))
    with pytest.raises(M10SupportError):
        permutation_for(104100, 2027, 0, 1)

    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=8),
            "b": rng.choice(["x", "y", "z"], size=8),
            "c": rng.integers(0, 100, size=8),
            "d": np.arange(8, dtype=float),
        }
    )
    perm = [5, 2, 7, 0, 3, 1, 6, 4]
    out = apply_group_permutation(frame, ["a", "b"], perm)
    assert list(out.columns) == list(frame.columns)
    assert out["c"].equals(frame["c"]) and out["d"].equals(frame["d"])
    assert out["a"].tolist() == frame["a"].to_numpy()[perm].tolist()
    assert out["b"].tolist() == frame["b"].to_numpy()[perm].tolist()
    # Same permutation applied to another component preserves paired row structure.
    expected_a = frame["a"].to_numpy()[perm]
    expected_b = frame["b"].to_numpy()[perm]
    assert all(expected_a[i] == out["a"].iloc[i] and expected_b[i] == out["b"].iloc[i] for i in range(8))
    with pytest.raises(M10SupportError):
        apply_group_permutation(frame, ["missing"], perm)
    with pytest.raises(M10SupportError):
        apply_group_permutation(frame, [], perm)
    with pytest.raises(M10SupportError):
        apply_group_permutation(frame, ["a"], [0, 0, 1, 2, 3, 4, 5, 6])
    with pytest.raises(M10SupportError):
        apply_group_permutation(frame, ["a"], [8, 1, 2, 3, 4, 5, 6, 7])


def test_importance_coefficients_and_stability_helpers() -> None:
    class FakeBooster:
        feature_names = ["f1", "f2", "f3"]

        def get_score(self, importance_type: str) -> dict[str, float]:
            if importance_type == "weight":
                return {"f1": 2.0, "f3": 5.0}
            if importance_type == "gain":
                return {"f1": 1.5, "f2": 0.5, "f3": 3.0}
            if importance_type == "cover":
                return {"f1": 4.0}
            if importance_type == "total_gain":
                return {"f1": 8.0}
            return {"f1": 2.0, "f2": 3.0}

    model = SimpleNamespace(booster=FakeBooster())
    imp = extract_xgboost_importance(model, ["f1", "f2", "f3"])
    assert set(imp) == {"weight", "gain", "cover", "total_gain", "total_cover"}
    assert imp["weight"] == {"f1": 2.0, "f2": 0.0, "f3": 5.0}
    assert imp["gain"] == {"f1": 1.5, "f2": 0.5, "f3": 3.0}
    with pytest.raises(M10SupportError):
        extract_xgboost_importance(model, ["f1", "f2"])
    bad_model = SimpleNamespace(booster=SimpleNamespace(feature_names=["f1", "f2", "f3"], get_score=lambda importance_type: {"f1": -1.0}))
    with pytest.raises(M10SupportError):
        extract_xgboost_importance(bad_model, ["f1", "f2", "f3"])

    class FakeLinear:
        def __init__(self, coef):
            self.coef_ = coef

    coef = pd.Series({"a": 0.5, "b": -0.25, "c": 0.0})
    out = extract_linear_coefficients(FakeLinear(coef), ["c", "a", "b"])
    assert out == {"c": 0.0, "a": 0.5, "b": -0.25}
    with pytest.raises(M10SupportError):
        extract_linear_coefficients(FakeLinear(coef), ["a", "b"])
    with pytest.raises(M10SupportError):
        extract_linear_coefficients(FakeLinear(pd.Series({"a": float("nan"), "b": 0.0, "c": 1.0})), ["a", "b", "c"])

    fold_vals = [
        {"a": 0.5, "b": -0.25, "c": 0.0},
        {"a": 0.7, "b": -0.2, "c": 0.0},
        {"a": 0.9, "b": -0.3},
    ]
    stab = coefficient_stability_summary(fold_vals, ["a", "b", "c"], near_zero_threshold=1e-12)
    assert stab["a"]["fold_availability_count"] == 3
    assert stab["a"]["fold_mean"] == pytest.approx(0.7)
    assert stab["a"]["fold_positive_count"] == 3
    assert stab["a"]["sign_agreement_with_fold_mean_fraction"] == 1.0
    assert stab["a"]["same_nonzero_sign_across_available_folds"] is True
    assert stab["b"]["fold_negative_count"] == 3
    assert stab["c"]["fold_near_zero_count"] == 2
    assert stab["c"]["same_nonzero_sign_across_available_folds"] is True


def test_feature_classification_and_lineage_construction() -> None:
    specs = m5_feature_specs()
    assert classify_feature_spec(specs["age_group"])[
        "clinical_value_vs_acquisition_sensitive_classification"
    ] == "clinical_value_or_documented_clinical_derived_no_explicit_acquisition_proxy"
    assert classify_feature_spec(specs["priormed_class_1"])[
        "clinical_value_vs_acquisition_sensitive_classification"
    ] == "prior_history_partial_record_dependent_restricted_transfer_space"
    assert "partial record-dependent" in classify_feature_spec(specs["priormed_class_1"])[
        "availability_or_record_dependence_caveat"
    ].lower()
    fake_pre = SimpleNamespace(
        encoded_feature_names=["age_group", "menopausal_status__cat_2", "menopausal_status__missing", "metastatic_site_count"],
        _encoded_origin_raw={
            "age_group": "age_group",
            "menopausal_status__cat_2": "menopausal_status",
            "menopausal_status__missing": "menopausal_status",
            "metastatic_site_count": "metastatic_site_count",
        },
        _encoded_kind={
            "age_group": "numeric",
            "menopausal_status__cat_2": "dummy",
            "menopausal_status__missing": "indicator",
            "metastatic_site_count": "numeric",
        },
        _dummy_level_by_col={"menopausal_status__cat_2": ("menopausal_status", "2")},
        _missing_indicator_by_feature={
            "age_group": None,
            "menopausal_status": "menopausal_status__missing",
            "metastatic_site_count": None,
        },
        _categorical_missing_level_by_feature={"menopausal_status": None},
        _encoded_categorical_missing_level={"menopausal_status__cat_2": False},
        _encoded_acquisition_sensitive={
            "age_group": False,
            "menopausal_status__cat_2": False,
            "menopausal_status__missing": False,
            "metastatic_site_count": False,
        },
        _means=pd.Series(
            {
                "age_group": 3.0,
                "menopausal_status__cat_2": 0.5,
                "menopausal_status__missing": 0.1,
                "metastatic_site_count": 1.2,
            }
        ),
        _scales=pd.Series(
            {
                "age_group": 1.1,
                "menopausal_status__cat_2": 0.4,
                "menopausal_status__missing": 0.2,
                "metastatic_site_count": 1.3,
            }
        ),
        _raw_dropped={"ecog_latest": "constant_or_single_value_in_training"},
        _encoded_dropped={"ethnicity__cat_2": "low_encoded_support_below_5"},
        _numeric_medians={"age_group": 3.0, "metastatic_site_count": 2.0},
        _categorical_levels={"menopausal_status": ["1", "2"]},
    )
    raw_cols = ["age_group", "menopausal_status", "metastatic_site_count", "ecog_latest"]
    blocks = {
        "age_group": "clinical_baseline",
        "menopausal_status": "clinical_baseline",
        "metastatic_site_count": "clinical_enhancements",
        "ecog_latest": "ecog",
    }
    line = build_lineage(
        raw_feature_columns=raw_cols,
        feature_blocks=blocks,
        preprocessor=fake_pre,
        specs=specs,
    )
    assert line["raw_feature_count"] == 4 and line["encoded_feature_count"] == 4
    assert line["encoded_to_raw"]["menopausal_status__cat_2"] == "menopausal_status"
    assert line["raw_to_encoded"]["age_group"] == ["age_group"]
    assert line["encoded_to_group"]["metastatic_site_count"] == "clinical_baseline"
    rec = line["raw_features"]["menopausal_status"]
    assert rec["feature_group"] == "clinical_baseline"
    assert rec["masked_field_identity_inferred"] is False
    assert rec["source_table"] == "train.csv"
    assert rec["production_retained_in_encoded_space"] is True
    assert line["raw_features"]["metastatic_site_count"]["feature_group"] == "clinical_baseline"
    assert line["raw_features"]["ecog_latest"]["production_retained_in_encoded_space"] is False
    assert "constant" in line["raw_features"]["ecog_latest"]["production_dropped_reason"]
    enc = {x["encoded_feature"]: x for x in line["encoded_lineage"]}
    assert enc["menopausal_status__cat_2"]["categorical_dummy_level"] == {
        "raw_feature": "menopausal_status",
        "level_code": "2",
    }
    assert enc["menopausal_status__missing"]["is_missing_indicator"] is True
    assert enc["age_group"]["training_mean_pre_scaling"] == 3.0
    assert enc["age_group"]["training_scale_std_ddof0"] == 1.1
