from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.m14b.common import (
    CommonFeatureError,
    CommonFeaturePreprocessor,
    build_common_support_diagnostics,
    build_e10_common_raw,
    build_registry_common_raw,
)
from novartis_pfs.m14b.config import (
    ALL_SCENARIOS,
    COMMON_FEATURES,
    EXPECTED_DELIVERABLES,
    PANEL_ORDER,
    TRANSFER_CANDIDATES,
    TRANSFER_TO_CONTROL,
    M14BConfigError,
    load_m14b_config,
    load_m14b_config as _load_again,
    validate_m14b_config,
)
from novartis_pfs.m14b.runner import _prior_center_transfer

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m14b_external_survival_transfer.json"


def _minimal_registry_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age_group": [1.0, 4.0, 5.0, np.nan],
            "ecog_baseline": [0.0, 1.0, 2.0, np.nan],
            "histologic_grade_ordinal": [1.0, 3.0, 4.0, np.nan],
            "histologic_grade_unknown": [0.0, 0.0, 0.0, np.nan],
            "vs_bmi_baseline": [20.0, 45.0, np.nan, 25.0],
        }
    )


def _minimal_e10_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "AGE": [49.9, 50.0, 59.9, 60.0, 69.0, 70.0, 79.0, 80.0],
            "BLECOG": [0, 1, 0, 1, 0, 1, 0, 1],
            "MHTOPGR": ["Ⅰ", "Ⅱ", "Ⅲ", "不详", "Ⅰ", "Ⅱ", "Ⅲ", "不详"],
            "BLBMI": [15.06, 24.0, 30.0, 43.26, 20.0, 25.0, 27.0, 31.0],
        }
    )


def test_m14b_config_locked_contract_and_sha() -> None:
    config, sha = load_m14b_config(CONFIG_PATH)
    config2, sha2 = _load_again(CONFIG_PATH)
    assert config == config2 and sha == sha2
    assert sha == "d495b7557f5c293c5981e3ad6f39b8c672b3ba2ff0efbb650e3563e313d1ec7f"
    assert config["milestone"] == "M14B"
    assert config["starting_checkpoint"] == "50fa687934c8d3f3f1b021e69ff56a07c123691b"
    assert tuple(p["candidate_id"] for p in config["candidate_panel"]) == PANEL_ORDER
    assert len(config["candidate_panel"]) == 13
    assert set(TRANSFER_CANDIDATES) == set(TRANSFER_TO_CONTROL)
    assert config["shared_representation"]["features"] == list(COMMON_FEATURES)
    assert config["shared_representation"]["extended_representation_admitted"] is False
    assert config["e10_source"]["primary_cutoff"] == "20250530"
    assert config["e10_source"]["sensitivity_cutoff"] == "20240330"
    assert config["e10_source"]["origin"] == "treatment_start"
    assert config["e10_source"]["landmark_day"] == 99
    assert config["resource_policy"]["initial_campaign_wall_budget_seconds"] == 3600
    assert config["resource_policy"]["max_total_compute_threads"] == 4
    assert config["resource_policy"]["process_tree_memory_target_gib"] == 2.0
    assert config["resource_policy"]["hard_process_tree_ceiling_gib"] == 10.0
    assert config["evaluation"]["bootstrap"]["n_resamples"] == 2000
    assert config["evaluation"]["bootstrap"]["seed"] == 3201
    assert tuple(config["scenarios"]["frozen_robustness"]) == tuple(
        s for s in ALL_SCENARIOS if s.startswith(("S0", "K01_"))
    )
    assert len(config["scenarios"]["schedule"]) == 7
    assert len(config["scenarios"]["feature_block_dropout"]) == 6
    assert tuple(config["expected_deliverables"]) == EXPECTED_DELIVERABLES
    integ = config["integrity_requirements"]
    assert len(integ["preserved_tracked_files_sha256"]) >= 500
    assert len(integ["raw_csv_files_sha256"]) == 19
    assert len(integ["m14a_reports_sha256"]) == 9
    assert len(integ["private_reference_artifacts_sha256"]) == 4
    # Config file is canonical JSON.
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    canonical = json.dumps(json.loads(raw), indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert raw == canonical


@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c["candidate_panel"][0].__setitem__("candidate_id", "BAD"),
        lambda c: c["candidate_panel"][3].__setitem__("matched_control", "ENS_R_CTRL_COX20"),
        lambda c: c["shared_representation"].__setitem__("features", list(reversed(COMMON_FEATURES))),
        lambda c: c["shared_representation"].__setitem__("extended_representation_admitted", True),
        lambda c: c["resource_policy"].__setitem__("initial_campaign_wall_budget_seconds", 7200),
        lambda c: c["evaluation"]["stage_c1_rules"]["clean_route"].__setitem__("clean_delta_vs_k03_min", 0.0005),
        lambda c: c["evaluation"]["bootstrap"].__setitem__("seed", 1),
        lambda c: c["decision_contract"]["allowed_stop_conditions"].append("M14B_EXTRA"),
        lambda c: c["expected_deliverables"].pop(),
        lambda c: c["scope_and_constraints"].__setitem__("use_e10_only", False),
        lambda c: c["e10_source"].__setitem__("primary_cutoff", "20240330"),
        lambda c: c["external_models"]["E_COX"].__setitem__("penalizer", 0.01),
        lambda c: c["external_models"]["E_XGB"]["model_params"].__setitem__("eta", 0.1),
        lambda c: c["scenarios"].__setitem__("outcomes_unchanged", False),
    ],
)
def test_m14b_config_rejects_tampering(mutator) -> None:
    config, _ = load_m14b_config(CONFIG_PATH)
    tampered = copy.deepcopy(config)
    mutator(tampered)
    with pytest.raises(M14BConfigError):
        validate_m14b_config(tampered)


def test_registry_common_mapping_and_diagnostic() -> None:
    raw = _minimal_registry_frame()
    out = build_registry_common_raw(raw)
    assert list(out.columns) == list(COMMON_FEATURES)
    assert out["age_group_common"].tolist()[0] == 1.0
    assert out["age_group_common"].tolist()[2] == 4.0  # age group 5 collapsed
    assert np.isnan(out["age_group_common"].tolist()[3])
    assert out["ecog_impaired_common"].tolist()[:2] == [0.0, 1.0]
    assert out["ecog_impaired_common"].tolist()[2] == 1.0  # grade 2 collapsed to impaired
    assert np.isnan(out["ecog_impaired_common"].tolist()[3])
    assert out["grade_ordinal_common"].tolist()[:3] == [1.0, 3.0, 3.0]  # grade 4 collapsed to 3
    assert np.isnan(out["grade_ordinal_common"].tolist()[3])
    assert out["grade_unknown_common"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert out["bmi_common"].tolist()[:2] == [20.0, 45.0]

    diag = build_registry_common_raw(raw, unsupported_as_missing_diagnostic=True)
    assert np.isnan(diag["age_group_common"].tolist()[2])
    assert not np.isnan(diag["ecog_impaired_common"].tolist()[0])
    assert bool(np.isnan(diag["ecog_impaired_common"].tolist()[2]))
    assert bool(np.isnan(diag["grade_ordinal_common"].tolist()[2]))
    assert bool(np.isnan(diag["bmi_common"].tolist()[1]))  # beyond external bounds
    # Grade 4 remains a documented known grade even when excluded from ordinal support.
    assert diag["grade_unknown_common"].tolist()[2] == 0.0


def test_registry_common_mapping_rejects_invalid_codes() -> None:
    raw = _minimal_registry_frame()
    raw.loc[0, "age_group"] = 9.0
    with pytest.raises(CommonFeatureError):
        build_registry_common_raw(raw)
    raw = _minimal_registry_frame()
    raw.loc[0, "histologic_grade_ordinal"] = 2.0
    raw.loc[0, "histologic_grade_unknown"] = 1.0
    with pytest.raises(CommonFeatureError):
        build_registry_common_raw(raw)
    raw = _minimal_registry_frame()
    raw["ecog_baseline"] = raw["ecog_baseline"].astype(object)
    raw.loc[0, "ecog_baseline"] = True
    with pytest.raises(CommonFeatureError):
        build_registry_common_raw(raw)


def test_e10_common_mapping_boundaries_and_unknown() -> None:
    e10 = _minimal_e10_frame()
    out = build_e10_common_raw(e10)
    assert list(out.columns) == list(COMMON_FEATURES)
    # AGE boundaries: <50,50-<60,60-<70,70-<80,>=80 collapsed to 4
    assert out["age_group_common"].tolist() == [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0]
    assert out["ecog_impaired_common"].tolist() == [0.0, 1.0] * 4
    assert out["grade_ordinal_common"].tolist()[:3] == [1.0, 2.0, 3.0]
    assert np.isnan(out["grade_ordinal_common"].tolist()[3])
    assert out["grade_unknown_common"].tolist() == [0.0, 0.0, 0.0, 1.0] * 2
    assert out["bmi_common"].tolist()[0] == 15.06
    assert out["bmi_common"].tolist()[3] == 43.26

    bad = e10.copy()
    bad.loc[0, "MHTOPGR"] = "UNEXPECTED_LABEL"
    with pytest.raises(CommonFeatureError):
        build_e10_common_raw(bad)
    bad2 = e10.copy()
    bad2.loc[0, "AGE"] = np.nan
    with pytest.raises(CommonFeatureError):
        build_e10_common_raw(bad2)
    bad3 = e10.copy()
    bad3.loc[0, "BLBMI"] = -1.0
    with pytest.raises(CommonFeatureError):
        build_e10_common_raw(bad3)


def test_common_preprocessor_fold_local_median_and_bmi_clip() -> None:
    train = pd.DataFrame(
        {
            "age_group_common": [1.0, 2.0, np.nan, 3.0],
            "ecog_impaired_common": [0.0, 1.0, 0.0, np.nan],
            "grade_ordinal_common": [1.0, 2.0, 2.0, 3.0],
            "grade_unknown_common": [0.0, 1.0, 0.0, 0.0],
            "bmi_common": [10.0, 20.0, 100.0, 30.0],
        }
    )
    pre = CommonFeaturePreprocessor().fit(train)
    desc = pre.describe()
    assert desc["training_medians"]["age_group_common"] == 2.0
    assert desc["training_medians"]["ecog_impaired_common"] == 0.0
    assert desc["training_medians"]["bmi_common"] == 25.0  # clip 10->15.06,100->43.26 -> median 25.0
    val = pd.DataFrame(
        {
            "age_group_common": [np.nan, 4.0],
            "ecog_impaired_common": [np.nan, 1.0],
            "grade_ordinal_common": [3.0, 2.0],
            "grade_unknown_common": [0.0, 0.0],
            "bmi_common": [100.0, np.nan],
        }
    )
    transformed = pre.transform(val)
    assert transformed["age_group_common"].tolist()[0] == 2.0  # train median, not val median
    assert transformed["ecog_impaired_common"].tolist()[0] == 0.0
    assert transformed["bmi_common"].tolist()[0] == 43.26  # clipped upper
    assert transformed["bmi_common"].tolist()[1] == 25.0  # train median
    assert np.isfinite(transformed.to_numpy(dtype=float)).all()
    with pytest.raises(CommonFeatureError):
        pre.transform(val[list(reversed(COMMON_FEATURES))])
    with pytest.raises(CommonFeatureError):
        pre.fit(train)  # cannot refit same instance
    unfitted = CommonFeaturePreprocessor()
    with pytest.raises(CommonFeatureError):
        unfitted.transform(val)


def test_common_support_diagnostics_synthetic_counts() -> None:
    registry = _minimal_registry_frame()
    e10 = _minimal_e10_frame()
    out = build_common_support_diagnostics(registry_raw_m5_frame=registry, e10_landmark_adsl=e10)
    assert out["registry_development_patients"] == 4
    assert out["e10_landmark_patients"] == 8
    fb = out["support_by_feature"]
    assert fb["age_group_common"]["registry_unsupported_category_5_count"] == 1
    assert fb["ecog_impaired_common"]["registry_grades_beyond_external_support_2_3_4_count"] == 1
    assert fb["grade_ordinal_common"]["registry_grade_4_count"] == 1
    assert fb["bmi_common"]["registry_below_lower_bound_count"] == 0
    assert fb["bmi_common"]["registry_above_upper_bound_count"] == 1
    assert out["extended_representation_decision"]["admitted"] is False


def test_prior_center_transfer_formula_and_unit_equivalence() -> None:
    external_cox = SimpleNamespace(
        feature_columns=COMMON_FEATURES,
        beta_raw=np.array([0.2, -0.4, 0.1, 0.05, -0.02], dtype=float),
        beta_std=np.array([0.3, -0.5, 0.15, 0.07, -0.03], dtype=float),
        feature_std=np.array([1.5, 1.25, 1.5, 1.4, 1.5], dtype=float),
    )
    model = SimpleNamespace(e_cox=external_cox)
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(50, len(COMMON_FEATURES))), columns=list(COMMON_FEATURES))
    prior, meta = _prior_center_transfer(X, model)
    sd_reg = X.to_numpy(dtype=float).std(axis=0, ddof=1)
    expected = 0.5 * external_cox.beta_raw * sd_reg
    got = np.array([prior[c] for c in COMMON_FEATURES])
    assert np.allclose(got, expected, atol=1e-15)
    assert meta["max_abs_unit_equivalence_difference"] <= 1e-12
    assert meta["feature_coding_units_verified_identical"] is True
    bad = SimpleNamespace(e_cox=SimpleNamespace(**{**external_cox.__dict__, "feature_columns": tuple(reversed(COMMON_FEATURES))}))
    with pytest.raises(Exception):
        _prior_center_transfer(X, bad)
