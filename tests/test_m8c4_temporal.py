from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.m8c4_schedule import (
    M8C4ScheduleError,
    apply_schedule_stress,
    schedule_stress_catalog,
)
from novartis_pfs.features.m8c4_temporal import (
    ALL_HARMONIZED_COLUMNS,
    ECOG_HARMONIZED_COLUMNS,
    QOL_HARMONIZED_COLUMNS,
    SECONDARY_VITALS_COLUMNS,
    WEIGHT_HARMONIZED_COLUMNS,
    M8C4TemporalError,
    _parse_finite_points,
    _rate_pct_per_28d,
    apply_fold_support_filter,
    build_harmonized_temporal_features,
    select_baseline_point,
    select_recent_baseline_point,
    select_window_point,
    temporal_feature_specs,
)
from novartis_pfs.modeling.m8c4_runner import (
    EXPECTED_REPRESENTATION_IDS,
    EXPECTED_SCHEDULE_IDS,
    _build_representation_cache,
    _prepare_m8c4_context,
    load_m8c4_config,
    run_stage_a_verification_m8c4,
    verify_protected_artifacts,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard, LeakageError

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m8c4_temporal_harmonization.json"
DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def m8c4_bundle():
    config, sha, specs = load_m8c4_config(CONFIG_PATH)
    context = _prepare_m8c4_context(data_root=DATA_ROOT, config=config)
    reps = _build_representation_cache(config=config, context=context)
    return config, sha, specs, context, reps


def test_config_is_locked_and_panel_is_bounded() -> None:
    assert CONFIG_PATH.is_file()
    raw = CONFIG_PATH.read_bytes()
    config, sha, specs = load_m8c4_config(CONFIG_PATH)
    assert sha == hashlib.sha256(raw).hexdigest()
    assert sha == "23d77c605440dc88b5087f71097a66b0ead585102f92525b4cd14735a300e717"
    assert config["starting_checkpoint"] == "1303e5e6f102c6c045d041499a338127dca25e24"
    assert config["schema_version"] == "m8c4-temporal-harmonization-config-v1"
    assert config["milestone"] == "M8C.4"
    assert set(config["representations"]) == set(EXPECTED_REPRESENTATION_IDS)
    assert len(config["representations"]) == 10
    assert len(specs) == 23
    assert len([sp for sp in specs.values() if sp.source == "m8c4_local_fit"]) == 20
    assert len(config["matched_representation_pairs"]) == 8
    assert len(config["supplementary_representation_pairs"]) == 4
    assert [s["scenario_id"] for s in config["schedule_stress"]["scenarios"]] == list(EXPECTED_SCHEDULE_IDS)
    assert config["temporal_harmonization"]["support_rule"]["min_fold_training_nonmissing"] == 100
    assert config["temporal_harmonization"]["weight_rate_minimum_time_separation_days"] == 14.0
    assert config["stage_b_screening"]["matched_rule"]["min_clean_improvement"] == 0.003
    assert config["stage_b_screening"]["matched_rule"]["min_schedule_stress_mean_improvement"] == 0.005
    assert config["stage_b_screening"]["matched_rule"]["max_clean_degradation_for_schedule_route"] == 0.003
    assert len(config["robustness"]["scenarios_evaluated"]) == 13
    # Matched pairs compare harmonized vs legacy at identical locked model kind.
    for pair in config["matched_representation_pairs"]:
        h, l = specs[pair["harmonized_candidate"]], specs[pair["legacy_candidate"]]
        assert h.model_kind == l.model_kind == pair["model_kind"]
        assert config["representations"][h.representation_id]["kind"] == "harmonized"
        assert config["representations"][l.representation_id]["kind"] == "m5_legacy"
        assert h.model_config_id == l.model_config_id
    # Locked model parameters exactly match K02 and K03-XGB component configs.
    assert config["models"]["xgboost_aft_k02_fixed"]["params"]["min_child_weight"] == 5.0
    assert config["models"]["xgboost_cox_k03_component_fixed"]["params"]["min_child_weight"] == 10.0
    assert config["models"]["xgboost_cox_k03_component_fixed"]["params"]["reg_lambda"] == 10.0
    # Optional Family C / timing-uncertainty weighted ranking not reintroduced.
    assert "pair_weighting" not in json.dumps(config)
    assert config["integrity_requirements"]["no_kaggle_notebook_generation"] is True
    assert config["integrity_requirements"]["no_m9_advancement"] is True


def test_exact_temporal_boundaries_ties_missing_and_post99() -> None:
    pts = [(-100.0, 3.0), (-1.0, 2.0), (0.0, 1.0), (5.0, 4.0)]
    assert select_baseline_point(pts) == (0.0, 1.0)
    assert select_baseline_point([(-5.0, 2.0)]) == (-5.0, 2.0)
    assert np.isnan(select_baseline_point([])[0])
    assert select_window_point(
        [(13.0, 9.0), (14.0, 1.0), (28.0, 2.0), (42.0, 3.0), (43.0, 8.0)],
        lower=14.0, upper=42.0, anchor=28.0,
    ) == (28.0, 2.0)
    # Equal distance tie chooses earlier day deterministically.
    assert select_window_point(
        [(14.0, 1.0), (42.0, 3.0)], lower=14.0, upper=42.0, anchor=28.0
    ) == (14.0, 1.0)
    assert select_window_point(
        [(70.0, 7.0), (99.0, 9.0)], lower=70.0, upper=99.0, anchor=84.5
    ) == (70.0, 7.0)
    missing = select_window_point(
        [(13.0, 1.0), (43.0, 2.0), (100.0, 3.0)], lower=14.0, upper=42.0, anchor=28.0
    )
    assert np.isnan(missing[0]) and np.isnan(missing[1])
    assert select_recent_baseline_point([(-40.0, 5.0), (-28.0, 1.0), (0.0, 2.0)]) == (0.0, 2.0)
    # Weight observed rate formula and minimum separation.
    assert _rate_pct_per_28d(baseline=70.0, followup=77.0, baseline_day=0.0, followup_day=28.0) == pytest.approx(10.0)
    assert np.isnan(_rate_pct_per_28d(baseline=70.0, followup=71.0, baseline_day=0.0, followup_day=13.9))
    assert np.isnan(_rate_pct_per_28d(baseline=0.0, followup=1.0, baseline_day=0.0, followup_day=28.0))
    # Raw Day-100 observation is rejected; no post-Day-99 access.
    with pytest.raises(M8C4TemporalError):
        _parse_finite_points(
            pd.DataFrame({"USUBJID": ["P1"], "ECOGDAY": ["100"], "ECOG": ["1"]}),
            day_col="ECOGDAY", measurement_col="ECOG", aggregation_kind="ordinal_conflict",
            allowed_values={"0", "1", "2", "3", "4"},
        )
    with pytest.raises(M8C4TemporalError):
        _parse_finite_points(
            pd.DataFrame({"USUBJID": ["P1"], "VSTESTDAY": ["not-a-day"], "WEIGHT": ["70"]}),
            day_col="VSTESTDAY", measurement_col="WEIGHT", aggregation_kind="continuous_median",
        )


def test_synthetic_harmonized_features_formulas_missing_and_duplicates() -> None:
    supp = {
        "ECOG": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P1", "P1", "P1", "P2", "P2"],
            "ECOGDAY": ["-5", "0", "28", "56", "84", "0", "28"],
            "ECOG": ["1", "2", "3", "4", "1", "0", "1"],
        }),
        "VS": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P1", "P1", "P2", "P2"],
            "VSTESTDAY": ["0", "28", "56", "98", "0", "80"],
            "WEIGHT": ["70", "77", "70", "63", "80", "72"],
            "HRTRATE": ["70", "72", "75", "80", "60", "65"],
            "SYSBP": ["120", "122", "124", "126", "110", "112"],
            "DIABP": ["80", "81", "82", "84", "70", "72"],
            "HEIGHT": ["170", "170", "170", "170", "165", "165"],
        }),
        "QS1": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P2"],
            "QSDAY": ["0", "90", "90"],
            "SCORE1": ["50", "70", "60"],
            "SCORE2": ["60", "75", "65"],
            "SCORE3": ["30", "20", "25"],
        }),
        "QS2": pd.DataFrame({
            "USUBJID": ["P1", "P1", "P2"],
            "QSDAY": ["0", "90", "90"],
            "SCORE4": ["40", "35", "45"],
            "SCORE5": ["50", "55", "52"],
        }),
    }
    sources = SimpleNamespace(
        supplementary_sources=supp,
        alignment=SimpleNamespace(patient_ids=("P1", "P2")),
    )
    h = build_harmonized_temporal_features(sources, ["P1", "P2"])
    assert list(h.columns) == list(ALL_HARMONIZED_COLUMNS)
    assert set(h.columns) == set(ECOG_HARMONIZED_COLUMNS) | set(WEIGHT_HARMONIZED_COLUMNS) | set(QOL_HARMONIZED_COLUMNS) | set(SECONDARY_VITALS_COLUMNS)
    r = h.iloc[0]
    r2 = h.iloc[1]
    # Baseline/follow-up separation and ECOG trajectory semantics.
    assert r["m8c4_ecog_baseline"] == 2.0
    assert r["m8c4_ecog_w28"] == 3.0 and r["m8c4_ecog_w56"] == 4.0 and r["m8c4_ecog_w84"] == 1.0
    assert r["m8c4_ecog_change_w28"] == 1.0 and r["m8c4_ecog_change_w56"] == 2.0 and r["m8c4_ecog_change_w84"] == -1.0
    assert r["m8c4_ecog_early_late_change_delta"] == -3.0
    assert r["m8c4_ecog_worsened_w84"] == 0.0 and r["m8c4_ecog_improved_w84"] == 1.0
    assert r["m8c4_ecog_persistent_worsening"] == 0.0 and r["m8c4_ecog_recovery_after_worsening"] == 1.0
    # Weight relative change and observed rate per 28d (actual day 98 for W84).
    assert r["m8c4_weight_baseline"] == 70.0
    assert r["m8c4_weight_rel_change_pct_w28"] == pytest.approx(10.0)
    assert r["m8c4_weight_rate_pct_per_28d_w28"] == pytest.approx(10.0)
    assert r["m8c4_weight_rel_change_pct_w84"] == pytest.approx(-10.0)
    assert r["m8c4_weight_rate_pct_per_28d_w84"] == pytest.approx(-10.0 * 28.0 / 98.0)
    assert r["m8c4_weight_persistent_loss"] == 0.0 and r["m8c4_weight_persistent_gain"] == 0.0
    assert r["m8c4_qs1_global_health_change_w84"] == 20.0
    assert r["m8c4_qs2_symptoms_change_w84"] == -5.0
    assert r["m8c4_hrtrate_change_w84"] == 10.0
    assert r["m8c4_sysbp_change_w84"] == 6.0 and r["m8c4_diabp_change_w84"] == 4.0
    # Missing W56/W84 for P2 remains NaN; no forward/backward fill.
    assert np.isnan(r2["m8c4_ecog_w56"]) and np.isnan(r2["m8c4_ecog_w84"])
    assert np.isnan(r2["m8c4_ecog_change_w56"]) and np.isnan(r2["m8c4_ecog_persistent_worsening"])
    assert np.isnan(r2["m8c4_qs1_global_health_baseline"])
    assert np.isnan(r2["m8c4_qs1_global_health_change_w84"])
    # P2 baseline day 0, W84 actual day 80 -> observed rate denominator 80.
    assert r2["m8c4_weight_rate_pct_per_28d_w84"] == pytest.approx(-10.0 * 28.0 / 80.0)

    # Duplicate/conflict same-day resolution: ECOG conflict missing, continuous median.
    dup = SimpleNamespace(
        supplementary_sources={
            "ECOG": pd.DataFrame({"USUBJID": ["D1", "D1"], "ECOGDAY": ["0", "0"], "ECOG": ["1", "2"]}),
            "VS": pd.DataFrame({
                "USUBJID": ["D1", "D1"], "VSTESTDAY": ["0", "0"],
                "WEIGHT": ["70", "72"], "HRTRATE": ["70", "70"],
                "SYSBP": ["120", "120"], "DIABP": ["80", "80"], "HEIGHT": ["170", "170"],
            }),
            "QS1": pd.DataFrame({"USUBJID": ["D1"], "QSDAY": ["0"], "SCORE1": ["50"], "SCORE2": ["50"], "SCORE3": ["50"]}),
            "QS2": pd.DataFrame({"USUBJID": ["D1"], "QSDAY": ["0"], "SCORE4": ["50"], "SCORE5": ["50"]}),
        },
        alignment=SimpleNamespace(patient_ids=("D1",)),
    )
    hd = build_harmonized_temporal_features(dup, ["D1"])
    assert np.isnan(hd.iloc[0]["m8c4_ecog_baseline"])
    assert hd.iloc[0]["m8c4_weight_baseline"] == 71.0


def test_row_order_invariance_target_independence_and_feature_metadata(m8c4_bundle) -> None:
    config, _sha, _specs, context, _reps = m8c4_bundle
    from dataclasses import replace
    from novartis_pfs.modeling.types import SurvivalTargets

    sources = context["dev_sources"]
    ids = context["dev_ids"]
    clean = build_harmonized_temporal_features(sources, ids)
    shuffled_supp = {
        table: frame.sample(frac=1.0, random_state=9100 + len(table)).reset_index(drop=True)
        for table, frame in sources.supplementary_sources.items()
    }
    shuffled = build_harmonized_temporal_features(
        replace(sources, supplementary_sources=shuffled_supp), ids
    )
    assert clean.equals(shuffled)
    alt_targets = SurvivalTargets(
        event=np.zeros(len(ids), dtype=int),
        time=np.full(len(ids), 123.0, dtype=float),
    )
    alt = build_harmonized_temporal_features(replace(sources, targets=alt_targets), ids)
    assert clean.equals(alt)
    # Acquisition-proxy / raw-day / window-indicator names must not be features.
    suspicious = ("day", "count", "visit", "window", "available", "acq", "missing")
    assert not [c for c in clean.columns if any(tok in c.lower() for tok in suspicious)]
    specs = temporal_feature_specs()
    assert set(specs) == set(ALL_HARMONIZED_COLUMNS)
    for name, meta in specs.items():
        assert meta["name"] == name
        assert meta["acquisition_sensitive"] is False
        assert meta["acquisition_proxy_class"] == "none"
        assert meta["temporal_eligibility"]
        assert "day <=99" in meta["temporal_eligibility"]
        assert meta["missingness_handling"]
        assert meta["support_requirements"]
    assert config["temporal_harmonization"]["acquisition_proxy_restrictions"]


def test_support_filter_and_fold_isolation() -> None:
    X = pd.DataFrame({
        "good": np.r_[np.arange(120, dtype=float), np.full(30, np.nan)],
        "low_support": np.r_[np.arange(10, dtype=float), np.full(140, np.nan)],
        "constant": np.ones(150, dtype=float),
        "bad_nan": np.full(150, np.nan),
    })
    kinds = {c: "numeric" for c in X.columns}
    res = apply_fold_support_filter(
        X, kinds, minimum_nonmissing=100, minimum_unique_values=2, apply_filter=True
    )
    assert res["selected_columns"] == ["good"]
    assert set(res["dropped_columns"]) == {"low_support", "constant", "bad_nan"}
    assert "nonmissing_below_100" in res["dropped_columns"]["low_support"]
    assert "unique_values_below_2" in res["dropped_columns"]["constant"]
    nofilter = apply_fold_support_filter(
        X, kinds, minimum_nonmissing=100, minimum_unique_values=2, apply_filter=False
    )
    assert nofilter["selected_columns"] == list(X.columns)
    assert nofilter["filter_applied"] is False
    rejected = False
    try:
        FoldIsolationGuard(["A", "B"], protected_ids=["X"], stage="m8c4_test").assert_fit_ids(["A", "X"])
    except LeakageError:
        rejected = True
    assert rejected


def test_schedule_stresses_selection_only_and_reproducible(m8c4_bundle) -> None:
    _config, _sha, _specs, context, _reps = m8c4_bundle
    sources = context["dev_sources"]
    catalog = schedule_stress_catalog()
    assert tuple(catalog) == EXPECTED_SCHEDULE_IDS
    for sid in EXPECTED_SCHEDULE_IDS:
        s1, m1 = apply_schedule_stress(sources, catalog[sid], context="test")
        s2, m2 = apply_schedule_stress(sources, catalog[sid], context="test")
        assert m1 == m2
        for table in s1.supplementary_sources:
            assert s1.supplementary_sources[table].equals(s2.supplementary_sources[table])
        assert s1.main_source.equals(sources.main_source)
        assert np.array_equal(s1.targets.event, sources.targets.event)
        assert np.array_equal(s1.targets.time, sources.targets.time)
        assert tuple(s1.alignment.patient_ids) == tuple(sources.alignment.patient_ids)
        assert m1["no_observation_time_shifted"] is True
        assert m1["no_measurement_invented"] is True
        assert m1["outcomes_unchanged"] is True
        assert m1["total_rows_after"] <= m1["total_rows_before"]
        # Every retained row is an exact existing row (multiplicity-aware subset).
        for table in ("ECOG", "VS", "QS1", "QS2"):
            old = sources.supplementary_sources[table]
            new = s1.supplementary_sources[table]
            old_counter = Counter(tuple(str(x) for x in row) for row in old.itertuples(index=False, name=None))
            new_counter = Counter(tuple(str(x) for x in row) for row in new.itertuples(index=False, name=None))
            assert all(cnt <= old_counter[key] for key, cnt in new_counter.items())
        if sid == "SCHED_COMPLETE_QOL_DROPOUT":
            assert len(s1.supplementary_sources["QS1"]) == 0 and len(s1.supplementary_sources["QS2"]) == 0
            for table in ("ECOG", "VS"):
                assert s1.supplementary_sources[table].equals(sources.supplementary_sources[table])
        if sid in {"SCHED_28D_CADENCE", "SCHED_56D_CADENCE", "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY"}:
            max_days = 0
            for table in ("ECOG", "VS", "QS1", "QS2"):
                frame = s1.supplementary_sources[table]
                if len(frame):
                    day_col = {"ECOG": "ECOGDAY", "VS": "VSTESTDAY", "QS1": "QSDAY", "QS2": "QSDAY"}[table]
                    work = pd.DataFrame({
                        "pid": frame["USUBJID"].astype(str),
                        "day": pd.to_numeric(frame[day_col].astype(str), errors="coerce"),
                    })
                    fu = work.loc[work["day"] > 0.0]
                    if len(fu):
                        max_days = max(max_days, int(fu.groupby("pid")["day"].nunique().max()))
            expected_max = 3 if sid == "SCHED_28D_CADENCE" else (2 if sid == "SCHED_56D_CADENCE" else 1)
            assert max_days <= expected_max
        if sid == "SCHED_MISSING_LATE_FOLLOWUP":
            for table in ("ECOG", "VS", "QS1", "QS2"):
                frame = s1.supplementary_sources[table]
                if len(frame):
                    day_col = {"ECOG": "ECOGDAY", "VS": "VSTESTDAY", "QS1": "QSDAY", "QS2": "QSDAY"}[table]
                    days = pd.to_numeric(frame[day_col].astype(str), errors="coerce")
                    assert not bool(((days >= 70.0) & (days <= 99.0)).any())
    with pytest.raises(M8C4ScheduleError):
        apply_schedule_stress(sources, {"scenario_id": "bad", "kind": "bad"})


def test_stage_a_verification_and_protected_artifacts_pass(m8c4_bundle) -> None:
    config, sha, specs, context, reps = m8c4_bundle
    assert sha == "23d77c605440dc88b5087f71097a66b0ead585102f92525b4cd14735a300e717"
    sa = run_stage_a_verification_m8c4(config=config, context=context, representation_cache=reps)
    assert sa["status"] == "PASS"
    assert sa["outcomes_not_used_for_feature_selection_or_stress_construction"] is True
    assert sa["confirmation_partition_accessed"] is False
    assert sa["hidden_test_data_accessed"] is False
    assert all(block["passed"] for block in sa["checks"].values())
    protected = verify_protected_artifacts()
    assert all(v["unchanged"] for v in protected.values())
    assert len(protected) == 7
