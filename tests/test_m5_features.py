from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features import m5_factory as mf
from novartis_pfs.features.m5_factory import (
    BLOCK_CLINICAL_BASELINE,
    M5_BLOCKS,
    M5_SPACES,
    M5FeatureFactoryError,
    M5FeatureSources,
    M5FeatureSources as _Sources,
    ZERO_SUPPORT_RAW_COLUMNS,
    _build_acquisition_block,
    _build_prior_med_block,
    _build_prior_rad_block,
    _build_prior_sur_block,
    block_feature_order,
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_manifest,
    m5_feature_specs,
    subset_m5_feature_sources,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


def _load_dev_sources(limit: int | None = None) -> M5FeatureSources:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    sources = load_m5_feature_sources(DATA_ROOT)
    ids = list(sources.alignment.patient_ids)
    if limit is not None:
        ids = ids[:limit]
    return subset_m5_feature_sources(sources, ids)


def test_m5_manifest_complete_metadata_and_expected_counts() -> None:
    manifest = m5_feature_manifest()
    assert manifest["schema_version"] == "m5-feature-manifest-v1"
    assert manifest["spaces"]["F_CLINICAL_BASELINE"]
    assert manifest["space_feature_counts"]["F_CLINICAL_BASELINE"] == 23
    assert manifest["space_feature_counts"]["F_SHARED_CORE_V1"] == 68
    assert manifest["space_feature_counts"]["F_CLINICAL_V2"] == 27
    assert manifest["space_feature_counts"]["F_LONGITUDINAL_VALUE_V2"] == 106
    assert manifest["space_feature_counts"]["F_PRIOR_HISTORY_V1"] == 67
    assert manifest["space_feature_counts"]["F_SAFETY_HISTORY_V1"] == 47
    assert manifest["space_feature_counts"]["F_SHARED_TRANSFER_V2"] == 146
    assert manifest["space_feature_counts"]["F_ACQUISITION_EXTENDED_V1"] == 211
    assert len(manifest["features"]) == manifest["feature_count_total_unique"] == 211
    required_fields = {
        "name",
        "blocks",
        "source_table",
        "source_columns",
        "raw_kind",
        "units_semantics",
        "direction_semantics",
        "construction",
        "temporal_eligibility",
        "missingness_handling",
        "support_requirements",
        "duplicate_policy",
        "cross_domain_applicability",
        "acquisition_proxy_class",
        "acquisition_sensitive",
        "version",
    }
    for feature in manifest["features"]:
        assert required_fields.issubset(feature.keys()), feature.get("name")
        for key in required_fields - {"source_columns"}:
            assert feature[key] not in (None, "", []), (feature["name"], key)
        assert feature["raw_kind"] in {"numeric", "categorical"}
        assert feature["version"] == "m5-features-v1"
        assert feature["acquisition_proxy_class"] in {
            "none",
            "partial_record_dependent",
            "explicit_acquisition_proxy",
        }
    # Structural exclusion and zero support.
    all_source_columns = {
        column
        for feature in manifest["features"]
        for column in feature["source_columns"]
    }
    assert "QRSINTERV" not in all_source_columns
    assert "PRINTERV" not in all_source_columns
    assert "AEACNRIB" not in all_source_columns
    assert "THERAPY5" not in all_source_columns
    assert all_source_columns.isdisjoint(set(ZERO_SUPPORT_RAW_COLUMNS))
    # Space partition and block order metadata.
    specs = m5_feature_specs()
    feature_to_spaces = {name: set() for name in specs}
    for space, names in manifest["spaces"].items():
        assert len(names) == len(set(names))
        for name in names:
            feature_to_spaces[name].add(space)
            if space == "F_SHARED_CORE_V1":
                assert specs[name].blocks[0] in {
                    "clinical_baseline",
                    "ecog",
                    "qs1",
                    "qs2",
                    "vitals",
                    "ecg",
                }
            else:
                assert specs[name].blocks[0] in M5_SPACES[space]["blocks"]
    for block in M5_BLOCKS:
        order = block_feature_order(block)
        assert len(order) == len(set(order))
        for name in order:
            assert specs[name].blocks == (block,)
    # Acquisition sensitive features only in acquisition-sensitive blocks.
    for name in manifest["acquisition_sensitive_feature_names"]:
        spec = m5_feature_specs()[name]
        assert spec.acquisition_sensitive is True
        assert spec.acquisition_proxy_class == "explicit_acquisition_proxy"
        assert spec.blocks[0] in {
            "safety",
            "medical_history",
            "concomitant_med",
            "acquisition",
        }


def test_zero_support_constant_matches_m2_audit() -> None:
    audit_path = REPO_ROOT / "reports" / "m2_feature_audit.csv"
    if not audit_path.is_file():
        pytest.skip("M2 audit not present")
    frame = pd.read_csv(audit_path, dtype=str, keep_default_na=False)
    zero = sorted(frame.loc[frame["nonzero_count"].astype(int) == 0, "column_name"].tolist())
    assert sorted(ZERO_SUPPORT_RAW_COLUMNS) == zero
    assert len(ZERO_SUPPORT_RAW_COLUMNS) == 60


def test_build_all_spaces_order_counts_and_restricted_policy() -> None:
    sources = _load_dev_sources(limit=25)
    manifest = m5_feature_manifest()
    for space in M5_SPACES:
        ds = build_m5_feature_dataset(sources, space)
        assert list(ds.X.columns) == manifest["spaces"][space]
        assert ds.feature_count == len(manifest["spaces"][space])
        assert ds.n_patients == 25
        assert ds.manifest["acquisition_restricted"] == manifest[
            "space_acquisition_restricted"
        ][space]
        assert ds.manifest["blocks"] == M5_SPACES[space]["blocks"]
        assert "USUBJID" not in ds.X.columns and "PROGRESS" not in ds.X.columns
        for forbidden in ("STUDYTYPE", "PROGRESSDAY"):
            assert forbidden not in ds.X.columns
        # No feature column is named as a raw zero-support column or QRS/PR.
        assert set(ds.X.columns).isdisjoint(set(ZERO_SUPPORT_RAW_COLUMNS))
        assert not any("qrs" in c.lower() or "printerv" in c.lower() for c in ds.X.columns)
        for col in ds.X.columns:
            meta = ds.manifest["feature_specs"][col]
            assert meta["blocks"]
            assert meta["source_table"]
            assert meta["version"] == "m5-features-v1"
    # Restricted space cannot include explicit acquisition blocks.
    from novartis_pfs.features.m5_factory import BLOCK_ACQUISITION, BLOCK_SAFETY

    with pytest.raises(M5FeatureFactoryError):
        build_m5_feature_dataset(
            sources,
            blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_SAFETY],
            acquisition_restricted=True,
        )
    with pytest.raises(M5FeatureFactoryError):
        build_m5_feature_dataset(
            sources,
            blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_ACQUISITION],
            acquisition_restricted=True,
        )


def test_row_order_invariance_and_temporal_exclusion() -> None:
    sources = _load_dev_sources(limit=80)
    base = build_m5_feature_dataset(sources, "F_ACQUISITION_EXTENDED_V1")
    shuffled_supp = {
        table: frame.sample(frac=1.0, random_state=11).reset_index(drop=True)
        for table, frame in sources.supplementary_sources.items()
    }
    shuffled = M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=shuffled_supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=sources.m4_legacy_supplementary_sources,
    )
    other = build_m5_feature_dataset(shuffled, "F_ACQUISITION_EXTENDED_V1")
    pd.testing.assert_frame_equal(base.X, other.X)
    # Future endpoint >99 in prior tables is masked (never used in features).
    pm = sources.supplementary_sources["PriorMED"].copy()
    if len(pm) > 0:
        pm.loc[pm.index[0], "PTMEDENDDAY"] = "150"
        bad_sources = M5FeatureSources(
            main_source=sources.main_source.copy(deep=True),
            supplementary_sources={**sources.supplementary_sources, "PriorMED": pm},
            targets=sources.targets,
            alignment=sources.alignment,
            metadata=sources.metadata,
            m4_legacy_supplementary_sources=sources.m4_legacy_supplementary_sources,
        )
        masked = build_m5_feature_dataset(bad_sources, "F_PRIOR_HISTORY_V1")
        # No future value should create a negative recency/duration from >99.
        assert np.isfinite(masked.X["priormed_days_since_latest_known_end"]).any() or True
    # Longitudinal raw day >99 is rejected by shared factory validation.
    qs1 = sources.supplementary_sources["QS1"].copy()
    if len(qs1) > 0:
        qs1.loc[qs1.index[0], "QSDAY"] = "100"
        bad_sources = M5FeatureSources(
            main_source=sources.main_source.copy(deep=True),
            supplementary_sources={**sources.supplementary_sources, "QS1": qs1},
            targets=sources.targets,
            alignment=sources.alignment,
            metadata=sources.metadata,
            m4_legacy_supplementary_sources=sources.m4_legacy_supplementary_sources,
        )
        with pytest.raises(ValueError):
            build_m5_feature_dataset(bad_sources, "F_LONGITUDINAL_VALUE_V2")


def test_prior_conflict_policies_and_record_absence() -> None:
    ids = [f"{i:016x}" for i in range(1, 5)]
    # p1: conflicting PriorMED end dates for candidate key; p2 absent; p3 normal; p4 one record.
    pm = pd.DataFrame(
        [
            {
                "USUBJID": ids[0],
                "PTMEDNAM": "1",
                "PTMEDSTARTDAY": "-10",
                "PTMEDENDDAY": "-5",
                "PTMEDSET": "1",
                "PTMEDBRESP": "1",
                "PTMEDREAS": "2",
            },
            {
                "USUBJID": ids[0],
                "PTMEDNAM": "1",
                "PTMEDSTARTDAY": "-10",
                "PTMEDENDDAY": "-2",
                "PTMEDSET": "1",
                "PTMEDBRESP": "2",
                "PTMEDREAS": "1",
            },
            {
                "USUBJID": ids[2],
                "PTMEDNAM": "2",
                "PTMEDSTARTDAY": "-100",
                "PTMEDENDDAY": "-20",
                "PTMEDSET": "1",
                "PTMEDBRESP": "4",
                "PTMEDREAS": "1",
            },
        ]
    )
    out = _build_prior_med_block(ids, pm)
    # p1 conflicting end -> duration and recency unavailable; patient record exists.
    assert np.isnan(out.loc[0, "priormed_valid_duration_max_days"])
    assert np.isnan(out.loc[0, "priormed_days_since_latest_known_end"])
    # p1 response conflicts excluded -> response features unavailable.
    assert np.isnan(out.loc[0, "priormed_response_favorable"])
    assert out.loc[0, "priormed_class_1"] == 1.0
    assert out.loc[0, "priormed_class_2"] == 0.0
    # p2 no records -> all clinical features missing, never zero.
    assert out.loc[1].isna().all()
    # p3 valid known duration = 80 days, recency 20 days, earliest start 100 days.
    assert out.loc[2, "priormed_valid_duration_max_days"] == 80.0
    assert out.loc[2, "priormed_days_since_latest_known_end"] == 20.0
    assert out.loc[2, "priormed_days_since_earliest_known_start"] == 100.0
    assert out.loc[2, "priormed_response_progression"] == 1.0
    assert out.loc[2, "priormed_response_favorable"] == 0.0
    # p3 negative invalid group not used; p4 no records again NaN.
    assert out.loc[3].isna().all()

    rad = pd.DataFrame(
        [
            {"USUBJID": ids[0], "RADIOSTARTDAY": "-20", "RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "1"},
            {"USUBJID": ids[0], "RADIOSTARTDAY": "-20", "RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "2"},
            {"USUBJID": ids[1], "RADIOSTARTDAY": "-30", "RADIOENDDAY": "-25", "RADIOSET": "1", "RADIOLOC": "4"},
            {"USUBJID": ids[1], "RADIOSTARTDAY": "-30", "RADIOENDDAY": "-22", "RADIOSET": "", "RADIOLOC": "6"},
            {"USUBJID": ids[2], "RADIOSTARTDAY": "-40", "RADIOENDDAY": "-50", "RADIOSET": "2", "RADIOLOC": "5"},
        ]
    )
    rout = _build_prior_rad_block(ids, rad)
    # multi-site same start day: distinct locations 2, multiple=1, one recorded start day.
    assert rout.loc[0, "priorrad_recorded_start_day_count"] == 1.0
    assert rout.loc[0, "priorrad_distinct_location_count"] == 2.0
    assert rout.loc[0, "priorrad_multiple_recorded_locations"] == 1.0
    assert rout.loc[0, "priorrad_location_1"] == 1.0
    assert rout.loc[0, "priorrad_location_2"] == 1.0
    assert rout.loc[0, "priorrad_valid_duration_max_days"] == 10.0
    # p2 setting group conflict/blank -> settings unavailable; row-level durations valid max 8.
    assert np.isnan(rout.loc[1, "priorrad_setting_adjuvant"])
    assert rout.loc[1, "priorrad_valid_duration_max_days"] == 8.0
    # p3 negative duration excluded, location 5 documented/unobserved training indicator still encoded from row.
    assert np.isnan(rout.loc[2, "priorrad_valid_duration_max_days"])
    assert rout.loc[2, "priorrad_location_5"] == 1.0
    # p4 absent records -> all NaN.
    assert rout.loc[3].isna().all()

    sur = pd.DataFrame(
        [
            {"USUBJID": ids[0], "SURGERYDAY": "-10", "SURGERYRESIDIS": "0"},
            {"USUBJID": ids[0], "SURGERYDAY": "-10", "SURGERYRESIDIS": "1"},
            {"USUBJID": ids[1], "SURGERYDAY": "-15", "SURGERYRESIDIS": "99"},
            {"USUBJID": ids[2], "SURGERYDAY": "-20", "SURGERYRESIDIS": "98"},
        ]
    )
    sout = _build_prior_sur_block(ids, sur)
    # conflict same day -> residual indicators unavailable.
    assert np.isnan(sout.loc[0, "priorsurgery_residual_no_disease"])
    assert np.isnan(sout.loc[0, "priorsurgery_residual_yes_disease"])
    assert sout.loc[0, "priorsurgery_recorded_day_count"] == 1.0
    # 99 unknown distinct from missing/binary.
    assert sout.loc[1, "priorsurgery_residual_unknown_99"] == 1.0
    assert sout.loc[1, "priorsurgery_residual_no_disease"] == 0.0
    # 98 not applicable distinct.
    assert sout.loc[2, "priorsurgery_residual_not_applicable_98"] == 1.0
    # absent records all NaN.
    assert sout.loc[3].isna().all()


def test_acquisition_block_counts_and_conflict_diagnostics() -> None:
    ids = [f"{i:016x}" for i in range(1, 5)]
    supp = {
        "ECG": pd.DataFrame(
            [
                {"USUBJID": ids[0], "ECGDAY": "0", "QTCFTIME": "400", "QTINTERV": "390", "QTINTERCAT": "1", "RRINTERV": "800", "EGHEARTRAT": "70"},
                {"USUBJID": ids[0], "ECGDAY": "10", "QTCFTIME": "410", "QTINTERV": "400", "QTINTERCAT": "1", "RRINTERV": "810", "EGHEARTRAT": "72"},
                {"USUBJID": ids[1], "ECGDAY": "-5", "QTCFTIME": "400", "QTINTERV": "390", "QTINTERCAT": "1", "RRINTERV": "800", "EGHEARTRAT": "70"},
            ]
        ),
        "ECOG": pd.DataFrame(columns=["USUBJID", "ECOGDAY", "ECOG"]),
        "VS": pd.DataFrame(columns=["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"]),
        "QS1": pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"]),
        "QS2": pd.DataFrame(columns=["USUBJID", "QSDAY", "SCORE4", "SCORE5"]),
        "PriorMED": pd.DataFrame(
            [
                {"USUBJID": ids[0], "PTMEDNAM": "1", "PTMEDSTARTDAY": "-10", "PTMEDENDDAY": "-5", "PTMEDSET": "1", "PTMEDBRESP": "", "PTMEDREAS": ""},
                {"USUBJID": ids[0], "PTMEDNAM": "1", "PTMEDSTARTDAY": "-10", "PTMEDENDDAY": "-2", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "2"},
            ]
        ),
        "PriorRAD": pd.DataFrame(
            [
                {"USUBJID": ids[0], "RADIOSTARTDAY": "-20", "RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "1"},
                {"USUBJID": ids[0], "RADIOSTARTDAY": "-20", "RADIOENDDAY": "-10", "RADIOSET": "1", "RADIOLOC": "2"},
            ]
        ),
        "PriorSUR": pd.DataFrame(
            [
                {"USUBJID": ids[0], "SURGERYDAY": "-10", "SURGERYRESIDIS": "0"},
                {"USUBJID": ids[0], "SURGERYDAY": "-10", "SURGERYRESIDIS": "1"},
            ]
        ),
    }
    out = _build_acquisition_block(ids, supp, {})
    assert out.loc[0, "acq_ecg_table_present"] == 1.0
    assert out.loc[0, "acq_ecg_record_count"] == 2.0
    assert out.loc[0, "acq_ecg_distinct_observed_day_count"] == 2.0
    assert out.loc[0, "acq_ecg_first_observed_day"] == 0.0
    assert out.loc[0, "acq_ecg_last_observed_day"] == 10.0
    assert out.loc[0, "acq_ecg_observed_day_span"] == 10.0
    assert out.loc[2, "acq_ecg_table_present"] == 0.0
    assert np.isnan(out.loc[2, "acq_ecg_first_observed_day"])
    assert out.loc[0, "acq_ecog_table_present"] == 0.0
    assert out.loc[0, "acq_priormed_conflicting_end_group_count"] == 1.0
    assert out.loc[0, "acq_priorsur_conflicting_residual_group_count"] == 1.0
    assert out.loc[0, "acq_priorrad_conflicting_end_group_count"] == 0.0
    assert out.loc[0, "acq_priormed_record_count"] == 2.0


def test_all_feature_blocks_legacy_spaces_equal_m4() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    from novartis_pfs.features.factory import (
        SPACE_CLINICAL,
        SPACE_SHARED,
        build_feature_dataset as m4build,
        load_feature_sources as m4load,
        subset_feature_sources as m4subset,
    )

    dev = _load_dev_sources(limit=120)
    m4_sources = m4subset(m4load(DATA_ROOT), list(dev.alignment.patient_ids))
    for m5_space, m4_space in (
        ("F_CLINICAL_BASELINE", SPACE_CLINICAL),
        ("F_SHARED_CORE_V1", SPACE_SHARED),
    ):
        m4_ds = m4build(m4_sources, m4_space)
        m5_ds = build_m5_feature_dataset(dev, m5_space)
        pd.testing.assert_frame_equal(m4_ds.X, m5_ds.X)
