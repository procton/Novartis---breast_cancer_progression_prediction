from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.factory import (
    BASELINE_FEATURE_NAMES,
    FEATURE_SPACES,
    SPACE_CLINICAL,
    SPACE_SHARED,
    FeatureFactoryError,
    FeatureSources,
    build_feature_dataset,
    feature_manifest,
    load_feature_sources,
    subset_feature_sources,
)
from novartis_pfs.modeling.preprocessing import (
    ClinicalPreprocessor,
    PreprocessingConfig,
    PreprocessingError,
    GuardedClinicalPreprocessor,
)
from novartis_pfs.modeling.types import (
    FeatureDataset,
    FoldPartition,
    ModelingDataError,
    PatientAlignment,
    StudyMetadata,
    SurvivalTargets,
    align_predictions_to_ids,
    split_feature_dataset,
    split_fold_partition,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard, LeakageError

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
SYNTHETIC_IDS = [f"{i:016x}" for i in range(1, 6)]


def _source_row(uid: str, **overrides: str) -> dict[str, str]:
    row = {
        "USUBJID": uid,
        "AGEGROUP": "3",
        "MENOSTAT": "2",
        "ETHNIC": "1",
        "STAGEINIT": "4",
        "STAGEBSL": "8",
        "STAGEINITDAY": "-30.0",
        "META": "1",
        "LOC": "1",
        "METALOC1": "1",
        "METALOC2": "0",
        "METALOC3": "0",
        "METALOC4": "0",
        "METALOC5": "0",
        "METALOC6": "0",
        "RECSTATUS1": "0",
        "RECSTATUS2": "1",
        "RECSTATUS3": "0",
        "HISTGRAD": "2",
        "THERAPY1": "0",
        "THERAPY2": "1",
        "THERAPY3": "0",
        "THERAPY4": "0",
    }
    row.update(overrides)
    return row


def _synthetic_sources() -> FeatureSources:
    main_rows = [
        _source_row(SYNTHETIC_IDS[0], HISTGRAD="99", STAGEINIT="", MENOSTAT=""),
        _source_row(SYNTHETIC_IDS[1]),
        _source_row(SYNTHETIC_IDS[2], ETHNIC="97"),
        _source_row(SYNTHETIC_IDS[3], RECSTATUS1=""),
        _source_row(SYNTHETIC_IDS[4], THERAPY4="1"),
    ]
    main = pd.DataFrame(main_rows)
    ecg_rows = [
        # same-day continuous repeats -> median; categorical conflict -> ambiguous missing
        ["0000000000000001", "0", "400", "390", "1", "800", "70"],
        ["0000000000000001", "0", "420", "410", "2", "820", "74"],
        ["0000000000000001", "30", "450", "430", "3", "840", "76"],
        # only baseline observation for patient2 -> latest equals baseline, change missing
        ["0000000000000002", "-5", "410", "400", "1", "800", "72"],
        # latest beyond day0 for patient3, baseline at day0
        ["0000000000000003", "0", "400", "390", "1", "800", "70"],
        ["0000000000000003", "99", "480", "470", "2", "820", "80"],
    ]
    ecg = pd.DataFrame(
        ecg_rows,
        columns=[
            "USUBJID",
            "ECGDAY",
            "QTCFTIME",
            "QTINTERV",
            "QTINTERCAT",
            "RRINTERV",
            "EGHEARTRAT",
        ],
    )
    empty_ecg = ecg.iloc[0:0].copy()
    vs = pd.DataFrame(
        [
            ["0000000000000001", "0", "70", "80", "120", "65", "165"],
            ["0000000000000001", "0", "74", "84", "124", "67", "165"],
            ["0000000000000001", "10", "80", "90", "130", "66", "165"],
        ],
        columns=["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"],
    )
    ecog = pd.DataFrame(
        [
            ["0000000000000001", "0", "1"],
            ["0000000000000001", "0", "2"],  # conflicting same-day -> ambiguous
            ["0000000000000001", "20", "1"],
            ["0000000000000002", "0", "0"],
        ],
        columns=["USUBJID", "ECOGDAY", "ECOG"],
    )
    qs1 = pd.DataFrame(
        [
            ["0000000000000001", "0", "60", "70", "30"],
            ["0000000000000001", "50", "70", "80", "20"],
            ["0000000000000002", "10", "50", "60", "40"],
        ],
        columns=["USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"],
    )
    qs2 = pd.DataFrame(
        [
            ["0000000000000001", "0", "25", "65"],
            ["0000000000000001", "40", "20", "70"],
        ],
        columns=["USUBJID", "QSDAY", "SCORE4", "SCORE5"],
    )
    targets = SurvivalTargets(
        event=np.array([1, 0, 1, 0, 1]),
        time=np.array([100.0, 200.0, 300.0, 400.0, 500.0]),
    )
    alignment = PatientAlignment(tuple(SYNTHETIC_IDS))
    metadata = StudyMetadata(tuple(["2"] * 5))
    return FeatureSources(
        main_source=main,
        supplementary_sources={
            "ECOG": ecog,
            "ECG": ecg,
            "VS": vs,
            "QS1": qs1,
            "QS2": qs2,
        },
        targets=targets,
        alignment=alignment,
        metadata=metadata,
    )


def test_feature_factory_core_contract_and_schema() -> None:
    sources = _synthetic_sources()
    clinical = build_feature_dataset(sources, SPACE_CLINICAL)
    shared = build_feature_dataset(sources, SPACE_SHARED)
    assert clinical.n_patients == shared.n_patients == 5
    assert list(clinical.X.columns) == list(BASELINE_FEATURE_NAMES)
    assert len(clinical.X.columns) == 23
    assert len(shared.X.columns) == 68
    assert set(clinical.X.columns).issubset(shared.X.columns)
    for dataset in (clinical, shared):
        assert "USUBJID" not in dataset.X.columns
        assert "PROGRESS" not in dataset.X.columns
        assert "PROGRESSDAY" not in dataset.X.columns
        assert "STUDYTYPE" not in dataset.X.columns
        assert "QRSINTERV" not in dataset.X.columns
        assert "PRINTERV" not in dataset.X.columns
        # No explicit acquisition count/presence features.
        for column in dataset.X.columns:
            assert "missing" not in column and "count" not in column
    # Clinical baseline derived features
    cl = clinical.X.copy()
    cl.index = clinical.alignment.patient_ids
    assert cl.loc[SYNTHETIC_IDS[0], "histologic_grade_unknown"] == 1.0
    assert np.isnan(cl.loc[SYNTHETIC_IDS[0], "histologic_grade_ordinal"])
    assert cl.loc[SYNTHETIC_IDS[1], "histologic_grade_unknown"] == 0.0
    assert cl.loc[SYNTHETIC_IDS[1], "histologic_grade_ordinal"] == 2.0
    assert np.isnan(cl.loc[SYNTHETIC_IDS[0], "stage_initial"])
    assert cl.loc[SYNTHETIC_IDS[1], "time_since_initial_diagnosis_days"] == 30.0
    assert pd.isna(cl.loc[SYNTHETIC_IDS[0], "menopausal_status"])
    assert cl.loc[SYNTHETIC_IDS[2], "ethnicity"] == "97"
    assert cl.loc[SYNTHETIC_IDS[1], "therapy_class_nsai"] == 1.0
    assert cl.loc[SYNTHETIC_IDS[4], "therapy_class_chemotherapy"] == 1.0

    # Shared longitudinal features preserve all patients and one row per patient.
    sh = shared.X.copy()
    sh.index = shared.alignment.patient_ids
    # Patient 1 ECG baseline day0: median QTCF (400,420)=410; QTINTERCAT conflict -> missing.
    assert sh.loc[SYNTHETIC_IDS[0], "ecg_qtcftime_baseline"] == 410.0
    assert pd.isna(sh.loc[SYNTHETIC_IDS[0], "ecg_qtc_category_baseline"])
    assert sh.loc[SYNTHETIC_IDS[0], "ecg_qtcftime_latest"] == 450.0
    assert sh.loc[SYNTHETIC_IDS[0], "ecg_qtcftime_change"] == 40.0
    # Patient 2 only baseline at -5: latest==baseline, change missing.
    assert sh.loc[SYNTHETIC_IDS[1], "ecg_qtcftime_baseline"] == 410.0
    assert sh.loc[SYNTHETIC_IDS[1], "ecg_qtcftime_latest"] == 410.0
    assert np.isnan(sh.loc[SYNTHETIC_IDS[1], "ecg_qtcftime_change"])
    # Patient 3 day0 baseline 400, day99 latest 480, change 80.
    assert sh.loc[SYNTHETIC_IDS[2], "ecg_qtcftime_baseline"] == 400.0
    assert sh.loc[SYNTHETIC_IDS[2], "ecg_qtcftime_latest"] == 480.0
    assert sh.loc[SYNTHETIC_IDS[2], "ecg_qtcftime_change"] == 80.0
    # Patient 1 VS same-day baseline median HR 72; follow-up 80; change 8.
    assert sh.loc[SYNTHETIC_IDS[0], "vs_hrtrate_baseline"] == 72.0
    assert sh.loc[SYNTHETIC_IDS[0], "vs_hrtrate_latest"] == 80.0
    assert sh.loc[SYNTHETIC_IDS[0], "vs_hrtrate_change"] == 8.0
    assert sh.loc[SYNTHETIC_IDS[0], "vs_height_baseline"] == 165.0
    assert "vs_height_latest" not in sh.columns
    # Patient 1 ECG conflict at baseline but follow-up valid; ECOG baseline conflict -> missing.
    assert pd.isna(sh.loc[SYNTHETIC_IDS[0], "ecog_baseline"])
    assert sh.loc[SYNTHETIC_IDS[0], "ecog_latest"] == 1.0
    # Patient 4,5 with no supplementary records remain present with NaN longitudinal values.
    assert SYNTHETIC_IDS[3] in sh.index and SYNTHETIC_IDS[4] in sh.index
    assert np.isnan(sh.loc[SYNTHETIC_IDS[3], "ecg_qtcftime_baseline"])
    # Patient 2 day10 follow-up only for QS1; baseline missing -> change missing.
    assert np.isnan(sh.loc[SYNTHETIC_IDS[1], "qs1_global_health_baseline"])
    assert sh.loc[SYNTHETIC_IDS[1], "qs1_global_health_latest"] == 50.0
    assert np.isnan(sh.loc[SYNTHETIC_IDS[1], "qs1_global_health_change"])
    # Patient 1 QS1 baseline60->latest70 change10.
    assert sh.loc[SYNTHETIC_IDS[0], "qs1_global_health_change"] == 10.0


def test_feature_factory_empty_tables_and_row_order_invariance() -> None:
    sources = _synthetic_sources()
    empty_supp = {
        table: frame.iloc[0:0].copy() for table, frame in sources.supplementary_sources.items()
    }
    empty_sources = copy.deepcopy(sources)
    empty_sources = FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=empty_supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
    )
    dataset = build_feature_dataset(empty_sources, SPACE_SHARED)
    assert dataset.n_patients == 5
    long_cols = [c for c in dataset.X.columns if c not in BASELINE_FEATURE_NAMES]
    assert all(dataset.X[col].isna().all() for col in long_cols)

    base = build_feature_dataset(sources, SPACE_SHARED)
    shuffled_sources = FeatureSources(
        main_source=sources.main_source.sample(frac=1.0, random_state=5).reset_index(drop=True),
        supplementary_sources={
            table: frame.sample(frac=1.0, random_state=7).reset_index(drop=True)
            for table, frame in sources.supplementary_sources.items()
        },
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
    )
    # Alignment matching check requires main_source order == patient_ids; rebuild ordered by IDs.
    shuffled_sources = FeatureSources(
        main_source=shuffled_sources.main_source.sort_values("USUBJID").reset_index(drop=True),
        supplementary_sources=shuffled_sources.supplementary_sources,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
    )
    shuffled = build_feature_dataset(shuffled_sources, SPACE_SHARED)
    pd.testing.assert_frame_equal(base.X, shuffled.X)


def test_feature_factory_rejects_bad_days_and_invalid_codes() -> None:
    sources = _synthetic_sources()
    bad_supp = dict(sources.supplementary_sources)
    ecg = bad_supp["ECG"].copy()
    ecg.loc[0, "ECGDAY"] = "100"
    bad_supp["ECG"] = ecg
    bad_sources = FeatureSources(
        main_source=sources.main_source,
        supplementary_sources=bad_supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
    )
    with pytest.raises(FeatureFactoryError):
        build_feature_dataset(bad_sources, SPACE_SHARED)
    bad_main = sources.main_source.copy()
    bad_main.loc[0, "AGEGROUP"] = "99"
    bad_sources2 = FeatureSources(
        main_source=bad_main,
        supplementary_sources=sources.supplementary_sources,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
    )
    with pytest.raises(FeatureFactoryError):
        build_feature_dataset(bad_sources2, SPACE_CLINICAL)


def test_actual_feature_manifest_and_development_subset() -> None:
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    sources = load_feature_sources(DATA_ROOT)
    dev_ids = [(f"{i:016x}") for i in range(1, 21)]
    # use actual first 20 sorted IDs only for factory structural smoke
    actual_ids = list(sources.alignment.patient_ids)[:20]
    subset = subset_feature_sources(sources, actual_ids)
    for space in FEATURE_SPACES:
        dataset = build_feature_dataset(subset, space)
        assert dataset.n_patients == 20
        assert dataset.feature_count == (23 if space == SPACE_CLINICAL else 68)
        assert set(dataset.X.columns).isdisjoint({"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"})
        if space == SPACE_SHARED:
            assert "ecg_qtc_category_baseline" in dataset.X.columns
        assert not any("qrs" in column.lower() or "printerv" in column.lower() for column in dataset.X.columns)
    manifest = feature_manifest()
    assert manifest["schema_version"] == "m4-feature-manifest-v1"
    assert len(manifest["features"]) == 68
    assert manifest["space_feature_counts"] == {SPACE_CLINICAL: 23, SPACE_SHARED: 68}
    for spec in manifest["features"]:
        for key in (
            "name",
            "feature_spaces",
            "source_table",
            "source_columns",
            "units_semantics",
            "direction_semantics",
            "construction",
            "temporal_rule",
            "missingness_semantics",
            "learned_or_fixed",
            "version",
        ):
            assert spec[key] not in (None, "", [])
    assert manifest["excluded_or_deferred"]["excluded_structural_trial_absent_ecg"] == [
        "QRSINTERV",
        "PRINTERV",
    ]


def _preprocessor_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "USUBJID": SYNTHETIC_IDS[:4],
            "num": ["1.0", "", "", "5.0"],
            "num_low": ["1", "2", "3", "4"],
            "cat": ["a", "b", "", ""],
            "cat_rare": ["x", "x", "x", "y"],
            "PROGRESS": ["0", "1", "0", "1"],
            "PROGRESSDAY": ["101", "102", "103", "104"],
            "STUDYTYPE": ["2", "2", "2", "2"],
        }
    )
    val = pd.DataFrame(
        {
            "USUBJID": SYNTHETIC_IDS[3:5],
            "num": ["", "9.0"],
            "num_low": ["10", "20"],
            "cat": ["UNSEEN", "b"],
            "cat_rare": ["z", "x"],
            "PROGRESS": ["1", "0"],
            "PROGRESSDAY": ["150", "160"],
            "STUDYTYPE": ["2", "2"],
        }
    )
    return train, val


def test_preprocessor_train_only_fit_and_transform_contract() -> None:
    train, val = _preprocessor_frame()
    kinds = {"num": "numeric", "num_low": "numeric", "cat": "categorical", "cat_rare": "categorical"}
    config = PreprocessingConfig(min_raw_support=2, min_encoded_support=2, constant_tolerance=1e-12)
    pre = ClinicalPreprocessor(kinds, ["num", "num_low", "cat", "cat_rare"], config=config)
    with pytest.raises(PreprocessingError):
        pre.transform(train[["num", "num_low", "cat", "cat_rare"]])
    pre.fit(train[["num", "num_low", "cat", "cat_rare"]])
    desc = pre.describe()
    assert desc["raw_feature_count"] == 4
    assert desc["encoded_feature_count"] > 0
    # Missing numeric values imputed with training median only, not zero.
    assert pre._numeric_medians["num"] == 3.0
    # CHANGING validation values cannot alter fitted training parameters.
    before = copy.deepcopy(pre.describe())
    medians_before = dict(pre._numeric_medians)
    means_before = pre._means.copy()
    pre.transform(val[["num", "num_low", "cat", "cat_rare"]])
    assert pre._numeric_medians == medians_before
    assert pre._means.equals(means_before)
    assert pre.describe() == before
    out_train = pre.transform(train[["num", "num_low", "cat", "cat_rare"]])
    out_val = pre.transform(val[["num", "num_low", "cat", "cat_rare"]])
    assert out_train.shape == (4, desc["encoded_feature_count"])
    assert out_val.shape == (2, desc["encoded_feature_count"])
    assert np.isfinite(out_train.to_numpy()).all() and np.isfinite(out_val.to_numpy()).all()
    # Training numeric column is standardized to ~0 mean, ~1 std.
    num_col = "num"
    assert abs(float(out_train[num_col].mean())) < 1e-12
    assert abs(float(out_train[num_col].std(ddof=0)) - 1.0) < 1e-12
    # Missing indicator got created for training missing num/cat; after scaling,
    # missing/unseen validation rows must have higher indicator values than nonmissing rows.
    assert "num__missing" in out_train.columns
    assert "cat__missing" in out_train.columns
    assert out_val["num__missing"].iloc[0] > out_val["num__missing"].iloc[1]
    assert out_val["cat__missing"].iloc[0] > out_val["cat__missing"].iloc[1]
    # Low encoded support rare category dropped deterministically.
    assert any("low_encoded_support" in reason for reason in desc["encoded_columns_dropped"].values())
    # Raw dropped fields impossible for these features except rare dummy filtered, not raw.
    with pytest.raises(PreprocessingError):
        pre.fit(train[["num", "num_low", "cat", "cat_rare"]])
    with pytest.raises(LeakageError):
        ClinicalPreprocessor(
            {**kinds, "PROGRESS": "numeric"},
            ["num", "num_low", "cat", "cat_rare", "PROGRESS"],
        )


def test_guarded_preprocessor_rejects_validation_rows() -> None:
    train, val = _preprocessor_frame()
    kinds = {"num": "numeric", "num_low": "numeric", "cat": "categorical", "cat_rare": "categorical"}
    partition = FoldPartition(
        X=train[["num", "num_low", "cat", "cat_rare"]].copy(),
        targets=SurvivalTargets(event=np.array([0, 1, 0, 1]), time=np.array([101.0, 102.0, 103.0, 104.0])),
        alignment=PatientAlignment(tuple(SYNTHETIC_IDS[:4])),
        metadata=StudyMetadata(("2", "2", "2", "2")),
        role="train",
    )
    guard = FoldIsolationGuard(
        partition.alignment.patient_ids,
        protected_ids=[SYNTHETIC_IDS[4]],
        stage="test",
    )
    small_cfg = PreprocessingConfig(min_raw_support=2, min_encoded_support=2)
    pre = ClinicalPreprocessor(kinds, partition.X.columns, config=small_cfg)
    guarded = GuardedClinicalPreprocessor(pre, guard)
    guarded.fit(partition)
    transformed = guarded.transform(val[["num", "num_low", "cat", "cat_rare"]])
    assert transformed.shape[0] == 2
    with pytest.raises(LeakageError):
        # Validation row ID in a training partition must be rejected.
        bad = FoldPartition(
            X=train[["num", "num_low", "cat", "cat_rare"]].copy(),
            targets=partition.targets,
            alignment=PatientAlignment((SYNTHETIC_IDS[0], SYNTHETIC_IDS[1], SYNTHETIC_IDS[2], SYNTHETIC_IDS[4])),
            metadata=partition.metadata,
            role="train",
        )
        pre2 = ClinicalPreprocessor(kinds, partition.X.columns, config=small_cfg)
        GuardedClinicalPreprocessor(pre2, guard).fit(bad)


def test_strict_data_separation_and_split_partitions() -> None:
    sources = _synthetic_sources()
    dataset = build_feature_dataset(sources, SPACE_CLINICAL)
    train, val = split_feature_dataset(
        dataset, SYNTHETIC_IDS[:3], SYNTHETIC_IDS[3:]
    )
    assert train.role == "train" and val.role == "validation"
    assert set(train.X.columns) == set(dataset.X.columns)
    assert len(train.X) == 3 and len(val.X) == 2
    assert not (set(train.alignment.patient_ids) & set(val.alignment.patient_ids))
    with pytest.raises(LeakageError):
        split_feature_dataset(dataset, SYNTHETIC_IDS[:3], [SYNTHETIC_IDS[2], SYNTHETIC_IDS[3]])
    with pytest.raises(LeakageError):
        split_feature_dataset(dataset, SYNTHETIC_IDS[:2], SYNTHETIC_IDS[3:])
    inner_train, inner_val = split_fold_partition(
        train, SYNTHETIC_IDS[:2], SYNTHETIC_IDS[2:3]
    )
    assert len(inner_train.X) == 2 and len(inner_val.X) == 1
    assert set(inner_train.alignment.patient_ids) | set(inner_val.alignment.patient_ids) == set(
        train.alignment.patient_ids
    )
    # FeatureDataset rejects forbidden technical/target columns inside X.
    bad_X = dataset.X.copy()
    bad_X["USUBJID"] = dataset.alignment.patient_ids
    with pytest.raises(ModelingDataError):
        FeatureDataset(
            X=bad_X,
            targets=dataset.targets,
            alignment=dataset.alignment,
            metadata=dataset.metadata,
            feature_space=dataset.feature_space,
            manifest=dataset.manifest,
        )
    bad_X = dataset.X.copy()
    bad_X["PROGRESS"] = 1
    with pytest.raises(ModelingDataError):
        FeatureDataset(
            X=bad_X,
            targets=dataset.targets,
            alignment=dataset.alignment,
            metadata=dataset.metadata,
            feature_space=dataset.feature_space,
            manifest=dataset.manifest,
        )
    with pytest.raises(ModelingDataError):
        SurvivalTargets(event=np.array([0, 2]), time=np.array([100.0, 101.0]))
    with pytest.raises(ModelingDataError):
        SurvivalTargets(event=np.array([0, 1]), time=np.array([99.0, 101.0]))
    with pytest.raises(ModelingDataError):
        PatientAlignment(("short", SYNTHETIC_IDS[0]))
    with pytest.raises(ModelingDataError):
        StudyMetadata(("2", "3"))
    aligned = align_predictions_to_ids(
        [SYNTHETIC_IDS[1], SYNTHETIC_IDS[0]], [SYNTHETIC_IDS[0], SYNTHETIC_IDS[1]], [0.1, 0.2]
    )
    assert aligned.tolist() == [0.2, 0.1]
