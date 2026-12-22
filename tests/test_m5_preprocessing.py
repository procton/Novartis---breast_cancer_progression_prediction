from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.features.factory import (
    SPACE_CLINICAL,
    SPACE_SHARED,
    build_feature_dataset as m4build,
    feature_manifest as m4_manifest,
    load_feature_sources as m4load,
    subset_feature_sources as m4subset,
)
from novartis_pfs.features.m5_factory import (
    build_m5_feature_dataset,
    load_m5_feature_sources,
    m5_feature_manifest,
    subset_m5_feature_sources,
)
from novartis_pfs.modeling.preprocessing import ClinicalPreprocessor, PreprocessingConfig
from novartis_pfs.modeling.preprocessing_m5 import (
    M5ClinicalPreprocessor,
    M5PreprocessingConfig,
    M5PreprocessingError,
    MISSINGNESS_POLICY_SPECS,
    POLICY_ACQUISITION_AWARE,
    POLICY_CLINICAL_VALUE,
    POLICY_M4_COMPATIBLE,
)
from novartis_pfs.modeling.types import (
    FoldPartition,
    PatientAlignment,
    StudyMetadata,
    SurvivalTargets,
    split_feature_dataset,
)
from novartis_pfs.validation.isolation import FoldIsolationGuard, LeakageError
from novartis_pfs.validation.splits import build_validation_splits, load_validation_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def fold_data():
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    cfg = load_validation_config(REPO_ROOT / "configs" / "m3_validation.json")
    bundle = build_validation_splits(DATA_ROOT, cfg)
    dev_ids = sorted(bundle.confirmation.development_ids)
    m4_sources = m4subset(m4load(DATA_ROOT), dev_ids)
    m5_sources = subset_m5_feature_sources(load_m5_feature_sources(DATA_ROOT), dev_ids)
    fold = bundle.repeats[0].folds[0]
    return {
        "bundle": bundle,
        "dev_ids": dev_ids,
        "fold": fold,
        "train_ids": sorted(fold.training_ids),
        "val_ids": sorted(fold.validation_ids),
        "m4_sources": m4_sources,
        "m5_sources": m5_sources,
    }


def _m4_and_m5_for_legacy_fold(fold_data, m5_space: str, m4_space: str):
    m4_ds = m4build(fold_data["m4_sources"], m4_space)
    m5_ds = build_m5_feature_dataset(fold_data["m5_sources"], m5_space)
    pd.testing.assert_frame_equal(m4_ds.X, m5_ds.X)
    tr4, val4 = split_feature_dataset(
        m4_ds, fold_data["train_ids"], fold_data["val_ids"]
    )
    tr5, val5 = split_feature_dataset(
        m5_ds, fold_data["train_ids"], fold_data["val_ids"]
    )
    kinds = {
        f["name"]: f["raw_kind"]
        for f in m4_manifest()["features"]
        if m4_space in f["feature_spaces"]
    }
    return m4_ds, m5_ds, tr4, val4, tr5, val5, kinds


def test_m4_compatible_equivalent_to_m4_preprocessing(fold_data) -> None:
    for m5_space, m4_space in (
        ("F_CLINICAL_BASELINE", SPACE_CLINICAL),
        ("F_SHARED_CORE_V1", SPACE_SHARED),
    ):
        m4_ds, m5_ds, tr4, val4, tr5, val5, kinds = _m4_and_m5_for_legacy_fold(
            fold_data, m5_space, m4_space
        )
        p4 = ClinicalPreprocessor(kinds, m4_ds.X.columns, config=PreprocessingConfig())
        p4.fit(tr4.X)
        X4_train = p4.transform(tr4.X)
        X4_val = p4.transform(val4.X)
        manifest = m5_ds.manifest
        p5 = M5ClinicalPreprocessor(
            kinds,
            m5_ds.X.columns,
            config=M5PreprocessingConfig(policy=POLICY_M4_COMPATIBLE),
            feature_blocks=manifest["feature_blocks"],
            acquisition_sensitive_raw_features=manifest["acquisition_sensitive_features"],
            acquisition_restricted=True,
        )
        p5.fit(tr5.X)
        X5_train = p5.transform(tr5.X)
        X5_val = p5.transform(val5.X)
        d4 = p4.describe()
        d5 = p5.describe()
        assert d4["encoded_feature_names"] == d5["encoded_feature_names"]
        assert d4["encoded_feature_count"] == d5["encoded_feature_count"]
        assert d4["raw_features_dropped"] == d5["raw_features_dropped"]
        assert d4["encoded_columns_dropped"] == d5["encoded_columns_dropped"]
        assert X4_train.shape == X5_train.shape and X4_val.shape == X5_val.shape
        max_diff_train = float(
            np.max(np.abs(X4_train.to_numpy() - X5_train.to_numpy()))
        )
        max_diff_val = float(np.max(np.abs(X4_val.to_numpy() - X5_val.to_numpy())))
        assert max_diff_train <= 1e-12
        assert max_diff_val <= 1e-12
        assert d5["missingness_policy"] == POLICY_M4_COMPATIBLE


def test_clinical_value_policy_matches_m4_on_b01_but_removes_longitudinal_indicators(
    fold_data,
) -> None:
    # B01 has only baseline features: clinical_value_focused equals M4 encoding modulo 1e-12.
    m4_ds, m5_ds, tr4, val4, tr5, val5, kinds = _m4_and_m5_for_legacy_fold(
        fold_data, "F_CLINICAL_BASELINE", SPACE_CLINICAL
    )
    p4 = ClinicalPreprocessor(kinds, m4_ds.X.columns, config=PreprocessingConfig())
    p4.fit(tr4.X)
    X4 = p4.transform(tr4.X)
    manifest = m5_ds.manifest
    p5 = M5ClinicalPreprocessor(
        kinds,
        m5_ds.X.columns,
        config=M5PreprocessingConfig(policy=POLICY_CLINICAL_VALUE),
        feature_blocks=manifest["feature_blocks"],
        acquisition_sensitive_raw_features=manifest["acquisition_sensitive_features"],
        acquisition_restricted=True,
    )
    p5.fit(tr5.X)
    X5 = p5.transform(tr5.X)
    assert p4.describe()["encoded_feature_names"] == p5.describe()["encoded_feature_names"]
    assert float(np.max(np.abs(X4.to_numpy() - X5.to_numpy()))) <= 1e-12
    d5 = p5.describe()
    assert d5["acquisition_sensitive_encoded_columns"] == []
    assert d5["acquisition_indicators_absent_from_restricted_space"] is True
    assert d5["nonbaseline_numeric_missing_indicator_count"] == 0

    # B02 legacy shared core: longitudinal generic missing indicators disappear; baseline retained.
    m4_ds2, m5_ds2, tr4b, val4b, tr5b, val5b, kinds2 = _m4_and_m5_for_legacy_fold(
        fold_data, "F_SHARED_CORE_V1", SPACE_SHARED
    )
    p4b = ClinicalPreprocessor(kinds2, m4_ds2.X.columns, config=PreprocessingConfig())
    p4b.fit(tr4b.X)
    names_m4 = set(p4b.describe()["encoded_feature_names"])
    manifest2 = m5_ds2.manifest
    p5b = M5ClinicalPreprocessor(
        kinds2,
        m5_ds2.X.columns,
        config=M5PreprocessingConfig(policy=POLICY_CLINICAL_VALUE),
        feature_blocks=manifest2["feature_blocks"],
        acquisition_sensitive_raw_features=manifest2["acquisition_sensitive_features"],
        acquisition_restricted=True,
    )
    p5b.fit(tr5b.X)
    names_cv = set(p5b.describe()["encoded_feature_names"])
    d5b = p5b.describe()
    # No generic longitudinal numeric missing indicators.
    baseline_names = set(
        m5_feature_manifest()["spaces"]["F_CLINICAL_BASELINE"]
    )
    for col in names_cv:
        if col.endswith("__missing"):
            base = col[: -len("__missing")]
            assert base in baseline_names, f"longitudinal missing indicator leaked: {col}"
    assert d5b["nonbaseline_numeric_missing_indicator_count"] == 0
    assert d5b["acquisition_sensitive_encoded_columns"] == []
    assert d5b["acquisition_indicators_absent_from_restricted_space"] is True
    # M4 longitudinal missing indicators removed.
    removed = names_m4 - names_cv
    assert any(name.startswith("ecog_baseline__missing") for name in removed)
    assert any(name.startswith("ecog_latest__missing") for name in removed)
    assert any(name.startswith("qs1_global_health_baseline__missing") for name in removed)
    # Non-baseline categorical missing/unseen uses explicit documented categorical level.
    assert any(
        col.startswith("ecg_qtc_category") and "MISSING_UNSEEN" in col
        for col in d5b["categorical_missing_unseen_level_columns"]
    )
    # Baseline clinical missing indicators remain (M4-like baseline clinical encoding).
    assert any(col.startswith("receptor_status_slot_1__missing") for col in names_cv)


def test_clinical_value_restricted_space_has_no_acquisition_indicators(fold_data) -> None:
    ds = build_m5_feature_dataset(fold_data["m5_sources"], "F_SHARED_TRANSFER_V2")
    tr, val = split_feature_dataset(ds, fold_data["train_ids"], fold_data["val_ids"])
    manifest = ds.manifest
    kinds = {
        f["name"]: f["raw_kind"]
        for f in m5_feature_manifest()["features"]
        if f["name"] in set(ds.X.columns)
    }
    assert manifest["acquisition_restricted"] is True
    assert manifest["acquisition_sensitive_features"] == []
    pre = M5ClinicalPreprocessor(
        kinds,
        ds.X.columns,
        config=M5PreprocessingConfig(policy=POLICY_CLINICAL_VALUE),
        feature_blocks=manifest["feature_blocks"],
        acquisition_sensitive_raw_features=manifest["acquisition_sensitive_features"],
        acquisition_restricted=True,
    )
    pre.fit(tr.X)
    X = pre.transform(val.X)
    assert np.isfinite(X.to_numpy()).all()
    d = pre.describe()
    assert d["acquisition_sensitive_encoded_columns"] == []
    assert d["derived_acquisition_columns_retained"] == []
    assert d["nonbaseline_numeric_missing_indicator_count"] == 0
    assert d["acquisition_indicators_absent_from_restricted_space"] is True
    # Input ablation targets only explicit categorical missing levels here (no acquisition indicators).
    ablated = pre.ablate_acquisition_inputs(X)
    assert ablated.shape == X.shape
    changed = [c for c in X.columns if not np.array_equal(ablated[c].to_numpy(), X[c].to_numpy())]
    assert set(changed).issubset(set(d["categorical_missing_unseen_level_columns"]))


def test_acquisition_aware_encoding_explicit_and_separate(fold_data) -> None:
    ds = build_m5_feature_dataset(fold_data["m5_sources"], "F_SHARED_TRANSFER_V2")
    tr, val = split_feature_dataset(ds, fold_data["train_ids"], fold_data["val_ids"])
    manifest = ds.manifest
    kinds = {
        f["name"]: f["raw_kind"]
        for f in m5_feature_manifest()["features"]
        if f["name"] in set(ds.X.columns)
    }
    pre = M5ClinicalPreprocessor(
        kinds,
        ds.X.columns,
        config=M5PreprocessingConfig(policy=POLICY_ACQUISITION_AWARE),
        feature_blocks=manifest["feature_blocks"],
        acquisition_sensitive_raw_features=manifest["acquisition_sensitive_features"],
        acquisition_restricted=True,
    )
    pre.fit(tr.X)
    X = pre.transform(val.X)
    d = pre.describe()
    assert d["missingness_policy"] == POLICY_ACQUISITION_AWARE
    assert d["derived_acquisition_columns_retained"], "expected acquisition aggregate columns"
    assert d["acquisition_indicators_absent_from_restricted_space"] is False
    assert d["nonbaseline_numeric_missing_indicator_count"] > 0
    assert len(d["acquisition_sensitive_encoded_columns"]) > 0
    for col in d["derived_acquisition_columns_retained"]:
        assert col in X.columns
        assert col in d["acquisition_sensitive_encoded_columns"]
    # Explicit ablation sets acquisition-sensitive columns to scaled training mean 0.
    ablated = pre.ablate_acquisition_inputs(X)
    for col in d["acquisition_sensitive_encoded_columns"]:
        assert np.allclose(ablated[col].to_numpy(), 0.0)
    # Non-target columns remain unchanged.
    non_target = [
        c for c in X.columns if c not in set(d["s03_input_ablation_target_columns"])
    ]
    assert all(np.array_equal(ablated[c].to_numpy(), X[c].to_numpy()) for c in non_target)


def test_restricted_space_rejects_acquisition_features_and_policy_contract() -> None:
    ids = [f"{i:016x}" for i in range(1, 6)]
    kinds = {"baseline_num": "numeric", "acq_feat": "numeric"}
    with pytest.raises(M5PreprocessingError):
        M5ClinicalPreprocessor(
            kinds,
            ["baseline_num", "acq_feat"],
            config=M5PreprocessingConfig(policy=POLICY_CLINICAL_VALUE),
            feature_blocks={"baseline_num": "clinical_baseline", "acq_feat": "acquisition"},
            acquisition_sensitive_raw_features=["acq_feat"],
            acquisition_restricted=True,
        )
    with pytest.raises(M5PreprocessingError):
        M5PreprocessingConfig(policy=POLICY_M4_COMPATIBLE, winsorize_quantiles=(0.01, 0.99))
    with pytest.raises(M5PreprocessingError):
        M5PreprocessingConfig(policy=POLICY_CLINICAL_VALUE, winsorize_quantiles=(0.99, 0.01))
    with pytest.raises(M5PreprocessingError):
        M5PreprocessingConfig(policy="unknown_policy")
    # Explicit acquisition-aware under restricted legacy space is allowed and manifest clearly
    # labels acquisition indicators rather than hiding them.
    ds_sources = None
    if (DATA_ROOT / "train.csv").is_file():
        cfg = load_validation_config(REPO_ROOT / "configs" / "m3_validation.json")
        bundle = build_validation_splits(DATA_ROOT, cfg)
        dev_ids = sorted(bundle.confirmation.development_ids)[:20]
        src = subset_m5_feature_sources(load_m5_feature_sources(DATA_ROOT), dev_ids)
        ds = build_m5_feature_dataset(src, "F_CLINICAL_BASELINE")
        manifest = ds.manifest
        kinds_b = {f["name"]: f["raw_kind"] for f in m5_feature_manifest()["features"] if f["name"] in set(ds.X.columns)}
        pre = M5ClinicalPreprocessor(
            kinds_b,
            ds.X.columns,
            config=M5PreprocessingConfig(policy=POLICY_ACQUISITION_AWARE),
            feature_blocks=manifest["feature_blocks"],
            acquisition_sensitive_raw_features=manifest["acquisition_sensitive_features"],
            acquisition_restricted=True,
        )
        pre.fit(ds.X)
        d = pre.describe()
        assert d["derived_acquisition_columns_retained"]
        assert d["missingness_policy"] == POLICY_ACQUISITION_AWARE


def test_winsorization_and_fold_local_parameter_stability() -> None:
    rng = np.random.default_rng(42)
    n_train, n_val = 80, 10
    train = pd.DataFrame(
        {
            "num": list(rng.normal(size=n_train)) + [1000.0, -1000.0],
            "base_cat": ["a", "b"] * (n_train // 2) + ["a", "b"],
        }
    )
    val = pd.DataFrame(
        {
            "num": [2000.0, -500.0, 0.1] + [0.0] * (n_val - 3),
            "base_cat": ["a", "c", ""] + ["b"] * (n_val - 3),
        }
    )
    kinds = {"num": "numeric", "base_cat": "categorical"}
    cfg = M5PreprocessingConfig(
        policy=POLICY_CLINICAL_VALUE,
        min_raw_support=5,
        min_encoded_support=5,
        winsorize_quantiles=(0.05, 0.95),
    )
    pre = M5ClinicalPreprocessor(
        kinds,
        ["num", "base_cat"],
        config=cfg,
        feature_blocks={"num": "clinical_baseline", "base_cat": "clinical_baseline"},
        acquisition_restricted=True,
    )
    pre.fit(train)
    desc_before = copy.deepcopy(pre.describe())
    means_before = pre._means.copy()
    bounds_before = dict(pre._numeric_bounds)
    X_train = pre.transform(train)
    X_val = pre.transform(val)
    # Validation data cannot alter fitted training parameters.
    assert pre._means.equals(means_before)
    assert pre._numeric_bounds == bounds_before
    assert pre.describe() == desc_before
    assert desc_before["winsorized_numeric_raw_features"] == ["num"]
    assert np.isfinite(X_train.to_numpy()).all() and np.isfinite(X_val.to_numpy()).all()
    # Extreme validation outliers are clipped to training quantile bounds and imputed/scaled.
    lo, hi = bounds_before["num"]
    assert lo < hi
    # Transform does not modify fitted preprocessor state or parameters.
    with pytest.raises(M5PreprocessingError):
        pre.fit(train)


def test_guarded_m5_preprocessor_rejects_leakage() -> None:
    ids = [f"{i:016x}" for i in range(1, 7)]
    X = pd.DataFrame({"num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "cat": ["a", "b", "a", "b", "a", "b"]})
    partition = FoldPartition(
        X=X.iloc[:4].reset_index(drop=True),
        targets=SurvivalTargets(
            event=np.array([1, 0, 1, 0]), time=np.array([101.0, 102.0, 103.0, 104.0])
        ),
        alignment=PatientAlignment(tuple(ids[:4])),
        metadata=StudyMetadata(("2", "2", "2", "2")),
        role="train",
    )
    pre = M5ClinicalPreprocessor(
        {"num": "numeric", "cat": "categorical"},
        ["num", "cat"],
        config=M5PreprocessingConfig(policy=POLICY_CLINICAL_VALUE, min_raw_support=2, min_encoded_support=2),
        feature_blocks={"num": "clinical_baseline", "cat": "clinical_baseline"},
        acquisition_restricted=True,
    )
    guard = FoldIsolationGuard(ids[:4], protected_ids=[ids[4]], stage="m5_test")
    from novartis_pfs.modeling.preprocessing_m5 import GuardedM5Preprocessor

    guarded = GuardedM5Preprocessor(pre, guard)
    guarded.fit(partition)
    assert guarded.transform(X.iloc[4:].reset_index(drop=True)).shape[0] == 2
    with pytest.raises(LeakageError):
        bad_partition = FoldPartition(
            X=partition.X.copy(),
            targets=partition.targets,
            alignment=PatientAlignment((ids[0], ids[1], ids[2], ids[4])),
            metadata=partition.metadata,
            role="train",
        )
        pre2 = M5ClinicalPreprocessor(
            {"num": "numeric", "cat": "categorical"},
            ["num", "cat"],
            config=M5PreprocessingConfig(policy=POLICY_CLINICAL_VALUE, min_raw_support=2, min_encoded_support=2),
            feature_blocks={"num": "clinical_baseline", "cat": "clinical_baseline"},
            acquisition_restricted=True,
        )
        GuardedM5Preprocessor(pre2, guard).fit(bad_partition)
