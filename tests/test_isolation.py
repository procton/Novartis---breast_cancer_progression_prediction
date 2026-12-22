from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.validation.isolation import (
    LeakageError,
    FoldIsolationGuard,
    FoldSafeTransformer,
    assert_disjoint_ids,
    assert_no_forbidden_feature_columns,
    assert_no_outcome_columns,
    assert_partition_integrity,
    assert_records_follow_patients,
)

TRAIN_IDS = ["0000000000000011", "0000000000000012", "0000000000000013"]
VAL_IDS = ["0000000000000021", "0000000000000022"]
TRAIN_FRAME = pd.DataFrame(
    {
        "USUBJID": TRAIN_IDS,
        "F1": [1.0, 2.0, 3.0],
        "F2": [10.0, 20.0, 30.0],
        "PROGRESS": [0, 1, 0],
        "PROGRESSDAY": [100.0, 200.0, 300.0],
        "STUDYTYPE": ["2", "2", "2"],
    }
)
VAL_FRAME = pd.DataFrame(
    {
        "USUBJID": VAL_IDS,
        "F1": [100.0, 200.0],
        "F2": [1000.0, 2000.0],
        "PROGRESS": [1, 0],
        "PROGRESSDAY": [150.0, 250.0],
        "STUDYTYPE": ["2", "2"],
    }
)


def test_partition_disjointness_and_integrity_errors_omit_ids() -> None:
    assert_partition_integrity(
        TRAIN_IDS + VAL_IDS,
        {"train": TRAIN_IDS, "validation": VAL_IDS},
    )
    with pytest.raises(LeakageError) as overlap:
        assert_partition_integrity(
            TRAIN_IDS + VAL_IDS,
            {"a": TRAIN_IDS, "b": VAL_IDS + TRAIN_IDS[:1]},
        )
    assert not any(pid in str(overlap.value) for pid in TRAIN_IDS + VAL_IDS)
    with pytest.raises(LeakageError):
        assert_partition_integrity(TRAIN_IDS + VAL_IDS, {"train": TRAIN_IDS})
    with pytest.raises(LeakageError):
        assert_partition_integrity(TRAIN_IDS, {"train": ["0000000000000099"]})
    with pytest.raises(LeakageError):
        assert_partition_integrity(TRAIN_IDS + TRAIN_IDS, {"train": TRAIN_IDS * 2})
    with pytest.raises(LeakageError):
        assert_disjoint_ids(TRAIN_IDS, ["0000000000000012"])


def test_feature_and_outcome_column_guards() -> None:
    for forbidden in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "usubjid"):
        with pytest.raises(LeakageError):
            assert_no_forbidden_feature_columns(["F1", forbidden])
    assert_no_forbidden_feature_columns(["F1", "F2"])
    for outcome in ("PROGRESS", "PROGRESSDAY", "STUDYTYPE"):
        with pytest.raises(LeakageError):
            assert_no_outcome_columns(["F1", outcome])
    assert_no_outcome_columns(["USUBJID", "F1"])


def test_records_follow_patients() -> None:
    records = pd.DataFrame(
        {"USUBJID": [TRAIN_IDS[0], TRAIN_IDS[0], TRAIN_IDS[1]], "value": [1, 2, 3]}
    )
    assert_records_follow_patients(records, "USUBJID", TRAIN_IDS)
    with pytest.raises(LeakageError):
        assert_records_follow_patients(records, "USUBJID", [TRAIN_IDS[0]])
    blank_records = records.copy()
    blank_records.loc[0, "USUBJID"] = ""
    with pytest.raises(LeakageError):
        assert_records_follow_patients(blank_records, "USUBJID", TRAIN_IDS)
    with pytest.raises(LeakageError):
        assert_records_follow_patients(records.drop(columns=["USUBJID"]), "USUBJID", TRAIN_IDS)


def test_fold_isolation_guard_blocks_validation_rows_in_fit() -> None:
    guard = FoldIsolationGuard(TRAIN_IDS, protected_ids=VAL_IDS, stage="test")
    guard.assert_fit_frame(TRAIN_FRAME, feature_columns=["F1", "F2"])
    leaky = pd.concat([TRAIN_FRAME, VAL_FRAME.head(1)], ignore_index=True)
    with pytest.raises(LeakageError) as excinfo:
        guard.assert_fit_frame(leaky, feature_columns=["F1"])
    message = str(excinfo.value)
    assert not any(pid in message for pid in TRAIN_IDS + VAL_IDS)
    outside = TRAIN_FRAME.copy()
    outside.loc[0, "USUBJID"] = "0000000000000099"
    with pytest.raises(LeakageError):
        guard.assert_fit_frame(outside)
    with pytest.raises(LeakageError):
        FoldIsolationGuard(TRAIN_IDS, protected_ids=[TRAIN_IDS[0]], stage="overlap")
    with pytest.raises(LeakageError):
        FoldIsolationGuard([], stage="empty")

    seen: list[str] = []

    def spy_fit(frame: pd.DataFrame) -> pd.DataFrame:
        seen.extend(frame["USUBJID"].tolist())
        return frame.copy()

    result = guard.fit(spy_fit, TRAIN_FRAME, feature_columns=["F1"])
    assert result["USUBJID"].tolist() == TRAIN_IDS
    assert seen == TRAIN_IDS
    with pytest.raises(LeakageError):
        guard.fit(spy_fit, leaky, feature_columns=["F1"])


def test_fold_safe_transformer_fits_only_training_and_isolates_transform_state() -> None:
    guard = FoldIsolationGuard(TRAIN_IDS, protected_ids=VAL_IDS, stage="preprocessing")
    fit_calls: list[list[str]] = []
    transform_calls: list[dict] = []

    def fit_fn(features: pd.DataFrame) -> dict:
        fit_calls.append(features.columns.tolist())
        return {
            "mean": {col: float(features[col].mean()) for col in features.columns},
            "fit_id_count": len(features),
        }

    def transform_fn(state: dict, features: pd.DataFrame) -> np.ndarray:
        transform_calls.append(
            {"feature_columns": features.columns.tolist(), "state_keys": sorted(state.keys())}
        )
        # Adversarial mutation: must not corrupt the transformer's stored state.
        result = np.column_stack(
            [features[col].to_numpy(dtype=float) - state["mean"][col] for col in features.columns]
        )
        state["mean"]["F1"] = -999999.0
        state["corrupted"] = True
        return result

    transformer = FoldSafeTransformer(
        ["F1", "F2"],
        fit_fn,
        transform_fn,
        guard,
        fit_uses_target=False,
    )
    with pytest.raises(LeakageError):
        transformer.transform(VAL_FRAME)
    transformer.fit(TRAIN_FRAME)
    assert transformer.fitted
    assert fit_calls == [["F1", "F2"]]
    train_out = transformer.transform(TRAIN_FRAME)
    val_out = transformer.transform(VAL_FRAME)
    assert np.allclose(train_out[:, 0], [-1.0, 0.0, 1.0])
    assert np.allclose(val_out[:, 0], [98.0, 198.0])
    # Transform receives only feature columns, never USUBJID or outcomes.
    assert transform_calls[0]["feature_columns"] == ["F1", "F2"]
    assert all("USUBJID" not in call["feature_columns"] for call in transform_calls)
    assert all("PROGRESS" not in call["feature_columns"] for call in transform_calls)
    # Second transform sees uncorrupted original state despite previous adversarial mutation.
    val_out_again = transformer.transform(VAL_FRAME)
    assert np.allclose(val_out_again, val_out)
    with pytest.raises(LeakageError):
        transformer.fit(TRAIN_FRAME)  # no silent refit

    with pytest.raises(LeakageError):
        FoldSafeTransformer(
            ["F1", "USUBJID"], fit_fn, transform_fn, guard
        )
    with pytest.raises(LeakageError):
        FoldSafeTransformer(
            ["F1", "PROGRESS"], fit_fn, transform_fn, guard
        )


def test_fold_safe_transformer_blocks_validation_and_supports_supervised_fit_only() -> None:
    guard = FoldIsolationGuard(TRAIN_IDS, protected_ids=VAL_IDS, stage="supervised_selection")
    fit_inputs: list[dict] = []
    transform_inputs: list[dict] = []

    def fit_fn(features: pd.DataFrame, target: pd.DataFrame) -> dict:
        fit_inputs.append(
            {
                "feature_columns": features.columns.tolist(),
                "target_columns": target.columns.tolist(),
                "target_progress": target["PROGRESS"].tolist(),
                "rows": len(features),
            }
        )
        return {"n": len(features)}

    def transform_fn(state: dict, features: pd.DataFrame) -> pd.Series:
        transform_inputs.append({"columns": features.columns.tolist(), "state": state.copy()})
        return features["F1"] * 2.0

    transformer = FoldSafeTransformer(
        ["F1"],
        fit_fn,
        transform_fn,
        guard,
        fit_uses_target=True,
    )
    with pytest.raises(LeakageError):
        transformer.fit(VAL_FRAME)
    with pytest.raises(LeakageError):
        transformer.fit(pd.concat([TRAIN_FRAME, VAL_FRAME.head(1)], ignore_index=True))
    transformer.fit(TRAIN_FRAME)
    assert fit_inputs == [
        {
            "feature_columns": ["F1"],
            "target_columns": ["PROGRESS", "PROGRESSDAY"],
            "target_progress": [0, 1, 0],
            "rows": 3,
        }
    ]
    out = transformer.transform(VAL_FRAME)
    assert out.tolist() == [200.0, 400.0]
    assert transform_inputs[0]["columns"] == ["F1"]
    # Missing feature column / target column / wrong output length fail loudly.
    with pytest.raises(LeakageError):
        transformer.transform(VAL_FRAME.drop(columns=["F1"]))
    with pytest.raises(LeakageError):
        FoldSafeTransformer(["MISSING"], fit_fn, transform_fn, guard, fit_uses_target=True).fit(
            TRAIN_FRAME
        )
    bad_len = FoldSafeTransformer(
        ["F1"],
        lambda features: {"mean": 0.0},
        lambda state, features: [1.0],
        guard,
    ).fit(TRAIN_FRAME)
    with pytest.raises(LeakageError):
        bad_len.transform(VAL_FRAME)


def test_adversarial_leakage_fitting_across_all_stages() -> None:
    stages = [
        "imputation",
        "scaling",
        "clipping_threshold",
        "rare_category",
        "feature_support_filter",
        "supervised_feature_selection",
        "model_tuning",
        "early_stopping",
        "representation_learning",
        "ensemble_weight_optimization",
    ]
    leaky_frame = pd.concat([TRAIN_FRAME, VAL_FRAME.head(1)], ignore_index=True)
    for stage in stages:
        guard = FoldIsolationGuard(TRAIN_IDS, protected_ids=VAL_IDS, stage=stage)
        seen: list[str] = []

        def spy(frame: pd.DataFrame) -> int:
            seen.extend(frame["USUBJID"].tolist())
            return len(frame)

        assert guard.fit(spy, TRAIN_FRAME, feature_columns=["F1"]) == 3
        assert seen == TRAIN_IDS
        with pytest.raises(LeakageError):
            guard.fit(spy, leaky_frame, feature_columns=["F1"])
        with pytest.raises(LeakageError):
            guard.fit(spy, TRAIN_FRAME, feature_columns=["F1", "PROGRESS"])
        with pytest.raises(LeakageError):
            guard.fit(spy, VAL_FRAME, feature_columns=["F1"])


def test_patient_local_aggregation_is_deterministic_and_outcome_free() -> None:
    frame = pd.DataFrame(
        {
            "USUBJID": [TRAIN_IDS[0], TRAIN_IDS[0], TRAIN_IDS[1]],
            "VALUE": [3.0, 1.0, 5.0],
            "DAY": [0, 10, 5],
        }
    )
    assert_no_outcome_columns(frame.columns)
    first = frame.groupby("USUBJID")["VALUE"].median().to_dict()
    shuffled = frame.sample(frac=1.0, random_state=7)
    second = shuffled.groupby("USUBJID")["VALUE"].median().to_dict()
    assert first == second == {TRAIN_IDS[0]: 2.0, TRAIN_IDS[1]: 5.0}
    leaked = frame.assign(PROGRESS=1)
    with pytest.raises(LeakageError):
        assert_no_outcome_columns(leaked.columns)
