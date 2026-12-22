from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novartis_pfs.data.loader import load_table
from novartis_pfs.validation.isolation import assert_records_follow_patients
from novartis_pfs.validation.splits import (
    ConfigError,
    SplitError,
    assign_time_strata,
    build_splits_from_dataframe,
    build_validation_splits,
    largest_remainder_allocate,
    load_validation_config,
)
from novartis_pfs.validation.metric import comparable_pair_count

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "configs" / "m3_validation.json"


@pytest.fixture(scope="module")
def config() -> dict:
    return load_validation_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def actual_bundle(config: dict):
    if not (DATA_ROOT / "train.csv").is_file():
        pytest.skip("local authorized competition data not present")
    return build_validation_splits(DATA_ROOT, config)


def test_config_validation_rejects_invalid_contracts(tmp_path: Path) -> None:
    base = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert load_validation_config(CONFIG_PATH)["schema_version"] == "m3-validation-config-v1"

    def write_invalid(mutator) -> Path:
        payload = copy.deepcopy(base)
        mutator(payload)
        path = tmp_path / f"invalid_{len(list(tmp_path.iterdir()))}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    with pytest.raises(ConfigError):
        load_validation_config(
            write_invalid(lambda cfg: cfg.pop("evaluation"))
        )
    with pytest.raises(ConfigError):
        load_validation_config(
            write_invalid(lambda cfg: cfg["outer_cv"].update(repeat_seeds=[2027, 2028]))
        )
    with pytest.raises(ConfigError):
        load_validation_config(
            write_invalid(lambda cfg: cfg["confirmation"].update(target_patients=171))
        )
    with pytest.raises(ConfigError):
        load_validation_config(
            write_invalid(lambda cfg: cfg["outer_cv"].update(folds=4))
        )
    with pytest.raises(ConfigError):
        load_validation_config(
            write_invalid(
                lambda cfg: cfg["time_strata"][1].update(lower_exclusive=366)
            )
        )
    with pytest.raises(ConfigError):
        load_validation_config(
            write_invalid(
                lambda cfg: cfg["time_strata"][-1].update(upper_inclusive=2000)
            )
        )
    with pytest.raises(ConfigError):
        load_validation_config(tmp_path / "missing.json")


def test_time_strata_boundaries_include_noninteger_and_gap_free(config: dict) -> None:
    days = [
        99.5,
        100.0,
        365.0,
        365.0001,
        366.0,
        730.0,
        730.0001,
        1095.0,
        1095.0001,
        1460.0,
        1460.0001,
        2500.0,
    ]
    labels = assign_time_strata(days, config)
    assert labels.tolist() == [
        "100-365",
        "100-365",
        "100-365",
        "366-730",
        "366-730",
        "366-730",
        "731-1095",
        "731-1095",
        "1096-1460",
        "1096-1460",
        "1461+",
        "1461+",
    ]
    for invalid in ([99.0], [98.5], [float("nan")], [float("inf")]):
        with pytest.raises(SplitError):
            assign_time_strata(invalid, config)


def test_largest_remainder_allocation_exact_and_deterministic() -> None:
    cells = {"a": 33, "b": 95, "c": 196, "d": 248}
    order = ["a", "b", "c", "d"]
    first = largest_remainder_allocate(cells, 172, order)
    second = largest_remainder_allocate(cells, 172, order)
    assert first == second
    assert sum(first.values()) == 172
    assert all(0 <= first[key] <= cells[key] for key in cells)
    # Equal-size cells with target smaller than number of cells break ties deterministically by order.
    small = largest_remainder_allocate({"x": 2, "y": 2, "z": 2}, 2, ["x", "y", "z"])
    assert small == {"x": 1, "y": 1, "z": 0}
    with pytest.raises(SplitError):
        largest_remainder_allocate(cells, 0, order)
    with pytest.raises(SplitError):
        largest_remainder_allocate(cells, 9999, order)
    with pytest.raises(SplitError):
        largest_remainder_allocate(cells, 5, ["a", "b"])


def test_actual_confirmation_partition_summary_and_fingerprint(actual_bundle) -> None:
    summary = actual_bundle.confirmation.summary
    assert summary["total_labeled_patients"] == 1146
    assert summary["actual_confirmation_patients"] == 172
    assert summary["actual_development_patients"] == 974
    assert summary["fallback_applied"] is False
    assert summary["stratum_strategy"] == "event_status_x_time_strata"
    assert summary["event_counts"]["confirmation"] == {"events": 91, "censored": 81}
    assert summary["event_counts"]["development"] == {"events": 515, "censored": 459}
    assert summary["fingerprint"] == (
        "d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e"
    )
    assert summary["patient_level_membership_committed"] is False
    assert len(summary["cells"]) == 10
    assert sum(item["total"] for item in summary["cells"].values()) == 1146
    assert sum(item["confirmation"] for item in summary["cells"].values()) == 172
    assert sum(item["development"] for item in summary["cells"].values()) == 974
    assert summary["comparable_pairs"]["confirmation"] > 0
    assert summary["comparable_pairs"]["development"] > 0
    assert not (
        actual_bundle.confirmation.confirmation_ids
        & actual_bundle.confirmation.development_ids
    )
    assert (
        actual_bundle.confirmation.confirmation_ids
        | actual_bundle.confirmation.development_ids
    ) == frozenset(actual_bundle.labeled["USUBJID"])


def test_actual_nested_cv_fold_invariants_and_fingerprints(actual_bundle) -> None:
    bundle = actual_bundle
    manifest = bundle.manifest
    confirm_ids = set(bundle.confirmation.confirmation_ids)
    dev_ids = set(bundle.confirmation.development_ids)
    assert len(bundle.repeats) == 3
    assert [repeat.repeat_seed for repeat in bundle.repeats] == [2027, 2028, 2029]
    assert manifest["split_fingerprints"]["outer_repeat_sha256"] == {
        "2027": "da8be7afc47b49ed0d0d3fd53e553bd17ba85cd2afadaa3355f78a95be3fe355",
        "2028": "2bd9243731b74d5c49e4bfc69c6167515075adc9da5d6614abc9aeccbbe8f4be",
        "2029": "08aa667153b9ea60f92a177015520d2f5e60ac42c65c461866eef1124222f073",
    }
    assert len(manifest["split_fingerprints"]["outer_fold_sha256"]) == 15
    assert len(manifest["split_fingerprints"]["inner_fold_sha256"]) == 45
    assert all(manifest["invariant_checks"].values())
    assert manifest["patient_level_membership_committed"] is False

    lda = manifest["labeled_patients"] if "labeled_patients" in manifest else None
    assert lda is None
    # Raw-data fingerprints match actual files.
    assert len(manifest["raw_data_fingerprints"]) == 19
    for rel, fingerprint in manifest["raw_data_fingerprints"].items():
        raw_path = DATA_ROOT / rel
        data = raw_path.read_bytes()
        assert fingerprint["sha256"] == hashlib.sha256(data).hexdigest()
        assert fingerprint["size_bytes"] == len(data)

    for repeat in bundle.repeats:
        assert repeat.repeat_index in (0, 1, 2)
        assert len(repeat.folds) == 5
        outer_val_union: list[str] = []
        for fold in repeat.folds:
            val = set(fold.validation_ids)
            train = set(fold.training_ids)
            assert val and train
            assert not (val & train)
            assert not (val & confirm_ids)
            assert not (train & confirm_ids)
            assert val | train == dev_ids
            assert fold.fingerprint == manifest["split_fingerprints"]["outer_fold_sha256"][
                f"{repeat.repeat_seed}:{fold.outer_fold}"
            ]
            assert fold.summary["comparable_pairs"] > 0
            assert fold.summary["comparable_pairs"] == comparable_pair_count(
                bundle.labeled.loc[bundle.labeled["USUBJID"].isin(val), "days"].to_numpy(),
                bundle.labeled.loc[bundle.labeled["USUBJID"].isin(val), "event"].to_numpy(),
                minimum_event_time=99.0,
            )
            assert fold.inner_seed == int.from_bytes(
                hashlib.sha256(f"{repeat.repeat_seed}:inner:{fold.outer_fold}".encode()).digest()[:4],
                "big",
            )
            outer_val_union.extend(fold.validation_ids)
            inner_val_union: list[str] = []
            for inner in fold.inner_folds:
                inner_val = set(inner.validation_ids)
                inner_train = set(inner.training_ids)
                assert inner_val and inner_train
                assert not (inner_val & inner_train)
                assert inner_val.issubset(train)
                assert inner_train.issubset(train)
                assert not (inner_val & val)
                assert not (inner_val & confirm_ids)
                assert inner_val | inner_train == train
                assert inner.fingerprint == manifest["split_fingerprints"]["inner_fold_sha256"][
                    f"{repeat.repeat_seed}:{fold.outer_fold}:{inner.inner_fold}"
                ]
                assert inner.summary["comparable_pairs"] > 0
                inner_val_union.extend(inner.validation_ids)
            assert len(inner_val_union) == len(train)
            assert set(inner_val_union) == train
        assert len(outer_val_union) == len(dev_ids)
        assert set(outer_val_union) == dev_ids
        assert repeat.fingerprint == manifest["split_fingerprints"]["outer_repeat_sha256"][
            str(repeat.repeat_seed)
        ]

    text = json.dumps(manifest) + json.dumps(bundle.confirmation.summary)
    all_ids = set(bundle.labeled["USUBJID"].tolist())
    assert not any(patient_id in text for patient_id in all_ids)


def test_split_construction_reproducible_and_row_order_invariant(
    actual_bundle, config: dict
) -> None:
    main = load_table(DATA_ROOT / "train.csv")
    base = build_splits_from_dataframe(main, config)
    rerun = build_splits_from_dataframe(main, config)
    assert base.manifest == rerun.manifest
    assert base.confirmation.fingerprint == actual_bundle.confirmation.fingerprint
    assert base.confirmation.fingerprint == rerun.confirmation.fingerprint
    shuffled = main.sample(frac=1.0, random_state=4242).reset_index(drop=True)
    assert not shuffled["USUBJID"].equals(main["USUBJID"])
    shuffled_bundle = build_splits_from_dataframe(shuffled, config)
    assert shuffled_bundle.confirmation.fingerprint == base.confirmation.fingerprint
    assert shuffled_bundle.manifest == base.manifest
    assert not any(
        "USUBJID" in repeat.summary or "USUBJID" in fold.summary
        for repeat in shuffled_bundle.repeats
        for fold in repeat.folds
    )
    # Internal confirmation-ID pass-through must never leak into manifest config.
    assert "_confirmation_ids_internal" not in json.dumps(shuffled_bundle.manifest)
    assert "_confirmation_ids_internal" not in json.dumps(base.manifest)


def test_synthetic_small_cells_record_explicit_fallbacks(config: dict) -> None:
    cfg = copy.deepcopy(config)
    cfg["confirmation"]["target_patients"] = 2
    rows = []
    patient_idx = 1
    # 10 observed events in earliest stratum; 10 censored spread over later strata.
    for idx in range(10):
        rows.append(
            {
                "USUBJID": f"{patient_idx:016x}",
                "STUDYTYPE": "2",
                "PROGRESS": "1",
                "PROGRESSDAY": str(100.0 + idx * 0.5),
            }
        )
        patient_idx += 1
    censored_days = [400.0] * 2 + [800.0] * 2 + [1100.0] * 2 + [1500.0] * 4
    for day in censored_days:
        rows.append(
            {
                "USUBJID": f"{patient_idx:016x}",
                "STUDYTYPE": "2",
                "PROGRESS": "0",
                "PROGRESSDAY": str(day),
            }
        )
        patient_idx += 1
    frame = pd.DataFrame(rows)
    bundle = build_splits_from_dataframe(frame, cfg)
    summary = bundle.confirmation.summary
    assert summary["target_confirmation_patients"] == 2
    assert summary["actual_confirmation_patients"] == 2
    assert summary["actual_development_patients"] == 18
    assert summary["fallback_applied"] is True
    assert summary["stratum_strategy"] == "event_status_only"
    assert summary["fallback_reason"]
    assert all(repeat.summary["fallback_applied"] is True for repeat in bundle.repeats)
    assert all(
        fold.summary["inner_fallback_applied"] is True
        for repeat in bundle.repeats
        for fold in repeat.folds
    )
    assert all(bundle.manifest["invariant_checks"].values())


def test_longitudinal_records_follow_patient_partitions(actual_bundle) -> None:
    ecg = load_table(DATA_ROOT / "train" / "ECG.csv")
    repeat = actual_bundle.repeats[0]
    fold = repeat.folds[0]
    val_ids = set(fold.validation_ids)
    train_ids = set(fold.training_ids)
    confirm_ids = set(actual_bundle.confirmation.confirmation_ids)
    val_rows = ecg.loc[ecg["USUBJID"].isin(val_ids)]
    train_rows = ecg.loc[ecg["USUBJID"].isin(train_ids)]
    confirm_rows = ecg.loc[ecg["USUBJID"].isin(confirm_ids)]
    dev_rows = ecg.loc[ecg["USUBJID"].isin(val_ids | train_ids)]
    assert_records_follow_patients(val_rows, "USUBJID", val_ids, context="ECG validation")
    assert_records_follow_patients(train_rows, "USUBJID", train_ids, context="ECG outer train")
    assert set(val_rows["USUBJID"]) & set(train_rows["USUBJID"]) == set()
    assert len(val_rows) + len(train_rows) == len(dev_rows)
    assert set(confirm_rows["USUBJID"]) & set(dev_rows["USUBJID"]) == set()
    assert len(confirm_rows) > 0
    assert len(val_rows) > 0 and len(train_rows) > 0
    # All rows of a validation patient with ECG coverage stay in the validation fold.
    val_ids_with_ecg = sorted(set(val_ids) & set(ecg["USUBJID"]))
    assert val_ids_with_ecg
    for patient in val_ids_with_ecg[:3]:
        subset = ecg.loc[ecg["USUBJID"] == patient, "USUBJID"]
        assert len(subset) > 0
        assert set(subset) == {patient}
