from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import pytest

from novartis_pfs.data.schema import (
    SUBMISSION_COLUMNS,
    SUPPLEMENTARY_SPECS,
    TARGET_COLUMNS,
)

BASE_FEATURE_COLUMNS: tuple[str, ...] = (
    "USUBJID",
    "STUDYTYPE",
    "STAGEINITDAY",
) + tuple(f"FEATURE_{index:03d}" for index in range(290))
TRAIN_COLUMNS: tuple[str, ...] = BASE_FEATURE_COLUMNS + TARGET_COLUMNS

DEFAULT_TRAIN_IDS = (
    "0000000000000001",
    "0000000000000002",
    "0000000000000003",
)
DEFAULT_TEST_IDS = (
    "00000000000000a1",
    "00000000000000a2",
)

_SUPPLEMENTARY_VALUES: dict[str, dict[str, str]] = {
    "ECG": {
        "ECGDAY": "10.0",
        "QTCFTIME": "400.0",
        "QTINTERV": "400.0",
        "QTINTERCAT": "1",
        "QRSINTERV": "90.0",
        "PRINTERV": "160.0",
        "RRINTERV": "800.0",
        "EGHEARTRAT": "70.0",
    },
    "ECOG": {"ECOGDAY": "10.0", "ECOG": "1"},
    "PriorMED": {
        "PTMEDNAM": "1",
        "PTMEDSTARTDAY": "10.0",
        "PTMEDENDDAY": "",
        "PTMEDSET": "1",
        "PTMEDBRESP": "",
        "PTMEDREAS": "",
    },
    "PriorRAD": {
        "RADIOSTARTDAY": "10.0",
        "RADIOENDDAY": "20.0",
        "RADIOSET": "1",
        "RADIOLOC": "1",
    },
    "PriorSUR": {"SURGERYDAY": "10.0", "SURGERYRESIDIS": "1"},
    "QS1": {
        "QSDAY": "10.0",
        "SCORE1": "80.0",
        "SCORE2": "70.0",
        "SCORE3": "30.0",
    },
    "QS2": {"QSDAY": "10.0", "SCORE4": "20.0", "SCORE5": "80.0"},
    "VS": {
        "VSTESTDAY": "10.0",
        "HRTRATE": "70.0",
        "DIABP": "80.0",
        "SYSBP": "120.0",
        "WEIGHT": "65.0",
        "HEIGHT": "165.0",
    },
}


def write_csv(path: Path, rows: Iterable[Iterable[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerows(rows)


def read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def make_valid_dataset(
    root: Path,
    train_ids: Iterable[str] = DEFAULT_TRAIN_IDS,
    test_ids: Iterable[str] = DEFAULT_TEST_IDS,
) -> Path:
    train_ids = list(train_ids)
    test_ids = list(test_ids)
    root.mkdir(parents=True, exist_ok=True)

    train_rows: list[list[str]] = [list(TRAIN_COLUMNS)]
    for index, patient_id in enumerate(train_ids):
        values = {column: "0.0" for column in BASE_FEATURE_COLUMNS}
        values["USUBJID"] = patient_id
        values["STUDYTYPE"] = "2"
        values["STAGEINITDAY"] = "-5.0"
        values["PROGRESS"] = "1" if index % 2 == 0 else "0"
        values["PROGRESSDAY"] = "150.0" if index % 2 == 0 else "250.0"
        train_rows.append([values[column] for column in TRAIN_COLUMNS])
    write_csv(root / "train.csv", train_rows)

    test_rows: list[list[str]] = [list(BASE_FEATURE_COLUMNS)]
    for index, patient_id in enumerate(test_ids):
        values = {column: "0.0" for column in BASE_FEATURE_COLUMNS}
        values["USUBJID"] = patient_id
        values["STUDYTYPE"] = "1" if index % 2 == 0 else "2"
        values["STAGEINITDAY"] = "-5.0"
        test_rows.append([values[column] for column in BASE_FEATURE_COLUMNS])
    write_csv(root / "test.csv", test_rows)

    submission_rows: list[list[str]] = [list(SUBMISSION_COLUMNS)]
    submission_rows.extend([patient_id, "0.0"] for patient_id in test_ids)
    write_csv(root / "sample_submission.csv", submission_rows)

    for split, ids in (("train", train_ids), ("test", test_ids)):
        for spec in SUPPLEMENTARY_SPECS:
            rows: list[list[str]] = [list(spec.columns)]
            for patient_id in ids:
                values = {"USUBJID": patient_id, **_SUPPLEMENTARY_VALUES[spec.name]}
                rows.append([values.get(column, "") for column in spec.columns])
            write_csv(root / split / spec.filename, rows)
    return root


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    return make_valid_dataset(tmp_path / "data")
