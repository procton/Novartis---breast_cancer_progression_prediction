"""Documented schema expectations for the local inventory contract."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TableSpec:
    name: str
    filename: str
    columns: tuple[str, ...]
    day_columns: tuple[str, ...]
    candidate_key_columns: tuple[str, ...]


SUPPLEMENTARY_SPECS: tuple[TableSpec, ...] = (
    TableSpec(
        name="ECG",
        filename="ECG.csv",
        columns=(
            "USUBJID",
            "ECGDAY",
            "QTCFTIME",
            "QTINTERV",
            "QTINTERCAT",
            "QRSINTERV",
            "PRINTERV",
            "RRINTERV",
            "EGHEARTRAT",
        ),
        day_columns=("ECGDAY",),
        candidate_key_columns=("USUBJID", "ECGDAY"),
    ),
    TableSpec(
        name="ECOG",
        filename="ECOG.csv",
        columns=("USUBJID", "ECOGDAY", "ECOG"),
        day_columns=("ECOGDAY",),
        candidate_key_columns=("USUBJID", "ECOGDAY"),
    ),
    TableSpec(
        name="PriorMED",
        filename="PriorMED.csv",
        columns=(
            "USUBJID",
            "PTMEDNAM",
            "PTMEDSTARTDAY",
            "PTMEDENDDAY",
            "PTMEDSET",
            "PTMEDBRESP",
            "PTMEDREAS",
        ),
        day_columns=("PTMEDSTARTDAY", "PTMEDENDDAY"),
        candidate_key_columns=("USUBJID", "PTMEDNAM", "PTMEDSTARTDAY"),
    ),
    TableSpec(
        name="PriorRAD",
        filename="PriorRAD.csv",
        columns=(
            "USUBJID",
            "RADIOSTARTDAY",
            "RADIOENDDAY",
            "RADIOSET",
            "RADIOLOC",
        ),
        day_columns=("RADIOSTARTDAY", "RADIOENDDAY"),
        candidate_key_columns=("USUBJID", "RADIOSTARTDAY"),
    ),
    TableSpec(
        name="PriorSUR",
        filename="PriorSUR.csv",
        columns=("USUBJID", "SURGERYDAY", "SURGERYRESIDIS"),
        day_columns=("SURGERYDAY",),
        candidate_key_columns=("USUBJID", "SURGERYDAY"),
    ),
    TableSpec(
        name="QS1",
        filename="QS1.csv",
        columns=("USUBJID", "QSDAY", "SCORE1", "SCORE2", "SCORE3"),
        day_columns=("QSDAY",),
        candidate_key_columns=("USUBJID", "QSDAY"),
    ),
    TableSpec(
        name="QS2",
        filename="QS2.csv",
        columns=("USUBJID", "QSDAY", "SCORE4", "SCORE5"),
        day_columns=("QSDAY",),
        candidate_key_columns=("USUBJID", "QSDAY"),
    ),
    TableSpec(
        name="VS",
        filename="VS.csv",
        columns=(
            "USUBJID",
            "VSTESTDAY",
            "HRTRATE",
            "DIABP",
            "SYSBP",
            "WEIGHT",
            "HEIGHT",
        ),
        day_columns=("VSTESTDAY",),
        candidate_key_columns=("USUBJID", "VSTESTDAY"),
    ),
)

TARGET_COLUMNS: tuple[str, ...] = ("PROGRESS", "PROGRESSDAY")
MAIN_REQUIRED_COLUMNS: tuple[str, ...] = ("USUBJID", "STUDYTYPE")
MAIN_FEATURE_DAY_COLUMNS: tuple[str, ...] = ("STAGEINITDAY",)
SUBMISSION_COLUMNS: tuple[str, ...] = ("USUBJID", "prediction")
VALID_STUDY_TYPES: frozenset[str] = frozenset({"1", "2"})
VALID_PROGRESS_VALUES: frozenset[str] = frozenset({"0", "1"})


@dataclass(frozen=True)
class DatasetExpectations:
    """Expected competition-contract counts; override only for synthetic fixtures."""

    train_columns: int | None = 295
    test_columns: int | None = 293
    train_patients: int | None = 1146
    test_patients: int | None = None


DEFAULT_EXPECTATIONS = DatasetExpectations()
