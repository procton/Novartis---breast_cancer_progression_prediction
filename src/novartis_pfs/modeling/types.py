"""Strictly separated modeling inputs: X, targets, patient alignment, metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.validation.isolation import (
    LeakageError,
    assert_no_forbidden_feature_columns,
    assert_partition_integrity,
)

ID_PATTERN = re.compile(r"^[0-9a-f]{16}$")


class ModelingDataError(ValueError):
    """Invalid modeling data separation contract."""


@dataclass(frozen=True)
class SurvivalTargets:
    """Event indicators and survival times, physically separate from features/IDs."""

    event: np.ndarray
    time: np.ndarray

    def __post_init__(self) -> None:
        event_arr = np.asarray(self.event)
        time_arr = np.asarray(self.time, dtype=float)
        if event_arr.ndim != 1 or time_arr.ndim != 1:
            raise ModelingDataError("Survival targets must be one-dimensional")
        if len(event_arr) != len(time_arr):
            raise ModelingDataError("Event and time targets must have equal length")
        if len(event_arr) == 0:
            raise ModelingDataError("Survival targets must be non-empty")
        if event_arr.dtype == np.bool_:
            event_float = event_arr.astype(float)
        else:
            try:
                event_float = event_arr.astype(float)
            except (TypeError, ValueError) as exc:
                raise ModelingDataError("Event indicators must be numeric 0/1") from exc
        if not np.all(np.isfinite(event_float)) or not np.all(
            np.isin(event_float, [0.0, 1.0])
        ):
            raise ModelingDataError("Event indicators must be valid 0/1 values")
        if not np.all(np.isfinite(time_arr)) or not np.all(time_arr > 99.0):
            raise ModelingDataError(
                "Survival times must be finite and >99 (Day-99 landmark contract)"
            )
        event_int = event_float.astype(int)
        time_copy = np.array(time_arr, dtype=float, copy=True)
        event_int.setflags(write=False)
        time_copy.setflags(write=False)
        object.__setattr__(self, "event", event_int)
        object.__setattr__(self, "time", time_copy)

    @classmethod
    def from_raw(
        cls,
        raw_frame: pd.DataFrame,
        *,
        progress_col: str = "PROGRESS",
        day_col: str = "PROGRESSDAY",
    ) -> "SurvivalTargets":
        required = [progress_col, day_col]
        missing = [col for col in required if col not in raw_frame.columns]
        if missing:
            raise ModelingDataError(
                f"Raw target table missing columns: {', '.join(missing)}"
            )
        progress = pd.to_numeric(raw_frame[progress_col], errors="coerce")
        days = pd.to_numeric(raw_frame[day_col], errors="coerce")
        if progress.isna().any() or days.isna().any():
            raise ModelingDataError("Target conversion produced missing/non-numeric values")
        return cls(event=progress.to_numpy(), time=days.to_numpy(dtype=float))

    def __len__(self) -> int:
        return int(len(self.event))

    def take(self, indices: Sequence[int] | np.ndarray) -> "SurvivalTargets":
        idx = np.asarray(indices, dtype=int)
        return SurvivalTargets(event=self.event[idx], time=self.time[idx])


@dataclass(frozen=True)
class PatientAlignment:
    """Opaque patient identifiers kept separate for alignment only."""

    patient_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        ids = tuple(str(value) for value in self.patient_ids)
        if not ids:
            raise ModelingDataError("Patient alignment must be non-empty")
        if any(not value.strip() for value in ids):
            raise ModelingDataError("Patient identifiers must be non-empty")
        if any(not ID_PATTERN.fullmatch(value) for value in ids):
            raise ModelingDataError("Patient identifiers must be 16-char lowercase hex strings")
        if len(set(ids)) != len(ids):
            raise ModelingDataError("Patient identifiers must be unique")
        object.__setattr__(self, "patient_ids", ids)

    def __len__(self) -> int:
        return len(self.patient_ids)

    def take(self, indices: Sequence[int] | np.ndarray) -> "PatientAlignment":
        idx = np.asarray(indices, dtype=int)
        return PatientAlignment(patient_ids=tuple(self.patient_ids[i] for i in idx))


@dataclass(frozen=True)
class StudyMetadata:
    """Study-type routing metadata, never a predictor."""

    study_type: tuple[str, ...]

    def __post_init__(self) -> None:
        values = tuple(str(value).strip() for value in self.study_type)
        if not values:
            raise ModelingDataError("Study metadata must be non-empty")
        if any(value not in {"1", "2"} for value in values):
            raise ModelingDataError("Study type metadata values must be 1 or 2")
        object.__setattr__(self, "study_type", values)

    def __len__(self) -> int:
        return len(self.study_type)

    def take(self, indices: Sequence[int] | np.ndarray) -> "StudyMetadata":
        idx = np.asarray(indices, dtype=int)
        return StudyMetadata(study_type=tuple(self.study_type[i] for i in idx))


@dataclass(frozen=True)
class FeatureDataset:
    """One-row-per-patient feature matrix separated from targets/IDs/metadata."""

    X: pd.DataFrame
    targets: SurvivalTargets
    alignment: PatientAlignment
    metadata: StudyMetadata
    feature_space: str
    manifest: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.X, pd.DataFrame):
            raise ModelingDataError("X must be a pandas DataFrame")
        columns = [str(column) for column in self.X.columns]
        if len(set(columns)) != len(columns):
            raise ModelingDataError("X contains duplicate feature columns")
        try:
            assert_no_forbidden_feature_columns(columns)
        except LeakageError as exc:
            raise ModelingDataError(str(exc)) from exc
        if len(self.X) != len(self.targets) or len(self.X) != len(self.alignment):
            raise ModelingDataError("X/targets/alignment row counts differ")
        if len(self.X) != len(self.metadata):
            raise ModelingDataError("X/metadata row counts differ")
        if any(str(column) in {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"} for column in columns):
            raise ModelingDataError("Forbidden technical/target column present in X")

    @property
    def n_patients(self) -> int:
        return int(len(self.X))

    @property
    def feature_count(self) -> int:
        return int(self.X.shape[1])


@dataclass(frozen=True)
class FoldPartition:
    """A single physically separated fold side (train or validation)."""

    X: pd.DataFrame
    targets: SurvivalTargets
    alignment: PatientAlignment
    metadata: StudyMetadata
    role: str


def split_feature_dataset(
    dataset: FeatureDataset,
    train_ids: Iterable[str],
    validation_ids: Iterable[str],
) -> tuple[FoldPartition, FoldPartition]:
    """Split a FeatureDataset into strictly separated train/validation partitions."""

    index_by_id = {pid: idx for idx, pid in enumerate(dataset.alignment.patient_ids)}
    train_list = [str(pid) for pid in train_ids]
    val_list = [str(pid) for pid in validation_ids]
    all_ids = list(dataset.alignment.patient_ids)
    assert_partition_integrity(
        all_ids,
        {"train": train_list, "validation": val_list},
    )
    train_idx = np.array([index_by_id[pid] for pid in train_list], dtype=int)
    val_idx = np.array([index_by_id[pid] for pid in val_list], dtype=int)

    def _make(idx: np.ndarray, ids: list[str], role: str) -> FoldPartition:
        X_subset = dataset.X.iloc[idx].reset_index(drop=True).copy(deep=True)
        try:
            assert_no_forbidden_feature_columns(X_subset.columns)
        except LeakageError as exc:
            raise ModelingDataError(str(exc)) from exc
        return FoldPartition(
            X=X_subset,
            targets=dataset.targets.take(idx),
            alignment=PatientAlignment(patient_ids=tuple(ids)),
            metadata=dataset.metadata.take(idx),
            role=role,
        )

    return _make(train_idx, train_list, "train"), _make(val_idx, val_list, "validation")


def split_fold_partition(
    partition: FoldPartition,
    train_ids: Iterable[str],
    validation_ids: Iterable[str],
) -> tuple[FoldPartition, FoldPartition]:
    """Split an existing FoldPartition (e.g. outer-train) into nested inner partitions."""

    index_by_id = {pid: idx for idx, pid in enumerate(partition.alignment.patient_ids)}
    train_list = [str(pid) for pid in train_ids]
    val_list = [str(pid) for pid in validation_ids]
    all_ids = list(partition.alignment.patient_ids)
    assert_partition_integrity(
        all_ids,
        {"inner_train": train_list, "inner_validation": val_list},
    )
    train_idx = np.array([index_by_id[pid] for pid in train_list], dtype=int)
    val_idx = np.array([index_by_id[pid] for pid in val_list], dtype=int)

    def _make(idx: np.ndarray, ids: list[str], role: str) -> FoldPartition:
        X_subset = partition.X.iloc[idx].reset_index(drop=True).copy(deep=True)
        try:
            assert_no_forbidden_feature_columns(X_subset.columns)
        except LeakageError as exc:
            raise ModelingDataError(str(exc)) from exc
        return FoldPartition(
            X=X_subset,
            targets=partition.targets.take(idx),
            alignment=PatientAlignment(patient_ids=tuple(ids)),
            metadata=partition.metadata.take(idx),
            role=role,
        )

    return _make(train_idx, train_list, "train"), _make(val_idx, val_list, "validation")


def align_predictions_to_ids(
    reference_ids: Sequence[str],
    prediction_ids: Sequence[str],
    predictions: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Align prediction vector strictly by identifier outside the predictor matrix."""

    from novartis_pfs.validation.metric import align_predictions_by_id

    return align_predictions_by_id(reference_ids, prediction_ids, predictions)
