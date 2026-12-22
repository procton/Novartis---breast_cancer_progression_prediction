"""Fold-isolation and preprocessing/leakage safeguard interfaces."""

from __future__ import annotations

import copy
from typing import Any, Callable, Iterable, Sequence

import pandas as pd

FORBIDDEN_FEATURE_COLUMNS = frozenset(
    {"USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY"}
)
OUTCOME_AND_ROUTING_COLUMNS = frozenset({"STUDYTYPE", "PROGRESS", "PROGRESSDAY"})


class LeakageError(ValueError):
    """Raised when an operation would violate frozen-fold isolation."""


def _normalized_column_set(columns: Iterable[str]) -> set[str]:
    return {str(column).strip().upper() for column in columns}


def assert_no_forbidden_feature_columns(
    columns: Iterable[str],
    *,
    forbidden: Iterable[str] = FORBIDDEN_FEATURE_COLUMNS,
    extra_forbidden: Iterable[str] = (),
) -> None:
    forbidden_set = _normalized_column_set([*forbidden, *extra_forbidden])
    offending = sorted(
        {
            str(column)
            for column in columns
            if str(column).strip().upper() in forbidden_set
        }
    )
    if offending:
        raise LeakageError(
            "Forbidden technical/target columns in predictor set: "
            + ", ".join(offending)
        )


def assert_no_outcome_columns(
    columns: Iterable[str],
    *,
    forbidden: Iterable[str] = OUTCOME_AND_ROUTING_COLUMNS,
) -> None:
    forbidden_set = _normalized_column_set(forbidden)
    offending = sorted(
        {
            str(column)
            for column in columns
            if str(column).strip().upper() in forbidden_set
        }
    )
    if offending:
        raise LeakageError(
            "Outcome/routing columns are not allowed in patient-local feature aggregation inputs: "
            + ", ".join(offending)
        )


def assert_disjoint_ids(
    left_ids: Iterable[str],
    right_ids: Iterable[str],
    *,
    left_name: str = "left",
    right_name: str = "right",
) -> None:
    left = {str(value) for value in left_ids}
    right = {str(value) for value in right_ids}
    overlap = len(left & right)
    if overlap:
        raise LeakageError(
            f"{left_name} and {right_name} partitions overlap for {overlap} patients (IDs omitted)"
        )


def assert_partition_integrity(
    all_ids: Iterable[str],
    partitions: dict[str, Iterable[str]],
) -> None:
    """Verify named partitions are disjoint and cover every patient exactly once."""

    universe = [str(value) for value in all_ids]
    if len(set(universe)) != len(universe):
        raise LeakageError("Reference patient ID collection contains duplicates")
    if not universe:
        raise LeakageError("Reference patient ID collection must be non-empty")
    universe_set = set(universe)
    seen: set[str] = set()
    for name, ids_iterable in partitions.items():
        ids = [str(value) for value in ids_iterable]
        ids_set = set(ids)
        if len(ids_set) != len(ids):
            raise LeakageError(f"Partition '{name}' contains duplicate patients")
        overlap = len(ids_set & seen)
        if overlap:
            raise LeakageError(
                f"Partition '{name}' overlaps previous partitions for {overlap} patients (IDs omitted)"
            )
        unknown = len(ids_set - universe_set)
        if unknown:
            raise LeakageError(
                f"Partition '{name}' contains {unknown} patients outside reference set (IDs omitted)"
            )
        seen.update(ids_set)
    missing = len(universe_set - seen)
    if missing:
        raise LeakageError(
            f"{missing} reference patients are not assigned to any partition (IDs omitted)"
        )


def assert_records_follow_patients(
    frame: pd.DataFrame,
    id_column: str,
    allowed_ids: Iterable[str],
    *,
    context: str = "records",
) -> None:
    """Verify every record belongs to an allowed patient and no ID is blank."""

    if id_column not in frame.columns:
        raise LeakageError(f"{context}: missing patient identifier column {id_column}")
    allowed = {str(value) for value in allowed_ids}
    values = frame[id_column].astype(str)
    blank = int((values.str.strip() == "").sum())
    if blank:
        raise LeakageError(f"{context}: {blank} records have empty patient identifiers")
    outside = int((~values.isin(allowed)).sum())
    if outside:
        raise LeakageError(
            f"{context}: {outside} records belong to patients outside allowed partition (IDs omitted)"
        )


class FoldIsolationGuard:
    """Reusable guard preventing validation/confirmation rows from being fitted."""

    def __init__(
        self,
        fit_ids: Iterable[str],
        *,
        protected_ids: Iterable[str] = (),
        stage: str = "general",
    ) -> None:
        fit_set = {str(value) for value in fit_ids}
        protected_set = {str(value) for value in protected_ids}
        if not fit_set:
            raise LeakageError(f"{stage}: fit partition must be non-empty")
        if any(value.strip() == "" for value in fit_set):
            raise LeakageError(f"{stage}: fit partition contains empty IDs")
        overlap = len(fit_set & protected_set)
        if overlap:
            raise LeakageError(
                f"{stage}: fit partition overlaps protected partition for {overlap} patients (IDs omitted)"
            )
        self._fit_ids = frozenset(fit_set)
        self._protected_ids = frozenset(protected_set)
        self.stage = stage

    @property
    def fit_patient_count(self) -> int:
        return len(self._fit_ids)

    @property
    def protected_patient_count(self) -> int:
        return len(self._protected_ids)

    def assert_fit_ids(self, ids: Iterable[str], *, context: str = "fit") -> None:
        values = [str(value) for value in ids]
        if not values:
            raise LeakageError(f"{self.stage}/{context}: no IDs supplied")
        blank = sum(1 for value in values if value.strip() == "")
        if blank:
            raise LeakageError(
                f"{self.stage}/{context}: {blank} empty patient identifiers"
            )
        outside = sum(1 for value in values if value not in self._fit_ids)
        if outside:
            raise LeakageError(
                f"{self.stage}/{context}: {outside} fit rows are outside the allowed training partition (IDs omitted)"
            )
        protected_hit = sum(1 for value in values if value in self._protected_ids)
        if protected_hit:
            raise LeakageError(
                f"{self.stage}/{context}: {protected_hit} protected/validation rows entered fitting (IDs omitted)"
            )

    def assert_fit_frame(
        self,
        frame: pd.DataFrame,
        *,
        id_column: str = "USUBJID",
        context: str = "fit",
        feature_columns: Sequence[str] | None = None,
    ) -> None:
        if id_column not in frame.columns:
            raise LeakageError(
                f"{self.stage}/{context}: missing patient identifier column {id_column}"
            )
        if feature_columns is not None:
            assert_no_forbidden_feature_columns(feature_columns)
        self.assert_fit_ids(frame[id_column].astype(str).tolist(), context=context)

    def fit(
        self,
        fit_callable: Callable[..., Any],
        train_frame: pd.DataFrame,
        *args: Any,
        id_column: str = "USUBJID",
        feature_columns: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        self.assert_fit_frame(
            train_frame,
            id_column=id_column,
            feature_columns=feature_columns,
            context="callable_fit",
        )
        return fit_callable(train_frame, *args, **kwargs)


class FoldSafeTransformer:
    """Two-step fit/transform wrapper that fits on training rows only.

    The wrapped fit function receives feature columns only (plus optional training target
    slice when fitted supervised) and never receives identifiers, validation rows, or
    confirmation rows. Transform mutates only a deep copy of fitted state and never
    receives outcome columns or identifiers.
    """

    def __init__(
        self,
        feature_columns: Sequence[str],
        fit_fn: Callable[..., Any],
        transform_fn: Callable[[Any, pd.DataFrame], Any],
        guard: FoldIsolationGuard,
        *,
        id_column: str = "USUBJID",
        fit_uses_target: bool = False,
        target_columns: Sequence[str] = ("PROGRESS", "PROGRESSDAY"),
    ) -> None:
        columns = [str(column) for column in feature_columns]
        if not columns:
            raise LeakageError("FoldSafeTransformer requires at least one feature column")
        if len(set(columns)) != len(columns):
            raise LeakageError("FoldSafeTransformer feature columns contain duplicates")
        assert_no_forbidden_feature_columns(columns)
        overlap = set(columns) & {str(col) for col in target_columns}
        if overlap:
            raise LeakageError(
                "Target columns cannot be feature columns: " + ", ".join(sorted(overlap))
            )
        self._feature_columns = tuple(columns)
        self._fit_fn = fit_fn
        self._transform_fn = transform_fn
        self._guard = guard
        self._id_column = id_column
        self._fit_uses_target = bool(fit_uses_target)
        self._target_columns = tuple(str(col) for col in target_columns)
        self._state: Any = None
        self._fitted = False

    @property
    def fitted(self) -> bool:
        return self._fitted

    @property
    def feature_columns(self) -> tuple[str, ...]:
        return self._feature_columns

    def fit(self, train_frame: pd.DataFrame) -> "FoldSafeTransformer":
        if self._fitted:
            raise LeakageError(
                "FoldSafeTransformer is already fitted; create a fresh instance per fold"
            )
        missing_features = [
            col for col in self._feature_columns if col not in train_frame.columns
        ]
        if missing_features:
            raise LeakageError(
                "Training frame missing feature columns: " + ", ".join(missing_features)
            )
        if self._id_column not in train_frame.columns:
            raise LeakageError(
                f"Training frame missing patient identifier column {self._id_column}"
            )
        self._guard.assert_fit_frame(
            train_frame,
            id_column=self._id_column,
            feature_columns=self._feature_columns,
            context="transformer_fit",
        )
        features = train_frame.loc[:, self._feature_columns].copy(deep=True)
        if self._fit_uses_target:
            missing_targets = [
                col for col in self._target_columns if col not in train_frame.columns
            ]
            if missing_targets:
                raise LeakageError(
                    "Supervised fit missing target columns: " + ", ".join(missing_targets)
                )
            target = train_frame.loc[:, self._target_columns].copy(deep=True)
            state = self._fit_fn(features, target)
        else:
            state = self._fit_fn(features)
        self._state = copy.deepcopy(state)
        self._fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> Any:
        if not self._fitted:
            raise LeakageError("FoldSafeTransformer must be fitted before transform")
        missing = [col for col in self._feature_columns if col not in frame.columns]
        if missing:
            raise LeakageError(
                "Transform frame missing feature columns: " + ", ".join(missing)
            )
        # Only validated feature columns are passed; IDs/targets never reach transform_fn.
        features = frame.loc[:, self._feature_columns].copy(deep=True)
        state_copy = copy.deepcopy(self._state)
        result = self._transform_fn(state_copy, features)
        try:
            result_len = len(result)
        except TypeError as exc:
            raise LeakageError("Transform function result must be sized") from exc
        if result_len != len(frame):
            raise LeakageError(
                f"Transform output length {result_len} differs from input rows {len(frame)}"
            )
        return result
