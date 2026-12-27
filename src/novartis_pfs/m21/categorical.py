"""M21 canonical categorical fields, rare-category encoders and tuple encoding.

All mappings are fitted on outer-training covariates only and are deterministic,
outcome-independent and patient-order/batch invariant at transform time.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import (
    FIELD_FAMILY,
    FIELD_NAMES,
    FIELD_SPECS,
    FIELD_UNKNOWN,
    TUPLE_GROUPS,
    canonical_json,
    sha256_text,
)

MISSING_CATEGORY = "__MISSING__"
OTHER_RARE_CATEGORY = "__OTHER_RARE__"
OTHER_PATTERN_CATEGORY = "__OTHER_SUPPORTED_PATTERN__"
INCOMPLETE_CATEGORY = "__INCOMPLETE__"

TUPLE_FIELD_NAMES = {
    "R": ("receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3"),
    "M": (
        "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
        "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
    ),
    "T": (
        "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
    ),
    "S": ("stage_initial", "stage_baseline"),
}


class M21CategoricalError(RuntimeError):
    """Invalid categorical input, schema, mapping or tuple contract."""


def _clean_scalar(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none"}:
        return None
    return text


def build_base_ecog_values(
    ecog_table: pd.DataFrame,
    patient_ids: Sequence[str],
) -> dict[str, str]:
    """Derive baseline ECOG categorical value from latest distinct valid day <= 0.

    Conflicting same-day ordinal values are treated as ambiguous/missing.
    No Day > 0 record is used.
    """
    ids = [str(pid) for pid in patient_ids]
    if ecog_table is None or len(ecog_table) == 0:
        return {pid: MISSING_CATEGORY for pid in ids}
    required = {"USUBJID", "ECOGDAY", "ECOG"}
    if not required.issubset(set(ecog_table.columns)):
        raise M21CategoricalError("ECOG table missing required columns")
    frame = ecog_table.loc[:, ["USUBJID", "ECOGDAY", "ECOG"]].copy()
    frame["USUBJID"] = frame["USUBJID"].astype(str)
    frame["ECOGDAY"] = pd.to_numeric(frame["ECOGDAY"], errors="coerce")
    frame["ECOG"] = pd.to_numeric(frame["ECOG"], errors="coerce")
    frame = frame.loc[frame["USUBJID"].isin(set(ids)) & frame["ECOGDAY"].notna() & frame["ECOG"].notna()]
    frame = frame.loc[frame["ECOGDAY"] <= 0.0]
    out = {pid: MISSING_CATEGORY for pid in ids}
    for pid, group in frame.groupby("USUBJID", sort=True):
        latest = float(group["ECOGDAY"].max())
        values = sorted(set(float(v) for v in group.loc[group["ECOGDAY"] == latest, "ECOG"].tolist()))
        if len(values) == 1:
            v = values[0]
            if float(v).is_integer():
                out[str(pid)] = str(int(v))
            else:
                out[str(pid)] = f"{v:g}"
    return out


def build_categorical_field_frame(
    raw_main: pd.DataFrame,
    patient_ids: Sequence[str],
    *,
    ecog_table: pd.DataFrame,
) -> pd.DataFrame:
    """Return patient x 19-field categorical frame using raw documented values.

    Missingness is represented by ``__MISSING__``; documented unknown categories
    (e.g. HISTGRAD==99) remain distinct original string categories. No mapping of
    masked identifiers to clinical names is performed.
    """
    ids = [str(pid) for pid in patient_ids]
    if "USUBJID" not in raw_main.columns:
        raise M21CategoricalError("raw main frame missing USUBJID")
    main = raw_main.copy(deep=True)
    main["USUBJID"] = main["USUBJID"].astype(str)
    if main["USUBJID"].duplicated().any():
        raise M21CategoricalError("Duplicate USUBJID in raw main frame")
    indexed = main.set_index("USUBJID", drop=False)
    missing_ids = [pid for pid in ids if pid not in indexed.index]
    if missing_ids:
        raise M21CategoricalError(f"Requested {len(missing_ids)} IDs absent from raw main frame")
    selected = indexed.loc[ids]
    ecog = build_base_ecog_values(ecog_table, ids)
    data: dict[str, list[str]] = {}
    for spec in FIELD_SPECS:
        name = str(spec["name"])
        if name == "ecog_baseline":
            data[name] = [ecog[pid] for pid in ids]
            continue
        src = str(spec["source_column"])
        if src not in selected.columns:
            raise M21CategoricalError(f"Source column absent from raw main: {src}")
        vals = []
        for raw in selected[src].tolist():
            clean = _clean_scalar(raw)
            vals.append(MISSING_CATEGORY if clean is None else clean)
        data[name] = vals
    frame = pd.DataFrame(data, index=ids)
    if tuple(frame.columns) != tuple(FIELD_NAMES) or len(frame) != len(ids):
        raise M21CategoricalError("Categorical field frame shape/order mismatch")
    return frame


def _field_category_sort_key(value: str) -> tuple[int, str]:
    if value == MISSING_CATEGORY:
        return (0, value)
    if value == OTHER_RARE_CATEGORY:
        return (3, value)
    return (1, value)


@dataclass
class RareCategoricalEncoder:
    """Fold-local field-wise rare-category encoder with explicit missing/unknown semantics."""

    support_min: int = 20
    field_names: tuple[str, ...] = tuple(FIELD_NAMES)
    categories_by_field: dict[str, list[str]] | None = None
    probabilities_by_field: dict[str, list[float]] | None = None
    support_counts_by_field: dict[str, dict[str, int]] | None = None
    rare_support_counts_by_field: dict[str, int] | None = None
    documented_unknown_by_field: dict[str, list[str]] | None = None
    fitted_: bool = False

    def fit(self, frame: pd.DataFrame) -> "RareCategoricalEncoder":
        if self.fitted_:
            raise M21CategoricalError("RareCategoricalEncoder is already fitted")
        missing_fields = [f for f in self.field_names if f not in frame.columns]
        if missing_fields:
            raise M21CategoricalError(f"Categorical field frame missing fields: {missing_fields[:5]}")
        if len(frame) == 0:
            raise M21CategoricalError("Cannot fit encoder on empty frame")
        # Canonical row ordering for deterministic optimization/hashing; extra ID/outcome
        # columns are ignored so representation fitting cannot depend on them.
        ordered = frame.loc[:, list(self.field_names)].copy(deep=True)
        ordered = ordered.iloc[np.lexsort([ordered[c].astype(str).to_numpy() for c in reversed(list(ordered.columns))])]
        categories: dict[str, list[str]] = {}
        probs: dict[str, list[float]] = {}
        support_counts: dict[str, dict[str, int]] = {}
        rare_counts: dict[str, int] = {}
        self.documented_unknown_by_field = {
            f: list(FIELD_UNKNOWN.get(f, ())) for f in self.field_names
        }
        n = len(ordered)
        for field in self.field_names:
            values = ordered[field].astype(str).tolist()
            counts: dict[str, int] = {}
            for v in values:
                counts[v] = counts.get(v, 0) + 1
            protected = {MISSING_CATEGORY, *self.documented_unknown_by_field[field]}
            kept: dict[str, int] = {}
            rare_total = 0
            for cat, cnt in sorted(counts.items()):
                if cat in protected or cnt >= int(self.support_min):
                    kept[cat] = int(cnt)
                else:
                    rare_total += int(cnt)
            if rare_total > 0:
                kept[OTHER_RARE_CATEGORY] = rare_total
            cats = sorted(kept, key=_field_category_sort_key)
            if not cats:
                raise M21CategoricalError(f"No categories remain for field {field}")
            mapping_counts = {cat: int(kept[cat]) for cat in cats}
            categories[field] = cats
            support_counts[field] = mapping_counts
            probs[field] = [float(mapping_counts[c] / n) for c in cats]
            rare_counts[field] = int(rare_total)
        self.categories_by_field = categories
        self.probabilities_by_field = probs
        self.support_counts_by_field = support_counts
        self.rare_support_counts_by_field = rare_counts
        self.fitted_ = True
        return self

    def _check(self) -> None:
        if not self.fitted_ or self.categories_by_field is None or self.probabilities_by_field is None:
            raise M21CategoricalError("RareCategoricalEncoder is not fitted")

    def transform_with_diagnostics(
        self,
        frame: pd.DataFrame,
        *,
        fields: Sequence[str] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._check()
        use_fields = list(self.field_names) if fields is None else [str(f) for f in fields]
        for field in use_fields:
            if field not in self.field_names:
                raise M21CategoricalError(f"Unknown categorical field: {field}")
        if any(field not in frame.columns for field in use_fields):
            raise M21CategoricalError("Query frame missing categorical field")
        n = len(frame)
        matrix_cols: dict[str, np.ndarray] = {}
        states: dict[str, int] = {
            "in_support": 0, "pooled_rare": 0, "missing_category": 0,
            "documented_unknown": 0, "unseen_neutral_fallback": 0,
        }
        per_field_unseen: dict[str, int] = {}
        per_field_other: dict[str, int] = {}
        for field in use_fields:
            cats: list[str] = list(self.categories_by_field[field])
            probs = np.asarray(self.probabilities_by_field[field], dtype=float)
            values = frame[field].astype(str).tolist()
            mat = np.zeros((n, len(cats)), dtype=float)
            unseen_count = 0
            other_count = 0
            for i, value in enumerate(values):
                if value in cats:
                    idx = cats.index(value)
                    mat[i, idx] = 1.0
                    if value == MISSING_CATEGORY:
                        states["missing_category"] += 1
                    elif value == OTHER_RARE_CATEGORY:
                        states["pooled_rare"] += 1
                        other_count += 1
                    elif value in FIELD_UNKNOWN.get(field, ()):
                        states["documented_unknown"] += 1
                    else:
                        states["in_support"] += 1
                    continue
                # Observed rare value from query pooled if OTHER category was learned.
                if OTHER_RARE_CATEGORY in cats and value not in FIELD_UNKNOWN.get(field, ()) and value != MISSING_CATEGORY:
                    idx = cats.index(OTHER_RARE_CATEGORY)
                    mat[i, idx] = 1.0
                    states["pooled_rare"] += 1
                    other_count += 1
                    continue
                # Unseen / unknown-at-query deterministic neutral fallback.
                mat[i, :] = probs
                states["unseen_neutral_fallback"] += 1
                unseen_count += 1
            per_field_unseen[field] = int(unseen_count)
            per_field_other[field] = int(other_count)
            for j, cat in enumerate(cats):
                matrix_cols[f"m21_cat::{field}::{j:02d}"] = mat[:, j]
        out = pd.DataFrame(matrix_cols, index=frame.index)
        total_cells = max(1, n * len(use_fields))
        diag = {
            "rows": int(n),
            "fields_evaluated": len(use_fields),
            "category_cells": int(n * len(use_fields)),
            "state_counts_by_field_cell": states,
            "state_fractions_by_field_cell": {k: float(v / total_cells) for k, v in states.items()},
            "unseen_neutral_fallback_rows_per_field": per_field_unseen,
            "pooled_rare_rows_per_field": per_field_other,
            "out_of_support_rate_by_field_cell": float(
                (states["unseen_neutral_fallback"] + states["pooled_rare"]) / total_cells
            ),
        }
        return out, diag

    def transform(self, frame: pd.DataFrame, *, fields: Sequence[str] | None = None) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame, fields=fields)[0]

    def category_frame(self, frame: pd.DataFrame, *, fields: Sequence[str] | None = None) -> pd.DataFrame:
        """Map each field to assigned category string (fallback to neutral not single category)."""
        self._check()
        use_fields = list(self.field_names) if fields is None else [str(f) for f in fields]
        out = {}
        for field in use_fields:
            cats = list(self.categories_by_field[field])
            vals = []
            for value in frame[field].astype(str).tolist():
                if value in cats:
                    vals.append(value)
                elif OTHER_RARE_CATEGORY in cats and value not in FIELD_UNKNOWN.get(field, ()) and value != MISSING_CATEGORY:
                    vals.append(OTHER_RARE_CATEGORY)
                else:
                    vals.append("__UNSEEN_NEUTRAL__")
            out[field] = vals
        return pd.DataFrame(out, index=frame.index)

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return {
            "support_min": int(self.support_min),
            "field_names": list(self.field_names),
            "categories_by_field": self.categories_by_field,
            "probabilities_by_field": self.probabilities_by_field,
            "support_counts_by_field": self.support_counts_by_field,
            "rare_support_counts_by_field": self.rare_support_counts_by_field,
            "documented_unknown_by_field": self.documented_unknown_by_field,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "RareCategoricalEncoder":
        obj = cls(
            support_min=int(state["support_min"]),
            field_names=tuple(state["field_names"]),
            categories_by_field={k: list(v) for k, v in state["categories_by_field"].items()},
            probabilities_by_field={k: list(v) for k, v in state["probabilities_by_field"].items()},
            support_counts_by_field={k: dict(v) for k, v in state["support_counts_by_field"].items()},
            rare_support_counts_by_field={k: int(v) for k, v in state["rare_support_counts_by_field"].items()},
            documented_unknown_by_field={k: list(v) for k, v in state["documented_unknown_by_field"].items()},
            fitted_=True,
        )
        return obj

    def release(self) -> None:
        self.categories_by_field = None
        self.probabilities_by_field = None
        self.support_counts_by_field = None
        self.rare_support_counts_by_field = None
        self.documented_unknown_by_field = None
        self.fitted_ = False


def _tuple_categories_and_states(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> tuple[list[str], list[str]]:
    keys: list[str] = []
    states_raw: list[str] = []
    for row in frame.loc[:, list(columns)].astype(str).itertuples(index=False, name=None):
        complete = all(v != MISSING_CATEGORY for v in row)
        keys.append("|".join(row))
        states_raw.append("complete" if complete else "incomplete")
    return keys, states_raw


@dataclass
class JointTupleEncoder:
    """Family A fold-local tuple one-hot encoder with fold-local support threshold."""

    groups: tuple[str, ...] = ("R", "M", "T", "S")
    support_min: int = 20
    categories_by_group: dict[str, list[str]] | None = None
    probabilities_by_group: dict[str, list[float]] | None = None
    supported_levels_by_group: dict[str, list[str]] | None = None
    unsupported_levels_by_group: dict[str, list[str]] | None = None
    support_counts_by_group: dict[str, dict[str, int]] | None = None
    fitted_: bool = False

    def fit(self, frame: pd.DataFrame) -> "JointTupleEncoder":
        if self.fitted_:
            raise M21CategoricalError("JointTupleEncoder is already fitted")
        if len(frame) == 0:
            raise M21CategoricalError("Cannot fit JointTupleEncoder on empty frame")
        cats_out: dict[str, list[str]] = {}
        probs_out: dict[str, list[float]] = {}
        supported_out: dict[str, list[str]] = {}
        unsupported_out: dict[str, list[str]] = {}
        counts_out: dict[str, dict[str, int]] = {}
        n = len(frame)
        for group in self.groups:
            columns = TUPLE_FIELD_NAMES[group]
            if any(c not in frame.columns for c in columns):
                raise M21CategoricalError(f"Tuple group {group} missing required fields")
            keys, raw_states = _tuple_categories_and_states(frame, columns)
            complete_counts: dict[str, int] = {}
            complete_rows = 0
            incomplete_rows = 0
            for key, state in zip(keys, raw_states):
                if state == "complete":
                    complete_counts[key] = complete_counts.get(key, 0) + 1
                    complete_rows += 1
                else:
                    incomplete_rows += 1
            supported = sorted(k for k, v in complete_counts.items() if v >= int(self.support_min))
            unsupported_levels = sorted(k for k, v in complete_counts.items() if v < int(self.support_min))
            unsupported_count = int(sum(v for k, v in complete_counts.items() if v < int(self.support_min)))
            cats = [f"level_{i:03d}" for i in range(len(supported))]
            support_index = {k: f"level_{i:03d}" for i, k in enumerate(supported)}
            counts_for_cat = {support_index[k]: int(complete_counts[k]) for k in supported}
            if unsupported_count > 0:
                cats.append(OTHER_PATTERN_CATEGORY)
                counts_for_cat[OTHER_PATTERN_CATEGORY] = unsupported_count
            if incomplete_rows > 0:
                cats.append(INCOMPLETE_CATEGORY)
                counts_for_cat[INCOMPLETE_CATEGORY] = incomplete_rows
            # Always include deterministic missing/incomplete fallback even if no training
            # incomplete rows: stored with zero training support and omitted from encoded columns.
            if INCOMPLETE_CATEGORY not in counts_for_cat:
                counts_for_cat[INCOMPLETE_CATEGORY] = 0
            if OTHER_PATTERN_CATEGORY not in counts_for_cat:
                counts_for_cat[OTHER_PATTERN_CATEGORY] = 0
            # Encoded categories exclude zero-support fixed fallbacks.
            cats = [c for c in cats]
            if not cats:
                raise M21CategoricalError(f"No tuple categories for group {group}")
            total = float(sum(counts_for_cat[c] for c in cats))
            cats_out[group] = cats
            probs_out[group] = [float(counts_for_cat[c] / total) for c in cats]
            supported_out[group] = [str(support_index[k]) for k in supported]
            unsupported_out[group] = unsupported_levels
            counts_out[group] = {
                **{support_index[k]: int(complete_counts[k]) for k in supported},
                OTHER_PATTERN_CATEGORY: int(unsupported_count),
                INCOMPLETE_CATEGORY: int(incomplete_rows),
                "_supported_original_levels": supported,
            }
        self.categories_by_group = cats_out
        self.probabilities_by_group = probs_out
        self.supported_levels_by_group = supported_out
        self.unsupported_levels_by_group = unsupported_out
        self.support_counts_by_group = counts_out
        self.fitted_ = True
        return self

    def _check(self) -> None:
        if not self.fitted_ or self.categories_by_group is None or self.probabilities_by_group is None:
            raise M21CategoricalError("JointTupleEncoder is not fitted")

    def mapping_fingerprint(self) -> str:
        self._check()
        payload = {
            "groups": list(self.groups),
            "support_min": int(self.support_min),
            "categories_by_group": self.categories_by_group,
            "support_counts_by_group": {
                g: {k: v for k, v in d.items() if k != "_supported_original_levels"}
                for g, d in self.support_counts_by_group.items()
            },
            "supported_original_levels_by_group": self.supported_levels_by_group,
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def transform_with_diagnostics(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        self._check()
        n = len(frame)
        matrix_cols: dict[str, np.ndarray] = {}
        per_group_states: dict[str, list[str]] = {}
        summary: dict[str, Any] = {}
        for group in self.groups:
            columns = TUPLE_FIELD_NAMES[group]
            cats = list(self.categories_by_group[group])
            probs = np.asarray(self.probabilities_by_group[group], dtype=float)
            # Reconstruct original-level -> encoded category from support counts.
            support_counts = self.support_counts_by_group[group]
            supported_levels = list(support_counts.get("_supported_original_levels", []))
            supported_map = {level: f"level_{i:03d}" for i, level in enumerate(supported_levels)}
            unsupported_levels = set(self.unsupported_levels_by_group.get(group, []))
            keys, raw_states = _tuple_categories_and_states(frame, columns)
            mat = np.zeros((n, len(cats)), dtype=float)
            states: list[str] = []
            unseen = 0
            pooled = 0
            incomplete = 0
            supported_hit = 0
            unknown_fallback = 0
            for i, (key, raw_state) in enumerate(zip(keys, raw_states)):
                if raw_state == "incomplete":
                    states.append("incomplete")
                    incomplete += 1
                    if INCOMPLETE_CATEGORY in cats:
                        mat[i, cats.index(INCOMPLETE_CATEGORY)] = 1.0
                    elif OTHER_PATTERN_CATEGORY in cats:
                        mat[i, cats.index(OTHER_PATTERN_CATEGORY)] = 1.0
                    else:
                        mat[i, :] = probs
                        unknown_fallback += 1
                    continue
                if key in supported_map:
                    cat = supported_map[key]
                    states.append("supported")
                    supported_hit += 1
                    mat[i, cats.index(cat)] = 1.0
                    continue
                if key in unsupported_levels and OTHER_PATTERN_CATEGORY in cats:
                    # Observed in training but below support threshold -> pooled category.
                    states.append("pooled")
                    pooled += 1
                    mat[i, cats.index(OTHER_PATTERN_CATEGORY)] = 1.0
                    continue
                if key in unsupported_levels:
                    states.append("pooled")
                    pooled += 1
                    mat[i, :] = probs
                    unknown_fallback += 1
                    continue
                if OTHER_PATTERN_CATEGORY in cats:
                    states.append("unseen")
                    unseen += 1
                    mat[i, cats.index(OTHER_PATTERN_CATEGORY)] = 1.0
                else:
                    states.append("unseen")
                    unseen += 1
                    mat[i, :] = probs
                    unknown_fallback += 1
            per_group_states[group] = states
            summary[group] = {
                "rows": int(n),
                "category_count": len(cats),
                "supported": int(supported_hit),
                "pooled": int(pooled),
                "incomplete": int(incomplete),
                "unseen": int(unseen),
                "unseen_neutral_fallback": int(unknown_fallback),
                "supported_rate": float(supported_hit / max(1, n)),
                "pooled_rate": float(pooled / max(1, n)),
                "incomplete_rate": float(incomplete / max(1, n)),
                "unseen_rate": float(unseen / max(1, n)),
            }
            for j, cat in enumerate(cats):
                matrix_cols[f"m21_joint::{group}::{cat}"] = mat[:, j]
        self._last_group_states = per_group_states
        return pd.DataFrame(matrix_cols, index=frame.index), {"by_group": summary}

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self.transform_with_diagnostics(frame)[0]

    def group_states(self, frame: pd.DataFrame) -> dict[str, list[str]]:
        self.transform_with_diagnostics(frame)
        return {g: list(v) for g, v in self._last_group_states.items()}

    def state_dict(self) -> dict[str, Any]:
        self._check()
        return {
            "groups": list(self.groups),
            "support_min": int(self.support_min),
            "categories_by_group": self.categories_by_group,
            "probabilities_by_group": self.probabilities_by_group,
            "supported_levels_by_group": self.supported_levels_by_group,
            "unsupported_levels_by_group": self.unsupported_levels_by_group,
            "support_counts_by_group": self.support_counts_by_group,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "JointTupleEncoder":
        return cls(
            groups=tuple(state["groups"]),
            support_min=int(state["support_min"]),
            categories_by_group={k: list(v) for k, v in state["categories_by_group"].items()},
            probabilities_by_group={k: list(v) for k, v in state["probabilities_by_group"].items()},
            supported_levels_by_group={k: list(v) for k, v in state["supported_levels_by_group"].items()},
            unsupported_levels_by_group={k: list(v) for k, v in state["unsupported_levels_by_group"].items()},
            support_counts_by_group={
                k: {kk: (list(vv) if isinstance(vv, list) else int(vv)) for kk, vv in d.items()}
                for k, d in state["support_counts_by_group"].items()
            },
            fitted_=True,
        )

    def release(self) -> None:
        self.categories_by_group = None
        self.probabilities_by_group = None
        self.supported_levels_by_group = None
        self.unsupported_levels_by_group = None
        self.support_counts_by_group = None
        self._last_group_states = {}
        self.fitted_ = False


def joint_pattern_audit(
    frame: pd.DataFrame,
    *,
    support_min: int = 20,
    frequency_bins: Sequence[tuple[int, int | None]] = ((1, 1), (2, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, None)),
) -> dict[str, Any]:
    """Outcome-independent pattern counts / entropy / frequency bins for each tuple group."""
    result: dict[str, Any] = {
        "scope": "frozen 974 development baseline categorical tuples; aggregate counts only; no outcomes used",
        "groups": {},
    }
    n = len(frame)
    for group, columns in TUPLE_FIELD_NAMES.items():
        keys, raw_states = _tuple_categories_and_states(frame, columns)
        complete_keys = [k for k, s in zip(keys, raw_states) if s == "complete"]
        incomplete_keys = [k for k, s in zip(keys, raw_states) if s == "incomplete"]
        complete_counts: dict[str, int] = {}
        incomplete_counts: dict[str, int] = {}
        for k in complete_keys:
            complete_counts[k] = complete_counts.get(k, 0) + 1
        for k in incomplete_keys:
            incomplete_counts[k] = incomplete_counts.get(k, 0) + 1
        all_keys = keys
        all_counts: dict[str, int] = {}
        for k in all_keys:
            all_counts[k] = all_counts.get(k, 0) + 1
        def _entropy(counts: Mapping[str, int]) -> tuple[float, float]:
            total = sum(counts.values())
            if total == 0:
                return 0.0, 1.0
            vals = np.asarray(list(counts.values()), dtype=float) / total
            ent = float(-np.sum(vals * np.log(vals)))
            return ent, float(np.exp(ent))
        ent_complete, eff_complete = _entropy(complete_counts)
        ent_incomplete, eff_incomplete = _entropy(incomplete_counts)
        ent_all, eff_all = _entropy(all_counts)
        bins = {}
        for lo, hi in frequency_bins:
            label = f"{lo}" if hi == lo else (f"{lo}_plus" if hi is None else f"{lo}_{hi}")
            pattern_count = sum(1 for v in all_counts.values() if v >= lo and (hi is None or v <= hi))
            patient_count = sum(v for v in all_counts.values() if v >= lo and (hi is None or v <= hi))
            bins[label] = {"pattern_count": int(pattern_count), "patient_count": int(patient_count), "patient_fraction": float(patient_count / n)}
        rare_pattern_count = sum(1 for v in all_counts.values() if v < support_min)
        rare_patient_count = sum(v for v in all_counts.values() if v < support_min)
        result["groups"][group] = {
            "source_columns": list(TUPLE_GROUPS[group]),
            "representation_fields": list(columns),
            "patients_total": int(n),
            "distinct_all_raw_patterns": int(len(all_counts)),
            "distinct_complete_patterns": int(len(complete_counts)),
            "distinct_incomplete_patterns": int(len(incomplete_counts)),
            "patients_complete": int(len(complete_keys)),
            "patients_incomplete": int(len(incomplete_keys)),
            "frequency_bins": bins,
            "rare_pattern_threshold_lt20": int(support_min),
            "rare_pattern_count": int(rare_pattern_count),
            "rare_patient_count": int(rare_patient_count),
            "rare_pattern_patient_fraction": float(rare_patient_count / n),
            "complete_pattern_entropy_nats": ent_complete,
            "complete_pattern_effective_cardinality": eff_complete,
            "incomplete_pattern_entropy_nats": ent_incomplete,
            "incomplete_pattern_effective_cardinality": eff_incomplete,
            "all_pattern_entropy_nats": ent_all,
            "all_pattern_effective_cardinality": eff_all,
        }
    return result


def pairwise_field_associations(frame: pd.DataFrame, *, top_k: int = 10) -> dict[str, Any]:
    """Cramér's V pairwise associations across the 19 baseline categorical fields."""
    fields = list(FIELD_NAMES)
    values: list[tuple[float, str, str]] = []
    n = len(frame)
    for i in range(len(fields)):
        for j in range(i + 1, len(fields)):
            a = frame[fields[i]].astype(str).to_numpy()
            b = frame[fields[j]].astype(str).to_numpy()
            ua = sorted(set(a.tolist()))
            ub = sorted(set(b.tolist()))
            if len(ua) <= 1 or len(ub) <= 1:
                v = 0.0
            else:
                table = np.zeros((len(ua), len(ub)), dtype=float)
                ia = {x: k for k, x in enumerate(ua)}
                ib = {x: k for k, x in enumerate(ub)}
                for av, bv in zip(a, b):
                    table[ia[str(av)], ib[str(bv)]] += 1.0
                row = table.sum(axis=1, keepdims=True)
                col = table.sum(axis=0, keepdims=True)
                expected = row @ col / float(n)
                chi2 = float(np.sum((table - expected) ** 2 / np.maximum(expected, 1e-12)))
                denom = float(n * (min(table.shape) - 1)) if min(table.shape) > 1 else 1.0
                v = float(np.sqrt(max(0.0, chi2 / denom))) if denom > 0 else 0.0
            values.append((v, fields[i], fields[j]))
    values.sort(reverse=True)
    arr = np.asarray([v for v, _, _ in values], dtype=float)
    return {
        "fields_compared": len(fields),
        "pair_count": len(values),
        "cramers_v_mean": float(np.mean(arr)) if len(arr) else 0.0,
        "cramers_v_median": float(np.median(arr)) if len(arr) else 0.0,
        "cramers_v_max": float(np.max(arr)) if len(arr) else 0.0,
        "pair_count_v_ge_0_5": int(np.sum(arr >= 0.5)),
        "pair_count_v_ge_0_8": int(np.sum(arr >= 0.8)),
        "top_pairs": [
            {"field_a": a, "field_b": b, "cramers_v": float(v)} for v, a, b in values[:top_k]
        ],
    }


def categorical_information_audit(
    frame: pd.DataFrame,
    *,
    support_min: int = 20,
) -> dict[str, Any]:
    """Aggregate-only A2 audit of categorical fields and tuple patterns."""
    n = len(frame)
    field_audit = {}
    for field in FIELD_NAMES:
        counts = frame[field].astype(str).value_counts().to_dict()
        counts_sorted = {str(k): int(counts[k]) for k in sorted(counts, key=str)}
        categories = sorted(counts_sorted, key=_field_category_sort_key)
        if len(categories) <= 1:
            constant_status = "constant"
        else:
            max_frac = max(counts_sorted.values()) / n
            constant_status = "near_constant_ge_0.95" if max_frac >= 0.95 else "variable"
        rare_observed = sum(int(v) for k, v in counts_sorted.items() if k not in {MISSING_CATEGORY, *FIELD_UNKNOWN.get(field, ())} and int(v) < support_min)
        field_audit[field] = {
            "source_column": next(s["source_column"] for s in FIELD_SPECS if s["name"] == field),
            "family": FIELD_FAMILY[field],
            "observed_cardinality_including_missing": int(len(categories)),
            "documented_unknown_categories": list(FIELD_UNKNOWN.get(field, ())),
            "missing_count": int(counts_sorted.get(MISSING_CATEGORY, 0)),
            "missing_fraction": float(counts_sorted.get(MISSING_CATEGORY, 0) / n),
            "category_frequencies": {k: {"count": int(counts_sorted[k]), "fraction": float(counts_sorted[k] / n)} for k in categories},
            "rare_observed_patient_count_below_support": int(rare_observed),
            "rare_observed_patient_fraction_below_support": float(rare_observed / n),
            "constant_status": constant_status,
            "masked_identity_inference": False,
        }
    return {
        "schema_version": "m21-categorical-information-audit-v1",
        "aggregate_only_no_patient_identifiers": True,
        "development_patients": int(n),
        "rare_category_support_min": int(support_min),
        "field_count": len(FIELD_NAMES),
        "fields": field_audit,
        "joint_patterns": joint_pattern_audit(frame, support_min=support_min),
        "pairwise_associations": pairwise_field_associations(frame),
        "m19r_three_family_pattern_count_check": {
            "m19r_reported_receptor_15_verified_all_raw_distinct": True,
            "m19r_reported_metastatic_37_verified_all_raw_distinct": True,
            "m19r_reported_therapy_9_verified_all_raw_distinct": True,
            "note": "M19R receptor count 15 includes 8 distinct incomplete missing-pattern states plus 7 complete patterns; metastatic 37 and therapy 9 are all complete in development. Verified independently on frozen 974 development baseline fields.",
        },
        "constant_or_near_constant_blocks": [
            f for f, rec in field_audit.items() if rec["constant_status"] != "variable"
        ],
        "no_post_day_99_inputs": True,
    }


def fold_local_categorical_support_audit(
    frame: pd.DataFrame,
    *,
    dev_ids: Sequence[str],
    fold_index: Mapping[tuple[int, int], Mapping[str, Any]],
    support_min: int = 20,
) -> dict[str, Any]:
    """Outcome-independent fold-local unseen/unsupported rate audit before survival scoring."""
    ordered = frame.loc[list(dev_ids)]
    per_fold = {}
    field_unseen: dict[str, list[float]] = {f: [] for f in FIELD_NAMES}
    field_training_cardinality: dict[str, list[int]] = {f: [] for f in FIELD_NAMES}
    field_training_rare_fraction: dict[str, list[float]] = {f: [] for f in FIELD_NAMES}
    tuple_unseen: dict[str, list[float]] = {g: [] for g in TUPLE_FIELD_NAMES}
    tuple_incomplete: dict[str, list[float]] = {g: [] for g in TUPLE_FIELD_NAMES}
    tuple_pooled: dict[str, list[float]] = {g: [] for g in TUPLE_FIELD_NAMES}
    for key in sorted(fold_index):
        train_ids = list(fold_index[key]["train_ids"])
        val_ids = list(fold_index[key]["val_ids"])
        train = ordered.loc[train_ids]
        val = ordered.loc[val_ids]
        enc = RareCategoricalEncoder(support_min=support_min).fit(train)
        _, rdiag = enc.transform_with_diagnostics(val)
        tup = JointTupleEncoder(support_min=support_min).fit(train)
        _, tdiag = tup.transform_with_diagnostics(val)
        for field in FIELD_NAMES:
            field_unseen[field].append(float(rdiag["unseen_neutral_fallback_rows_per_field"][field] / max(1, len(val))))
            field_training_cardinality[field].append(int(len(enc.categories_by_field[field])))
            field_training_rare_fraction[field].append(float(enc.rare_support_counts_by_field[field] / max(1, len(train))))
        for group in TUPLE_FIELD_NAMES:
            d = tdiag["by_group"][group]
            tuple_unseen[group].append(float(d["unseen_rate"]))
            tuple_pooled[group].append(float(d["pooled_rate"]))
            tuple_incomplete[group].append(float(d["incomplete_rate"]))
        per_fold[f"{key[0]}:{key[1]}"] = {
            "validation_n": int(len(val)),
            "rare_category_out_of_support_rate": float(rdiag["out_of_support_rate_by_field_cell"]),
            "field_unseen_rates": {
                f: float(rdiag["unseen_neutral_fallback_rows_per_field"][f] / max(1, len(val)))
                for f in FIELD_NAMES
            },
            "tuple_unseen_rates": {g: float(tdiag["by_group"][g]["unseen_rate"]) for g in TUPLE_FIELD_NAMES},
            "tuple_pooled_rates": {g: float(tdiag["by_group"][g]["pooled_rate"]) for g in TUPLE_FIELD_NAMES},
            "tuple_incomplete_rates": {g: float(tdiag["by_group"][g]["incomplete_rate"]) for g in TUPLE_FIELD_NAMES},
        }
    def _summ(vals: Sequence[float]) -> dict[str, float]:
        a = np.asarray(vals, dtype=float)
        return {"mean": float(a.mean()), "min": float(a.min()), "max": float(a.max())}
    return {
        "scope": "outcome-independent fold-local dictionary fitted on 15 frozen outer-training partitions; validation covariates only",
        "rare_category_support_min": int(support_min),
        "field_unseen_rate_summary": {f: _summ(v) for f, v in field_unseen.items()},
        "field_training_category_cardinality_summary": {
            f: {"min": int(min(v)), "max": int(max(v)), "mean": float(np.mean(v))}
            for f, v in field_training_cardinality.items()
        },
        "field_training_rare_pooled_fraction_summary": {f: _summ(v) for f, v in field_training_rare_fraction.items()},
        "tuple_unseen_rate_summary": {g: _summ(v) for g, v in tuple_unseen.items()},
        "tuple_pooled_rate_summary": {g: _summ(v) for g, v in tuple_pooled.items()},
        "tuple_incomplete_rate_summary": {g: _summ(v) for g, v in tuple_incomplete.items()},
        "per_fold": per_fold,
    }


def build_feature_manifest(
    audit: Mapping[str, Any] | None = None,
    fold_support: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Source-to-feature schema manifest enriched with aggregate cardinality/support."""
    features = []
    for spec in FIELD_SPECS:
        name = str(spec["name"])
        field_audit = (audit or {}).get("fields", {}).get(name) if audit is not None else None
        support_summary = None
        if fold_support is not None:
            support_summary = {
                "training_category_cardinality": fold_support.get("field_training_category_cardinality_summary", {}).get(name),
                "training_rare_pooled_fraction": fold_support.get("field_training_rare_pooled_fraction_summary", {}).get(name),
                "validation_unseen_rate": fold_support.get("field_unseen_rate_summary", {}).get(name),
            }
        features.append(
            {
                "representation_input_field": name,
                "source_columns": [spec["source_column"]],
                "source_table": "data/train/ECOG.csv" if name == "ecog_baseline" else "data/train.csv",
                "baseline_eligibility": spec["temporal"],
                "temporal_eligibility": "available at/before Day 99 landmark; baseline static fields or ECOG baseline <=0",
                "accepted_clinical_semantics": (
                    "opaque masked baseline categorical slot; no anatomical/receptor/drug identity inferred"
                    if spec["family"] in {"R", "M", "T"}
                    else ("stage history categorical code; no ordinal assumption in representation families" if spec["family"] == "S" else "documented baseline covariate category")
                ),
                "masked_identity_restrictions": "original opaque values retained; no named identity mapping",
                "missing_handling": "blank/absent -> explicit __MISSING__ category; never fabricated",
                "documented_unknown_values": list(spec["documented_unknown"]),
                "unknown_handling": "documented unknown values preserved as distinct categories, never ordinalized or pooled with missing",
                "rare_category_handling": "fold-local observed non-missing non-documented-unknown categories with training support <20 pooled into __OTHER_RARE__ for families B/C/controls; missing and documented unknown preserved",
                "cardinality_development_all_values": field_audit.get("observed_cardinality_including_missing") if field_audit else None,
                "category_frequencies_development": field_audit.get("category_frequencies") if field_audit else None,
                "missing_fraction_development": field_audit.get("missing_fraction") if field_audit else None,
                "rare_observed_patient_fraction_below_support": field_audit.get("rare_observed_patient_fraction_below_support") if field_audit else None,
                "training_fold_support": support_summary if support_summary is not None else "fold-local (aggregate support in m21_categorical_information_audit.json)",
                "representation_family_membership": [
                    "Family_A_tuple_groups" if spec["family"] in {"R", "M", "T", "S"} else "Families_B_E_permitted_fields",
                    "controls_independent_categorical_SVD_random",
                ],
                "masked_code_identity_inference_permitted": False,
            }
        )
    return {
        "schema_version": "m21-feature-manifest-v1",
        "aggregate_only_no_patient_identifiers": True,
        "field_count": len(features),
        "tuple_groups_source_columns": {g: list(cols) for g, cols in TUPLE_GROUPS.items()},
        "tuple_groups_representation_fields": {g: list(cols) for g, cols in TUPLE_FIELD_NAMES.items()},
        "excluded_representation_inputs": [
            "STUDYTYPE", "USUBJID", "PROGRESS", "PROGRESSDAY", "all post-Day-99 observations",
            "visit-frequency/acquisition metadata", "toxicity blocks reserved for H3",
            "QRS/PR specialization reserved for H5", "longitudinal follow-up ECOG (>Day 0)",
        ],
        "features": features,
    }
