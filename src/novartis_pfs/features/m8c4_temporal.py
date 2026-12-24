"""M8C.4 temporal feature harmonization module.

Builds clinically interpretable fixed-window longitudinal features from existing
M5 raw feature sources without modifying accepted M5 feature semantics or K01-K03
pipelines. Only observations with raw day <=99 are used. Missing windows remain
missing; no forward-filling, extrapolation or measurement fabrication occurs.
Patient-day duplicate/conflict handling reuses the accepted M5 factory helper.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    M5SharedFeatureSources,
    _day_series_map,
    build_m5_feature_dataset,
    m5_feature_specs,
)
from novartis_pfs.modeling.types import FeatureDataset, SurvivalTargets

M8C4_TEMPORAL_VERSION = "m8c4-temporal-harmonization-v1"

WINDOW_DEFINITIONS: dict[str, dict[str, Any]] = {
    "baseline": {
        "lower": None,
        "upper": 0.0,
        "anchor": 0.0,
        "rule": "latest valid patient-day aggregate with day <= 0 (Day 0 included)",
    },
    "recent_baseline": {
        "lower": -28.0,
        "upper": 0.0,
        "anchor": 0.0,
        "rule": "valid patient-day aggregate in [-28, 0] closest to anchor 0 (latest)",
    },
    "W28": {
        "lower": 14.0,
        "upper": 42.0,
        "anchor": 28.0,
        "rule": "valid patient-day aggregate in [14, 42] closest to anchor day 28",
    },
    "W56": {
        "lower": 43.0,
        "upper": 69.0,
        "anchor": 56.0,
        "rule": "valid patient-day aggregate in [43, 69] closest to anchor day 56",
    },
    "W84": {
        "lower": 70.0,
        "upper": 99.0,
        "anchor": 84.5,
        "rule": "valid patient-day aggregate in [70, 99] closest to anchor day 84.5",
    },
}

APPEARANCE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "ecog",
        "label": "ECOG",
        "table": "ECOG",
        "day_col": "ECOGDAY",
        "measurements": [("ECOG", "ordinal_conflict", {"0", "1", "2", "3", "4"}, "ECOG ordinal grade 0-4")],
    },
    {
        "key": "vs",
        "label": "VS",
        "table": "VS",
        "day_col": "VSTESTDAY",
        "measurements": [
            ("WEIGHT", "continuous_median", None, "weight kg"),
            ("HRTRATE", "continuous_median", None, "heart rate bpm"),
            ("SYSBP", "continuous_median", None, "systolic blood pressure mmHg"),
            ("DIABP", "continuous_median", None, "diastolic blood pressure mmHg"),
            ("HEIGHT", "continuous_median", None, "height cm"),
        ],
    },
    {
        "key": "qs1",
        "label": "QS1",
        "table": "QS1",
        "day_col": "QSDAY",
        "measurements": [
            ("SCORE1", "continuous_median", None, "EORTC QLQ-C30 global health/QoL 0-100; higher better"),
            ("SCORE2", "continuous_median", None, "EORTC QLQ-C30 function 0-100; higher better"),
            ("SCORE3", "continuous_median", None, "EORTC QLQ-C30 symptom burden 0-100; higher worse"),
        ],
    },
    {
        "key": "qs2",
        "label": "QS2",
        "table": "QS2",
        "day_col": "QSDAY",
        "measurements": [
            ("SCORE4", "continuous_median", None, "EORTC QLQ-BR23 symptoms 0-100; higher worse"),
            ("SCORE5", "continuous_median", None, "EORTC QLQ-BR23 function 0-100; higher better"),
        ],
    },
)

QOL_SCORE_DEFS: tuple[tuple[str, str, str, str, str], ...] = (
    ("qs1_global_health", "QS1", "SCORE1", "continuously higher better", "global health/QoL"),
    ("qs1_function", "QS1", "SCORE2", "continuously higher better", "function"),
    ("qs1_symptom_burden", "QS1", "SCORE3", "continuously higher worse", "symptom burden"),
    ("qs2_symptoms", "QS2", "SCORE4", "continuously higher worse", "symptoms"),
    ("qs2_function", "QS2", "SCORE5", "continuously higher better", "function"),
)

ECOG_HARMONIZED_COLUMNS: tuple[str, ...] = (
    "m8c4_ecog_baseline",
    "m8c4_ecog_w28",
    "m8c4_ecog_w56",
    "m8c4_ecog_w84",
    "m8c4_ecog_change_w28",
    "m8c4_ecog_change_w56",
    "m8c4_ecog_change_w84",
    "m8c4_ecog_early_late_change_delta",
    "m8c4_ecog_worsened_w84",
    "m8c4_ecog_improved_w84",
    "m8c4_ecog_persistent_worsening",
    "m8c4_ecog_recovery_after_worsening",
)

WEIGHT_HARMONIZED_COLUMNS: tuple[str, ...] = (
    "m8c4_weight_baseline",
    "m8c4_weight_w28",
    "m8c4_weight_w56",
    "m8c4_weight_w84",
    "m8c4_weight_rel_change_pct_w28",
    "m8c4_weight_rel_change_pct_w56",
    "m8c4_weight_rel_change_pct_w84",
    "m8c4_weight_rate_pct_per_28d_w28",
    "m8c4_weight_rate_pct_per_28d_w56",
    "m8c4_weight_rate_pct_per_28d_w84",
    "m8c4_weight_persistent_loss",
    "m8c4_weight_persistent_gain",
)

QOL_HARMONIZED_COLUMNS: tuple[str, ...] = tuple(
    f"m8c4_{prefix}_{suffix}"
    for prefix, _table, _col, _direction, _label in QOL_SCORE_DEFS
    for suffix in ("baseline", "w84", "change_w84")
)

SECONDARY_VITALS_COLUMNS: tuple[str, ...] = tuple(
    f"m8c4_{prefix}_{suffix}"
    for prefix in ("hrtrate", "sysbp", "diabp")
    for suffix in ("baseline", "w84", "change_w84")
)

HARMONIZED_GROUP_COLUMNS: dict[str, tuple[str, ...]] = {
    "ecog": ECOG_HARMONIZED_COLUMNS,
    "weight": WEIGHT_HARMONIZED_COLUMNS,
    "qol": QOL_HARMONIZED_COLUMNS,
    "secondary_vitals": SECONDARY_VITALS_COLUMNS,
}

ALL_HARMONIZED_COLUMNS: tuple[str, ...] = (
    ECOG_HARMONIZED_COLUMNS
    + WEIGHT_HARMONIZED_COLUMNS
    + QOL_HARMONIZED_COLUMNS
    + SECONDARY_VITALS_COLUMNS
)


class M8C4TemporalError(ValueError):
    """M8C.4 temporal harmonization failure."""


def _parse_finite_points(
    table_df: pd.DataFrame,
    *,
    day_col: str,
    measurement_col: str,
    aggregation_kind: str,
    allowed_values: set[str] | None = None,
) -> dict[str, list[tuple[float, float]]]:
    if table_df is None or len(table_df) == 0:
        return {}
    days = pd.to_numeric(table_df[day_col].astype(str).str.strip(), errors="coerce")
    if bool(days.isna().any()) or not bool(np.isfinite(days.to_numpy(dtype=float)).all()):
        raise M8C4TemporalError(f"{day_col} contains non-numeric or non-finite values")
    if bool((days > 99.0).any()):
        raise M8C4TemporalError(f"{day_col} contains observations after Day 99")
    return _day_series_map(
        table_df,
        day_col,
        measurement_col,
        aggregation_kind,
        allowed_values=allowed_values,
    )


def select_baseline_point(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Latest valid patient-day point with day <= 0; NaN if absent."""
    cand = [(float(d), float(v)) for d, v in points if float(d) <= 0.0]
    if not cand:
        return (float("nan"), float("nan"))
    day, val = max(cand, key=lambda item: item[0])
    return float(day), float(val)


def select_window_point(
    points: Sequence[tuple[float, float]],
    *,
    lower: float,
    upper: float,
    anchor: float,
) -> tuple[float, float]:
    """Choose existing point in [lower, upper] closest to anchor; tie -> earlier day."""
    cand = [
        (float(d), float(v))
        for d, v in points
        if float(lower) <= float(d) <= float(upper)
    ]
    if not cand:
        return (float("nan"), float("nan"))
    day, val = min(cand, key=lambda item: (abs(item[0] - float(anchor)), item[0]))
    return float(day), float(val)


def select_recent_baseline_point(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    return select_window_point(points, lower=-28.0, upper=0.0, anchor=0.0)


def _relative_change_pct(baseline: float, followup: float) -> float:
    if not (np.isfinite(baseline) and np.isfinite(followup) and baseline > 0.0):
        return float("nan")
    return float(100.0 * (followup - baseline) / baseline)


def _rate_pct_per_28d(
    *,
    baseline: float,
    followup: float,
    baseline_day: float,
    followup_day: float,
    minimum_separation_days: float = 14.0,
) -> float:
    if not (
        np.isfinite(baseline)
        and np.isfinite(followup)
        and np.isfinite(baseline_day)
        and np.isfinite(followup_day)
        and baseline > 0.0
    ):
        return float("nan")
    separation = float(followup_day) - float(baseline_day)
    if not np.isfinite(separation) or separation < float(minimum_separation_days):
        return float("nan")
    return float(100.0 * (followup - baseline) / baseline * 28.0 / separation)


def build_ecog_harmonized_features(
    sources: M5SharedFeatureSources,
    patient_ids: Sequence[str],
    *,
    minimum_separation_days: float = 14.0,
) -> pd.DataFrame:
    table = sources.supplementary_sources.get("ECOG")
    if table is None:
        raise M8C4TemporalError("ECOG supplementary table missing")
    points_by_id = _parse_finite_points(
        table,
        day_col="ECOGDAY",
        measurement_col="ECOG",
        aggregation_kind="ordinal_conflict",
        allowed_values={"0", "1", "2", "3", "4"},
    )
    out: dict[str, list[float]] = {c: [] for c in ECOG_HARMONIZED_COLUMNS}
    for pid in patient_ids:
        pts = points_by_id.get(str(pid), [])
        bd, bv = select_baseline_point(pts)
        wd: dict[str, float] = {}
        wv: dict[str, float] = {}
        for wname in ("W28", "W56", "W84"):
            meta = WINDOW_DEFINITIONS[wname]
            day, val = select_window_point(
                pts,
                lower=float(meta["lower"]),
                upper=float(meta["upper"]),
                anchor=float(meta["anchor"]),
            )
            wd[wname] = day
            wv[wname] = val
        vals: dict[str, float] = {
            "m8c4_ecog_baseline": bv,
            "m8c4_ecog_w28": wv["W28"],
            "m8c4_ecog_w56": wv["W56"],
            "m8c4_ecog_w84": wv["W84"],
        }
        for wname, suffix in (("W28", "w28"), ("W56", "w56"), ("W84", "w84")):
            vals[f"m8c4_ecog_change_{suffix}"] = (
                float(wv[wname] - bv)
                if np.isfinite(wv[wname]) and np.isfinite(bv)
                else float("nan")
            )
        c56 = vals["m8c4_ecog_change_w56"]
        c84 = vals["m8c4_ecog_change_w84"]
        vals["m8c4_ecog_early_late_change_delta"] = (
            float(c84 - c56) if np.isfinite(c56) and np.isfinite(c84) else float("nan")
        )
        vals["m8c4_ecog_worsened_w84"] = (
            float(1.0 if c84 > 0.0 else 0.0) if np.isfinite(c84) else float("nan")
        )
        vals["m8c4_ecog_improved_w84"] = (
            float(1.0 if c84 < 0.0 else 0.0) if np.isfinite(c84) else float("nan")
        )
        obs_3 = bool(np.isfinite(bv) and np.isfinite(wv["W56"]) and np.isfinite(wv["W84"]))
        if obs_3:
            vals["m8c4_ecog_persistent_worsening"] = float(
                1.0 if (c56 > 0.0 and c84 > 0.0) else 0.0
            )
            vals["m8c4_ecog_recovery_after_worsening"] = float(
                1.0 if (c56 > 0.0 and wv["W84"] < wv["W56"]) else 0.0
            )
        else:
            vals["m8c4_ecog_persistent_worsening"] = float("nan")
            vals["m8c4_ecog_recovery_after_worsening"] = float("nan")
        for c in ECOG_HARMONIZED_COLUMNS:
            out[c].append(float(vals[c]))
    return pd.DataFrame(out, index=pd.RangeIndex(len(patient_ids)))


def build_weight_harmonized_features(
    sources: M5SharedFeatureSources,
    patient_ids: Sequence[str],
    *,
    minimum_separation_days: float = 14.0,
) -> pd.DataFrame:
    table = sources.supplementary_sources.get("VS")
    if table is None:
        raise M8C4TemporalError("VS supplementary table missing")
    points_by_id = _parse_finite_points(
        table,
        day_col="VSTESTDAY",
        measurement_col="WEIGHT",
        aggregation_kind="continuous_median",
    )
    out: dict[str, list[float]] = {c: [] for c in WEIGHT_HARMONIZED_COLUMNS}
    for pid in patient_ids:
        pts = points_by_id.get(str(pid), [])
        bd, bv = select_baseline_point(pts)
        wd, wv = {}, {}
        for wname in ("W28", "W56", "W84"):
            meta = WINDOW_DEFINITIONS[wname]
            day, val = select_window_point(
                pts,
                lower=float(meta["lower"]),
                upper=float(meta["upper"]),
                anchor=float(meta["anchor"]),
            )
            wd[wname] = day
            wv[wname] = val
        vals: dict[str, float] = {
            "m8c4_weight_baseline": bv,
            "m8c4_weight_w28": wv["W28"],
            "m8c4_weight_w56": wv["W56"],
            "m8c4_weight_w84": wv["W84"],
        }
        for wname, suffix in (("W28", "w28"), ("W56", "w56"), ("W84", "w84")):
            vals[f"m8c4_weight_rel_change_pct_{suffix}"] = _relative_change_pct(
                bv, wv[wname]
            )
            vals[f"m8c4_weight_rate_pct_per_28d_{suffix}"] = _rate_pct_per_28d(
                baseline=bv,
                followup=wv[wname],
                baseline_day=bd,
                followup_day=wd[wname],
                minimum_separation_days=minimum_separation_days,
            )
        obs_3 = bool(np.isfinite(bv) and np.isfinite(wv["W56"]) and np.isfinite(wv["W84"]))
        if obs_3:
            vals["m8c4_weight_persistent_loss"] = float(
                1.0 if (wv["W56"] < bv and wv["W84"] < wv["W56"]) else 0.0
            )
            vals["m8c4_weight_persistent_gain"] = float(
                1.0 if (wv["W56"] > bv and wv["W84"] > wv["W56"]) else 0.0
            )
        else:
            vals["m8c4_weight_persistent_loss"] = float("nan")
            vals["m8c4_weight_persistent_gain"] = float("nan")
        for c in WEIGHT_HARMONIZED_COLUMNS:
            out[c].append(float(vals[c]))
    return pd.DataFrame(out, index=pd.RangeIndex(len(patient_ids)))


def build_qol_harmonized_features(
    sources: M5SharedFeatureSources,
    patient_ids: Sequence[str],
) -> pd.DataFrame:
    out: dict[str, list[float]] = {c: [] for c in QOL_HARMONIZED_COLUMNS}
    per_prefix: dict[str, dict[str, list[float]]] = {
        prefix: {"baseline": [], "w84": [], "change_w84": []}
        for prefix, _t, _c, _d, _l in QOL_SCORE_DEFS
    }
    for prefix, table_name, meas_col, _direction, _label in QOL_SCORE_DEFS:
        table = sources.supplementary_sources.get(table_name)
        if table is None:
            raise M8C4TemporalError(f"{table_name} supplementary table missing")
        pts_by_id = _parse_finite_points(
            table,
            day_col="QSDAY",
            measurement_col=meas_col,
            aggregation_kind="continuous_median",
        )
        meta = WINDOW_DEFINITIONS["W84"]
        for pid in patient_ids:
            pts = pts_by_id.get(str(pid), [])
            _bd, bv = select_baseline_point(pts)
            _d, wv = select_window_point(
                pts,
                lower=float(meta["lower"]),
                upper=float(meta["upper"]),
                anchor=float(meta["anchor"]),
            )
            change = (
                float(wv - bv) if np.isfinite(wv) and np.isfinite(bv) else float("nan")
            )
            per_prefix[prefix]["baseline"].append(float(bv))
            per_prefix[prefix]["w84"].append(float(wv))
            per_prefix[prefix]["change_w84"].append(change)
    for prefix, _t, _c, _d, _l in QOL_SCORE_DEFS:
        for suffix in ("baseline", "w84", "change_w84"):
            out[f"m8c4_{prefix}_{suffix}"] = per_prefix[prefix][suffix]
    return pd.DataFrame(
        {c: out[c] for c in QOL_HARMONIZED_COLUMNS},
        index=pd.RangeIndex(len(patient_ids)),
    )


def build_secondary_vitals_harmonized_features(
    sources: M5SharedFeatureSources,
    patient_ids: Sequence[str],
) -> pd.DataFrame:
    table = sources.supplementary_sources.get("VS")
    if table is None:
        raise M8C4TemporalError("VS supplementary table missing")
    out: dict[str, list[float]] = {c: [] for c in SECONDARY_VITALS_COLUMNS}
    meta = WINDOW_DEFINITIONS["W84"]
    for prefix, meas_col in (("hrtrate", "HRTRATE"), ("sysbp", "SYSBP"), ("diabp", "DIABP")):
        pts_by_id = _parse_finite_points(
            table,
            day_col="VSTESTDAY",
            measurement_col=meas_col,
            aggregation_kind="continuous_median",
        )
        for pid in patient_ids:
            pts = pts_by_id.get(str(pid), [])
            _bd, bv = select_baseline_point(pts)
            _d, wv = select_window_point(
                pts,
                lower=float(meta["lower"]),
                upper=float(meta["upper"]),
                anchor=float(meta["anchor"]),
            )
            change = (
                float(wv - bv) if np.isfinite(wv) and np.isfinite(bv) else float("nan")
            )
            out[f"m8c4_{prefix}_baseline"].append(float(bv))
            out[f"m8c4_{prefix}_w84"].append(float(wv))
            out[f"m8c4_{prefix}_change_w84"].append(change)
    return pd.DataFrame(out, index=pd.RangeIndex(len(patient_ids)))


def build_harmonized_temporal_features(
    sources: M5SharedFeatureSources,
    patient_ids: Sequence[str] | None = None,
    *,
    groups: Sequence[str] | None = None,
    minimum_separation_days: float = 14.0,
) -> pd.DataFrame:
    """Build harmonized features aligned to supplied patient order (default source order).

    Uses only predictor source tables; targets are never accessed.
    """

    ids = [str(p) for p in (sources.alignment.patient_ids if patient_ids is None else patient_ids)]
    requested = tuple(groups) if groups is not None else ("ecog", "weight", "qol", "secondary_vitals")
    unknown = [g for g in requested if g not in HARMONIZED_GROUP_COLUMNS]
    if unknown:
        raise M8C4TemporalError(f"Unknown harmonized feature groups: {unknown}")
    pieces: list[pd.DataFrame] = []
    if "ecog" in requested:
        pieces.append(
            build_ecog_harmonized_features(
                sources, ids, minimum_separation_days=minimum_separation_days
            )
        )
    if "weight" in requested:
        pieces.append(
            build_weight_harmonized_features(
                sources, ids, minimum_separation_days=minimum_separation_days
            )
        )
    if "qol" in requested:
        pieces.append(build_qol_harmonized_features(sources, ids))
    if "secondary_vitals" in requested:
        pieces.append(build_secondary_vitals_harmonized_features(sources, ids))
    frame = pd.concat(pieces, axis=1) if pieces else pd.DataFrame(index=pd.RangeIndex(len(ids)))
    # Ensure deterministic explicit column order for requested groups.
    ordered: list[str] = []
    for group in requested:
        ordered.extend(HARMONIZED_GROUP_COLUMNS[group])
    if list(frame.columns) != ordered:
        frame = frame.loc[:, ordered]
    for col in frame.columns:
        arr = frame[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(arr) | np.isnan(arr)):
            raise M8C4TemporalError(f"Harmonized feature {col} contains non-finite non-NaN values")
    if len(frame) != len(ids):
        raise M8C4TemporalError("Harmonized feature row count mismatch")
    return frame.reset_index(drop=True)


def temporal_feature_specs() -> dict[str, dict[str, Any]]:
    """Return inspectable metadata for all 48 harmonized features."""
    specs: dict[str, dict[str, Any]] = {}

    def add(
        name: str,
        *,
        group: str,
        table: str,
        columns: Sequence[str],
        units: str,
        direction: str,
        construction: str,
        temporal: str,
        missing: str = "Missing window/endpoint remains NaN at factory; fold-local training-only median imputation handles missingness; no missingness indicator exposed for non-baseline harmonized features.",
    ) -> None:
        specs[name] = {
            "name": name,
            "group": group,
            "blocks": [f"m8c4_{group}"],
            "feature_spaces": [],
            "source_table": f"{table}.csv",
            "source_columns": list(columns),
            "raw_kind": "numeric",
            "units_semantics": units,
            "direction_semantics": direction,
            "construction": construction,
            "temporal_eligibility": temporal + " Only raw observations day <=99; never extrapolates or fabricates measurements.",
            "missingness_handling": missing,
            "support_requirements": "Fold-local outer-training partition nonmissing count >= 100 and >=2 unique values; unsupported columns dropped deterministically and logged before preprocessing.",
            "duplicate_policy": "Reuse accepted patient-day aggregation: continuous same-day values median; conflicting same-day ordinal ECOG values ambiguous/missing; never row-order selection; raw duplicate rows preserved on selected days under schedule stresses.",
            "cross_domain_applicability": "transfer_oriented",
            "acquisition_proxy_class": "none",
            "acquisition_sensitive": False,
            "version": M8C4_TEMPORAL_VERSION,
        }

    # ECOG
    add("m8c4_ecog_baseline", group="ecog", table="ECOG", columns=["ECOG", "ECOGDAY"],
        units="ECOG ordinal grade 0-4", direction="higher worse",
        construction="Latest valid patient-day aggregate with day <=0.",
        temporal="Baseline day <=0; negative prior days allowed; Day 0 included.")
    for wname, suffix in (("W28", "w28"), ("W56", "w56"), ("W84", "w84")):
        meta = WINDOW_DEFINITIONS[wname]
        add(f"m8c4_ecog_{suffix}", group="ecog", table="ECOG", columns=["ECOG", "ECOGDAY"],
            units="ECOG ordinal grade 0-4", direction="higher worse",
            construction=f"Existing valid patient-day aggregate in window [{meta['lower']:g}, {meta['upper']:g}] closest to anchor day {meta['anchor']:g}; tie -> earlier day.",
            temporal=f"Fixed window {wname} [{meta['lower']:g}, {meta['upper']:g}]; missing if no observation in window; no forward/backward fill.")
        add(f"m8c4_ecog_change_{suffix}", group="ecog", table="ECOG", columns=["ECOG", "ECOGDAY"],
            units="ECOG grade difference (follow-up minus baseline)", direction="positive = deterioration; negative = improvement",
            construction=f"{wname} ECOG minus baseline ECOG requiring both observed endpoints.",
            temporal=f"Baseline day <=0 and {wname} window; missing if either endpoint missing.")
    add("m8c4_ecog_early_late_change_delta", group="ecog", table="ECOG", columns=["ECOG", "ECOGDAY"],
        units="ECOG change difference", direction="positive = late W84 worse relative to early W56 change",
        construction="change_w84 - change_w56 requiring baseline, W56 and W84 endpoints.",
        temporal="Baseline <=0, W56 [43,69] and W84 [70,99] observed; no extrapolation.")
    for name, desc, condition in (
        ("m8c4_ecog_worsened_w84", "1 if W84-baseline ECOG change >0, else 0 when valid", "change_w84 > 0"),
        ("m8c4_ecog_improved_w84", "1 if W84-baseline ECOG change <0, else 0 when valid", "change_w84 < 0"),
    ):
        add(name, group="ecog", table="ECOG", columns=["ECOG", "ECOGDAY"],
            units="binary indicator", direction=desc,
            construction=f"{desc}; {condition}; NaN when change unavailable.",
            temporal="Baseline <=0 and W84 [70,99] endpoints required.")
    add("m8c4_ecog_persistent_worsening", group="ecog", table="ECOG", columns=["ECOG", "ECOGDAY"],
        units="binary indicator", direction="persistent worsening across W56 and W84",
        construction="1 if baseline, W56, W84 observed and (W56-baseline)>0 and (W84-baseline)>0, else 0; NaN unless all three endpoints observed.",
        temporal="Baseline <=0, W56 [43,69], W84 [70,99] observed.")
    add("m8c4_ecog_recovery_after_worsening", group="ecog", table="ECOG", columns=["ECOG", "ECOGDAY"],
        units="binary indicator", direction="recovery after early W56 worsening by W84",
        construction="1 if baseline, W56, W84 observed and W56>baseline and W84<W56, else 0; NaN unless all three endpoints observed.",
        temporal="Baseline <=0, W56 [43,69], W84 [70,99] observed.")

    # Weight
    add("m8c4_weight_baseline", group="weight", table="VS", columns=["WEIGHT", "VSTESTDAY"],
        units="weight kg", direction="no monotone risk direction asserted",
        construction="Latest valid patient-day median weight with day <=0.",
        temporal="Baseline day <=0; negative prior days allowed; Day 0 included.")
    for wname, suffix in (("W28", "w28"), ("W56", "w56"), ("W84", "w84")):
        meta = WINDOW_DEFINITIONS[wname]
        add(f"m8c4_weight_{suffix}", group="weight", table="VS", columns=["WEIGHT", "VSTESTDAY"],
            units="weight kg", direction="no monotone risk direction asserted",
            construction=f"Existing valid patient-day median weight in window [{meta['lower']:g}, {meta['upper']:g}] closest to anchor day {meta['anchor']:g}; tie -> earlier day.",
            temporal=f"Fixed window {wname} [{meta['lower']:g}, {meta['upper']:g}]; missing if absent; no fill.")
        add(f"m8c4_weight_rel_change_pct_{suffix}", group="weight", table="VS", columns=["WEIGHT", "VSTESTDAY"],
            units="percent relative weight change from baseline", direction="positive = weight gain; negative = weight loss",
            construction=f"100*(weight_{suffix}-baseline)/baseline requiring baseline >0 and both finite endpoints.",
            temporal=f"Baseline <=0 and {wname} window; no extrapolation.")
        add(f"m8c4_weight_rate_pct_per_28d_{suffix}", group="weight", table="VS", columns=["WEIGHT", "VSTESTDAY"],
            units="percent relative weight change per 28 observed days", direction="positive = weight gain rate; negative = weight loss rate",
            construction=f"100*(weight_{suffix}-baseline)/baseline * 28/(observed_day_{suffix}-observed_baseline_day), requiring baseline >0, finite distinct endpoints and actual time separation >=14 days; observed normalized rate, not an extrapolated measurement.",
            temporal=f"Baseline <=0 and {wname} window; actual observed selected endpoint days retained only internally for rate denominator and never exposed as features.")
    add("m8c4_weight_persistent_loss", group="weight", table="VS", columns=["WEIGHT", "VSTESTDAY"],
        units="binary indicator", direction="weight loss persisting across W56 and W84",
        construction="1 if baseline, W56, W84 observed and W56<baseline and W84<W56, else 0; NaN unless all three endpoints observed.",
        temporal="Baseline <=0, W56 [43,69], W84 [70,99] observed.")
    add("m8c4_weight_persistent_gain", group="weight", table="VS", columns=["WEIGHT", "VSTESTDAY"],
        units="binary indicator", direction="weight gain persisting across W56 and W84",
        construction="1 if baseline, W56, W84 observed and W56>baseline and W84>W56, else 0; NaN unless all three endpoints observed.",
        temporal="Baseline <=0, W56 [43,69], W84 [70,99] observed.")

    # QoL
    for prefix, table, col, direction, label in QOL_SCORE_DEFS:
        add(f"m8c4_{prefix}_baseline", group="qol", table=table, columns=[col, "QSDAY"],
            units=f"0-100 EORTC {label}", direction=direction,
            construction="Latest valid patient-day median score with day <=0.",
            temporal="Baseline day <=0; negative prior days allowed; Day 0 included.")
        add(f"m8c4_{prefix}_w84", group="qol", table=table, columns=[col, "QSDAY"],
            units=f"0-100 EORTC {label}", direction=direction,
            construction="Existing valid patient-day median score in W84 [70,99] closest to anchor day 84.5; tie -> earlier day.",
            temporal="Late window W84 [70,99]; early W28/W56 QoL changes not constructed because paired baseline support is <5 patients in coverage audit.")
        add(f"m8c4_{prefix}_change_w84", group="qol", table=table, columns=[col, "QSDAY"],
            units=f"0-100 EORTC {label} change (W84 minus baseline)", direction=f"change direction inherits score semantics: {direction}",
            construction="W84 score minus baseline score requiring both observed endpoints.",
            temporal="Baseline <=0 and W84 [70,99] observed; no early-window QoL slope or higher-order trajectory.")

    # Secondary vitals
    for prefix, col, label in (
        ("hrtrate", "HRTRATE", "heart rate bpm"),
        ("sysbp", "SYSBP", "systolic blood pressure mmHg"),
        ("diabp", "DIABP", "diastolic blood pressure mmHg"),
    ):
        add(f"m8c4_{prefix}_baseline", group="secondary_vitals", table="VS", columns=[col, "VSTESTDAY"],
            units=label, direction="no simple monotone risk direction asserted",
            construction="Latest valid patient-day median value with day <=0.",
            temporal="Baseline day <=0; negative prior days allowed; Day 0 included.")
        add(f"m8c4_{prefix}_w84", group="secondary_vitals", table="VS", columns=[col, "VSTESTDAY"],
            units=label, direction="no simple monotone risk direction asserted",
            construction="Existing valid patient-day median value in W84 [70,99] closest to anchor day 84.5; tie -> earlier day.",
            temporal="Late window W84 [70,99]; bounded secondary representation, missing if absent.")
        add(f"m8c4_{prefix}_change_w84", group="secondary_vitals", table="VS", columns=[col, "VSTESTDAY"],
            units=f"{label} change (W84 minus baseline)", direction="positive = increase from baseline",
            construction="W84 value minus baseline value requiring both observed endpoints.",
            temporal="Baseline <=0 and W84 [70,99] observed.")
    if set(specs) != set(ALL_HARMONIZED_COLUMNS):
        raise M8C4TemporalError("Harmonized temporal feature spec set mismatch")
    return specs


def _subset_manifest_for_columns(
    full_manifest: Mapping[str, Any],
    columns: Sequence[str],
    *,
    representation_id: str,
    representation_kind: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cols = [str(c) for c in columns]
    missing = [c for c in cols if c not in full_manifest.get("feature_specs", {})]
    if missing:
        raise M8C4TemporalError(f"Representation {representation_id} missing feature metadata: {missing}")
    manifest = {
        "schema_version": "m8c4-feature-representation-manifest-v1",
        "temporal_module_version": M8C4_TEMPORAL_VERSION,
        "factory_version": str(full_manifest.get("factory_version", "m5-features-v1")),
        "feature_space": representation_id,
        "representation_id": representation_id,
        "representation_kind": representation_kind,
        "acquisition_restricted": True,
        "feature_count": len(cols),
        "raw_feature_columns": cols,
        "feature_blocks": {c: str(full_manifest["feature_blocks"][c]) for c in cols},
        "acquisition_sensitive_features": [],
        "feature_specs": {c: dict(full_manifest["feature_specs"][c]) for c in cols},
        "one_row_per_patient": bool(full_manifest.get("one_row_per_patient", True)),
    }
    if extra:
        manifest.update(dict(extra))
    return manifest


def build_m8c4_representation_dataset(
    sources: M5FeatureSources,
    representation_cfg: Mapping[str, Any],
) -> FeatureDataset:
    """Build one authorized M8C.4 feature representation from raw M5 sources."""

    rep_id = str(representation_cfg["representation_id"])
    kind = str(representation_cfg["kind"])
    if kind == "m5_legacy":
        blocks = [str(b) for b in representation_cfg["m5_blocks"]]
        ds = build_m5_feature_dataset(
            sources, blocks=blocks, acquisition_restricted=True
        )
        include = representation_cfg.get("include_columns")
        if include is not None:
            cols = [str(c) for c in include]
            missing = [c for c in cols if c not in ds.X.columns]
            if missing:
                raise M8C4TemporalError(f"Legacy representation {rep_id} missing columns: {missing}")
            frame = ds.X.loc[:, cols].reset_index(drop=True)
            manifest = _subset_manifest_for_columns(
                ds.manifest,
                cols,
                representation_id=rep_id,
                representation_kind=kind,
                extra={"m5_blocks": blocks},
            )
            return FeatureDataset(
                X=frame,
                targets=ds.targets,
                alignment=ds.alignment,
                metadata=ds.metadata,
                feature_space=rep_id,
                manifest=manifest,
            )
        manifest = dict(ds.manifest)
        manifest["representation_id"] = rep_id
        manifest["representation_kind"] = kind
        manifest["m5_blocks"] = blocks
        manifest["feature_space"] = rep_id
        return FeatureDataset(
            X=ds.X,
            targets=ds.targets,
            alignment=ds.alignment,
            metadata=ds.metadata,
            feature_space=rep_id,
            manifest=manifest,
        )
    if kind == "harmonized":
        baseline_ds = build_m5_feature_dataset(
            sources, blocks=["clinical_baseline"], acquisition_restricted=True
        )
        groups = [str(g) for g in representation_cfg["harmonized_groups"]]
        harmonized = build_harmonized_temporal_features(
            sources,
            groups=groups,
            minimum_separation_days=float(
                representation_cfg.get("weight_minimum_separation_days", 14.0)
            ),
        )
        frame = pd.concat([baseline_ds.X.reset_index(drop=True), harmonized], axis=1)
        cols = [str(c) for c in frame.columns]
        harm_specs = temporal_feature_specs()
        full_manifest = {
            "factory_version": baseline_ds.manifest.get("factory_version", "m5-features-v1"),
            "feature_specs": {
                **{str(k): dict(v) for k, v in baseline_ds.manifest["feature_specs"].items()},
                **{c: dict(harm_specs[c]) for c in harmonized.columns},
            },
            "feature_blocks": {
                **{str(k): str(v) for k, v in baseline_ds.manifest["feature_blocks"].items()},
                **{c: f"m8c4_{harm_specs[c]['group']}" for c in harmonized.columns},
            },
            "one_row_per_patient": True,
        }
        manifest = _subset_manifest_for_columns(
            full_manifest,
            cols,
            representation_id=rep_id,
            representation_kind=kind,
            extra={
                "clinical_baseline_block": "clinical_baseline",
                "harmonized_groups": groups,
                "temporal_feature_count": int(len(harmonized.columns)),
                "baseline_feature_count": int(baseline_ds.X.shape[1]),
            },
        )
        return FeatureDataset(
            X=frame.reset_index(drop=True),
            targets=baseline_ds.targets,
            alignment=baseline_ds.alignment,
            metadata=baseline_ds.metadata,
            feature_space=rep_id,
            manifest=manifest,
        )
    raise M8C4TemporalError(f"Unknown representation kind: {kind}")


def apply_fold_support_filter(
    X_train_raw: pd.DataFrame,
    feature_kinds: Mapping[str, str],
    *,
    minimum_nonmissing: int,
    minimum_unique_values: int = 2,
    apply_filter: bool = True,
) -> dict[str, Any]:
    """Deterministic outcome-independent raw-feature support filtering on outer training only."""

    order = [str(c) for c in X_train_raw.columns]
    if not apply_filter:
        return {
            "selected_columns": order,
            "dropped_columns": {},
            "minimum_nonmissing": int(minimum_nonmissing),
            "minimum_unique_values": int(minimum_unique_values),
            "filter_applied": False,
        }
    selected = []
    dropped: dict[str, str] = {}
    for col in order:
        arr = X_train_raw[col].to_numpy(dtype=float)
        nonmissing = int(np.sum(np.isfinite(arr)))
        if nonmissing < int(minimum_nonmissing):
            dropped[col] = f"nonmissing_below_{int(minimum_nonmissing)} (n={nonmissing})"
            continue
        uniq = int(np.unique(arr[np.isfinite(arr)]).size)
        if uniq < int(minimum_unique_values):
            dropped[col] = f"unique_values_below_{int(minimum_unique_values)} (n_unique={uniq})"
            continue
        selected.append(col)
    if not selected:
        raise M8C4TemporalError("Fold support filter removed all raw features")
    return {
        "selected_columns": selected,
        "dropped_columns": dropped,
        "minimum_nonmissing": int(minimum_nonmissing),
        "minimum_unique_values": int(minimum_unique_values),
        "filter_applied": True,
    }
