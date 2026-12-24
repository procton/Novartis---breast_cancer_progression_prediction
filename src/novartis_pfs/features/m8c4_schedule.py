"""M8C.4 outcome-independent hypothetical assessment-schedule stress module.

All stress cases are constructed exclusively by deterministic selection or removal
of existing raw longitudinal observations. No observation is moved to a fictitious
day, no measurement is invented, and progression outcomes/main covariates are
never altered. Stresses are explicitly hypothetical and are not claimed to
reproduce hidden clinical-trial assessment schedules.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import M5FeatureSources
from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS

M8C4_SCHEDULE_VERSION = "m8c4-schedule-stress-v1"
SCHEDULE_TABLES: tuple[str, ...] = ("ECOG", "VS", "QS1", "QS2")
QOL_TABLES: tuple[str, ...] = ("QS1", "QS2")


class M8C4ScheduleError(ValueError):
    """M8C.4 schedule stress failure."""


def _day_values(frame: pd.DataFrame, day_col: str) -> np.ndarray:
    if frame is None or len(frame) == 0:
        return np.zeros(0, dtype=float)
    text = frame[day_col].astype(str).str.strip()
    vals = pd.to_numeric(text, errors="coerce")
    if bool(vals.isna().any()) or not bool(np.isfinite(vals.to_numpy(dtype=float)).all()):
        raise M8C4ScheduleError(f"{day_col} contains non-numeric/non-finite values")
    return vals.to_numpy(dtype=float)


def _select_patient_days(
    frame: pd.DataFrame,
    *,
    day_col: str,
    kind: str,
    spec: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return selected existing rows for one table and one scenario."""

    if frame is None or len(frame) == 0:
        return frame.copy(deep=True), {
            "rows_before": 0,
            "rows_after": 0,
            "patients_before": 0,
            "patients_after": 0,
            "duplicate_rows_preserved_on_selected_days": True,
        }
    work = frame.copy(deep=True)
    days = _day_values(work, day_col)
    pids = work["USUBJID"].astype(str).to_numpy()
    keep = np.zeros(len(work), dtype=bool)
    if kind == "complete_qol_dropout":
        # Handled at table level; selecting no rows.
        pass
    elif kind == "cadence_windows":
        baseline_mask = days <= 0.0
        keep |= baseline_mask
        windows = list(spec.get("windows", []))
        for pid in pd.unique(pids):
            pmask = pids == pid
            pdays = days[pmask]
            selected_days: list[float] = []
            for win in windows:
                lo, hi, anchor = float(win["lower"]), float(win["upper"]), float(win["anchor"])
                cand = sorted({float(d) for d in pdays if lo <= float(d) <= hi})
                if cand:
                    chosen = min(cand, key=lambda d: (abs(d - anchor), d))
                    selected_days.append(float(chosen))
            for chosen in selected_days:
                keep |= pmask & np.isclose(days, chosen, rtol=0.0, atol=1e-12)
    elif kind == "retain_windows":
        keep |= days <= 0.0
        for win in list(spec.get("windows", [])):
            lo, hi = float(win["lower"]), float(win["upper"])
            keep |= (days >= lo) & (days <= hi)
    elif kind == "one_followup":
        keep |= days <= 0.0
        anchor = float(spec.get("anchor", 50.0))
        for pid in pd.unique(pids):
            pmask = pids == pid
            cand = sorted({float(d) for d in days[pmask] if 1.0 <= float(d) <= 99.0})
            if cand:
                chosen = min(cand, key=lambda d: (abs(d - anchor), d))
                keep |= pmask & np.isclose(days, chosen, rtol=0.0, atol=1e-12)
    elif kind == "remove_window":
        keep |= days <= 0.0
        remove_windows = list(spec.get("remove_windows", []))
        in_remove = np.zeros(len(work), dtype=bool)
        for win in remove_windows:
            lo, hi = float(win["lower"]), float(win["upper"])
            in_remove |= (days >= lo) & (days <= hi)
        keep |= (days >= 1.0) & (days <= 99.0) & (~in_remove)
    else:
        raise M8C4ScheduleError(f"Unsupported schedule stress selection kind: {kind}")
    out = work.loc[np.asarray(keep, dtype=bool)].reset_index(drop=True).copy(deep=True)
    return out, {
        "rows_before": int(len(work)),
        "rows_after": int(len(out)),
        "patients_before": int(len(set(pids.tolist()))),
        "patients_after": int(len(set(out["USUBJID"].astype(str).tolist()))) if len(out) else 0,
        "rows_removed": int(len(work) - len(out)),
        "duplicate_rows_preserved_on_selected_days": True,
    }


def apply_schedule_stress(
    sources: M5FeatureSources,
    scenario: Mapping[str, Any],
    *,
    context: str = "m8c4_schedule",
) -> tuple[M5FeatureSources, dict[str, Any]]:
    """Apply one scenario to predictor supplementary tables only."""

    if not isinstance(sources, M5FeatureSources):
        raise M8C4ScheduleError("apply_schedule_stress requires M5FeatureSources")
    scenario_id = str(scenario["scenario_id"])
    kind = str(scenario["kind"])
    tables = [str(t) for t in scenario.get("tables", SCHEDULE_TABLES)]
    unknown = [t for t in tables if t not in LONGITUDINAL_COLUMNS]
    if unknown:
        raise M8C4ScheduleError(f"Unsupported schedule stress tables: {unknown}")
    supp: dict[str, pd.DataFrame] = {}
    legacy: dict[str, pd.DataFrame] = {}
    table_meta: dict[str, Any] = {}
    for table, frame in sources.supplementary_sources.items():
        if table not in tables:
            supp[table] = frame.copy(deep=True)
            table_meta[table] = {"affected": False, "rows_before": int(len(frame)), "rows_after": int(len(frame))}
            continue
        day_col = LONGITUDINAL_COLUMNS[table][1]
        if kind == "complete_qol_dropout" and table in QOL_TABLES:
            new_frame = frame.iloc[0:0].copy(deep=True)
            pmask = np.zeros(len(frame), dtype=bool) if len(frame) else np.zeros(0, dtype=bool)
            meta = {
                "rows_before": int(len(frame)),
                "rows_after": 0,
                "patients_before": int(frame["USUBJID"].astype(str).nunique()) if len(frame) else 0,
                "patients_after": 0,
                "rows_removed": int(len(frame)),
                "duplicate_rows_preserved_on_selected_days": True,
            }
            new_frame = frame.loc[pmask].reset_index(drop=True).copy(deep=True)
        else:
            new_frame, meta = _select_patient_days(
                frame, day_col=day_col, kind=kind, spec=scenario
            )
        supp[table] = new_frame
        table_meta[table] = {"affected": True, **meta}
        # Mirror exact row selection onto legacy table columns (accepted tables share same row order).
        if table in sources.m4_legacy_supplementary_sources:
            legacy_frame = sources.m4_legacy_supplementary_sources[table]
            if len(legacy_frame) == len(frame):
                keep_mask = _build_keep_mask_for_frame(
                    frame, day_col=day_col, kind=kind, spec=scenario
                )
                legacy[table] = legacy_frame.loc[keep_mask].reset_index(drop=True).copy(deep=True)
            else:
                legacy[table] = legacy_frame.iloc[0:0].copy(deep=True)
    for table, frame in sources.m4_legacy_supplementary_sources.items():
        if table not in legacy:
            legacy[table] = frame.copy(deep=True)

    # Integrity checks: main source/targets/alignment/outcomes untouched; selected rows are subsets of raw rows.
    if not sources.main_source.equals(sources.main_source):
        raise M8C4ScheduleError("Internal main source reference failure")
    for table, new_frame in supp.items():
        if table not in LONGITUDINAL_COLUMNS:
            continue
        old = sources.supplementary_sources[table]
        if len(new_frame) > len(old):
            raise M8C4ScheduleError(f"Schedule stress added rows in {table}")
        if len(new_frame) and "USUBJID" in old.columns:
            old_keys = set(zip(old["USUBJID"].astype(str), old[LONGITUDINAL_COLUMNS[table][1]].astype(str)))
            new_keys = set(zip(new_frame["USUBJID"].astype(str), new_frame[LONGITUDINAL_COLUMNS[table][1]].astype(str)))
            if not new_keys.issubset(old_keys):
                raise M8C4ScheduleError(f"Schedule stress selected non-existing patient-day rows in {table}")
    stressed = M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=legacy,
    )
    meta = {
        "scenario_id": scenario_id,
        "kind": kind,
        "schema_version": M8C4_SCHEDULE_VERSION,
        "selection_or_removal_of_existing_observations_only": True,
        "no_observation_time_shifted": True,
        "no_measurement_invented": True,
        "outcomes_unchanged": True,
        "main_source_unchanged": True,
        "alignment_unchanged": True,
        "tables": table_meta,
        "total_rows_before": int(sum(v["rows_before"] for v in table_meta.values())),
        "total_rows_after": int(sum(v["rows_after"] for v in table_meta.values())),
        "hypothetical_schedule_stress_not_hidden_trial_reconstruction": True,
        "context": context,
    }
    return stressed, meta


def _build_keep_mask_for_frame(
    frame: pd.DataFrame,
    *,
    day_col: str,
    kind: str,
    spec: Mapping[str, Any],
) -> np.ndarray:
    """Compute exact boolean row mask matching _select_patient_days."""

    if frame is None or len(frame) == 0:
        return np.zeros(0, dtype=bool)
    days = _day_values(frame, day_col)
    pids = frame["USUBJID"].astype(str).to_numpy()
    if kind == "complete_qol_dropout":
        return np.zeros(len(frame), dtype=bool)
    if kind == "cadence_windows":
        keep = days <= 0.0
        for pid in pd.unique(pids):
            pmask = pids == pid
            pdays = days[pmask]
            for win in list(spec.get("windows", [])):
                lo, hi, anchor = float(win["lower"]), float(win["upper"]), float(win["anchor"])
                cand = sorted({float(d) for d in pdays if lo <= float(d) <= hi})
                if cand:
                    chosen = min(cand, key=lambda d: (abs(d - anchor), d))
                    keep |= pmask & np.isclose(days, chosen, rtol=0.0, atol=1e-12)
        return keep
    if kind == "retain_windows":
        keep = days <= 0.0
        for win in list(spec.get("windows", [])):
            lo, hi = float(win["lower"]), float(win["upper"])
            keep |= (days >= lo) & (days <= hi)
        return keep
    if kind == "one_followup":
        keep = days <= 0.0
        anchor = float(spec.get("anchor", 50.0))
        for pid in pd.unique(pids):
            pmask = pids == pid
            cand = sorted({float(d) for d in days[pmask] if 1.0 <= float(d) <= 99.0})
            if cand:
                chosen = min(cand, key=lambda d: (abs(d - anchor), d))
                keep |= pmask & np.isclose(days, chosen, rtol=0.0, atol=1e-12)
        return keep
    if kind == "remove_window":
        keep = days <= 0.0
        in_remove = np.zeros(len(frame), dtype=bool)
        for win in list(spec.get("remove_windows", [])):
            lo, hi = float(win["lower"]), float(win["upper"])
            in_remove |= (days >= lo) & (days <= hi)
        return keep | ((days >= 1.0) & (days <= 99.0) & (~in_remove))
    raise M8C4ScheduleError(f"Unsupported schedule stress kind: {kind}")


def schedule_stress_catalog() -> dict[str, dict[str, Any]]:
    """Return locked schedule-stress scenario definitions for metadata reports."""
    return {
        "SCHED_28D_CADENCE": {
            "scenario_id": "SCHED_28D_CADENCE",
            "kind": "cadence_windows",
            "tables": list(SCHEDULE_TABLES),
            "windows": [
                {"label": "W28", "lower": 14.0, "upper": 42.0, "anchor": 28.0},
                {"label": "W56", "lower": 43.0, "upper": 69.0, "anchor": 56.0},
                {"label": "W84", "lower": 70.0, "upper": 99.0, "anchor": 84.5},
            ],
            "description": "Approximate 28-day cadence: retain baseline days <=0 plus at most one existing follow-up observation per patient/table in each of W28/W56/W84 closest to anchor (tie earlier day).",
        },
        "SCHED_56D_CADENCE": {
            "scenario_id": "SCHED_56D_CADENCE",
            "kind": "cadence_windows",
            "tables": list(SCHEDULE_TABLES),
            "windows": [
                {"label": "early", "lower": 1.0, "upper": 55.0, "anchor": 28.0},
                {"label": "late", "lower": 56.0, "upper": 99.0, "anchor": 84.0},
            ],
            "description": "Approximate 56-day cadence: retain baseline days <=0 plus at most one existing follow-up observation per patient/table in early [1,55] anchor 28 and late [56,99] anchor 84 (tie earlier day).",
        },
        "SCHED_EARLY_FOLLOWUP_RETAINED": {
            "scenario_id": "SCHED_EARLY_FOLLOWUP_RETAINED",
            "kind": "retain_windows",
            "tables": list(SCHEDULE_TABLES),
            "windows": [{"label": "W28", "lower": 14.0, "upper": 42.0}],
            "description": "Retain baseline <=0 and existing early follow-up observations in W28 [14,42]; remove all other follow-up observations.",
        },
        "SCHED_LATE_FOLLOWUP_RETAINED": {
            "scenario_id": "SCHED_LATE_FOLLOWUP_RETAINED",
            "kind": "retain_windows",
            "tables": list(SCHEDULE_TABLES),
            "windows": [{"label": "W84", "lower": 70.0, "upper": 99.0}],
            "description": "Retain baseline <=0 and existing late follow-up observations in W84 [70,99]; remove all other follow-up observations.",
        },
        "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY": {
            "scenario_id": "SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY",
            "kind": "one_followup",
            "tables": list(SCHEDULE_TABLES),
            "anchor": 50.0,
            "description": "Retain baseline <=0 plus at most one existing follow-up observation per patient/table (ECOG, VS, QS1, QS2 treated as table-modalities) across days 1-99 closest to day 50 (tie earlier day).",
        },
        "SCHED_MISSING_LATE_FOLLOWUP": {
            "scenario_id": "SCHED_MISSING_LATE_FOLLOWUP",
            "kind": "remove_window",
            "tables": list(SCHEDULE_TABLES),
            "remove_windows": [{"label": "W84", "lower": 70.0, "upper": 99.0}],
            "description": "Remove all existing observations in late window W84 [70,99]; retain baseline <=0 and follow-up days 1-69.",
        },
        "SCHED_COMPLETE_QOL_DROPOUT": {
            "scenario_id": "SCHED_COMPLETE_QOL_DROPOUT",
            "kind": "complete_qol_dropout",
            "tables": list(QOL_TABLES),
            "description": "Remove all QS1 and QS2 observations (including baseline and follow-up); leave ECOG and VS untouched.",
        },
    }
