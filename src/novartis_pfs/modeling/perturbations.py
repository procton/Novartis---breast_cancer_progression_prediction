"""Deterministic M4 robustness perturbations and development-only subgroup definitions."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.data.loader import load_table
from novartis_pfs.features.factory import (
    LONGITUDINAL_SPECS,
    FeatureSources,
    subset_feature_sources,
)

OBSERVATION_THINNING_SEED = 3101
DAY_COLUMNS = {
    "VS": "VSTESTDAY",
    "ECOG": "ECOGDAY",
    "ECG": "ECGDAY",
    "QS1": "QSDAY",
    "QS2": "QSDAY",
}


def _empty_like(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.iloc[0:0].copy(deep=True)


def thin_feature_sources(
    sources: FeatureSources,
    *,
    retention_percent: int,
    seed: int = OBSERVATION_THINNING_SEED,
) -> FeatureSources:
    """Apply M3 S02 deterministic observation thinning to supplementary sources."""

    if not 0 < int(retention_percent) <= 100:
        raise ValueError("retention_percent must be in (0, 100]")
    thinned: dict[str, pd.DataFrame] = {}
    for table, frame in sources.supplementary_sources.items():
        if frame.empty or table not in DAY_COLUMNS:
            thinned[table] = frame.copy(deep=True)
            continue
        day_col = DAY_COLUMNS[table]
        work = frame.copy(deep=True)
        if day_col not in work.columns:
            raise ValueError(f"Thinning table {table} missing day column {day_col}")
        day_num = pd.to_numeric(work[day_col].astype(str).str.strip(), errors="coerce")
        if bool(day_num.isna().any()):
            raise ValueError(f"Thinning table {table} has non-numeric day values")
        work["__day_num"] = day_num.to_numpy(dtype=float)
        columns_order = list(frame.columns)
        canonical = list(
            zip(
                *[
                    work[col].astype(str).tolist()
                    for col in columns_order
                ]
            )
        )
        work["__canonical"] = canonical
        work = work.sort_values(
            ["USUBJID", "__day_num", "__canonical"],
            kind="mergesort",
        ).reset_index(drop=True)
        work["__ordinal"] = work.groupby("USUBJID", sort=False).cumcount()
        keep_mask: list[bool] = []
        uids = work["USUBJID"].astype(str).to_numpy()
        ordinals = work["__ordinal"].to_numpy()
        for uid, ordinal in zip(uids, ordinals):
            digest = hashlib.sha256(
                f"{seed}:{table}:{uid}:{int(ordinal)}".encode("utf-8")
            ).hexdigest()
            bucket = int(digest[:8], 16) % 100
            keep_mask.append(bucket < int(retention_percent))
        thinned[table] = (
            work.loc[keep_mask, columns_order]
            .reset_index(drop=True)
            .copy(deep=True)
        )
    return replace(sources, supplementary_sources=thinned)


def drop_feature_tables(
    sources: FeatureSources,
    dropped_tables: Iterable[str],
) -> FeatureSources:
    """Drop listed supplementary tables for all patients (whole-modality dropout)."""

    drop_set = {str(table) for table in dropped_tables}
    updated: dict[str, pd.DataFrame] = {}
    for table, frame in sources.supplementary_sources.items():
        if table in drop_set:
            updated[table] = _empty_like(frame)
        else:
            updated[table] = frame.copy(deep=True)
    return replace(sources, supplementary_sources=updated)


def drop_table_columns_if_present(
    sources: FeatureSources,
    table: str,
    columns: Iterable[str],
) -> tuple[FeatureSources, list[str]]:
    columns_list = [str(col) for col in columns]
    if table not in sources.supplementary_sources:
        return sources, []
    frame = sources.supplementary_sources[table]
    present = [col for col in columns_list if col in frame.columns]
    if not present:
        return sources, []
    updated = dict(sources.supplementary_sources)
    updated[table] = frame.drop(columns=present)
    return replace(sources, supplementary_sources=updated), present


def load_zero_support_columns(feature_audit_csv: str | Path) -> list[str]:
    path = Path(feature_audit_csv)
    if not path.is_file():
        raise FileNotFoundError(f"M2 feature audit CSV not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "column_name" not in frame.columns or "nonzero_count" not in frame.columns:
        raise ValueError("M2 feature audit CSV missing required columns")
    zero = frame.loc[frame["nonzero_count"].astype(int) == 0, "column_name"].tolist()
    return sorted(str(name) for name in zero)


def _subgroup_record(
    *,
    name: str,
    family: str,
    definition: str,
    mask: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    minimums: Mapping[str, Any],
    note: str = "",
) -> dict[str, Any]:
    from novartis_pfs.validation.metric import comparable_pair_count

    n_patients = int(mask.sum())
    events = int((mask & (event == 1)).sum())
    censored = int((mask & (event == 0)).sum())
    pairs = (
        comparable_pair_count(
            time[mask], event[mask], minimum_event_time=99.0
        )
        if n_patients > 0
        else 0
    )
    adequate = (
        n_patients >= int(minimums["n_patients_min"])
        and events >= int(minimums["events_min"])
        and censored >= int(minimums["censored_min"])
        and (pairs > 0 if bool(minimums["require_positive_comparable_pairs"]) else True)
    )
    return {
        "subgroup": name,
        "family": family,
        "definition": definition,
        "n_patients": n_patients,
        "events": events,
        "censored": censored,
        "comparable_pairs": int(pairs),
        "adequacy_status": (
            "eligible_for_quantitative_diagnostic"
            if adequate
            else "descriptive_only_excluded_from_quantitative_promotion"
        ),
        "note": note,
    }


def build_development_subgroup_definitions(
    *,
    development_ids: Sequence[str],
    dev_main_source: pd.DataFrame,
    shared_feature_frame: pd.DataFrame,
    dev_event: np.ndarray,
    dev_time: np.ndarray,
    data_root: str | Path,
    minimums: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Recalculate M3 S06 subgroup support/adequacy on development patients only."""

    dev_ids = [str(pid) for pid in development_ids]
    if list(dev_main_source["USUBJID"].astype(str)) != dev_ids:
        raise ValueError("Development main source alignment mismatch")
    if len(shared_feature_frame) != len(dev_ids):
        raise ValueError("Shared feature frame alignment mismatch")
    dev_event = np.asarray(dev_event, dtype=int)
    dev_time = np.asarray(dev_time, dtype=float)
    age = dev_main_source["AGEGROUP"].astype(str).str.strip().to_numpy()
    meno = dev_main_source["MENOSTAT"].astype(str).str.strip().to_numpy()
    meta = dev_main_source["META"].astype(str).str.strip().to_numpy()
    stage_init = dev_main_source["STAGEINIT"].astype(str).str.strip().to_numpy()
    stage_bsl = dev_main_source["STAGEBSL"].astype(str).str.strip().to_numpy()
    ecog_baseline = pd.to_numeric(
        shared_feature_frame["ecog_baseline"], errors="coerce"
    ).to_numpy(dtype=float)

    records: list[dict[str, Any]] = []
    masks: dict[str, np.ndarray] = {}

    def add(
        name: str,
        family: str,
        definition: str,
        mask: np.ndarray,
        note: str = "",
    ) -> None:
        masks[name] = mask.astype(bool)
        records.append(
            _subgroup_record(
                name=name,
                family=family,
                definition=definition,
                mask=mask,
                event=dev_event,
                time=dev_time,
                minimums=minimums,
                note=note,
            )
        )

    age_labels = {"1": "<50", "2": "50-<60", "3": "60-<70", "4": "70-<80", "5": ">=80"}
    for level in ("1", "2", "3", "4", "5"):
        add(
            f"age_group_{level}",
            "age",
            f"AGEGROUP == {level} ({age_labels[level]} years)",
            age == level,
        )
    add("menopausal_pre_peri", "menopausal_status", "MENOSTAT == '1'", meno == "1")
    add("menopausal_post", "menopausal_status", "MENOSTAT == '2'", meno == "2")
    add("menopausal_missing", "menopausal_status", "MENOSTAT blank", meno == "")
    add("initial_stage_IV", "initial_stage", "STAGEINIT == 8", stage_init == "8")
    add(
        "initial_stage_below_IV",
        "initial_stage",
        "STAGEINIT in 0-7",
        np.isin(stage_init, [str(i) for i in range(0, 8)]),
    )
    add("initial_stage_missing", "initial_stage", "STAGEINIT blank", stage_init == "")
    add(
        "baseline_stage_below_IV_sparse",
        "baseline_stage_reference",
        "STAGEBSL in 0-7",
        np.isin(stage_bsl, [str(i) for i in range(0, 8)]),
        note="Very sparse; descriptive-only expected.",
    )
    add(
        "metastatic_no_sparse",
        "metastatic_reference",
        "META == 0",
        meta == "0",
        note="Very sparse; descriptive-only expected.",
    )
    for table, label in (
        ("PriorMED", "prior_systemic_therapy_record"),
        ("PriorRAD", "prior_radiotherapy_record"),
        ("PriorSUR", "prior_surgery_record"),
    ):
        raw = load_table(Path(data_root) / "train" / f"{table}.csv")
        present_ids = set(raw["USUBJID"].astype(str))
        present_mask = np.array([pid in present_ids for pid in dev_ids], dtype=bool)
        add(
            f"{label}_present",
            "prior_treatment_availability",
            f"Patient has >=1 row in {table}.csv",
            present_mask,
            note="Presence vs absence is a record-availability proxy, not confirmed clinical absence.",
        )
        add(
            f"{label}_absent",
            "prior_treatment_availability",
            f"Patient has no row in {table}.csv",
            ~present_mask,
            note="Absence is a collection proxy, not confirmed clinical absence.",
        )
    add(
        "baseline_ecog_0",
        "baseline_ecog",
        "Latest distinct valid ECOG day <=0 equals 0 (same-day conflicts excluded)",
        np.isfinite(ecog_baseline) & (ecog_baseline == 0.0),
    )
    add(
        "baseline_ecog_ge_1",
        "baseline_ecog",
        "Latest distinct valid ECOG day <=0 is >=1 (same-day conflicts excluded)",
        np.isfinite(ecog_baseline) & (ecog_baseline >= 1.0),
    )
    add(
        "baseline_ecog_missing_or_ambiguous",
        "baseline_ecog",
        "No unambiguous baseline ECOG observation at day <=0",
        ~np.isfinite(ecog_baseline),
    )
    return records, masks
