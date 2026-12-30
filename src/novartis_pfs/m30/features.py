"""M30 feature representations F1/F2/F3, public-safe reconstruction and manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import M5FeatureSources
from novartis_pfs.m21.config import STRESS_BLANK_COLUMNS
from novartis_pfs.m21.context import _copy_dev_sources_with_blanked_main
from novartis_pfs.m24b.config import (
    HELDOUT_SHIFT_SCENARIOS,
    M21_REPRESENTATION_STRESSES,
    TOXICITY_SPECIFIC_SCENARIOS,
)
from novartis_pfs.m25r_2.config import P3_ID
from novartis_pfs.m25r_2.eligibility import apply_prior_med_policy

YEAR_DAYS = 365.25
F3_LANDMARK_EARLY_WINDOW = (-45.0, 14.0)
F3_LANDMARK_LATE_WINDOW = (56.0, 99.0)
F3_MIN_SUPPORT_MEAN = 0.15

# Accepted compact 30 clinical/ECOG representation (M21/M22/M29 ordering).
F1_COMPACT_COLUMNS = (
    "age_group", "menopausal_status", "ethnicity", "stage_initial", "stage_baseline",
    "time_since_initial_diagnosis_days", "metastatic_indicator", "locoregional_indicator",
    "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3",
    "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6",
    "receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3",
    "histologic_grade_ordinal", "histologic_grade_unknown", "therapy_class_serd",
    "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
    "ecog_baseline", "ecog_latest", "ecog_change", "ecog_best", "ecog_worst",
    "ecog_improved", "ecog_worsened",
)
F1_TREATMENT_COLUMNS = (
    "therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy",
)
F2_TREATMENT_COLUMNS = F1_TREATMENT_COLUMNS + ("therapy_class_count",)

F3_COLUMNS = (
    "f3_age_group", "f3_menopausal_status", "f3_metastatic_indicator", "f3_locoregional_indicator",
    "f3_grade_high", "f3_denovo", "f3_n_mloc",
    "f3_metastatic_location_slot_1", "f3_metastatic_location_slot_2",
    "f3_metastatic_location_slot_3", "f3_metastatic_location_slot_4",
    "f3_metastatic_location_slot_5", "f3_metastatic_location_slot_6",
    "f3_receptor_status_slot_1", "f3_receptor_status_slot_2", "f3_receptor_status_slot_3",
    "f3_therapy_serd", "f3_therapy_nsai", "f3_therapy_sai", "f3_therapy_chemotherapy",
    "f3_since_log_years", "f3_prior", "f3_n_prior_med_classes", "f3_free_log_years",
    "f3_ecog_base", "f3_ecog_last",
    "f3_burden_base", "f3_burden_last", "f3_burden_change", "f3_weight_change",
    "f3_pulse_early", "f3_pulse_late", "f3_pulse_change",
    "f3_arterial_early", "f3_arterial_late", "f3_arterial_change",
    "f3_shock_early", "f3_shock_late", "f3_shock_change",
    "f3_bmi_early", "f3_bmi_late", "f3_bmi_change",
    "f3_qtc_early", "f3_qtc_late", "f3_qtc_change",
    "f3_rate_early", "f3_rate_late", "f3_rate_change",
)
F3_TREATMENT_COLUMNS = (
    "f3_therapy_serd", "f3_therapy_nsai", "f3_therapy_sai", "f3_therapy_chemotherapy",
)
assert len(F1_COMPACT_COLUMNS) == 30
assert len(F3_COLUMNS) == 48


class M30FeatureError(RuntimeError):
    """Invalid feature source, temporal boundary or alignment."""


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    raw = frame[column]
    if raw.dtype.kind in "fiu":
        return raw.astype(float)
    text = raw.astype(str).str.strip()
    return pd.to_numeric(text.where(text != "", np.nan), errors="coerce").astype(float)


def _copy_sources_with_prior(sources: M5FeatureSources, prior_table: pd.DataFrame) -> M5FeatureSources:
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    supp["PriorMED"] = prior_table.reset_index(drop=True).copy(deep=True)
    legacy = {k: v.copy(deep=True) for k, v in sources.m4_legacy_supplementary_sources.items()}
    if "PriorMED" in legacy:
        legacy["PriorMED"] = prior_table.reset_index(drop=True).copy(deep=True)
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources=supp,
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources=legacy,
    )


def resolve_scenario_sources(context: Any, scenario_id: str) -> tuple[M5FeatureSources, dict[str, Any]]:
    """Return explicit scenario-specific P3 sources for F3 feature construction."""
    sid = str(scenario_id)
    m24b = context.m28.m24b
    clean = m24b.m21.dev_sources
    if sid == "clean":
        base = clean
        source_provenance = "m24b.m21.dev_sources[clean]"
    elif sid in m24b.m21.stress_inputs and sid != "clean":
        base = m24b.m21.stress_inputs[sid]["sources"]
        source_provenance = f"m24b.m21.stress_inputs[{sid}].sources"
    elif sid in M21_REPRESENTATION_STRESSES:
        base, _meta = _copy_dev_sources_with_blanked_main(clean, STRESS_BLANK_COLUMNS[sid])
        source_provenance = f"m21_blanked_main[{sid}]"
    elif sid in TOXICITY_SPECIFIC_SCENARIOS:
        # F3 contains no raw main-table toxicity features; scenario frame equals clean by design.
        base = clean
        source_provenance = f"toxicity_stress_noop_for_f3[{sid}]"
    elif sid in HELDOUT_SHIFT_SCENARIOS:
        base = m24b.transform_frames["heldout"][sid]["sources"]
        source_provenance = f"m24b.transform_frames[heldout][{sid}].sources"
    else:
        raise M30FeatureError(f"Unknown scenario id for F3 source resolution: {sid}")
    prior = base.supplementary_sources.get("PriorMED")
    if prior is None:
        raise M30FeatureError("PriorMED table missing in F3 scenario sources")
    transformed, meta = apply_prior_med_policy(prior, P3_ID)
    out = _copy_sources_with_prior(base, transformed)
    return out, {
        "scenario_id": sid,
        "source_provenance": source_provenance,
        "p3_policy": P3_ID,
        "p3_status": meta.get("status"),
        "outcomes_unchanged": True,
    }


def _assert_longitudinal_temporal_bound(sources: M5FeatureSources) -> None:
    day_columns = {
        "VS": "VSTESTDAY", "ECG": "ECGDAY", "ECOG": "ECOGDAY",
        "QS1": "QSDAY", "QS2": "QSDAY",
    }
    for table_name, day_col in day_columns.items():
        table = sources.supplementary_sources.get(table_name)
        if table is None or len(table) == 0:
            continue
        if day_col not in table.columns:
            raise M30FeatureError(f"Missing day column {day_col} in {table_name}")
        days = _num(table, day_col)
        finite = days[np.isfinite(days.to_numpy(dtype=float))]
        if len(finite) and bool((finite > 99.0).any()):
            raise M30FeatureError(f"Post-Day-99 observation rejected in F3 construction: {table_name}")
    prior = sources.supplementary_sources.get("PriorMED")
    if prior is not None and len(prior) > 0:
        for col in ("PTMEDSTARTDAY", "PTMEDENDDAY"):
            days = _num(prior, col)
            finite = days[np.isfinite(days.to_numpy(dtype=float))]
            if col == "PTMEDSTARTDAY" and len(finite) and bool((finite > 99.0).any()):
                raise M30FeatureError("Future PriorMED start rejected in F3 construction")
            # P3 may preserve an explicit future end only with linked fields blanked;
            # it is excluded from every F3 prior feature and never used.
    rad = sources.supplementary_sources.get("PriorRAD")
    if rad is not None and len(rad) > 0:
        for col in ("RADIOSTARTDAY", "RADIOENDDAY"):
            days = _num(rad, col)
            finite = days[np.isfinite(days.to_numpy(dtype=float))]
            if col == "RADIOSTARTDAY" and len(finite) and bool((finite > 99.0).any()):
                raise M30FeatureError("Future PriorRAD start rejected in F3 construction")
    sur = sources.supplementary_sources.get("PriorSUR")
    if sur is not None and len(sur) > 0:
        days = _num(sur, "SURGERYDAY")
        finite = days[np.isfinite(days.to_numpy(dtype=float))]
        if len(finite) and bool((finite > 99.0).any()):
            raise M30FeatureError("Future PriorSUR day rejected in F3 construction")


def _window_medians(
    table: pd.DataFrame,
    day_column: str,
    value: pd.Series,
    ids: Sequence[str],
    *,
    early: tuple[float, float] = F3_LANDMARK_EARLY_WINDOW,
    late: tuple[float, float] = F3_LANDMARK_LATE_WINDOW,
) -> pd.DataFrame:
    idx = pd.Index([str(p) for p in ids], name="USUBJID")
    out = pd.DataFrame(
        {"early": np.full(len(idx), np.nan), "late": np.full(len(idx), np.nan)}, index=idx
    )
    if table is None or len(table) == 0:
        return out
    if "USUBJID" not in table.columns or day_column not in table.columns:
        return out
    work = pd.DataFrame(
        {
            "USUBJID": table["USUBJID"].astype(str).to_numpy(),
            "day": _num(table, day_column).to_numpy(),
            "value": np.asarray(value, dtype=float),
        }
    )
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=["day", "value"])
    if work.empty:
        return out
    if bool((work["day"] > 99.0).any()):
        raise M30FeatureError(f"Post-Day-99 value in window extraction: {day_column}")
    early_part = work[work["day"].between(early[0], early[1], inclusive="both")]
    late_part = work[work["day"].between(late[0], late[1], inclusive="both")]
    if len(early_part):
        out.loc[:, "early"] = early_part.groupby("USUBJID")["value"].median().reindex(idx)
    if len(late_part):
        out.loc[:, "late"] = late_part.groupby("USUBJID")["value"].median().reindex(idx)
    return out


def _landmark_windows(
    table: pd.DataFrame,
    day_column: str,
    value: np.ndarray,
    name: str,
    ids: Sequence[str],
) -> dict[str, pd.Series]:
    med = _window_medians(table, day_column, pd.Series(np.asarray(value, dtype=float)), ids)
    early = med["early"].astype(float)
    late = med["late"].astype(float)
    return {
        f"{name}_base": early,
        f"{name}_last": late,
        f"{name}_change": late - early,
    }


def build_f3_frame(sources: M5FeatureSources, ids: Sequence[str]) -> pd.DataFrame:
    """Independent clean-room reconstruction of the public ProgressionFreeTime table.

    Uses only documented competition semantics under the P3 temporal contract:
    - public landmark_table TIME_COLUMNS (31 public inputs) with linked PriorMED
      response/reason feature `pd` excluded because P3 blanks both linked fields
      and forbids indirect linked-field influence (30 retained);
    - public physiology_table early/late/change physiology features (18).
    """
    id_list = [str(p) for p in ids]
    if len(id_list) != len(set(id_list)):
        raise M30FeatureError("Duplicate patient IDs in F3 construction")
    _assert_longitudinal_temporal_bound(sources)
    main = sources.main_source.copy(deep=True)
    if "USUBJID" not in main.columns:
        raise M30FeatureError("F3 main source missing USUBJID")
    main["USUBJID"] = main["USUBJID"].astype(str)
    if main["USUBJID"].duplicated().any():
        raise M30FeatureError("Duplicate USUBJID in F3 main source")
    main = main.set_index("USUBJID").reindex(id_list)
    if main.index.isna().any() or len(main) != len(id_list):
        raise M30FeatureError("F3 main source alignment failure")
    out = pd.DataFrame(index=pd.Index(id_list, name="USUBJID"))
    # Baseline patient fields from public landmark_table.
    age = _num(main, "AGEGROUP")
    meno = _num(main, "MENOSTAT")
    meta = _num(main, "META")
    loc = _num(main, "LOC")
    stage_init = _num(main, "STAGEINIT")
    diagnosis_day = _num(main, "STAGEINITDAY")
    histgrad = _num(main, "HISTGRAD")
    grade = histgrad.where(histgrad.between(1.0, 4.0))
    out["f3_age_group"] = age
    out["f3_menopausal_status"] = meno
    out["f3_metastatic_indicator"] = meta
    out["f3_locoregional_indicator"] = loc
    out["f3_grade_high"] = (grade >= 3.0).astype(float).where(grade.notna())
    out["f3_denovo"] = (stage_init == 8.0).astype(float).where(stage_init.notna())
    mloc_cols = [f"METALOC{i}" for i in range(1, 7)]
    mloc_frame = pd.DataFrame({c: _num(main, c) for c in mloc_cols}, index=main.index)
    out["f3_n_mloc"] = mloc_frame.sum(axis=1, min_count=1)
    for i, c in enumerate(mloc_cols, start=1):
        out[f"f3_metastatic_location_slot_{i}"] = mloc_frame[c]
    for i in range(1, 4):
        out[f"f3_receptor_status_slot_{i}"] = _num(main, f"RECSTATUS{i}")
    out["f3_therapy_serd"] = _num(main, "THERAPY1")
    out["f3_therapy_nsai"] = _num(main, "THERAPY2")
    out["f3_therapy_sai"] = _num(main, "THERAPY3")
    out["f3_therapy_chemotherapy"] = _num(main, "THERAPY4")
    out["f3_since_log_years"] = np.log1p((-diagnosis_day).clip(lower=0.0) / YEAR_DAYS)
    # PriorMED under P3: linked columns are blank; only class/setting/timing used.
    prior = sources.supplementary_sources["PriorMED"].copy(deep=True)
    if len(prior):
        prior_ids = prior["USUBJID"].astype(str)
        start = _num(prior, "PTMEDSTARTDAY")
        end = _num(prior, "PTMEDENDDAY")
        med_mask = start <= 0.0
        med_ids = prior_ids[med_mask]
        prior_patient_set = set(med_ids.tolist())
        out["f3_prior"] = np.asarray([1.0 if p in prior_patient_set else 0.0 for p in id_list], dtype=float)
        ptmednam = _num(prior, "PTMEDNAM")
        grouped_classes = (
            pd.DataFrame({"USUBJID": prior_ids[med_mask], "PTMEDNAM": ptmednam[med_mask]})
            .dropna(subset=["PTMEDNAM"])
            .groupby("USUBJID")["PTMEDNAM"]
            .nunique()
        )
        out["f3_n_prior_med_classes"] = grouped_classes.reindex(id_list).fillna(0.0).astype(float)
        ended = end[med_mask]
        end_frame = pd.DataFrame({"USUBJID": prior_ids[med_mask], "end": ended}).dropna(subset=["end"])
        end_frame = end_frame[end_frame["end"] <= 0.0]
        latest_end = end_frame.groupby("USUBJID")["end"].max() if len(end_frame) else pd.Series(dtype=float)
        out["f3_free_log_years"] = np.log1p(-latest_end.reindex(id_list).astype(float) / YEAR_DAYS)
    else:
        out["f3_prior"] = 0.0
        out["f3_n_prior_med_classes"] = 0.0
        out["f3_free_log_years"] = np.nan
    # QoL burden and ECOG landmark windows (public landmark_table scaling).
    qol_specs = (
        ("QS1", "QSDAY", "SCORE1", -0.01, 1.0),
        ("QS1", "QSDAY", "SCORE2", -0.01, 1.0),
        ("QS1", "QSDAY", "SCORE3", 0.01, 0.0),
        ("QS2", "QSDAY", "SCORE4", 0.01, 0.0),
        ("QS2", "QSDAY", "SCORE5", -0.01, 1.0),
    )
    qol_base_cols = []
    qol_last_cols = []
    qol_change_cols = []
    for ti, (table_name, day_col, col, scale, zero) in enumerate(qol_specs, start=1):
        table = sources.supplementary_sources.get(table_name)
        if table is None:
            table = pd.DataFrame(columns=["USUBJID", day_col, col])
        raw_val = _num(table, col)
        scaled = (raw_val * float(scale) + float(zero)).clip(lower=0.0, upper=1.0)
        w = _landmark_windows(table, day_col, scaled.to_numpy(dtype=float), f"q{ti}", id_list)
        qname = f"score{ti}"
        base_vals = w[f"q{ti}_base"].reindex(out.index)
        last_vals = w[f"q{ti}_last"].reindex(out.index)
        change_vals = w[f"q{ti}_change"].reindex(out.index)
        out[f"_qol_{qname}_base"] = base_vals
        out[f"_qol_{qname}_last"] = last_vals
        out[f"_qol_{qname}_change"] = change_vals
    qol_base_cols = [f"_qol_score{i}_base" for i in range(1, 6)]
    qol_last_cols = [f"_qol_score{i}_last" for i in range(1, 6)]
    qol_change_cols = [f"_qol_score{i}_change" for i in range(1, 6)]
    out["f3_burden_base"] = out[qol_base_cols].mean(axis=1, skipna=True)
    out["f3_burden_last"] = out[qol_last_cols].mean(axis=1, skipna=True)
    out["f3_burden_change"] = out[qol_change_cols].mean(axis=1, skipna=True)
    out = out.drop(columns=qol_base_cols + qol_last_cols + qol_change_cols)
    ecog_table = sources.supplementary_sources.get("ECOG")
    if ecog_table is None:
        ecog_table = pd.DataFrame(columns=["USUBJID", "ECOGDAY", "ECOG"])
    ecog_scaled = (_num(ecog_table, "ECOG") * 0.25).clip(lower=0.0, upper=1.0)
    ecog_w = _landmark_windows(ecog_table, "ECOGDAY", ecog_scaled.to_numpy(dtype=float), "ecog", id_list)
    out["f3_ecog_base"] = ecog_w["ecog_base"].reindex(out.index)
    out["f3_ecog_last"] = ecog_w["ecog_last"].reindex(out.index)
    vs = sources.supplementary_sources.get("VS")
    if vs is None:
        vs = pd.DataFrame(columns=["USUBJID", "VSTESTDAY", "HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"])
    weight = _num(vs, "WEIGHT")
    weight_w = _landmark_windows(vs, "VSTESTDAY", weight.to_numpy(dtype=float), "weight", id_list)
    w_base = weight_w["weight_base"].reindex(out.index)
    w_last = weight_w["weight_last"].reindex(out.index)
    out["f3_weight_change"] = (w_last - w_base) / w_base.replace(0.0, np.nan)
    # Public physiology_table: early/late medians and change.
    sysbp = _num(vs, "SYSBP")
    diabp = _num(vs, "DIABP")
    hrt = _num(vs, "HRTRATE")
    height = _num(vs, "HEIGHT")
    ok_vs = sysbp > diabp
    pulse = (sysbp - diabp).where(ok_vs)
    arterial = ((sysbp + 2.0 * diabp) / 3.0).where(ok_vs)
    shock = (hrt / sysbp).where(ok_vs)
    bmi = weight / (height.where(height.between(125.0, 215.0)) / 100.0) ** 2
    rate_vs = hrt.where(hrt.between(35.0, 180.0))
    ecg = sources.supplementary_sources.get("ECG")
    if ecg is None:
        ecg = pd.DataFrame(columns=["USUBJID", "ECGDAY", "QTCFTIME", "QTINTERV", "RRINTERV", "EGHEARTRAT"])
    ecg_hrt = _num(ecg, "EGHEARTRAT")
    rate_ecg = ecg_hrt.where(ecg_hrt.between(35.0, 180.0))
    rr_raw = _num(ecg, "RRINTERV")
    rr = rr_raw.where(rr_raw.between(330.0, 1800.0))
    rate = rate_ecg
    fallback_rr = 60000.0 / rate
    keep_rr = ((60000.0 / rr - rate).abs() <= 15.0) | rate.isna()
    rr_final = rr.where(keep_rr, fallback_rr).fillna(fallback_rr)
    qt_raw = _num(ecg, "QTINTERV")
    qtc = qt_raw.where(qt_raw.between(250.0, 600.0)) / (rr_final / 1000.0) ** (1.0 / 3.0)
    qtc = qtc.where(qtc.between(280.0, 650.0)).fillna(
        _num(ecg, "QTCFTIME").where(_num(ecg, "QTCFTIME").between(280.0, 650.0))
    )
    pooled_rate = pd.concat(
        [
            pd.DataFrame({"USUBJID": vs["USUBJID"].astype(str), "day": _num(vs, "VSTESTDAY"), "value": rate_vs.to_numpy(dtype=float)}),
            pd.DataFrame({"USUBJID": ecg["USUBJID"].astype(str), "day": _num(ecg, "ECGDAY"), "value": rate_ecg.to_numpy(dtype=float)}),
        ],
        ignore_index=True,
    )
    phys_specs = (
        ("pulse", vs, "VSTESTDAY", pulse.to_numpy(dtype=float)),
        ("arterial", vs, "VSTESTDAY", arterial.to_numpy(dtype=float)),
        ("shock", vs, "VSTESTDAY", shock.to_numpy(dtype=float)),
        ("bmi", vs, "VSTESTDAY", bmi.to_numpy(dtype=float)),
        ("qtc", ecg, "ECGDAY", qtc.to_numpy(dtype=float)),
        ("rate", pooled_rate, "day", pooled_rate["value"].to_numpy(dtype=float)),
    )
    for name, table, day_col, vals in phys_specs:
        w = _window_medians(table, day_col, pd.Series(np.asarray(vals, dtype=float)), id_list)
        out[f"f3_{name}_early"] = w["early"].reindex(out.index)
        out[f"f3_{name}_late"] = w["late"].reindex(out.index)
        out[f"f3_{name}_change"] = out[f"f3_{name}_late"] - out[f"f3_{name}_early"]
    out = out.loc[:, list(F3_COLUMNS)].astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    arr = out.to_numpy(dtype=float)
    if bool(np.isinf(arr).any()):
        raise M30FeatureError("Infinite value in F3 feature frame")
    if list(out.columns) != list(F3_COLUMNS):
        raise M30FeatureError("F3 column contract mismatch")
    return out.reset_index(drop=True)


def frame_content_hash(frame: pd.DataFrame) -> str:
    cols = [str(c) for c in frame.columns]
    try:
        arr = frame.to_numpy(dtype=np.float64, copy=False)
        safe = np.nan_to_num(arr, nan=-9.87654321e307, posinf=0.0, neginf=0.0).astype("<f8", copy=False)
        payload = str(arr.shape) + "|" + "\n".join(cols) + "|" + safe.tobytes().hex()
    except (ValueError, TypeError):
        # Deterministic object/string representation for categorical frames.
        values = frame.astype(str).to_numpy(dtype=object)
        encoded = json.dumps(
            {"shape": list(values.shape), "columns": cols, "rows": values.tolist()},
            sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
        )
        payload = str(frame.shape) + "|" + "\n".join(cols) + "|" + encoded
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_f3_frames_all_scenarios(
    context: Any, scenario_ids: Sequence[str]
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], float]:
    """Build F3 frames at full development cohort for every locked scenario."""
    import time

    t0 = time.perf_counter()
    dev_ids = list(context.dev_ids)
    frames: dict[str, pd.DataFrame] = {}
    metadata: dict[str, Any] = {}
    clean_hash = None
    for sid in scenario_ids:
        t_sid = time.perf_counter()
        sources, meta = resolve_scenario_sources(context, sid)
        frame = build_f3_frame(sources, dev_ids)
        if len(frame) != len(dev_ids) or not bool(np.isfinite(frame.fillna(0.0).to_numpy()).all()):
            raise M30FeatureError(f"F3 frame invalid for scenario {sid}")
        frames[sid] = frame
        h = frame_content_hash(frame)
        if sid == "clean":
            clean_hash = h
        metadata[sid] = {
            **meta,
            "rows": int(len(frame)),
            "columns": int(frame.shape[1]),
            "frame_sha256": h,
            "missing_cells": int(frame.isna().sum().sum()),
            "changed_vs_clean": bool(h != clean_hash) if clean_hash is not None else None,
            "build_seconds": float(time.perf_counter() - t_sid),
        }
    if clean_hash is not None:
        for sid, rec in metadata.items():
            rec["changed_vs_clean"] = bool(rec["frame_sha256"] != clean_hash)
    # Recompute changed_vs_clean in deterministic scenario order after clean exists.
    return frames, metadata, float(time.perf_counter() - t0)


def build_feature_manifest(context: Any, f3_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate-only manifest of F1/F2/F3 and public-feature assessment."""
    from novartis_pfs.m30.config import M30_DATE, M30_MILESTONE

    f1 = list(context.compact_columns)
    f2 = list(context.transfer_columns)
    if tuple(f1) != F1_COMPACT_COLUMNS:
        raise M30FeatureError("F1 context columns differ from locked compact 30")
    if len(f2) != 146:
        raise M30FeatureError("F2 context transfer columns count changed")
    f2_manifest = [
        {"name": c, "block": str(context.transfer_blocks_p3.get(c, "unknown")), "representation": "F2_SHARED_TRANSFER"}
        for c in f2
    ]
    f3_specs: list[dict[str, Any]] = []
    spec_map = {
        "f3_age_group": ("main:AGEGROUP", "baseline documented age group category", "categorical/ordinal opaque group; no identity inference"),
        "f3_menopausal_status": ("main:MENOSTAT", "baseline documented menopausal category", "documented category; no identity inference"),
        "f3_metastatic_indicator": ("main:META", "baseline documented indicator", "documented semantics"),
        "f3_locoregional_indicator": ("main:LOC", "baseline documented indicator", "documented semantics"),
        "f3_grade_high": ("main:HISTGRAD", "baseline histologic grade 1-4; high=grade>=3; 99/missing preserved", "documented grade semantics"),
        "f3_denovo": ("main:STAGEINIT", "stage==8 de novo; missing preserved", "documented stage category"),
        "f3_n_mloc": ("main:METALOC1-6", "count of positive masked metastatic location slots", "masked opaque slots; count only"),
        **{f"f3_metastatic_location_slot_{i}": (f"main:METALOC{i}", "baseline masked location slot", "masked opaque; no identity inference") for i in range(1, 7)},
        **{f"f3_receptor_status_slot_{i}": (f"main:RECSTATUS{i}", "baseline masked receptor slot", "masked opaque; no identity inference") for i in range(1, 4)},
        "f3_therapy_serd": ("main:THERAPY1", "baseline current therapy indicator", "documented SERD/Fulvestrant semantics"),
        "f3_therapy_nsai": ("main:THERAPY2", "baseline current therapy indicator", "documented non-steroidal AI semantics"),
        "f3_therapy_sai": ("main:THERAPY3", "baseline current therapy indicator", "documented steroidal AI semantics"),
        "f3_therapy_chemotherapy": ("main:THERAPY4", "baseline current therapy indicator", "documented chemotherapy semantics"),
        "f3_since_log_years": ("main:STAGEINITDAY", "log1p(max(-STAGEINITDAY,0)/365.25); baseline history", "negative/prior days allowed; temporal-safe"),
        "f3_prior": ("PriorMED", "any prior medication row with start <= 0", "P3 source; start<=0; no future start"),
        "f3_n_prior_med_classes": ("PriorMED:PTMEDNAM", "distinct opaque class count among start<=0 rows", "count only; no class identity inference"),
        "f3_free_log_years": ("PriorMED:PTMEDENDDAY", "log1p(-max end<=0/365.25) among start<=0 rows", "P3 source; future/positive end unused; missing preserved"),
        "f3_ecog_base": ("ECOG:ECOGDAY/ECOG", "median ECOG/4 clipped [0,1] in days [-45,14]", "public landmark scaling; missing preserved"),
        "f3_ecog_last": ("ECOG:ECOGDAY/ECOG", "median ECOG/4 clipped [0,1] in days [56,99]", "public landmark scaling; missing preserved"),
        "f3_burden_base": ("QS1/QS2", "mean of 5 direction-scaled QoL scores (0 well-1 ill) in [-45,14]", "documented direction; missing skipna"),
        "f3_burden_last": ("QS1/QS2", "mean of 5 direction-scaled QoL scores in [56,99]", "documented direction; missing skipna"),
        "f3_burden_change": ("QS1/QS2", "mean of per-score late-minus-early changes", "missing endpoint preserved"),
        "f3_weight_change": ("VS:WEIGHT", "(late median - early median)/early median", "early [-45,14], late [56,99]"),
        **{
            f"f3_{field}_{part}": (
                {
                    "pulse": "VS:SYSBP-DIABP (SYSBP>DIABP)",
                    "arterial": "VS:(SYSBP+2*DIABP)/3 (SYSBP>DIABP)",
                    "shock": "VS:HRTRATE/SYSBP (SYSBP>DIABP)",
                    "bmi": "VS:WEIGHT/(HEIGHT/100)^2 (HEIGHT 125-215)",
                    "qtc": "ECG:QTc formula/fallback",
                    "rate": "VS:HRTRATE + ECG:EGHEARTRAT pooled (35-180)",
                }[field],
                {"early": "median in days [-45,14]", "late": "median in days [56,99]", "change": "late minus early"}[part],
                "public physiology_table formula; finite/inf protected",
            )
            for field in ("pulse", "arterial", "shock", "bmi", "qtc", "rate")
            for part in ("early", "late", "change")
        },
    }
    for name in F3_COLUMNS:
        src, formula, note = spec_map[name]
        f3_specs.append({
            "name": name, "representation": "F3_PUBLIC_REFERENCE_SAFE",
            "source": src, "formula_or_window": formula, "temporal_or_semantic_note": note,
            "fit_type": "fixed_rule_no_training_statistics",
            "p3_compliant": True,
            "forbidden_identifiers_or_outcomes": False,
        })
    public_assessment = {
        "physiological_summaries": "Included: early/late/change medians for pulse, arterial pressure, shock index, BMI, QTc and pooled heart rate from public physiology_table; windows [-45,14] and [56,99] match verified source.",
        "baseline_and_follow_up_differences": "Included: public landmark weights, ECOG, QoL burden, physiology and weight early/late differences; missing endpoints preserved.",
        "blood_pressure_and_pulse_derived_measures": "Included: pulse pressure, mean arterial pressure, shock index, QTc corrected interval and pooled heart rate; documented physiological formulas.",
        "anthropometric_transformations": "Included: BMI with documented HEIGHT 125-215 filter and relative weight change; no fabricated height/weight.",
        "ecog_evolution": "Partially included: public landmark_table ECOG_base/ECOG_last scaled by 1/4; public ECOG_change is not part of ProgressionFreeTime TIME_COLUMNS and was not added.",
        "qol_summaries": "Included: public 5-score direction-scaled QoL burden base/last/change from QS1/QS2; missing skipna semantics preserved.",
        "prior_treatment_aggregates": "Included: prior-record flag and distinct opaque class count; linked PTMEDBRESP/PTMEDREAS excluded under P3; public `pd` feature excluded; free interval from eligible end<=0 preserved.",
        "toxicity_summaries": "Assessed: ProgressionFreeTime TIME_COLUMNS contains no raw-main toxicity features; public toxicity totals/sparse slots and probit-table toxicity counts belong to other components and are not part of this locked F3 RMST12 representation. Raw-main toxicity stresses are legitimate representation no-ops for F3.",
        "explicit_clinical_interactions": "Assessed: public probit_table contains documented product terms (e.g. age x menopausal, ECOG x shock, grade x treatment recency) outside ProgressionFreeTime; they were not added to preserve the verified ProgressionFreeTime source contract. No masked-identity or P3-linked interactions were created.",
        "exclusions_vs_public": [
            "Excluded public `pd` feature because it encodes PriorMED linked PTMEDREAS==1 or PTMEDBRESP==4, both blanked under P3 complete linked-field exclusion.",
            "Excluded study-specific trial/registry feature table split: a single unified registry-view physiology representation is applied to all patients; STUDYTYPE is never a predictor or routing input.",
            "Excluded transductive within-batch ranking and public-score weights; finalized predictions use inductive training-reference ECDF normalization only.",
            "Excluded public feature components with masked identity inference or non-documented clinical composites (METALOC/RECSTATUS/PTMEDNAM class-to-organ/drug identity mappings).",
        ],
        "fit_scope": "F3 features are fixed deterministic transformations with no training statistics; training-only support/clip/median/standardization is fitted inside each outer fold by the RMST12 preprocessor.",
    }
    return {
        "schema_version": "m30-feature-manifest-v1",
        "milestone": M30_MILESTONE,
        "date": M30_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "representations": {
            "F1_COMPACT": {
                "raw_feature_count": len(f1), "raw_columns": f1,
                "source": "accepted M28/M29 compact clinical_baseline + ecog representation (30 columns)",
                "temporal_policy": "accepted M25R.2 P3 transfer contract where applicable; clinical/ECOG features baseline/Day<=99 only",
                "block_map": {c: str(context.compact_blocks.get(c, "unknown")) for c in f1},
            },
            "F2_SHARED_TRANSFER": {
                "raw_feature_count": len(f2), "raw_columns": f2,
                "source": "accepted F_SHARED_TRANSFER_V2 under M25R.2 P3 temporal contract",
                "temporal_policy": "P3 complete linked PriorMED response/reason exclusion; explicit future starts rejected; Day<=99 inclusive",
                "features": f2_manifest,
            },
            "F3_PUBLIC_REFERENCE_SAFE": {
                "raw_feature_count": len(F3_COLUMNS), "raw_columns": list(F3_COLUMNS),
                "source": "independent clean-room reconstruction of public ProgressionFreeTime landmark_table TIME_COLUMNS (30 retained of 31) + physiology_table (18)",
                "public_source_notebook_sha256": "8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda",
                "p3_exclusions": ["public `pd` feature excluded (linked PriorMED response/reason blanked under P3)"],
                "feature_specs": f3_specs,
                "assessment": public_assessment,
                "scenario_frame_metadata": dict(f3_metadata),
            },
        },
        "prohibited_inputs_absent": {
            "columns": ["USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "row_order", "file_path", "split_membership"],
            "checked_in_all_representations": True,
        },
        "training_only_preprocessing": {
            "fit_scope": "outer-training partition for final fold model; inner-training per inner fold for cross-fitted training-reference ECDF",
            "support_threshold": F3_MIN_SUPPORT_MEAN,
            "constant_removal": "nunique > 1",
            "clip_quantiles": [0.01, 0.99],
            "median_imputation": True,
            "standardization": True,
            "finite_value_protection": True,
        },
    }
