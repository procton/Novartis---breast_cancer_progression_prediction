"""M24B outcome-independent transformations, domains and scenario feature frames.

All transforms use only authorized pre-landmark development observations. They
never invent measurements, move observation days, alter outcomes, or use
validation/test outcomes. Training views TR01-TR03 are used only inside H7;
held-out shift scenarios HO01-HO08 are evaluation-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import LONGITUDINAL_COLUMNS
from novartis_pfs.features.m5_factory import (
    M5FeatureSources,
    build_m5_feature_dataset,
    load_m5_feature_sources,
)
from novartis_pfs.m23_1a.temporal import (
    TemporalPolicyError,
    _classify_prior_table,
    apply_policy_sources,
    validate_prior_future_start,
)
from novartis_pfs.modeling.m7_augmentation import empty_supplementary_tables
from novartis_pfs.modeling.m8c_clinical import build_clinical_pseudo_domains
from novartis_pfs.m22.config import REQUIRED_RAW_COLUMNS as M22_TOX_REQUIRED_COLS
from novartis_pfs.m22.config import VIEW_COLUMNS as M22_VIEW_COLUMNS, VIEW_NAMES as M22_VIEW_NAMES

from .config import (
    ALL_DECLARED_DOMAINS,
    HELDOUT_DOMAINS,
    HELDOUT_SHIFT_SCENARIOS,
    M8C_ADEQUACY_RULE,
    M8C_CONFIG_SHA256,
    TRAINING_DOMAINS,
    TRAINING_DOMAIN_ELIGIBILITY,
    TRAINING_VIEWS,
    sha256_file,
)


class M24BTransformError(RuntimeError):
    """Invalid M24B transformation, domain definition or integrity violation."""


LONGITUDINAL_TABLES = tuple(LONGITUDINAL_COLUMNS.keys())


def copy_sources(
    sources: M5FeatureSources,
    *,
    supplementary: Mapping[str, pd.DataFrame] | None = None,
    legacy: Mapping[str, pd.DataFrame] | None = None,
) -> M5FeatureSources:
    return M5FeatureSources(
        main_source=sources.main_source.copy(deep=True),
        supplementary_sources={
            k: v.copy(deep=True) for k, v in (supplementary or sources.supplementary_sources).items()
        },
        targets=sources.targets,
        alignment=sources.alignment,
        metadata=sources.metadata,
        m4_legacy_supplementary_sources={
            k: v.copy(deep=True) for k, v in (legacy or sources.m4_legacy_supplementary_sources).items()
        },
    )


def _days(frame: pd.DataFrame, day_col: str) -> np.ndarray:
    if len(frame) == 0:
        return np.zeros(0, dtype=float)
    text = frame[day_col].astype(str).str.strip()
    vals = pd.to_numeric(text, errors="coerce")
    if bool(text.eq("").any()) or bool(vals.isna().any()) or not bool(np.isfinite(vals.to_numpy(dtype=float)).all()):
        raise M24BTransformError(f"{day_col} contains blank/non-numeric/non-finite day values")
    arr = vals.to_numpy(dtype=float)
    if bool((arr > 99.0).any()):
        raise M24BTransformError(f"{day_col} contains day >99 values")
    return arr


def _keep_mask(frame: pd.DataFrame, day_col: str, mode: str, *, anchor: float = 56.0) -> np.ndarray:
    if len(frame) == 0:
        return np.zeros(0, dtype=bool)
    days = _days(frame, day_col)
    if mode == "baseline_and_latest":
        keep = days <= 0.0
        pids = frame["USUBJID"].astype(str).to_numpy()
        for pid in pd.unique(pids):
            pm = pids == pid
            follow = days[pm & (days > 0.0)]
            if len(follow):
                latest = float(np.max(follow))
                keep |= pm & np.isclose(days, latest, rtol=0.0, atol=1e-12)
        return keep
    if mode == "through_day56":
        return days <= 56.0
    if mode == "baseline_or_day57_99":
        return (days <= 0.0) | ((days >= 57.0) & (days <= 99.0))
    if mode == "baseline_only":
        return days <= 0.0
    if mode == "baseline_one_followup_anchor":
        keep = days <= 0.0
        pids = frame["USUBJID"].astype(str).to_numpy()
        for pid in pd.unique(pids):
            pm = pids == pid
            cand = sorted({float(d) for d in days[pm] if 1.0 <= float(d) <= 99.0})
            if cand:
                chosen = min(cand, key=lambda d: (abs(d - float(anchor)), d))
                keep |= pm & np.isclose(days, chosen, rtol=0.0, atol=1e-12)
        return keep
    if mode == "baseline_only_ecog_followup_removed":
        return days <= 0.0
    raise M24BTransformError(f"Unknown longitudinal selection mode: {mode}")


def apply_longitudinal_selection(
    sources: M5FeatureSources,
    mode: str,
    *,
    tables: Sequence[str] = LONGITUDINAL_TABLES,
    anchor: float = 56.0,
) -> tuple[M5FeatureSources, dict[str, Any]]:
    supp = {k: v.copy(deep=True) for k, v in sources.supplementary_sources.items()}
    legacy = {k: v.copy(deep=True) for k, v in sources.m4_legacy_supplementary_sources.items()}
    stats: dict[str, Any] = {}
    for table in tables:
        if table not in supp:
            raise M24BTransformError(f"Missing longitudinal table: {table}")
        day_col = LONGITUDINAL_COLUMNS[table][1]
        frame = supp[table]
        mask = _keep_mask(frame, day_col, mode, anchor=anchor)
        new_frame = frame.loc[mask].reset_index(drop=True).copy(deep=True)
        supp[table] = new_frame
        if table in legacy:
            leg = legacy[table]
            if len(leg) == len(frame):
                legacy[table] = leg.loc[mask].reset_index(drop=True).copy(deep=True)
            else:
                raise M24BTransformError(f"Legacy table row count mismatch: {table}")
        stats[table] = {
            "mode": mode,
            "columns_day": day_col,
            "rows_before": int(len(frame)),
            "rows_after": int(len(new_frame)),
            "patients_before": int(frame["USUBJID"].astype(str).nunique()) if len(frame) else 0,
            "patients_after": int(new_frame["USUBJID"].astype(str).nunique()) if len(new_frame) else 0,
            "selected_existing_rows_only": True,
            "rows_preserved_on_selected_days": True,
        }
    return copy_sources(sources, supplementary=supp, legacy=legacy), {
        "mode": mode,
        "tables": stats,
        "outcomes_unchanged": True,
        "main_source_unchanged": True,
        "no_measurement_invented_or_shifted": True,
    }


def build_training_view_sources(sources: M5FeatureSources) -> dict[str, dict[str, Any]]:
    """Construct TR01-TR03 training views (used only for H7 penalty)."""
    validate_prior_future_start(sources)
    out: dict[str, dict[str, Any]] = {}
    # TR01: baseline + latest eligible follow-up per longitudinal table.
    tr01, meta01 = apply_longitudinal_selection(sources, "baseline_and_latest")
    out[TRAINING_VIEWS[0]] = {"sources": tr01, "metadata": meta01, "description": "baseline + latest follow-up per longitudinal table"}
    # TR02: remove prior-med response/reason only; class/timing preserved.
    tr02, meta02 = apply_policy_sources(sources, "C_response_reason_exclusion")
    out[TRAINING_VIEWS[1]] = {"sources": tr02, "metadata": {**meta02, "description": "prior medication response/reason blanked; class/timing preserved"}, "description": "prior medication response/reason removed"}
    # TR03: remove ECG and QoL measurements.
    tr03 = empty_supplementary_tables(sources, ["ECG", "QS1", "QS2"], context="m24b_tr03")
    out[TRAINING_VIEWS[2]] = {
        "sources": tr03,
        "metadata": {"dropped_tables": ["ECG", "QS1", "QS2"], "outcomes_unchanged": True, "main_source_unchanged": True},
        "description": "ECG and QoL measurements removed",
    }
    return out


def build_heldout_scenario_sources(
    sources: M5FeatureSources,
    raw_main_clean: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Construct HO01-HO08 held-out validation-only scenario sources and raw mains."""
    validate_prior_future_start(sources)
    out: dict[str, dict[str, Any]] = {}

    # HO01: M23.1a conservative timing exclusion (unknown start or indeterminate).
    ho01, meta01 = apply_policy_sources(sources, "B_unknown_start_exclusion")
    out[HELDOUT_SHIFT_SCENARIOS[0]] = {
        "sources": ho01, "raw_main": raw_main_clean.copy(deep=True),
        "metadata": {**meta01, "description": "M23.1a conservative prior-timing exclusion (unknown start/indeterminate)"},
    }
    # HO02: combined conservative timing + response/reason.
    ho02, meta02 = apply_policy_sources(sources, "D_combined_conservative")
    out[HELDOUT_SHIFT_SCENARIOS[1]] = {
        "sources": ho02, "raw_main": raw_main_clean.copy(deep=True),
        "metadata": {**meta02, "description": "M23.1a combined conservative timing and response/reason policy"},
    }
    # HO03: early-observation concentration through Day 56.
    ho03, meta03 = apply_longitudinal_selection(sources, "through_day56")
    out[HELDOUT_SHIFT_SCENARIOS[2]] = {
        "sources": ho03, "raw_main": raw_main_clean.copy(deep=True),
        "metadata": {**meta03, "description": "longitudinal observations retained through Day 56 only"},
    }
    # HO04: baseline + Days 57-99.
    ho04, meta04 = apply_longitudinal_selection(sources, "baseline_or_day57_99")
    out[HELDOUT_SHIFT_SCENARIOS[3]] = {
        "sources": ho04, "raw_main": raw_main_clean.copy(deep=True),
        "metadata": {**meta04, "description": "baseline and follow-up Days 57-99 only"},
    }
    # HO05: remove ECG, QoL and prior response/reason.
    ho05_tr02, _ = apply_policy_sources(sources, "C_response_reason_exclusion")
    ho05 = empty_supplementary_tables(ho05_tr02, ["ECG", "QS1", "QS2"], context="m24b_ho05")
    out[HELDOUT_SHIFT_SCENARIOS[4]] = {
        "sources": ho05, "raw_main": raw_main_clean.copy(deep=True),
        "metadata": {
            "description": "ECG, QoL and prior response/reason detail removed",
            "dropped_tables": ["ECG", "QS1", "QS2"],
            "prior_response_reason_blanked": True,
            "outcomes_unchanged": True,
        },
    }
    # HO06: baseline + at most one follow-up per longitudinal table closest to Day 56;
    # remove PriorRAD and PriorSUR.
    ho06_part, meta06 = apply_longitudinal_selection(sources, "baseline_one_followup_anchor", anchor=56.0)
    ho06 = empty_supplementary_tables(ho06_part, ["PriorRAD", "PriorSUR"], context="m24b_ho06")
    out[HELDOUT_SHIFT_SCENARIOS[5]] = {
        "sources": ho06, "raw_main": raw_main_clean.copy(deep=True),
        "metadata": {
            **meta06,
            "dropped_prior_tables": ["PriorRAD", "PriorSUR"],
            "description": "baseline plus at most one follow-up closest to Day 56; prior radiotherapy and surgery removed",
            "outcomes_unchanged": True,
        },
    }
    # HO07: complete toxicity block removed (accepted M22/M23 missing-block semantics)
    # and longitudinal availability reduced to baseline only.
    ho07, meta07 = apply_longitudinal_selection(sources, "baseline_only")
    raw_ho07 = raw_main_clean.copy(deep=True)
    tox_blank_cols = ["CTCCOUNT", "SAECOUNT", "AEACNRIB"]
    for g in M22_VIEW_NAMES:
        tox_blank_cols.extend(M22_VIEW_COLUMNS[g])
    missing_cols = [c for c in tox_blank_cols if c not in raw_ho07.columns]
    if missing_cols:
        raise M24BTransformError(f"HO07 raw main missing toxicity columns: {missing_cols[:8]}")
    for c in tox_blank_cols:
        raw_ho07[c] = ""
    out[HELDOUT_SHIFT_SCENARIOS[6]] = {
        "sources": ho07, "raw_main": raw_ho07,
        "metadata": {
            **meta07,
            "toxicity_blanked_columns": tox_blank_cols,
            "description": "complete toxicity block blanked; longitudinal availability baseline only",
            "outcomes_unchanged": True,
            "no_fabricated_values": True,
        },
    }
    # HO08: HO01 prior-timing exclusion + complete ECG absence + follow-up ECOG absence.
    ho08_src, _ = apply_policy_sources(sources, "B_unknown_start_exclusion")
    ho08_src = empty_supplementary_tables(ho08_src, ["ECG"], context="m24b_ho08_ecg")
    supp = {k: v.copy(deep=True) for k, v in ho08_src.supplementary_sources.items()}
    legacy = {k: v.copy(deep=True) for k, v in ho08_src.m4_legacy_supplementary_sources.items()}
    for state, table in (("supp", "ECOG"),):
        frame = supp["ECOG"]
        mask = _keep_mask(frame, "ECOGDAY", "baseline_only")
        supp["ECOG"] = frame.loc[mask].reset_index(drop=True).copy(deep=True)
        if "ECOG" in legacy:
            if len(legacy["ECOG"]) != len(frame):
                raise M24BTransformError("HO08 legacy ECOG row mismatch")
            legacy["ECOG"] = legacy["ECOG"].loc[mask].reset_index(drop=True).copy(deep=True)
    ho08 = copy_sources(ho08_src, supplementary=supp, legacy=legacy)
    out[HELDOUT_SHIFT_SCENARIOS[7]] = {
        "sources": ho08, "raw_main": raw_main_clean.copy(deep=True),
        "metadata": {
            "description": "HO01 prior-timing exclusion plus complete ECG absence and ECOG follow-up absence",
            "ecg_removed": True,
            "ecog_baseline_only": True,
            "prior_unknown_timing_excluded": True,
            "outcomes_unchanged": True,
        },
    }
    return out


def build_transfer_compact_frames(
    sources: M5FeatureSources,
    dev_ids: Sequence[str],
    expected_transfer_columns: Sequence[str],
    expected_compact_columns: Sequence[str],
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ds_t = build_m5_feature_dataset(sources, feature_space="F_SHARED_TRANSFER_V2", acquisition_restricted=True)
    tf = ds_t.X.reset_index(drop=True)
    if list(tf.columns) != list(expected_transfer_columns):
        raise M24BTransformError(f"Transfer columns mismatch for {label}")
    if tuple(str(v) for v in ds_t.alignment.patient_ids) != tuple(str(p) for p in dev_ids):
        raise M24BTransformError(f"Transfer alignment mismatch for {label}")
    ds_c = build_m5_feature_dataset(sources, blocks=["clinical_baseline", "ecog"], acquisition_restricted=True)
    cf = ds_c.X.reset_index(drop=True)
    if list(cf.columns) != list(expected_compact_columns):
        raise M24BTransformError(f"Compact columns mismatch for {label}")
    if tuple(str(v) for v in ds_c.alignment.patient_ids) != tuple(str(p) for p in dev_ids):
        raise M24BTransformError(f"Compact alignment mismatch for {label}")
    # Raw features may contain NaN by design (unavailable measurements); reject infinities only.
    if bool(np.isinf(tf.to_numpy(dtype=float)).any()) or bool(np.isinf(cf.to_numpy(dtype=float)).any()):
        raise M24BTransformError(f"Infinite feature values in transform frame {label}")
    return tf, cf


def build_all_transform_frames(
    *,
    dev_sources: M5FeatureSources,
    raw_main_clean: pd.DataFrame,
    dev_ids: Sequence[str],
    expected_transfer_columns: Sequence[str],
    expected_compact_columns: Sequence[str],
) -> dict[str, Any]:
    """Build TR/HO source objects and aligned transfer/compact raw frames."""
    views = build_training_view_sources(dev_sources)
    heldout = build_heldout_scenario_sources(dev_sources, raw_main_clean)
    frames: dict[str, dict[str, Any]] = {}
    for name, item in list(views.items()) + list(heldout.items()):
        tf, cf = build_transfer_compact_frames(
            item["sources"], dev_ids, expected_transfer_columns, expected_compact_columns, name
        )
        rec = {
            "sources": item["sources"],
            "transfer_raw": tf,
            "compact_raw": cf,
            "metadata": item["metadata"],
        }
        if "raw_main" in item:
            rec["raw_main"] = item["raw_main"]
        frames[name] = rec
    return {"training_views": {k: frames[k] for k in TRAINING_VIEWS}, "heldout": {k: frames[k] for k in HELDOUT_SHIFT_SCENARIOS}}


def _numeric_or_nan(series: pd.Series) -> np.ndarray:
    txt = series.astype(str).str.strip()
    return pd.to_numeric(txt, errors="coerce").to_numpy(dtype=float)


def build_population_domain_masks(
    *,
    dev_sources: M5FeatureSources,
    dev_ids: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build D01-D06 masks and unknown-category masks outcome-independently."""
    ids = [str(p) for p in dev_ids]
    main = dev_sources.main_source.copy(deep=True)
    main["USUBJID"] = main["USUBJID"].astype(str)
    if set(ids) != set(main["USUBJID"]):
        raise M24BTransformError("Main source ID set mismatch for domain construction")
    main = main.set_index("USUBJID").loc[ids]
    # Raw baseline ECOG via accepted M5 feature factory.
    ecog_ds = build_m5_feature_dataset(dev_sources, blocks=["ecog"], acquisition_restricted=True)
    if tuple(str(v) for v in ecog_ds.alignment.patient_ids) != tuple(ids):
        raise M24BTransformError("ECOG feature alignment mismatch for D01")
    ecog_base = pd.to_numeric(ecog_ds.X["ecog_baseline"], errors="coerce").to_numpy(dtype=float)

    def _ecog0(a: np.ndarray) -> np.ndarray:
        return np.isfinite(a) & np.isclose(a, 0.0)
    def _ecog1(a: np.ndarray) -> np.ndarray:
        return np.isfinite(a) & np.isclose(a, 1.0)
    def _ecogge2(a: np.ndarray) -> np.ndarray:
        return np.isfinite(a) & (a >= 2.0)

    stage = _numeric_or_nan(main["STAGEINIT"])
    age = _numeric_or_nan(main["AGEGROUP"])
    slots = np.column_stack([_numeric_or_nan(main[f"METALOC{i}"]) for i in range(1, 7)])
    all_slots_valid = np.isfinite(slots).all(axis=1)
    slot_vals_ok = all_slots_valid & np.isin(slots, [0.0, 1.0]).all(axis=1)
    site_count = np.full(len(ids), np.nan, dtype=float)
    site_count[slot_vals_ok] = slots[slot_vals_ok].sum(axis=1)
    ctc = _numeric_or_nan(main["CTCCOUNT"])
    ctc_valid = np.isfinite(ctc) & (ctc >= 0.0)

    # Prior history categories using M23.1a timing classification.
    prior_any = np.zeros(len(ids), dtype=bool)
    prior_documented = np.zeros(len(ids), dtype=bool)
    prior_unknown_only = np.zeros(len(ids), dtype=bool)
    prior_has_row = np.zeros(len(ids), dtype=bool)
    prior_specs = {
        "PriorMED": ("PTMEDSTARTDAY", "PTMEDENDDAY"),
        "PriorRAD": ("RADIOSTARTDAY", "RADIOENDDAY"),
        "PriorSUR": ("SURGERYDAY", None),
    }
    id_pos = {p: i for i, p in enumerate(ids)}
    for table, (sc, ec) in prior_specs.items():
        df = dev_sources.supplementary_sources[table]
        cls = _classify_prior_table(df, sc, ec, table)
        pids = df["USUBJID"].astype(str).to_numpy()
        known = cls["known_eligible"] | cls["known_ongoing"] | cls["unknown_end"]
        unknown = cls["unknown_start"] | cls["temporally_indeterminate"]
        for pid, k, u in zip(pids, known, unknown):
            idx = id_pos.get(pid)
            if idx is None:
                continue
            prior_any[idx] = True
            prior_has_row[idx] = True
            if k:
                prior_documented[idx] = True
            if u:
                prior_unknown_only[idx] = True
    # Unknown timing category: has prior rows but no documented (start-known) row.
    prior_timing_unknown = prior_has_row & (~prior_documented)
    # Keep unknown-only variable semantics explicit.
    prior_unknown_documented = prior_unknown_only & (~prior_documented)

    masks: dict[str, np.ndarray] = {}
    masks["D01_ECOG_0"] = _ecog0(ecog_base)
    masks["D01_ECOG_1"] = _ecog1(ecog_base)
    masks["D01_ECOG_GE2"] = _ecogge2(ecog_base)
    masks["D02_STAGE_IV"] = np.isfinite(stage) & np.isclose(stage, 8.0)
    masks["D02_STAGE_BELOW_IV"] = np.isfinite(stage) & (stage >= 0.0) & (stage <= 7.0)
    masks["D03_AGE_UNDER_70"] = np.isin(age, [1.0, 2.0, 3.0])
    masks["D03_AGE_70_OR_OLDER"] = np.isin(age, [4.0, 5.0])
    masks["D04_SITE_COUNT_LOW_LE2"] = np.isfinite(site_count) & (site_count <= 2.0)
    masks["D04_SITE_COUNT_HIGH_GE3"] = np.isfinite(site_count) & (site_count >= 3.0)
    masks["D05_PRIOR_HISTORY_DOCUMENTED"] = prior_documented
    masks["D05_NO_PRIOR_HISTORY_RECORD"] = ~prior_has_row
    masks["D06_CTC_POSITIVE"] = ctc_valid & (ctc > 0.0)
    masks["D06_CTC_ZERO"] = ctc_valid & np.isclose(ctc, 0.0)
    unknowns = {
        "D01_ECOG_UNKNOWN": ~np.isfinite(ecog_base),
        "D02_STAGE_UNKNOWN": ~(np.isfinite(stage) & (((stage >= 0.0) & (stage <= 7.0)) | np.isclose(stage, 8.0))),
        "D03_AGE_UNKNOWN": ~np.isin(age, [1.0, 2.0, 3.0, 4.0, 5.0]),
        "D04_SITE_COUNT_UNKNOWN": ~np.isfinite(site_count),
        "D05_PRIOR_TIMING_UNKNOWN": prior_timing_unknown,
        "D06_CTC_MISSING": ~ctc_valid,
    }
    # Partition invariants within each axis (ignoring explicit unknown category):
    # D01 groups mutually exclusive but not exhaustive due unknown.
    for a, b in (
        ("D01_ECOG_0", "D01_ECOG_1"), ("D01_ECOG_0", "D01_ECOG_GE2"), ("D01_ECOG_1", "D01_ECOG_GE2"),
        ("D02_STAGE_IV", "D02_STAGE_BELOW_IV"), ("D03_AGE_UNDER_70", "D03_AGE_70_OR_OLDER"),
        ("D04_SITE_COUNT_LOW_LE2", "D04_SITE_COUNT_HIGH_GE3"),
        ("D05_PRIOR_HISTORY_DOCUMENTED", "D05_NO_PRIOR_HISTORY_RECORD"),
        ("D06_CTC_POSITIVE", "D06_CTC_ZERO"),
    ):
        if bool((masks[a] & masks[b]).any()):
            raise M24BTransformError(f"Domain groups overlap within axis: {a} / {b}")
    # Check union+unknown covers all patients for each axis.
    axis_cover = {
        "D01": masks["D01_ECOG_0"] | masks["D01_ECOG_1"] | masks["D01_ECOG_GE2"] | unknowns["D01_ECOG_UNKNOWN"],
        "D02": masks["D02_STAGE_IV"] | masks["D02_STAGE_BELOW_IV"] | unknowns["D02_STAGE_UNKNOWN"],
        "D03": masks["D03_AGE_UNDER_70"] | masks["D03_AGE_70_OR_OLDER"] | unknowns["D03_AGE_UNKNOWN"],
        "D04": masks["D04_SITE_COUNT_LOW_LE2"] | masks["D04_SITE_COUNT_HIGH_GE3"] | unknowns["D04_SITE_COUNT_UNKNOWN"],
        "D05": masks["D05_PRIOR_HISTORY_DOCUMENTED"] | masks["D05_NO_PRIOR_HISTORY_RECORD"] | unknowns["D05_PRIOR_TIMING_UNKNOWN"],
        "D06": masks["D06_CTC_POSITIVE"] | masks["D06_CTC_ZERO"] | unknowns["D06_CTC_MISSING"],
    }
    if not all(bool(v.all()) for v in axis_cover.values()):
        raise M24BTransformError("Domain axis groups plus unknown categories do not cover development partition")
    summary = {
        "development_patients": len(ids),
        "counts": {k: int(v.sum()) for k, v in masks.items()},
        "unknown_counts": {k: int(v.sum()) for k, v in unknowns.items()},
        "site_count_distribution": {str(int(k)): int(v) for k, v in sorted(zip(*np.unique(site_count[np.isfinite(site_count)], return_counts=True)), key=lambda x: x[0])},
        "ctc_positive_count": int(masks["D06_CTC_POSITIVE"].sum()),
        "ctc_zero_count": int(masks["D06_CTC_ZERO"].sum()),
        "ctc_missing_count": int(unknowns["D06_CTC_MISSING"].sum()),
        "prior_documented_count": int(masks["D05_PRIOR_HISTORY_DOCUMENTED"].sum()),
        "prior_absent_count": int(masks["D05_NO_PRIOR_HISTORY_RECORD"].sum()),
        "prior_unknown_timing_count": int(prior_timing_unknown.sum()),
        "prior_unknown_only_row_count": int(prior_unknown_documented.sum()),
        "definitions": {
            "D04_site_count": "sum of binary METALOC1-6 slots only when all six slots are valid 0/1; otherwise unknown; no slot identity inferred",
            "D05_PRIOR_HISTORY_DOCUMENTED": "at least one prior row with known start day <=99 (known eligible, known ongoing, or unknown end with known start)",
            "D05_NO_PRIOR_HISTORY_RECORD": "zero rows in PriorMED/PriorRAD/PriorSUR (collection absence; not confirmed clinical absence)",
            "D05_PRIOR_TIMING_UNKNOWN": "has prior rows but none with known start day <=99; reported separately and not merged into absence",
            "D06": "documented observation-window CTCCOUNT aggregate under M12A.1 CTCAE Grade >=3 semantics; not a causal treatment effect",
        },
        "unknowns": {k: v.copy() for k, v in unknowns.items()},
    }
    return {**masks, **unknowns}, summary


def build_m8c_domain_masks(repo_root, dev_sources: M5FeatureSources) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    cfg_path = repo_root / "configs/m8c_clinical_domain_generalization.json"
    if not cfg_path.is_file() or sha256_file(cfg_path) != M8C_CONFIG_SHA256:
        raise M24BTransformError("M8C pseudo-domain configuration missing or hash mismatch")
    import json
    m8c_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    records, masks, notes = build_clinical_pseudo_domains(dev_sources=dev_sources, config=m8c_cfg)
    return masks, records, {"config_sha256": M8C_CONFIG_SHA256, "missing_exclusions": notes, "adequacy_rule": M8C_ADEQUACY_RULE}


def compute_domain_support_for_fold(
    *,
    masks: Mapping[str, np.ndarray],
    dev_ids: Sequence[str],
    train_ids: Sequence[str],
    event: np.ndarray,
    time: np.ndarray,
    domains: Sequence[str],
    min_patients: int,
    min_events: int,
    min_censored: int,
    min_pairs: int,
) -> dict[str, Any]:
    """Compute outer-training adequacy (outcome counts used only for eligibility)."""
    from novartis_pfs.modeling.m6_models import build_comparable_pairs
    pos = {str(p): i for i, p in enumerate(dev_ids)}
    train_idx = np.asarray([pos[str(p)] for p in train_ids], dtype=int)
    ev = np.asarray(event, dtype=int).reshape(-1)
    tm = np.asarray(time, dtype=float).reshape(-1)
    rows = {}
    for d in domains:
        if d not in masks:
            raise M24BTransformError(f"Domain mask missing: {d}")
        mask = np.asarray(masks[d], dtype=bool)[train_idx]
        n = int(mask.sum())
        e = int(ev[train_idx][mask].sum()) if n else 0
        c = int(n - e)
        if n > 0 and e > 0:
            a, b = build_comparable_pairs(ev[train_idx][mask], tm[train_idx][mask])
            pairs = int(len(a))
        else:
            pairs = 0
        eligible = bool(n >= min_patients and e >= min_events and c >= min_censored and pairs >= min_pairs)
        rows[d] = {
            "n_patients": n, "events": e, "censored": c, "comparable_pairs": pairs,
            "eligible": eligible,
            "reasons_ineligible": [
                reason for reason, fails in (
                    ("n_patients_below_min", n < min_patients),
                    ("events_below_min", e < min_events),
                    ("censored_below_min", c < min_censored),
                    ("comparable_pairs_below_min", pairs < min_pairs),
                ) if fails
            ],
        }
    return {
        "domains": rows,
        "eligible_domains": [d for d in domains if rows[d]["eligible"]],
        "excluded_domains": [d for d in domains if not rows[d]["eligible"]],
        "thresholds": {"n_patients_min": min_patients, "events_min": min_events, "censored_min": min_censored, "comparable_pairs_min": min_pairs},
    }


def overlap_summary(masks: Mapping[str, np.ndarray], names: Sequence[str]) -> dict[str, Any]:
    arr = np.column_stack([np.asarray(masks[n], dtype=bool) for n in names])
    n = arr.shape[0]
    matrix = {}
    overlap_pairs = []
    for i, a in enumerate(names):
        matrix[a] = {}
        for j, b in enumerate(names):
            inter = int((arr[:, i] & arr[:, j]).sum())
            union = int((arr[:, i] | arr[:, j]).sum())
            matrix[a][b] = {"intersection_patients": inter, "union_patients": union, "jaccard": (float(inter / union) if union else None)}
            if j > i and inter > 0:
                overlap_pairs.append({
                    "domain_a": a, "domain_b": b,
                    "intersection_patients": inter,
                    "fraction_of_a": float(inter / max(1, int(arr[:, i].sum()))),
                    "fraction_of_b": float(inter / max(1, int(arr[:, j].sum()))),
                    "jaccard": float(inter / union) if union else None,
                })
    return {
        "total_patients": int(n),
        "pairwise_intersection": matrix,
        "nonzero_overlap_pairs": overlap_pairs,
        "maximum_jaccard": float(max((p["jaccard"] for p in overlap_pairs if p["jaccard"] is not None), default=0.0)),
        "note": "Domains overlap clinically and across axes; they are not independent studies.",
    }
