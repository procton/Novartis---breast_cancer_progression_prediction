"""Censoring-aware survival outcome audit and M3 validation feasibility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import load_split_table, quantile_stats


def _time_summary(times: pd.Series) -> dict[str, Any]:
    counts = times.value_counts()
    return {
        "count": int(len(times)),
        "quantiles": quantile_stats(times),
        "distinct_times": int(times.nunique()),
        "tied_time_days": int((counts > 1).sum()),
        "extra_events_at_tied_days": int(
            sum(int(c) - 1 for c in counts[counts > 1].tolist())
        ),
        "observations_at_tied_days": int(counts[counts > 1].sum()),
    }


def _strata_table(
    days: pd.Series,
    progress: pd.Series,
    bins: list[float],
    labels: list[str],
) -> dict[str, Any]:
    strata = pd.cut(days, bins=bins, labels=labels, right=True)
    rows = []
    min_cell = None
    event_cells: dict[str, int] = {}
    censor_cells: dict[str, int] = {}
    for label in labels:
        mask = strata == label
        event_count = int((mask & (progress == 1)).sum())
        censor_count = int((mask & (progress == 0)).sum())
        total = int(mask.sum())
        event_cells[label] = event_count
        censor_cells[label] = censor_count
        for value in (event_count, censor_count):
            min_cell = value if min_cell is None else min(min_cell, value)
        rows.append(
            {
                "stratum": label,
                "n_patients": total,
                "events": event_count,
                "censored": censor_count,
                "observed_event_fraction": (
                    round(event_count / total, 6) if total else None
                ),
            }
        )
    return {
        "labels": labels,
        "counts": rows,
        "minimum_event_times_stratum_cell": min(event_cells.values()),
        "minimum_censored_times_stratum_cell": min(censor_cells.values()),
        "minimum_joint_cell": int(min_cell) if min_cell is not None else None,
    }


def _subgroup_row(main: pd.DataFrame, name: str, mask: pd.Series, note: str = "") -> dict[str, Any]:
    progress = pd.to_numeric(main["PROGRESS"])
    return {
        "subgroup": name,
        "n_patients": int(mask.sum()),
        "events": int((mask & (progress == 1)).sum()),
        "censored": int((mask & (progress == 0)).sum()),
        "note": note,
    }


def _baseline_ecog_support(data_root: str | Path, main: pd.DataFrame) -> list[dict[str, Any]]:
    df = load_split_table(data_root, "train/ECOG.csv")
    df = df.copy()
    df["_day"] = pd.to_numeric(df["ECOGDAY"].str.strip(), errors="coerce")
    df["_val"] = pd.to_numeric(
        df["ECOG"].str.strip().where(df["ECOG"].str.strip() != "", None),
        errors="coerce",
    )
    df = df[df["_day"] <= 0].dropna(subset=["_day", "_val"])
    if df.empty:
        return []
    # Latest distinct day <=0 per patient; conflicting same-day values become ambiguous.
    last_day = df.groupby("USUBJID")["_day"].transform("max")
    latest = df[df["_day"] == last_day]
    nunique = latest.groupby("USUBJID")["_val"].nunique()
    value = latest.groupby("USUBJID")["_val"].first()
    valid_ids = nunique[nunique == 1].index
    values = value.loc[valid_ids]
    out = []
    for label, mask_values in (
        ("baseline_ecog_0", values == 0),
        ("baseline_ecog_ge_1", values >= 1),
    ):
        ids = set(mask_values[mask_values].index.tolist())
        mask = main["USUBJID"].isin(ids)
        out.append(
            _subgroup_row(
                main,
                label,
                mask,
                "Baseline = latest distinct ECOG day <=0; ambiguous same-day conflicts excluded; descriptive support only.",
            )
        )
    ambiguous_or_missing = ~main["USUBJID"].isin(set(valid_ids))
    out.append(
        _subgroup_row(
            main,
            "baseline_ecog_missing_or_ambiguous",
            ambiguous_or_missing,
            "No unambiguous baseline ECOG observation at Day <=0.",
        )
    )
    return out


def build_survival_audit(data_root: str | Path) -> dict[str, Any]:
    main = load_split_table(data_root, "train.csv")
    progress = pd.to_numeric(main["PROGRESS"].str.strip(), errors="raise").astype(int)
    days = pd.to_numeric(main["PROGRESSDAY"].str.strip(), errors="raise").astype(float)
    if set(progress.unique().tolist()) - {0, 1}:
        raise ValueError("PROGRESS contains values outside 0/1")
    if bool((days <= 99).any()):
        raise ValueError("PROGRESSDAY contains values <=99")
    events = progress == 1
    censored = progress == 0
    event_days = days[events]
    censor_days = days[censored]

    event_time_summary = _time_summary(event_days)
    censor_time_summary = _time_summary(censor_days)
    event_days_set = set(event_days.tolist())
    censor_days_set = set(censor_days.tolist())
    shared_days = event_days_set & censor_days_set
    numerator = pd.to_numeric(main["PROGRESS"].str.strip(), errors="coerce")
    event_censor_tie = {
        "shared_event_censor_day_values": len(shared_days),
        "patients_at_shared_event_censor_days": int(days.isin(shared_days).sum()),
        "events_at_shared_days": int(event_days.isin(shared_days).sum()),
        "censored_at_shared_days": int(censor_days.isin(shared_days).sum()),
        "interpretation": (
            "Equal-time observed-event/censor pairs are handled by the reference metric convention; "
            "ties are descriptive and do not change stored event times."
        ),
    }
    landmark_residual = days - 99.0
    five_bins = [99, 365, 730, 1095, 1460, float("inf")]
    five_labels = ["100-365", "366-730", "731-1095", "1096-1460", "1461+"]
    six_bins = [99, 365, 730, 1095, 1460, 1825, float("inf")]
    six_labels = ["100-365", "366-730", "731-1095", "1096-1460", "1461-1825", "1826+"]
    five_strata = _strata_table(days, progress, five_bins, five_labels)
    six_strata = _strata_table(days, progress, six_bins, six_labels)

    # Descriptive subgroup support for planned M3 stress-test candidates.
    subgroups: list[dict[str, Any]] = []
    age = main["AGEGROUP"].str.strip()
    subgroups.extend(
        [
            _subgroup_row(main, "age_group_1_lt_50", age == "1"),
            _subgroup_row(main, "age_group_2_50_60", age == "2"),
            _subgroup_row(main, "age_group_3_60_70", age == "3"),
            _subgroup_row(main, "age_group_4_70_80", age == "4"),
            _subgroup_row(main, "age_group_5_ge_80", age == "5"),
        ]
    )
    meno = main["MENOSTAT"].str.strip()
    subgroups.extend(
        [
            _subgroup_row(main, "menopausal_pre_peri", meno == "1"),
            _subgroup_row(main, "menopausal_post", meno == "2"),
            _subgroup_row(main, "menopausal_missing", meno == ""),
        ]
    )
    meta = main["META"].str.strip()
    subgroups.extend(
        [
            _subgroup_row(main, "metastatic_yes", meta == "1"),
            _subgroup_row(
                main,
                "metastatic_no",
                meta == "0",
                "Schema-supported but very small comparison group; interpret support cautiously.",
            ),
            _subgroup_row(main, "metastatic_missing", meta == ""),
        ]
    )
    stage_init = main["STAGEINIT"].str.strip()
    subgroups.extend(
        [
            _subgroup_row(main, "initial_stage_IV", stage_init == "8"),
            _subgroup_row(main, "initial_stage_below_IV", stage_init.isin([str(i) for i in range(0, 8)])),
            _subgroup_row(main, "initial_stage_missing", stage_init == ""),
            _subgroup_row(
                main,
                "baseline_stage_below_IV",
                main["STAGEBSL"].str.strip().isin([str(i) for i in range(0, 8)]),
                "Baseline stage <IV is very sparse; descriptive support only.",
            ),
        ]
    )
    for table, label in (
        ("PriorMED", "prior_systemic_therapy_record"),
        ("PriorRAD", "prior_radiotherapy_record"),
        ("PriorSUR", "prior_surgery_record"),
    ):
        df = load_split_table(data_root, f"train/{table}.csv")
        present_ids = set(df["USUBJID"].tolist())
        mask = main["USUBJID"].isin(present_ids)
        subgroups.append(
            _subgroup_row(
                main,
                f"{label}_present",
                mask,
                "Record presence vs absence in source table; absence is not confirmed clinical absence.",
            )
        )
        subgroups.append(
            _subgroup_row(
                main,
                f"{label}_absent",
                ~mask,
                "No source-table record; collection/missingness proxy, not confirmed absence.",
            )
        )
    subgroups.extend(_baseline_ecog_support(data_root, main))

    acquisition_support = {}
    for table in ("VS", "ECOG", "ECG", "QS1", "QS2"):
        df = load_split_table(data_root, f"train/{table}.csv")
        ids = set(df["USUBJID"].tolist())
        acquisition_support[table] = {
            "patients_with_records": len(ids),
            "patients_without_records": int(len(main)) - len(ids),
        }

    return {
        "schema_version": "m2-survival-audit-v1",
        "scope": {
            "source_split": "train registry only",
            "n_patients": int(len(main)),
            "event_definition": "PROGRESS=1 observed progression; PROGRESS=0 right-censored.",
            "trial_outcome_validation_available": False,
            "warning": (
                "Crude observed progression frequency is not a calibrated future progression probability "
                "or a trial performance estimate. Censoring is present and must be modeled in M3/M4."
            ),
            "test_placeholders_excluded": True,
        },
        "counts": {
            "events": int(events.sum()),
            "censored": int(censored.sum()),
            "observed_event_fraction_descriptive": round(
                float(events.sum()) / float(len(main)), 6
            ),
            "event_percent": round(100.0 * float(events.sum()) / float(len(main)), 3),
            "censored_percent": round(100.0 * float(censored.sum()) / float(len(main)), 3),
        },
        "event_time_distribution": event_time_summary,
        "censoring_time_distribution": censor_time_summary,
        "ties": {
            "event_event_tied_days": event_time_summary["tied_time_days"],
            "event_event_extra_events_at_tied_days": event_time_summary[
                "extra_events_at_tied_days"
            ],
            "event_event_patients_at_tied_days": event_time_summary[
                "observations_at_tied_days"
            ],
            "censored_censored_tied_days": censor_time_summary["tied_time_days"],
            "censored_censored_extra_censored_at_tied_days": censor_time_summary[
                "extra_events_at_tied_days"
            ],
            "censored_censored_patients_at_tied_days": censor_time_summary[
                "observations_at_tied_days"
            ],
            **event_censor_tie,
        },
        "follow_up_coverage": {
            "progressday_quantiles": quantile_stats(days),
            "total_observed_follow_up_days": float(days.sum()),
            "min_days": float(days.min()),
            "max_days": float(days.max()),
            "all_subjects_above_landmark_day_99": bool((days > 99).all()),
            "landmark_residual_days": {
                **quantile_stats(landmark_residual),
                "minimum": float(landmark_residual.min()),
                "maximum": float(landmark_residual.max()),
            },
        },
        "time_strata": {
            "recommended_five_strata_for_m3": {
                "bins_days_right_closed": ["(99,365]", "(365,730]", "(730,1095]", "(1095,1460]", "(1460,inf)"],
                "labels": five_labels,
                **five_strata,
            },
            "descriptive_six_strata": {
                "labels": six_labels,
                **six_strata,
            },
        },
        "m3_validation_feasibility": {
            "proposed_scheme": {
                "outer_folds": 5,
                "repeat_seeds": [2027, 2028, 2029],
                "patient_level_disjoint_partitions": True,
                "stratification": "event status x coarsened survival-time strata",
                "recommended_time_strata": five_labels,
                "expected_patients_per_fold": round(len(main) / 5.0, 1),
                "expected_events_per_fold": round(float(events.sum()) / 5.0, 1),
                "expected_censored_per_fold": round(float(censored.sum()) / 5.0, 1),
                "minimum_joint_cell_count": five_strata["minimum_joint_cell"],
                "minimum_expected_events_in_smallest_cell_per_fold": round(
                    five_strata["minimum_event_times_stratum_cell"] / 5.0, 2
                ),
                "minimum_expected_censored_in_smallest_cell_per_fold": round(
                    five_strata["minimum_censored_times_stratum_cell"] / 5.0, 2
                ),
            },
            "assessment": (
                "Five-fold repeated patient-level validation is feasible on the 1,146 registry subjects. "
                "Using five coarsened time strata crossed with event status yields minimum cell counts "
                "of 33 events and 53 censored subjects, sufficient to assign >=1 subject per cell per "
                "fold with deterministic shuffling and to keep fold sizes near 229. The six-strata "
                "descriptive split leaves only 7 events in the longest bin, which is too sparse to "
                "recommend as a primary stratification bin without coarsening."
            ),
            "cautions": [
                "Repeated folds overlap and are not independent samples; M3 must report repeat-level and per-fold metrics and avoid naive pooled confidence intervals.",
                "Do not freeze final folds or implement model-specific validation in M2.",
                "Tune/early-stop/select preprocessing only inside outer-training splits in M3/M4.",
                "No trial outcome validation is possible locally; trial performance remains unavailable.",
            ],
            "falls_back_to_event_only_if_needed": (
                "If M3 finds any joint stratum cell <5 during fold construction, explicitly coarsen time "
                "strata or fall back to event-only stratification and record the fallback."
            ),
        },
        "subgroup_stress_test_candidates": subgroups,
        "acquisition_availability_strata": {
            **acquisition_support,
            "note": (
                "Availability of longitudinal tables is a missingness/acquisition proxy, not a clinical "
                "stratum by itself; include as predeclared sensitivity stress tests with limitations."
            ),
        },
        "structural_robustness_stress_definitions_for_m3": [
            "Mask QRSINTERV/PRINTERV and derived features at inference; compare shared-feature model trained without them.",
            "Exclude unsupported/zero-only training fields and compare.",
            "Compare clinical baseline features only against additions of monitoring/missingness/acquisition indicators.",
            "Evaluate fixed availability scenarios (fewer records / structural missingness) without outcome-based masking decisions.",
            "Use feasible documented subgroups above as registry robustness proxies; report support and comparable pairs.",
            "Report paired fold/repeat C-index deltas against champion, never a measured trial C-index.",
        ],
    }
