"""Predeclared, outcome-independent cross-domain robustness scenarios (S01-S06)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from novartis_pfs.audit.feature_audit import build_feature_audit
from novartis_pfs.data.loader import load_table

from .metric import comparable_pair_count
from .splits import build_labeled_frame

PROTOCOL_DATE = "2026-12-22"
PROTOCOL_VERSION = "m3-robustness-v1"


def _subgroup_record(
    support: pd.DataFrame,
    *,
    name: str,
    family: str,
    definition: str,
    mask: pd.Series,
    minimums: Mapping[str, Any],
    note: str = "",
) -> dict[str, Any]:
    n_patients = int(mask.sum())
    events = int((mask & (support["event"] == 1)).sum())
    censored = int((mask & (support["event"] == 0)).sum())
    if n_patients > 0:
        pairs = comparable_pair_count(
            support.loc[mask, "days"].to_numpy(),
            support.loc[mask, "event"].to_numpy(),
            minimum_event_time=99.0,
        )
    else:
        pairs = 0
    adequate = (
        n_patients >= int(minimums["n_patients"])
        and events >= int(minimums["events"])
        and censored >= int(minimums["censored"])
        and (pairs > 0 if bool(minimums["comparable_pairs_positive"]) else True)
    )
    return {
        "subgroup": name,
        "family": family,
        "definition": definition,
        "n_patients": n_patients,
        "events": events,
        "censored": censored,
        "comparable_pairs": pairs,
        "adequacy_status": (
            "eligible_for_quantitative_diagnostic"
            if adequate
            else "descriptive_only_excluded_from_quantitative_promotion"
        ),
        "note": note,
    }


def _baseline_ecog_groups(data_root: str | Path, support: pd.DataFrame) -> dict[str, set[str]]:
    df = load_table(Path(data_root) / "train" / "ECOG.csv")
    df = df.copy()
    df["_day"] = pd.to_numeric(df["ECOGDAY"].str.strip(), errors="coerce")
    df["_val"] = pd.to_numeric(
        df["ECOG"].str.strip().where(df["ECOG"].str.strip() != "", None),
        errors="coerce",
    )
    df = df[df["_day"] <= 0].dropna(subset=["_day", "_val"])
    if df.empty:
        return {"0": set(), "ge1": set(), "missing_or_ambiguous": set(support["USUBJID"])}
    last_day = df.groupby("USUBJID")["_day"].transform("max")
    latest = df[df["_day"] == last_day]
    nunique = latest.groupby("USUBJID")["_val"].nunique()
    value = latest.groupby("USUBJID")["_val"].first()
    valid_id_list = nunique[nunique == 1].index.tolist()
    valid_ids = set(valid_id_list)
    values = value.loc[valid_id_list]
    groups = {
        "0": set(values[values == 0].index.tolist()),
        "ge1": set(values[values >= 1].index.tolist()),
        "missing_or_ambiguous": set(support["USUBJID"].tolist()) - valid_ids,
    }
    return groups


def build_robustness_protocol(
    data_root: str | Path,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    main = load_table(Path(data_root) / "train.csv")
    labeled = build_labeled_frame(main, config)
    support = labeled.merge(
        main[
            [
                "USUBJID",
                "AGEGROUP",
                "MENOSTAT",
                "META",
                "STAGEINIT",
                "STAGEBSL",
            ]
        ].copy(),
        on="USUBJID",
        how="left",
        validate="one_to_one",
    )
    support["AGEGROUP"] = support["AGEGROUP"].astype(str).str.strip()
    support["MENOSTAT"] = support["MENOSTAT"].astype(str).str.strip()
    support["META"] = support["META"].astype(str).str.strip()
    support["STAGEINIT"] = support["STAGEINIT"].astype(str).str.strip()
    support["STAGEBSL"] = support["STAGEBSL"].astype(str).str.strip()

    feature_rows, feature_summary = build_feature_audit(data_root)
    unsupported_rows = [row for row in feature_rows if row["nonzero_count"] == 0]
    unsupported_columns = [row["column_name"] for row in unsupported_rows]
    unsupported_constant_zero = [
        row["column_name"]
        for row in unsupported_rows
        if row["missingness_pattern"] == "constant_zero_complete"
    ]
    unsupported_zero_or_missing = [
        row["column_name"]
        for row in unsupported_rows
        if row["missingness_pattern"] == "zero_or_missing"
    ]
    acquisition_proxy_supported_columns = [
        row["column_name"]
        for row in feature_rows
        if bool(row["acquisition_pattern_proxy"])
        and row["support_status"] == "supported_nonzero"
    ]

    ecg = load_table(Path(data_root) / "train" / "ECG.csv")
    ecg_support = {}
    for col in ("QRSINTERV", "PRINTERV"):
        nonblank = ecg[col].str.strip() != ""
        ecg_support[col] = {
            "nonblank_records": int(nonblank.sum()),
            "rows": int(len(ecg)),
            "patients_with_nonblank": int(ecg.loc[nonblank, "USUBJID"].nunique()),
        }

    table_counts: dict[str, dict[str, int]] = {}
    for table in ("VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"):
        frame = load_table(Path(data_root) / "train" / f"{table}.csv")
        table_counts[table] = {
            "rows": int(len(frame)),
            "patients": int(frame["USUBJID"].nunique()),
        }

    # S06 subgroup support definitions.
    minimums = config["robustness"]["subgroup_adequacy_minimum"]
    subgroups: list[dict[str, Any]] = []
    for level in ("1", "2", "3", "4", "5"):
        labels = {
            "1": "<50",
            "2": "50-<60",
            "3": "60-<70",
            "4": "70-<80",
            "5": ">=80",
        }
        subgroups.append(
            _subgroup_record(
                support,
                name=f"age_group_{level}",
                family="age",
                definition=f"AGEGROUP == {level} ({labels[level]} years)",
                mask=support["AGEGROUP"] == level,
                minimums=minimums,
            )
        )
    for label, value in (
        ("menopausal_pre_peri", "1"),
        ("menopausal_post", "2"),
        ("menopausal_missing", ""),
    ):
        subgroups.append(
            _subgroup_record(
                support,
                name=label,
                family="menopausal_status",
                definition=f"MENOSTAT == '{value}'",
                mask=support["MENOSTAT"] == value,
                minimums=minimums,
            )
        )
    subgroups.extend(
        [
            _subgroup_record(
                support,
                name="initial_stage_IV",
                family="initial_stage",
                definition="STAGEINIT == 8 (AJCC IV)",
                mask=support["STAGEINIT"] == "8",
                minimums=minimums,
            ),
            _subgroup_record(
                support,
                name="initial_stage_below_IV",
                family="initial_stage",
                definition="STAGEINIT in 0-7",
                mask=support["STAGEINIT"].isin([str(i) for i in range(0, 8)]),
                minimums=minimums,
            ),
            _subgroup_record(
                support,
                name="initial_stage_missing",
                family="initial_stage",
                definition="STAGEINIT blank",
                mask=support["STAGEINIT"] == "",
                minimums=minimums,
            ),
            _subgroup_record(
                support,
                name="baseline_stage_below_IV_sparse",
                family="baseline_stage_reference",
                definition="STAGEBSL in 0-7",
                mask=support["STAGEBSL"].isin([str(i) for i in range(0, 8)]),
                minimums=minimums,
                note="Very sparse; expected descriptive-only.",
            ),
            _subgroup_record(
                support,
                name="metastatic_no_sparse",
                family="metastatic_reference",
                definition="META == 0",
                mask=support["META"] == "0",
                minimums=minimums,
                note="Very sparse; expected descriptive-only.",
            ),
        ]
    )
    for table, label in (
        ("PriorMED", "prior_systemic_therapy_record"),
        ("PriorRAD", "prior_radiotherapy_record"),
        ("PriorSUR", "prior_surgery_record"),
    ):
        frame = load_table(Path(data_root) / "train" / f"{table}.csv")
        present = set(frame["USUBJID"].tolist())
        mask_present = support["USUBJID"].isin(present)
        subgroups.append(
            _subgroup_record(
                support,
                name=f"{label}_present",
                family="prior_treatment_availability",
                definition=f"Patient has >=1 row in {table}.csv",
                mask=mask_present,
                minimums=minimums,
                note="Presence vs absence is a record-availability proxy, not confirmed clinical absence.",
            )
        )
        subgroups.append(
            _subgroup_record(
                support,
                name=f"{label}_absent",
                family="prior_treatment_availability",
                definition=f"Patient has no row in {table}.csv",
                mask=~mask_present,
                minimums=minimums,
                note="Absence is not confirmed clinical absence; collection proxy.",
            )
        )
    ecog_groups = _baseline_ecog_groups(data_root, support)
    subgroups.extend(
        [
            _subgroup_record(
                support,
                name="baseline_ecog_0",
                family="baseline_ecog",
                definition="Latest distinct valid ECOG day <=0 equals 0 (same-day conflicts excluded)",
                mask=support["USUBJID"].isin(ecog_groups["0"]),
                minimums=minimums,
            ),
            _subgroup_record(
                support,
                name="baseline_ecog_ge_1",
                family="baseline_ecog",
                definition="Latest distinct valid ECOG day <=0 is >=1 (same-day conflicts excluded)",
                mask=support["USUBJID"].isin(ecog_groups["ge1"]),
                minimums=minimums,
            ),
            _subgroup_record(
                support,
                name="baseline_ecog_missing_or_ambiguous",
                family="baseline_ecog",
                definition="No unambiguous baseline ECOG observation at day <=0",
                mask=support["USUBJID"].isin(ecog_groups["missing_or_ambiguous"]),
                minimums=minimums,
            ),
        ]
    )

    thinning_seed = int(config["robustness"]["observation_thinning_seed"])
    thinning_levels = [
        int(level) for level in config["robustness"]["observation_thinning_levels_percent"]
    ]

    scenarios = {
        "S01": {
            "id": "S01",
            "title": "Structural ECG incompatibility",
            "objective": "Test sensitivity to removal/masking of trial-structurally-absent ECG variables.",
            "rule": (
                "Remove EC QRSINTERV and PRINTERV and every derived feature whose manifest source_columns "
                "includes QRSINTERV or PRINTERV; apply at both fit and inference consistently; compare "
                "against the clean shared-feature configuration on identical frozen folds."
            ),
            "affected_source_variables": ["ECG.QRSINTERV", "ECG.PRINTERV"],
            "dependent_feature_selection_rule": (
                "Any feature manifest entry whose source_columns intersects {QRSINTERV, PRINTERV}."
            ),
            "registry_training_support": ecg_support,
            "trial_placeholder_warning": (
                "Six synthetic test rows are not used to justify trial support or estimate distributions."
            ),
            "outcome_use": "none (masking rule fixed by schema/documentation)",
            "evaluation_comparison": "clean shared reference vs S01 masked shared on same frozen folds",
            "reporting": "paired fold/repeat registry C-index deltas; never claimed as trial performance",
        },
        "S02": {
            "id": "S02",
            "title": "Reduced longitudinal availability (deterministic seeded observation removal)",
            "objective": "Simulate reduced measurement coverage independently of outcomes.",
            "seed": thinning_seed,
            "tables": ["VS", "ECG", "ECOG", "QS1", "QS2"],
            "levels": [
                {"id": f"S02_{level}pct", "retention_percent": level}
                for level in thinning_levels
            ],
            "deterministic_rule": (
                "For each table, canonicalize rows by sorting on (USUBJID, numeric day, lexicographically all raw "
                "column values) and assign 0-based ordinal per patient; retain row iff "
                "int(sha256(f'{seed}:{table}:{USUBJID}:{ordinal}').hexdigest()[:8], 16) % 100 < retention_percent. "
                "Runs are paired across candidate/champion with identical retained records."
            ),
            "preservation_rules": [
                "Main train.csv outcomes PROGRESS/PROGRESSDAY and all main-table baseline fields remain untouched.",
                "All retained feature days remain <=99; no future observation is created and Day-99 mask is unchanged.",
                "No outcome-based or patient-value-based removal rule; row-order invariant via canonical sort.",
                "Patients may lose all rows in a table; these are explicit availability missingness, never fabricated.",
                "Evaluation reuses the identical frozen patient-level folds and configuration.",
            ],
            "source_table_counts": {k: table_counts[k] for k in ("VS", "ECG", "ECOG", "QS1", "QS2")},
            "outcome_use": "none",
            "evaluation_comparison": "clean reference vs each thinning level on identical frozen folds",
            "reporting": "paired fold/repeat deltas; stress-registry CV reported separately from clean registry CV",
        },
        "S03": {
            "id": "S03",
            "title": "Acquisition-proxy sensitivity",
            "objective": (
                "Compare feature configurations with and without explicit visit-frequency, table-presence, "
                "missingness and medical-record/code acquisition indicators."
            ),
            "main_acquisition_proxy_columns": acquisition_proxy_supported_columns,
            "longitudinal_acquisition_proxy_definitions": [
                "observation record count per modality",
                "distinct observed measurement-day count per modality",
                "first/last observation day and observation span per modality",
                "table-presence flags per modality",
                "blank/missing measurement rate or any-missingness flags",
            ],
            "configurations": {
                "S03_without_acquisition_proxies": (
                    "Exclude all columns/derived features listed as acquisition-pattern proxies; use clinical "
                    "measurements and baseline clinical variables only."
                ),
                "S03_with_acquisition_proxies": (
                    "Include the full same feature universe plus acquisition-proxy columns/derived indicators."
                ),
            },
            "outcome_use": "none",
            "evaluation_comparison": (
                "paired fold/repeat delta between with-proxy and without-proxy configurations on identical folds"
            ),
            "reporting": (
                "Report both clean and stressed registry summaries separately; if acquisition proxies carry apparent "
                "signal, treat as collection-pattern risk, not demonstrated clinical transportability."
            ),
        },
        "S04": {
            "id": "S04",
            "title": "Unsupported feature and unseen-category handling",
            "objective": "Verify exclusion of training-unsupported fields and safe treatment of unseen categories.",
            "zero_nonzero_support_columns": unsupported_columns,
            "zero_support_count": len(unsupported_columns),
            "constant_zero_complete_columns": unsupported_constant_zero,
            "zero_or_missing_columns": unsupported_zero_or_missing,
            "rule": (
                "Exclude all zero-nonzero-support columns from every candidate predictor matrix. Verify that "
                "THERAPY5, 56 CMATC_* slots and 3 SAEHLG_* zero-or-missing slots (10,29,37) are absent. Treat "
                "documented but training-unobserved categories PTMEDNAM=6 and RADIOLOC=5 as unseen/missing "
                "without mapping inference or imputation; preserve unknown/not-applicable codes (97/98/99) distinct."
            ),
            "validation_assertions": [
                "Predictor matrix column set has zero intersection with zero_support_columns.",
                "No guessed alias mapping or code reconstruction is performed.",
                "Unsupported variables cannot enter fits; failure is explicit, not silently zero-filled.",
            ],
            "outcome_use": "none (support discovered from training feature values only, from frozen M2 audit)",
            "evaluation_comparison": "verification assertion plus clean-configuration comparison",
            "reporting": "assertion pass/fail and descriptive support; no trial prevalence claim",
        },
        "S05": {
            "id": "S05",
            "title": "Modality dropout scenarios",
            "objective": "Predeclare whole-modality missingness scenarios for ECG, QoL and other supplementary tables.",
            "subscenarios": [
                {
                    "id": "S05a_ecg_absent",
                    "dropped_tables": ["ECG"],
                    "description": "All ECG-derived features unavailable at fit and inference; no cross-modality imputation.",
                },
                {
                    "id": "S05b_qol_absent",
                    "dropped_tables": ["QS1", "QS2"],
                    "description": "All QoL scores unavailable; baseline clinical and other modalities retained.",
                },
                {
                    "id": "S05c_ecg_and_qol_absent",
                    "dropped_tables": ["ECG", "QS1", "QS2"],
                    "description": "Combined ECG and QoL absence.",
                },
                {
                    "id": "S05d_longitudinal_absent",
                    "dropped_tables": ["VS", "ECOG", "ECG", "QS1", "QS2"],
                    "description": "All longitudinal supplementary modalities absent; baseline main-table features remain.",
                },
                {
                    "id": "S05e_prior_history_absent",
                    "dropped_tables": ["PriorMED", "PriorRAD", "PriorSUR"],
                    "description": "All prior-treatment-history supplementary tables absent.",
                },
            ],
            "rule": (
                "Drop every record/feature from the listed supplementary tables for all patients identically; "
                "preserve the main table, outcomes and Day-99 boundary; do not impute dropped modalities; "
                "reuse the same frozen folds."
            ),
            "outcome_use": "none",
            "evaluation_comparison": "each dropout scenario vs clean reference on identical frozen folds",
            "reporting": "paired registry fold/repeat deltas; dropout results are stress proxies, not trial C-indices",
        },
        "S06": {
            "id": "S06",
            "title": "Clinical subgroup robustness (predeclared registry diagnostics)",
            "objective": (
                "Predeclare feasible clinically documented subgroup diagnostics and mark statistically "
                "inadequate subgroups descriptive-only."
            ),
            "adequacy_rule": {
                "n_patients_min": int(minimums["n_patients"]),
                "events_min": int(minimums["events"]),
                "censored_min": int(minimums["censored"]),
                "require_positive_comparable_pairs": bool(minimums["comparable_pairs_positive"]),
                "rationale": (
                    "Predeclared support floors for feasibility; not empirical performance thresholds. "
                    "Inadequate subgroups are excluded from quantitative promotion criteria."
                ),
            },
            "subgroups": subgroups,
            "evaluation_rule": (
                "For eligible subgroups only, compute within-fold C-index inside subgroup where comparable pairs >0; "
                "report n, events, censored, comparable pairs and paired deltas. Never pool raw risk predictions "
                "across folds or incompatible scales. Mark inadequate subgroups descriptive-only and exclude "
                "from quantitative promotion criteria."
            ),
            "outcome_use": (
                "Only descriptive support counts (events/censored/comparable pairs) for feasibility; no model "
                "performance or subgroup selection based on outcomes."
            ),
            "reporting": "registry subgroup proxies only; no clinical trial subgroup claims",
        },
    }

    return {
        "schema_version": "m3-robustness-protocol-v1",
        "version": PROTOCOL_VERSION,
        "date": PROTOCOL_DATE,
        "status": "predeclared_not_evaluated_in_M3",
        "scope": {
            "source_domain": "registry STUDYTYPE=2 labeled cohort only",
            "trial_outcome_validation_available": False,
            "synthetic_test_placeholders_used": False,
            "predictive_models_trained_in_M3": False,
        },
        "principles": [
            "All scenarios are reproducible, deterministic where random-like allocation is needed, and outcome-independent.",
            "Outcomes PROGRESS/PROGRESSDAY are preserved unchanged in every scenario; no scenario parameter is estimated from outcomes.",
            "All scenarios reuse the identical frozen patient-level folds from m3_fold_manifest.json; no alternative splits are selected using results.",
            "Scenarios are predeclared before any model experimentation (M4+) and are not tuned against validation scores.",
            "No trial population distribution, prevalence, subgroup support or performance is estimated from six synthetic test placeholders.",
            "Clean registry CV, stressed registry CV and unavailable trial performance are reported separately; none is labeled as official combined/trial score.",
            "No feature is selected using full-dataset outcome associations; scenario modifications operate on predeclared feature groups/tables.",
            "Robustness scenarios are registry robustness proxies only and do not establish clinical trial transportability or causal effects.",
        ],
        "clean_reference": {
            "folds": "reports/m3_fold_manifest.json (frozen)",
            "registry_metric_primary": config["evaluation"]["primary_registry_metric"],
            "registry_metric_sensitivity": config["evaluation"]["sensitivity_registry_metric"],
            "no_empirical_performance_thresholds_yet": True,
        },
        "scenarios": scenarios,
        "uncertainty_and_pairing_protocol": {
            "purpose": "Predeclared paired patient-level resampling approach for later M4+ robustness comparisons.",
            "resampling_unit": "USUBJID; all longitudinal records, outcomes, frozen-fold memberships and predictions move with the patient",
            "paired_draws": "candidate and champion evaluated on identical resampled patient multisets and identical frozen folds",
            "stratification": "draw patients with replacement stratified by event status x five frozen survival-time strata within development partition",
            "primary_statistic": "mean over repeats of per-repeat mean of within-fold registry C-indices recomputed on each resampled multiset",
            "bootstrap_resamples": int(config["robustness"]["bootstrap_resamples"]),
            "bootstrap_seed": int(config["robustness"]["bootstrap_seed"]),
            "duplicate_handling": (
                "Patient copies remain clustered under original patient IDs; pairs between duplicate copies of the same "
                "patient are excluded by Harrell tie/censoring rules; pairs with other patients are weighted by multiplicity."
            ),
            "degenerate_replicate_rule": (
                "If a resampled fold has zero comparable pairs, that replicate is skipped and the count is reported; "
                "never substitute zero or invent predictions."
            ),
            "limitations": [
                "Repeated folds overlap; bootstrap resampling cannot make repeated-fold scores independent.",
                "Bootstrap intervals do not validate trial transportability, measurement shift, model misspecification or residual confounding.",
                "M3 specifies the protocol only; no empirical margins or promotion thresholds are set before M4 baseline variability.",
                "Confirmation partition is excluded from development resampling and is not accessed in M3.",
                "Cross-model comparisons require paired resamples; unpaired comparisons or pooled raw OOF predictions are not permitted.",
            ],
        },
        "reporting_contract": {
            "separate_clean_registry_cv": True,
            "separate_stressed_registry_cv": True,
            "trial_performance_status": "unavailable_locally",
            "official_combined_score_status": "not_evaluable_locally_without_trial_outcomes",
            "required_comparison_fields": [
                "scenario_id",
                "feature_configuration",
                "fold/repeat paired registry C-index summary",
                "paired delta vs champion",
                "comparable-pair counts",
                "subgroup support counts where applicable",
                "limitations",
            ],
            "no_empirical_improvement_thresholds_set_in_M3": True,
        },
        "data_support_snapshot": {
            "labeled_patients": int(len(labeled)),
            "events": int((labeled["event"] == 1).sum()),
            "censored": int((labeled["event"] == 0).sum()),
            "zero_support_columns_count": int(feature_summary["zero_only_count"]),
            "supported_acquisition_proxy_columns_count": len(
                acquisition_proxy_supported_columns
            ),
            "tables": table_counts,
        },
    }
