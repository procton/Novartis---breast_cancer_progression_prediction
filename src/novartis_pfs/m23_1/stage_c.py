"""M23.1 Stage C: temporal integrity forensic audit and adversarial synthetic tests."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.factory import BASELINE_SOURCE_COLUMNS, LONGITUDINAL_COLUMNS, FeatureFactoryError
from novartis_pfs.features.m5_factory import (
    BLOCK_CLINICAL_BASELINE,
    BLOCK_ECG,
    BLOCK_ECOG,
    BLOCK_PRIOR_MED,
    BLOCK_PRIOR_RAD,
    BLOCK_PRIOR_SUR,
    BLOCK_QS1,
    BLOCK_QS2,
    BLOCK_VITALS,
    M5FeatureFactoryError,
    M5FeatureSources,
    M5_SUPPLEMENTARY_COLUMNS,
    build_m5_feature_dataset,
    m5_feature_specs,
)
from novartis_pfs.modeling.types import PatientAlignment, StudyMetadata, SurvivalTargets

from .config import audit_identity, canonical_json, sha256_text

BLOCK_LABELS = {
    BLOCK_CLINICAL_BASELINE: "clinical_baseline",
    BLOCK_ECOG: "ecog",
    BLOCK_VITALS: "vitals",
    BLOCK_QS1: "qs1",
    BLOCK_QS2: "qs2",
    BLOCK_ECG: "ecg",
    BLOCK_PRIOR_MED: "prior_med",
    BLOCK_PRIOR_RAD: "prior_rad",
    BLOCK_PRIOR_SUR: "prior_sur",
}


def _ids(n: int = 2) -> list[str]:
    return [f"{i + 1:016x}" for i in range(n)]


def _blank(value: Any = "") -> str:
    return "" if value is None else str(value)


def _synthetic_sources(
    patient_ids: Sequence[str],
    *,
    main_overrides: Mapping[int, Mapping[str, Any]] | None = None,
    supp_rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> M5FeatureSources:
    ids = [str(x) for x in patient_ids]
    main = pd.DataFrame({c: ["" for _ in ids] for c in ("USUBJID", *BASELINE_SOURCE_COLUMNS)})
    main["USUBJID"] = ids
    defaults = {
        "AGEGROUP": "2",
        "MENOSTAT": "2",
        "ETHNIC": "1",
        "STAGEINIT": "3",
        "STAGEBSL": "3",
        "STAGEINITDAY": "-30",
        "META": "0",
        "LOC": "1",
        "HISTGRAD": "2",
        "THERAPY1": "0",
        "THERAPY2": "1",
        "THERAPY3": "0",
        "THERAPY4": "0",
    }
    for c in ("METALOC1", "METALOC2", "METALOC3", "METALOC4", "METALOC5", "METALOC6", "RECSTATUS1", "RECSTATUS2", "RECSTATUS3"):
        defaults[c] = "0"
    for c, v in defaults.items():
        main[c] = v
    if main_overrides:
        for idx, overrides in main_overrides.items():
            for k, v in overrides.items():
                main.at[idx, k] = _blank(v)
    supp: dict[str, pd.DataFrame] = {}
    legacy: dict[str, pd.DataFrame] = {}
    rows_map = dict(supp_rows or {})
    for table, cols in M5_SUPPLEMENTARY_COLUMNS.items():
        rows = list(rows_map.get(table, []))
        if rows:
            df = pd.DataFrame(rows)
            for c in cols:
                if c not in df.columns:
                    df[c] = ""
            df = df.loc[:, list(cols)].copy()
        else:
            df = pd.DataFrame({c: pd.Series(dtype=object) for c in cols})
        supp[table] = df
        if table in LONGITUDINAL_COLUMNS:
            lcols = LONGITUDINAL_COLUMNS[table]
            ldf = df.copy()
            for c in lcols:
                if c not in ldf.columns:
                    ldf[c] = ""
            legacy[table] = ldf.loc[:, list(lcols)].copy()
    n = len(ids)
    return M5FeatureSources(
        main_source=main,
        supplementary_sources=supp,
        targets=SurvivalTargets(event=np.zeros(n, dtype=int), time=np.full(n, 200.0)),
        alignment=PatientAlignment(patient_ids=tuple(ids)),
        metadata=StudyMetadata(study_type=tuple("2" for _ in ids)),
        m4_legacy_supplementary_sources=legacy,
    )


def _frame_diff(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, Any]:
    if list(before.columns) != list(after.columns):
        raise RuntimeError("Feature frame columns changed unexpectedly")
    changed_features: list[str] = []
    changed_cells = 0
    changed_patients = set()
    detail = {}
    for c in before.columns:
        a = before[c].to_numpy(dtype=object)
        b = after[c].to_numpy(dtype=object)
        diff = np.zeros(len(a), dtype=bool)
        for i in range(len(a)):
            av, bv = a[i], b[i]
            if pd.isna(av) and pd.isna(bv):
                continue
            if isinstance(av, (int, float, np.number)) and isinstance(bv, (int, float, np.number)):
                if np.isfinite(av) and np.isfinite(bv) and float(av) == float(bv):
                    continue
            if str(av) == str(bv):
                continue
            diff[i] = True
        if diff.any():
            changed_features.append(str(c))
            changed_cells += int(diff.sum())
            for i in np.where(diff)[0]:
                changed_patients.add(int(i))
            detail[str(c)] = {
                "changed_rows": int(diff.sum()),
                "before_values": sorted({str(x) for x in a[diff]}),
                "after_values": sorted({str(x) for x in b[diff]}),
            }
    return {
        "feature_count": int(before.shape[1]),
        "changed_feature_count": len(changed_features),
        "changed_feature_names": changed_features,
        "changed_cell_count": changed_cells,
        "changed_patient_count": len(changed_patients),
        "changes": detail,
    }


def _raw_field_rows() -> list[dict[str, Any]]:
    """Aggregate raw-field temporal registry entries across main + 8 supplementary tables."""
    rows: list[dict[str, Any]] = []

    def add(table: str, column: str, clinical_meaning: str, earliest: str, latest: str,
            rule: str, required_ts: str, missing_ts: str, masking: str,
            deps: str, possible: str, behavior: str, recommendation: str,
            classification: str, used: bool = True, summary: Any = None) -> None:
        rows.append({
            "field": f"{table}.{column}" if table != "train.csv" else f"main.{column}",
            "source_table": table,
            "source_column": column,
            "clinical_meaning": clinical_meaning,
            "earliest_legitimate_availability": earliest,
            "latest_permitted_availability": latest,
            "temporal_eligibility_rule": rule,
            "required_associated_timestamps": required_ts,
            "missing_timestamp_semantics": missing_ts,
            "masking_semantics": masking,
            "dependencies_on_other_fields": deps,
            "possible_future_information_contamination": possible,
            "current_implementation_behavior": behavior,
            "recommended_defensive_handling": recommendation,
            "temporal_classification": classification,
            "used_in_current_models_or_proposed_paths": bool(used),
            "development_974_aggregate_observed": summary,
        })

    baseline_cols = list(BASELINE_SOURCE_COLUMNS)
    baseline_meanings = {
        "AGEGROUP": "ordinal age group 1-5",
        "MENOSTAT": "menopausal status 1/2",
        "ETHNIC": "ethnicity category",
        "STAGEINIT": "initial diagnosis AJCC stage 0-8",
        "STAGEBSL": "baseline AJCC stage 0-8",
        "STAGEINITDAY": "day of initial staging relative to baseline (negative prior history)",
        "META": "metastatic disease indicator",
        "LOC": "locoregional indicator",
        "HISTGRAD": "histologic grade 1-4 or 99 unknown",
        "THERAPY1": "prior SERD/fulvestrant class flag",
        "THERAPY2": "prior NSAI class flag",
        "THERAPY3": "prior SAI class flag",
        "THERAPY4": "prior chemotherapy class flag",
        "THERAPY5": "prior therapy flag with zero training support",
        **{f"METALOC{i}": f"anonymous masked metastatic-site slot {i}" for i in range(1, 7)},
        **{f"RECSTATUS{i}": f"anonymous masked receptor-status slot {i}" for i in range(1, 4)},
    }
    for c in baseline_cols:
        is_stage_day = c == "STAGEINITDAY"
        summary = None
        add(
            "train.csv", c, baseline_meanings.get(c, "baseline clinical field"),
            "baseline/static documented clinical history", "Day 0 / Day 99" if not is_stage_day else "Day 99",
            "baseline static availability; STAGEINITDAY expected negative past day, no future event",
            "STAGEINITDAY itself for initial staging" if is_stage_day else "not applicable (baseline static field)",
            "blank -> missing; never zero-filled" if not is_stage_day else "blank -> missing; -STAGEINITDAY computed after numeric parse",
            "anonymous masked categories are opaque; code identities not inferred",
            "STAGEINITDAY paired with STAGEINIT clinical history" if is_stage_day else "baseline status",
            "STAGEINITDAY >99 is not rejected and would become a negative elapsed-day feature" if is_stage_day else "none documented for baseline static fields",
            "-STAGEINITDAY accepted for any finite numeric value; no <=99/<=0 bound enforced" if is_stage_day else "parsed as documented baseline field",
            "defensive validator should enforce STAGEINITDAY <=0 (or documented <=99 prior day bound) and reject future positive values; actual dev all negative" if is_stage_day else "preserve documented baseline semantics",
            "REQUIRES_DEFENSIVE_VALIDATION" if is_stage_day else "TEMPORALLY_VERIFIED",
            summary=summary,
        )
    # Main observation-window aggregates.
    for c, meaning in (
        ("CTCCOUNT", "observation-window CTCAE Grade >=3 adverse-event total"),
        ("SAECOUNT", "observation-window serious adverse-event total"),
        ("MHCOUNT", "medical history total count"),
        ("CMCOUNT", "concomitant medication total count"),
        ("AEACNRIB", "anonymous action taken with study treatment category"),
    ):
        is_ae = c.startswith("CTC") or c.startswith("SAE")
        cls = "DOCUMENTED_OBSERVATION_WINDOW" if c in ("CTCCOUNT", "SAECOUNT", "MHCOUNT", "CMCOUNT") else "TEMPORALLY_AMBIGUOUS"
        add(
            "train.csv", c, meaning,
            "documented observation window through Day 99 by organizer data contract", "Day 99 (documented window)",
            "organizer-documented observation-window aggregate; no row-level onset timestamps available",
            "none available in released table (no per-event onset date)",
            "aggregate total only; missing/blank documented separately",
            "masked category identities not inferred" if c == "AEACNRIB" else "counts only; no category identity inference",
            "detail slots share documented window but cannot be independently timestamp verified",
            "aggregate without individual onset dates cannot be independently checked for post-Day 99 events; trust organizer contract only" if cls == "DOCUMENTED_OBSERVATION_WINDOW" else "action timing relative to landmark not explicit for all uses; not used in deployed transfer features",
            "used directly as documented count/flag; not independently timestamp-verified",
            "record as documented observation-window evidence, not timestamp-verified; do not infer individual event dates" if cls == "DOCUMENTED_OBSERVATION_WINDOW" else "do not use as primary temporal predictor without separate justification",
            cls,
        )
    for prefix, meaning in (
        ("CTCSOC_", "observation-window Grade >=3 AE masked SOC category count"),
        ("CTCHLG_", "observation-window Grade >=3 AE masked HLG category count"),
        ("SAESOC_", "observation-window SAE masked SOC category count"),
        ("SAEHLG_", "observation-window SAE masked HLG category count"),
        ("MHSOC_", "medical history masked SOC category count"),
        ("MHHLG_", "medical history masked HLG category count"),
        ("CMATC_", "concomitant medication masked ATC category count"),
    ):
        # Compact representative registry entries per family (schema-level audit).
        add(
            "train.csv", prefix + "*", meaning,
            "documented observation/history window through Day 99", "Day 99 (documented window)",
            "aggregate category counts; no individual event dates",
            "none row-level available", "blank/zero-support per M2; schema-absent slots never fabricated" if prefix != "CMATC_" else "supported nonzero subset only",
            "masked categories opaque; no mapping to named SOC/HLG/ATC",
            "family columns share total burden semantics",
            "individual onset timing unverifiable; documentation intensity may affect counts",
            "family parsed as counts; zero-support/schema-absent excluded from feature factory",
            "use only as documented aggregate; prevalence-aware summaries in M22; never claim per-event timestamp verification",
            "DOCUMENTED_OBSERVATION_WINDOW",
            summary={"family_column_count_declared": 17 if prefix in ("CTCSOC_", "SAESOC_") else (25 if prefix == "CTCHLG_" else 39 if prefix == "SAEHLG_" else 24 if prefix == "MHSOC_" else 17 if prefix == "MHHLG_" else 70)},
        )
    # Longitudinal tables.
    long_meta = {
        "ECOG": ("ECOGDAY", ["ECOG"], "ECOG performance status 0-4", "TEMPORALLY_VERIFIED"),
        "VS": ("VSTESTDAY", ["HRTRATE", "DIABP", "SYSBP", "WEIGHT", "HEIGHT"], "vital signs measurements", "TEMPORALLY_VERIFIED"),
        "ECG": ("ECGDAY", ["QTCFTIME", "QTINTERV", "QTINTERCAT", "RRINTERV", "EGHEARTRAT", "QRSINTERV", "PRINTERV"], "ECG intervals/rate/category", "TEMPORALLY_VERIFIED"),
        "QS1": ("QSDAY", ["SCORE1", "SCORE2", "SCORE3"], "EORTC QLQ-C30 QoL scores", "TEMPORALLY_VERIFIED"),
        "QS2": ("QSDAY", ["SCORE4", "SCORE5"], "EORTC QLQ-BR23 QoL scores", "TEMPORALLY_VERIFIED"),
    }
    for table, (daycol, measures, meaning, cls) in long_meta.items():
        add(
            table + ".csv", daycol, f"{meaning} observation day",
            "negative days allowed as prior history", "Day 99 inclusive",
            "accepted M4/M5 longitudinal aggregation rejects day >99 and blank day; negative days baseline prior history",
            "row-level day column available",
            "blank day is explicit factory error; never imputed or extrapolated",
            "not masked",
            "paired with measurement columns in same row",
            "Day 100+ explicit rejection rather than silent future use",
            "M4 _patient_day_aggregate raises on >99 and blank; M5 legacy longitudinal table builder inherits same check before block construction",
            "preserve strict fail-closed Day <=99/blank rejection",
            cls,
        )
        for m in measures:
            used = m not in ("QRSINTERV", "PRINTERV")
            add(
                table + ".csv", m, f"{meaning} derived from {m}",
                "negative days allowed as prior history", "Day 99 inclusive",
                "paired with day column; all accepted aggregates filter/parse <=99 and reject >99",
                daycol + (" (present for all rows; blank rejected)" if used or table != "ECG" else " (present but QRS/PR columns excluded from accepted M5 ECG load)"),
                "blank measurement ignored for that row/patient-day; no imputation at factory",
                "not masked",
                "descriptive vs clinical direction documented per score; QRS/PR not loaded into accepted M5 space",
                "blank measurement rows with blank day still fail day validation; blank measurement rows with valid day are ignored for that measure" if table == "ECG" else "none",
                "M4/M5 longitudinal specs include selected columns only; M5 ECG columns exclude QRSINTERV/PRINTERV" if not used else "aggregated by patient-day median or conflict-aware ordinal category",
                "retain strict temporal validation; QRS/PR prospective registry-only use requires separate routing/temporal approval" if not used else "preserve strict Day-99 boundary",
                cls,
                used=used,
            )
    # Prior tables.
    prior_meta = [
        ("PriorMED.csv", "PTMEDNAM", "anonymous prior systemic therapy class code 1-6", "DOCUMENTATION_PROCESS_DEPENDENT", "class indicator/count depends on documentation; class present even when start is >99 or blank", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorMED.csv", "PTMEDSTARTDAY", "prior systemic therapy start day relative to baseline", "REQUIRES_DEFENSIVE_VALIDATION", "digit parsed then values >99 silently masked to NaN; row kept", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorMED.csv", "PTMEDENDDAY", "prior systemic therapy end day relative to baseline", "TEMPORALLY_VERIFIED", "values >99 masked to NaN; duration/recency only if both endpoints finite and group agrees", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorMED.csv", "PTMEDSET", "documented prior systemic therapy setting 1/2/3", "DOCUMENTATION_PROCESS_DEPENDENT", "setting still aggregated from rows whose start was masked >99/blank", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorMED.csv", "PTMEDBRESP", "documented prior therapy best response code 1-4", "TEMPORALLY_AMBIGUOUS", "response indicator includes rows without valid Day-99 start; no response date column", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorMED.csv", "PTMEDREAS", "documented prior therapy reason code 1/2", "TEMPORALLY_AMBIGUOUS", "reason indicator includes rows without valid Day-99 start; no reason date column", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorRAD.csv", "RADIOSTARTDAY", "prior radiotherapy start day relative to baseline", "REQUIRES_DEFENSIVE_VALIDATION", "values >99 masked to NaN; row kept for location/setting", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorRAD.csv", "RADIOENDDAY", "prior radiotherapy end day relative to baseline", "TEMPORALLY_VERIFIED", "values >99 masked to NaN; duration/recency only if both endpoints finite", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorRAD.csv", "RADIOSET", "documented radiotherapy setting 1/2/3", "DOCUMENTATION_PROCESS_DEPENDENT", "setting still aggregated from rows whose start was masked >99/blank", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorRAD.csv", "RADIOLOC", "documented anatomical radiotherapy site 1-6 (official labels: 1 lymph nodes,2 breast,3 brain,4 thorax,5 abdomen,6 other)", "DOCUMENTATION_PROCESS_DEPENDENT", "location indicators/count include rows whose start was masked >99/blank; no timing filter on location", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorSUR.csv", "SURGERYDAY", "prior surgery day relative to baseline", "REQUIRES_DEFENSIVE_VALIDATION", "values >99 masked to NaN; row kept for residual disease feature", "REQUIRES_DEFENSIVE_VALIDATION"),
        ("PriorSUR.csv", "SURGERYRESIDIS", "residual disease categorical code 0/1/98/99", "DOCUMENTATION_PROCESS_DEPENDENT", "residual indicator still aggregated from rows whose SURGERYDAY masked >99/blank", "REQUIRES_DEFENSIVE_VALIDATION"),
    ]
    for table, col, meaning, cls, behavior, rec_cls in prior_meta:
        add(
            table, col, meaning,
            "documented pre-landmark prior treatment record; negative day prior history", "Day 99 inclusive",
            "row contributes prior history; start/end day >99 should not be treated as available; start/end day <=99 valid prior treatment; blank timing documented ambiguity",
            f"associated day column ({'start/end/surgery day' if 'DAY' in col or col=='SURGERYDAY' else 'start day/surgery day'}; response/reason have no associated timing column)",
            "blank date retained; row still contributes non-date fields; masks future values >99 to NaN",
            "anonymous class/location/residual codes opaque; RADIOLOC official labels documented separately; no any other masked identity mapping",
            "prior block group depends on (class/location, start day) with '__BLANK__' token for missing/future start; behavior/response/reason aggregated per group",
            "row with future start >99 or blank start still contributes class/setting/response/reason/location/residual; response/reason could be post-Day-99 documentation",
            behavior,
            "separately versioned defensive validation should reject/quarantine prior rows with start/surgery day >99 before all associated aggregation; decide explicit policy for timing-unknown rows and post-landmark-capable response/reason; preserve legitimate early-start/masked-late-end history without fabricating duration",
            rec_cls,
        )
    # Missing-day action taken and other raw main IDs not predictive.
    add("train.csv", "PROGRESS", "observed progression indicator (target)", "outcome after Day 99", "outcome after landmark",
        "outcome only; never predictor", "PROGRESSDAY", "not applicable", "target never feature", "PROGRESSDAY",
        "prohibited as predictor", "separated into SurvivalTargets", "never enter feature matrix", "PROHIBITED_FUTURE_INFORMATION", used=False)
    add("train.csv", "PROGRESSDAY", "days from baseline to progression/censor (landmark >99)", "outcome after Day 99", "outcome after landmark",
        "outcome/time only; never predictor", "self", "not applicable", "target never feature", "PROGRESS",
        "prohibited as predictor", "separated into SurvivalTargets", "never enter feature matrix", "PROHIBITED_FUTURE_INFORMATION", used=False)
    add("train.csv", "USUBJID", "patient identifier", "administrative", "not clinical time",
        "alignment only; never predictor", "not applicable", "not applicable", "identifier", "none",
        "prohibited identity proxy", "alignment object only", "never predictor", "PROHIBITED_FUTURE_INFORMATION", used=False)
    add("train.csv", "STUDYTYPE", "study routing metadata (registry/trial)", "datasource metadata", "not clinical time",
        "routing/diagnostic metadata only; constant in training", "not applicable", "not applicable", "study type",
        "none", "direct predictive use prohibited in current accepted models", "metadata object, no model features", "evaluation grouping / prospective routing requires separate approval", "NOT_APPLICABLE", used=False)
    return rows


def _derived_feature_rows(context: Any) -> list[dict[str, Any]]:
    specs = m5_feature_specs()
    from novartis_pfs.features.m5_factory import M5_SPACES
    selected: list[str] = []
    for space in ("F_CLINICAL_BASELINE", "F_SHARED_TRANSFER_V2"):
        for b in M5_SPACES[space]["blocks"]:
            for name, sp in specs.items():
                if sp.blocks[0] == b and name not in selected:
                    selected.append(name)
    rows: list[dict[str, Any]] = []
    for name in selected:
        sp = specs[name]
        block = sp.blocks[0]
        if block == BLOCK_CLINICAL_BASELINE:
            if name == "time_since_initial_diagnosis_days":
                cls = "REQUIRES_DEFENSIVE_VALIDATION"
                behavior = "computed as -STAGEINITDAY without <=99/<=0 validation"
                rec = "add validation rejecting future positive STAGEINITDAY; actual dev values all negative"
            else:
                cls = "TEMPORALLY_VERIFIED"
                behavior = "parsed baseline static field"
                rec = "preserve baseline static semantics"
        elif block in (BLOCK_ECOG, BLOCK_VITALS, BLOCK_QS1, BLOCK_QS2, BLOCK_ECG):
            cls = "TEMPORALLY_VERIFIED"
            behavior = "legacy longitudinal M4 aggregation rejects day >99/blank; M5 value summaries use valid <=99 patient-days only"
            rec = "preserve strict Day-99 rejection; no extrapolation"
        elif block in (BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR):
            if name.startswith("priormed_response_") or name == "priormed_reason_progression_induced":
                cls = "TEMPORALLY_AMBIGUOUS"
                behavior = "response/reason aggregated from candidate-key groups including rows with blank or >99 start; no response/reason date exists"
                rec = "document timing ambiguity; separately versioned defensive policy should decide whether response/reason can be asserted by Day 99"
            elif "duration" in name or "days_since" in name or "start_day_count" in name or "surgery_recorded_day_count" in name:
                cls = "TEMPORALLY_VERIFIED"
                behavior = "uses only finite start/end/surgery values <=99; future >99 masked to NaN; durations require valid nonnegative endpoint difference"
                rec = "preserve <=99 masking; do not fabricate duration when end blank/masked future"
            else:
                cls = "DOCUMENTATION_PROCESS_DEPENDENT"
                behavior = "category/location/setting/residual indicator or count includes rows whose start was blank or >99 because row remains in aggregation after day masking; also documentation-process dependent"
                rec = "separately versioned defensive validation should quarantine future-start rows before category/setting aggregation and define explicit timing-unknown policy"
        else:
            cls = "DOCUMENTED_OBSERVATION_WINDOW"
            behavior = "documented aggregate"
            rec = "document aggregate window semantics"
        rows.append({
            "feature": name,
            "feature_path": "compact clinical_baseline+ecog" if block in (BLOCK_CLINICAL_BASELINE, BLOCK_ECOG) else "transfer F_SHARED_TRANSFER_V2",
            "block": block,
            "source_table": sp.source_table,
            "source_columns": list(sp.source_columns),
            "clinical_meaning": sp.units_semantics,
            "temporal_eligibility_rule_reported_by_factory": sp.temporal_eligibility,
            "missingness_handling": sp.missingness_handling,
            "masking_semantics": "anonymous masked codes preserved; no identity inference",
            "dependencies_on_other_fields": list(sp.source_columns),
            "current_implementation_behavior": behavior,
            "recommended_defensive_handling": rec,
            "temporal_classification": cls,
            "acquisition_proxy_class": sp.acquisition_proxy_class,
        })
    burden_map = {
        "m22_tox_ctc_total": ("train.csv", ["CTCCOUNT"], "CTCCOUNT >=0 total Grade>=3 observation-window count"),
        "m22_tox_ctc_log1p": ("train.csv", ["CTCCOUNT"], "log1p(CTCCOUNT) observed-window burden"),
        "m22_tox_ctc_positive": ("train.csv", ["CTCCOUNT"], "indicator CTCCOUNT>0"),
        "m22_tox_ctc_ge2": ("train.csv", ["CTCCOUNT"], "indicator CTCCOUNT>=2"),
        "m22_tox_sae_total": ("train.csv", ["SAECOUNT"], "SAECOUNT >=0 observation-window total count"),
        "m22_tox_sae_log1p": ("train.csv", ["SAECOUNT"], "log1p(SAECOUNT) observed-window burden"),
        "m22_tox_sae_positive": ("train.csv", ["SAECOUNT"], "indicator SAECOUNT>0"),
        "m22_tox_sae_ge2": ("train.csv", ["SAECOUNT"], "indicator SAECOUNT>=2"),
    }
    for name, (table, cols, meaning) in burden_map.items():
        rows.append({
            "feature": name,
            "feature_path": "M22 B02_BURDEN / M23 B2 component",
            "block": "toxicity_burden",
            "source_table": table,
            "source_columns": cols,
            "clinical_meaning": meaning,
            "temporal_eligibility_rule_reported_by_factory": "documented observation window through Day 99; aggregate only",
            "missingness_handling": "blank total rejected/missing per M22 parser; no future reconstruction",
            "masking_semantics": "counts only; no masked category identity inference",
            "dependencies_on_other_fields": cols,
            "current_implementation_behavior": "used directly as documented total count; no individual onset dates to verify row-level timing",
            "recommended_defensive_handling": "retain as documented observation-window aggregate; never claim row-level timestamp verification",
            "temporal_classification": "DOCUMENTED_OBSERVATION_WINDOW",
            "acquisition_proxy_class": "partial_record_dependent",
        })
    return rows


def _actual_dev_audit(context: Any) -> dict[str, Any]:
    src = context.raw_sources
    if src is None:
        raise RuntimeError("raw_sources required for Stage C actual development audit")
    ids = list(context.dev_ids)
    main = src.main_source
    supp = src.supplementary_sources
    # Raw ECG QRS/PR support from authorized train/ECG.csv restricted to dev ids.
    ecg_raw = pd.read_csv(context.data_root / "train" / "ECG.csv", dtype=str).fillna("")
    ecg_raw = ecg_raw.loc[ecg_raw["USUBJID"].astype(str).isin(set(ids))]
    qrs_pr = {}
    for c in ("QRSINTERV", "PRINTERV"):
        if c in ecg_raw.columns:
            nonblank = ecg_raw[c].astype(str).str.strip() != ""
            qrs_pr[c] = {
                "nonblank_records_dev": int(nonblank.sum()),
                "patients_dev": int(ecg_raw.loc[nonblank, "USUBJID"].astype(str).nunique()),
                "rows_total_dev": int(len(ecg_raw)),
                "loaded_into_accepted_M5_ECG_columns": False,
            }
    # Table aggregate audit.
    tables: dict[str, Any] = {}
    for name in ("ECOG", "VS", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"):
        df = supp[name]
        day_col = {
            "ECOG": "ECOGDAY", "VS": "VSTESTDAY", "ECG": "ECGDAY",
            "QS1": "QSDAY", "QS2": "QSDAY", "PriorMED": "PTMEDSTARTDAY",
            "PriorRAD": "RADIOSTARTDAY", "PriorSUR": "SURGERYDAY",
        }[name]
        if len(df) == 0:
            tables[name] = {"rows": 0, "patients": 0}
            continue
        text = df[day_col].astype(object).where(df[day_col].notna(), "").astype(str).str.strip()
        num = pd.to_numeric(text, errors="coerce")
        blank = text.to_numpy() == ""
        rec: dict[str, Any] = {
            "rows": int(len(df)),
            "patients": int(df["USUBJID"].astype(str).nunique()),
            "day_or_start_field": day_col,
            "blank_day_rows": int(blank.sum()),
            "gt99_day_rows": int((num > 99).sum()),
            "lt0_day_rows": int((num < 0).sum()),
            "nonnumeric_nonblank_rows": int(((~blank) & num.isna()).sum()),
            "min_day": None if not np.isfinite(num.min()) else float(num.min()),
            "max_day": None if not np.isfinite(num.max()) else float(num.max()),
        }
        if name == "PriorMED":
            def nonblank(col: str) -> np.ndarray:
                return (df[col].astype(object).where(df[col].notna(), "").astype(str).str.strip().to_numpy() != "")
            start_ok = ~blank & np.isfinite(num)
            rec.update({
                "class_nonblank_rows": int(nonblank("PTMEDNAM").sum()),
                "setting_nonblank_rows": int(nonblank("PTMEDSET").sum()),
                "response_nonblank_rows": int(nonblank("PTMEDBRESP").sum()),
                "reason_nonblank_rows": int(nonblank("PTMEDREAS").sum()),
                "blank_start_rows": int(blank.sum()),
                "blank_start_with_class": int((blank & nonblank("PTMEDNAM")).sum()),
                "blank_start_with_setting": int((blank & nonblank("PTMEDSET")).sum()),
                "blank_start_with_response": int((blank & nonblank("PTMEDBRESP")).sum()),
                "blank_start_with_reason": int((blank & nonblank("PTMEDREAS")).sum()),
                "gt99_start_rows": int((num > 99).sum()),
                "gt99_start_with_class": int(((num > 99).to_numpy() & nonblank("PTMEDNAM")).sum()),
                "end_blank_rows": int((df["PTMEDENDDAY"].astype(object).where(df["PTMEDENDDAY"].notna(), "").astype(str).str.strip().to_numpy() == "").sum()),
                "end_gt99_rows": int((pd.to_numeric(df["PTMEDENDDAY"].astype(object).where(df["PTMEDENDDAY"].notna(), "").astype(str).str.strip(), errors="coerce") > 99).sum()),
                "response_without_valid_end": int((nonblank("PTMEDBRESP") & ~np.isfinite(pd.to_numeric(df["PTMEDENDDAY"].astype(object).where(df["PTMEDENDDAY"].notna(), "").astype(str).str.strip().replace("", np.nan), errors="coerce").to_numpy())).sum()),
                "reason_without_valid_end": int((nonblank("PTMEDREAS") & ~np.isfinite(pd.to_numeric(df["PTMEDENDDAY"].astype(object).where(df["PTMEDENDDAY"].notna(), "").astype(str).str.strip().replace("", np.nan), errors="coerce").to_numpy())).sum()),
                "valid_known_start_rows": int(start_ok.sum()),
            })
        if name == "PriorRAD":
            def nonblank(col: str) -> np.ndarray:
                return (df[col].astype(object).where(df[col].notna(), "").astype(str).str.strip().to_numpy() != "")
            end_text = df["RADIOENDDAY"].astype(object).where(df["RADIOENDDAY"].notna(), "").astype(str).str.strip()
            end_num = pd.to_numeric(end_text, errors="coerce")
            rec.update({
                "location_nonblank_rows": int(nonblank("RADIOLOC").sum()),
                "setting_nonblank_rows": int(nonblank("RADIOSET").sum()),
                "blank_start_rows": int(blank.sum()),
                "blank_start_with_location": int((blank & nonblank("RADIOLOC")).sum()),
                "blank_start_with_setting": int((blank & nonblank("RADIOSET")).sum()),
                "gt99_start_rows": int((num > 99).sum()),
                "gt99_start_with_location": int(((num > 99).to_numpy() & nonblank("RADIOLOC")).sum()),
                "end_blank_rows": int((end_text.to_numpy() == "").sum()),
                "end_gt99_rows": int((end_num > 99).sum()),
            })
        if name == "PriorSUR":
            residual = (df["SURGERYRESIDIS"].astype(object).where(df["SURGERYRESIDIS"].notna(), "").astype(str).str.strip().to_numpy() != "")
            rec.update({
                "residual_nonblank_rows": int(residual.sum()),
                "blank_day_rows": int(blank.sum()),
                "blank_day_with_residual": int((blank & residual).sum()),
                "gt99_day_rows": int((num > 99).sum()),
                "gt99_day_with_residual": int(((num > 99).to_numpy() & residual).sum()),
            })
        # blank measurement rows (longitudinal)
        if name in ("ECG", "QS2"):
            meas_cols = [c for c in LONGITUDINAL_COLUMNS[name] if c not in ("USUBJID", day_col)]
            any_nonblank = np.zeros(len(df), dtype=bool)
            for c in meas_cols:
                any_nonblank |= (df[c].astype(object).where(df[c].notna(), "").astype(str).str.strip().to_numpy() != "")
            rec["rows_all_blank_measurements"] = int((~any_nonblank).sum())
            rec["rows_any_nonblank_measurement"] = int(any_nonblank.sum())
        tables[name] = rec
    main_audit = {}
    for c in ("STAGEINITDAY", "CTCCOUNT", "SAECOUNT", "MHCOUNT", "CMCOUNT", "AEACNRIB"):
        if c not in main.columns:
            continue
        text = main[c].astype(object).where(main[c].notna(), "").astype(str).str.strip()
        num = pd.to_numeric(text, errors="coerce")
        main_audit[c] = {
            "blank": int((text.to_numpy() == "").sum()),
            "nonblank": int((text.to_numpy() != "").sum()),
            "min": None if not np.isfinite(num.min()) else float(num.min()),
            "max": None if not np.isfinite(num.max()) else float(num.max()),
            "positive": int((num > 0).sum()),
            "gt99": int((num > 99).sum()),
        }
    # Actual dev blank-timing dependency comparison: drop blank-start prior rows, rebuild features.
    def blank_start_mask(df: pd.DataFrame, day_col: str) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0, dtype=bool)
        txt = df[day_col].astype(object).where(df[day_col].notna(), "").astype(str).str.strip()
        return (txt.to_numpy() == "")
    supp_filtered = {k: v.copy(deep=True) for k, v in supp.items()}
    removed = {}
    for table, day_col in (("PriorMED", "PTMEDSTARTDAY"), ("PriorRAD", "RADIOSTARTDAY"), ("PriorSUR", "SURGERYDAY")):
        mask = blank_start_mask(supp_filtered[table], day_col)
        removed[table] = int(mask.sum())
        supp_filtered[table] = supp_filtered[table].loc[~mask].reset_index(drop=True)
    legacy_filtered = {k: v.copy(deep=True) for k, v in src.m4_legacy_supplementary_sources.items()}
    filtered_sources = M5FeatureSources(
        main_source=src.main_source.copy(deep=True),
        supplementary_sources=supp_filtered,
        targets=src.targets,
        alignment=src.alignment,
        metadata=src.metadata,
        m4_legacy_supplementary_sources=legacy_filtered,
    )
    full_clean = build_m5_feature_dataset(src, feature_space="F_SHARED_TRANSFER_V2").X
    full_filtered = build_m5_feature_dataset(filtered_sources, feature_space="F_SHARED_TRANSFER_V2").X
    compact_clean = build_m5_feature_dataset(src, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_ECOG]).X
    compact_filtered = build_m5_feature_dataset(filtered_sources, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_ECOG]).X
    blank_dep = {
        "definition": "drop rows whose prior start/surgery day is blank from PriorMED/PriorRAD/PriorSUR before M5 feature build; no future >99 rows exist in authorized development data so this isolates blank-timing documentation dependence",
        "blank_rows_removed": removed,
        "compact_features_affected": _frame_diff(compact_clean, compact_filtered),
        "transfer_features_affected": _frame_diff(full_clean, full_filtered),
        "interpretation": "documentation/timing ambiguity in authorized development data; blank timing rows contribute prior category/setting/response/reason/location/residual features. Not evidence of future information use because no authorized row has day >99.",
    }
    return {
        "authorized_development_patients": len(ids),
        "raw_main_fields": main_audit,
        "supplementary_tables": tables,
        "ecg_qrs_pr_support_dev_974": qrs_pr,
        "blank_timing_feature_dependence": blank_dep,
        "any_authorized_dev_row_day_gt_99_in_any_audited_table": bool(
            any(t.get("gt99_day_rows", 0) > 0 or t.get("gt99_day_rows", t.get("gt99_start_rows", 0)) > 0 or t.get("gt99_day_rows", t.get("gt99_day_rows", 0)) > 0 for t in tables.values())
        ),
    }


def _adversarial_tests() -> dict[str, Any]:
    ids = _ids(2)
    base_main = {}
    # Base synthetic rows: all modalities present at valid days.
    supp_base = {
        "ECOG": [{"USUBJID": ids[0], "ECOGDAY": "99", "ECOG": "1"}],
        "VS": [{"USUBJID": ids[0], "VSTESTDAY": "99", "HRTRATE": "80", "DIABP": "70", "SYSBP": "120", "WEIGHT": "65", "HEIGHT": "165"}],
        "ECG": [{"USUBJID": ids[0], "ECGDAY": "99", "QTCFTIME": "420", "QTINTERV": "400", "QTINTERCAT": "1", "RRINTERV": "800", "EGHEARTRAT": "75"}],
        "QS1": [{"USUBJID": ids[0], "QSDAY": "99", "SCORE1": "80", "SCORE2": "90", "SCORE3": "20"}],
        "QS2": [{"USUBJID": ids[0], "QSDAY": "99", "SCORE4": "10", "SCORE5": "80"}],
        "PriorMED": [{"USUBJID": ids[0], "PTMEDNAM": "1", "PTMEDSTARTDAY": "-100", "PTMEDENDDAY": "-50", "PTMEDSET": "1", "PTMEDBRESP": "1", "PTMEDREAS": "1"}],
        "PriorRAD": [{"USUBJID": ids[0], "RADIOSTARTDAY": "-100", "RADIOENDDAY": "-50", "RADIOSET": "1", "RADIOLOC": "2"}],
        "PriorSUR": [{"USUBJID": ids[0], "SURGERYDAY": "-100", "SURGERYRESIDIS": "0"}],
    }
    tests: dict[str, Any] = {}

    def build(supp_overrides=None, main_overrides=None, blocks=None, space=None):
        supp = {k: [dict(r) for r in v] for k, v in supp_base.items()}
        if supp_overrides:
            for k, v in supp_overrides.items():
                supp[k] = [dict(r) for r in v]
        src = _synthetic_sources(ids, main_overrides=main_overrides, supp_rows=supp)
        if space is not None:
            return build_m5_feature_dataset(src, feature_space=space).X
        return build_m5_feature_dataset(src, blocks=blocks or [BLOCK_CLINICAL_BASELINE, BLOCK_ECOG]).X

    # Day99 accepted, day100 rejected, blank rejected.
    x99 = build(space="F_SHARED_TRANSFER_V2")
    tests["day99_inclusion"] = {"passed": bool(abs(float(x99.loc[0, "ecog_latest"]) - 1.0) < 1e-12), "evidence": "ECOG day 99 accepted and used"}
    for label, dayval in (("day100_rejection", "100"), ("day_gt99_followup_rejection", "150"), ("blank_day_rejection", "")):
        ok = False
        err = ""
        try:
            supp = {k: [dict(r) for r in v] for k, v in supp_base.items()}
            supp["ECOG"][0]["ECOGDAY"] = dayval
            src = _synthetic_sources(ids, supp_rows=supp)
            build_m5_feature_dataset(src, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_ECOG])
        except (FeatureFactoryError, M5FeatureFactoryError) as exc:
            ok = True
            err = str(exc)
        tests[label] = {"passed": bool(ok), "error": err, "expected": "fail-closed rejection"}
    # valid early treatment with masked future end: preserves class/setting, no fabricated duration/recency
    supp_mask_end = {k: [dict(r) for r in v] for k, v in supp_base.items()}
    supp_mask_end["PriorMED"][0]["PTMEDENDDAY"] = "150"
    x_masked = build(supp_overrides=supp_mask_end, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR])
    x_clean_prior = build(blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR])
    tests["valid_early_start_masked_late_end"] = {
        "passed": bool(
            float(x_masked.loc[0, "priormed_class_1"]) == float(x_clean_prior.loc[0, "priormed_class_1"]) == 1.0
            and np.isnan(float(x_masked.loc[0, "priormed_valid_duration_max_days"]))
            and np.isnan(float(x_masked.loc[0, "priormed_days_since_latest_known_end"]))
        ),
        "evidence": "class preserved; end >99 masked, duration/recency NaN; no extrapolation",
    }
    # Future start with populated class/setting/response/reason: test invariance expected but current behavior changes.
    for label, mutate in (
        ("future_start_populated_class", {"PTMEDNAM": "2", "PTMEDSTARTDAY": "150"}),
        ("future_start_populated_setting", {"PTMEDSTARTDAY": "150", "PTMEDSET": "3"}),
        ("future_start_populated_response", {"PTMEDSTARTDAY": "150", "PTMEDBRESP": "4"}),
        ("future_start_populated_reason", {"PTMEDSTARTDAY": "150", "PTMEDREAS": "1"}),
        ("future_rad_start_populated_location", {"RADIOSTARTDAY": "150", "RADIOLOC": "3"}),
        ("future_surgery_day_populated_residual", {"SURGERYDAY": "150", "SURGERYRESIDIS": "1"}),
    ):
        supp = {k: [dict(r) for r in v] for k, v in supp_base.items()}
        target_table = "PriorRAD" if "rad" in label else "PriorSUR" if "surgery" in label else "PriorMED"
        for k, v in mutate.items():
            supp[target_table][0][k] = v
        changed = build(supp_overrides=supp, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR])
        diff = _frame_diff(x_clean_prior, changed)
        tests[label] = {
            "invariance_expected_for_information_unavailable_by_day99": True,
            "invariance_observed": bool(diff["changed_feature_count"] == 0),
            "synthetic_vulnerability_identified": bool(diff["changed_feature_count"] > 0),
            "changed_features": diff["changed_feature_names"],
            "severity": "synthetic_implementation_vulnerability_no_authorized_dev_future_rows_observed",
            "description": "future-start row contributes category/setting/response/reason/location/residual after day masking; only temporal fields masked",
        }
    # Future start should not show up in duration/recency/earliest start; verify those remain from clean base? For future-only row patient1.
    supp_future_only = {k: [] for k in supp_base}
    supp_future_only["PriorMED"] = [{"USUBJID": ids[0], "PTMEDNAM": "2", "PTMEDSTARTDAY": "150", "PTMEDENDDAY": "200", "PTMEDSET": "3", "PTMEDBRESP": "4", "PTMEDREAS": "1"}]
    x_future_only = build(supp_overrides=supp_future_only, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR])
    tests["future_only_prior_row_partial_masking"] = {
        "class_count_value": float(x_future_only.loc[0, "priormed_recorded_class_count"]),
        "duration_value_is_nan": bool(np.isnan(float(x_future_only.loc[0, "priormed_valid_duration_max_days"]))),
        "days_since_earliest_start_is_nan": bool(np.isnan(float(x_future_only.loc[0, "priormed_days_since_earliest_known_start"]))),
        "scientific_interpretation": "date-derived features correctly masked; category/setting/response/reason features still populated -> synthetic vulnerability",
        "synthetic_vulnerability_identified": bool(float(x_future_only.loc[0, "priormed_recorded_class_count"]) == 1.0),
    }
    # Pedigree variant: future response/reason with early-start masked late end
    supp_early_future_resp = {k: [dict(r) for r in v] for k, v in supp_base.items()}
    supp_early_future_resp["PriorMED"][0]["PTMEDBRESP"] = "4"  # response progression; no timing column
    x_resp = build(supp_overrides=supp_early_future_resp, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED])
    tests["response_changes_without_valid_end"] = {
        "invariance_expected": False,
        "documentation_ambiguity": True,
        "response_progression_changed": bool(float(x_clean_prior.loc[0, "priormed_response_favorable"]) == 1.0 and float(x_resp.loc[0, "priormed_response_progression"]) == 1.0),
        "note": "PTMEDBRESP has no response date; official data dictionary does not establish whether response can occur after Day 99 while prior treatment started early",
    }
    # Blank start with class/setting: actual dev analog
    supp_blank = {k: [dict(r) for r in v] for k, v in supp_base.items()}
    supp_blank["PriorMED"][0]["PTMEDSTARTDAY"] = ""
    supp_blank["PriorSUR"][0]["SURGERYDAY"] = ""
    supp_blank["PriorRAD"][0]["RADIOSTARTDAY"] = ""
    x_blank = build(supp_overrides=supp_blank, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR])
    diff_blank = _frame_diff(x_clean_prior, x_blank)
    tests["blank_timing_rows_contribute_features"] = {
        "changed_features": diff_blank["changed_feature_names"],
        "documentation_ambiguity_observed": bool(diff_blank["changed_feature_count"] > 0),
        "scientific_interpretation": "timing-unknown rows still contribute category/location/setting/response/reason/residual features; not proven future data, but availability by Day 99 unverifiable",
    }
    # STAGEINITDAY >99 accepted (missing validation)
    x_stage_clean = build()
    x_stage_future = build(main_overrides={0: {"STAGEINITDAY": "150"}})
    diff_stage = _frame_diff(x_stage_clean, x_stage_future)
    tests["stageinitday_future_value_not_rejected"] = {
        "invariance_expected_for_future_info": True,
        "rejection_expected": True,
        "rejection_observed": False,
        "synthetic_vulnerability_identified": bool(diff_stage["changed_feature_count"] > 0),
        "changed_features": diff_stage["changed_feature_names"],
        "evidence": "STAGEINITDAY=150 accepted -> time_since_initial_diagnosis_days=-150; no <=0/<=99 validation in accepted baseline factory; actual dev all negative",
    }
    # Row order invariance and ID relabeling invariance.
    supp_shuf = {k: list(reversed([dict(r) for r in v])) for k, v in supp_base.items()}
    # add second row same patient so reversal matters
    supp_shuf["PriorMED"].append({"USUBJID": ids[0], "PTMEDNAM": "2", "PTMEDSTARTDAY": "-50", "PTMEDENDDAY": "-10", "PTMEDSET": "2", "PTMEDBRESP": "2", "PTMEDREAS": "2"})
    supp_rev = {k: list(reversed(v)) for k, v in supp_shuf.items()}
    x1 = build(supp_overrides=supp_shuf, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR])
    x2 = build(supp_overrides=supp_rev, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR])
    pd.testing.assert_frame_equal(x1, x2)
    tests["supplementary_row_order_invariance"] = {"passed": True}
    # Patient order / arbitrary relabeling: same values aligned to new arbitrary IDs sorted same order.
    # Arbitrary identifier relabeling for patient 0 while preserving feature row alignment.
    ids_new = ["ffffffffffffffff", ids[1]]
    main_relabel = {0: {"STAGEINIT": "4"}}
    src_old = _synthetic_sources(ids, main_overrides=main_relabel, supp_rows={k: [{**r, "USUBJID": ids[0]} for r in v] for k, v in supp_base.items()})
    src_new = _synthetic_sources(ids_new, main_overrides=main_relabel, supp_rows={k: [{**r, "USUBJID": ids_new[0]} for r in v] for k, v in supp_base.items()})
    xo = build_m5_feature_dataset(src_old, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR]).X
    xn = build_m5_feature_dataset(src_new, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED, BLOCK_PRIOR_RAD, BLOCK_PRIOR_SUR]).X
    pd.testing.assert_frame_equal(xo, xn)
    tests["arbitrary_identifier_relabel_invariance"] = {"passed": True}
    # Conflicting duplicate observations: same previous start class group has conflicting setting -> unavailable (NaN), not row-order picked.
    supp_conf = {k: [dict(r) for r in v] for k, v in supp_base.items()}
    supp_conf["PriorMED"].append({"USUBJID": ids[0], "PTMEDNAM": "1", "PTMEDSTARTDAY": "-100", "PTMEDENDDAY": "-50", "PTMEDSET": "2", "PTMEDBRESP": "1", "PTMEDREAS": "1"})
    x_conf = build(supp_overrides=supp_conf, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_PRIOR_MED])
    tests["conflicting_duplicate_setting_ambiguous"] = {
        "passed": bool(np.isnan(float(x_conf.loc[0, "priormed_setting_adjuvant"]))),
        "note": "conflicting setting in same candidate-key group yields unavailable NaN; row-order invariant",
    }
    # Mixed missing modalities and relabeled patient order invariance for all rows shuffled.
    supp_missing = {"PriorMED": supp_base["PriorMED"]}
    x_missing = build(supp_overrides=supp_missing, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_ECOG, BLOCK_PRIOR_MED])
    tests["mixed_missing_modalities_preserves_patients"] = {"passed": bool(len(x_missing) == 2 and x_missing.notna().any().any())}
    # Future day100 in each supplementary table rejected (ECOG already tested; test VS/ECG/QS1/QS2 separately requires all tables valid).
    for table, day_col in (("VS", "VSTESTDAY"), ("ECG", "ECGDAY"), ("QS1", "QSDAY"), ("QS2", "QSDAY")):
        ok = False
        msg = ""
        try:
            supp = {k: [dict(r) for r in v] for k, v in supp_base.items()}
            supp[table][0][day_col] = "100"
            src = _synthetic_sources(ids, supp_rows=supp)
            build_m5_feature_dataset(src, blocks=[BLOCK_CLINICAL_BASELINE, BLOCK_ECOG, BLOCK_VITALS, BLOCK_QS1, BLOCK_QS2, BLOCK_ECG])
        except (FeatureFactoryError, M5FeatureFactoryError) as exc:
            ok = True
            msg = str(exc)
        tests[f"{table}_day100_rejection"] = {"passed": bool(ok), "error": msg}
    # Day99 inclusion for all modalities.
    x_all99 = build(space="F_SHARED_TRANSFER_V2")
    tests["all_modalities_day99_inclusion"] = {
        "passed": bool(np.isfinite(float(x_all99.loc[0, "vs_weight_latest"])) and np.isfinite(float(x_all99.loc[0, "qs1_global_health_latest"])) and np.isfinite(float(x_all99.loc[0, "ecg_qtcftime_latest"]))),
    }
    tests["summary"] = {
        "synthetic_fixture_only_no_patient_data": True,
        "any_invariance_or_rejection_failure": any(
            (v.get("synthetic_vulnerability_identified") is True) or (v.get("synthetic_vulnerability_identified") is True)
            for v in tests.values() if isinstance(v, dict)
        ),
        "synthetic_vulnerabilities": [
            k for k, v in tests.items()
            if isinstance(v, dict) and v.get("synthetic_vulnerability_identified") is True
        ],
        "documentation_ambiguities": [
            k for k, v in tests.items()
            if isinstance(v, dict) and (v.get("documentation_ambiguity") is True or v.get("documentation_ambiguity_observed") is True)
        ],
    }
    return tests


def build_stage_c(context: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    actual = _actual_dev_audit(context)
    adversarial = _adversarial_tests()
    raw_rows = _raw_field_rows()
    derived_rows = _derived_feature_rows(context)
    # Add observed summary to raw entries where main fields match.
    mf = actual["raw_main_fields"]
    for r in raw_rows:
        if r["source_table"] == "train.csv":
            col = r["source_column"]
            if col in mf:
                r["development_974_aggregate_observed"] = mf[col]
        elif r["source_column"] in actual["supplementary_tables"]:
            pass
    # Attach table aggregate context compactly.
    observed_summary = {
        "authorized_development_patients": 974,
        "table_aggregates": actual["supplementary_tables"],
        "main_field_aggregates": actual["raw_main_fields"],
        "ecg_qrs_pr_support_dev_974": actual["ecg_qrs_pr_support_dev_974"],
        "blank_timing_feature_dependence": actual["blank_timing_feature_dependence"],
        "any_authorized_row_day_gt_99": actual["any_authorized_dev_row_day_gt_99_in_any_audited_table"],
    }
    temporal_registry = {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-temporal-integrity-registry-v1",
        "status": "PASS_WITH_FINDINGS",
        "scope": {
            "source_level_audit_only": True,
            "no_production_correction_implemented": True,
            "tables_audited": ["train.csv", "ECOG.csv", "VS.csv", "ECG.csv", "QS1.csv", "QS2.csv", "PriorMED.csv", "PriorRAD.csv", "PriorSUR.csv"],
            "feature_paths_audited": ["K03/K04 compact", "K03/K04/M21.1/M23 transfer component C", "M22 B02_BURDEN", "M21.1 C7/C8", "M23 V4_N07/V4_N08"],
            "classifications": list(context.config["stage_c_temporal"]["classifications"]),
            "distinguish_actual_observed_synthetic_documentation_unsupported": True,
        },
        "evidence_status_summary": {
            "actual_observed_future_information_violation_in_authorized_development": False,
            "actual_observed_blank_timing_documentation_dependence": True,
            "synthetic_implementation_vulnerabilities_identified": adversarial["summary"]["synthetic_vulnerabilities"],
            "documentation_ambiguities_identified": adversarial["summary"]["documentation_ambiguities"],
            "unsupported_hypotheses_about_inaccessible_trial_data": "not evaluated; no hidden/test/confirmation access; no claim of trial data construction artifact",
            "material_temporal_correction_required_before_further_work": False,
        },
        "raw_field_registry": raw_rows,
        "derived_feature_registry": derived_rows,
        "development_974_aggregate_audit": observed_summary,
        "established_finding_summary": [
            "No authorized development row in audited tables has day >99; longitudinal factories already fail closed on day >99 and blank days.",
            "Prior day parser masks >99 day values to NaN, but associated prior class/setting/response/reason/location/residual features are still aggregated from those rows: synthetic future-start vulnerability; no actual >99 rows observed in development.",
            "Blank prior start/surgery timing rows exist in development and contribute prior features: documentation ambiguity affecting actual development features (aggregate changed feature counts in blank_timing_feature_dependence).",
            "STAGEINITDAY lacks upper/future bound validation; synthetic positive future value is accepted as negative elapsed days; actual development values all negative.",
            "Main aggregate fields CTCCOUNT/SAECOUNT/medical-history/concomitant-med categories are documented observation-window aggregates without row-level onset dates; they are documented-only, not independently timestamp-verified.",
            "ECG QRSINTERV/PRINTERV are present in raw registry data but excluded from accepted M5 ECG columns/notebooks; registry-only prospective use requires separate routing/temporal validation.",
        ],
    }
    adversarial_report = {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-adversarial-integrity-tests-v1",
        "status": "PASS_WITH_SYNTHETIC_VULNERABILITIES",
        "scope": {
            "synthetic_fixtures_only": True,
            "no_patient_data": True,
            "no_exploit_construction_or_use_for_rankings": True,
            "tests": adversarial,
        },
        "summary": adversarial["summary"],
    }
    correction = {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-defensive-correction-assessment-v1",
        "status": "SEPARATELY_VERSIONED_DEFENSIVE_CORRECTION_RECOMMENDED_NO_PRODUCTION_CHANGE",
        "actual_authorized_development_contamination_established": False,
        "synthetic_vulnerability_established": True,
        "documentation_ambiguity_established": True,
        "proposed_defensive_correction": {
            "proposed_version_id": "m23_1_defensive_temporal_policy_v1",
            "implemented_in_M23_1": False,
            "production_code_modified": False,
            "must_not_change_historical_evidence": True,
            "rules": [
                {"id": "DT01_prior_future_start_rejection", "rule": "For PriorMED/RAD/SUR, if start/surgery day >99, reject or quarantine the entire row before class/setting/response/reason/location/residual aggregation; never only mask date fields.", "affects_actual_dev_rows": 0, "priority": "HIGH_DEFENSIVE"},
                {"id": "DT02_blank_prior_timing_policy", "rule": "Define explicit documented policy for prior rows with blank start/surgery day: either exclude row from baseline prior summaries or expose distinct timing-unknown feature without treating it as confirmed pre-landmark exposure; keep missingness semantics explicit.", "affects_actual_dev_rows": {"PriorMED": 18, "PriorRAD": 20, "PriorSUR": 5}, "priority": "MEDIUM_DOCUMENTATION"},
                {"id": "DT03_response_reason_availability", "rule": "Do not assert prior response/discontinuation reason as Day-99 baseline information without documented timing justification; if retained, label as temporally ambiguous and evaluate versioned policy separately.", "affects_actual_dev_rows": {"response_without_valid_end_PriorMED": actual["supplementary_tables"]["PriorMED"].get("response_without_valid_end"), "reason_without_valid_end_PriorMED": actual["supplementary_tables"]["PriorMED"].get("reason_without_valid_end")}, "priority": "MEDIUM_DOCUMENTATION"},
                {"id": "DT04_stageinitday_bound", "rule": "Validate STAGEINITDAY <=0 (or documented <=99 prior-day bound) and reject/drop future positive values rather than converting to negative elapsed days.", "affects_actual_dev_rows": 0, "priority": "MEDIUM_DEFENSIVE"},
                {"id": "DT05_longitudinal_preserved", "rule": "Preserve existing strict Day <=99 and blank-day rejection in M4/M5 longitudinal aggregation; no relaxation.", "affects_actual_dev_rows": 0, "priority": "PRESERVE"},
                {"id": "DT06_aggregate_documentation", "rule": "Label main aggregate counts as organizer-documented observation-window evidence without row-level onset timestamps; never claim independent timestamp verification.", "affects_actual_dev_rows": "all documented aggregates", "priority": "DOCUMENTATION"},
            ],
            "adb_notes": "Defensive correction must be separately authorized, versioned, tested, and should assess actual development feature changes before any deployment model use; this audit does not alter K03/K04.1a code or notebooks.",
        },
        "real_development_feature_impact_of_blank_timing_policy": actual["blank_timing_feature_dependence"],
        "recommendation": "Do not promote a temporal correction to principal status solely from synthetic vulnerability or blank-timing documentation ambiguity; schedule separately versioned defensive validation before any registry-specialist or new feature expansion.",
    }
    audit_md = f"""# M23.1 Temporal Integrity Forensic Audit

Status: **{temporal_registry['status']}** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `{context.config_sha}` · Experiment fingerprint `{context.fingerprint}`

## Scope and privacy
Source-level audit of accepted feature factories (M4/M5/M22 paths used by K03, K04.1a, M21.1, M22 B02_BURDEN, M23 V4_N07/V4_N08), main table and eight supplementary tables, synthetic adversarial fixtures, and aggregate-only development 974 diagnostics. No confirmation/hidden data, no new model training, no production modification. All committed figures aggregate-only.

## Actual authorized development findings
- Audited tables have **zero rows with day > 99**; longitudinal M4/M5 factories explicitly **reject Day 100+, blank observation days**, and include Day 99.
- Prior date fields silently mask `>99` to NaN in `_parse_day_prior`, but **associated class/setting/response/reason/location/residual fields are still aggregated from those rows**. This is a **synthetic implementation vulnerability** (future-start fixture changes accepted features), with **no actual `>99` row observed in authorized development**.
- **Blank timing dependency is an actual observed documentation ambiguity**: blank-start rows exist in PriorMED ({actual['supplementary_tables']['PriorMED'].get('blank_start_rows')}), PriorRAD ({actual['supplementary_tables']['PriorRAD'].get('blank_start_rows')}), PriorSUR ({actual['supplementary_tables']['PriorSUR'].get('blank_day_rows')}). Dropping blank-timing rows changes **{actual['blank_timing_feature_dependence']['transfer_features_affected']['changed_feature_count']} transfer features across {actual['blank_timing_feature_dependence']['transfer_features_affected']['changed_patient_count']} patients**, while compact clinical+ECOG features are unchanged ({actual['blank_timing_feature_dependence']['compact_features_affected']['changed_feature_count']} changed).
- `STAGEINITDAY` is accepted without an upper/future bound; a synthetic positive future value produces a negative elapsed feature. Actual development values are all negative (min {actual['raw_main_fields'].get('STAGEINITDAY', {}).get('min')}, max {actual['raw_main_fields'].get('STAGEINITDAY', {}).get('max')}).
- `CTCCOUNT`, `SAECOUNT`, CTC/SAE/MH/CM category counts are **documented observation-window aggregates** without row-level onset timestamps: classification `DOCUMENTED_OBSERVATION_WINDOW`, not independently timestamp-verified.
- ECG `QRSINTERV`/`PRINTERV` exist in registry raw ECG (dev supporting records: {actual['ecg_qrs_pr_support_dev_974'].get('QRSINTERV', {}).get('nonblank_records_dev')} / {actual['ecg_qrs_pr_support_dev_974'].get('PRINTERV', {}).get('nonblank_records_dev')}) but are excluded from accepted M5 ECG loading and notebooks; they remain prospective registry-only H5 subject to separate routing/temporal approval.
- ECG has blank-measurement rows with valid days ({actual['supplementary_tables']['ECG'].get('rows_all_blank_measurements')}); they are ignored for that measurement and do not fabricate values.

## Synthetic adversarial findings
Tests cover Day 99 acceptance; Day 100+ and blank-day rejection for all longitudinal tables; valid early treatment with masked late end (class preserved, duration/recency NaN, no extrapolation); future-start populated fields; future response/reason ambiguity; blank timing row contribution; STAGEINITDAY future value; conflicting duplicates (ambiguous -> NaN); row-order invariance; arbitrary ID relabeling; mixed missing modalities.

Synthetic vulnerabilities: {', '.join(adversarial['summary']['synthetic_vulnerabilities']) or 'none'}.
Documentation ambiguities: {', '.join(adversarial['summary']['documentation_ambiguities']) or 'none'}.

## Exposure distinction
| Category | Established? | Meaning |
|---|---|---|
| Actual authorized development future-information violation | **No** | No row >99 observed; no evidence of actual future feature contamination |
| Actual development blank-timing dependence | **Yes, documentation ambiguity** | blank-start prior rows contribute accepted prior features; timing availability by Day 99 cannot be independently proven from row date |
| Synthetic implementation vulnerability | **Yes** | future-start prior rows / STAGEINITDAY future value influence features after date masking or without bound validation |
| Unsupported trial-data hypothesis | Not evaluated | No confirmation/hidden access; no claim about inaccessible trial data construction |

## Defensive correction assessment
A separately versioned defensive validation policy is recommended (not implemented; no production code/notebook changes in M23.1): reject/quarantine prior rows with start/surgery day >99 before all associated aggregation; define explicit policy for blank prior start rows; treat prior response/reason as temporally ambiguous unless timing justified; enforce STAGEINITDAY bound; preserve strict longitudinal rejection; label aggregate counts as documented-window only. Actual development impact of prior blank-timing drop is reported in `m23_1_defensive_correction_assessment.json`. No material temporal-integrity correction is claimed as required in M23.1; no production change is made.

## Prior-treatment semantic categories (A–E)
| Category | Meaning | Current implementation | Classification / recommendation |
|---|---|---|---|
| A | Documented treatment began before landmark; unknown/masked end | class/setting preserved; end>99/blank masked; duration/recency NaN unless valid endpoint pair; no extrapolation | Legitimate historical information for class/setting; duration unavailable is not future contamination; preserve with defensive policy |
| B | Treatment began before landmark and continued beyond it | end>99 masked to NaN; class/setting retained; no fabricated end | Legitimate historical start; continuation beyond landmark not observed by Day 99 end field; do not extrapolate |
| C | Known start after Day 99 | tripwire: `_parse_day_prior` masks start to NaN, but row still contributes class/setting/response/reason/location/residual in downstream aggregation | Synthetic implementation vulnerability (`REQUIRES_DEFENSIVE_VALIDATION`; no actual dev `>99` row observed); defensive policy DT01 rejects/quarantines entire row |
| D | Unknown start / unknown provenance | start blank token `__BLANK__`; row still contributes features | Actual development documentation ambiguity (18 PriorMED/20 PriorRAD/5 PriorSUR blank timing rows; 30 transfer features/30 patients change if dropped); `DOCUMENTATION_PROCESS_DEPENDENT`/`TEMPORALLY_AMBIGUOUS`; policy DT02 explicit timing-unknown treatment needed |
| E | Response or discontinuation reason only available after Day 99 | PTMEDBRESP/PTMEDREAS have no associated date; currently aggregated from row even if start blank/>99 or end blank/>99 | `TEMPORALLY_AMBIGUOUS`; cannot establish Day-99 availability; policy DT03 excludes/labels unless timing justified |

## Files
- `reports/m23_1_temporal_integrity_registry.json`
- `reports/m23_1_adversarial_integrity_tests.json`
- `reports/m23_1_defensive_correction_assessment.json`
- `reports/m23_1_temporal_integrity_audit.md`
"""
    return temporal_registry, adversarial_report, correction, {
        "markdown": audit_md,
        "actual": actual,
        "adversarial": adversarial,
    }
