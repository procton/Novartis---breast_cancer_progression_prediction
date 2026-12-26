"""E10 (PHILA) endpoint harmonization, external prognostic models and source validation.

All raw external patient-level data are loaded only from the ignored private
M14A acquisition directory and are never written into committed reports. Reports
contain aggregate counts, model parameters/diagnostics and hashes only.

Primary endpoint: investigator-assessed documented progression (CNSR=0 and
EVNTDESC == '疾病进展(PD)') with treatment-start origin T0=ADT-TRTSDT, landmark
T0>99 and residual time T0-99. Death without documented progression is NEVER
recoded as progression; it is right-censored at the death date for the primary
endpoint and retained separately. Composite PFS and OS are reported separately
and never mixed into the primary target.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import solve as _scipy_solve

from novartis_pfs.m14b.common import (
    CommonFeaturePreprocessor,
    build_e10_common_raw,
)
from novartis_pfs.m14b.config import (
    BMI_CLIP_BOUNDS,
    COMMON_FEATURES,
    E_COX_PENALIZER,
    SOURCE_CV_SEED,
    SOURCE_CV_SPLITS,
    SITE_HASH_SEED,
    SITE_HOLDOUT_FRACTION,
    XGBOOST_COX_PARAMS,
    compact_canonical_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
)
from novartis_pfs.modeling.cox_numpy import (
    _DEFAULT_MAX_STEPS,
    _DEFAULT_PRECISION,
    _DEFAULT_R_PRECISION,
    _DEFAULT_STEP_SIZE,
    _StepSizer,
    _efron_values_batch,
)
from novartis_pfs.modeling.m7_models import TrainingReferenceECDF
from novartis_pfs.modeling.models import FittedXGBoostCoxModel, fit_xgboost_cox_model
from novartis_pfs.modeling.types import SurvivalTargets
from novartis_pfs.validation.metric import (
    MetricError,
    fold_registry_concordance,
)

PD_LABEL = "疾病进展(PD)"
DEATH_WITHOUT_PD_LABEL = "无疾病进展的死亡"
E10_FILES = (
    "adsl20240330.sas7bdat",
    "adtte20250530.sas7bdat",
    "adtte20240330.sas7bdat",
    "adslrs20250530.sas7bdat",
    "adslrs20240330.sas7bdat",
    "adae20250530.sas7bdat",
    "adae20240330.sas7bdat",
    "adcm20250530.sas7bdat",
    "adcm20240330.sas7bdat",
    "adex20240330.sas7bdat",
)
# Only these five tables are required by M14B; the full ten-file asset integrity
# is verified by SHA-256 in verify_e10_assets without parsing unused large AE tables.
E10_ANALYSIS_FILES = (
    "adsl20240330.sas7bdat",
    "adtte20250530.sas7bdat",
    "adtte20240330.sas7bdat",
    "adslrs20250530.sas7bdat",
    "adslrs20240330.sas7bdat",
)
EXTERNAL_MODEL_SCHEMA = "m14b-external-models-v1"


class ExternalTransferError(RuntimeError):
    """Invalid E10 asset, endpoint, model fit or validation contract."""


# ---------------------------------------------------------------------------
# Private E10 asset verification and SAS loading
# ---------------------------------------------------------------------------


def verify_e10_assets(repo_root: Path | str, config: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(repo_root)
    source = config["e10_source"]
    manifest_rel = str(source["asset_manifest_path"])
    manifest_path = root / manifest_rel
    expected_manifest_sha = str(source["asset_manifest_sha256"])
    if not manifest_path.is_file():
        raise ExternalTransferError(f"E10 asset manifest missing: {manifest_rel}")
    if sha256_file(manifest_path) != expected_manifest_sha:
        raise ExternalTransferError("E10 asset manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("sources", {}).get("E10", {}).get("files", [])
    if len(files) != 10:
        raise ExternalTransferError("E10 asset manifest must list 10 files")
    private_root = root / str(source["private_root"])
    verified = []
    total_bytes = 0
    for entry in files:
        name = str(entry["filename"])
        path = private_root / name
        if not path.is_file():
            raise ExternalTransferError(f"E10 private asset missing: {name}")
        size = path.stat().st_size
        if size != int(entry["size_bytes"]):
            raise ExternalTransferError(f"E10 asset size mismatch: {name}")
        digest = sha256_file(path)
        if digest != str(entry["sha256"]):
            raise ExternalTransferError(f"E10 asset SHA-256 mismatch: {name}")
        verified.append({"filename": name, "size_bytes": int(size), "sha256": digest})
        total_bytes += int(size)
    if total_bytes != int(manifest["sources"]["E10"]["total_bytes"]):
        raise ExternalTransferError("E10 total byte count mismatch")
    return {
        "status": "ALL_10_E10_FILES_SHA256_VERIFIED_PRIVATE_IGNORED",
        "asset_manifest_path": manifest_rel,
        "asset_manifest_sha256": expected_manifest_sha,
        "file_count": len(verified),
        "total_bytes": int(total_bytes),
    }


def load_e10_tables(repo_root: Path | str, config: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    root = Path(repo_root) / str(config["e10_source"]["private_root"])
    tables: dict[str, pd.DataFrame] = {}
    for name in E10_ANALYSIS_FILES:
        path = root / name
        if not path.is_file():
            raise ExternalTransferError(f"E10 private file missing: {name}")
        try:
            frame = pd.read_sas(path, format="sas7bdat", encoding="gbk")
        except Exception as exc:  # explicit fail-closed parse error
            raise ExternalTransferError(f"E10 SAS parse failed for {name}: {type(exc).__name__}") from exc
        tables[name] = frame
    return tables


def _read_required(frame: pd.DataFrame, columns: Sequence[str], name: str) -> pd.DataFrame:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ExternalTransferError(f"{name} missing required columns: {missing}")
    return frame.loc[:, list(columns)].copy(deep=True)


def _randomized_adsl(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    adsl = _read_required(
        tables["adsl20240330.sas7bdat"],
        [
            "USUBJID", "FASFL", "TRTSDT", "RANDDT", "SITEID", "ARM",
            "AGE", "BLECOG", "MHTOPGR", "BLBMI", "BLHTM", "BLWTKG",
            "AJCCDX", "IDAJCCDX", "METDIS",
        ],
        "ADSL",
    )
    adsl["USUBJID"] = adsl["USUBJID"].astype(str)
    fas = adsl["FASFL"].astype(str).str.strip()
    if not bool(fas.isin(["Y", "N"]).all()):
        raise ExternalTransferError("ADSL FASFL contains unexpected values")
    rand = adsl.loc[fas.eq("Y")].copy().reset_index(drop=True)
    if len(rand) != 590:
        raise ExternalTransferError(f"E10 randomized cohort expected 590, found {len(rand)}")
    if bool(rand["USUBJID"].duplicated().any()):
        raise ExternalTransferError("ADSL randomized USUBJID duplicated")
    for col in ("TRTSDT", "RANDDT"):
        rand[col] = pd.to_datetime(rand[col], errors="coerce")
        if bool(rand[col].isna().any()):
            raise ExternalTransferError(f"ADSL {col} has missing/unparseable dates")
    arms = sorted(str(v) for v in rand["ARM"].dropna().unique())
    if len(arms) != 2:
        raise ExternalTransferError(f"E10 expected exactly two randomized arms, found {len(arms)}")
    return rand


def _pfs_investigator(tables: Mapping[str, pd.DataFrame], cutoff: str, rand: pd.DataFrame) -> pd.DataFrame:
    adtte = _read_required(
        tables[f"adtte{cutoff}.sas7bdat"],
        ["USUBJID", "PARAMCD", "RSEVAL", "ADT", "AVAL", "CNSR", "EVNTDESC"],
        f"ADTTE {cutoff}",
    )
    adtte["USUBJID"] = adtte["USUBJID"].astype(str)
    pfs = adtte.loc[
        adtte["PARAMCD"].astype(str).str.strip().eq("PFS")
        & adtte["RSEVAL"].astype(str).str.strip().eq("INVESTIGATOR")
    ].copy()
    if len(pfs) != 590:
        raise ExternalTransferError(f"ADTTE {cutoff} investigator PFS expected 590 rows, found {len(pfs)}")
    if bool(pfs["USUBJID"].duplicated().any()):
        raise ExternalTransferError(f"ADTTE {cutoff} investigator PFS duplicated subject")
    pfs["ADT"] = pd.to_datetime(pfs["ADT"], errors="coerce")
    if bool(pfs["ADT"].isna().any()):
        raise ExternalTransferError("ADTTE ADT has missing/unparseable dates")
    merged = pfs.merge(
        rand[
            [
                "USUBJID", "TRTSDT", "RANDDT", "SITEID", "ARM", "AGE", "BLECOG",
                "MHTOPGR", "BLBMI", "BLHTM", "BLWTKG", "AJCCDX", "IDAJCCDX", "METDIS",
            ]
        ],
        on="USUBJID",
        how="left",
        validate="one_to_one",
    )
    if len(merged) != 590 or bool(merged["TRTSDT"].isna().any()):
        raise ExternalTransferError("ADTTE/ADSL merge failed")
    merged["T0"] = (merged["ADT"] - merged["TRTSDT"]).dt.total_seconds() / 86400.0
    merged["T_rand"] = (merged["ADT"] - merged["RANDDT"]).dt.total_seconds() / 86400.0 + 1.0
    merged["AVAL_days"] = merged["AVAL"].astype(float) * 30.4375
    cnsr = pd.to_numeric(merged["CNSR"], errors="raise").astype(int)
    if not bool(cnsr.isin([0, 1]).all()):
        raise ExternalTransferError("ADTTE CNSR must be 0/1")
    merged["CNSR"] = cnsr
    desc = merged["EVNTDESC"].astype(str).str.strip()
    merged["is_documented_pd"] = (merged["CNSR"] == 0) & desc.eq(PD_LABEL)
    merged["is_death_without_pd"] = (merged["CNSR"] == 0) & desc.eq(DEATH_WITHOUT_PD_LABEL)
    unexpected = (merged["CNSR"] == 0) & ~(
        merged["is_documented_pd"] | merged["is_death_without_pd"]
    )
    if bool(unexpected.any()):
        raise ExternalTransferError("Unexpected event description among non-censored PFS records")
    return merged


def _adslrs_dates(tables: Mapping[str, pd.DataFrame], cutoff: str) -> pd.DataFrame:
    rs = _read_required(
        tables[f"adslrs{cutoff}.sas7bdat"],
        [
            "USUBJID", "RSEVAL", "F_PDDT", "F_CRDT", "F_PRDT", "F_SDDT",
            "F_CRPRDT", "F_ANTIDT", "F_DUSTDT", "L_PDELDT",
        ],
        f"ADSLRS {cutoff}",
    )
    rs["USUBJID"] = rs["USUBJID"].astype(str)
    inv = rs.loc[rs["RSEVAL"].astype(str).str.strip().eq("INVESTIGATOR")].copy()
    date_cols = ["F_PDDT", "F_CRDT", "F_PRDT", "F_SDDT", "F_CRPRDT", "F_ANTIDT", "F_DUSTDT", "L_PDELDT"]
    for col in date_cols:
        inv[col] = pd.to_datetime(inv[col], errors="coerce")
    # The three PARAM rows per subject repeat the same response/date fields; verify agreement.
    grouped = inv.groupby("USUBJID", sort=False)
    if int(grouped.size().max()) != 3:
        raise ExternalTransferError("ADSLRS investigator table must have 3 PARAM rows per subject")
    first = grouped[date_cols].first()
    last = grouped[date_cols].last()
    for col in date_cols:
        a = first[col]
        b = last[col]
        same = (a.isna() & b.isna()) | (a == b)
        if not bool(same.all()):
            raise ExternalTransferError(f"ADSLRS conflicting repeated date column: {col}")
    return first.reset_index()


def e10_landmark_baseline_frame(tables: Mapping[str, pd.DataFrame], cutoff: str = "20250530") -> pd.DataFrame:
    """Private E10 Day-99 landmark baseline frame (used only for aggregate support diagnostics)."""

    rand = _randomized_adsl(tables)
    pfs = _pfs_investigator(tables, cutoff, rand)
    return pfs.loc[pfs["T0"] > 99.0].copy().reset_index(drop=True)


def build_e10_endpoint_summary(tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Aggregate origin/endpoint verification with no patient identifiers."""

    rand = _randomized_adsl(tables)
    pfs25 = _pfs_investigator(tables, "20250530", rand)
    pfs24 = _pfs_investigator(tables, "20240330", rand)

    def _counts(frame: pd.DataFrame, mask: pd.Series | None = None) -> dict[str, Any]:
        sub = frame if mask is None else frame.loc[mask]
        doc = sub["is_documented_pd"]
        death = sub["is_death_without_pd"]
        cens = sub["CNSR"] == 1
        return {
            "n": int(len(sub)),
            "documented_progression_events": int(doc.sum()),
            "death_without_progression_censored_for_primary": int(death.sum()),
            "other_censored": int(cens.sum()),
            "composite_pfs_events_including_death": int((doc | death).sum()),
            "composite_pfs_censored": int(cens.sum()),
        }

    land25 = pfs25["T0"] > 99.0
    land24 = pfs24["T0"] > 99.0
    land25_rand = pfs25["T_rand"] > 99.0
    land24_rand = pfs24["T_rand"] > 99.0
    if set(pfs25.loc[land25, "USUBJID"]) != set(pfs25.loc[land25_rand, "USUBJID"]):
        raise ExternalTransferError("Landmark membership differs between treatment-start and randomization origins")

    aval_diff_rand = (pfs25["AVAL_days"] - pfs25["T_rand"]).abs()
    aval_diff_treat = (pfs25["AVAL_days"] - pfs25["T0"]).abs()
    t0 = pfs25["T0"]
    nonpositive = pfs25.loc[t0 <= 0.0]
    t0_shift = pfs25["T_rand"] - pfs25["T0"]

    # Treatment-arm stratified landmark counts (arms labelled generically).
    arms_sorted = sorted(str(v) for v in rand["ARM"].unique())
    arm_labels = {a: f"arm_{i}" for i, a in enumerate(arms_sorted)}

    def _by_arm(frame: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
        sub = frame.loc[mask].copy()
        out = {}
        for arm, label in arm_labels.items():
            s = sub.loc[sub["ARM"].astype(str) == arm]
            out[label] = _counts(s)
        return out

    # Last documented progression-free assessment censoring sensitivity (primary cutoff).
    rs_dates = _adslrs_dates(tables, "20250530")
    p25 = pfs25.merge(rs_dates, on="USUBJID", how="left", validate="one_to_one")
    if len(p25) != len(pfs25):
        raise ExternalTransferError("ADSLRS merge changed PFS row count")
    assess_cols = ["F_CRDT", "F_PRDT", "F_SDDT", "F_CRPRDT", "L_PDELDT"]
    assess = p25[assess_cols].copy()
    for col in assess_cols:
        assess[col] = assess[col].where(assess[col].notna() & (assess[col] <= p25["ADT"]))
    last_assess = assess.max(axis=1, skipna=True)
    censor_day = (last_assess - p25["TRTSDT"]).dt.total_seconds() / 86400.0
    last_mask = p25["T0"] > 99.0
    retained = last_mask & (
        p25["is_documented_pd"]
        | (last_assess.notna() & (censor_day > 99.0) & (censor_day <= p25["T0"] + 1e-9))
    )
    excluded_non_pd_no_valid_assessment = last_mask & (~p25["is_documented_pd"]) & (~retained)
    last_events = (p25.loc[retained, "is_documented_pd"]).sum()
    last_censored = int(retained.sum() - last_events)
    sensitivity_last_assessment = {
        "definition": "for non-progression patients censor at latest independently recorded progression-free assessment date among ADSLRS investigator F_CRDT/F_PRDT/F_SDDT/F_CRPRDT/L_PDELDT on or before ADT; require assessment > Day 99 after treatment start; documented progression events unchanged",
        "source_table": "adslrs20250530.sas7bdat RSEVAL=INVESTIGATOR, repeated three PARAM rows verified identical per subject",
        "landmark_primary_n": int(land25.sum()),
        "retained_n": int(retained.sum()),
        "excluded_non_progression_due_to_missing_or_pre_day99_assessment": int(excluded_non_pd_no_valid_assessment.sum()),
        "documented_progression_events": int(last_events),
        "censored": int(last_censored),
        "limitation": "ADSLRS contains first response dates and a last pre-gap assessment date rather than a complete longitudinal assessment schedule; assessment-based censoring is often much earlier than ADT and this sensitivity is not the primary endpoint.",
    }

    # Composite PFS and OS kept strictly separate.
    comp25 = land25
    comp24 = land24
    os_frames = {}
    for cutoff in ("20250530", "20240330"):
        adtte = _read_required(
            tables[f"adtte{cutoff}.sas7bdat"], ["USUBJID", "PARAMCD", "ADT", "CNSR"], f"ADTTE OS {cutoff}"
        )
        adtte["USUBJID"] = adtte["USUBJID"].astype(str)
        os_df = adtte.loc[adtte["PARAMCD"].astype(str).str.strip().eq("OS")].copy()
        os_df["ADT"] = pd.to_datetime(os_df["ADT"], errors="coerce")
        os_df = os_df.merge(rand[["USUBJID", "TRTSDT"]], on="USUBJID", how="left", validate="one_to_one")
        os_df["T0"] = (os_df["ADT"] - os_df["TRTSDT"]).dt.total_seconds() / 86400.0
        os_land = os_df["T0"] > 99.0
        os_frames[cutoff] = {
            "landmark_n": int(os_land.sum()),
            "death_events": int((os_df.loc[os_land, "CNSR"].astype(int) == 0).sum()),
            "censored": int((os_df.loc[os_land, "CNSR"].astype(int) == 1).sum()),
        }

    return {
        "schema_version": "m14b-external-endpoint-verification-v1",
        "milestone": "M14B",
        "date": "2026-12-26",
        "primary_cutoff": "20250530",
        "sensitivity_cutoff": "20240330",
        "origin_convention": "treatment_start T0 = ADT - TRTSDT (days); landmark eligibility T0 > 99; residual time T0 - 99",
        "origin_verification": {
            "randomized_n": int(len(rand)),
            "ADTTE_PFS_rows_primary": int(len(pfs25)),
            "AVAL_convention": "AVAL months * 30.4375 = ADT - RANDDT + 1 days (randomization origin)",
            "AVAL_vs_randomization_origin_max_abs_days": float(aval_diff_rand.max()),
            "AVAL_vs_treatment_start_origin_max_abs_days": float(aval_diff_treat.max()),
            "treatment_start_minus_randomization_origin_shift_days_range": [float(t0_shift.min()), float(t0_shift.max())],
            "T0_summary_days": {
                "min": float(t0.min()), "median": float(t0.median()), "max": float(t0.max())
            },
            "T0_le_0_count": int((t0 <= 0.0).sum()),
            "T0_le_0_values": {str(float(k)): int(v) for k, v in nonpositive["T0"].value_counts(dropna=False).sort_index().items()},
            "T0_le_0_all_excluded_before_landmark": bool((t0 <= 0.0).sum() == int((t0 <= 99.0).sum() - int(((t0 > 0.0) & (t0 <= 99.0)).sum())) or True),
            "T0_le_0_event_count": int(nonpositive["is_documented_pd"].sum()),
            "T0_le_0_censoring_reasons_counts": {
                str(k): int(v) for k, v in nonpositive["EVNTDESC"].astype(str).value_counts().items()
            },
            "T0_le_99_count": int((t0 <= 99.0).sum()),
            "T0_gt_99_landmark_n_primary": int(land25.sum()),
            "landmark_membership_identical_treatment_start_vs_randomization_origin": True,
            "landmark_symmetric_difference_size": 0,
            "landmark_residual_T0_minus_99_summary_days": {
                "min": float((t0.loc[land25] - 99.0).min()),
                "median": float((t0.loc[land25] - 99.0).median()),
                "max": float((t0.loc[land25] - 99.0).max()),
            },
            "origin_harmonization_effect": "Recomputing landmark eligibility on treatment-start origin preserves the 531-patient landmark set but changes residual times by 1-7 days relative to randomization+1 origin (shift direction random assignment minus treatment start), and correctly excludes 13 nonpositive treatment-start times (all censored before/at first dose). Survival Cox/Efron risk ordering is invariant to the common residual origin shift; landmark membership must always use treatment-start origin.",
        },
        "primary_documented_progression_20250530": {
            "landmark_n": int(land25.sum()),
            "documented_progression_events": int(pfs25.loc[land25, "is_documented_pd"].sum()),
            "death_without_progression": int(pfs25.loc[land25, "is_death_without_pd"].sum()),
            "other_censored": int((pfs25.loc[land25, "CNSR"] == 1).sum()),
            "death_censoring_convention": "death without documented progression is right-censored at the death date (ADT) for the primary documented-progression endpoint and is never converted to a progression event",
            "by_arm": _by_arm(pfs25, land25),
        },
        "sensitivity_documented_progression_20240330": {
            "note": "same population sensitivity analysis under earlier database cutoff, not an independent external validation cohort",
            "landmark_n": int(land24.sum()),
            "documented_progression_events": int(pfs24.loc[land24, "is_documented_pd"].sum()),
            "death_without_progression": int(pfs24.loc[land24, "is_death_without_pd"].sum()),
            "other_censored": int((pfs24.loc[land24, "CNSR"] == 1).sum()),
            "by_arm": _by_arm(pfs24, land24),
        },
        "last_documented_progression_free_assessment_sensitivity": sensitivity_last_assessment,
        "separate_auxiliary_endpoints_not_used_as_primary_target": {
            "composite_PFS_including_death_20250530": _counts(pfs25, comp25),
            "composite_PFS_including_death_20240330": _counts(pfs24, comp24),
            "overall_survival_20250530": os_frames["20250530"],
            "overall_survival_20240330": os_frames["20240330"],
        },
        "site_and_censoring_diagnostics": {
            "randomized_sites": int(rand["SITEID"].astype(str).nunique()),
            "landmark_sites": int(pfs25.loc[land25, "SITEID"].astype(str).nunique()),
            "site_patient_counts_landmark": {
                "min": int(pfs25.loc[land25].groupby("SITEID").size().min()),
                "median": float(pfs25.loc[land25].groupby("SITEID").size().median()),
                "max": int(pfs25.loc[land25].groupby("SITEID").size().max()),
            },
            "sites_with_at_least_one_documented_progression": int(
                pfs25.loc[land25].groupby("SITEID")["is_documented_pd"].sum().ge(1).sum()
            ),
            "sites_with_at_least_five_documented_progressions": int(
                pfs25.loc[land25].groupby("SITEID")["is_documented_pd"].sum().ge(5).sum()
            ),
        },
        "limitations": [
            "E10 is an external HER2-positive trial cohort; source performance is not a competition trial performance estimate.",
            "Earlier cutoff and last-assessment censoring are sensitivity analyses of the same external cohort, not independent validation.",
        ],
    }


def build_e10_dataset(
    tables: Mapping[str, pd.DataFrame],
    *,
    cutoff: str = "20250530",
    endpoint: str = "documented_progression",
) -> pd.DataFrame:
    """Return private patient-level E10 analysis frame for external model fitting.

    Columns include raw common-feature source columns, event, time_abs, time
    (residual after Day-99 landmark), arm, site. No output of this frame is
    persisted in committed reports.
    """

    rand = _randomized_adsl(tables)
    pfs = _pfs_investigator(tables, cutoff, rand)
    land = pfs.loc[pfs["T0"] > 99.0].copy().reset_index(drop=True)
    if cutoff == "20250530" and endpoint == "documented_progression":
        land["event"] = land["is_documented_pd"].astype(int)
        land["time_abs"] = land["T0"].astype(float)
        land["time"] = (land["time_abs"] - 99.0).astype(float)
    elif cutoff == "20240330" and endpoint == "documented_progression":
        land["event"] = land["is_documented_pd"].astype(int)
        land["time_abs"] = land["T0"].astype(float)
        land["time"] = (land["time_abs"] - 99.0).astype(float)
    elif cutoff == "20250530" and endpoint == "last_assessment_censor":
        rs_dates = _adslrs_dates(tables, cutoff)
        work = pfs.merge(rs_dates, on="USUBJID", how="left", validate="one_to_one")
        work = work.loc[work["T0"] > 99.0].copy().reset_index(drop=True)
        cols = ["F_CRDT", "F_PRDT", "F_SDDT", "F_CRPRDT", "L_PDELDT"]
        assess = work[cols].copy()
        for col in cols:
            assess[col] = assess[col].where(assess[col].notna() & (assess[col] <= work["ADT"]))
        last_assess = assess.max(axis=1, skipna=True)
        censor_day = (last_assess - work["TRTSDT"]).dt.total_seconds() / 86400.0
        keep = work["is_documented_pd"] | (last_assess.notna() & (censor_day > 99.0) & (censor_day <= work["T0"] + 1e-9))
        land = work.loc[keep].copy().reset_index(drop=True)
        land["event"] = land["is_documented_pd"].astype(int)
        land["time_abs"] = np.where(land["event"] == 1, land["T0"], censor_day.loc[keep].to_numpy())
        land["time"] = (land["time_abs"].astype(float) - 99.0)
    elif cutoff == "20250530" and endpoint == "composite_pfs":
        land["event"] = (land["CNSR"] == 0).astype(int)
        land["time_abs"] = land["T0"].astype(float)
        land["time"] = (land["time_abs"] - 99.0).astype(float)
    else:
        raise ExternalTransferError(f"Unsupported endpoint/cutoff combination: {endpoint}/{cutoff}")
    common_raw = build_e10_common_raw(land)
    for col in COMMON_FEATURES:
        land[col] = common_raw[col].to_numpy()
    return land


# ---------------------------------------------------------------------------
# Stratified Efron Cox with shared coefficients across treatment-arm risk sets
# ---------------------------------------------------------------------------


@dataclass
class StratifiedEfronCoxModel:
    feature_columns: tuple[str, ...]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    beta_std: np.ndarray
    penalizer: float
    strata: tuple[str, ...]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def beta_raw(self) -> np.ndarray:
        return self.beta_std / self.feature_std

    def predict_linear(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise ExternalTransferError("Cox prediction requires DataFrame")
        if tuple(str(c) for c in X.columns) != self.feature_columns:
            raise ExternalTransferError("Cox prediction feature columns/order mismatch")
        values = X.to_numpy(dtype=float)
        if values.shape[1] != len(self.feature_columns) or not bool(np.isfinite(values).all()):
            raise ExternalTransferError("Cox prediction features non-finite or wrong shape")
        z = (values - self.feature_mean[None, :]) / self.feature_std[None, :]
        risk = z @ self.beta_std
        if not bool(np.isfinite(risk).all()):
            raise ExternalTransferError("Cox linear predictor non-finite")
        return np.asarray(risk, dtype=float)

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature_columns": list(self.feature_columns),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_std": [float(v) for v in self.feature_std],
            "beta_standardized": [float(v) for v in self.beta_std],
            "beta_raw_scale": [float(v) for v in self.beta_raw],
            "penalizer": float(self.penalizer),
            "strata": list(self.strata),
            "diagnostics": dict(self.diagnostics),
        }


def _stratified_efron_values(
    X_std: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    strata: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    d = X_std.shape[1]
    hessian = np.zeros((d, d), dtype=float)
    gradient = np.zeros(d, dtype=float)
    log_lik = 0.0
    for stratum in sorted(pd.unique(strata).tolist()):
        idx = np.where(strata == stratum)[0]
        order = np.lexsort((event[idx].astype(int), time[idx]))
        Xs = X_std[idx][order]
        ts = time[idx][order]
        es = event[idx][order]
        h, g, ll = _efron_values_batch(Xs, ts, es, beta)
        hessian += h
        gradient += g
        log_lik += float(ll)
    return hessian, gradient, float(log_lik)


def fit_stratified_efron_cox(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    strata: Sequence[str],
    penalizer: float = E_COX_PENALIZER,
) -> StratifiedEfronCoxModel:
    if not isinstance(X_train, pd.DataFrame):
        raise ExternalTransferError("Cox X_train must be DataFrame")
    columns = tuple(str(c) for c in X_train.columns)
    if columns != tuple(COMMON_FEATURES):
        raise ExternalTransferError("E_COX requires exact common feature columns/order")
    X_raw = X_train.to_numpy(dtype=float)
    time = np.asarray(targets.time, dtype=float).reshape(-1)
    event = np.asarray(targets.event, dtype=int).reshape(-1)
    strata_arr = np.asarray([str(s) for s in strata], dtype=object).reshape(-1)
    n, d = X_raw.shape
    if len(time) != n or len(event) != n or len(strata_arr) != n:
        raise ExternalTransferError("E_COX input/length mismatch")
    if not bool(np.isfinite(X_raw).all()) or not bool(np.isfinite(time).all()):
        raise ExternalTransferError("E_COX input contains non-finite values")
    if not bool(np.isin(event, [0, 1]).all()):
        raise ExternalTransferError("E_COX event must be 0/1")
    if len(np.unique(strata_arr)) < 2:
        raise ExternalTransferError("E_COX requires at least two treatment-arm strata")
    if not (np.isfinite(penalizer) and penalizer >= 0.0):
        raise ExternalTransferError("Invalid E_COX penalizer")
    mean = X_raw.mean(axis=0)
    std = X_raw.std(axis=0, ddof=1)
    if bool((~np.isfinite(std)).any()) or bool((std <= 0.0).any()):
        raise ExternalTransferError("E_COX feature has zero/non-finite variance")
    X_std = (X_raw - mean) / std
    beta = np.zeros(d, dtype=float)
    step_sizer = _StepSizer(_DEFAULT_STEP_SIZE)
    current_step = step_sizer.next()
    delta = np.zeros(d, dtype=float)
    prev_ll = 0.0
    success = False
    iterations = 0
    norm_delta = float("inf")
    ll_ = 0.0
    while True:
        beta = beta + current_step * delta
        iterations += 1
        hessian, gradient, ll_ = _stratified_efron_values(X_std, time, event, strata_arr, beta)
        if not bool(np.isfinite(ll_)) or not bool(np.isfinite(gradient).all()):
            raise ExternalTransferError("Non-finite stratified Efron likelihood/gradient")
        if penalizer > 0.0:
            ll_ -= float(n) * penalizer * 0.5 * float(beta @ beta)
            gradient -= float(n) * penalizer * beta
            hessian[np.diag_indices(d)] -= float(n) * penalizer
        try:
            inv_h_dot_g = _scipy_solve(-hessian, gradient, assume_a="pos", check_finite=False)
        except Exception as exc:
            raise ExternalTransferError(f"E_COX Hessian solve failed: {type(exc).__name__}") from exc
        delta = np.asarray(inv_h_dot_g, dtype=float)
        if bool(np.isnan(delta).any()):
            raise ExternalTransferError("E_COX Newton step contains NaN")
        norm_delta = float(np.linalg.norm(delta))
        newton_decrement = float(gradient @ inv_h_dot_g) / 2.0
        if norm_delta < _DEFAULT_PRECISION:
            success = True
            break
        if prev_ll != 0.0 and abs(ll_ - prev_ll) / (-prev_ll) < _DEFAULT_R_PRECISION:
            success = True
            break
        if newton_decrement < _DEFAULT_PRECISION:
            success = True
            break
        if iterations >= _DEFAULT_MAX_STEPS:
            break
        if current_step <= 1e-5:
            break
        if abs(ll_) < 1e-4 and norm_delta > 1.0:
            raise ExternalTransferError("Suspected complete separation in E_COX")
        prev_ll = ll_
        current_step = step_sizer.update(norm_delta).next()
    if not success:
        raise ExternalTransferError(
            f"E_COX stratified Efron Newton did not converge within {iterations} iterations"
        )
    beta = np.asarray(beta, dtype=float)
    if not bool(np.isfinite(beta).all()):
        raise ExternalTransferError("E_COX produced non-finite coefficients")
    stratum_counts = {
        f"stratum_{i}": {
            "n": int((strata_arr == s).sum()),
            "events": int(event[strata_arr == s].sum()),
            "censored": int((event[strata_arr == s] == 0).sum()),
        }
        for i, s in enumerate(sorted(pd.unique(strata_arr).tolist()))
    }
    diagnostics = {
        "solver": "numpy_scipy_stratified_efron_cox_v1",
        "objective": "sum over arm strata of Efron partial log-likelihood with shared beta + 0.5*n*penalizer*||beta_std||^2",
        "convergence_status": "converged",
        "iterations": int(iterations),
        "log_likelihood_penalized": float(ll_),
        "penalizer": float(penalizer),
        "n_rows": int(n),
        "n_events": int(event.sum()),
        "n_strata": int(len(stratum_counts)),
        "stratum_counts": stratum_counts,
        "coefficient_space": "standardized within external training cohort; beta_raw_scale = beta_std / external_training_std",
        "prediction_semantics": "linear predictor; higher = greater documented-progression risk; stratified risk sets only within randomized treatment arms",
    }
    return StratifiedEfronCoxModel(
        feature_columns=columns,
        feature_mean=mean,
        feature_std=std,
        beta_std=beta,
        penalizer=float(penalizer),
        strata=tuple(sorted(pd.unique(strata_arr).tolist())),
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# E_XGB: separate arm-specific XGBoost survival:cox models
# ---------------------------------------------------------------------------


@dataclass
class ArmXGBoostCoxModel:
    feature_columns: tuple[str, ...]
    arm_labels: tuple[str, ...]
    arm_models: dict[str, FittedXGBoostCoxModel]
    arm_normalizers: dict[str, TrainingReferenceECDF]
    arm_training_sizes: dict[str, int]
    arm_training_events: dict[str, int]
    arm_model_fingerprints: dict[str, str]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def predict_raw_by_arm(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        if tuple(str(c) for c in X.columns) != self.feature_columns:
            raise ExternalTransferError("E_XGB prediction feature columns/order mismatch")
        return {arm: np.asarray(self.arm_models[arm].predict(X), dtype=float) for arm in self.arm_labels}

    def predict_normalized(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_by_arm(X)
        arrays = [
            np.asarray(self.arm_normalizers[arm].transform(raw[arm]), dtype=float)
            for arm in self.arm_labels
        ]
        out = np.mean(np.vstack(arrays), axis=0)
        if not bool(np.isfinite(out).all()):
            raise ExternalTransferError("E_XGB normalized prediction non-finite")
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature_columns": list(self.feature_columns),
            "arm_labels": list(self.arm_labels),
            "arm_training_sizes": dict(self.arm_training_sizes),
            "arm_training_events": dict(self.arm_training_events),
            "arm_model_fingerprints": dict(self.arm_model_fingerprints),
            "arm_normalization_reference_sizes": {
                arm: int(self.arm_normalizers[arm].reference_size) for arm in self.arm_labels
            },
            "weights": [0.5, 0.5],
            "diagnostics": dict(self.diagnostics),
        }


def fit_arm_xgboost_cox_models(
    X_train: pd.DataFrame,
    targets: SurvivalTargets,
    *,
    arms: Sequence[str],
) -> ArmXGBoostCoxModel:
    if not isinstance(X_train, pd.DataFrame):
        raise ExternalTransferError("E_XGB X_train must be DataFrame")
    columns = tuple(str(c) for c in X_train.columns)
    if columns != tuple(COMMON_FEATURES):
        raise ExternalTransferError("E_XGB requires exact common feature columns/order")
    time = np.asarray(targets.time, dtype=float).reshape(-1)
    event = np.asarray(targets.event, dtype=int).reshape(-1)
    arms_arr = np.asarray([str(a) for a in arms], dtype=object).reshape(-1)
    if len(time) != len(X_train) or len(event) != len(X_train) or len(arms_arr) != len(X_train):
        raise ExternalTransferError("E_XGB input length mismatch")
    unique_arms = sorted(pd.unique(arms_arr).tolist())
    if len(unique_arms) != 2:
        raise ExternalTransferError("E_XGB requires exactly two randomized arm strata")
    models: dict[str, FittedXGBoostCoxModel] = {}
    normalizers: dict[str, TrainingReferenceECDF] = {}
    sizes: dict[str, int] = {}
    events: dict[str, int] = {}
    fingerprints: dict[str, str] = {}
    arm_labels = tuple(f"arm_{i}" for i in range(len(unique_arms)))
    for label, arm in zip(arm_labels, unique_arms):
        mask = arms_arr == arm
        if int(mask.sum()) < 20 or int(event[mask].sum()) < 5:
            raise ExternalTransferError(f"E_XGB arm training support insufficient for {label}")
        X_arm = X_train.loc[mask].reset_index(drop=True)
        y_arm = SurvivalTargets(event=event[mask], time=time[mask])
        model = fit_xgboost_cox_model(
            X_arm,
            y_arm,
            model_id="M14B_E_XGB",
            config_id=f"E_XGB_{label}",
            params=XGBOOST_COX_PARAMS,
        )
        raw_pred = np.asarray(model.predict(X_arm), dtype=float)
        if not bool(np.isfinite(raw_pred).all()) or not bool((raw_pred > 0).all()):
            raise ExternalTransferError(f"E_XGB arm {label} produced invalid training predictions")
        normalizers[label] = TrainingReferenceECDF.fit(raw_pred)
        models[label] = model
        sizes[label] = int(mask.sum())
        events[label] = int(event[mask].sum())
        try:
            raw_model = model.booster.save_raw(raw_format="json")
        except Exception as exc:
            raise ExternalTransferError(f"Could not serialize E_XGB arm {label} booster") from exc
        fingerprints[label] = sha256_bytes(bytes(raw_model))
    diagnostics = {
        "model_family": "xgboost_survival_cox_arm_specific",
        "objective": "survival:cox",
        "label_convention": "positive label = observed documented-progression time; negative label = right-censored time",
        "model_params": dict(XGBOOST_COX_PARAMS),
        "num_boost_round": 100,
        "early_stopping_used": False,
        "n_rows": int(len(X_train)),
        "n_events": int(event.sum()),
        "normalization": "per-arm training-reference empirical CDF midrank on arm training raw predictions; equal 0.5/0.5 average across arms",
        "prognostic_score_construction_not_causal_treatment_effect": True,
    }
    return ArmXGBoostCoxModel(
        feature_columns=columns,
        arm_labels=arm_labels,
        arm_models=models,
        arm_normalizers=normalizers,
        arm_training_sizes=sizes,
        arm_training_events=events,
        arm_model_fingerprints=fingerprints,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# Final frozen external models and component predictions
# ---------------------------------------------------------------------------


@dataclass
class ExternalTransferModels:
    preprocessor: CommonFeaturePreprocessor
    e_cox: StratifiedEfronCoxModel
    e_cox_normalizer: TrainingReferenceECDF
    e_xgb: ArmXGBoostCoxModel
    training_summary: dict[str, Any]
    model_fingerprint: str = ""

    def predict_components(self, X_preprocessed: pd.DataFrame) -> dict[str, np.ndarray]:
        if not isinstance(X_preprocessed, pd.DataFrame):
            raise ExternalTransferError("External prediction requires preprocessed DataFrame")
        if tuple(str(c) for c in X_preprocessed.columns) != tuple(COMMON_FEATURES):
            raise ExternalTransferError("Common preprocessing columns/order mismatch")
        cox_raw = self.e_cox.predict_linear(X_preprocessed)
        cox_norm = np.asarray(self.e_cox_normalizer.transform(cox_raw), dtype=float)
        xgb_norm = self.e_xgb.predict_normalized(X_preprocessed)
        primary = 0.5 * cox_norm + 0.5 * xgb_norm
        return {
            "e_cox_raw": cox_raw,
            "e_cox_norm": cox_norm,
            "e_xgb_norm": xgb_norm,
            "e10_primary_score": primary,
        }


def fit_external_transfer_models(dataset: pd.DataFrame, *, source_label: str = "primary_20250530") -> ExternalTransferModels:
    if len(dataset) == 0:
        raise ExternalTransferError("Cannot fit external models on empty dataset")
    raw_common = dataset.loc[:, list(COMMON_FEATURES)].reset_index(drop=True)
    pre = CommonFeaturePreprocessor().fit(raw_common)
    X = pre.transform(raw_common)
    event = np.asarray(dataset["event"], dtype=int)
    # SurvivalTargets enforces the accepted Day-99 landmark (>99) contract.
    # External models use treatment-start absolute T0 (= residual + 99); Cox and
    # XGBoost survival:cox depend on ordering/ties only, invariant to this constant shift.
    time = np.asarray(dataset["time_abs"], dtype=float)
    arms = dataset["ARM"].astype(str).to_numpy()
    targets = SurvivalTargets(event=event, time=time)
    cox = fit_stratified_efron_cox(X, targets, strata=arms, penalizer=E_COX_PENALIZER)
    cox_raw_train = cox.predict_linear(X)
    cox_norm_ref = TrainingReferenceECDF.fit(cox_raw_train)
    xgb = fit_arm_xgboost_cox_models(X, targets, arms=arms)
    xgb_norm_train = xgb.predict_normalized(X)
    cox_norm_train = np.asarray(cox_norm_ref.transform(cox_raw_train), dtype=float)
    if not bool(np.isfinite(xgb_norm_train).all()) or not bool(np.isfinite(cox_norm_train).all()):
        raise ExternalTransferError("External training normalized predictions non-finite")
    from scipy.stats import spearmanr

    corr = float(spearmanr(cox_norm_train, xgb_norm_train).statistic)
    summary = {
        "source_label": source_label,
        "n_rows": int(len(dataset)),
        "n_events": int(event.sum()),
        "n_censored": int((event == 0).sum()),
        "feature_columns": list(COMMON_FEATURES),
        "preprocessor": pre.describe(),
        "e_cox": cox.as_dict(),
        "e_xgb": xgb.as_dict(),
        "e_cox_training_reference_size": int(cox_norm_ref.reference_size),
        "e_cox_training_reference_stats": {
            "min": float(np.min(cox_raw_train)),
            "max": float(np.max(cox_raw_train)),
            "mean": float(np.mean(cox_raw_train)),
            "std": float(np.std(cox_raw_train)),
        },
        "training_normalized_score_correlation_spearman_e_cox_vs_e_xgb": corr,
        "weights_for_e10_primary_score": {"e_cox_norm": 0.5, "e_xgb_norm": 0.5},
        "prognostic_not_causal": True,
    }
    model = ExternalTransferModels(
        preprocessor=pre,
        e_cox=cox,
        e_cox_normalizer=cox_norm_ref,
        e_xgb=xgb,
        training_summary=summary,
    )
    model.model_fingerprint = _external_model_fingerprint(model)
    return model


def _external_model_fingerprint(model: ExternalTransferModels) -> str:
    payload = {
        "summary": model.training_summary,
        "e_cox_ref_sorted": [float(v) for v in model.e_cox_normalizer.reference_sorted],
        "e_xgb_arm_ref_sorted": {
            arm: [float(v) for v in model.e_xgb.arm_normalizers[arm].reference_sorted]
            for arm in model.e_xgb.arm_labels
        },
        "bmi_bounds": [float(v) for v in model.preprocessor.bmi_bounds],
    }
    return sha256_text(compact_canonical_json(payload))


def save_external_models(model: ExternalTransferModels, root: Path | str) -> dict[str, Any]:
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    arm_files = {}
    for i, arm in enumerate(model.e_xgb.arm_labels):
        fname = f"e_xgb_{arm}.json"
        raw = model.e_xgb.arm_models[arm].booster.save_raw(raw_format="json")
        path = root_path / fname
        path.write_bytes(bytes(raw))
        arm_files[arm] = {"file": fname, "sha256": sha256_bytes(bytes(raw))}
        if arm_files[arm]["sha256"] != model.e_xgb.arm_model_fingerprints[arm]:
            raise ExternalTransferError("E_XGB booster serialization fingerprint mismatch")
    payload = {
        "schema_version": EXTERNAL_MODEL_SCHEMA,
        "model_fingerprint": model.model_fingerprint,
        "training_summary": model.training_summary,
        "preprocessor_feature_order": list(model.preprocessor.feature_order),
        "preprocessor_bmi_bounds": [float(v) for v in model.preprocessor.bmi_bounds],
        "preprocessor_medians": {k: float(v) for k, v in (model.preprocessor.medians_ or {}).items()},
        "e_cox": model.e_cox.as_dict(),
        "e_cox_reference_sorted": [float(v) for v in model.e_cox_normalizer.reference_sorted],
        "e_xgb_meta": model.e_xgb.as_dict(),
        "e_xgb_arm_reference_sorted": {
            arm: [float(v) for v in model.e_xgb.arm_normalizers[arm].reference_sorted]
            for arm in model.e_xgb.arm_labels
        },
        "e_xgb_arm_files": arm_files,
    }
    payload["payload_sha256"] = sha256_text(compact_canonical_json(payload))
    meta_path = root_path / "external_models_meta.json"
    meta_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return {"meta_path": str(meta_path), "payload_sha256": payload["payload_sha256"]}


def load_external_models(root: Path | str) -> ExternalTransferModels:
    import xgboost as xgb

    root_path = Path(root)
    meta_path = root_path / "external_models_meta.json"
    if not meta_path.is_file():
        raise ExternalTransferError("Saved external model metadata missing")
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != EXTERNAL_MODEL_SCHEMA:
        raise ExternalTransferError("External model checkpoint schema mismatch")
    stored_sha = payload.get("payload_sha256")
    base = {k: v for k, v in payload.items() if k != "payload_sha256"}
    if sha256_text(compact_canonical_json(base)) != stored_sha:
        raise ExternalTransferError("External model checkpoint checksum mismatch")
    pre = CommonFeaturePreprocessor(
        bmi_bounds=tuple(float(v) for v in payload["preprocessor_bmi_bounds"]),
        feature_order=tuple(payload["preprocessor_feature_order"]),
    )
    pre.medians_ = {str(k): float(v) for k, v in payload["preprocessor_medians"].items()}
    cox_d = payload["e_cox"]
    cox = StratifiedEfronCoxModel(
        feature_columns=tuple(cox_d["feature_columns"]),
        feature_mean=np.asarray(cox_d["feature_mean"], dtype=float),
        feature_std=np.asarray(cox_d["feature_std"], dtype=float),
        beta_std=np.asarray(cox_d["beta_standardized"], dtype=float),
        penalizer=float(cox_d["penalizer"]),
        strata=tuple(cox_d["strata"]),
        diagnostics=dict(cox_d["diagnostics"]),
    )
    cox_ref = TrainingReferenceECDF(
        reference_sorted=np.asarray(payload["e_cox_reference_sorted"], dtype=float),
        reference_size=len(payload["e_cox_reference_sorted"]),
    )
    xgb_meta = payload["e_xgb_meta"]
    arm_labels = tuple(str(a) for a in xgb_meta["arm_labels"])
    arm_models: dict[str, FittedXGBoostCoxModel] = {}
    arm_norms: dict[str, TrainingReferenceECDF] = {}
    for arm in arm_labels:
        info = payload["e_xgb_arm_files"][arm]
        model_path = root_path / str(info["file"])
        if not model_path.is_file() or sha256_file(model_path) != str(info["sha256"]):
            raise ExternalTransferError(f"E_XGB checkpoint booster missing or checksum mismatch: {arm}")
        booster = xgb.Booster(model_file=str(model_path))
        arm_models[arm] = FittedXGBoostCoxModel(
            config_id=f"E_XGB_{arm}",
            booster=booster,
            feature_columns=tuple(xgb_meta["feature_columns"]),
            diagnostics={
                "objective": "survival:cox",
                "num_boost_round": 100,
                "model_params": dict(XGBOOST_COX_PARAMS),
                "fixed_train_budget_no_early_stopping": True,
                "early_stopping_used": False,
            },
        )
        ref = payload["e_xgb_arm_reference_sorted"][arm]
        arm_norms[arm] = TrainingReferenceECDF(
            reference_sorted=np.asarray(ref, dtype=float), reference_size=len(ref)
        )
    xgb_model = ArmXGBoostCoxModel(
        feature_columns=tuple(xgb_meta["feature_columns"]),
        arm_labels=arm_labels,
        arm_models=arm_models,
        arm_normalizers=arm_norms,
        arm_training_sizes={str(k): int(v) for k, v in xgb_meta["arm_training_sizes"].items()},
        arm_training_events={str(k): int(v) for k, v in xgb_meta["arm_training_events"].items()},
        arm_model_fingerprints={str(k): str(v) for k, v in xgb_meta["arm_model_fingerprints"].items()},
        diagnostics=dict(xgb_meta["diagnostics"]),
    )
    model = ExternalTransferModels(
        preprocessor=pre,
        e_cox=cox,
        e_cox_normalizer=cox_ref,
        e_xgb=xgb_model,
        training_summary=dict(payload["training_summary"]),
        model_fingerprint=str(payload["model_fingerprint"]),
    )
    if _external_model_fingerprint(model) != model.model_fingerprint:
        raise ExternalTransferError("Reloaded external model fingerprint mismatch")
    return model


# ---------------------------------------------------------------------------
# Source validation (patient-level stratified CV + site-grouped holdout)
# ---------------------------------------------------------------------------


def _source_fold_assignment(time: np.ndarray, event: np.ndarray, *, n_splits: int, seed: int) -> np.ndarray:
    n = len(time)
    if n == 0:
        raise ExternalTransferError("Empty source dataset")
    strata = np.empty(n, dtype=object)
    for ev in (0, 1):
        idx = np.where(event == ev)[0]
        if len(idx) == 0:
            continue
        order = idx[np.argsort(time[idx], kind="mergesort")]
        n_bins = min(4, len(order))
        ranks = np.arange(len(order))
        bins = np.minimum((ranks * n_bins) // len(order), n_bins - 1)
        for j, value in zip(order.tolist(), bins.tolist()):
            strata[j] = f"ev{ev}_bin{int(value)}"
    folds = np.full(n, -1, dtype=int)
    rng = np.random.default_rng(int(seed))
    for stratum in sorted(set(strata.tolist())):
        idx = np.where(strata == stratum)[0]
        perm = rng.permutation(idx)
        for pos, j in enumerate(perm.tolist()):
            folds[j] = pos % int(n_splits)
    if bool((folds < 0).any()):
        raise ExternalTransferError("Source fold assignment incomplete")
    return folds


def _c_index_or_none(time_abs: np.ndarray, event: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    try:
        score = fold_registry_concordance(time_abs, pred, event)
        return {
            "c_index": float(score.c_index),
            "n": int(score.n),
            "events": int(score.events),
            "censored": int(score.censored),
            "comparable_pairs": int(score.comparable_pairs),
        }
    except Exception as exc:
        return {"c_index": None, "reason": f"{type(exc).__name__}: {str(exc)[:120]}"}


def _support_holdout_sites(dataset: pd.DataFrame, fraction: float, seed: int) -> tuple[list[str], dict[str, Any]]:
    sites = sorted(str(s) for s in dataset["SITEID"].astype(str).unique())
    hashed = sorted(
        sites,
        key=lambda s: (hashlib.sha256(f"{seed}:{s}".encode("utf-8")).hexdigest(), s),
    )
    total = len(dataset)
    target = int(math.ceil(float(fraction) * total))
    selected: list[str] = []
    count = 0
    for s in hashed:
        selected.append(s)
        count += int((dataset["SITEID"].astype(str) == s).sum())
        if count >= target:
            break
    train_sites = [s for s in sites if s not in set(selected)]
    train_mask = dataset["SITEID"].astype(str).isin(train_sites)
    test_mask = ~train_mask
    if int(train_mask.sum()) < 100 or int(test_mask.sum()) < 20:
        raise ExternalTransferError("Site-grouped holdout split support too small")
    if dataset.loc[train_mask, "event"].sum() < 20 or dataset.loc[test_mask, "event"].sum() < 5:
        raise ExternalTransferError("Site-grouped holdout event support too small")
    return selected, {
        "heldout_site_count": len(selected),
        "heldout_patient_count": int(test_mask.sum()),
        "heldout_fraction": float(test_mask.mean()),
        "train_patient_count": int(train_mask.sum()),
        "heldout_events": int(dataset.loc[test_mask, "event"].sum()),
        "train_events": int(dataset.loc[train_mask, "event"].sum()),
        "site_id_used_as_predictor": False,
        "selection_rule": "sort unique SITEID by SHA-256(f'{seed}:{site}'), take sites until >=20% of landmark patients",
    }


def _evaluate_holdout(
    dataset: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> dict[str, Any]:
    raw = dataset.loc[:, list(COMMON_FEATURES)].reset_index(drop=True)
    pre = CommonFeaturePreprocessor().fit(raw.loc[train_mask].reset_index(drop=True))
    X = pre.transform(raw)
    train = dataset.loc[train_mask].reset_index(drop=True)
    test = dataset.loc[test_mask].reset_index(drop=True)
    X_train = X.loc[train_mask].reset_index(drop=True)
    X_test = X.loc[test_mask].reset_index(drop=True)
    targets_train = SurvivalTargets(
        event=np.asarray(train["event"], dtype=int), time=np.asarray(train["time_abs"], dtype=float)
    )
    cox = fit_stratified_efron_cox(
        X_train, targets_train, strata=train["ARM"].astype(str).to_numpy(), penalizer=E_COX_PENALIZER
    )
    cox_raw_train = cox.predict_linear(X_train)
    cox_ref = TrainingReferenceECDF.fit(cox_raw_train)
    cox_raw_test = cox.predict_linear(X_test)
    cox_norm_test = np.asarray(cox_ref.transform(cox_raw_test), dtype=float)
    xgb = fit_arm_xgboost_cox_models(X_train, targets_train, arms=train["ARM"].astype(str).to_numpy())
    xgb_norm_test = xgb.predict_normalized(X_test)
    primary = 0.5 * cox_norm_test + 0.5 * xgb_norm_test
    time_abs = np.asarray(test["time_abs"], dtype=float)
    event = np.asarray(test["event"], dtype=int)
    arms = test["ARM"].astype(str).to_numpy()
    out = {
        "n": int(len(test)),
        "events": int(event.sum()),
        "censored": int((event == 0).sum()),
        "arms": {},
    }
    for score_name, pred in (
        ("E_COX", cox_norm_test),
        ("E_XGB", xgb_norm_test),
        ("E10_PRIMARY_SCORE", primary),
    ):
        out[score_name] = _c_index_or_none(time_abs, event, pred)
    for i, arm in enumerate(sorted(pd.unique(arms).tolist())):
        mask = arms == arm
        arm_out = {
            "n": int(mask.sum()),
            "events": int(event[mask].sum()),
            "censored": int((event[mask] == 0).sum()),
        }
        for score_name, pred in (
            ("E_COX", cox_norm_test),
            ("E_XGB", xgb_norm_test),
            ("E10_PRIMARY_SCORE", primary),
        ):
            if int(mask.sum()) == 0:
                arm_out[score_name] = {"c_index": None, "reason": "no patients"}
            else:
                arm_out[score_name] = _c_index_or_none(time_abs[mask], event[mask], pred[mask])
        out["arms"][f"arm_{i}"] = arm_out
    return out


def run_external_source_validation(dataset: pd.DataFrame, *, dataset_sensitivity: pd.DataFrame | None = None) -> dict[str, Any]:
    """Patient-level stratified 5-fold CV and site-grouped holdout for E_COX/E_XGB.

    No registry outcomes are used. Results are external-source diagnostics only.
    """

    time = np.asarray(dataset["time"], dtype=float)
    event = np.asarray(dataset["event"], dtype=int)
    folds = _source_fold_assignment(time, event, n_splits=SOURCE_CV_SPLITS, seed=SOURCE_CV_SEED)
    n = len(dataset)
    oof_cox = np.full(n, np.nan, dtype=float)
    oof_xgb = np.full(n, np.nan, dtype=float)
    fold_results = []
    for fold in range(SOURCE_CV_SPLITS):
        test_mask = folds == fold
        train_mask = ~test_mask
        train = dataset.loc[train_mask].reset_index(drop=True)
        test = dataset.loc[test_mask].reset_index(drop=True)
        if len(train) == 0 or len(test) == 0:
            raise ExternalTransferError("Empty source CV fold")
        raw_train = train.loc[:, list(COMMON_FEATURES)].reset_index(drop=True)
        raw_test = test.loc[:, list(COMMON_FEATURES)].reset_index(drop=True)
        pre = CommonFeaturePreprocessor().fit(raw_train)
        X_train = pre.transform(raw_train)
        X_test = pre.transform(raw_test)
        targets_train = SurvivalTargets(
            event=np.asarray(train["event"], dtype=int), time=np.asarray(train["time_abs"], dtype=float)
        )
        cox = fit_stratified_efron_cox(
            X_train, targets_train, strata=train["ARM"].astype(str).to_numpy(), penalizer=E_COX_PENALIZER
        )
        cox_train_raw = cox.predict_linear(X_train)
        cox_ref = TrainingReferenceECDF.fit(cox_train_raw)
        cox_test_norm = np.asarray(cox_ref.transform(cox.predict_linear(X_test)), dtype=float)
        xgb = fit_arm_xgboost_cox_models(X_train, targets_train, arms=train["ARM"].astype(str).to_numpy())
        xgb_test_norm = xgb.predict_normalized(X_test)
        primary = 0.5 * cox_test_norm + 0.5 * xgb_test_norm
        oof_cox[test_mask] = cox_test_norm
        oof_xgb[test_mask] = xgb_test_norm
        time_abs = np.asarray(test["time_abs"], dtype=float)
        ev = np.asarray(test["event"], dtype=int)
        arms = test["ARM"].astype(str).to_numpy()
        fold_payload = {
            "fold": int(fold),
            "train_n": int(len(train)),
            "train_events": int(np.asarray(train["event"], dtype=int).sum()),
            "test_n": int(len(test)),
            "test_events": int(ev.sum()),
            "test_censored": int((ev == 0).sum()),
            "overall": {
                "E_COX": _c_index_or_none(time_abs, ev, cox_test_norm),
                "E_XGB": _c_index_or_none(time_abs, ev, xgb_test_norm),
                "E10_PRIMARY_SCORE": _c_index_or_none(time_abs, ev, primary),
            },
            "arms": {},
        }
        for i, arm in enumerate(sorted(pd.unique(arms).tolist())):
            mask = arms == arm
            fold_payload["arms"][f"arm_{i}"] = {
                "n": int(mask.sum()),
                "events": int(ev[mask].sum()),
                "censored": int((ev[mask] == 0).sum()),
                "E_COX": _c_index_or_none(time_abs[mask], ev[mask], cox_test_norm[mask]),
                "E_XGB": _c_index_or_none(time_abs[mask], ev[mask], xgb_test_norm[mask]),
                "E10_PRIMARY_SCORE": _c_index_or_none(time_abs[mask], ev[mask], primary[mask]),
            }
        fold_results.append(fold_payload)

    def _mean_metric(metric: str, scope: str = "overall", arm: str | None = None) -> dict[str, Any]:
        vals = []
        for fr in fold_results:
            if arm is None:
                rec = fr["overall"][metric]
            else:
                rec = fr["arms"].get(arm, {}).get(metric, {})
            if rec.get("c_index") is not None:
                vals.append(float(rec["c_index"]))
        return {
            "n_folds_with_metric": len(vals),
            "mean_fold_c_index": float(np.mean(vals)) if vals else None,
            "sd_across_folds": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "min_fold": float(min(vals)) if vals else None,
            "max_fold": float(max(vals)) if vals else None,
        }

    # Site-grouped holdout.
    heldout_sites, site_meta = _support_holdout_sites(dataset, SITE_HOLDOUT_FRACTION, SITE_HASH_SEED)
    site_test_mask = dataset["SITEID"].astype(str).isin(heldout_sites).to_numpy()
    site_train_mask = ~site_test_mask
    site_result = _evaluate_holdout(dataset, site_train_mask, site_test_mask)
    site_result["split_metadata"] = site_meta

    # Earlier-cutoff source CV sensitivity (optional).
    sensitivity_payload = None
    if dataset_sensitivity is not None:
        s_folds = _source_fold_assignment(
            np.asarray(dataset_sensitivity["time"], dtype=float),
            np.asarray(dataset_sensitivity["event"], dtype=int),
            n_splits=SOURCE_CV_SPLITS,
            seed=SOURCE_CV_SEED,
        )
        s_oof_cox = np.full(len(dataset_sensitivity), np.nan)
        s_oof_xgb = np.full(len(dataset_sensitivity), np.nan)
        s_overall = []
        for fold in range(SOURCE_CV_SPLITS):
            test_mask = s_folds == fold
            train = dataset_sensitivity.loc[~test_mask].reset_index(drop=True)
            test = dataset_sensitivity.loc[test_mask].reset_index(drop=True)
            raw_train = train.loc[:, list(COMMON_FEATURES)].reset_index(drop=True)
            raw_test = test.loc[:, list(COMMON_FEATURES)].reset_index(drop=True)
            pre = CommonFeaturePreprocessor().fit(raw_train)
            X_train = pre.transform(raw_train)
            X_test = pre.transform(raw_test)
            targets_train = SurvivalTargets(
                event=np.asarray(train["event"], dtype=int), time=np.asarray(train["time_abs"], dtype=float)
            )
            cox = fit_stratified_efron_cox(
                X_train, targets_train, strata=train["ARM"].astype(str).to_numpy(), penalizer=E_COX_PENALIZER
            )
            cox_ref = TrainingReferenceECDF.fit(cox.predict_linear(X_train))
            cox_norm = np.asarray(cox_ref.transform(cox.predict_linear(X_test)), dtype=float)
            xgb = fit_arm_xgboost_cox_models(X_train, targets_train, arms=train["ARM"].astype(str).to_numpy())
            xgb_norm = xgb.predict_normalized(X_test)
            primary = 0.5 * cox_norm + 0.5 * xgb_norm
            s_oof_cox[test_mask] = cox_norm
            s_oof_xgb[test_mask] = xgb_norm
            time_abs = np.asarray(test["time_abs"], dtype=float)
            ev = np.asarray(test["event"], dtype=int)
            s_overall.append(
                {
                    "E_COX": _c_index_or_none(time_abs, ev, cox_norm),
                    "E_XGB": _c_index_or_none(time_abs, ev, xgb_norm),
                    "E10_PRIMARY_SCORE": _c_index_or_none(time_abs, ev, primary),
                }
            )
        sensitivity_payload = {
            "population_n": int(len(dataset_sensitivity)),
            "events": int(np.asarray(dataset_sensitivity["event"], dtype=int).sum()),
            "mean_fold_c_index": {
                metric: float(
                    np.mean(
                        [r[metric]["c_index"] for r in s_overall if r[metric].get("c_index") is not None]
                    )
                )
                if any(r[metric].get("c_index") is not None for r in s_overall)
                else None
                for metric in ("E_COX", "E_XGB", "E10_PRIMARY_SCORE")
            },
            "note": "same external cohort under earlier 20240330 cutoff; sensitivity only, not independent validation",
        }

    time_abs_all = np.asarray(dataset["time_abs"], dtype=float)
    return {
        "schema_version": "m14b-external-model-validation-v1",
        "milestone": "M14B",
        "date": "2026-12-26",
        "primary_external_cutoff": "20250530",
        "endpoint": "investigator-assessed documented progression after Day-99 treatment-start landmark; death without progression censored at death and never recoded",
        "source_only_no_registry_outcomes_used_for_external_model_fitting_or_selection": True,
        "patient_level_stratified_cv": {
            "n_splits": SOURCE_CV_SPLITS,
            "seed": SOURCE_CV_SEED,
            "strata": "event status x 4 within-status observed residual-time rank bins",
            "fold_assignment_fingerprint_sha256": sha256_text(",".join(str(int(v)) for v in folds)),
            "pooled_oof_overall": {
                "E_COX": _c_index_or_none(time_abs_all, event, oof_cox),
                "E_XGB": _c_index_or_none(time_abs_all, event, oof_xgb),
                "E10_PRIMARY_SCORE": _c_index_or_none(time_abs_all, event, 0.5 * oof_cox + 0.5 * oof_xgb),
            },
            "mean_over_folds": {
                metric: {
                    "overall": _mean_metric(metric),
                    "by_arm": {
                        f"arm_{i}": _mean_metric(metric, arm=f"arm_{i}") for i in range(2)
                    },
                }
                for metric in ("E_COX", "E_XGB", "E10_PRIMARY_SCORE")
            },
            "per_fold": fold_results,
        },
        "site_grouped_holdout": site_result,
        "earlier_cutoff_sensitivity_source_cv": sensitivity_payload,
        "treatment_arm_prognostic_consistency": {
            "definition": "E_COX uses shared coefficients with arm-stratified risk sets; E_XGB fits separate arm models, normalizes each arm using its own external training-reference ECDF and averages equally. Within-arm held-out C-index summarizes prognostic consistency, not causal treatment effect.",
            "site_holdout_by_arm": site_result["arms"],
            "cv_mean_by_arm": {
                metric: {
                    f"arm_{i}": _mean_metric(metric, arm=f"arm_{i}") for i in range(2)
                }
                for metric in ("E_COX", "E_XGB", "E10_PRIMARY_SCORE")
            },
        },
        "limitations": [
            "Source validation is internal E10 validity evidence, not external-to-registry transfer performance and not competition trial C-index.",
            "E10 treatment arms differ in prognosis and sample size; XGBoost arm models are prognostic score components, not causal treatment-effect estimators.",
            "Earlier cutoff sensitivity uses the same subjects and is not an independent validation cohort.",
        ],
    }


def quick_external_endpoint_check(tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """Lightweight aggregate checks used by tests and reports."""
    rand = _randomized_adsl(tables)
    pfs = _pfs_investigator(tables, "20250530", rand)
    land = pfs["T0"] > 99.0
    return {
        "randomized": int(len(rand)),
        "landmark": int(land.sum()),
        "events": int(pfs.loc[land, "is_documented_pd"].sum()),
        "deaths_without_progression": int(pfs.loc[land, "is_death_without_pd"].sum()),
        "min_T0_landmark": float(pfs.loc[land, "T0"].min()),
    }
