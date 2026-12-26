"""Deterministic harmonization mapping and shared-feature matrix utilities for M14A.

The matrix maps every accepted F_SHARED_TRANSFER_V2 feature (which contains the
COMPACT baseline+ECOG raw features) plus selected accepted M12C feature-family
representatives to each inspected source. Named external variables are never
mapped to masked competition METALOC/RECSTATUS/PriorMED/MedDRA/ATC slots.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Mapping, Sequence

from novartis_pfs.m14a.config import ALLOWED_CLASSIFICATIONS, M14AConfigError

MATRIX_FIELDS = (
    "dataset_id",
    "source_short_id",
    "manifest_source",
    "competition_feature",
    "competition_source_columns",
    "source_variable",
    "source_semantics",
    "classification",
    "pre_landmark_available",
    "temporal_scope",
    "notes",
)

_MASKED_SITE_NOTE = "Named external metastatic sites must never be mapped to masked competition METALOC slots; no identity inference allowed."
_MASKED_RECEPTOR_NOTE = "Named external ER/PR/HER2 variables must never be mapped to masked competition RECSTATUS slots; no identity inference allowed."
_MASKED_MED_NOTE = "Named/category external medication records must never be mapped to opaquely coded competition PriorMED/ATC classes; no identity inference allowed."


def _m(
    variable: str | None,
    semantics: str,
    classification: str,
    available: str | bool,
    temporal: str,
    notes: str = "",
) -> dict[str, Any]:
    if classification not in ALLOWED_CLASSIFICATIONS:
        raise M14AConfigError(f"Invalid mapping classification: {classification}")
    return {
        "source_variable": variable or "",
        "source_semantics": semantics,
        "classification": classification,
        "pre_landmark_available": bool(available) if isinstance(available, bool) else str(available),
        "temporal_scope": temporal,
        "notes": notes,
    }


def _e10_mapping(feature: str, manifest_source: str) -> dict[str, Any]:
    # Accepted core feature space and accepted M12C feature families.
    explicit: dict[str, dict[str, Any]] = {
        "age_group": _m("AGE -> AGEGROUP-compatible bins", "exact age in years coarsened to <50/50-<60/60-<70/70-<80/>=80", "DOCUMENTED_COARSENED_MATCH", "531/531 landmark", "baseline", "Exact age must be coarsened to documented competition ordinal bins; no exact age emitted in reports."),
        "menopausal_status": _m(None, "not recorded in shared PHILA release", "UNSUPPORTED", False, "not_available", "Do not infer menopausal status from age or sex."),
        "ethnicity": _m("RACE", "all Asian (single recorded category)", "UNSUPPORTED", "590/590 all Asian", "baseline", "Competition ETHNIC codes are masked categories; no named-race-to-code mapping permitted."),
        "stage_initial": _m("IDAJCCDX", "initial AJCC stage text (0,I,IIA,IIB,IIIA,IIIB,IIIC,IV)", "DOCUMENTED_COARSENED_MATCH", "517/531 landmark", "baseline", "Source aggregates stage I (IA/IB not separable); stages 0/IIA/IIB/IIIA/IIIB/IIIC/IV align; require explicit coarsening."),
        "stage_baseline": _m("AJCCDX", "current diagnosis AJCC stage text (predominantly IV)", "DOCUMENTED_COARSENED_MATCH", "528/531 landmark", "baseline", "Source aggregates stage I; 496/531 landmark are IV; use coarsened categories or IV-vs-non-IV indicator."),
        "time_since_initial_diagnosis_days": _m("RELRANTM / RCULD", "prior recurrence-timing variables; no initial-diagnosis/staging anchor", "AMBIGUOUS_SEMANTICS", "500/531 RCULD; 1 negative RELRANTM", "prior history / ambiguous", "RCULD is recurrence date; RELRANTM has unclear unit/derivation and one negative value; not equivalent to days since initial staging."),
        "metastatic_indicator": _m("trial eligibility (recurrent or metastatic)", "all randomized subjects had recurrent or metastatic breast cancer at treatment start", "DOCUMENTED_COARSENED_MATCH", "531/531 (constant=1)", "baseline", "Derived constant 1 (zero variance); METDIS M0/M1 is historical TNM and is not baseline META; constant is uninformative as a predictor."),
        "locoregional_indicator": _m(None, "trial restricted to recurrent/metastatic disease", "UNSUPPORTED", False, "not_available", "No non-metastatic locoregional-only group in PHILA."),
        "histologic_grade_ordinal": _m("MHTOPGR", "pathologic grade I/II/III -> ordinal 1/2/3; unknown -> missing", "DOCUMENTED_COARSENED_MATCH", "531/531 (301 known, 230 unknown)", "baseline", "Grade 4 absent in source; explicit unknown category preserved; not treated as ordinal."),
        "histologic_grade_unknown": _m("MHTOPGR", "1 if unknown/不详, 0 if I/II/III", "DOCUMENTED_COARSENED_MATCH", "531/531", "baseline", "Explicit unknown category available and mapped separately from ordinal grade."),
        "therapy_class_serd": _m("ADCM prior endocrine free-text", "prior adjuvant/neoadjuvant endocrine records exist as free-text named drugs without standardized SERD/NSAI/SAI class field", "SOURCE_SPECIFIC_ONLY", "150/531 prior endocrine", "prior history", "Free-text drug names are not curated into competition therapy classes; do not infer standard class labels heuristically for shared features."),
        "therapy_class_nsai": _m("ADCM prior endocrine free-text", "prior endocrine records exist but no standardized NSAI class field", "SOURCE_SPECIFIC_ONLY", "150/531 prior endocrine", "prior history", "Not mapped to specific NSAI class without validated curation."),
        "therapy_class_sai": _m("ADCM prior endocrine free-text", "prior endocrine records exist but no standardized SAI class field", "SOURCE_SPECIFIC_ONLY", "150/531 prior endocrine", "prior history", "Not mapped to specific SAI class without validated curation."),
        "therapy_class_chemotherapy": _m("ADCM CMCAT=辅助/新辅助治疗史 & CMSCAT=化疗", "any prior adjuvant/neoadjuvant chemotherapy exposure yes/no", "DOCUMENTED_COARSENED_MATCH", "531/531 (256 yes/275 no)", "prior history", "Structured prior chemotherapy category available; prior adjuvant/neoadjuvant setting differs from registry prior-treatment context."),
        "ecog_baseline": _m("BLECOG", "baseline ECOG performance status ordinal 0-4 (observed 0/1)", "EXACT_SEMANTIC_MATCH", "531/531", "baseline", "Direct semantic match to accepted ecog_baseline."),
        "ecog_latest": _m(None, "no repeated post-baseline ECOG in shared release", "UNSUPPORTED", False, "not_available", "Only baseline ECOG is present."),
        "ecog_change": _m(None, "no repeated post-baseline ECOG", "UNSUPPORTED", False, "not_available", "Cannot construct baseline-to-follow-up change."),
        "ecog_best": _m(None, "no repeated post-baseline ECOG", "UNSUPPORTED", False, "not_available", "Only baseline ECOG is present."),
        "ecog_worst": _m(None, "no repeated post-baseline ECOG", "UNSUPPORTED", False, "not_available", "Only baseline ECOG is present."),
        "ecog_improved": _m(None, "no repeated post-baseline ECOG", "UNSUPPORTED", False, "not_available", "Only baseline ECOG is present."),
        "ecog_worsened": _m(None, "no repeated post-baseline ECOG", "UNSUPPORTED", False, "not_available", "Only baseline ECOG is present."),
        "metastatic_site_count": _m("VISMN", "number of recorded metastatic sites 0-8", "DOCUMENTED_COARSENED_MATCH", "531/531", "baseline", "Aggregate count concept shared with sum of six masked METALOC slots, but organ taxonomy and 0-8 vs 0-6 range differ; no site identity mapping."),
        "stage_initial_baseline_gap": _m("AJCCDX - IDAJCCDX", "difference of coarsened ordinal AJCC stages", "DOCUMENTED_COARSENED_MATCH", "517/531", "baseline", "Inherits source stage-I aggregate ambiguity (IA/IB not separable)."),
        "therapy_class_count": _m(None, "prior chemotherapy category exists but SERD/NSAI/SAI classes not separable", "UNSUPPORTED", "partial only", "prior history", "Cannot compute accepted four-class count without inferring missing therapy classes."),
        "age_group_x_metastatic": _m("AGE bins x constant metastatic=1", "coarsened age bins multiplied by constant recurrent/metastatic indicator", "DOCUMENTED_COARSENED_MATCH", "531/531", "baseline", "Inherits age coarsening and constant metastatic status; mostly redundant with age bins."),
        "vs_weight_baseline": _m("BLWTKG", "baseline body weight kg", "EXACT_SEMANTIC_MATCH", "531/531", "baseline", "Direct unit-compatible match to accepted baseline weight."),
        "vs_height_baseline": _m("BLHTM -> cm", "baseline height metres converted exactly to centimetres", "EXACT_SEMANTIC_MATCH", "531/531", "baseline", "Exact unit conversion m*100 to competition cm."),
        "vs_bmi_baseline": _m("BLBMI", "baseline body-mass index kg/m^2", "EXACT_SEMANTIC_MATCH", "531/531", "baseline", "Direct semantic match to accepted baseline BMI."),
        "priormed_setting_adjuvant": _m("ADCM CMCAT=辅助治疗史", "any recorded prior adjuvant systemic therapy category", "DOCUMENTED_COARSENED_MATCH", "263/531", "prior history", "Global adjuvant setting presence only; not mapped to masked PriorMED class identities."),
        "priormed_setting_neoadjuvant": _m("ADCM CMCAT=新辅助治疗史", "any recorded prior neoadjuvant systemic therapy category", "DOCUMENTED_COARSENED_MATCH", "60/531", "prior history", "Global neoadjuvant setting presence only."),
        "priormed_setting_other": _m(None, "no standardized separate other-setting prior-medication field", "UNSUPPORTED", False, "prior history", "ADCM recurrence/metastatic prior endocrine records (12 subjects) are not equivalent to accepted other-setting definition."),
        "priormed_days_since_latest_known_end": _m("ADJUVDT date relative TRTSDT; TFIM months", "prior adjuvant-therapy anchor date / treatment-free interval to recurrence for subset", "DOCUMENTED_COARSENED_MATCH", "238/531 TFIM recorded (236 date-verified)", "prior history", "Derived recency is available only for prior adjuvant-treated subset and prior class/regimen is not uniform; preserve missingness."),
        "priormed_days_since_earliest_known_start": _m(None, "no structured per-class prior-medication start dates", "UNSUPPORTED", "partial only", "prior history", "Do not infer prior-medication start dates from unstructured records."),
        "m12c_prefix": _m("ADCM prior/neoadjuvant records", "prior treatment categories exist but masked PriorMED class/duration/response/reason structures are not equivalent", "SOURCE_SPECIFIC_ONLY", "partial", "prior history", _MASKED_MED_NOTE),
        "m12c_tox_ctc_total": _m("ADAE AETOXGR>=3 count with ASTDY 0..99", "count of Grade >=3 treatment-emergent adverse events through Day 99 from individual AE rows", "DOCUMENTED_COARSENED_MATCH", "429/531 any >=3 (1501 events)", "treatment-period <=Day99", "Different regimen (pyrotinib/trastuzumab/docetaxel vs CDK4/6-based advanced therapy) and reporting; toxicity strongly treatment-specific; not part of deployed K03/K04 shared representation."),
        "m12c_tox_sae_total": _m("ADAE AESER=Y count with ASTDY 0..99", "count of serious adverse events through Day 99", "DOCUMENTED_COARSENED_MATCH", "available; treatment-specific", "treatment-period <=Day99", "Seriousness and reporting differ from competition SAECOUNT/CTC fields; source-specific exploratory only."),
        "m12c_tox_any_burden": _m("ADAE AETOXGR>=3 or AESER=Y with ASTDY 0..99", "any Grade >=3 or serious adverse event through Day 99", "DOCUMENTED_COARSENED_MATCH", "429/531 any >=3", "treatment-period <=Day99", "Treatment-specific toxicity burden; not shared deployment feature."),
        "m12c_tox_ctc_soc_nonzero_slot_count": _m("ADAE AEBODSYS grade>=3 count", "distinct MedDRA system organ classes with Grade >=3 events; cannot map to masked competition CTCSOC slots", "UNSUPPORTED", False, "treatment-period <=Day99", "No identity mapping between named MedDRA SOC and masked competition CTCSOC slots; source-specific count only."),
        "m12c_tox_ctc_hlg_nonzero_slot_count": _m("ADAE AEDECOD grade>=3 count", "distinct MedDRA preferred terms, not masked competition CTCHLG slots", "UNSUPPORTED", False, "treatment-period <=Day99", "No identity mapping to masked CTCHLG slots."),
        "m12c_prior_med_record_count": _m("ADCM prior records", "counts of prior treatment rows/categories, not masked PTMEDNAM episodes", "SOURCE_SPECIFIC_ONLY", "268/531 any prior record", "prior history", _MASKED_MED_NOTE),
        "m12c_prior_med_class_count": _m("ADCM prior categories", "generic chemo/targeted/endocrine categories, not masked six-class PriorMED classes", "SOURCE_SPECIFIC_ONLY", "268/531 any prior record", "prior history", _MASKED_MED_NOTE),
        "m12c_prior_med_episode_count": _m("ADCM prior records", "no standardized confirmed treatment episode/line count", "AMBIGUOUS_SEMANTICS", "partial", "prior history", "Do not invent treatment line/episode counts from unstructured prior records."),
        "m12c_prior_med_treatment_free_interval_latest": _m("TFIM", "months from prior adjuvant therapy date to recurrence date (radiotherapy/medication-specific interval?)", "DOCUMENTED_COARSENED_MATCH", "238/531", "prior history", "External TFIM is prior-adjuvant-to-recurrence interval (236/238 date-consistent), not exactly M12C prior-medication episode gap; preserve definition and missingness."),
        "m12c_prior_med_treatment_free_interval_max": _m("TFIM", "single recorded prior-adjuvant treatment-free interval", "DOCUMENTED_COARSENED_MATCH", "238/531", "prior history", "Only one prior interval field; max equals recorded value where present; source setting differs."),
        "m12c_prior_rad_record_count": _m(None, "no structured radiotherapy history table in PHILA shared release", "UNSUPPORTED", False, "not_available", "No prior radiotherapy dates/settings/locations."),
        "m12c_prior_rad_latest_start_days_before_baseline": _m(None, "no structured radiotherapy history", "UNSUPPORTED", False, "not_available", "No prior radiotherapy dates."),
        "m12c_prior_sur_record_count": _m(None, "no structured prior surgery history/residual table", "UNSUPPORTED", False, "not_available", "No prior surgery dates/residual disease."),
        "m12c_prior_sur_latest_day_before_baseline": _m(None, "no structured prior surgery history", "UNSUPPORTED", False, "not_available", "No prior surgery dates."),
        "m12c_mh_count_total": _m("ADCM? no structured MHSOC/MHHLG counts", "no accepted masked medical-history category counts", "UNSUPPORTED", False, "not_available", "Do not map ADCM/AE records to competition MHSOC/MHHLG slots."),
        "m12c_cm_count_total": _m("ADCM concomitant medication records", "treatment-period concomitant medication records; treatment-specific and not baseline", "TEMPORALLY_INCOMPATIBLE", "available post-baseline", "treatment-period/post-outcome", "ADCM includes concomitant and post-progression therapy; not a baseline competition-compatible predictor and uses different medication coding."),
    }
    if feature in explicit:
        return explicit[feature]

    # Family-based rules.
    if feature.startswith("metastatic_location_slot_"):
        return _m("LIVERMNY/LUNGMNY/VISCMNY/OTHERMNY/LILUMNY", "named site indicators exist", "UNSUPPORTED", "531/531 named sites", "baseline", _MASKED_SITE_NOTE)
    if feature.startswith("receptor_status_slot_"):
        return _m("RERPR/MHTER/MHTPR/MHTHER2/HER2CAT", "named ER/PR/HER2 status exists", "UNSUPPORTED", "531/531 named status", "baseline", _MASKED_RECEPTOR_NOTE)
    if feature.startswith("vs_"):
        return _m(None, "no longitudinal/other vital-sign fields in shared release", "UNSUPPORTED", False, "not_available", "Only baseline weight/height/BMI are shared; no HR/BP or follow-up vitals.")
    if feature.startswith("qs1_") or feature.startswith("qs2_"):
        return _m(None, "no EORTC QLQ-C30/BR23 patient-reported outcomes in shared release", "UNSUPPORTED", False, "not_available", "QoL not collected in released tables.")
    if feature.startswith("ecg_"):
        return _m(None, "no shared ECG dataset; protocol assessments not released as patient-level table", "UNSUPPORTED", False, "not_available", "Do not fabricate ECG features from protocol text.")
    if feature.startswith("priorrad_"):
        return _m(None, "no structured prior radiotherapy table", "UNSUPPORTED", False, "not_available", "No radiotherapy start/end/setting/location fields.")
    if feature.startswith("priorsurgery_"):
        return _m(None, "no structured prior surgery table", "UNSUPPORTED", False, "not_available", "No surgery date/residual disease fields.")
    if feature.startswith("priormed_"):
        if feature.startswith("priormed_class_"):
            return _m("ADCM prior categories", "generic prior treatment categories, not masked PTMEDNAM classes", "UNSUPPORTED", "partial", "prior history", _MASKED_MED_NOTE)
        if "duration" in feature or "response" in feature or "reason" in feature:
            return _m(None, "no standardized masked PriorMED duration/response/reason fields", "UNSUPPORTED", False, "prior history", "Do not invent masked prior-medication response/reason/duration fields.")
        return _m("ADCM prior medication categories", "source-specific prior treatment record/category; not equivalent to masked accepted PriorMED feature", "SOURCE_SPECIFIC_ONLY", "partial", "prior history", _MASKED_MED_NOTE)
    if feature.startswith("m12c_tox_"):
        return _m("ADAE named AE data", "named MedDRA/treatment-emergent AE fields, not masked competition toxicity slots", "UNSUPPORTED", "partial", "treatment-period <=Day99", "No masked slot identity mapping; only aggregate Grade >=3 count explicitly mapped separately.")
    if feature.startswith("m12c_prior_"):
        return _m("ADCM prior treatment records", "source-specific prior-treatment categories without masked class mapping", "SOURCE_SPECIFIC_ONLY", "partial", "prior history", _MASKED_MED_NOTE)
    if feature.startswith("m12c_"):
        return _m(None, "selected M12C history/medication feature has no compatible PHILA field", "UNSUPPORTED", False, "not_available", "No accepted counterpart in shared PHILA release.")
    return _m(None, "not present or not semantically compatible", "UNSUPPORTED", False, "not_available", "No mapping inferred.")


def _e11_mapping(feature: str, manifest_source: str) -> dict[str, Any]:
    explicit: dict[str, dict[str, Any]] = {
        "age_group": _m("Age -> AGEGROUP-compatible bins", "exact age coarsened to documented ordinal age groups", "DOCUMENTED_COARSENED_MATCH", "118/118", "baseline", "Coarsen exact age to <50/50-<60/60-<70/70-<80/>=80; no exact age in reports."),
        "menopausal_status": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "Do not infer from age/sex."),
        "ethnicity": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "No ethnicity field."),
        "stage_initial": _m(None, "no overall AJCC stage field", "UNSUPPORTED", False, "not_available", "No initial staging."),
        "stage_baseline": _m(None, "no overall AJCC stage field", "UNSUPPORTED", False, "not_available", "No baseline staging; metastatic status represented only by site binaries."),
        "time_since_initial_diagnosis_days": _m(None, "no initial diagnosis date or duration", "UNSUPPORTED", False, "not_available", "Only T-DXd start/last follow-up dates present."),
        "metastatic_indicator": _m("cohort definition (mBC)", "all 118 patients had metastatic breast cancer receiving T-DXd", "DOCUMENTED_COARSENED_MATCH", "118/118 (constant=1)", "baseline", "Constant 1; uninformative as predictor."),
        "locoregional_indicator": _m(None, "all metastatic; no locoregional-only group", "UNSUPPORTED", False, "not_available", "No locoregional-only patients."),
        "histologic_grade_ordinal": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "No grade field."),
        "histologic_grade_unknown": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "No grade field."),
        "therapy_class_serd": _m(None, "no prior endocrine class field", "UNSUPPORTED", False, "not_available", "Only T-DXd line and prior anti-HER2 ADC flags."),
        "therapy_class_nsai": _m(None, "no prior endocrine class field", "UNSUPPORTED", False, "not_available", "Only T-DXd line and prior anti-HER2 ADC flags."),
        "therapy_class_sai": _m(None, "no prior endocrine class field", "UNSUPPORTED", False, "not_available", "Only T-DXd line and prior anti-HER2 ADC flags."),
        "therapy_class_chemotherapy": _m(None, "prior chemotherapy class not recorded", "UNSUPPORTED", False, "not_available", "Only line number and prior anti-HER2 ADC status."),
        "ecog_baseline": _m("ECOG-PS", "ECOG performance status ordinal 0-4; observed only 1 or 2", "EXACT_SEMANTIC_MATCH", "118/118", "baseline", "Direct semantic match; source restricted range 1-2."),
        "ecog_latest": _m(None, "no repeated ECOG", "UNSUPPORTED", False, "not_available", "Baseline only."),
        "ecog_change": _m(None, "no repeated ECOG", "UNSUPPORTED", False, "not_available", "Baseline only."),
        "ecog_best": _m(None, "no repeated ECOG", "UNSUPPORTED", False, "not_available", "Baseline only."),
        "ecog_worst": _m(None, "no repeated ECOG", "UNSUPPORTED", False, "not_available", "Baseline only."),
        "ecog_improved": _m(None, "no repeated ECOG", "UNSUPPORTED", False, "not_available", "Baseline only."),
        "ecog_worsened": _m(None, "no repeated ECOG", "UNSUPPORTED", False, "not_available", "Baseline only."),
        "metastatic_site_count": _m("sum of Lung/Bone/Brain/Liver/Chest binaries", "site count derived from five named site flags; chest and lung may overlap semantically", "AMBIGUOUS_SEMANTICS", "118/118 flags", "baseline", "Named sites cannot map to masked METALOC; chest/lung distinction unclear so aggregate count is ambiguous."),
        "stage_initial_baseline_gap": _m(None, "no staging", "UNSUPPORTED", False, "not_available", "No overall stage."),
        "therapy_class_count": _m(None, "no accepted prior therapy classes", "UNSUPPORTED", False, "not_available", "Line number and anti-HER2 ADC not equivalent to accepted four classes."),
        "age_group_x_metastatic": _m("Age bins x constant mBC=1", "coarsened age bins x constant metastatic indicator", "DOCUMENTED_COARSENED_MATCH", "118/118", "baseline", "Inherits age coarsening and constant metastatic status."),
        "priormed_days_since_latest_known_end": _m(None, "no prior treatment end dates", "UNSUPPORTED", False, "not_available", "Only T-DXd start date present."),
        "priormed_recorded_class_count": _m("Line of T-DXd treatment / History of anti HER2-ADC", "line number and prior ADC yes/no; not distinct medication class count", "AMBIGUOUS_SEMANTICS", "118/118", "baseline", "Line of therapy is not a count of distinct prior medication classes; prior ADC flag is one treatment class."),
        "priormed_setting_adjuvant": _m("Surgery/Radiotherapy flags?", "no setting-specific prior medication field", "UNSUPPORTED", False, "not_available", "Surgery/radiotherapy do not establish medication setting."),
        "priormed_setting_neoadjuvant": _m(None, "no setting-specific prior medication field", "UNSUPPORTED", False, "not_available", "Not recorded."),
        "priormed_setting_other": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "Not recorded."),
    }
    if feature in explicit:
        return explicit[feature]
    if feature.startswith("metastatic_location_slot_"):
        return _m("Lung/Bone/Brain/Liver/Chest metastases binaries", "named site indicators", "UNSUPPORTED", "118/118", "baseline", _MASKED_SITE_NOTE)
    if feature.startswith("receptor_status_slot_"):
        return _m("HR expression / HER2 expression", "named HR-positive/negative and HER2-positive/low", "UNSUPPORTED", "118/118", "baseline", _MASKED_RECEPTOR_NOTE)
    if feature.startswith("vs_"):
        return _m(None, "vital signs not recorded", "UNSUPPORTED", False, "not_available", "No height/weight/BP/HR data.")
    if feature.startswith("qs1_") or feature.startswith("qs2_"):
        return _m(None, "no patient-reported outcomes", "UNSUPPORTED", False, "not_available", "QoL not recorded.")
    if feature.startswith("ecg_"):
        return _m(None, "no ECG data", "UNSUPPORTED", False, "not_available", "ECG not recorded.")
    if feature.startswith("priorrad_"):
        if feature == "priorrad_recorded_start_day_count":
            return _m("Radiotherapy(0=NO,1=YES)", "binary prior/initial radiotherapy exposure; no dates", "SOURCE_SPECIFIC_ONLY", "118/118", "prior history / baseline treatment", "Coarse yes/no only; no start day, setting, location or duration; cannot map to accepted PriorRAD structured features.")
        if feature == "priorrad_setting_adjuvant":
            return _m("Radiotherapy(0=NO,1=YES)", "binary radiotherapy exposure without documented setting", "AMBIGUOUS_SEMANTICS", "118/118", "prior history / baseline treatment", "Adjuvant setting not explicitly recorded.")
        return _m("Radiotherapy(0=NO,1=YES)", "binary exposure only", "UNSUPPORTED", "118/118", "prior history / baseline treatment", "No prior radiotherapy dates/locations/durations/setting.")
    if feature.startswith("priorsurgery_"):
        if feature in ("priorsurgery_recorded_day_count", "priorsurgery_days_since_latest_surgery"):
            return _m("Surgery(0=NO,1=YES)", "binary surgery history; no date", "SOURCE_SPECIFIC_ONLY", "118/118", "prior history", "Coarse yes/no only; no surgery day or residual disease; not mapped to accepted PriorSUR structured features.")
        return _m("Surgery(0=NO,1=YES)", "binary surgery history; no residual field", "UNSUPPORTED", "118/118", "prior history", "No surgery date/residual disease status.")
    if feature.startswith("priormed_"):
        if feature.startswith("priormed_class_"):
            return _m("Line of T-DXd / prior anti-HER2 ADC", "line/ADC flag do not identify masked PriorMED medication classes", "UNSUPPORTED", "118/118", "baseline", _MASKED_MED_NOTE)
        return _m("Line of T-DXd / prior anti-HER2 ADC", "source-specific line/ADC variables, not masked PriorMED class/duration/response/reason fields", "UNSUPPORTED", "118/118", "baseline", _MASKED_MED_NOTE)
    if feature == "m12c_tox_ctc_total":
        return _m("treatment related AEs(0=NO,1=YES) / Severity(1=mild,2=severe)", "binary treatment-related AE indicator and coarse severity; not CTCAE Grade >=3 event count", "UNSUPPORTED", "118/118 binary; 34/118 AEs", "treatment-period/post-baseline", "Only mild/severe text fields; no CTCAE grade counts or dates; cannot reconstruct competition Grade >=3 AE count.")
    if feature == "m12c_tox_sae_total":
        return _m(None, "no serious AE count/grade fields", "UNSUPPORTED", False, "not_available", "No SAE count.")
    if feature == "m12c_tox_any_burden":
        return _m("treatment related AEs(0=NO,1=YES)", "binary any treatment-related AE", "SOURCE_SPECIFIC_ONLY", "118/118", "treatment-period/post-baseline", "Coarse binary AE occurrence without grade threshold; treatment-specific and post-baseline; not accepted shared toxicity feature.")
    if feature.startswith("m12c_tox_"):
        return _m("treatment related AEs / ILD", "named AE/ILD outcomes, not masked competition toxicity slots/grades", "UNSUPPORTED", "partial", "treatment-period/post-baseline", "No masked MedDRA slot mapping or grade counts.")
    if feature in ("m12c_prior_rad_record_count", "m12c_prior_rad_latest_start_days_before_baseline"):
        return _m("Radiotherapy(0=NO,1=YES)", "binary radiotherapy exposure without date", "SOURCE_SPECIFIC_ONLY", "118/118", "prior history", "No dates; source-specific only.")
    if feature in ("m12c_prior_sur_record_count", "m12c_prior_sur_latest_day_before_baseline"):
        return _m("Surgery(0=NO,1=YES)", "binary surgery exposure without date", "SOURCE_SPECIFIC_ONLY", "118/118", "prior history", "No date; source-specific only.")
    if feature.startswith("m12c_prior_"):
        return _m("Line of T-DXd / prior ADC", "source-specific prior treatment variables without masked class mapping", "SOURCE_SPECIFIC_ONLY", "partial", "baseline", _MASKED_MED_NOTE)
    if feature.startswith("m12c_"):
        return _m(None, "no compatible history/medication counterpart", "UNSUPPORTED", False, "not_available", "No accepted feature equivalent.")
    return _m(None, "not present or not semantically compatible", "UNSUPPORTED", False, "not_available", "No mapping inferred.")


def _e12_mapping(feature: str, manifest_source: str) -> dict[str, Any]:
    explicit: dict[str, dict[str, Any]] = {
        "age_group": _m("age_group", "0-39 & 40-49 -> <50; 50-59->2; 60-69->3; 70-79->4; 80+->5", "DOCUMENTED_COARSENED_MATCH", "2064/2064", "baseline", "Exact bins coarsened to accepted ordinal age_group; 0-39 and 40-49 both map to code 1 (<50)."),
        "menopausal_status": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "Do not infer from age."),
        "ethnicity": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "No ethnicity field."),
        "stage_initial": _m("tnm_t/tnm_n/tnm_m", "TNM components only; no overall AJCC stage; M 75.1% missing, N 44.4% missing", "UNSUPPORTED", "partial", "baseline", "Do not reconstruct ordinal AJCC stage from incomplete TNM components."),
        "stage_baseline": _m("tnm_t/tnm_n/tnm_m", "TNM components only; no overall AJCC baseline stage", "UNSUPPORTED", "partial", "baseline", "No overall stage; incomplete TNM components not equivalent to accepted ordinal stage."),
        "time_since_initial_diagnosis_days": _m("surgery_year", "calendar year of first major surgery only; exact dates removed", "TEMPORALLY_INCOMPATIBLE", "2064/2064 year only", "coarse calendar time; no exact days", "Exact dates generalized away; cannot derive days since diagnosis relative to Day0/landmark."),
        "metastatic_indicator": _m("tnm_m", "M component mostly MX/missing; early surgical cohort; no baseline metastatic treatment landmark", "UNSUPPORTED", "126 M0/9 M1/378 MX/1551 missing", "baseline/ambiguous", "Cannot verify baseline metastatic status or treatment-start anchoring; not a metastatic cohort."),
        "locoregional_indicator": _m(None, "not recorded", "UNSUPPORTED", False, "not_available", "No locoregional indicator."),
        "histologic_grade_ordinal": _m("grade", "G1/G2/G3 -> ordinal 1/2/3; blank missing", "DOCUMENTED_COARSENED_MATCH", "1968/2064", "baseline", "No grade 4 observed; missingness preserved; no imputation."),
        "histologic_grade_unknown": _m("grade blank", "0 when grade recorded; missing when grade blank", "DOCUMENTED_COARSENED_MATCH", "1968/2064", "baseline", "No explicit unknown=99 category; blank cannot be assumed unknown, so unknown=1 never assigned."),
        "therapy_class_serd": _m(None, "therapy_types has generic endocrine only, no SERD class", "UNSUPPORTED", "partial", "initial treatment only", "No specific endocrine drug class."),
        "therapy_class_nsai": _m(None, "therapy_types has generic endocrine only, no NSAI class", "UNSUPPORTED", "partial", "initial treatment only", "No specific endocrine drug class."),
        "therapy_class_sai": _m(None, "therapy_types has generic endocrine only, no SAI class", "UNSUPPORTED", "partial", "initial treatment only", "No specific endocrine drug class."),
        "therapy_class_chemotherapy": _m("therapy_types contains 'chemo'", "initial post-surgery systemic treatment pattern includes chemotherapy yes/no; 25.2% missing", "AMBIGUOUS_SEMANTICS", "1544/2064", "initial treatment context only", "Initial surgical adjuvant/treatment context differs from prior therapy class before advanced-disease baseline; not direct match."),
        "therapy_class_count": _m("therapy_types list length", "number of initial therapy types (endocrine/chemo/anti_her2), not accepted four prior-medication classes", "AMBIGUOUS_SEMANTICS", "1544/2064", "initial treatment context only", "Different treatment classes/time window than accepted prior therapy class count."),
        "ecog_baseline": _m(None, "ECOG not recorded", "UNSUPPORTED", False, "not_available", "No ECOG field."),
        "ecog_latest": _m(None, "ECOG not recorded", "UNSUPPORTED", False, "not_available", "No ECOG field."),
        "ecog_change": _m(None, "ECOG not recorded", "UNSUPPORTED", False, "not_available", "No ECOG field."),
        "ecog_best": _m(None, "ECOG not recorded", "UNSUPPORTED", False, "not_available", "No ECOG field."),
        "ecog_worst": _m(None, "ECOG not recorded", "UNSUPPORTED", False, "not_available", "No ECOG field."),
        "ecog_improved": _m(None, "ECOG not recorded", "UNSUPPORTED", False, "not_available", "No ECOG field."),
        "ecog_worsened": _m(None, "ECOG not recorded", "UNSUPPORTED", False, "not_available", "No ECOG field."),
        "metastatic_site_count": _m(None, "no metastatic sites recorded", "UNSUPPORTED", False, "not_available", "Early surgical cohort; no distant-site fields."),
        "stage_initial_baseline_gap": _m(None, "no overall stage", "UNSUPPORTED", False, "not_available", "No stage gap derivable."),
        "age_group_x_metastatic": _m("Age bins x unknown metastatic status", "metastatic status unavailable", "UNSUPPORTED", False, "ambiguous", "Cannot construct interaction with unknown/low-support metastatic indicator."),
    }
    if feature in explicit:
        return explicit[feature]
    if feature.startswith("metastatic_location_slot_"):
        return _m(None, "no metastatic sites recorded", "UNSUPPORTED", False, "not_available", _MASKED_SITE_NOTE)
    if feature.startswith("receptor_status_slot_"):
        return _m("er_status / pr_status / her2_interpreted", "named receptor statuses exist", "UNSUPPORTED", "1966-1972/2064", "baseline", _MASKED_RECEPTOR_NOTE)
    if feature.startswith("vs_"):
        return _m(None, "vital signs/height/weight not recorded", "UNSUPPORTED", False, "not_available", "No vitals recorded.")
    if feature.startswith("qs1_") or feature.startswith("qs2_"):
        return _m(None, "no patient-reported outcomes", "UNSUPPORTED", False, "not_available", "No QoL.")
    if feature.startswith("ecg_"):
        return _m(None, "no ECG", "UNSUPPORTED", False, "not_available", "No ECG.")
    if feature.startswith("priorrad_"):
        if feature in ("priorrad_recorded_start_day_count", "priorrad_days_since_latest_known_end", "priorrad_days_since_earliest_known_start", "priorrad_valid_duration_max_days", "priorrad_valid_duration_median_days"):
            return _m("radiotherapy (yes/no/context)", "initial radiotherapy yes/no and context; no dates", "TEMPORALLY_INCOMPATIBLE", "1609/2064 yes/no; 1502 context", "initial treatment context", "No exact dates, start days, durations or recency; only year-level temporal context.")
        if feature == "priorrad_setting_adjuvant":
            return _m("radiotherapy_context=postoperative", "postoperative radiotherapy context", "AMBIGUOUS_SEMANTICS", "1481/2064 postoperative", "initial treatment context", "Postoperative may largely be adjuvant but no explicit adjuvant code; missing 27.2%.")
        if feature.startswith("priorrad_location_") or feature.startswith("priorrad_setting_") or feature.startswith("priorrad_completed"):
            return _m("radiotherapy_context", "no anatomical location/completion fields", "UNSUPPORTED", "partial context only", "initial treatment context", "No radiotherapy locations, courses or completed durations.")
        return _m("radiotherapy", "binary/context initial radiotherapy only", "SOURCE_SPECIFIC_ONLY", "1609/2064", "initial treatment context", "Coarse initial radiotherapy field, not structured prior-history feature.")
    if feature.startswith("priorsurgery_"):
        if feature in ("priorsurgery_recorded_day_count", "priorsurgery_days_since_latest_surgery"):
            return _m("surgery_year / first_surgery_code", "year of first major breast surgery only (no day)", "TEMPORALLY_INCOMPATIBLE", "2064/2064 year", "coarse calendar time", "Year-level date cannot produce day count/recency relative to Day0/landmark.")
        return _m(None, "no residual disease fields", "UNSUPPORTED", False, "not_available", "Surgery year/code exist but no residual disease residual codes.")
    if feature.startswith("priormed_"):
        return _m("therapy_types (initial treatment)", "initial systemic treatment pattern only; no prior medication sequence/dates/classes", "UNSUPPORTED", "1544/2064", "initial treatment context", _MASKED_MED_NOTE)
    if feature in ("m12c_prior_med_record_count", "m12c_prior_med_class_count", "m12c_prior_med_episode_count"):
        return _m("therapy_types", "initial systemic list, not prior medication records/classes/episodes", "SOURCE_SPECIFIC_ONLY", "1544/2064", "initial treatment context", "Source-specific initial treatment pattern; not masked PriorMED sequence.")
    if feature in ("m12c_prior_med_treatment_free_interval_latest", "m12c_prior_med_treatment_free_interval_max"):
        return _m(None, "no treatment dates/intervals", "TEMPORALLY_INCOMPATIBLE", False, "not_available", "Exact dates removed; cannot compute treatment-free intervals.")
    if feature == "m12c_prior_rad_record_count":
        return _m("radiotherapy (yes/no/context)", "initial radiotherapy binary/context; no dates", "SOURCE_SPECIFIC_ONLY", "1609/2064", "initial treatment context", "Coarse initial radiotherapy; source-specific only.")
    if feature == "m12c_prior_rad_latest_start_days_before_baseline":
        return _m("surgery_year only", "no radiotherapy date", "TEMPORALLY_INCOMPATIBLE", False, "not_available", "No exact dates.")
    if feature == "m12c_prior_sur_record_count":
        return _m("surgery_year / first_surgery_code", "first major surgery year/code; no day/residual", "SOURCE_SPECIFIC_ONLY", "2064/2064", "initial treatment context", "Source-specific initial surgery; no day/residual.")
    if feature == "m12c_prior_sur_latest_day_before_baseline":
        return _m("surgery_year", "year only", "TEMPORALLY_INCOMPATIBLE", "2064/2064", "coarse calendar time", "No exact day.")
    if feature.startswith("m12c_tox_"):
        return _m(None, "no adverse-event/toxicity table", "UNSUPPORTED", False, "not_available", "No AE or toxicity data.")
    if feature.startswith("m12c_"):
        return _m(None, "no compatible history/medication counterpart", "UNSUPPORTED", False, "not_available", "No accepted feature equivalent.")
    return _m(None, "not present or not semantically compatible", "UNSUPPORTED", False, "not_available", "No mapping inferred.")


_MAPPERS = {
    "E10_PHILA_PYROTINIB_HER2_MBC": _e10_mapping,
    "E11_TDXd_REAL_WORLD_HER2_MBC": _e11_mapping,
    "E12_MARIBOR_EHR_RECURRENCE": _e12_mapping,
}


def build_shared_feature_matrix(
    config: Mapping[str, Any],
    m5_manifest: Mapping[str, Any],
    m12c_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    base_names = list(m5_manifest["spaces"]["F_SHARED_TRANSFER_V2"])
    if len(base_names) != 146 or len(set(base_names)) != 146:
        raise M14AConfigError(f"Expected 146 unique F_SHARED_TRANSFER_V2 features, got {len(base_names)}")
    feature_meta: dict[str, Mapping[str, Any]] = {f["name"]: f for f in m5_manifest["features"]}
    m12c_meta: dict[str, Mapping[str, Any]] = {f["name"]: f for f in m12c_manifest["features"]}
    selected_m12c = list(config["feature_mapping_contract"]["accepted_manifests"]["m12c_selected_features"])
    for name in selected_m12c:
        if name not in m12c_meta:
            raise M14AConfigError(f"Selected M12C feature missing from manifest: {name}")
    rows: list[dict[str, Any]] = []
    for source in config["sources"]:
        dataset_id = source["dataset_id"]
        short_id = source["short_id"]
        mapper = _MAPPERS[dataset_id]
        for name in base_names:
            meta = feature_meta[name]
            mapped = mapper(name, "m5:F_SHARED_TRANSFER_V2")
            rows.append({
                "dataset_id": dataset_id,
                "source_short_id": short_id,
                "manifest_source": "m5:F_SHARED_TRANSFER_V2",
                "competition_feature": name,
                "competition_source_columns": ",".join(meta.get("source_columns", [])),
                **mapped,
            })
        for name in selected_m12c:
            meta = m12c_meta[name]
            mapped = mapper(name, "m12c_feature_manifest")
            rows.append({
                "dataset_id": dataset_id,
                "source_short_id": short_id,
                "manifest_source": "m12c_feature_manifest",
                "competition_feature": name,
                "competition_source_columns": ",".join(meta.get("source_columns", [])),
                **mapped,
            })
    return rows


def feature_matrix_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_dataset: dict[str, dict[str, Any]] = {}
    for row in rows:
        ds = str(row["dataset_id"])
        cls = str(row["classification"])
        if cls not in ALLOWED_CLASSIFICATIONS:
            raise M14AConfigError(f"Invalid row classification: {cls}")
        bucket = by_dataset.setdefault(ds, {"total_rows": 0, "by_classification": {}, "by_manifest": {}, "pre_landmark_true_rows": 0})
        bucket["total_rows"] += 1
        bucket["by_classification"][cls] = bucket["by_classification"].get(cls, 0) + 1
        ms = str(row["manifest_source"])
        bucket["by_manifest"][ms] = bucket["by_manifest"].get(ms, 0) + 1
        if row.get("pre_landmark_available") is True or str(row.get("pre_landmark_available", "")).startswith(("531/531", "118/118", "2064/2064", "118/118")):
            bucket["pre_landmark_true_rows"] += 1
    return {"by_dataset": by_dataset, "total_rows": len(rows)}


def matrix_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(MATRIX_FIELDS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in MATRIX_FIELDS})
    return buf.getvalue()


def write_matrix_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(matrix_to_csv(rows), encoding="utf-8", newline="")
