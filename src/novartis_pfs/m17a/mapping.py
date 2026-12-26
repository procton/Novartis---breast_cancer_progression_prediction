"""Deterministic E13-to-competition shared feature mapping for M17A.

Only named, documented external variables that have an accepted competition
counterpart may be mapped. Masked competition METALOC/RECSTATUS/PriorMED/code
slots are never mapped from named external fields, and no identity inference
is allowed.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Mapping, Sequence

from novartis_pfs.m17a.config import ALLOWED_CLASSIFICATIONS, M12C_SELECTED_FEATURES, M17AConfigError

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


def _m(
    source_variable: str,
    source_semantics: str,
    classification: str,
    available: Any,
    temporal_scope: str,
    notes: str,
) -> dict[str, Any]:
    if classification not in ALLOWED_CLASSIFICATIONS:
        raise M17AConfigError(f"Invalid mapping classification: {classification}")
    return {
        "source_variable": source_variable,
        "source_semantics": source_semantics,
        "classification": classification,
        "pre_landmark_available": available if isinstance(available, (bool, int, float)) else str(available),
        "temporal_scope": temporal_scope,
        "notes": notes,
    }


_MASKED_SITE_NOTE = (
    "Named external metastatic-site fields must never be mapped to masked competition "
    "METALOC slots; no site identity or slot inference is allowed."
)
_MASKED_RECEPTOR_NOTE = (
    "Named external ER/PgR/HER2 fields must never be mapped to masked competition "
    "RECSTATUS slots; no receptor-code identity inference is allowed."
)


def _e13_mapping(feature: str) -> dict[str, Any]:
    explicit: dict[str, dict[str, Any]] = {
        "age_group": _m(
            "Age (continuous years, 138/138)",
            "Continuous age in years; can be coarsened only to documented AGEGROUP-compatible ordinal bins (<50, 50-59, 60-69, 70-79, >=80)",
            "DOCUMENTED_COARSENED_MATCH",
            "138/138",
            "baseline",
            "Documented coarsening only; exact age is not an accepted competition feature and is never emitted in reports; verify AGEGROUP code mapping before any future approved use.",
        ),
        "menopausal_status": _m(
            "Menopausal (1 postmenopausal, 0 otherwise; 1 missing)",
            "Binary menopausal status; documented alignment with pre/postmenopausal categories",
            "DOCUMENTED_COARSENED_MATCH",
            "137/138 nonmissing",
            "baseline",
            "Requires explicit documented category mapping to competition MENOSTAT codes; missingness preserved; never inferred from age or sex.",
        ),
        "metastatic_indicator": _m(
            "Cohort inclusion definition (HR+/HER2-negative metastatic breast cancer)",
            "All public validation subjects had metastatic breast cancer at baseline",
            "DOCUMENTED_COARSENED_MATCH",
            "138/138 (constant 1)",
            "baseline",
            "Zero-variance constant indicator; uninformative as a predictor; no missingness; not evidence of individual site burden.",
        ),
        "age_group_x_metastatic": _m(
            "Age bins multiplied by constant metastatic indicator = 1",
            "Derived coarsened age group by metastatic indicator",
            "DOCUMENTED_COARSENED_MATCH",
            "138/138 age-derived",
            "baseline",
            "Deterministic redundant interaction with constant metastatic=1; uninformative duplicate of age_group; no causal claim.",
        ),
        "metastatic_site_count": _m(
            "M_Brain, M_Liver, M_Bone, M_Peritoneal, Bone_Only (partial named site flags only)",
            "Four named organ site binaries plus bone-only; no lung/other site flags; Bone_Only overlaps M_Bone",
            "AMBIGUOUS_SEMANTICS",
            "138/138 site binaries present",
            "baseline",
            "Cannot reconstruct the accepted six masked METALOC-slot count; no mapping to masked slots and no fabricated lung/other sites.",
        ),
        "locoregional_indicator": _m(
            "No non-metastatic/locoregional-only group (metastatic cohort)",
            "All subjects metastatic at baseline; locoregional-only status absent",
            "UNSUPPORTED",
            "absent",
            "not_available",
            "Do not fabricate a zero locoregional indicator from a metastatic-only cohort.",
        ),
        "stage_initial": _m(
            "Sinc (synchronous metastasis binary); no AJCC stage field",
            "Synchronous versus metachronous metastasis flag only; not an overall AJCC stage",
            "UNSUPPORTED",
            "Sinc 136/138 nonmissing; no stage",
            "baseline",
            "Synchronous metastasis is not equivalent to initial AJCC stage; no stage reconstruction from site flags.",
        ),
        "stage_baseline": _m(
            "Sinc (synchronous metastasis binary); no AJCC stage field",
            "No baseline overall AJCC stage; metastatic cohort by design",
            "UNSUPPORTED",
            "Sinc 136/138 nonmissing; no stage",
            "baseline",
            "Do not infer baseline AJCC stage from metastatic site binaries or synchronous flag.",
        ),
        "time_since_initial_diagnosis_days": _m(
            "No initial diagnosis date or duration; Sinc binary only",
            "No calendar dates or elapsed days since initial diagnosis",
            "UNSUPPORTED",
            "absent",
            "not_available",
            "Sinc is not a duration; no fabricated dates or day gaps.",
        ),
        "ethnicity": _m(
            "Not recorded in public validation workbook",
            "No ethnicity variable",
            "UNSUPPORTED",
            False,
            "not_available",
            "No inference from age/sex/site.",
        ),
        "histologic_grade_ordinal": _m(
            "Histotype (binary ductal vs non-ductal); no grade field",
            "Histotype is not histologic grade; public workbook has no grade variable",
            "UNSUPPORTED",
            "Histotype 135/138; grade absent",
            "baseline",
            "Publication states grade was unavailable for most patients and not considered; never map Histotype to grade.",
        ),
        "histologic_grade_unknown": _m(
            "Histotype only; no grade field",
            "No histologic grade or explicit grade-unknown field",
            "UNSUPPORTED",
            "absent",
            "baseline",
            "Cannot infer grade unknown from missing histotype; no fabricated category.",
        ),
        "therapy_class_serd": _m(
            "No prior systemic therapy class fields in public workbook",
            "Cohort is first-line CDK4/6 inhibitor plus endocrine therapy, but prior SERD exposure is not recorded",
            "UNSUPPORTED",
            "absent",
            "not_available",
            "Do not infer prior SERD exposure from cohort design or current endocrine therapy.",
        ),
        "therapy_class_nsai": _m(
            "No prior systemic therapy class fields in public workbook",
            "Prior NSAI exposure not recorded",
            "UNSUPPORTED",
            "absent",
            "not_available",
            "Do not infer prior NSAI exposure from current endocrine therapy.",
        ),
        "therapy_class_sai": _m(
            "No prior systemic therapy class fields in public workbook",
            "Prior SAI exposure not recorded",
            "UNSUPPORTED",
            "absent",
            "not_available",
            "Do not infer prior SAI exposure from current endocrine therapy.",
        ),
        "therapy_class_chemotherapy": _m(
            "No prior chemotherapy exposure field in public workbook",
            "Prior chemotherapy class not recorded",
            "UNSUPPORTED",
            "absent",
            "not_available",
            "Study treatment is CDK4/6 inhibitor plus endocrine therapy; prior chemotherapy is not documented in public data.",
        ),
        "ecog_baseline": _m(
            "ECOG performance status not recorded in public workbook",
            "No baseline ECOG variable",
            "UNSUPPORTED",
            "absent",
            "not_available",
            "Publication states all patients were included regardless of performance status, but ECOG values are not in the public validation workbook.",
        ),
        "ecog_latest": _m(None, "No ECOG or follow-up performance status", "UNSUPPORTED", False, "not_available", "Baseline-only clinicopathological workbook."),
        "ecog_change": _m(None, "No repeated ECOG", "UNSUPPORTED", False, "not_available", "No longitudinal performance status."),
        "ecog_best": _m(None, "No repeated ECOG", "UNSUPPORTED", False, "not_available", "No longitudinal performance status."),
        "ecog_worst": _m(None, "No repeated ECOG", "UNSUPPORTED", False, "not_available", "No longitudinal performance status."),
        "ecog_improved": _m(None, "No repeated ECOG", "UNSUPPORTED", False, "not_available", "No longitudinal performance status."),
        "ecog_worsened": _m(None, "No repeated ECOG", "UNSUPPORTED", False, "not_available", "No longitudinal performance status."),
        "menopause_placeholder": _m(None, "unused", "UNSUPPORTED", False, "not_available", "unused"),
    }
    if feature in explicit:
        return explicit[feature]
    if feature.startswith("metastatic_location_slot_"):
        return _m(
            "M_Brain/M_Liver/M_Bone/M_Peritoneal/Bone_Only named site flags",
            "Named organ metastasis binaries only; original competition slots are masked category codes",
            "UNSUPPORTED",
            "138/138 named site flags",
            "baseline",
            _MASKED_SITE_NOTE,
        )
    if feature.startswith("receptor_status_slot_"):
        return _m(
            "ER/PgR/HER2 named receptor values (ER/PgR percentages; HER2 0/low binary)",
            "Named receptor measurements; original competition slots are masked category codes",
            "UNSUPPORTED",
            "ER 131/138; PgR 130/138; HER2 138/138",
            "baseline",
            _MASKED_RECEPTOR_NOTE,
        )
    if feature.startswith("vs_"):
        return _m(None, "No vital signs, weight, height or BMI in public workbook", "UNSUPPORTED", False, "not_available", "No longitudinal or baseline vital-sign fields.")
    if feature.startswith("qs1_") or feature.startswith("qs2_"):
        return _m(None, "No EORTC QLQ-C30/BR23 patient-reported outcomes", "UNSUPPORTED", False, "not_available", "No quality-of-life fields.")
    if feature.startswith("ecg_"):
        return _m(None, "No ECG variables", "UNSUPPORTED", False, "not_available", "No ECG fields.")
    if feature.startswith("priorrad_"):
        return _m(None, "No prior radiotherapy fields", "UNSUPPORTED", False, "not_available", "Public workbook contains no radiotherapy history.")
    if feature.startswith("priorsurgery_"):
        return _m(None, "No prior surgery fields", "UNSUPPORTED", False, "not_available", "Public workbook contains no surgery history.")
    if feature.startswith("priormed_"):
        return _m(None, "No prior medication history fields", "UNSUPPORTED", False, "not_available", "Public workbook contains no prior-medication or prior-therapy history.")
    if feature.startswith("m12c_"):
        return _m(None, "No toxicity, prior-treatment, medical-history or concomitant-medication field in public validation workbook", "UNSUPPORTED", False, "not_available", "No accepted M12C feature counterpart exists in E13 public data; no masked-slot mapping or fabricated counts.")
    return _m(None, "No compatible field in E13 public validation workbook", "UNSUPPORTED", False, "not_available", "No mapping inferred.")


def build_e13_shared_feature_matrix(
    config: Mapping[str, Any],
    m5_manifest: Mapping[str, Any],
    m12c_manifest: Mapping[str, Any],
) -> list[dict[str, Any]]:
    target = config["target_source"]
    base_space = config["feature_mapping_contract"]["accepted_manifests"]["base_feature_space"]
    base_names = list(m5_manifest["spaces"][base_space])
    if len(base_names) != 146:
        raise M17AConfigError("M5 F_SHARED_TRANSFER_V2 feature count mismatch")
    m5_by_name = {str(f["name"]): f for f in m5_manifest["features"]}
    m12c_by_name = {str(f["name"]): f for f in m12c_manifest["features"]}
    rows: list[dict[str, Any]] = []
    for feature in base_names:
        rec = m5_by_name.get(feature)
        if rec is None:
            raise M17AConfigError(f"Base feature absent from M5 manifest: {feature}")
        mapping = _e13_mapping(feature)
        src_cols = f"{rec.get('source_table', 'train.csv')}:{','.join(str(x) for x in rec.get('source_columns', []))}"
        rows.append({
            "dataset_id": target["dataset_id"],
            "source_short_id": "E13",
            "manifest_source": f"m5:{base_space}",
            "competition_feature": feature,
            "competition_source_columns": src_cols,
            **mapping,
        })
    selected = list(config["feature_mapping_contract"]["accepted_manifests"]["m12c_selected_features"])
    if tuple(selected) != tuple(M12C_SELECTED_FEATURES):
        raise M17AConfigError("M12C selected feature list mismatch")
    for feature in selected:
        rec = m12c_by_name.get(feature)
        if rec is None:
            raise M17AConfigError(f"M12C selected feature absent from manifest: {feature}")
        src_cols = f"{rec.get('source_table', 'm12c')}:{','.join(str(x) for x in rec.get('source_columns', []))}"
        rows.append({
            "dataset_id": target["dataset_id"],
            "source_short_id": "E13",
            "manifest_source": "m12c_feature_manifest",
            "competition_feature": feature,
            "competition_source_columns": src_cols,
            **_e13_mapping(feature),
        })
    if len(rows) != 162:
        raise M17AConfigError("M17A shared feature matrix row count must be 162")
    return rows


def write_matrix_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(MATRIX_FIELDS), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k) for k in MATRIX_FIELDS})
    text = buf.getvalue()
    if "\r\n" in text:
        raise M17AConfigError("M17A matrix CSV must be LF-only")
    return text


def summarize_matrix(rows: Sequence[Mapping[str, Any]], compact_feature_names: Sequence[str]) -> dict[str, Any]:
    by_class: dict[str, int] = {}
    for row in rows:
        cls = str(row["classification"])
        by_class[cls] = by_class.get(cls, 0) + 1
    by_base = [r for r in rows if str(r["manifest_source"]).startswith("m5:")]
    by_m12c = [r for r in rows if r["manifest_source"] == "m12c_feature_manifest"]
    mapped = {"EXACT_SEMANTIC_MATCH", "DOCUMENTED_COARSENED_MATCH"}
    matched_all = [r["competition_feature"] for r in rows if r["classification"] in mapped]
    constant_or_redundant = ["metastatic_indicator", "age_group_x_metastatic"]
    informative = [f for f in matched_all if f not in constant_or_redundant]
    compact_set = set(compact_feature_names)
    matched_base = {r["competition_feature"] for r in by_base if r["classification"] in mapped}
    matched_compact = sorted(matched_base & compact_set)
    return {
        "total_rows": len(rows),
        "base_feature_space_rows": len(by_base),
        "m12c_selected_rows": len(by_m12c),
        "by_classification": {cls: int(by_class.get(cls, 0)) for cls in ALLOWED_CLASSIFICATIONS},
        "matched_features_all": matched_all,
        "informative_shared_features": informative,
        "informative_shared_feature_count": len(informative),
        "constant_or_redundant_matched_features": constant_or_redundant,
        "matched_compact_features": matched_compact,
        "compact_feature_count": len(compact_feature_names),
        "compact_informative_coverage_count": len([f for f in informative if f in compact_set]),
        "compact_informative_coverage_fraction": float(len([f for f in informative if f in compact_set]) / len(compact_feature_names)) if compact_feature_names else 0.0,
        "base_transfer_informative_coverage_count": len([f for f in informative if f in {r["competition_feature"] for r in by_base}]),
        "base_transfer_informative_coverage_fraction": float(len([f for f in informative if f in {r["competition_feature"] for r in by_base}]) / len(by_base)) if by_base else 0.0,
        "total_matched_including_constant_or_redundant": len(matched_all),
        "masked_slots_all_unsupported": all(
            r["classification"] == "UNSUPPORTED"
            for r in rows
            if str(r["competition_feature"]).startswith(("metastatic_location_slot_", "receptor_status_slot_", "priormed_class_"))
        ),
    }
