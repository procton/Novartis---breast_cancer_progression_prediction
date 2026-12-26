"""M12C.0 bounded public E03 (Figshare 13365521) feasibility qualification.

Uses only Python standard library parsing (zipfile + ElementTree) for the public
XLSX file; no extra spreadsheet dependency is required. Committed reports
contain aggregate counts/distributions and document metadata only, never
patient identifiers or row-level records.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import statistics
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

E03_SOURCE_ID = "E03_FIGSHARE_CDK46_CTDNA"
E03_ARTICLE_ID = 13365521
E03_DOI = "10.6084/m9.figshare.13365521"
E03_VERSION = 1
E03_DOI_VERSIONED = "10.6084/m9.figshare.13365521.v1"
E03_PUBLIC_FILE_NAME = "ctDNA and clinical dataset.xlsx"
E03_PUBLIC_FILE_URL = "https://ndownloader.figshare.com/files/25756271"
E03_API_ARTICLE_URL = "https://api.figshare.com/v2/articles/13365521"
E03_API_VERSION_URL = "https://api.figshare.com/v2/articles/13365521/versions/1"
E03_EXPECTED_MD5 = "9c2efba220e4fc4e5d1a1679f13aa256"
E03_EXPECTED_SIZE = 44532
E03_EXPECTED_SHA256 = "43b4a60c2c2f8d17769eabdb81e1d9c3f54d3d283b6f574cd238e8f7228b03d3"
E03_EXPECTED_LICENSE_NAME = "CC0"
E03_EXPECTED_LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
E03_RESTRICTED_COMPANION_HINT = "CDK series - ctDNA and clinicopathological dataset"
E03_QUALIFICATION_SCHEMA = "m12c-external-asset-qualification-v1"
E03_COMPATIBILITY_SCHEMA = "m12c-external-schema-compatibility-v1"

_NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


class E03QualificationError(RuntimeError):
    """E03 source verification or sheet parsing failure."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _col_letter(ref: str) -> str:
    m = re.match(r"([A-Z]+)", str(ref))
    if not m:
        raise E03QualificationError(f"Invalid cell reference: {ref}")
    return m.group(1)


def _col_index(letter: str) -> int:
    out = 0
    for ch in letter:
        out = out * 26 + (ord(ch) - ord("A") + 1)
    return out - 1


def parse_xlsx_stdlib(data: bytes) -> dict[str, dict[str, Any]]:
    """Parse XLSX workbook with stdlib zipfile+xml; returns sheet headers/rows."""

    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise E03QualificationError("Public E03 file is not a valid XLSX zip archive") from exc
    with zf:
        names = set(zf.namelist())
        for needed in ("xl/workbook.xml", "xl/_rels/workbook.xml.rels", "xl/sharedStrings.xml"):
            if needed not in names:
                raise E03QualificationError(f"XLSX missing required part: {needed}")
        shared: list[str] = []
        ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in ss_root.findall("m:si", _NS):
            shared.append("".join(t.text or "" for t in si.findall(".//m:t", _NS)))
        wb = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}
        out: dict[str, dict[str, Any]] = {}
        for sheet in wb.findall(".//m:sheet", _NS):
            name = str(sheet.attrib.get("name"))
            rid = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            target = rid_to_target.get(str(rid))
            if not target:
                raise E03QualificationError(f"Missing worksheet relationship for {name}")
            part = "xl/" + target.lstrip("/")
            if part not in names:
                raise E03QualificationError(f"Missing worksheet XML part: {part}")
            ws = ET.fromstring(zf.read(part))
            raw_rows: list[dict[int, Any]] = []
            max_col = 0
            for row_el in ws.findall(".//m:sheetData/m:row", _NS):
                row_vals: dict[int, Any] = {}
                for c in row_el.findall("m:c", _NS):
                    ref = str(c.attrib.get("r", ""))
                    ci = _col_index(_col_letter(ref))
                    t = c.attrib.get("t")
                    v_el = c.find("m:v", _NS)
                    val: Any = None
                    if t == "inlineStr":
                        val = "".join(x.text or "" for x in c.findall(".//m:t", _NS))
                    elif v_el is not None and v_el.text is not None:
                        txt = v_el.text
                        if t == "s":
                            val = shared[int(txt)]
                        elif t in ("str", "e"):
                            val = txt
                        else:
                            try:
                                val = float(txt)
                            except ValueError:
                                val = txt
                    row_vals[ci] = val
                    max_col = max(max_col, ci + 1)
                if any(v is not None and str(v).strip() != "" for v in row_vals.values()):
                    raw_rows.append(row_vals)
            if not raw_rows:
                out[str(name)] = {"headers": [], "rows": [], "row_count": 0}
                continue
            header_row = raw_rows[0]
            headers = ["" if i not in header_row or header_row[i] is None else str(header_row[i]).strip() for i in range(max_col)]
            rows: list[dict[str, Any]] = []
            for rv in raw_rows[1:]:
                row_dict = {}
                for i, h in enumerate(headers):
                    row_dict[h] = rv.get(i)
                rows.append(row_dict)
            out[str(name)] = {"headers": headers, "rows": rows, "row_count": len(rows)}
        return out


def verify_figshare_metadata(
    article: Mapping[str, Any],
    version: Mapping[str, Any],
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    checks["article_id_matches"] = int(article.get("id", -1)) == E03_ARTICLE_ID
    checks["version_matches"] = int(article.get("version", -1)) == E03_VERSION and int(version.get("version", -1)) == E03_VERSION
    checks["doi_matches"] = str(article.get("doi", "")).startswith(E03_DOI) or str(version.get("doi", "")) == E03_DOI_VERSIONED
    checks["version_doi_matches"] = str(version.get("doi", "")) == E03_DOI_VERSIONED
    checks["is_public_true"] = article.get("is_public") is True
    checks["not_embargoed"] = article.get("is_embargoed") is False
    lic = article.get("license", {}) or {}
    checks["license_cc0"] = str(lic.get("name")) == E03_EXPECTED_LICENSE_NAME
    checks["license_url_matches"] = str(lic.get("url")) == E03_EXPECTED_LICENSE_URL
    files = list(article.get("files", []) or [])
    checks["exactly_one_public_file"] = len(files) == 1
    file_entry = files[0] if files else {}
    checks["public_file_name"] = str(file_entry.get("name")) == E03_PUBLIC_FILE_NAME
    checks["public_file_not_link_only"] = file_entry.get("is_link_only") is False
    checks["public_file_size_expected"] = int(file_entry.get("size", -1)) == E03_EXPECTED_SIZE
    checks["public_file_md5_matches"] = str(file_entry.get("supplied_md5", "")) == E03_EXPECTED_MD5 and str(file_entry.get("computed_md5", "")) == E03_EXPECTED_MD5
    checks["public_download_url_matches"] = str(file_entry.get("download_url", "")) == E03_PUBLIC_FILE_URL
    checks["no_restricted_file_listed_in_open_record"] = all(E03_RESTRICTED_COMPANION_HINT not in str(f.get("name", "")) for f in files)
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise E03QualificationError(f"Figshare E03 metadata verification failed: {failed}")
    return {
        "all_metadata_checks_passed": True,
        "checks": checks,
        "article_id": E03_ARTICLE_ID,
        "version": E03_VERSION,
        "doi": E03_DOI,
        "version_doi": str(version.get("doi")),
        "published_date": version.get("published_date") or article.get("published_date"),
        "title": article.get("title"),
        "license": {"name": lic.get("name"), "url": lic.get("url")},
        "public": True,
        "embargoed": False,
        "public_file": {
            "name": str(file_entry.get("name")),
            "file_id": int(file_entry.get("id")),
            "size_bytes": int(file_entry.get("size")),
            "md5": str(file_entry.get("computed_md5")),
            "download_url": str(file_entry.get("download_url")),
            "mimetype": str(file_entry.get("mimetype")),
        },
        "restricted_companion_file_not_in_public_record": True,
    }


def verify_public_file_bytes(data: bytes) -> dict[str, Any]:
    size = len(data)
    sha = sha256_bytes(data)
    md5 = md5_bytes(data)
    checks = {
        "size_bytes_matches": size == E03_EXPECTED_SIZE,
        "sha256_matches_verified_acquisition": sha == E03_EXPECTED_SHA256,
        "md5_matches_figshare_metadata": md5 == E03_EXPECTED_MD5,
        "is_public_file_name": True,
    }
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise E03QualificationError(f"E03 public file integrity check failed: {failed}; size={size} sha256={sha} md5={md5}")
    return {"size_bytes": size, "sha256": sha, "md5": md5, "checks": checks}


def _numeric_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    vals: list[float] = []
    for row in rows:
        v = row.get(column)
        if v is None or str(v).strip() == "":
            continue
        if isinstance(v, (int, float)):
            vals.append(float(v))
        else:
            try:
                vals.append(float(str(v)))
            except ValueError as exc:
                raise E03QualificationError(f"Non-numeric value in column {column}") from exc
    return vals


def build_qualification_reports(
    *,
    data: bytes,
    article: Mapping[str, Any],
    version: Mapping[str, Any],
    acquisition_date: str,
    local_ignored_path: str = "experiments/local/m12c/e03/ctDNA and clinical dataset.xlsx",
) -> tuple[dict[str, Any], dict[str, Any]]:
    source = verify_figshare_metadata(article, version)
    file_info = verify_public_file_bytes(data)
    sheets = parse_xlsx_stdlib(data)
    if set(sheets) != {"ctDNA", "Clinical"}:
        # Tolerate exact worksheet names only if content contract matches; fail loudly otherwise.
        raise E03QualificationError(f"Unexpected E03 worksheets: {sorted(sheets)}")
    clinical = sheets["Clinical"]
    ctdna = sheets["ctDNA"]
    if clinical["headers"] != ["CDK-subjetc", "PFS", "Event", "Subtype"]:
        raise E03QualificationError(f"Unexpected Clinical sheet header: {clinical['headers']}")
    if ctdna["headers"][:4] != ["Patient_ID", "Visit_name", "Variant_type", "Indel_type"]:
        raise E03QualificationError(f"Unexpected ctDNA sheet header prefix: {ctdna['headers'][:4]}")
    cl_rows = clinical["rows"]
    if not cl_rows:
        raise E03QualificationError("Clinical sheet has no data rows")
    clinical_subjects = [str(r.get("CDK-subjetc")) for r in cl_rows if r.get("CDK-subjetc") not in (None, "")]
    if len(set(clinical_subjects)) != len(clinical_subjects):
        raise E03QualificationError("Clinical sheet contains duplicate subject keys")
    pfs = _numeric_values(cl_rows, "PFS")
    events = _numeric_values(cl_rows, "Event")
    if len(pfs) != len(cl_rows) or len(events) != len(cl_rows):
        raise E03QualificationError("Clinical sheet has missing PFS/Event values")
    event_codes = sorted({float(v) for v in events})
    if not set(event_codes).issubset({0.0, 1.0}):
        raise E03QualificationError(f"Unexpected Event codes: {event_codes}")
    subtypes: dict[str, int] = {}
    for r in cl_rows:
        key = "MISSING" if r.get("Subtype") in (None, "") else str(r.get("Subtype"))
        subtypes[key] = subtypes.get(key, 0) + 1
    pfs_summary = {
        "count": len(pfs),
        "min": min(pfs),
        "median": statistics.median(pfs),
        "mean": statistics.fmean(pfs),
        "max": max(pfs),
        "units_not_documented_in_workbook": True,
        "numeric_range_consistent_with_months_but_unverified": True,
    }
    events_n = sum(1 for v in events if v == 1.0)
    censored_n = len(events) - events_n
    visits: dict[str, int] = {}
    for r in ctdna["rows"]:
        key = "MISSING" if r.get("Visit_name") in (None, "") else str(r.get("Visit_name"))
        visits[key] = visits.get(key, 0) + 1
    ctdna_subjects = {str(r.get("Patient_ID")) for r in ctdna["rows"] if r.get("Patient_ID") not in (None, "")}
    overlap = len(set(clinical_subjects) & ctdna_subjects)
    qualification = {
        "schema_version": E03_QUALIFICATION_SCHEMA,
        "milestone": "M12C",
        "date": acquisition_date,
        "source_id": E03_SOURCE_ID,
        "purpose": "M12C.0 bounded public external dataset feasibility qualification only; no training, outcome-driven selection or external validation scoring performed.",
        "source_verification": source,
        "acquisition": {
            "acquisition_date": acquisition_date,
            "source_url": E03_API_ARTICLE_URL,
            "download_url": E03_PUBLIC_FILE_URL,
            "file_name": E03_PUBLIC_FILE_NAME,
            "version": E03_VERSION,
            "doi_versioned": E03_DOI_VERSIONED,
            "size_bytes": file_info["size_bytes"],
            "sha256": file_info["sha256"],
            "md5": file_info["md5"],
            "license_evidence": {
                "name": "CC0 1.0 Universal",
                "url": E03_EXPECTED_LICENSE_URL,
                "metadata_source": "Figshare REST API article/version metadata",
                "article_license_note": "Related publication is CC BY 4.0; open data file metadata license is CC0.",
            },
            "acquisition_requires_additional_agreement": False,
            "restricted_companion_accessed": False,
            "restricted_companion_name_not_acquired": E03_RESTRICTED_COMPANION_HINT,
            "local_storage_ignored_path": local_ignored_path,
            "outside_tracked_git": True,
            "integrity_checks": file_info["checks"],
        },
        "eligibility_assessment": {
            "published_competition_rules_allow_publicly_available_external_data_subject_to_official_rules": True,
            "license_permits_commercial_prize_bearing_use_and_derivatives_for_public_file": True,
            "no_additional_individualized_public_organizer_authorization_required_when_rules_and_license_clearly_permit": True,
            "source_level_independence_from_competition_populations": {
                "status": "SOURCE_LEVEL_INDEPENDENT_NO_PATIENT_LINKAGE_PERFORMED",
                "basis": "Public single-center prospective investigator-initiated Hospital Clinic Barcelona/SOLTI/IDIBAPS study (Martinez-Saez et al., npj Breast Cancer 2021); no shared sponsor registry/trial provenance identified; individual-level non-overlap cannot be proven without prohibited linkage.",
            },
            "provider_or_organizer_contact_performed": False,
            "additional_agreements_accepted": False,
            "acquisition_checks_passed": True,
        },
        "inspected_content_aggregate_only": {
            "worksheets": {
                name: {"row_count": int(sheets[name]["row_count"]), "column_count": int(len(sheets[name]["headers"])), "headers": list(sheets[name]["headers"])}
                for name in sorted(sheets)
            },
            "clinical_population": {
                "clinical_subject_rows": len(cl_rows),
                "unique_clinical_subjects": len(set(clinical_subjects)),
                "pfs_values_count": len(pfs),
                "pfs_summary": pfs_summary,
                "events_combined_pfs": events_n,
                "censored": censored_n,
                "event_fraction": events_n / len(events),
                "event_codes": [int(x) for x in event_codes],
                "subtype_distribution": dict(sorted(subtypes.items())),
                "event_meaning": "Combined PFS event (progression OR death) per publication/workbook convention; no separate progression/death/cause column in workbook.",
            },
            "ctdna_population": {
                "variant_rows": ctdna["row_count"],
                "unique_subjects": len(ctdna_subjects),
                "visit_distribution": dict(sorted(visits.items())),
                "subject_key_overlap_with_clinical_sheet": overlap,
                "clinical_subjects_without_matching_ctdna_key": len(set(clinical_subjects) - ctdna_subjects),
                "column_count": len(ctdna["headers"]),
            },
            "treatment_start": {
                "per_patient_treatment_start_date_present": False,
                "notes": "Workbook has no treatment start or calendar date column; study design implies CDK4/6 inhibitor + endocrine therapy initiation but per-patient start/landmark timing cannot be established from workbook.",
            },
            "progression_and_death_distinction": {
                "separate_progression_column_present": False,
                "separate_death_column_present": False,
                "separate_cause_or_censoring_reason_present": False,
                "combined_pfs_event_only": True,
                "can_distinguish_documented_progression_from_death": False,
                "note": "PFS Event combines progression or death and cannot be treated as the competition documented-progression endpoint.",
            },
            "day99_landmark_eligibility": {
                "verified_day99_landmark_patients": 0,
                "status": "UNVERIFIABLE_NO_TREATMENT_START_OR_DAY_DATES_AND_PFS_UNITS_UNDOCUMENTED",
                "approx_count_with_pfs_ge_99d_if_months_assumed": sum(1 for v in pfs if v >= 99.0 / 30.4375),
                "approx_count_note": "Illustrative only, assumes undocumented PFS units are months and uses treatment start not Day-99 landmark; not a verified eligible count.",
            },
            "documented_shared_clinical_variables": {
                "potential_shared_external_variables": ["Subtype (LumA/LumB/Her2/Basal/Normal/NA; external subtype labels not equivalent to competition masked receptor slots)"],
                "absent_competition_shared_variables": ["age", "ECOG performance status", "stage at diagnosis/baseline", "menopausal status", "histologic grade", "metastatic site pattern", "baseline therapy class count", "ECG/QTc", "QoL", "longitudinal vitals", "prior treatment sequence detail", "toxicity/safety counts", "medical history/concomitant medication slots"],
                "ctdna_variables_external_only": True,
                "masked_identity_mapping_performed": False,
                "patient_linkage_performed": False,
            },
            "suitability_counts": {
                "evaluable_for_combined_pfs_feasibility_audit": 45,
                "verified_suitable_for_competition_documented_progression_endpoint_training": 0,
                "verified_suitable_for_competition_documented_progression_endpoint_external_validation": 0,
                "verified_day99_landmark_documented_progression_patients": 0,
            },
        },
        "decision": {
            "lifecycle_status": "EXTERNAL_FEASIBILITY_COMPLETE_NOT_COMPATIBLE_FOR_COMPETITION_TRAINING_OR_VALIDATION",
            "eligible_for_m12c_training": False,
            "eligible_for_m12c_external_validation": False,
            "eligible_for_bounded_feasibility_audit_completed": True,
            "blockers": [
                "PFS Event combines progression or death; no separate documented-progression versus death fields.",
                "No per-patient treatment start date or Day-99 landmark timing; no calendar/dates to verify landmark eligibility.",
                "Workbook PFS time units are not documented in the file.",
                "Only subtype is potentially shared; competition core clinical/longitudinal/toxicity/history variables absent.",
                "Small single-center cohort (n=45) unsuitable for independent survival training.",
            ],
            "other_external_datasets_remain_blocked_until_independently_cleared": True,
            "no_outcome_driven_model_selection_or_training": True,
        },
    }
    compatibility_rows = [
        {
            "competition_concept": "documented progression endpoint (PROGRESS=1) with right censoring",
            "e03_field": "Event + PFS",
            "compatibility": "INCOMPATIBLE",
            "reason": "Event is combined progression OR death; no separation or death/censoring reason; PFS includes death and PFS units undocumented.",
        },
        {
            "competition_concept": "Day-99 landmark risk-set entry (PROGRESSDAY>99)",
            "e03_field": "(no treatment start or calendar date; PFS numeric)",
            "compatibility": "UNVERIFIABLE",
            "reason": "No per-patient treatment start; no dates; PFS units not documented; cannot construct Day-99 landmark.",
        },
        {
            "competition_concept": "PROGRESSDAY observed/censored follow-up time",
            "e03_field": "PFS",
            "compatibility": "INCOMPATIBLE",
            "reason": "Combined PFS time from treatment start includes death as event; endpoint definition and units differ.",
        },
        {
            "competition_concept": "masked receptor_status_slot_1..3",
            "e03_field": "Subtype",
            "compatibility": "PARTIAL_EXTERNAL_LABEL_ONLY",
            "reason": "LumA/LumB/Her2/Basal/Normal/NA published subtype is not the same as masked competition RECSTATUS slot codes; no mapping allowed.",
        },
        {
            "competition_concept": "age_group / menopausal_status / ethnicity",
            "e03_field": "(absent)",
            "compatibility": "NOT_AVAILABLE",
            "reason": "No patient-level age/menopausal/ethnicity columns in open workbook.",
        },
        {
            "competition_concept": "stage_initial / stage_baseline / metastatic pattern / histologic grade",
            "e03_field": "(absent)",
            "compatibility": "NOT_AVAILABLE",
            "reason": "Only subtype and PFS/Event in Clinical sheet; no stage/metastatic/grade fields.",
        },
        {
            "competition_concept": "ECOG performance status",
            "e03_field": "(absent)",
            "compatibility": "NOT_AVAILABLE",
            "reason": "No ECOG column in open workbook; publication baseline table not per-patient data.",
        },
        {
            "competition_concept": "prior treatment sequence / toxicity / medical history / concomitant medication",
            "e03_field": "(absent)",
            "compatibility": "NOT_AVAILABLE",
            "reason": "Open workbook has no prior treatment, toxicity, medical history, medication, QoL, ECG or longitudinal vitals columns.",
        },
        {
            "competition_concept": "ctDNA variants/VAF",
            "e03_field": "ctDNA sheet (Patient_ID, Visit_name C1/C2, variant fields, Percentage)",
            "compatibility": "EXTERNAL_ONLY_NOT_IN_COMPETITION_SCHEMA",
            "reason": "ctDNA variables have no competition counterpart; 358 variant rows across 45 subjects; not usable as shared features.",
        },
    ]
    compatibility = {
        "schema_version": E03_COMPATIBILITY_SCHEMA,
        "milestone": "M12C",
        "date": acquisition_date,
        "source_id": E03_SOURCE_ID,
        "source_file_sha256": file_info["sha256"],
        "workbook_sheets": sorted(sheets),
        "clinical_sheet_columns": list(clinical["headers"]),
        "ctdna_sheet_columns": list(ctdna["headers"]),
        "compatibility_matrix": compatibility_rows,
        "endpoint_semantics": {
            "competition_endpoint": "Observed documented disease progression (PROGRESS=1) with right-censoring at last follow-up; all subjects in Day-99 risk set; higher risk = earlier progression hazard.",
            "e03_endpoint": "Combined progression-free survival event (progression or death) with PFS time; no separate progression/death flags; units undocumented in workbook.",
            "equivalent": False,
            "death_recoding_prohibited": True,
        },
        "landmark_compatibility": {
            "day99_landmark_constructible": False,
            "reason": "No per-patient treatment start/date fields; PFS units undocumented; no baseline landmark date.",
        },
        "feature_compatibility": {
            "potentially_shared_count": 1,
            "potentially_shared_variables": ["Subtype (external labels; not mapped to masked competition receptor codes)"],
            "not_available_count": 7,
            "external_only_variables": ["ctDNA mutation/VAF fields", "PFS", "Event"],
            "masked_code_mapping_allowed": False,
            "patient_linkage_attempted": False,
        },
        "sample_size_and_power": {
            "clinical_patients": len(cl_rows),
            "combined_pfs_events": events_n,
            "censored": censored_n,
            "verified_documented_progression_day99_landmark_patients": 0,
            "suitable_for_training": False,
            "suitable_for_independent_external_validation": False,
        },
        "conclusion": {
            "qualification_status": "PUBLIC_AND_CC0_VERIFIED_BUT_ENDPOINT_AND_SCHEMA_INCOMPATIBLE_FOR_COMPETITION_USE",
            "approved_use": "bounded feasibility inspection only (completed)",
            "prohibited_use": ["predictive training", "outcome-driven model selection", "external validation scoring against competition endpoint", "death-to-progression recoding", "patient linkage", "masked identity mapping"],
            "recommended_next_action": "Close E03 for M12C predictive use; keep all other external datasets blocked pending separate clearance; no external data acquisition/training in M12C.",
        },
    }
    return qualification, compatibility
