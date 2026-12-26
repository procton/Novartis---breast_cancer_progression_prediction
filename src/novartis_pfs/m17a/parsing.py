"""Safe static parsing utilities for public E13 assets.

No external workbook row is returned to committed evidence, no workbook is
written to disk, no notebook is executed and no serialized model is unpickled.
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
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np

MAX_XLSX_BYTES = 5_000_000
MAX_ZIP_ENTRIES = 200
MAX_XML_BYTES = 10_000_000
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class M17AParsingError(RuntimeError):
    """Invalid or unsafe public asset payload."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _read_xml(zf: zipfile.ZipFile, name: str) -> ET.Element:
    info = zf.getinfo(name)
    if info.file_size > MAX_XML_BYTES:
        raise M17AParsingError(f"XML member too large: {name}")
    return ET.fromstring(zf.read(name))


def _col_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    if not letters:
        raise M17AParsingError(f"Invalid cell reference: {ref}")
    n = 0
    for ch in letters:
        n = n * 26 + (ord(ch.upper()) - 64)
    return n - 1


def _cell_value(cell: ET.Element, shared: Sequence[str]) -> Any:
    ctype = cell.attrib.get("t")
    v = cell.find("m:v", NS)
    isel = cell.find("m:is", NS)
    if ctype == "s" and v is not None and v.text is not None:
        idx = int(v.text)
        if idx < 0 or idx >= len(shared):
            raise M17AParsingError("Shared string index out of bounds")
        return shared[idx]
    if ctype == "inlineStr" and isel is not None:
        return "".join(t.text or "" for t in isel.findall(".//m:t", NS))
    if ctype == "b" and v is not None:
        return v.text == "1"
    if ctype in ("str", "e") and v is not None:
        return v.text
    if v is not None and v.text is not None:
        try:
            return float(v.text)
        except ValueError:
            return v.text
    return None


def parse_xlsx_sheets(data: bytes) -> list[dict[str, Any]]:
    """Parse workbook into raw headers/rows using stdlib only (internal use)."""

    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise M17AParsingError("Workbook payload must be non-empty bytes")
    if len(data) > MAX_XLSX_BYTES:
        raise M17AParsingError(f"Workbook exceeds size guard: {len(data)}")
    try:
        zf = zipfile.ZipFile(io.BytesIO(bytes(data)))
    except zipfile.BadZipFile as exc:
        raise M17AParsingError("Invalid XLSX zip payload") from exc
    with zf:
        names = zf.namelist()
        if len(names) > MAX_ZIP_ENTRIES:
            raise M17AParsingError("Too many workbook zip members")
        required = ["xl/workbook.xml", "xl/_rels/workbook.xml.rels"]
        if any(n not in names for n in required):
            raise M17AParsingError("Missing workbook structure members")
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root = _read_xml(zf, "xl/sharedStrings.xml")
            for si in root.findall("m:si", NS):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", NS)))
        wb = _read_xml(zf, "xl/workbook.xml")
        rels_root = _read_xml(zf, "xl/_rels/workbook.xml.rels")
        rels: dict[str, str] = {}
        for rel in list(rels_root):
            rid = rel.attrib.get("Id")
            target = rel.attrib.get("Target")
            if rid and target:
                rels[rid] = target
        sheets: list[dict[str, Any]] = []
        for sh in wb.findall(".//m:sheets/m:sheet", NS):
            name = sh.attrib.get("name", "Sheet")
            rid = sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = rels.get(rid, "")
            if target.startswith("/"):
                target = target[1:]
            if not target.startswith("xl/"):
                target = "xl/" + target
            if target not in names:
                raise M17AParsingError(f"Workbook sheet member missing: {target}")
            root = _read_xml(zf, target)
            rows: list[list[Any]] = []
            for row in root.findall(".//m:sheetData/m:row", NS):
                vals: dict[int, Any] = {}
                for cell in row.findall("m:c", NS):
                    idx = _col_index(cell.attrib.get("r", "A1"))
                    vals[idx] = _cell_value(cell, shared)
                if vals:
                    rows.append([vals.get(i) for i in range(max(vals) + 1)])
            sheets.append({"sheet": name, "rows": rows, "member": target})
        return sheets


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def _numeric_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, str):
        txt = value.strip()
        if not txt:
            return None
        try:
            v = float(txt)
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


def aggregate_sheet(sheet: Mapping[str, Any]) -> dict[str, Any]:
    rows = list(sheet.get("rows", []))
    if not rows:
        return {"sheet": sheet.get("sheet"), "row_count": 0, "column_count": 0, "headers": [], "columns": [], "binary_value_counts": {}, "missing_counts": {}}
    headers = [str(x).strip() if x is not None else f"col_{i}" for i, x in enumerate(rows[0])]
    if len(set(headers)) != len(headers):
        raise M17AParsingError("Duplicate workbook headers")
    data_rows = []
    for raw in rows[1:]:
        r = list(raw) + [None] * (len(headers) - len(raw))
        r = r[: len(headers)]
        if any(not _is_missing(v) for v in r):
            data_rows.append(r)
    columns: list[dict[str, Any]] = []
    missing_counts: dict[str, int] = {}
    binary_counts: dict[str, dict[str, int]] = {}
    for idx, header in enumerate(headers):
        values = [row[idx] for row in data_rows]
        nonmissing = [v for v in values if not _is_missing(v)]
        missing = len(values) - len(nonmissing)
        missing_counts[header] = missing
        unique_repr = set()
        numeric: list[float] = []
        all_numeric = bool(nonmissing)
        for v in nonmissing:
            try:
                unique_repr.add(str(v))
            except Exception:
                unique_repr.add(repr(v))
            num = _numeric_value(v)
            if num is None:
                all_numeric = False
            else:
                numeric.append(num)
        rec: dict[str, Any] = {
            "header": header, "missing": missing, "nonmissing": len(nonmissing),
            "unique_nonmissing": len(unique_repr),
        }
        if all_numeric and numeric:
            arr = np.asarray(numeric, dtype=float)
            rec.update({
                "kind": "numeric", "min": float(np.min(arr)), "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "sd_pop": float(np.std(arr, ddof=0)),
                "median": float(np.median(arr)),
            })
            if set(numeric).issubset({0.0, 1.0}):
                binary_counts[header] = {str(int(k)): int(np.sum(arr == k)) for k in sorted(set(numeric))}
        else:
            rec["kind"] = "string_or_mixed"
        columns.append(rec)
    return {
        "sheet": sheet.get("sheet"), "row_count": len(data_rows), "column_count": len(headers),
        "headers": headers, "columns": columns, "missing_counts": missing_counts,
        "binary_value_counts": binary_counts,
    }


def _sheet_table(data: bytes, sheet_index: int = 0) -> tuple[list[str], list[list[Any]]]:
    sheets = parse_xlsx_sheets(data)
    if not sheets:
        raise M17AParsingError("Workbook contains no sheets")
    sheet = sheets[sheet_index]
    rows = list(sheet["rows"])
    if not rows:
        raise M17AParsingError("Workbook sheet is empty")
    headers = [str(x).strip() if x is not None else f"col_{i}" for i, x in enumerate(rows[0])]
    data_rows: list[list[Any]] = []
    for raw in rows[1:]:
        r = list(raw) + [None] * (len(headers) - len(raw))
        r = r[: len(headers)]
        if any(not _is_missing(v) for v in r):
            data_rows.append(r)
    return headers, data_rows


def _float_column(headers: Sequence[str], rows: Sequence[Sequence[Any]], name: str) -> np.ndarray:
    if name not in headers:
        raise M17AParsingError(f"Required column missing: {name}")
    idx = list(headers).index(name)
    vals: list[float] = []
    for row in rows:
        v = _numeric_value(row[idx])
        if v is None:
            raise M17AParsingError(f"Non-finite/missing numeric value in {name}")
        vals.append(v)
    return np.asarray(vals, dtype=float)


def inspect_validation_workbook(data: bytes, expected_headers: Sequence[str]) -> dict[str, Any]:
    """Aggregate-only validation workbook inspection; no rows are returned."""

    headers, rows = _sheet_table(data)
    if tuple(headers) != tuple(expected_headers):
        raise M17AParsingError(f"Validation workbook headers mismatch: {headers}")
    sheet_agg = aggregate_sheet({"sheet": "Sheet1", "rows": [headers] + rows})
    pd_values = _float_column(headers, rows, "PD")
    if not set(np.unique(pd_values)).issubset({0.0, 1.0}):
        raise M17AParsingError("PD must be binary 0/1")
    pfs = _float_column(headers, rows, "PFS")
    if not bool(np.isfinite(pfs).all()) or float(np.min(pfs)) <= 0.0:
        raise M17AParsingError("PFS must be positive finite months")
    events = int(np.sum(pd_values == 1.0))
    censored = int(len(rows) - events)
    threshold = 99.0 / 30.4375
    gt = pfs > threshold
    le = ~gt
    outcome_summary = {
        "n_patients": int(len(rows)),
        "events_pd_1": events,
        "censored_pd_0": censored,
        "event_fraction": float(events / len(rows)),
        "pfs_months": {
            "unit": "months_per_repository_readme",
            "min": float(np.min(pfs)), "max": float(np.max(pfs)),
            "mean": float(np.mean(pfs)), "sd_pop": float(np.std(pfs, ddof=0)),
            "median": float(np.median(pfs)),
            "quantiles": {str(q): float(np.quantile(pfs, float(q))) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        },
        "combined_event_note": "PD is a combined progression-free-survival event indicator; the public workbook has no separate death, progression, cause, event-date or censor-date fields.",
    }
    landmark_approx = {
        "descriptive_only_not_a_verified_day99_risk_set": True,
        "threshold_days": 99.0,
        "months_per_30_4375_days": float(threshold),
        "n_pfs_gt_threshold": int(np.sum(gt)),
        "events_pd1_among_gt_threshold": int(np.sum(gt & (pd_values == 1.0))),
        "censored_pd0_among_gt_threshold": int(np.sum(gt & (pd_values == 0.0))),
        "n_pfs_le_threshold": int(np.sum(le)),
        "events_pd1_among_le_threshold": int(np.sum(le & (pd_values == 1.0))),
        "censored_pd0_among_le_threshold": int(np.sum(le & (pd_values == 0.0))),
        "limitations": [
            "PFS is supplied only in months; exact day-level dates and treatment-start/calendar dates are absent.",
            "PD combines progression or death and cannot be separated into documented progression versus death without prohibited recoding.",
            "No separate event/censor/date fields exist; the approximate count is not an official Day-99 landmark risk set and is never used for model evaluation.",
        ],
    }
    return {
        "sheet_name": "Sheet1",
        "row_count": int(len(rows)),
        "column_count": int(len(headers)),
        "headers": headers,
        "schema_type": "static_template_validation_workbook",
        "column_summaries": sheet_agg["columns"],
        "missing_counts": sheet_agg["missing_counts"],
        "binary_value_counts": sheet_agg["binary_value_counts"],
        "outcome_summary": outcome_summary,
        "approximate_landmark_from_pfs_months": landmark_approx,
        "absent_fields_audit": {
            "patient_id_column_present": any(h.lower() in {"usubjid", "patient_id", "id"} for h in headers),
            "treatment_start_date_column_present": any("start" in h.lower() or "date" in h.lower() for h in headers),
            "calendar_date_columns_present": any("date" in h.lower() or "day" in h.lower() for h in headers),
            "separate_death_field_present": any("death" in h.lower() or "dead" in h.lower() for h in headers),
            "separate_progression_field_present": any("progress" in h.lower() for h in headers if h != "PD"),
            "ecog_column_present": any("ecog" in h.lower() for h in headers),
            "longitudinal_lab_vital_ecg_qol_columns_present": any(
                k in h.lower() for h in headers for k in ("lab", "vital", "ecg", "qol", "score", "weight", "bmi", "bp", "heart")
            ),
            "predictor_columns": [h for h in headers if h not in ("PD", "PFS")],
            "outcome_columns": ["PD", "PFS"],
        },
        "aggregate_only_no_patient_identifiers": True,
    }


def inspect_template_workbook(data: bytes, expected_headers: Sequence[str], *, with_predictions: bool = False) -> dict[str, Any]:
    headers, rows = _sheet_table(data)
    if tuple(headers) != tuple(expected_headers):
        raise M17AParsingError(f"Template workbook headers mismatch: {headers}")
    sheet_agg = aggregate_sheet({"sheet": "Sheet1", "rows": [headers] + rows})
    return {
        "sheet_name": "Sheet1", "row_count": int(len(rows)), "column_count": int(len(headers)),
        "headers": headers, "is_template_not_independent_cohort": True,
        "with_predictions": bool(with_predictions),
        "column_summaries": sheet_agg["columns"],
        "missing_counts": sheet_agg["missing_counts"],
        "binary_value_counts": sheet_agg["binary_value_counts"],
        "values_purpose_note": "Five-row repository template for inference/example output only; never treated as an external validation cohort or survival sample.",
        "aggregate_only_no_patient_identifiers": True,
    }


def static_notebook_audit(data: bytes, *, filename: str) -> dict[str, Any]:
    """Parse notebook JSON statically; never execute any cell or code string."""

    try:
        nb = json.loads(data.decode("utf-8"))
    except Exception as exc:
        raise M17AParsingError(f"Invalid notebook JSON: {filename}") from exc
    cells = nb.get("cells", [])
    if not isinstance(cells, list):
        raise M17AParsingError("Notebook cells missing")
    code_cells = ["".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", "")) for c in cells if c.get("cell_type") == "code"]
    markdown_cells = ["".join(c.get("source", [])) if isinstance(c.get("source"), list) else str(c.get("source", "")) for c in cells if c.get("cell_type") == "markdown"]
    all_code = "\n".join(code_cells)
    code_keywords = {
        "joblib_load_calls": len(re.findall(r"joblib\.load\s*\(", all_code)),
        "coxnet_model_path_mentions": len(re.findall(r"coxnet_model", all_code)),
        "gbm_model_path_mentions": len(re.findall(r"gbm_model", all_code)),
        "sklearn_or_sksurv_imports": len(re.findall(r"^\s*(?:from|import)\s+(?:sksurv|sklearn|lifelines)", all_code, flags=re.M)),
        "predict_survival_function_calls": len(re.findall(r"predict_survival_function\s*\(", all_code)),
        "data_path_validation_mentions": len(re.findall(r"validation_dataset\.xlsx", all_code)),
        "data_path_inference_mentions": len(re.findall(r"Inference_dataset\.xlsx", all_code)),
        "resample_calls": len(re.findall(r"\bresample\s*\(", all_code)),
    }
    # Extract only aggregate metric lines from saved outputs; never print row values.
    output_lines: list[str] = []
    for cell in cells:
        for out in cell.get("outputs", []) or []:
            text_parts: list[str] = []
            if "text" in out:
                t = out["text"]
                text_parts.append("".join(t) if isinstance(t, list) else str(t))
            data_obj = out.get("data", {}) or {}
            if "text/plain" in data_obj:
                t = data_obj["text/plain"]
                text_parts.append("".join(t) if isinstance(t, list) else str(t))
            for part in text_parts:
                for line in str(part).splitlines():
                    s = line.strip()
                    if re.search(r"Concordance|C-index|rows x|columns|number of events observed|Number of Events", s, flags=re.I):
                        output_lines.append(s[:240])
    return {
        "filename": filename,
        "bytes": int(len(data)),
        "sha256": sha256_bytes(data),
        "git_blob_sha1": git_blob_sha1(data),
        "cell_count": len(cells),
        "code_cell_count": len(code_cells),
        "markdown_cell_count": len(markdown_cells),
        "code_character_count": len(all_code),
        "static_code_keyword_counts": code_keywords,
        "saved_output_aggregate_lines": output_lines,
        "executed": False,
        "third_party_code_execution_prohibited": True,
    }


def static_readme_audit(text: str) -> dict[str, Any]:
    required_phrases = [
        "validation_dataset.xlsx", "Inference_dataset.xlsx", "Inference_with_predictions.xlsx",
        "joblib.load", "predict_survival_function", "Binary, 1 if event is observed and 0 if patient is censored",
        "Progression-free survival time, in months",
    ]
    return {
        "bytes": len(text.encode("utf-8")),
        "sha256": sha256_bytes(text.encode("utf-8")),
        "required_statement_presence": {p: (p in text) for p in required_phrases},
        "template_file_mentions": sorted(set(re.findall(r"[A-Za-z0-9_]+\.xlsx", text))),
        "states_validation_workbook_should_not_be_modified": "SHOULD NOT be modified" in text,
        "states_predictor_and_outcome_documentation": "Predictors" in text and "Outcomes" in text,
    }


def static_license_audit(data: bytes) -> dict[str, Any]:
    text = data.decode("utf-8", errors="replace")
    return {
        "bytes": int(len(data)),
        "sha256": sha256_bytes(data),
        "mit_header_present": text.startswith("MIT License"),
        "copyright_line": next((line.strip() for line in text.splitlines() if line.strip().lower().startswith("copyright")), None),
        "commercial_use_words_present": "without restriction" in text and "sell" in text,
        "data_or_model_scope_clause_present": bool(re.search(r"\b(data|dataset|model|weights|patients)\b", text, flags=re.I)),
    }
