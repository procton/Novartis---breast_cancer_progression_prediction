from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from novartis_pfs.m17a.config import EXPECTED_INFERENCE_HEADERS, EXPECTED_VALIDATION_HEADERS, M12C_SELECTED_FEATURES, load_m17a_config
from novartis_pfs.m17a.mapping import MATRIX_FIELDS, build_e13_shared_feature_matrix, summarize_matrix, write_matrix_csv
from novartis_pfs.m17a.parsing import (
    M17AParsingError,
    inspect_template_workbook,
    inspect_validation_workbook,
    parse_xlsx_sheets,
    static_license_audit,
    static_notebook_audit,
    static_readme_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "m17a_targeted_cdk46_external_qualification.json"


def _col_letters(idx: int) -> str:
    n = idx + 1
    out = ""
    while n:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _make_xlsx(headers: list[str], rows: list[list[object]], sheet_name: str = "Sheet1") -> bytes:
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    all_rows = [list(headers)] + [list(r) for r in rows]
    sheet_rows = []
    for r_i, row in enumerate(all_rows, start=1):
        cells = []
        for c_i, val in enumerate(row):
            if val is None or (isinstance(val, str) and val == ""):
                continue
            ref = f"{_col_letters(c_i)}{r_i}"
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                cells.append(f'<c r="{ref}"><v>{val}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(val))}</t></is></c>')
        sheet_rows.append(f'<row r="{r_i}">{"".join(cells)}</row>')
    sheet_xml = f'<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="{ns_main}"><sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
    workbook_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{ns_main}" xmlns:r="{ns_rel}">'
        f'<sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
    return buf.getvalue()


def test_m17a_shared_feature_matrix_coverage_and_classifications() -> None:
    config, _ = load_m17a_config(CONFIG_PATH)
    m5 = json.loads((REPO_ROOT / "reports/m5_feature_space_manifest.json").read_text(encoding="utf-8"))
    m12c = json.loads((REPO_ROOT / "reports/m12c_feature_manifest.json").read_text(encoding="utf-8"))
    rows = build_e13_shared_feature_matrix(config, m5, m12c)
    assert len(rows) == 162
    assert [r["competition_feature"] for r in rows[:146]] == list(m5["spaces"]["F_SHARED_TRANSFER_V2"])
    assert [r["competition_feature"] for r in rows[146:]] == list(M12C_SELECTED_FEATURES)
    assert all(set(r) == set(MATRIX_FIELDS) for r in rows)
    assert all(r["classification"] in config["feature_mapping_contract"]["allowed_classifications"] for r in rows)
    compact = [
        str(f["name"]) for f in m5["features"]
        if set(f.get("blocks", [])) <= {"clinical_baseline", "ecog"}
        and str(f["name"]) in set(m5["spaces"]["F_SHARED_TRANSFER_V2"])
    ]
    assert len(compact) == 30
    summary = summarize_matrix(rows, compact)
    assert summary["total_rows"] == 162
    assert summary["base_feature_space_rows"] == 146
    assert summary["m12c_selected_rows"] == 16
    assert summary["by_classification"] == {
        "EXACT_SEMANTIC_MATCH": 0, "DOCUMENTED_COARSENED_MATCH": 4,
        "SOURCE_SPECIFIC_ONLY": 0, "TEMPORALLY_INCOMPATIBLE": 0,
        "AMBIGUOUS_SEMANTICS": 1, "UNSUPPORTED": 157,
    }
    assert summary["matched_features_all"] == ["age_group", "menopausal_status", "metastatic_indicator", "age_group_x_metastatic"]
    assert summary["informative_shared_features"] == ["age_group", "menopausal_status"]
    assert summary["informative_shared_feature_count"] == 2
    assert summary["compact_informative_coverage_count"] == 2
    assert summary["base_transfer_informative_coverage_count"] == 2
    assert summary["masked_slots_all_unsupported"] is True
    by_feat = {r["competition_feature"]: r for r in rows}
    assert by_feat["age_group"]["classification"] == "DOCUMENTED_COARSENED_MATCH"
    assert by_feat["menopausal_status"]["classification"] == "DOCUMENTED_COARSENED_MATCH"
    assert by_feat["metastatic_indicator"]["classification"] == "DOCUMENTED_COARSENED_MATCH"
    assert by_feat["metastatic_site_count"]["classification"] == "AMBIGUOUS_SEMANTICS"
    for prefix in ("metastatic_location_slot_", "receptor_status_slot_", "priormed_class_"):
        for r in rows:
            if r["competition_feature"].startswith(prefix):
                assert r["classification"] == "UNSUPPORTED"
                assert "never" in r["notes"].lower() or "no " in r["notes"].lower()
    assert by_feat["histologic_grade_ordinal"]["classification"] == "UNSUPPORTED"
    assert by_feat["ecog_baseline"]["classification"] == "UNSUPPORTED"
    assert by_feat["m12c_tox_ctc_total"]["classification"] == "UNSUPPORTED"
    csv_text = write_matrix_csv(rows)
    assert csv_text == write_matrix_csv(rows)
    assert "\r\n" not in csv_text and csv_text.endswith("\n")
    assert csv_text == (REPO_ROOT / "reports/m17a_shared_feature_matrix.csv").read_text(encoding="utf-8")


def test_m17a_validation_workbook_static_parser_aggregate_only() -> None:
    headers = list(EXPECTED_VALIDATION_HEADERS)
    rows = [
        [50.0, 1.0, 0.0, 0.0, 90.0, 50.0, 1.0, 20.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [60.0, 0.0, 1.0, 0.0, None, 30.0, 0.0, 15.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 10.0],
        [70.0, 1.0, 0.0, 1.0, 80.0, 0.0, 1.0, None, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 5.0],
        [40.0, None, 0.0, 0.0, 70.0, None, 0.0, 30.0, None, 0.0, 0.0, 1.0, 0.0, 1.0, None, 0.0, 2.0],
    ]
    data = _make_xlsx(headers, rows)
    sheets = parse_xlsx_sheets(data)
    assert len(sheets) == 1 and sheets[0]["sheet"] == "Sheet1"
    agg = inspect_validation_workbook(data, headers)
    assert agg["row_count"] == 4 and agg["column_count"] == 17
    assert agg["outcome_summary"]["n_patients"] == 4
    assert agg["outcome_summary"]["events_pd_1"] == 2
    assert agg["outcome_summary"]["censored_pd_0"] == 2
    assert agg["outcome_summary"]["pfs_months"]["min"] == 1.0
    assert agg["outcome_summary"]["pfs_months"]["max"] == 10.0
    assert agg["outcome_summary"]["pfs_months"]["mean"] == pytest.approx(4.5)
    assert agg["outcome_summary"]["pfs_months"]["median"] == pytest.approx(3.5)
    assert agg["missing_counts"]["Menopausal"] == 1
    assert agg["missing_counts"]["ER"] == 1
    assert agg["missing_counts"]["Ki67"] == 1
    assert agg["missing_counts"]["Histotype"] == 1
    assert agg["missing_counts"]["Sinc"] == 1
    approx = agg["approximate_landmark_from_pfs_months"]
    assert approx["n_pfs_gt_threshold"] == 2
    assert approx["events_pd1_among_gt_threshold"] == 1
    assert approx["censored_pd0_among_gt_threshold"] == 1
    assert approx["n_pfs_le_threshold"] == 2
    assert approx["events_pd1_among_le_threshold"] == 1
    assert approx["censored_pd0_among_le_threshold"] == 1
    assert approx["descriptive_only_not_a_verified_day99_risk_set"] is True
    assert agg["aggregate_only_no_patient_identifiers"] is True
    assert "rows" not in agg  # raw row-level data never returned in aggregate report
    af = agg["absent_fields_audit"]
    assert af["patient_id_column_present"] is False
    assert af["treatment_start_date_column_present"] is False
    assert af["separate_death_field_present"] is False
    assert af["separate_progression_field_present"] is False
    assert af["ecog_column_present"] is False
    assert af["longitudinal_lab_vital_ecg_qol_columns_present"] is False
    assert af["predictor_columns"][0] == "Age" and len(af["predictor_columns"]) == 15
    # Bad headers fail loudly.
    with pytest.raises(M17AParsingError):
        inspect_validation_workbook(data, headers[:-1])


def test_m17a_template_parser_and_parsing_guards() -> None:
    headers = list(EXPECTED_INFERENCE_HEADERS)
    rows = [[50.0, 1.0] + [0.0] * 13 + [1.0, 10.0] for _ in range(5)]
    data = _make_xlsx(headers, rows)
    tpl = inspect_template_workbook(data, headers)
    assert tpl["row_count"] == 5 and tpl["column_count"] == 17
    assert tpl["is_template_not_independent_cohort"] is True
    assert tpl["aggregate_only_no_patient_identifiers"] is True
    assert "rows" not in tpl
    with pytest.raises(M17AParsingError):
        parse_xlsx_sheets(b"not a zip")
    with pytest.raises(M17AParsingError):
        parse_xlsx_sheets(b"x" * 10)


def test_m17a_static_notebook_readme_license_parsing_no_execution() -> None:
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["# test notebook"]},
            {"cell_type": "code", "source": [
                "raise SystemExit('must never execute')\n",
                "model = joblib.load('Models/gbm_model.joblib')\n",
                "risk = model.predict(X)\n",
                "fn = model.predict_survival_function(X)\n",
                "data = pd.read_excel('Datasets/validation_dataset.xlsx')\n",
            ]},
            {"cell_type": "code", "source": ["print('x')"], "outputs": [
                {"output_type": "stream", "text": ["[138 rows x 17 columns]\n", "Concordance Index: 0.74\n", "number of events observed = 78\n"]}
            ]},
        ]
    }
    data = json.dumps(nb).encode("utf-8")
    audit = static_notebook_audit(data, filename="Validation.ipynb")
    assert audit["executed"] is False
    assert audit["cell_count"] == 3 and audit["code_cell_count"] == 2 and audit["markdown_cell_count"] == 1
    assert audit["static_code_keyword_counts"]["joblib_load_calls"] == 1
    assert audit["static_code_keyword_counts"]["predict_survival_function_calls"] == 1
    assert any("Concordance Index: 0.74" in line for line in audit["saved_output_aggregate_lines"])
    assert any("rows x" in line for line in audit["saved_output_aggregate_lines"])
    with pytest.raises(M17AParsingError):
        static_notebook_audit(b"not json", filename="bad.ipynb")
    mit = b"MIT License\n\nCopyright (c) 2025 Luca Mastrantoni\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n... without restriction ... sell ...\n"
    lic = static_license_audit(mit)
    assert lic["mit_header_present"] is True
    assert lic["copyright_line"] == "Copyright (c) 2025 Luca Mastrantoni"
    assert lic["commercial_use_words_present"] is True
    readme = "validation_dataset.xlsx Inference_dataset.xlsx Inference_with_predictions.xlsx joblib.load predict_survival_function Binary, 1 if event is observed and 0 if patient is censored Progression-free survival time, in months SHOULD NOT be modified Predictors Outcomes"
    ra = static_readme_audit(readme)
    assert all(ra["required_statement_presence"].values())
    assert ra["states_validation_workbook_should_not_be_modified"] is True
