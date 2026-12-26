from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from novartis_pfs.m14a.config import ALLOWED_CLASSIFICATIONS, load_m14a_config
from novartis_pfs.m14a.mapping import (
    MATRIX_FIELDS,
    build_shared_feature_matrix,
    feature_matrix_summary,
    matrix_to_csv,
)
from novartis_pfs.m14a.runner import (
    _decode_gbk,
    _e10_landmark_counts,
    _e10_prior_treatment_flags,
    _int_text,
    _numeric,
    _percent,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def matrix_bundle():
    config, _ = load_m14a_config(REPO_ROOT / "configs/m14a_external_transfer_feasibility.json")
    m5 = json.loads((REPO_ROOT / "reports/m5_feature_space_manifest.json").read_text(encoding="utf-8"))
    m12c = json.loads((REPO_ROOT / "reports/m12c_feature_manifest.json").read_text(encoding="utf-8"))
    rows = build_shared_feature_matrix(config, m5, m12c)
    return config, m5, m12c, rows


def test_m14a_shared_feature_matrix_coverage_and_classifications(matrix_bundle) -> None:
    config, m5, m12c, rows = matrix_bundle
    assert len(rows) == 486
    base_names = list(m5["spaces"]["F_SHARED_TRANSFER_V2"])
    selected = config["feature_mapping_contract"]["accepted_manifests"]["m12c_selected_features"]
    assert len(base_names) == 146 and len(selected) == 16
    by_ds = {}
    for row in rows:
        assert set(row) == set(MATRIX_FIELDS)
        assert row["classification"] in ALLOWED_CLASSIFICATIONS
        by_ds.setdefault(row["dataset_id"], []).append(row)
    assert set(by_ds) == {"E10_PHILA_PYROTINIB_HER2_MBC", "E11_TDXd_REAL_WORLD_HER2_MBC", "E12_MARIBOR_EHR_RECURRENCE"}
    for ds, rws in by_ds.items():
        assert len(rws) == 162
        assert [r["competition_feature"] for r in rws[:146]] == base_names
        assert [r["competition_feature"] for r in rws[146:]] == selected
        assert all(r["manifest_source"] == "m5:F_SHARED_TRANSFER_V2" for r in rws[:146])
        assert all(r["manifest_source"] == "m12c_feature_manifest" for r in rws[146:])
    summary = feature_matrix_summary(rows)
    assert summary["total_rows"] == 486
    expected_counts = {
        "E10_PHILA_PYROTINIB_HER2_MBC": {
            "EXACT_SEMANTIC_MATCH": 4, "DOCUMENTED_COARSENED_MATCH": 18,
            "SOURCE_SPECIFIC_ONLY": 6, "TEMPORALLY_INCOMPATIBLE": 1,
            "AMBIGUOUS_SEMANTICS": 2, "UNSUPPORTED": 131,
        },
        "E11_TDXd_REAL_WORLD_HER2_MBC": {
            "EXACT_SEMANTIC_MATCH": 1, "DOCUMENTED_COARSENED_MATCH": 3,
            "SOURCE_SPECIFIC_ONLY": 13, "TEMPORALLY_INCOMPATIBLE": 0,
            "AMBIGUOUS_SEMANTICS": 3, "UNSUPPORTED": 142,
        },
        "E12_MARIBOR_EHR_RECURRENCE": {
            "EXACT_SEMANTIC_MATCH": 0, "DOCUMENTED_COARSENED_MATCH": 3,
            "SOURCE_SPECIFIC_ONLY": 7, "TEMPORALLY_INCOMPATIBLE": 12,
            "AMBIGUOUS_SEMANTICS": 3, "UNSUPPORTED": 137,
        },
    }
    for ds, expected in expected_counts.items():
        got = summary["by_dataset"][ds]["by_classification"]
        for cls in ALLOWED_CLASSIFICATIONS:
            assert got.get(cls, 0) == expected[cls], (ds, cls, got)
    # All six classification values appear in the full matrix.
    overall = set().union(*[set(summary["by_dataset"][d]["by_classification"]) for d in summary["by_dataset"]])
    assert overall == set(ALLOWED_CLASSIFICATIONS)
    # Core E10 shared features have defensible classifications.
    e10 = {r["competition_feature"]: r for r in by_ds["E10_PHILA_PYROTINIB_HER2_MBC"]}
    assert e10["ecog_baseline"]["classification"] == "EXACT_SEMANTIC_MATCH"
    assert e10["age_group"]["classification"] == "DOCUMENTED_COARSENED_MATCH"
    assert e10["vs_weight_baseline"]["classification"] == "EXACT_SEMANTIC_MATCH"
    assert e10["therapy_class_chemotherapy"]["classification"] == "DOCUMENTED_COARSENED_MATCH"
    assert e10["time_since_initial_diagnosis_days"]["classification"] == "AMBIGUOUS_SEMANTICS"
    assert e10["m12c_cm_count_total"]["classification"] == "TEMPORALLY_INCOMPATIBLE"
    # E12 temporal/outcome limitations reflected.
    e12 = {r["competition_feature"]: r for r in by_ds["E12_MARIBOR_EHR_RECURRENCE"]}
    assert e12["time_since_initial_diagnosis_days"]["classification"] == "TEMPORALLY_INCOMPATIBLE"
    assert e12["age_group"]["classification"] == "DOCUMENTED_COARSENED_MATCH"
    assert e12["histologic_grade_ordinal"]["classification"] == "DOCUMENTED_COARSENED_MATCH"
    assert e12["therapy_class_chemotherapy"]["classification"] == "AMBIGUOUS_SEMANTICS"


def test_m14a_masked_code_mappings_are_strictly_forbidden(matrix_bundle) -> None:
    _, _, _, rows = matrix_bundle
    masked_prefixes = ("metastatic_location_slot_", "receptor_status_slot_", "priormed_class_")
    for row in rows:
        feature = row["competition_feature"]
        if feature.startswith(masked_prefixes):
            assert row["classification"] == "UNSUPPORTED", (row["dataset_id"], feature, row["classification"])
            assert "never be mapped" in row["notes"].lower() or "cannot" in row["notes"].lower() or "do not" in row["notes"].lower()
        if row["classification"] in {"EXACT_SEMANTIC_MATCH", "DOCUMENTED_COARSENED_MATCH"}:
            assert not feature.startswith(masked_prefixes)
        if feature in {"m12c_tox_ctc_soc_nonzero_slot_count", "m12c_tox_ctc_hlg_nonzero_slot_count"}:
            assert row["classification"] == "UNSUPPORTED"


def test_m14a_matrix_csv_is_deterministic_and_lf_only(matrix_bundle) -> None:
    _, _, _, rows = matrix_bundle
    csv_text = matrix_to_csv(rows)
    assert csv_text == matrix_to_csv(rows)
    assert "\r\n" not in csv_text
    assert csv_text.endswith("\n")
    parsed = list(csv.DictReader(csv_text.splitlines()))
    assert len(parsed) == 486
    assert list(parsed[0]) == list(MATRIX_FIELDS)
    report_path = REPO_ROOT / "reports/m14a_shared_feature_matrix.csv"
    assert report_path.read_text(encoding="utf-8") == csv_text
    # No patient identifiers in mapping matrix.
    assert "USUBJID" not in csv_text
    assert "record_id" not in csv_text


def test_m14a_parsing_and_landmark_helper_functions() -> None:
    assert _numeric(" 3.5 ") == 3.5
    assert _numeric("") is None and _numeric("abc") is None and _numeric(None) is None
    assert _int_text("1") == 1 and _int_text(None) is None
    assert _percent(1, 4) == 25.0 and _percent(1, 0) is None
    assert _decode_gbk("plain") == "plain"
    # Synthetic treatment-start landmark helper: treatment-start day = (ADT - TRTSDT).days + 1.
    adsl = pd.DataFrame({
        "USUBJID": ["A", "B", "C", "D", "E"],
        "TRTSDT": pd.to_datetime(["2020-01-01"] * 5),
        "RANDDT": pd.to_datetime(["2019-12-31"] * 5),
        "ARM": ["pyrotinib", "placebo", "pyrotinib", "placebo", "pyrotinib"],
    })
    pfs = pd.DataFrame({
        "USUBJID": ["A", "B", "C", "D", "E"],
        "ADT": pd.to_datetime(["2020-04-09", "2020-04-08", "2020-01-01", "2020-05-01", "2020-06-01"]),
        "EVNTDESC": ["疾病进展(PD)", "疾病进展(PD)", "接受新抗肿瘤治疗", "无疾病进展的死亡", "疾病进展(PD)"],
        "CNSR": [0.0, 0.0, 1.0, 0.0, 0.0],
    })
    res = _e10_landmark_counts(pfs, adsl)["treatment_start_TRTSDT"]
    assert res["randomized_n"] == 5
    assert res["landmark_day"] == 99
    # A day 100 (>99) PD event included; B day99 PD excluded; C day1 censored excluded; D death after day99 is separate/censored; E PD included.
    assert res["landmark_n"] == 3
    assert res["early_excluded_total"] == 2
    assert res["early_documented_progression_count"] == 1
    assert res["early_death_without_progression_count"] == 0
    assert res["early_censored_count"] == 1
    assert res["landmark_documented_progression_events"] == 2
    assert res["landmark_death_without_progression_separate"] == 1
    assert res["landmark_other_censored"] == 0
    assert res["landmark_documented_progression_censored_total"] == 1
    assert res["landmark_composite_pfs_including_death_events"] == 3
    assert res["landmark_composite_pfs_censored"] == 0
    rand = _e10_landmark_counts(pfs, adsl)["randomization_RANDDT"]
    # RANDDT is one day earlier than TRTSDT in this synthetic example, so B (day100 from RANDDT) enters landmark,
    # C (day2) excluded, and D (day123) included; same other logic.
    assert rand["landmark_n"] == 4
    # Prior-treatment category parsing helper on synthetic ADCM-shaped data (no patient identifiers reported).
    adcm = pd.DataFrame({
        "USUBJID": ["X", "X", "Y", "Y", "Z"],
        "CMCAT": ["辅助治疗史", "辅助治疗史", "新辅助治疗史", "后续系统性抗肿瘤治疗", "复发转移治疗史"],
        "CMSCAT": ["化疗", "内分泌治疗", "靶向治疗", "化疗", "内分泌治疗"],
    })
    prior = _e10_prior_treatment_flags(adcm, {"X", "Y", "Z"})
    assert prior["any_structured_prior_antineoplastic_record_subjects"] == 3
    assert prior["prior_chemotherapy_subjects"] == 1
    assert prior["prior_endocrine_subjects"] == 2
    assert prior["prior_targeted_therapy_subjects"] == 1
    assert prior["adjuvant_setting_subjects"] == 1
    assert prior["neoadjuvant_setting_subjects"] == 1
    assert prior["recurrence_metastatic_prior_treatment_subjects"] == 1
    assert prior["concomitant_or_followup_rows_total"] == 1
