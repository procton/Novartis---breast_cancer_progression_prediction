from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from novartis_pfs.m20.erratum import (
    CORRECTED_COLUMNS,
    K03_15FOLD_PRIMARY,
    K03_5FOLD_REPEAT_2027_PRIMARY,
    build_corrected_comparison_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "reports/m18_historical_opportunity_matrix.csv"
CORRECTED = ROOT / "reports/m18_1_corrected_comparison_matrix.csv"
INTEGRITY = ROOT / "reports/m18_1_comparison_integrity.json"
MARKDOWN = ROOT / "reports/M18_1_comparison_matrix_erratum.md"


def test_historical_m18_matrix_preserved_and_corrected_rows_complete() -> None:
    integrity = json.loads(INTEGRITY.read_text(encoding="utf-8"))
    assert hashlib.sha256(HISTORICAL.read_bytes()).hexdigest() == integrity["historical_m18_matrix_sha256"]
    with CORRECTED.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == integrity["corrected_row_count"] == 163
    assert tuple(rows[0].keys()) == tuple(CORRECTED_COLUMNS)
    for row in rows:
        for key in (
            "candidate_id", "original_milestone", "evaluation_population", "repeat_seeds",
            "fold_count", "candidate_primary_c_index", "primary_comparator_id",
            "comparator_primary_c_index_same_folds", "candidate_minus_comparator_delta",
            "evidence_provenance_source_report", "verification_status",
        ):
            assert row[key] not in (None, "")
        assert row["primary_comparator_id"] == "REF_K03_THREE_FAMILY_ENSEMBLE"


def test_scope_specific_comparators_and_m7_correction_examples() -> None:
    integrity = json.loads(INTEGRITY.read_text(encoding="utf-8"))
    assert integrity["scope_counts"] == {
        "full_15_frozen_outer_folds_three_repeats": 99,
        "repeat_2027_five_outer_folds": 64,
    }
    ex = integrity["explicit_comparator_examples"]
    k02 = ex["M7:REF_K02_AFT_ECOG_CLEAN"]
    mod = ex["M7:M7_AFT_ECOG_MOD"]
    assert k02["k03_primary_same_scope"] == pytest.approx(K03_15FOLD_PRIMARY, abs=1e-15)
    assert k02["corrected_candidate_minus_k03_delta"] == pytest.approx(-0.007061499988128883, abs=1e-12)
    assert k02["historical_m18_clean_delta_vs_k03"] == pytest.approx(0.014299861909000011, abs=1e-12)
    assert mod["corrected_candidate_minus_k03_delta"] == pytest.approx(-0.006649444286128903, abs=1e-12)
    assert mod["historical_m18_clean_delta_vs_k03"] == pytest.approx(0.00041205570199998043, abs=1e-12)
    assert integrity["audit_flag_counts"]["HISTORICAL_M7_REPORTED_K02_DELTA_IN_K03_COLUMN"] == 16
    assert integrity["audit_flag_counts"]["HISTORICAL_CLEAN_DELTA_MISSING_CORRECTED"] == 6
    assert integrity["audit_flag_counts"]["HISTORICAL_MATRIX_OMITTED_EVALUATION_SCOPE_REPEAT_2027_ONLY"] == 64


def test_corrected_matrix_rebuild_is_deterministic() -> None:
    result1 = build_corrected_comparison_matrix(ROOT)
    result2 = build_corrected_comparison_matrix(ROOT)
    assert result1["integrity"] == result2["integrity"]
    # Every 5-fold row uses repeat-2027 K03 comparator; 15-fold rows use accepted 15-fold K03.
    for row in result1["rows"]:
        expected = K03_5FOLD_REPEAT_2027_PRIMARY if row["fold_count"] == 5 else K03_15FOLD_PRIMARY
        assert row["comparator_primary_c_index_same_folds"] == pytest.approx(expected, abs=1e-15)
        assert row["candidate_minus_comparator_delta"] == pytest.approx(
            row["candidate_primary_c_index"] - expected, abs=1e-12
        )


def test_erratum_markdown_states_verified_defect_and_preservation() -> None:
    text = MARKDOWN.read_text(encoding="utf-8")
    assert "M18.1" in text
    assert "-0.007061499988" in text
    assert "byte-unchanged" in text
    assert "163" in text
