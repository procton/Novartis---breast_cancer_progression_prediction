"""M19B nested cross-fitting coverage, isolation and integrity evidence tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from novartis_pfs.m19.config import K03_COMPONENTS
from novartis_pfs.m19.crossfit import (
    M19CrossfitError,
    run_inner_crossfit_with_fitter,
    validate_inner_assignment,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _synthetic_folds(outer: list[str]) -> list[dict]:
    folds = []
    for label in (0, 1, 2):
        va = [p for i, p in enumerate(outer) if i % 3 == label]
        tr = [p for p in outer if p not in set(va)]
        folds.append({"inner_fold": label, "train_ids": tr, "val_ids": va})
    return folds


def test_inner_assignment_coverage_and_rejection() -> None:
    outer = [f"SYN_{i:02d}" for i in range(12)]
    folds = _synthetic_folds(outer)
    assignment = validate_inner_assignment(outer, folds)
    assert set(assignment) == set(outer)
    assert len(assignment) == len(outer)
    assert set(assignment.values()) == {0, 1, 2}
    # Overlap / missing / extra folds rejected.
    bad = [dict(f) for f in folds]
    bad[1] = dict(bad[1])
    bad[1]["val_ids"] = list(bad[1]["val_ids"]) + [bad[0]["val_ids"][0]]
    with pytest.raises(M19CrossfitError):
        validate_inner_assignment(outer, bad)
    bad2 = [dict(f) for f in folds]
    bad2[0] = dict(bad2[0])
    bad2[0]["val_ids"] = list(bad2[0]["val_ids"])[:-1]
    with pytest.raises(M19CrossfitError):
        validate_inner_assignment(outer, bad2)
    with pytest.raises(M19CrossfitError):
        validate_inner_assignment(outer, folds[:2])
    bad3 = [dict(f) for f in folds]
    bad3[0] = dict(bad3[0])
    bad3[0]["train_ids"] = list(bad3[0]["train_ids"]) + ["OUTER_VAL_ID"]
    with pytest.raises(M19CrossfitError):
        validate_inner_assignment(outer, bad3)


def test_generic_crossfit_fitter_has_no_self_target_exposure() -> None:
    outer = [f"SYN_{i:02d}" for i in range(15)]
    folds = _synthetic_folds(outer)
    calls = []
    scored_by = {}

    def fitter(train_ids: list[str], val_ids: list[str], label: int) -> dict:
        calls.append((set(train_ids), set(val_ids), label))
        assert not (set(train_ids) & set(val_ids))
        for p in val_ids:
            assert p not in train_ids
            scored_by[p] = label
        base = 0.1 + 0.05 * label + 0.001 * len(train_ids)
        return {comp: np.full(len(val_ids), base) for comp in K03_COMPONENTS}

    result = run_inner_crossfit_with_fitter(
        outer_train_ids=outer, inner_folds=folds, fitter=fitter, component_names=K03_COMPONENTS
    )
    assert result["fit_count"] == 3
    assert len(calls) == 3
    assert result["component_matrix"].shape == (15, 3)
    assert np.isfinite(result["component_matrix"]).all()
    assert ((result["component_matrix"] >= 0.0) & (result["component_matrix"] <= 1.0)).all()
    assert set(scored_by) == set(outer)
    # Row order of matrix follows outer IDs; fold assignment matches validation labels.
    for i, pid in enumerate(outer):
        label = scored_by[pid]
        assert np.allclose(result["component_matrix"][i], 0.1 + 0.05 * label + 0.001 * 10)
    # Duplicate assignment from fitter rejected when scores duplicate across folds.
    with pytest.raises(M19CrossfitError):
        bad_folds = [dict(f) for f in folds]
        bad_folds[1] = dict(bad_folds[1])
        bad_folds[1]["val_ids"] = list(bad_folds[1]["val_ids"]) + [bad_folds[0]["val_ids"][0]]
        run_inner_crossfit_with_fitter(
            outer_train_ids=outer, inner_folds=bad_folds, fitter=fitter, component_names=K03_COMPONENTS
        )


def test_crossfit_integrity_report_and_m15_parity_evidence() -> None:
    report = _load("m19b_crossfit_integrity.json")
    assert report["fold_count"] == 15
    assert report["inner_model_fit_count_total"] == 135
    assert report["all_fold_checks_passed"] is True
    assert report["nested_crossfit_design"]["outer_folds"] == 15
    assert report["nested_crossfit_design"]["inner_folds_per_outer_fold"] == 3
    assert report["nested_crossfit_design"]["components_refit_per_inner_fold"] == 3
    assert report["nested_crossfit_design"]["inner_preprocessing_and_ecdf_references_training_only"] is True
    assert report["nested_crossfit_design"]["outer_validation_outcome_or_covariate_used_in_training"] is False
    m15 = report["m15_evidence_verification"]
    assert m15["repeat_2027_folds_verified"] == 5
    assert m15["component_matrix_max_abs_diff_vs_stored_m15"] == 0.0
    assert m15["all_available_parity_exact"] is True
    assert len(report["per_fold"]) == 15
    keys = set()
    for fold in report["per_fold"]:
        keys.add((fold["repeat_seed"], fold["outer_fold"]))
        assert fold["outer_train_n"] > 700
        assert fold["inner_model_fit_count"] == 9
        assert len(fold["inner_fold_summaries"]) == 3
        assert fold["checks"]["exactly_three_inner_folds"] is True
        assert fold["checks"]["outer_training_patient_exactly_one_crossfit_vector"] is True
        assert fold["checks"]["no_insample_base_predictions_as_offsets"] is True
        assert sum(fold["inner_fold_assignment_counts"].values()) == fold["outer_train_n"]
        assert len(fold["split_fingerprint"]) == 64
        assert fold["m15_nested_crossfit_parity"]["available"] == (
            fold["repeat_seed"] == 2027
        )
    assert len(keys) == 15
    # Inner-fold score distribution alignment reported.
    align = report["inner_fold_score_distribution_alignment"]
    for comp in K03_COMPONENTS:
        assert comp in align["per_component_inner_fold_mean_range_across_folds"]
        assert align["per_component_inner_fold_mean_range_across_folds"][comp]["max"] >= 0.0
    # No patient identifier in committed crossfit report.
    text = (REPORTS / "m19b_crossfit_integrity.json").read_text(encoding="utf-8")
    assert re.search(r'"[0-9a-f]{16}"', text) is None
    assert "USUBJID" not in text
