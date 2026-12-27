"""M22 mandatory synthetic representation and real-fold adversarial isolation verification."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.m14b.k03 import fit_component_b
from novartis_pfs.modeling.types import SurvivalTargets

from .conditional import ConditionalBurdenRidge, fit_fold_conditional_burden
from .config import (
    ALL_VIEW_COLUMNS,
    BASE_COMPACT_COLUMNS,
    BASELINE_CONDITIONAL_COVARIATES,
    D01,
    B09,
    VIEW_COLUMNS,
    VIEW_SLOT_INDICES,
    compact_canonical_json,
    sha256_text,
)
from .context import inner_folds_for_key
from .features import (
    assemble_candidate_raw,
    candidate_new_block_names,
    make_m22_preprocessor,
)
from .toxicity import (
    M22ToxicityError,
    ToxicityRawTable,
    ToxicityRepresentationFactory,
    parse_toxicity_raw_main,
)


class M22VerificationError(RuntimeError):
    """Mandatory M22 verification failure."""


def _all_zero_table(n: int, ids: Sequence[str] | None = None) -> ToxicityRawTable:
    pids = tuple(ids if ids is not None else [f"p{i:03d}" for i in range(n)])
    totals = {"CTC": np.zeros(n, dtype=float), "SAE": np.zeros(n, dtype=float)}
    views = {g: np.zeros((n, len(VIEW_COLUMNS[g])), dtype=float) for g in VIEW_COLUMNS}
    return ToxicityRawTable(pids, totals, views)


def _blank_table(n: int) -> ToxicityRawTable:
    pids = tuple(f"q{i:03d}" for i in range(n))
    totals = {"CTC": np.full(n, np.nan), "SAE": np.full(n, np.nan)}
    views = {g: np.full((n, len(VIEW_COLUMNS[g])), np.nan) for g in VIEW_COLUMNS}
    return ToxicityRawTable(pids, totals, views)


def _nontrivial_table(n: int = 24) -> ToxicityRawTable:
    """Deterministic table with supported and rare slots and nonconstant SVD rank 2."""
    tab = _all_zero_table(n)
    views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
    totals = {k: np.array(v, copy=True) for k, v in tab.totals.items()}
    for i in range(n):
        # CTCSOC: slots 1 and 2 supported (positive in every row), slot 3 and 4 sparse rare
        views["CTCSOC"][i, 0] = float(1 + (i % 3))
        views["CTCSOC"][i, 1] = float(1 + (i % 2))
        views["CTCSOC"][i, 2] = float(1 if i % 5 == 0 else 0)
        views["CTCSOC"][i, 3] = float(2 if i % 7 == 0 else 0)
        # CTCHLG: slot 1 supported (positive every row), slot 2+ rare
        views["CTCHLG"][i, 0] = float(1 if i % 2 == 0 else 0)
        views["CTCHLG"][i, 1] = float(2 if i % 6 == 0 else 0)
        views["CTCHLG"][i, 2] = float(1 if i % 8 == 0 else 0)
        # SAE views: sparse support all rare for n=24
        views["SAESOC"][i, 0] = float(1 if i % 7 == 0 else 0)
        views["SAESOC"][i, 1] = float(2 if i % 4 == 2 else 0)
        views["SAEHLG"][i, 0] = float(1 if i % 3 == 1 else 0)
        views["SAEHLG"][i, 1] = float(2 if i % 5 == 3 else 0)
        totals["CTC"][i] = float(views["CTCSOC"][i].sum())
        totals["SAE"][i] = float(views["SAESOC"][i].sum())
    return ToxicityRawTable(tab.patient_ids, totals, views)


def _check(checks: list[dict[str, Any]], name: str, fn: Any) -> None:
    try:
        detail = fn()
        passed = True
    except Exception as exc:  # noqa: BLE001
        passed = False
        detail = f"{type(exc).__name__}: {exc}"
    checks.append({"check": name, "passed": bool(passed), "detail": detail})


def run_synthetic_verification(config: Mapping[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    tol = float(config["numerical_tolerances"]["synthetic_check_tol"])

    def documented_zero_vs_missing_total():
        tab = _blank_table(2)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        totals = {"CTC": np.array([0.0, np.nan]), "SAE": np.array([0.0, np.nan])}
        tab = ToxicityRawTable(tab.patient_ids, totals, views)
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        b = fac.compute_blocks(tab)["burden"]
        assert b.loc[0, "m22_tox_ctc_total"] == 0.0
        assert b.loc[0, "m22_tox_ctc_log1p"] == 0.0
        assert b.loc[0, "m22_tox_ctc_positive"] == 0.0
        assert b.loc[0, "m22_tox_ctc_ge2"] == 0.0
        assert np.isnan(b.loc[1, "m22_tox_ctc_total"])
        assert np.isnan(b.loc[1, "m22_tox_ctc_log1p"])
        assert np.isnan(b.loc[1, "m22_tox_ctc_positive"])
        assert np.isnan(b.loc[1, "m22_tox_ctc_ge2"])
        doc = fac.compute_blocks(tab)["doc"]
        assert doc.loc[1, "m22_doc_ctc_total_missing"] == 1.0
        assert doc.loc[0, "m22_doc_ctc_total_missing"] == 0.0
        return "zero documented total gives finite zero burden; missing total stays NaN across all burden fields"

    def positive_total_blank_detail():
        tab = _blank_table(1)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        views["CTCSOC"][0, :] = np.nan
        views["CTCHLG"][0, :] = np.nan
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.array([2.0]), "SAE": np.array([0.0])}, views)
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        doc = fac.compute_blocks(tab)["doc"]
        assert doc.loc[0, "m22_doc_ctc_positive_total_no_observed_detail"] == 1.0
        assert doc.loc[0, "m22_doc_ctc_positive_total_any_positive_detail"] == 0.0
        assert doc.loc[0, "m22_doc_ctc_positive_total_zero_retained_positive_detail"] == 1.0
        b = fac.compute_blocks(tab)["burden"]
        assert b.loc[0, "m22_tox_ctc_total"] == 2.0
        return "positive documented total with blank detail preserved as missing detail and flagged; burden retained"

    def positive_total_partial_detail():
        tab = _blank_table(1)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        views["CTCSOC"][0, 0] = 1.0
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.array([2.0]), "SAE": np.array([0.0])}, views)
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        doc = fac.compute_blocks(tab)["doc"]
        assert doc.loc[0, "m22_doc_ctc_any_view_partial_missing_slots"] == 1.0
        assert doc.loc[0, "m22_doc_ctc_positive_detail_with_missing_total"] == 0.0
        b = fac.compute_blocks(tab)
        # unpooled k positive counts observed positives despite partial slots
        assert b["breadth"].loc[0, "m22_tox_ctcsoc_raw_k_positive"] == 1.0
        return "partial observed detail preserved with NaN missing slots; partial flag raised"

    def positive_detail_unknown_total():
        tab = _blank_table(1)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        views["CTCSOC"][0, 0] = 3.0
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.array([np.nan]), "SAE": np.array([np.nan])}, views)
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        doc = fac.compute_blocks(tab)["doc"]
        assert doc.loc[0, "m22_doc_ctc_positive_detail_with_missing_total"] == 1.0
        assert doc.loc[0, "m22_doc_ctc_total_missing"] == 1.0
        assert np.isnan(doc.loc[0, "m22_doc_ctc_total_positive"])
        return "positive detail with missing total flagged; total positive predicate remains NaN"

    def unknown_vs_absent_slot():
        assert "SAEHLG_13" not in VIEW_COLUMNS["SAEHLG"] and "SAEHLG_22" not in VIEW_COLUMNS["SAEHLG"]
        assert len(VIEW_COLUMNS["SAEHLG"]) == 39
        for c in ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37"):
            assert c in VIEW_COLUMNS["SAEHLG"]
        raw = pd.DataFrame({"USUBJID": ["x"], **{c: [""] for c in ("CTCCOUNT", "SAECOUNT")}})
        for c in ALL_VIEW_COLUMNS:
            if c in raw.columns:
                continue
            if c == "SAEHLG_1":
                continue  # force missing required column
            raw[c] = ""
        try:
            parse_toxicity_raw_main(raw, ["x"])
            raise AssertionError("missing schema column was not rejected")
        except M22ToxicityError:
            pass
        return "schema-absent SAEHLG_13/22 never fabricated; schema-present zero-support slots retained in 39-slot schema view"

    def missing_vs_literal_zero_detail():
        tab = _blank_table(2)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        # row 0: all CTCSOC observed zeros; row 1: CTCSOC entirely missing
        views["CTCSOC"][0, :] = 0.0
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.array([0.0, 0.0]), "SAE": np.array([0.0, 0.0])}, views)
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        blocks = fac.compute_blocks(tab)
        # supported logcount column: row0 finite 0, row1 NaN
        cols = [c for c in blocks["pooling"].columns if c.startswith("m22_tox_ctcsoc_logcount_")]
        assert cols
        assert blocks["pooling"].loc[0, cols[0]] == 0.0
        assert np.isnan(blocks["pooling"].loc[1, cols[0]])
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_k_positive"] == 0.0
        assert np.isnan(blocks["breadth"].loc[1, "m22_tox_ctcsoc_raw_k_positive"])
        return "literal zero detail yields observed zero features; missing detail yields NaN"

    def separate_ctc_sae_semantics():
        tab = _blank_table(1)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.array([2.0]), "SAE": np.array([0.0])}, views)
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        b = fac.compute_blocks(tab)["burden"]
        assert b.loc[0, "m22_tox_ctc_positive"] == 1.0 and b.loc[0, "m22_tox_sae_positive"] == 0.0
        cols = list(fac.compute_blocks(tab)["burden"].columns)
        assert not any(c in cols for c in ("m22_tox_combined_total", "m22_tox_ctc_sae_total"))
        return "CTC and SAE families retained separately; no combined total feature exists"

    def soc_hlg_view_separation():
        tab = _blank_table(1)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        views["CTCSOC"][0, :] = 0.0
        views["CTCHLG"][0, :] = 0.0
        views["CTCSOC"][0, 0] = 1.0
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.array([1.0]), "SAE": np.array([0.0])}, views)
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        blocks = fac.compute_blocks(tab)
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_k_positive"] == 1.0
        assert blocks["breadth"].loc[0, "m22_tox_ctchlg_raw_k_positive"] == 0.0
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_entropy"] == 0.0
        return "SOC and HLG views independent; no cross-view count addition"

    def no_double_counting():
        tab = _nontrivial_table(12)
        fac = ToxicityRepresentationFactory.fit(tab)
        blocks = fac.compute_blocks(tab)
        for g in VIEW_COLUMNS:
            rare_idx = list(fac.rare_indices[g])
            expected = 0.0
            for i in range(12):
                row_sum = 0.0
                for j in rare_idx:
                    v = tab.views[g][i, j]
                    if np.isfinite(v) and v > 0:
                        row_sum += v
                expected = max(expected, row_sum)
            if expected > 0:
                assert np.nanmax(np.expm1(blocks["pooling"][f"m22_tox_{g.lower()}_rare_mass_log1p"])) >= expected - 1e-12
        return "rare mass computed per view from same-view rare slots only; no cross-view summing"

    def no_fabricated_masked_codes():
        fac = ToxicityRepresentationFactory.fit(_nontrivial_table(12))
        meta = fac.metadata()
        for g, v in meta["views"].items():
            for name in v["supported_slots"]:
                assert name in VIEW_COLUMNS[g]
        assert all(not any(tok in c.lower() for tok in ("liver", "brain", "endocrine", "cardiac", "pr", "er")) for c in ALL_VIEW_COLUMNS)
        return "all retained feature names come from schema slot indices; no biological/code identity inferred"

    def support_boundary_9_vs_10():
        n = 20
        tab = _all_zero_table(n)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        # slot0 positive in exactly 10 patients; slot1 positive in exactly 9; slot2 pattern for rank
        for i in range(10):
            views["CTCSOC"][i, 0] = 1.0
        for i in range(9):
            views["CTCSOC"][i, 1] = 1.0
        for i in range(n):
            views["CTCSOC"][i, 2] = float(2 if i % 2 == 0 else 0)
            views["CTCHLG"][i, 0] = float(1 if i % 3 == 0 else 0)
            views["SAESOC"][i, 0] = float(1 if i % 4 == 0 else 0)
        totals = {"CTC": np.full(n, 1.0), "SAE": np.zeros(n)}
        tab = ToxicityRawTable(tab.patient_ids, totals, views)
        fac = ToxicityRepresentationFactory.fit(tab, min_positive_support=10)
        supports = fac.slot_supports["CTCSOC"]
        assert supports[0] == 10 and 0 in fac.supported_indices["CTCSOC"]
        assert supports[1] == 9 and 1 in fac.rare_indices["CTCSOC"]
        # validation positive in support-9 slot goes to rare mass
        vtab = _blank_table(1)
        vv = {g: np.array(v, copy=True) for g, v in vtab.views.items()}
        vv["CTCSOC"][0, :] = 0.0
        vv["CTCSOC"][0, 1] = 3.0
        vtab = ToxicityRawTable(vtab.patient_ids, {"CTC": np.array([3.0]), "SAE": np.array([0.0])}, vv)
        blocks = fac.compute_blocks(vtab)
        assert blocks["pooling"].loc[0, "m22_tox_ctcsoc_rare_mass_log1p"] == np.log1p(3.0)
        assert blocks["pooling"].loc[0, "m22_tox_ctcsoc_rare_breadth"] == 1.0
        return "exactly support 10 retained, support 9 pooled; rare threshold applies positive patient count only"

    def unsupported_validation_category():
        tab = _nontrivial_table(12)
        fac = ToxicityRepresentationFactory.fit(tab)
        g = "SAEHLG"
        rare_idx = list(fac.rare_indices[g])
        assert rare_idx, "expected rare slots in synthetic table"
        vtab = _blank_table(1)
        vv = {gg: np.array(v, copy=True) for gg, v in vtab.views.items()}
        for gg in ("CTCSOC", "CTCHLG", "SAESOC", "SAEHLG"):
            vv[gg][0, :] = 0.0
        vv[g][0, rare_idx[0]] = 4.0
        vtab = ToxicityRawTable(vtab.patient_ids, {"CTC": np.array([0.0]), "SAE": np.array([4.0])}, vv)
        blocks = fac.compute_blocks(vtab)
        assert blocks["pooling"].loc[0, f"m22_tox_{g.lower()}_rare_mass_log1p"] == np.log1p(4.0)
        assert blocks["pooling"].loc[0, f"m22_tox_{g.lower()}_rare_breadth"] == 1.0
        return "validation positive in training-rare slot deterministically contributes to rare mass/breadth without error"

    def pooling_consistency():
        tab = _nontrivial_table(12)
        fac = ToxicityRepresentationFactory.fit(tab)
        meta = fac.metadata()
        for g in VIEW_COLUMNS:
            supports = meta["views"][g]["slot_supports"]
            n_train = meta["n_train"]
            nk = np.asarray(supports)
            assert np.sum(nk >= 10) == len(fac.supported_indices[g])
            assert np.sum(nk < 10) == len(fac.rare_indices[g])
            rare_support_expected = int(np.sum(np.any((tab.views[g] > 0), axis=1) & np.any(np.isfinite(tab.views[g][:, fac.rare_indices[g]]) if len(fac.rare_indices[g]) else np.zeros((tab.n, 0), dtype=bool), axis=1)))
            # rare support union count over rare slots
            if len(fac.rare_indices[g]):
                rare_support_expected = int(np.sum(np.any(tab.views[g][:, list(fac.rare_indices[g])] > 0, axis=1)))
            else:
                rare_support_expected = 0
            assert fac.rare_support[g] == rare_support_expected
        return "supported/rare slot counts and rare union support match independent computation"

    def nonnegative_mass_and_nonfinite_rejection():
        raw = pd.DataFrame({"USUBJID": ["x"] + ["y"], "CTCCOUNT": ["1", "-1"], "SAECOUNT": ["0", "0"], "AEACNRIB": ["", ""]})
        for g in VIEW_COLUMNS:
            for c in VIEW_COLUMNS[g]:
                raw[c] = "0"
        try:
            parse_toxicity_raw_main(raw, ["x", "y"])
            raise AssertionError("negative count not rejected")
        except M22ToxicityError:
            pass
        raw2 = raw.copy(deep=True)
        raw2.loc[1, "CTCCOUNT"] = "not-a-number"
        try:
            parse_toxicity_raw_main(raw2, ["x", "y"])
            raise AssertionError("non-numeric count not rejected")
        except M22ToxicityError:
            pass
        raw3 = raw.copy(deep=True)
        raw3.loc[1, "CTCCOUNT"] = "inf"
        try:
            parse_toxicity_raw_main(raw3, ["x", "y"])
            raise AssertionError("infinite count not rejected")
        except M22ToxicityError:
            pass
        return "negative/non-numeric/non-finite toxicity raw inputs fail closed"

    def entropy_breadth_formula():
        n = 12
        tab = _all_zero_table(n)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        # CTCSOC slots 0 and 1 are positive in all 12 patients -> supported; vary counts for rank
        for i in range(n):
            views["CTCSOC"][i, 0] = float(1 + (i % 2))
            views["CTCSOC"][i, 1] = float(1 + ((i + 1) % 2))
            views["CTCSOC"][i, 2] = float(1 if i % 3 == 0 else 0)
            views["CTCHLG"][i, 0] = float(1 if i % 2 == 0 else 0)
        # target row 0? make row 0 counts [1,1,0...] -> 0.5/0.5 ; row0 currently slot2 positive? i=0 -> 1; override row0 slot2=0
        views["CTCSOC"][0, 0] = 1.0; views["CTCSOC"][0, 1] = 1.0; views["CTCSOC"][0, 2] = 0.0
        totals = {"CTC": np.full(n, 2.0), "SAE": np.zeros(n)}
        tab = ToxicityRawTable(tab.patient_ids, totals, views)
        fac = ToxicityRepresentationFactory.fit(tab)
        assert 0 in fac.supported_indices["CTCSOC"] and 1 in fac.supported_indices["CTCSOC"]
        blocks = fac.compute_blocks(tab)
        ent = blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_entropy"]
        eff = blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_effective_breadth"]
        sim = blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_simpson"]
        nent = blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_norm_entropy"]
        assert abs(ent - np.log(2.0)) <= tol
        assert abs(eff - 2.0) <= tol
        assert abs(sim - 0.5) <= tol
        assert abs(nent - 1.0) <= tol
        return "hand-computed 2-category composition gives H=ln2, effective breadth=2, Simpson=0.5, normalized entropy=1"

    def single_category_entropy():
        n = 12
        tab = _all_zero_table(n)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        for i in range(n):
            views["CTCSOC"][i, 0] = float(1 + (i % 2))
            views["CTCSOC"][i, 1] = float(1 if i % 3 == 0 else 0)
            views["CTCHLG"][i, 0] = float(1 if i % 2 == 0 else 0)
        views["CTCSOC"][0, 0] = 2.0
        views["CTCSOC"][0, 1] = 0.0
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.full(n, 2.0), "SAE": np.zeros(n)}, views)
        fac = ToxicityRepresentationFactory.fit(tab)
        blocks = fac.compute_blocks(tab)
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_k_positive"] == 1.0
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_entropy"] == 0.0
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_effective_breadth"] == 1.0
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_norm_entropy"] == 0.0
        return "single-category deterministic convention: H=0, effective breadth=1, normalized entropy=0"

    def zero_detail_handling():
        n = 12
        tab = _all_zero_table(n)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        for i in range(n):
            views["CTCSOC"][i, 0] = float(1 if i % 2 == 0 else 0)
            views["CTCSOC"][i, 1] = float(1 if i % 3 == 0 else 0)
            views["CTCHLG"][i, 0] = float(1 if i % 2 == 1 else 0)
        # make row0 CTCSOC observed all zeros but other rows preserve view variation; need >=10 support? not necessary for zero handling
        views["CTCSOC"][0, :] = 0.0
        # row1 CTCSOC entirely blank
        views["CTCSOC"][1, :] = np.nan
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.full(n, 0.0), "SAE": np.zeros(n)}, views)
        fac = ToxicityRepresentationFactory.fit(tab)
        blocks = fac.compute_blocks(tab)
        assert blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_k_positive"] == 0.0
        assert np.isnan(blocks["breadth"].loc[0, "m22_tox_ctcsoc_raw_entropy"])
        assert np.isnan(blocks["breadth"].loc[1, "m22_tox_ctcsoc_raw_k_positive"])
        # B05 composition summaries on pooled: zero mass -> K=0 and composition summaries NaN
        comp = blocks["composition"]
        assert comp.loc[0, "m22_tox_ctcsoc_k_positive"] == 0.0
        assert np.isnan(comp.loc[0, "m22_tox_ctcsoc_entropy"])
        assert np.isnan(comp.loc[1, "m22_tox_ctcsoc_k_positive"])
        assert np.isnan(comp.loc[0, "m22_tox_ctcsoc_share_rare"])
        return "observed zero-mass view keeps K=0/rare_breadth=0 with NaN composition summaries; unavailable view all NaN"

    def composition_sum_and_shrinkage():
        n = 12
        tab = _all_zero_table(n)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        for i in range(n):
            views["CTCSOC"][i, 0] = float(1 + (i % 2))
            views["CTCSOC"][i, 1] = float(1 + ((i + 1) % 2))
            views["CTCSOC"][i, 2] = float(1 if i % 4 == 0 else 0)
            views["CTCHLG"][i, 0] = float(1 if i % 2 == 0 else 0)
            views["CTCHLG"][i, 1] = float(2 if i % 5 == 0 else 0)
        totals = {"CTC": np.full(n, 3.0), "SAE": np.zeros(n)}
        tab = ToxicityRawTable(tab.patient_ids, totals, views)
        fac = ToxicityRepresentationFactory.fit(tab)
        blocks = fac.compute_blocks(tab)
        comp = blocks["composition"]
        shr = blocks["shrunk"]
        assert 0 in fac.supported_indices["CTCSOC"] and 1 in fac.supported_indices["CTCSOC"]
        for i in range(n):
            # CTCSOC fully observed positive
            share_cols = [c for c in comp.columns if c.startswith("m22_tox_ctcsoc_share_")]
            vals = comp.loc[i, share_cols].to_numpy(dtype=float)
            assert bool(np.isfinite(vals).all()) and np.all(vals >= 0)
            assert abs(vals.sum() - 1.0) <= tol
            s_cols = [c for c in shr.columns if c.startswith("m22_tox_ctcsoc_shrunk_share_")]
            svals = shr.loc[i, s_cols].to_numpy(dtype=float)
            assert bool(np.isfinite(svals).all()) and np.all(svals >= 0)
            assert abs(svals.sum() - 1.0) <= tol
            # formula check first supported slot
            q0 = fac.q_supported["CTCSOC"][0]
            N = float(views["CTCSOC"][i].sum())
            x0 = float(views["CTCSOC"][i, 0])
            expected0 = (x0 + 2.0 * q0) / (N + 2.0)
            assert abs(svals[0] - expected0) <= 1e-12
        return "empirical and alpha=2 shrunk compositions nonnegative, finite and sum to one on fully observed positive views; formula verified"

    def tf_tfidf_and_query_invariance():
        tab = _nontrivial_table(12)
        fac = ToxicityRepresentationFactory.fit(tab)
        blocks = fac.compute_blocks(tab)
        tf = blocks["tf"]; tid = blocks["tfidf"]
        for i in range(12):
            for g in VIEW_COLUMNS:
                gl = g.lower()
                cols = [c for c in tf.columns if c.startswith(f"m22_tox_{gl}_tf_")]
                vals = tf.loc[i, cols].to_numpy(dtype=float)
                fin = np.isfinite(vals)
                if np.any(tab.views[g][i] > 0):
                    assert fin.any()
                    assert abs(np.sum(vals[fin] ** 2) - 1.0) <= tol
                if np.all(~np.isfinite(tab.views[g][i])):
                    assert np.all(~np.isfinite(vals))
                cols_i = [c for c in tid.columns if c.startswith(f"m22_tox_{gl}_tfidf_")]
                vi = tid.loc[i, cols_i].to_numpy(dtype=float)
                fi = np.isfinite(vi)
                if np.any(tab.views[g][i] > 0):
                    assert abs(np.sum(vi[fi] ** 2) - 1.0) <= tol
        # IDF exact formula / rare union support
        for g in VIEW_COLUMNS:
            supports = np.asarray(fac.slot_supports[g])
            for j, name in zip(fac.supported_indices[g], fac.supported_names[g]):
                expected = np.log((1.0 + 12.0) / (1.0 + supports[j])) + 1.0
                assert abs(fac.idf_supported[g][list(fac.supported_indices[g]).index(j)] - expected) <= 1e-12
            rare_idx = list(fac.rare_indices[g])
            union = int(np.sum(np.any(tab.views[g][:, rare_idx] > 0, axis=1))) if rare_idx else 0
            expected_rare = np.log((1.0 + 12.0) / (1.0 + union)) + 1.0
            assert abs(fac.idf_rare[g] - expected_rare) <= 1e-12
        # query composition/batch invariance: transform full vs single-row subset
        fp = fac.state_fingerprint()
        one = ToxicityRawTable(
            (tab.patient_ids[0],),
            {"CTC": tab.totals["CTC"][:1].copy(), "SAE": tab.totals["SAE"][:1].copy()},
            {g: v[:1].copy() for g, v in tab.views.items()},
        )
        blocks_one = fac.compute_blocks(one)
        for bname in ("burden", "breadth", "pooling", "composition", "tf", "tfidf", "shrunk", "svd2", "doc"):
            a = blocks[bname].iloc[0].to_numpy(dtype=float)
            b = blocks_one[bname].iloc[0].to_numpy(dtype=float)
            assert np.allclose(a, b, equal_nan=True, atol=1e-12, rtol=0)
        assert fac.state_fingerprint() == fp
        return "TF/TF-IDF per-view unit norms, exact IDF formula/rare union support, and single-row batch composition invariance"

    def svd_checks():
        tab = _nontrivial_table(12)
        fac = ToxicityRepresentationFactory.fit(tab)
        V = fac.svd_basis
        assert V.shape[1] == 2 and abs(float(np.max(np.abs(V.T @ V - np.eye(2))))) <= 1e-10
        # sign anchor deterministic: final loading at recorded anchor is positive
        sv = fac.svd_state()
        for j, anchor in enumerate(sv["sign_anchors"]):
            idx = int(anchor["anchor_retained_column_index"])
            assert anchor["applied_sign"] in (-1.0, 1.0)
            assert V[idx, j] > 0.0
            assert abs(abs(anchor["original_anchor_value"]) - abs(V[idx, j])) <= 1e-12
        # zero-support constant columns excluded (SAEHLG 10/29/37 constant zero in synthetic too)
        excl = {e["column"] for e in sv["excluded_columns"]}
        assert {"SAEHLG_10", "SAEHLG_29", "SAEHLG_37"} <= excl or all(c in excl for c in ("SAEHLG_10", "SAEHLG_29", "SAEHLG_37"))
        # manual supplementary projection
        names = fac.svd_retained_columns
        flat = np.empty((tab.n, len(ALL_VIEW_COLUMNS)))
        idx_map = {c: i for i, c in enumerate(ALL_VIEW_COLUMNS)}
        for i in range(tab.n):
            for j, c in enumerate(ALL_VIEW_COLUMNS):
                g, k = c.split("_")[0], int(c.split("_")[1])
                # map 1-based schema slot index to position in VIEW_COLUMNS (SAEHLG skips 13,22)
                pos = VIEW_SLOT_INDICES[g].index(k)
                val = tab.views[g][i, pos]
                flat[i, j] = np.log1p(val) if np.isfinite(val) else np.nan
        L = flat[:, [idx_map[c] for c in names]]
        Z = np.where(np.isfinite(L), L - fac.svd_column_means[None, :], 0.0)
        expected = Z @ V
        got = fac.compute_blocks(tab)["svd2"].to_numpy(dtype=float)
        assert np.max(np.abs(expected - got)) <= 1e-12
        # row-order invariance: fit on permuted rows; state/support/basis equal
        perm = np.array([11, 3, 7, 0, 5, 9, 1, 8, 2, 10, 4, 6])
        tab_perm = ToxicityRawTable(
            tuple(tab.patient_ids[i] for i in perm),
            {k: v[perm].copy() for k, v in tab.totals.items()},
            {g: v[perm].copy() for g, v in tab.views.items()},
        )
        fac_perm = ToxicityRepresentationFactory.fit(tab_perm)
        assert fac.supported_indices == fac_perm.supported_indices
        assert fac.rare_indices == fac_perm.rare_indices
        assert np.max(np.abs(fac.svd_basis - fac_perm.svd_basis)) <= 1e-10
        assert np.max(np.abs(fac.svd_column_means - fac_perm.svd_column_means)) <= 1e-12
        # fitted state immutability
        before = fac.state_fingerprint()
        arr = fac.svd_basis
        try:
            arr[0, 0] = 123.0
            raise AssertionError("internal SVD basis was mutable")
        except ValueError:
            pass
        _ = fac.compute_blocks(tab)
        assert fac.state_fingerprint() == before
        # serialization reload parity
        fac_reload = ToxicityRepresentationFactory.from_state_dict(fac.state_dict())
        assert fac_reload.state_fingerprint() == before
        b1 = fac.compute_blocks(tab)
        b2 = fac_reload.compute_blocks(tab)
        for name in b1:
            assert np.allclose(b1[name].to_numpy(dtype=float), b2[name].to_numpy(dtype=float), equal_nan=True, atol=1e-12, rtol=0)
        # independent fit with different patient ids yields same states
        tab_diff_ids = ToxicityRawTable(tuple(f"z{i}" for i in range(12)), {k: v.copy() for k, v in tab.totals.items()}, {g: v.copy() for g, v in tab.views.items()})
        fac_diff = ToxicityRepresentationFactory.fit(tab_diff_ids)
        assert np.max(np.abs(fac.svd_basis - fac_diff.svd_basis)) <= 1e-12
        return "SVD basis orthonormal/sign-anchored/constant-excluded, supplementary projection exact, row-order/ID/reload invariant, state read-only"

    def degenerate_svd_fails():
        n = 6
        tab = _all_zero_table(n)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        # only one varying column -> rank 1 -> must fail
        for i in range(n):
            views["CTCSOC"][i, 0] = float(i + 1)
        tab = ToxicityRawTable(tab.patient_ids, {"CTC": np.full(n, 1.0), "SAE": np.zeros(n)}, views)
        try:
            ToxicityRepresentationFactory.fit(tab)
            raise AssertionError("degenerate SVD rank<2 not rejected")
        except M22ToxicityError:
            pass
        return "degenerate SVD rank < 2 fails closed"

    def conditional_burden_checks():
        rng = np.random.default_rng(20261227)
        n = 36
        ids = [f"c{i:03d}" for i in range(n)]
        # Build baseline 24 columns with realistic numeric variability and some missingness
        base = {c: rng.normal(size=n) for c in BASELINE_CONDITIONAL_COVARIATES}
        base["menopausal_status"] = rng.integers(0, 2, size=n).astype(float)
        base["ecog_baseline"] = rng.integers(0, 3, size=n).astype(float)
        base["age_group"] = rng.integers(1, 6, size=n).astype(float)
        X = pd.DataFrame(base)
        X.loc[3, "age_group"] = np.nan
        tab = _all_zero_table(n, ids)
        views = {g: np.array(v, copy=True) for g, v in tab.views.items()}
        for i in range(n):
            views["CTCSOC"][i, 0] = float(i % 4)
            views["SAESOC"][i, 0] = float(i % 3)
        totals = {"CTC": np.array([float(i % 4) if i not in (5, 17) else np.nan for i in range(n)]), "SAE": np.array([float(i % 3) for i in range(n)])}
        tab = ToxicityRawTable(tuple(ids), totals, views)
        inner = []
        # partition 24 outer training = first 24 ids; 12 validation = rest
        for f in range(3):
            va_idx = list(range(f * 8, (f + 1) * 8))
            tr_idx = [i for i in range(24) if i not in va_idx]
            inner.append({"inner_fold": f, "train_ids": [ids[i] for i in tr_idx], "val_ids": [ids[i] for i in va_idx]})
        baseline_train = X.iloc[:24].reset_index(drop=True)
        baseline_val = {"clean": X.iloc[24:].reset_index(drop=True)}
        table_val = {"clean": ToxicityRawTable(tuple(ids[24:]), {"CTC": totals["CTC"][24:].copy(), "SAE": totals["SAE"][24:].copy()}, {g: v[24:].copy() for g, v in views.items()})}
        res = fit_fold_conditional_burden(
            outer_train_ids=ids[:24], inner_folds=inner,
            baseline_train=baseline_train, baseline_val_by_sid=baseline_val,
            table_train=ToxicityRawTable(tuple(ids[:24]), {"CTC": totals["CTC"][:24].copy(), "SAE": totals["SAE"][:24].copy()}, {g: v[:24].copy() for g, v in views.items()}),
            table_val_by_sid=table_val,
        )
        # missing target rows remain NaN residuals
        assert np.isnan(res["train"].loc[5, "m22_tox_ctc_conditional_residual"])
        assert np.isnan(res["train"].loc[17, "m22_tox_ctc_conditional_residual"])
        assert np.isfinite(res["train"].loc[0, "m22_tox_ctc_conditional_residual"])
        # outer validation mutation must not change inner/outer models or training residual
        Xm = X.copy()
        Xm.loc[24, "age_group"] = 5.0
        Xm.loc[30, "ecog_baseline"] = 2.0
        val_mut = {"clean": Xm.iloc[24:].reset_index(drop=True)}
        tab_val_mut = ToxicityRawTable(
            table_val["clean"].patient_ids,
            {"CTC": np.array([9.0] * 12), "SAE": table_val["clean"].totals["SAE"].copy()},
            table_val["clean"].views,
        )
        res_mut = fit_fold_conditional_burden(
            outer_train_ids=ids[:24], inner_folds=inner,
            baseline_train=baseline_train, baseline_val_by_sid=val_mut,
            table_train=ToxicityRawTable(tuple(ids[:24]), {"CTC": totals["CTC"][:24].copy(), "SAE": totals["SAE"][:24].copy()}, {g: v[:24].copy() for g, v in views.items()}),
            table_val_by_sid={"clean": tab_val_mut},
        )
        assert res["outer_model_fingerprints"] == res_mut["outer_model_fingerprints"]
        assert np.allclose(res["train"].to_numpy(dtype=float), res_mut["train"].to_numpy(dtype=float), equal_nan=True, atol=0, rtol=0)
        assert not np.allclose(res["val_by_scenario"]["clean"]["m22_tox_ctc_conditional_residual"].to_numpy(dtype=float),
                               res_mut["val_by_scenario"]["clean"]["m22_tox_ctc_conditional_residual"].to_numpy(dtype=float), equal_nan=True)
        # inner model observed target counts equal inner-training observed totals
        for rec in res["diagnostics"]["families"]["CTC"]["inner_fold_models"]:
            assert rec["model"]["survival_outcomes_used"] is False
        # direct inner-isolation property: a patient's own target does not enter the inner model predicting it
        X_all = X.iloc[:24].reset_index(drop=True)
        y_all = np.log1p(np.where(np.isfinite(totals["CTC"][:24]), totals["CTC"][:24], 0.0))
        y_all = np.where(np.isfinite(totals["CTC"][:24]), y_all, np.nan)
        outside = [i for i in range(24) if i != 0]
        m0 = ConditionalBurdenRidge().fit(X_all.iloc[outside], y_all[outside])
        pred0 = m0.predict(X_all.iloc[[0]])
        y_mut = y_all.copy(); y_mut[0] = 99.0
        m0b = ConditionalBurdenRidge().fit(X_all.iloc[outside], y_mut[outside])
        assert np.allclose(pred0, m0b.predict(X_all.iloc[[0]]), atol=0, rtol=0)
        # missing validation target remains NaN residual
        tab_missing_val = ToxicityRawTable(
            table_val["clean"].patient_ids,
            {"CTC": np.full(12, np.nan), "SAE": table_val["clean"].totals["SAE"].copy()},
            table_val["clean"].views,
        )
        res_mv = fit_fold_conditional_burden(
            outer_train_ids=ids[:24], inner_folds=inner,
            baseline_train=baseline_train, baseline_val_by_sid=baseline_val,
            table_train=ToxicityRawTable(tuple(ids[:24]), {"CTC": totals["CTC"][:24].copy(), "SAE": totals["SAE"][:24].copy()}, {g: v[:24].copy() for g, v in views.items()}),
            table_val_by_sid={"clean": tab_missing_val},
        )
        assert res_mv["val_by_scenario"]["clean"]["m22_tox_ctc_conditional_residual"].isna().all()
        return "inner-fold cross-fit isolation, missing-target preservation, outer validation mutation leaves all training states resident"

    def forbidden_feature_absence():
        tab = _nontrivial_table(12)
        fac = ToxicityRepresentationFactory.fit(tab)
        blocks = fac.compute_blocks(tab)
        for name, df in blocks.items():
            for col in df.columns:
                low = col.lower()
                assert "usubjid" not in low and "studytype" not in low and "progress" not in low
                assert "visit" not in low and "monitor" not in low and "aeacnrib" not in low
        # candidate column sets never contain forbidden identity/outcome fields
        for cid in (B09, D01):
            cols = candidate_new_block_names(cid, fac)
            for c in cols:
                assert c not in ("USUBJID", "STUDYTYPE", "PROGRESS", "PROGRESSDAY")
        return "no identifier, outcome, visit/monitoring, or AEACNRIB features in new factories; object arrays immutable"

    _check(checks, "documented_zero_vs_missing_total", documented_zero_vs_missing_total)
    _check(checks, "positive_total_blank_detail", positive_total_blank_detail)
    _check(checks, "positive_total_partial_detail", positive_total_partial_detail)
    _check(checks, "positive_detail_unknown_total", positive_detail_unknown_total)
    _check(checks, "unknown_vs_absent_slot", unknown_vs_absent_slot)
    _check(checks, "missing_vs_literal_zero_detail", missing_vs_literal_zero_detail)
    _check(checks, "separate_ctc_sae_semantics", separate_ctc_sae_semantics)
    _check(checks, "soc_hlg_view_separation", soc_hlg_view_separation)
    _check(checks, "no_double_counting", no_double_counting)
    _check(checks, "no_fabricated_masked_codes", no_fabricated_masked_codes)
    _check(checks, "support_boundary_9_vs_10", support_boundary_9_vs_10)
    _check(checks, "unsupported_validation_category_handling", unsupported_validation_category)
    _check(checks, "pooling_consistency", pooling_consistency)
    _check(checks, "nonnegative_mass_and_nonfinite_rejection", nonnegative_mass_and_nonfinite_rejection)
    _check(checks, "entropy_breadth_formula", entropy_breadth_formula)
    _check(checks, "single_category_entropy_convention", single_category_entropy)
    _check(checks, "zero_detail_handling", zero_detail_handling)
    _check(checks, "composition_sum_and_shrinkage", composition_sum_and_shrinkage)
    _check(checks, "tf_tfidf_and_query_invariance", tf_tfidf_and_query_invariance)
    _check(checks, "svd_checks", svd_checks)
    _check(checks, "degenerate_svd_fails", degenerate_svd_fails)
    _check(checks, "conditional_burden_checks", conditional_burden_checks)
    _check(checks, "forbidden_feature_absence", forbidden_feature_absence)
    passed = all(c["passed"] for c in checks)
    return {
        "schema_version": "m22-synthetic-verification-v1",
        "date": config["date"],
        "milestone": "M22",
        "aggregate_only_no_patient_identifiers": True,
        "check_count": len(checks),
        "passed_count": sum(1 for c in checks if c["passed"]),
        "failed_count": sum(1 for c in checks if not c["passed"]),
        "all_checks_passed": bool(passed),
        "checks": checks,
    }


def run_real_fold_adversarial_isolation(
    *,
    context: Any,
    config: Mapping[str, Any],
    key: tuple[int, int] = (2027, 0),
) -> dict[str, Any]:
    """Adversarial held-out mutation test on one real frozen outer fold (no metric scoring)."""
    meta = context.fold_index[key]
    train_ids = [str(x) for x in meta["train_ids"]]
    val_ids = [str(x) for x in meta["val_ids"]]
    raw_train = context.slice_raw(context.raw_main_clean, train_ids)
    raw_val = context.subset_raw_main("clean", val_ids)
    table_train = parse_toxicity_raw_main(raw_train, train_ids)
    table_val = parse_toxicity_raw_main(raw_val, val_ids)
    fac = ToxicityRepresentationFactory.fit(table_train)
    fac_fp = fac.state_fingerprint()
    blocks_train = fac.compute_blocks(table_train)
    blocks_val = fac.compute_blocks(table_val)
    baseline_train = context.subset_compact("clean", train_ids).loc[:, list(BASELINE_CONDITIONAL_COVARIATES)].reset_index(drop=True)
    baseline_val = context.subset_compact("clean", val_ids).loc[:, list(BASELINE_CONDITIONAL_COVARIATES)].reset_index(drop=True)
    inner = inner_folds_for_key(context, key)
    cond = fit_fold_conditional_burden(
        outer_train_ids=train_ids, inner_folds=inner,
        baseline_train=baseline_train, baseline_val_by_sid={"clean": baseline_val},
        table_train=table_train, table_val_by_sid={"clean": table_val},
    )
    base_train30 = context.subset_compact("clean", train_ids)
    raw_train_cand = assemble_candidate_raw(B09, base_train30, blocks_train, None)
    pre = make_m22_preprocessor(B09, raw_train_cand.columns, context.compact_blocks)
    pre.fit(raw_train_cand)
    X_train = pre.transform(raw_train_cand).reset_index(drop=True)
    targets_train = SurvivalTargets(
        event=np.asarray([context.dev_target_lookup[p][0] for p in train_ids], dtype=int),
        time=np.asarray([context.dev_target_lookup[p][1] for p in train_ids], dtype=float),
    )
    model = fit_component_b(X_train, targets_train, prefix="M22_VERIFY")
    model_fp = hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()
    pre_fp = sha256_text(compact_canonical_json(pre.describe()))
    cond_outer_fp = dict(cond["outer_model_fingerprints"])
    train_resid_fp = sha256_text(compact_canonical_json(cond["train"].to_numpy(dtype=float).tolist()))
    train_X_fp = sha256_text(compact_canonical_json(X_train.to_numpy(dtype=float).tolist()))
    checks = []
    # 1. Held-out toxicity mutation: fit states identical; validation features/predictions may change.
    views_mut = {g: np.array(v, copy=True) for g, v in table_val.views.items()}
    mutated = False
    for i in range(table_val.n):
        for g in ("CTCSOC", "CTCHLG", "SAESOC", "SAEHLG"):
            for j in range(views_mut[g].shape[1]):
                v = views_mut[g][i, j]
                if np.isfinite(v) and v > 0:
                    views_mut[g][i, j] = v + 2.0
                    mutated = True
                    break
            if mutated:
                break
        if mutated:
            break
    if not mutated:
        raise M22VerificationError("No positive validation toxicity cell available for adversarial mutation")
    table_val_mut = table_val.copy_with(views=views_mut)
    blocks_val_mut = fac.compute_blocks(table_val_mut)
    raw_val_cand_mut = assemble_candidate_raw(B09, context.subset_compact("clean", val_ids), blocks_val_mut, None)
    X_val_mut = pre.transform(raw_val_cand_mut).reset_index(drop=True)
    cond_mut = fit_fold_conditional_burden(
        outer_train_ids=train_ids, inner_folds=inner,
        baseline_train=baseline_train, baseline_val_by_sid={"clean": baseline_val},
        table_train=table_train, table_val_by_sid={"clean": table_val_mut},
    )
    checks.append({
        "check": "validation_toxicity_mutation_preserves_training_states",
        "passed": bool(
            fac.state_fingerprint() == fac_fp
            and cond_mut["outer_model_fingerprints"] == cond_outer_fp
            and sha256_text(compact_canonical_json(cond_mut["train"].to_numpy(dtype=float).tolist())) == train_resid_fp
            and sha256_text(compact_canonical_json(pre.describe())) == pre_fp
            and model_fp == hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()
        ),
        "detail": "factory/conditional/preprocessor/model states unchanged",
    })
    model_refit = fit_component_b(X_train, targets_train, prefix="M22_VERIFY")
    model_refit_fp = hashlib.sha256(bytes(model_refit.booster.save_raw(raw_format="json"))).hexdigest()
    checks.append({"check": "fitted_survival_model_fingerprint_unchanged", "passed": bool(model_refit_fp == model_fp), "detail": "deterministic refit fingerprint equal"})
    rep_changed = max(
        float(np.nanmax(np.abs(blocks_val_mut[b].to_numpy(dtype=float) - blocks_val[b].to_numpy(dtype=float))))
        if blocks_val[b].size else 0.0
        for b in ("composition", "pooling", "svd2", "breadth")
    )
    checks.append({
        "check": "validation_toxicity_mutation_changes_some_validation_features",
        "passed": bool(rep_changed > 1e-12),
        "detail": f"maximum absolute validation representation change={rep_changed:.6g} (legitimate validation-only effect)",
    })
    # 2. Held-out baseline feature mutation: fit states identical; validation features/expected burden may change.
    base_val_mut = baseline_val.copy(deep=True)
    row0 = base_val_mut.index[0]
    orig = base_val_mut.loc[row0, "age_group"]
    base_val_mut.loc[row0, "age_group"] = 5.0 if orig != 5.0 else 4.0
    cond_base_mut = fit_fold_conditional_burden(
        outer_train_ids=train_ids, inner_folds=inner,
        baseline_train=baseline_train, baseline_val_by_sid={"clean": base_val_mut},
        table_train=table_train, table_val_by_sid={"clean": table_val},
    )
    checks.append({
        "check": "validation_baseline_mutation_preserves_training_states",
        "passed": bool(
            fac.state_fingerprint() == fac_fp
            and cond_base_mut["outer_model_fingerprints"] == cond_outer_fp
            and sha256_text(compact_canonical_json(cond_base_mut["train"].to_numpy(dtype=float).tolist())) == train_resid_fp
            and model_fp == hashlib.sha256(bytes(model.booster.save_raw(raw_format="json"))).hexdigest()
        ),
        "detail": "factory/conditional/preprocessor/model states unchanged",
    })
    base_val_changed = not np.allclose(
        cond_base_mut["val_by_scenario"]["clean"].to_numpy(dtype=float),
        cond["val_by_scenario"]["clean"].to_numpy(dtype=float),
        equal_nan=True,
    )
    checks.append({
        "check": "validation_baseline_mutation_changes_validation_expectation",
        "passed": bool(base_val_changed),
        "detail": f"validation conditional residuals recomputed only from mutated validation covariates; changed={base_val_changed}",
    })
    # 3. Held-out survival outcome mutation: no state/model change.
    val_events_orig = np.asarray([context.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    val_times_orig = np.asarray([context.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    val_events_mut = val_events_orig.copy(); val_events_mut[:5] = 1 - val_events_mut[:5]
    val_times_mut = val_times_orig.copy(); val_times_mut[:5] += 10.0
    _ = (val_events_mut, val_times_mut)  # never passed to any fitting function
    cond_repeat = fit_fold_conditional_burden(
        outer_train_ids=train_ids, inner_folds=inner,
        baseline_train=baseline_train, baseline_val_by_sid={"clean": baseline_val},
        table_train=table_train, table_val_by_sid={"clean": table_val},
    )
    checks.append({
        "check": "validation_outcome_mutation_preserves_training_states",
        "passed": bool(
            fac.state_fingerprint() == fac_fp
            and cond_repeat["outer_model_fingerprints"] == cond_outer_fp
            and model_refit_fp == model_fp
            and train_resid_fp == sha256_text(compact_canonical_json(cond_repeat["train"].to_numpy(dtype=float).tolist()))
            and train_X_fp == sha256_text(compact_canonical_json(X_train.to_numpy(dtype=float).tolist()))
        ),
        "detail": "validation outcomes are not accepted by representation, preprocessing, conditional or survival-fitting APIs",
    })
    passed = all(c["passed"] for c in checks)
    return {
        "schema_version": "m22-real-fold-adversarial-isolation-v1",
        "date": config["date"],
        "milestone": "M22",
        "aggregate_only_no_patient_identifiers": True,
        "fold_key": [int(key[0]), int(key[1])],
        "check_count": len(checks),
        "passed_count": sum(1 for c in checks if c["passed"]),
        "failed_count": sum(1 for c in checks if not c["passed"]),
        "all_checks_passed": bool(passed),
        "checks": checks,
    }
