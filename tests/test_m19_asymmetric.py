"""M19A asymmetric feature-specialization factorial, diversity and toxicity tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from novartis_pfs.m19.config import FACTORIAL_ORDER, FACTORIAL_PANEL

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_factorial_panel_values_and_effects_match_cv_results() -> None:
    fac = _load("m19a_factorial_results.json")
    cv = _load("m19_cv_results.json")
    assert [r["candidate_id"] for r in fac["panel"]] == list(FACTORIAL_ORDER)
    expected_components = {r["candidate_id"]: r["components"] for r in FACTORIAL_PANEL}
    for row in fac["panel"]:
        cid = row["candidate_id"]
        assert row["components"] == expected_components[cid]
        agg = cv["candidate_rows"][cid]
        assert abs(row["primary_c_index"] - agg["primary_c_index"]) <= 1e-12
        assert row["repeat_means"] == agg["repeat_means"]
        assert row["fold_scores"] == agg["fold_scores"]
        if cid == "REF_K03":
            assert row["delta_vs_ref_k03"] is None
            assert row["primary_c_index"] == cv["candidate_rows"]["REF_K03"]["primary_c_index"]
        else:
            delta = cv["deltas_vs_k03"][cid]
            assert abs(row["delta_vs_ref_k03"]["observed_primary_delta"] - delta["observed_primary_delta"]) <= 1e-12
            assert row["delta_vs_ref_k03"]["fold_wins"] == delta["fold_wins"]
    # Effects recomputed exactly from fold scores.
    fold = {cid: cv["candidate_rows"][cid]["fold_scores"] for cid in FACTORIAL_ORDER}
    prim = {cid: cv["candidate_rows"][cid]["primary_c_index"] for cid in FACTORIAL_ORDER}
    eff = fac["effects"]
    for key, (a, b, sign) in {
        "A_only_effect_C_A03_minus_REF": ("M19_A03_AFT_TOX_ONLY", "REF_K03", 1.0),
        "B_only_effect_C_A02_minus_REF": ("M19_A02_COX_TOX_ONLY", "REF_K03", 1.0),
        "both_effect_C_A01_minus_REF": ("M19_A01_BOTH_TOX_CONTROL", "REF_K03", 1.0),
    }.items():
        assert abs(eff[key]["primary_contrast"] - sign * (prim[a] - prim[b])) <= 1e-12
        for k in fold[a]:
            assert abs(eff[key]["fold_contrasts"][k] - sign * (fold[a][k] - fold[b][k])) <= 1e-12
    inter = fac["interaction_contrast"]
    obs_inter = (
        prim["M19_A01_BOTH_TOX_CONTROL"]
        - prim["M19_A02_COX_TOX_ONLY"]
        - prim["M19_A03_AFT_TOX_ONLY"]
        + prim["REF_K03"]
    )
    assert abs(inter["primary_contrast"] - obs_inter) <= 1e-12
    for k in fold["REF_K03"]:
        expected = (
            fold["M19_A01_BOTH_TOX_CONTROL"][k]
            - fold["M19_A02_COX_TOX_ONLY"][k]
            - fold["M19_A03_AFT_TOX_ONLY"][k]
            + fold["REF_K03"][k]
        )
        assert abs(inter["fold_contrasts"][k] - expected) <= 1e-12
    # Accepted component standalone values and exact controls.
    comps = fac["component_standalone_clean_primaries"]
    assert abs(comps["A_ORIGINAL"]["primary_c_index"] - 0.6428796863725658) <= 1e-9
    assert abs(comps["B_ORIGINAL"]["primary_c_index"] - 0.6411423820917677) <= 1e-9
    assert abs(comps["C_ORIGINAL"]["primary_c_index"] - 0.6299027104698656) <= 1e-9
    assert abs(comps["A_TOX"]["primary_c_index"] - 0.6416892244936568) <= 1e-9
    assert abs(comps["B_TOX"]["primary_c_index"] - 0.6434176135598667) <= 1e-9
    assert all(fac["component_reproduction_checks"][c]["within_1e-9"] for c in comps)
    assert all(fac["exact_reproduction_controls"].values())
    assert fac["component_fingerprint_parity_vs_accepted_m12c"]["folds_checked"] == 15
    assert fac["component_fingerprint_parity_vs_accepted_m12c"]["all_prediction_arrays_exact"] is True
    assert fac["component_fingerprint_parity_vs_accepted_m12c"]["component_a_exact_matches"] + fac["component_fingerprint_parity_vs_accepted_m12c"]["component_b_exact_matches"] >= 29
    # Bootstrap uncertainty present for all required factorial comparisons.
    boot = fac["bootstrap_factorial_specific"]
    assert boot["A02_vs_A01"] is not None and boot["A02_vs_A03"] is not None
    assert boot["interaction_contrast"] is not None
    assert boot["interaction_contrast"]["valid_replicates"] == 2000
    for row in fac["panel"]:
        if row["candidate_id"] != "REF_K03":
            assert row["bootstrap_vs_ref_k03"]["valid_replicates"] == 2000


def test_component_diversity_and_component_contribution_consistency() -> None:
    div = _load("m19a_component_diversity.json")
    pairs = div["component_pairwise_within_fold"]
    assert len(pairs) == 8
    for v in pairs.values():
        assert v["fold_count"] == 15
        assert -1.0 <= v["spearman_mean"] <= 1.0
        assert -1.0 <= v["kendall_tau_b_mean"] <= 1.0
        assert v["net_equivalent_total"] == pytest_approx(v["recovered_equivalent_total"] - v["lost_equivalent_total"])
    assert div["b_tox_redundancy_assessment"]["b_tox_reduces_ab_component_redundancy"] is True
    assert div["b_tox_redundancy_assessment"]["spearman_change_Btox_minus_Borig"] < 0.0
    assert "a02_vs_reference_net_equivalent_pairs" in div["b_tox_redundancy_assessment"]
    for cid in FACTORIAL_ORDER:
        c = div["by_factorial_combination"][cid]
        comb = c["combination_vs_reference_k03"]
        assert comb["fold_count"] == 15
        assert abs(
            comb["net_concordance_change_equivalent_pairs_total"]
            - (comb["recovered_equivalent_pairs_total"] - comb["lost_equivalent_pairs_total"])
        ) < 1e-9
        contrib = c["component_contribution_to_changed_final_rankings"]
        if cid == "REF_K03":
            assert contrib["changed_pair_count"] == 0
        else:
            assert contrib["changed_pair_count"] > 0
            assert sum(contrib["dominant_component_counts"].values()) == contrib["changed_pair_count"]
            assert abs(sum(contrib["mean_absolute_contribution_share_on_changed_pairs"].values()) - 1.0) < 1e-9
            assert contrib["recovered_pair_count_vs_reference"] + contrib["lost_pair_count_vs_reference"] <= contrib["changed_pair_count"]
        ties = c["prediction_tie_frequencies"]
        assert 0.0 <= ties["mean_candidate_comparable_pair_tie_fraction"] <= 1.0
        ecdf = c["ecdf_compression_and_saturation"]
        assert ecdf["ensemble_distribution_on_validation_folds"]["fold_count"] == 15
        assert "component_distributions_on_validation_folds" in ecdf
        rep = c["repeat_level_stability"]
        assert set(rep) == {"2027", "2028", "2029"}
        for r in rep.values():
            assert r["fold_wins"] + r["fold_losses"] + r["fold_ties"] == 5
            assert 1 <= r["rank_among_four_factorials"] <= 4


def pytest_approx(value: float, tol: float = 1e-9):
    class _Approx:
        def __eq__(self, other):
            return abs(float(other) - float(value)) <= tol

    return _Approx()


def test_toxicity_dependence_coverage_stresses_and_adequacy() -> None:
    tox = _load("m19a_toxicity_dependence.json")
    required = {
        "M12C_S_TOXICITY_ABSENT",
        "M12C_S_TOX_DETAIL_UNAVAILABLE",
        "S03_input_ablation",
        "S05d_longitudinal_absent",
        "S05e_prior_history_absent",
    }
    for cid in FACTORIAL_ORDER:
        entry = tox["stresses_evaluated"]["per_candidate"][cid]
        assert required.issubset(entry["scenario_primaries"])
        assert required.issubset(entry["scenario_deltas_vs_k03"])
        assert len(entry["scenario_fold_scores"]) >= len(required)
        assert entry["m12c_feature_block_six_group_summary"]["scenario_count"] == 6
    # Raw training counts on the frozen development partition (outcome-independent).
    from novartis_pfs.modeling.contracts import verify_frozen_m3_framework

    _contract, bundle = verify_frozen_m3_framework(
        ROOT / "data", ROOT / "configs/m3_validation.json", ROOT / "reports/m3_fold_manifest.json"
    )
    dev_ids = set(str(v) for v in bundle.confirmation.development_ids)
    raw = pd.read_csv(ROOT / "data/train.csv", dtype=str)
    raw = raw.loc[raw["USUBJID"].astype(str).isin(dev_ids)].reset_index(drop=True)
    assert len(raw) == 974
    ctc = pd.to_numeric(raw["CTCCOUNT"], errors="coerce").to_numpy(dtype=float)
    sae = pd.to_numeric(raw["SAECOUNT"], errors="coerce").to_numpy(dtype=float)
    subgroups = tox["toxicity_coverage_and_descriptive_subgroups"]["subgroups"]
    assert subgroups["CTCCOUNT_positive"]["n_patients"] == int((ctc > 0).sum()) == 317
    assert subgroups["CTCCOUNT_zero"]["n_patients"] == int((ctc == 0).sum()) == 657
    assert subgroups["SAECOUNT_positive"]["n_patients"] == int((sae > 0).sum()) == 149
    assert subgroups["SAECOUNT_zero"]["n_patients"] == int((sae == 0).sum()) == 825
    assert subgroups["positive_recorded_burden_incomplete_coded_details"]["n_patients"] == 41
    assert subgroups["positive_recorded_burden_incomplete_coded_details"]["adequacy_status"] == "descriptive_only_insufficient_support"
    assert subgroups["positive_recorded_burden_incomplete_coded_details"]["descriptive_only"] is True
    assert subgroups["positive_recorded_burden_incomplete_coded_details"]["model_metrics"] is not None
    for name in ("CTCCOUNT_positive", "CTCCOUNT_zero", "SAECOUNT_positive", "SAECOUNT_zero"):
        assert subgroups[name]["adequacy_status"] == "eligible_for_descriptive_subgroup_diagnostic"
        assert subgroups[name]["model_metrics"] is not None
    assert tox["toxicity_coverage_and_descriptive_subgroups"]["missing_toxicity_records_never_inferred_as_confirmed_absence"] is True
    # No explicit patient identifiers in report text.
    text = (REPORTS / "m19a_toxicity_dependence.json").read_text(encoding="utf-8").lower()
    assert "usubjid" not in text
