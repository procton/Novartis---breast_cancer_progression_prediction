from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy.stats import chi2

from novartis_pfs.m27a.config import load_m27a_config
from novartis_pfs.m27a.equivalence import (
    classify_evidence_of_absence,
    quadratic_signal_variance_ci,
    tost_equivalence,
)
from novartis_pfs.m27a.information import analytical_lrt_power, analytical_mde
from novartis_pfs.m27a.multiplicity import (
    apply_procedure,
    benjamini_hochberg,
    benjamini_yekutieli,
    holm_adjust,
)
from novartis_pfs.m27a.permutation import (
    finite_permutation_p,
    known_conditional_resample_block,
    unconditional_permute_block,
    within_decile_permute_block,
)


def test_finite_permutation_p_never_zero_and_formula() -> None:
    perm = np.arange(1.0, 11.0)
    res = finite_permutation_p(100.0, perm)
    assert res["B"] == 10 and res["exceedances"] == 0
    assert res["p_value"] == pytest.approx(1 / 11)
    assert res["never_zero"] is True
    res2 = finite_permutation_p(5.0, perm)
    assert res2["exceedances"] == 6
    assert res2["p_value"] == pytest.approx(7 / 11)
    with pytest.raises(ValueError):
        finite_permutation_p(float("nan"), perm)


def test_joint_row_level_permutation_and_within_decile_preservation() -> None:
    rng = np.random.default_rng(270301)
    n = 600
    score = rng.normal(size=n)
    block = np.column_stack([0.8 * score + 0.6 * rng.normal(size=n), 0.8 * score + 0.6 * rng.normal(size=n)])
    perm = unconditional_permute_block(block, np.random.default_rng(1))
    # Whole rows are permuted together: the within-row relationship survives.
    corr_orig = np.corrcoef(block[:, 0], block[:, 1])[0, 1]
    corr_perm = np.corrcoef(perm[:, 0], perm[:, 1])[0, 1]
    assert abs(corr_orig - corr_perm) <= 1e-12
    # Unconditional permutation destroys the score-block correlation.
    assert abs(np.corrcoef(score, block[:, 0])[0, 1]) > 0.5
    assert abs(np.corrcoef(score, perm[:, 0])[0, 1]) < 0.15
    # Within-decile permutation keeps every score value's decile but preserves
    # only coarse association, not within-decile residual association.
    wd = within_decile_permute_block(block, score, np.random.default_rng(2), n_deciles=10)
    edges = np.quantile(score, np.linspace(0, 1, 11)[1:-1])
    bins = np.searchsorted(edges, score, side="right")
    # Row multiset within each decile is identical.
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        assert np.allclose(np.sort(wd[idx, 0]), np.sort(block[idx, 0]))
    assert abs(np.corrcoef(score, wd[:, 0])[0, 1]) > 0.2
    # Missingness mask travels with joint rows under unconditional permutation.
    with_nan = block.copy()
    with_nan[::7, 1] = np.nan
    perm_nan = unconditional_permute_block(with_nan, np.random.default_rng(3))
    assert np.isnan(perm_nan).sum() == np.isnan(with_nan).sum()
    assert np.array_equal(np.isnan(perm_nan[:, 0]), np.isnan(with_nan[:, 0]))


def test_known_conditional_resampling_preserves_mask_and_conditional_distribution() -> None:
    rng = np.random.default_rng(270302)
    n = 4000
    S = rng.normal(size=n)
    C = np.array([[1.0, 0.5], [0.5, 1.0]])
    Z = np.column_stack([0.6 * S, 0.6 * S]) + rng.normal(size=(n, 2)) @ np.linalg.cholesky(0.64 * C).T
    mask = np.ones_like(Z, dtype=bool)
    mask[::5, 1] = False
    Z_masked = Z.copy(); Z_masked[~mask] = np.nan
    Rb = known_conditional_resample_block(
        S, mode="linear", score_coefficient=0.6, residual_cov=0.64 * C,
        rng=np.random.default_rng(4), original_missing_mask=mask,
    )
    assert np.array_equal(np.isnan(Rb), np.isnan(Z_masked))
    finite = np.isfinite(Rb[:, 0]) & np.isfinite(Rb[:, 1])
    assert abs(np.corrcoef(S[finite], Rb[finite, 0])[0, 1] - 0.6) < 0.08
    assert abs(np.corrcoef(Rb[~np.isnan(Rb[:, 1]), 0] - 0.6 * S[~np.isnan(Rb[:, 1])], Rb[~np.isnan(Rb[:, 1]), 1] - 0.6 * S[~np.isnan(Rb[:, 1])])[0, 1] - 0.5) < 0.06


def test_multiplicity_adjustment_functions_known_values() -> None:
    p = np.array([0.01, 0.04, 0.03, 0.002])
    bh = benjamini_hochberg(p, 0.10)
    # sorted: .002, .01, .03, .04 -> adjusted ascending .008,.02,.04,.04; original order
    assert np.allclose(bh["adjusted_p_values"], [0.02, 0.04, 0.04, 0.008])
    assert bh["selected"] == [True, True, True, True]
    hm = holm_adjust(p, 0.05)
    # sorted: .002*4=.008, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .008,.03,.06,.06
    assert np.allclose(hm["adjusted_p_values"], [0.03, 0.06, 0.06, 0.008])
    by = benjamini_yekutieli(p, 0.10)
    c_m = 1 + 1 / 2 + 1 / 3 + 1 / 4
    assert by["c_m"] == pytest.approx(c_m)
    # Unadjusted cannot repair invalid marginals; it just threshold each p.
    unadj = apply_procedure("unadjusted", p, {"procedures": {"unadjusted": {"alpha": 0.05}}})
    assert unadj["selected"] == [True, True, True, True]
    # An invalid all-tiny p-value family is still selected by BH; BH is not a repair.
    tiny = [1e-6] * 8
    assert all(benjamini_hochberg(tiny, 0.10)["selected"])


def test_equivalence_and_absence_rules_never_infer_from_non_rejection() -> None:
    # Wide CI and p > 0.05 must remain unresolved.
    wide = classify_evidence_of_absence(gamma_hat=0.0, se=0.20, p_value=0.80, margin=0.10)
    assert wide["classification"] == "INFORMATION_UNRESOLVED"
    assert wide["null_hypothesis_test"] == "NOT_REJECTED"
    assert wide["material_effect_excluded"] is False
    assert wide["evidence_insufficient_to_resolve"] is True
    # Narrow CI inside margin gives TOST equivalence.
    eq = classify_evidence_of_absence(gamma_hat=0.0, se=0.02, p_value=0.90, margin=0.10)
    assert eq["classification"] == "MATERIAL_EFFECT_EXCLUDED"
    assert eq["material_effect_excluded"] is True
    assert eq["tost"]["equivalence_established"] is True
    # Rejection takes precedence as a separate class.
    rej = classify_evidence_of_absence(gamma_hat=0.30, se=0.05, p_value=0.001, margin=0.10)
    assert rej["classification"] == "NULL_REJECTED"
    assert rej["null_hypothesis_test"] == "REJECTED"
    # Equivalence requires both one-sided tests; boundary must not be declared.
    assert not tost_equivalence(0.10, 0.01, 0.10)["equivalence_established"]
    # Multi-column quadratic summary must be nonnegative with ordered CI.
    g = np.array([0.01, -0.02, 0.0])
    cov = np.eye(3) * 0.0004
    V = np.eye(3)
    q = quadratic_signal_variance_ci(g, cov, V, B=200, seed=1)
    assert q["tau2_estimate"] >= 0.0
    assert 0.0 <= q["ci_low"] <= q["one_sided_upper_confidence_95"] <= q["ci_high"] + 1e-12


def test_analytical_noncentrality_benchmarks_and_mde() -> None:
    gamma = np.log(1.13)
    references = {1: 0.792, 2: 0.699, 3: 0.635, 6: 0.512, 8: 0.459}
    for df, ref in references.items():
        p = analytical_lrt_power(float(gamma), df, events=515, alpha=0.05)
        assert abs(p - ref) <= 0.025, (df, p, ref)
    mde1 = analytical_mde(1, events=515, target_power=0.80)
    assert 0.115 <= mde1 <= 0.135
    mde8 = analytical_mde(8, events=515, target_power=0.80)
    assert mde8 > mde1
    assert analytical_lrt_power(0.0, 1) == pytest.approx(0.05)
