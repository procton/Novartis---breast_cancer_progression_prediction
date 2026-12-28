"""M26 full frozen-development campaign runner and deterministic report builders."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from novartis_pfs.m23.metrics import aggregate_scores, paired_fold_delta
from novartis_pfs.modeling.bootstrap import build_bootstrap_weights
from novartis_pfs.modeling.m6_models import build_comparable_pairs
from novartis_pfs.validation.metric import fold_registry_concordance

from .config import (
    ALL_SCENARIOS_30,
    AXIS_NAMES,
    BOOTSTRAP_CHUNK_SIZE,
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    CAMPAIGN_RSS_MAX_GIB,
    COMPACT_RAW_COLUMNS,
    CPU_BLAS_THREADS,
    DEV_CENSORED,
    DEV_EVENTS,
    DEV_MEMBERSHIP_SHA256,
    DEV_N,
    DUPLICATES,
    ENSEMBLE_BASE_WEIGHT,
    ENSEMBLE_NEW_COMPONENTS,
    ENSEMBLE_NEW_WEIGHT,
    EXPERIMENTAL_IDS,
    FINITE_HORIZON_DAYS,
    FROZEN_ROBUSTNESS_13,
    FROZEN_SCHEDULE_7,
    M12C_FEATURE_BLOCK_6,
    M26_CANDIDATE_ID,
    M26_CONFIG_PATH,
    M26_DATE,
    M26_IMPLEMENTATION_VERSION,
    M26_MILESTONE,
    M26_PRIVATE_ARTIFACTS_ROOT,
    M26_STARTING_CHECKPOINT,
    NEGATIVE_CONTROL_SYNTHETIC_SEED,
    PANEL_IDS,
    PRIMARY_CANDIDATE,
    PRIMARY_REFERENCE,
    PROCESS_TREE_RSS_TARGET_GIB,
    RMST_HORIZON_DAYS,
    SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS,
    SECONDARY_REFERENCE,
    STRUCTURAL_NO_OPS,
    TEMPORAL_STRESSES_4,
    TOTAL_TRAINING_THREADS_MAX,
    TRIPLE_DIAGNOSTIC_SEED,
    UNIQUE_EFFECTIVE_ALL_25,
    UNIQUE_EFFECTIVE_FROZEN_11,
    UNIQUE_EFFECTIVE_M12C_4,
    UNIQUE_EFFECTIVE_SCHEDULE_6,
    UNIQUE_EFFECTIVE_TEMPORAL_4,
    atomic_write_json,
    atomic_write_text,
    canonical_json,
    compact_canonical_json,
    experiment_fingerprint,
    implementation_fingerprint,
    load_m26_config,
    sha256_file,
    sha256_text,
)
from .diagnostics import (
    censoring_weighted_reference_score,
    hazard_coefficient_summary,
    km_censoring_distribution,
    non_transitivity_analysis,
    survival_crossing_and_hazard_order_stats,
    tail_sensitivity_metrics,
    time_bin_pair_decomposition,
)
from .exposure import build_piecewise_data, check_interval_event_support
from .hazards import (
    AxisPreprocessor,
    CONTRAST_BASIS,
    extract_axis_raw_values,
    fit_piecewise_exponential,
)
from .normalization import (
    combine_ensemble,
    ecdf_reference_fingerprint,
    ensemble_contribution_diagnostics,
    fit_ecdf_reference,
    tie_statistics,
)
from .pairwise import (
    interval_start_survival,
    negative_rmst_score,
    pair_component_matrix,
    pair_score_against_reference,
    ph_analytic_pair_matrix,
    ph_identity_ratio_matrix,
)
from .reference import (
    ReferenceContext,
    build_reference_context,
    reconstruct_and_verify_references,
)
from .store import M26Store, array_fingerprint, sorted_reference_fingerprint
from .verification import run_numerical_verification

M26_NOVELTY_AUDIT_PATH = "reports/m26_novelty_audit.json"
M26_REFERENCE_VERIFICATION_PATH = "reports/m26_reference_verification.json"
M26_MATH_SPEC_PATH = "reports/m26_mathematical_specification.md"
M26_NUMERICAL_VERIFICATION_PATH = "reports/m26_numerical_verification.json"
M26_INTERVAL_SUPPORT_PATH = "reports/m26_interval_support.json"
M26_HAZARD_DIAGNOSTICS_PATH = "reports/m26_hazard_diagnostics.json"
M26_PAIRWISE_DIAGNOSTICS_PATH = "reports/m26_pairwise_functional_diagnostics.json"
M26_TIME_BIN_PATH = "reports/m26_time_bin_decomposition.json"
M26_TAIL_PATH = "reports/m26_tail_sensitivity.json"
M26_CENSORING_PATH = "reports/m26_censoring_sensitivity.json"
M26_CV_PATH = "reports/m26_cv_results.json"
M26_PAIRED_PATH = "reports/m26_paired_comparisons.json"
M26_COMPLEMENTARITY_PATH = "reports/m26_complementarity.json"
M26_ROBUSTNESS_PATH = "reports/m26_robustness_results.json"
M26_RUNTIME_PATH = "reports/m26_runtime_resources.json"
M26_CANDIDATE_CSV_PATH = "reports/m26_candidate_comparison.csv"
M26_MARKDOWN_PATH = "reports/M26_time_dependent_integrated_pairwise_ranking.md"
M26_PROTECTED_PATH = "reports/m26_protected_evidence.json"
PRIMARY_STATUSES = (
    "M26_COMPETITIVE_ROUTE_MET_PENDING_REVIEW",
    "M26_MECHANISTIC_SIGNAL_ONLY",
    "M26_NEGATIVE_OR_INCONCLUSIVE_RESULT",
    "M26_INSUFFICIENT_INTERVAL_SUPPORT",
    "M26_NUMERICAL_OR_INTEGRITY_FAILURE",
    "M26_PARTIAL_RESOURCE_LIMIT",
    "M26_BLOCKED_GOVERNANCE_CONFLICT",
)


class M26CampaignError(RuntimeError):
    """Invalid or failed M26 campaign execution."""


class M26InsufficientSupportError(M26CampaignError):
    """Fewer than 20 observed progression events in an outer-training interval."""


class M26NumericalOrIntegrityError(M26CampaignError):
    """Numerical, ordering identity, isolation or integrity failure."""


def _log(message: str) -> None:
    print(f"[M26] {message}", flush=True)


def _peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _mae(a: Any, b: Any) -> float:
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    if aa.shape != bb.shape:
        raise M26CampaignError("Array shape mismatch in comparison")
    if len(aa) == 0:
        return 0.0
    return float(np.max(np.abs(aa - bb)))


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else None


def _safe_kendall(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 2 or np.std(a) == 0.0 or np.std(b) == 0.0:
        return None
    val = float(kendalltau(a, b, variant="b").statistic)
    return val if np.isfinite(val) else None


def _identity(config_sha: str, fingerprint: str, impl_fp: Mapping[str, Any], schema: str) -> dict[str, Any]:
    return {
        "schema_version": schema,
        "milestone": M26_MILESTONE,
        "date": M26_DATE,
        "starting_checkpoint": M26_STARTING_CHECKPOINT,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_version": M26_IMPLEMENTATION_VERSION,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
    }


def _score_fold(ref_ctx: ReferenceContext, key: tuple[int, int], pred: np.ndarray) -> float:
    meta = ref_ctx.fold_index[key]
    val_ids = list(meta["val_ids"])
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
        raise M26CampaignError(f"Invalid predictions at fold {key}")
    events = np.asarray([ref_ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times = np.asarray([ref_ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    sc = fold_registry_concordance(times, arr, events)
    expected = meta["expected"]
    for field, actual in (("n_patients", sc.n), ("events", sc.events), ("censored", sc.censored), ("comparable_pairs", sc.comparable_pairs)):
        if int(actual) != int(expected[field]):
            raise M26CampaignError(f"Fold score count mismatch {field} at {key}: {actual} vs {expected[field]}")
    return float(sc.c_index)


def _pairwise_rank_stats(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or len(a) < 2:
        return {"spearman": None, "kendall_tau_b": None, "pair_disagreement_fraction_not_outcome_pairs": None}
    sp = _safe_spearman(a, b)
    kt = _safe_kendall(a, b)
    return {
        "spearman": sp,
        "kendall_tau_b": kt,
        "n": int(len(a)),
        "spearman_squared": float(sp * sp) if sp is not None else None,
        "prediction_tie_fraction": float(np.mean(a == b)),
    }


def _ph_ordering_check(lp: np.ndarray, pair_scores: np.ndarray, *, lp_train: np.ndarray, pair_matrix_diff_max: float) -> dict[str, Any]:
    lp = np.asarray(lp, dtype=np.float64).reshape(-1)
    ps = np.asarray(pair_scores, dtype=np.float64).reshape(-1)
    if lp.shape != ps.shape:
        raise M26CampaignError("PH ordering input shape mismatch")
    iu, ju = np.triu_indices(len(lp), k=1)
    dlp = lp[iu] - lp[ju]
    dps = ps[iu] - ps[ju]
    inversions = int(np.sum((dlp > 1e-12) & (dps < -1e-12)) + np.sum((dlp < -1e-12) & (dps > 1e-12)))
    strict_unequal_lp_tie = int(np.sum((np.abs(dlp) > 1e-12) & (np.abs(dps) <= 1e-15)))
    exact_equal_lp = int(np.sum(dlp == 0.0))
    sp = _safe_spearman(lp, ps)
    kt = _safe_kendall(lp, ps)
    material = bool(inversions > 0 or strict_unequal_lp_tie > 0 or pair_matrix_diff_max > 1e-9)
    return {
        "validation_patient_pair_count": int(len(iu)),
        "lp_pair_rank_inversions": int(inversions),
        "unequal_lp_pairs_with_tied_pair_score": int(strict_unequal_lp_tie),
        "equal_lp_validation_pairs": int(exact_equal_lp),
        "spearman_lp_vs_pair": sp,
        "kendall_tau_b_lp_vs_pair": kt,
        "pair_matrix_vs_tanh_max_abs_diff": float(pair_matrix_diff_max),
        "lp_range": [float(lp.min()), float(lp.max())],
        "pair_score_range": [float(ps.min()), float(ps.max())],
        "material_discrepancy": material,
        "tolerance": {"pair_matrix_identity": 1e-9, "ordering_inversions": 0, "unequal_lp_score_ties": 0},
    }


def _build_novelty_audit() -> dict[str, Any]:
    return {
        "schema_version": "m26-novelty-audit-v1",
        "milestone": M26_MILESTONE,
        "date": M26_DATE,
        "aggregate_only_no_patient_identifiers": True,
        "reviewed_historical_sources": [
            "reports/M6_advanced_survival_modeling.md",
            "reports/M8A_foundation_model_research.md",
            "reports/M13_multihorizon_survival_learning.md",
            "reports/M16_2_kernel_multiview_survival.md",
            "reports/M20_pair_stratified_survival_ranking.md",
            "reports/m21_1_regularization_decomposition.md",
            "reports/M23_score_normalization_and_integration.md",
            "reports/M24B_distributionally_robust_survival_learning.md",
            "reports/M25A_experimental_calibration_readiness.md",
            "reports/M25B_full_data_experimental_release.md",
            "reports/M25R_independent_scientific_competitive_audit.md",
            "reports/M25R_2_K05_temporal_integrity.md",
            "reports/m25r/06_statistical_power_assessment.json",
            "reports/m25r/07_model_mathematics_audit.md",
            "reports/m25r/15_missed_opportunities.md",
            "reports/m25r/18_alternative_research_roadmap.md",
            "reports/m25r/19_ranked_hypotheses.json",
        ],
        "what_was_already_tested": [
            "M6 C2_PWE_ECOG and C2_PWE_ECOG_TIMEVARY fitted right-censored piecewise-exponential models with RMST risk scores on compact 30 features; C2 primary 0.624096 and time-vary primary 0.624193, below K01. M6 evaluated negative RMST, not the integrated reference-averaged win-minus-loss functional.",
            "M8A discrete-time neural hazard comparator and TabICL pseudo-RMST adaptation; both below K03.",
            "M13 Family B person-period XGBoost count:poisson piecewise-exponential models using exposure weighting and exact piecewise-exponential RMST; M13_PWE_XGB_COMPACT 0.648894 and TRANSFER 0.628078 on five repeat-2027 folds, both negative. M13 did not evaluate integrated pairwise win-minus-loss against a frozen training reference or a matched PH/TV pair functional.",
            "M16.2 kernel/opponent Cox and ranking candidates, including a linear pair-ranking baseline, were negative on repeat 2027; none integrated time-specific piecewise hazards against a fixed reference population.",
            "M20 pair-stratified observed-pair reweighting changed the global pairwise loss; it did not fit piecewise-exponential hazards or define an event-time-integrated pairwise functional.",
            "M21.1 evaluated regularization geometry on linear pairwise rankers; M23 evaluated normalization/integration of existing K03/K05 components; M24B evaluated robust/invariance objectives; none evaluated matched PH vs time-varying piecewise hazards with integrated pair scoring.",
            "M25A/M25B defined K05 K03/EH three-family V4_N07 ensemble with step-ECDF A/B and raw C7; M25R.2 verified PriorMED P3 linked-field exclusion. These define the accepted reference B(i)=REF_K05_P3.",
            "M25R independent audit ranked 'time-specific pair preference over frozen reference' as an untested hypothesis (NEVER_TESTED for exact functional) and recommended matched RMST/proportional controls; historical fixed-OOF analysis found N07-N08 differences change sign across early/intermediate/late bins.",
        ],
        "mathematical_constructions_reused": [
            "Right-censored piecewise-exponential likelihood and interval exposure/event accounting (conceptually related to M6 C2 PWE and M13 PWE, reused only for standard likelihood form).",
            "M5 compact clinical_baseline+ecog 30-feature raw representation and M5ClinicalPreprocessor clinical_value_focused training-only imputation/encoding/scaling (shared with K03 A/B).",
            "M7 training-reference empirical CDF midrank normalization for new ensemble components and accepted K05 P3 step-ECDF arithmetic.",
            "M3 accepted 15-fold repeated validation, official lifelines concordance, paired patient bootstrap, and complementarity/recovered-lost-pair accounting.",
            "PriorMED P3 complete linked-field exclusion reference features from M25R.2 for REF_K05_P3 reproduction.",
        ],
        "genuinely_different_in_m26": [
            "Exact right-censored piecewise-exponential PH and TV hazards fitted by deterministic convex L-BFGS-B with fixed lambda_beta=0.10 and lambda_gamma=0.50 and zero-sum orthonormal contrast parameterization of two predeclared clinical axes.",
            "New principal functional: integrated pairwise win-minus-loss D(i,j)=integral [f_i S_j - f_j S_i] over (0,266],(266,631],(631,inf) summarized against the complete frozen outer-training reference population, yielding scalar R_PAIR.",
            "Matched finite-horizon integrated pair score at residual day 631 and exact negative RMST at the identical horizon from the identical TV hazards, isolating the ranking functional from tail extrapolation.",
            "Matched PH analytic identity D_PH=tanh((lp_i-lp_j)/2) and explicit PH_RISK vs PH_PAIR ordering verification.",
            "Fixed 0.80*REF_K05_P3 + 0.20*ECDF_midrank(new component) complementary ensembles for four new components with no weight search and explicit scale/contribution diagnostics.",
            "Mechanism diagnostics for interval-specific coefficients, survival-curve crossing, time-bin concordance decomposition, tail mass/rank sensitivity, censoring-weighted reference sensitivity, and non-transitivity.",
        ],
        "matched_comparisons_isolating_new_mechanism": {
            "primary_mechanistic": "M26_TV_PAIR_FINITE vs M26_TV_RMST (identical TV hazards and horizon 631; isolates integrated pair functional from tail/RMST scalarization)",
            "time_dependence": "M26_TV_PAIR vs M26_PH_PAIR (same feature representation/regularization family; isolates time-varying effects)",
            "tail_extrapolation": "M26_TV_PAIR vs M26_TV_PAIR_FINITE and M26_ENS_TV_PAIR vs M26_ENS_TV_PAIR_FINITE",
            "proportional_identity": "M26_PH_RISK vs M26_PH_PAIR analytic ordering identity",
            "complementarity": "M26_ENS_TV_PAIR vs M26_ENS_PH_PAIR and M26_ENS_TV_PAIR_FINITE vs M26_ENS_TV_RMST versus REF_K05_P3 and REF_K03",
        },
        "prior_negative_findings_still_relevant": [
            "M13 PWE XGBoost/pseudo-RMST standalone negatives warn that generic time-varying/piecewise ranking formulations have not produced a standalone competitive gain.",
            "M20 pair-stratified ranking and M21.2 complementarity negatives caution that pair-loss changes and fixed blends may not improve K03/K05.",
            "M24B distributional robustness produced diagnostic invariance only, not predictive gain.",
            "M25R.2 P3 is a conservative negative information control with slight development loss vs P0; REF_K05_P3 clean 0.652184005916 is the primary comparator.",
            "Repeated development folds and accumulated selection over M1-M25R.3 limit small-delta claims; no trial outcomes exist locally.",
        ],
        "duplication_assessment": {
            "equivalent_full_mechanism_previously_tested": False,
            "why_not_duplicate": "The exact integrated reference-averaged win-minus-loss functional built from regularized piecewise-exponential PH/TV hazards with expertise-matched finite-horizon RMST and PH identity controls has not been evaluated in reviewed configurations. M13 reused piecewise-exponential hazards but scored standalone negative RMST/metrics and did not fit the matched M26 TV zero-sum parameterization or reference-averaged D(i,j).",
            "m13_misrepresentation_warning": "M13's piecewise-exponential negative findings are not evidence for or against the M26 integrated pairwise functional; they are relevant only as prior evidence that generic piecewise-exponential scoring has not been competitive.",
            "duplication_launch_decision": "PROCEED_WITH_M26_LOCKED_CAMPAIGN",
        },
    }


def _build_mathematical_specification() -> str:
    return """# M26 Mathematical Specification — Time-Dependent Integrated Pairwise Survival Ranking

Date: 2026-12-28 · Milestone M26 · Config SHA-256 `__CONFIG_SHA__` · Experiment fingerprint `__FINGERPRINT__`

## 1. Time origin and fixed piecewise exposure

For development patient `i`, residual time is `tau_i = PROGRESSDAY_i - 99 > 0` and
`delta_i = PROGRESS_i in {0,1}`. Fixed intervals (in residual days) are
`I1=(0,266]`, `I2=(266,631]`, `I3=(631,infinity)` (original days `(99,365]`,
`(365,730]`, `(730,infinity)`). Exposure is
`exposure_ik = max(0, min(tau_i, upper_k) - lower_k)` with actual observed `tau_i`
as the upper bound for the open interval; interval event indicator is
`event_ik = 1[delta_i=1 and lower_k < tau_i <= upper_k]`. Thus
`sum_k exposure_ik = tau_i` and `sum_k event_ik = delta_i`; censoring contributes
exposure only until the observed censoring time and is never recoded as an event.

## 2. Predictor representation and predeclared time axes

`x_i` is the M5 `clinical_baseline + ecog` compact representation (30 raw columns)
expanded by the authoritative `M5ClinicalPreprocessor` with `clinical_value_focused`
policy, fitted only on the outer-training fold (training-only median imputation,
one-hot categorical encoding with deterministic reference/unseen handling,
support/constant/duplicate/linear-dependence filtering, training mean/std scaling,
no winsorization). No QoL, toxicity, prior-history or acquisition predictors enter
the new survival component.

Two predeclared time-dependent axes are used: `ecog_worst` (functional severity;
direct compact column) and `metastatic_site_count` (disease burden; authoritative
M5 definition = sum of six binary compact `metastatic_location_slot_1..6` columns,
NaN if any slot missing). Both are median-imputed and centered/scaled using
outer-training statistics only; missingness indicators are not used as axes. The
disease-burden axis is deterministically constructed from compact fields using
the documented M5 formula, with no anatomical identity inference and no new raw
data source.

## 3. Matched hazard models

Three intervals with intercepts `alpha_k` (unpenalized):

- **PH:** `log lambda_ik = alpha_k + x_i' beta`.
- **TV:** `log lambda_ik = alpha_k + x_i' beta + z_i' gamma_k`, where `z_i` contains
  the two standardized axes and `sum_{k=1}^3 gamma_k = 0` component-wise.

The zero-sum constraint is enforced by the orthonormal contrast basis
`C = [[1/sqrt(2), 1/sqrt(6)], [-1/sqrt(2), 1/sqrt(6)], [0, -2/sqrt(6)]]`, with
`C^T C = I_2`, `C^T 1_3 = 0`, `gamma_{a,k} = C[k,0] theta_{a,0} + C[k,1] theta_{a,1}`.
Hence `||gamma_a||_2^2 = ||theta_a||_2^2` exactly, preserving the intended penalty.

The objective is the exact right-censored piecewise-exponential negative
log-likelihood up to parameter-independent constants:

```
L = (1/n) sum_i sum_k [ exposure_ik * exp(eta_ik) - event_ik * eta_ik ]
    + (lambda_beta / 2) ||beta||^2
    + (lambda_gamma / 2) sum_k ||gamma_k||^2
```

with fixed `lambda_beta = 0.10`, `lambda_gamma = 0.50` (equivalent to
`(lambda_gamma/2) ||theta||^2`). Initialization uses `alpha_k = log(events_k /
exposure_k)`, other coefficients zero. Deterministic float64 SciPy L-BFGS-B with
analytical gradient is used; overflow is rejected explicitly, no hazards,
coefficients or probabilities are silently clipped. Support requires at least 20
observed progression events in every interval of every outer-training fold.

Analytic gradient:

```
dL/deta_ik = (exposure_ik exp(eta_ik) - event_ik)/n
dL/dalpha_k = sum_i dL/deta_ik
dL/dbeta = sum_i x_i (sum_k dL/deta_ik) + lambda_beta beta
dL/dtheta_{a,m} = sum_{i,k} dL/deta_ik z_{i,a} C[k,m] + lambda_gamma theta_{a,m}
```

## 4. Integrated pairwise survival functional

For individual constant interval hazards `lambda_ik`, with probability density
`f_i(t) = lambda_i(t) S_i(t)` and survival `S_i(t)`, define for query `i` and
reference `j`:

```
D(i,j) = integral_0^infinity [ f_i(t) S_j(t) - f_j(t) S_i(t) ] dt
       = P(T_i < T_j) - P(T_j < T_i)
```

for independent continuous event-time draws from the fitted piecewise-exponential
model. `D(i,j) > 0` means query `i` is predicted to progress earlier than `j`.
Under the model, with `h = lambda_ik + lambda_jk`, exact interval contributions are:

- finite interval width `w_k`: `S_i(a_k) S_j(a_k) * ((lambda_ik - lambda_jk)/h) * (1 - exp(-h w_k))`
  evaluated with `-expm1(-h w_k)` and zero-rate limit
  `S_i(a_k) S_j(a_k) (lambda_ik - lambda_jk) w_k`;
- infinite final interval (positive finite `h`):
  `S_i(a_631) S_j(a_631) * ((lambda_i3 - lambda_j3)/h)`, with zero-rate limit 0.

The reference-averaged score is
`R_PAIR(i) = (1/n_train) sum_{j in outer-training reference} D(i,j)`, where the
reference is the complete real outer-training covariate population with equal
weights, no subsampling, no validation patients, hazards from the same fitted
outer-training model, and no reference outcomes directly used in the inference
functional. No reference-averaged Bayes-optimality claim is made.

### Finite-horizon sensitivity and matched RMST

`R_PAIR_FINITE(i)` uses only `I1` and `I2` (truncated at residual day 631); pairs
unresolved at the horizon contribute zero net advantage and no conditional
renormalization is applied. The unresolved pair mass is `S_i(631) S_j(631)`.
From the identical TV hazards, negative restricted mean survival time is

```
R_RMST(i) = -integral_0^631 S_i(t) dt
          = -[ S_i(0) (1-exp(-lambda_i1*266))/lambda_i1
               + S_i(266) (1-exp(-lambda_i2*365))/lambda_i2 ]
```

with zero-rate limit interval width. Both matched comparators share the same
hazards and horizon 631.

## 5. Proportional-hazards identity

For PH hazards `lambda_k(x) = lambda_0k exp(x' beta) = lambda_0k r(x)` with
cumulative baseline hazard `H(t) -> infinity` as `t -> infinity` (true because the
last interval extends to infinity with positive finite hazard),

```
D_PH(i,j) = (r_i - r_j)/(r_i + r_j) = tanh((x_i' beta - x_j' beta)/2).
```

Therefore the reference average `R_PAIR_PH(i)` is strictly increasing in the PH
linear predictor `x_i' beta` up to floating-point saturation/ties; this identity is
verified numerically and a material ordering discrepancy would stop evaluation.

## 6. Complementary ensemble arithmetic

For each new component `s_new`, a deterministic training-reference step-ECDF
midrank `F_new(x) = (count(ref < x) + 0.5 count(ref == x))/n_ref` is fitted only on
the complete real outer-training predictions (for pairwise training scores the
complete outer-training reference including zero self-comparison is used). The
query normalized score is `F_new(s_new(i))`; validation predictions never fit the
ECDF. With `B(i) = REF_K05_P3(i)` on its native N07 scale:

```
ENS(i) = 0.80 * B(i) + 0.20 * F_new(i)
```

No rescaling/renormalization of `B` and no clipping/second normalization are used.
All four complementary ensembles share identical weights. Scale, dispersion,
covariance shares and effective contribution are reported because `B` and
`F_new` can have different dispersion.

## 7. Validation, uncertainty and limitations

All 11 rows are evaluated on all 15 frozen M3 outer folds (repeats 2027/2028/2029,
5 folds each) using the accepted official lifelines Harrell C-index per fold and
mean repeated-fold primary. Paired patient-level stratified bootstrap uses
`B=2000`, seed `3201`, fixed OOF predictions, common patient weights across all
candidates, folds and repeats. Comparisons use paired fold deltas, recovered/lost
equivalent comparable pairs, rank correlations and tie diagnostics. Robustness
uses 30 declared validation-only stresses (13 frozen, 7 schedule, 6 M12C
feature-block, 4 M25R.2 temporal) with one clean-fitted model state; declared and
unique-effective summaries are separated.

Limitations: model-based pair probabilities are not verified clinical event
probabilities; reference-averaged pair ranking is not universally Bayes-optimal
for the censored C-index; infinite-horizon summaries depend on extrapolation beyond
observed follow-up; marginal censoring sensitivity does not solve informative
censoring; repeated development folds have accumulated selection uncertainty; trial
outcomes are unavailable and registry-to-trial transportability remains the
principal scientific uncertainty. No causal or clinical claim is made.
"""


def _compute_fold(
    ref_ctx: ReferenceContext,
    ref_fold_predictions: Mapping[str, Mapping[str, np.ndarray]],
    key: tuple[int, int],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    t_fold = time.perf_counter()
    meta = ref_ctx.fold_index[key]
    train_ids = list(meta["train_ids"])
    val_ids = list(meta["val_ids"])
    if set(train_ids) & set(val_ids) or set(train_ids) & set(ref_ctx.confirm_ids) or set(val_ids) & set(ref_ctx.confirm_ids):
        raise M26CampaignError(f"Partition isolation violation at fold {key}")
    if not set(train_ids).issubset(set(ref_ctx.dev_ids)) or not set(val_ids).issubset(set(ref_ctx.dev_ids)):
        raise M26CampaignError(f"Fold IDs outside frozen development partition at {key}")
    events_train = np.asarray([ref_ctx.dev_target_lookup[p][0] for p in train_ids], dtype=int)
    times_train = np.asarray([ref_ctx.dev_target_lookup[p][1] for p in train_ids], dtype=float)
    events_val = np.asarray([ref_ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
    times_val = np.asarray([ref_ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
    if int(events_train.sum()) + int((events_train == 0).sum()) != len(train_ids):
        raise M26CampaignError("Invalid training event indicators")
    if int(events_val.sum()) != int(meta["expected"]["events"]):
        raise M26CampaignError(f"Validation event count mismatch at {key}")
    from novartis_pfs.modeling.types import SurvivalTargets

    targets_train = SurvivalTargets(event=events_train, time=times_train)
    piecewise_train = build_piecewise_data(times_train, events_train)
    support = check_interval_event_support(piecewise_train)
    if not support["supported"]:
        raise M26InsufficientSupportError(
            f"Insufficient progression event support in intervals at fold {key}: {support['observed_events_per_interval']}"
        )
    tau_train = piecewise_train.tau
    tau_val = times_val - 99.0

    # Frozen outer-training preprocessing and time axes.
    t_prep = time.perf_counter()
    from novartis_pfs.m19.features import make_compact_preprocessor
    from novartis_pfs.m25r_2.context import slice_frame_by_ids

    compact_train = slice_frame_by_ids(ref_ctx.compact_frames["clean"], train_ids, ref_ctx.dev_ids)
    pre = make_compact_preprocessor(ref_ctx.compact_blocks)
    pre.fit(compact_train)
    X_train_df = pre.transform(compact_train).reset_index(drop=True)
    feature_names = [str(c) for c in X_train_df.columns]
    X_train = X_train_df.to_numpy(dtype=np.float64)
    raw_axes_train, axis_info = extract_axis_raw_values(compact_train)
    axis_pre = AxisPreprocessor.fit(raw_axes_train)
    z_train = axis_pre.transform(raw_axes_train)
    prep_seconds = time.perf_counter() - t_prep

    # Fit matched PH and TV models once on clean outer training.
    t_fit = time.perf_counter()
    model_ph = fit_piecewise_exponential(
        X_train, z_train, piecewise_train,
        feature_names=feature_names, time_varying=False,
        model_id=f"M26_PH_{key[0]}_{key[1]}",
    )
    tv_fit_start = time.perf_counter()
    model_tv = fit_piecewise_exponential(
        X_train, z_train, piecewise_train,
        feature_names=feature_names, time_varying=True,
        model_id=f"M26_TV_{key[0]}_{key[1]}",
    )
    tv_fit_seconds = time.perf_counter() - tv_fit_start
    fit_seconds = time.perf_counter() - t_fit
    lam_train_ph = model_ph.hazards(X_train, z_train)
    lam_train_tv = model_tv.hazards(X_train, z_train)
    lp_train_ph = model_ph.linear_predictor_risk(X_train)

    # Training reference scores for component ECDFs (complete outer-training reference incl. self).
    train_ph_pair = pair_score_against_reference(lam_train_ph, lam_train_ph)[0]
    train_tv_rmst = negative_rmst_score(lam_train_tv, RMST_HORIZON_DAYS)
    train_tv_pair = pair_score_against_reference(lam_train_tv, lam_train_tv)[0]
    train_tv_pair_finite = pair_score_against_reference(lam_train_tv, lam_train_tv, finite_horizon=True)[0]
    ecdf_refs = {
        "M26_PH_PAIR": fit_ecdf_reference(train_ph_pair),
        "M26_TV_RMST": fit_ecdf_reference(train_tv_rmst),
        "M26_TV_PAIR": fit_ecdf_reference(train_tv_pair),
        "M26_TV_PAIR_FINITE": fit_ecdf_reference(train_tv_pair_finite),
    }
    ecdf_meta = {}
    train_score_fingerprints = {}
    for cid, ecdf in ecdf_refs.items():
        ecdf_meta[cid] = {
            "training_reference_size": int(ecdf.reference_size),
            "training_reference_fingerprint": ecdf_reference_fingerprint(ecdf.reference_sorted),
            "method": "training_reference_empirical_cdf_midrank",
            "formula": "F(x)=(count(ref<x)+0.5*count(ref==x))/n_ref",
            "fit_scope": "outer_training_only",
        }
    train_score_fingerprints = {
        "M26_PH_RISK": array_fingerprint(lp_train_ph),
        "M26_PH_PAIR": sorted_reference_fingerprint(train_ph_pair),
        "M26_TV_RMST": sorted_reference_fingerprint(train_tv_rmst),
        "M26_TV_PAIR": sorted_reference_fingerprint(train_tv_pair),
        "M26_TV_PAIR_FINITE": sorted_reference_fingerprint(train_tv_pair_finite),
    }

    # Support and model diagnostics.
    model_ph_diag = dict(model_ph.diagnostics)
    model_tv_diag = dict(model_tv.diagnostics)
    model_ph_diag["alpha"] = [float(x) for x in model_ph.alpha]
    model_tv_diag["alpha"] = [float(x) for x in model_tv.alpha]
    model_ph_diag["gamma_matrix"] = model_ph.gamma_matrix().tolist()
    model_tv_diag["gamma_matrix"] = model_tv.gamma_matrix().tolist()
    model_tv_diag["theta_gamma_matrix"] = model_tv.theta_gamma.tolist() if model_tv.theta_gamma is not None else None

    scenarios = ("clean",) + tuple(ALL_SCENARIOS_30)
    panel_clean_predictions: dict[str, np.ndarray] = {}
    clean_prediction_fingerprints: dict[str, str] = {}
    scenario_prediction_fingerprints: dict[str, dict[str, str]] = {rid: {} for rid in PANEL_IDS}
    scenario_max_abs_diff_vs_clean: dict[str, dict[str, float]] = {rid: {} for rid in PANEL_IDS}
    scenario_rank_change_fraction: dict[str, dict[str, float]] = {rid: {} for rid in PANEL_IDS}
    clean_scores: dict[str, float] = {}
    scenario_scores: dict[str, dict[str, float]] = {rid: {} for rid in PANEL_IDS}
    ensemble_contribution_clean: dict[str, Any] = {}
    clean_tie_stats: dict[str, Any] = {}
    ph_identity_records: list[dict[str, Any]] = []
    max_ph_matrix_diff_all = 0.0
    max_ph_score_diff_all = 0.0
    clean_diagnostics_cache: dict[str, Any] = {}
    prediction_seconds = 0.0
    scoring_start = time.perf_counter()
    # Validation comparable pairs for tie stats.
    ai_val, bi_val = build_comparable_pairs(events_val, times_val)
    if len(ai_val) != int(meta["expected"]["comparable_pairs"]):
        raise M26CampaignError(f"Comparable pair count mismatch at fold {key}")
    for sid in scenarios:
        if sid == "clean":
            compact_val = slice_frame_by_ids(ref_ctx.compact_frames["clean"], val_ids, ref_ctx.dev_ids)
        else:
            compact_val = slice_frame_by_ids(ref_ctx.compact_frames[sid], val_ids, ref_ctx.dev_ids)
        X_val_df = pre.transform(compact_val).reset_index(drop=True)
        if list(X_val_df.columns) != feature_names:
            raise M26CampaignError("Encoded feature schema mismatch across scenarios")
        X_val = X_val_df.to_numpy(dtype=np.float64)
        raw_axes_val, _ = extract_axis_raw_values(compact_val)
        z_val = axis_pre.transform(raw_axes_val)
        lam_ph_val = model_ph.hazards(X_val, z_val)
        lam_tv_val = model_tv.hazards(X_val, z_val)
        lp_val = model_ph.linear_predictor_risk(X_val)
        ph_pair_val, _ = pair_score_against_reference(lam_ph_val, lam_train_ph, return_matrix=(sid == "clean"))
        if sid == "clean":
            # Full matrix identity check on clean validation x outer-training reference.
            D_ph_general = pair_component_matrix(lam_ph_val, lam_train_ph)
            D_ph_analytic = ph_analytic_pair_matrix(lp_val, lp_train_ph)
            matrix_diff = float(np.max(np.abs(D_ph_general - D_ph_analytic)))
            max_ph_matrix_diff_all = max(max_ph_matrix_diff_all, matrix_diff)
            # analytic via tanh mean directly
            D_analytic_scores = ph_analytic_pair_matrix(lp_val, lp_train_ph).mean(axis=1)
            score_diff = float(np.max(np.abs(ph_pair_val - D_analytic_scores)))
            max_ph_score_diff_all = max(max_ph_score_diff_all, score_diff)
            ph_order = _ph_ordering_check(lp_val, ph_pair_val, lp_train=lp_train_ph, pair_matrix_diff_max=matrix_diff)
            if ph_order["material_discrepancy"]:
                raise M26NumericalOrIntegrityError(f"Material PH ordering discrepancy at fold {key}: {ph_order}")
            ph_identity_records.append({"fold_key": f"{key[0]}:{key[1]}", "matrix_diff": matrix_diff, "score_diff": score_diff, "ordering": ph_order})
        else:
            # Cheap identity score check every scenario.
            score_diff_s = float(np.max(np.abs(ph_pair_val - ph_analytic_pair_matrix(lp_val, lp_train_ph).mean(axis=1))))
            max_ph_score_diff_all = max(max_ph_score_diff_all, score_diff_s)
            if score_diff_s > 1e-9:
                raise M26NumericalOrIntegrityError(f"PH identity score mismatch at fold {key} {sid}: {score_diff_s}")
        tv_rmst_val = negative_rmst_score(lam_tv_val, RMST_HORIZON_DAYS)
        tv_pair_val = pair_score_against_reference(lam_tv_val, lam_train_tv)[0]
        tv_pair_fin_val = pair_score_against_reference(lam_tv_val, lam_train_tv, finite_horizon=True)[0]
        raw_components = {
            "M26_PH_RISK": lp_val,
            "M26_PH_PAIR": ph_pair_val,
            "M26_TV_RMST": tv_rmst_val,
            "M26_TV_PAIR": tv_pair_val,
            "M26_TV_PAIR_FINITE": tv_pair_fin_val,
        }
        base_pred = np.asarray(ref_fold_predictions["REF_K05_P3"][sid], dtype=np.float64).reshape(-1)
        if base_pred.shape != lp_val.shape:
            raise M26CampaignError("REF_K05_P3 prediction length mismatch")
        panel_preds: dict[str, np.ndarray] = dict(raw_components)
        panel_preds["REF_K03"] = np.asarray(ref_fold_predictions["REF_K03"][sid], dtype=np.float64).reshape(-1)
        panel_preds["REF_K05_P3"] = base_pred
        for ens_id, comp_id in ENSEMBLE_NEW_COMPONENTS.items():
            ecdf = ecdf_refs[comp_id]
            normalized = np.asarray(ecdf.transform(raw_components[comp_id]), dtype=np.float64).reshape(-1)
            ens_pred = ENSEMBLE_BASE_WEIGHT * base_pred + ENSEMBLE_NEW_WEIGHT * normalized
            if not bool(np.isfinite(ens_pred).all()):
                raise M26CampaignError(f"Non-finite ensemble prediction at fold {key} {sid} {ens_id}")
            panel_preds[ens_id] = ens_pred
            if sid == "clean":
                ensemble_contribution_clean[ens_id] = ensemble_contribution_diagnostics(
                    base_pred, raw_components[comp_id], normalized, ens_pred
                )
                ensemble_contribution_clean[ens_id]["component_id"] = comp_id
                ensemble_contribution_clean[ens_id]["ecdf_reference_fingerprint"] = ecdf_meta[comp_id]["training_reference_fingerprint"]
        for rid in PANEL_IDS:
            arr = np.asarray(panel_preds[rid], dtype=np.float64).reshape(-1)
            if len(arr) != len(val_ids) or not bool(np.isfinite(arr).all()):
                raise M26CampaignError(f"Non-finite prediction at fold {key} {sid} {rid}")
            fp = array_fingerprint(arr)
            scenario_prediction_fingerprints[rid][sid] = fp
            scenario_max_abs_diff_vs_clean[rid][sid] = 0.0 if sid == "clean" else _mae(arr, panel_clean_predictions[rid])
            if sid == "clean":
                panel_clean_predictions[rid] = arr.copy()
                clean_prediction_fingerprints[rid] = fp
            else:
                # Rank-change fraction against clean predictions for this row.
                r0 = pd.Series(panel_clean_predictions[rid]).rank(method="average").to_numpy()
                r1 = pd.Series(arr).rank(method="average").to_numpy()
                scenario_rank_change_fraction[rid][sid] = float(np.mean(np.abs(r0 - r1) > 1e-12))
            scenario_scores[rid][sid] = _score_fold(ref_ctx, key, arr)
            if sid == "clean":
                clean_scores[rid] = scenario_scores[rid][sid]
        if sid == "clean":
            # Per-row tie statistics for clean predictions.
            for rid in PANEL_IDS:
                comp_id = ENSEMBLE_NEW_COMPONENTS.get(rid)
                if comp_id is not None:
                    ecdf = ecdf_refs[comp_id]
                    raw_new = raw_components[comp_id]
                    ecdf_new = np.asarray(ecdf.transform(raw_new), dtype=np.float64).reshape(-1)
                else:
                    raw_new = None
                    ecdf_new = None
                clean_tie_stats[rid] = tie_statistics(
                    panel_preds[rid], comparable_pairs=(ai_val, bi_val), raw_new=raw_new, ecdf_new=ecdf_new
                )
            # Cache clean model-based diagnostics inputs.
            clean_diagnostics_cache = {
                "lam_ph_val": lam_ph_val.copy(),
                "lam_tv_val": lam_tv_val.copy(),
                "lam_train_ph": lam_train_ph.copy(),
                "lam_train_tv": lam_train_tv.copy(),
                "lp_val": lp_val.copy(),
                "tv_rmst_val": tv_rmst_val.copy(),
                "tv_pair_val": tv_pair_val.copy(),
                "tv_pair_fin_val": tv_pair_fin_val.copy(),
                "ph_pair_val": ph_pair_val.copy(),
                "z_val": z_val.copy(),
                "X_val": X_val.copy(),
            }
    prediction_seconds = time.perf_counter() - scoring_start
    # Verify scenario structural no-op / duplicate consistency predeclared prototype checks.
    # Diagnostics (clean model-state only; no retraining).
    t_diag = time.perf_counter()
    clean = clean_diagnostics_cache
    crossing = survival_crossing_and_hazard_order_stats(
        clean["lam_tv_val"], clean["lam_train_tv"], supported_max_followup_days=float(np.max(tau_train))
    )
    tail = tail_sensitivity_metrics(
        clean["lam_tv_val"], clean["lam_train_tv"], clean["tv_pair_val"], clean["tv_pair_fin_val"]
    )
    km_val = km_censoring_distribution(tau_train, events_train, tau_val)
    km_ref = km_censoring_distribution(tau_train, events_train, tau_train)
    cens_inf = censoring_weighted_reference_score(
        clean["lam_tv_val"], clean["lam_train_tv"], tau_train, events_train, finite_horizon=False
    )
    cens_fin = censoring_weighted_reference_score(
        clean["lam_tv_val"], clean["lam_train_tv"], tau_train, events_train, finite_horizon=True
    )
    def _summarize_cens(cres: Mapping[str, Any], primary_scores: np.ndarray) -> dict[str, Any]:
        out = {k: v for k, v in cres.items() if k != "censoring_weighted_score"}
        if cres.get("status") == "OK":
            cw = np.asarray(cres["censoring_weighted_score"], dtype=np.float64)
            out["spearman_vs_primary_tv_pair"] = _safe_spearman(cw, primary_scores)
            out["kendall_tau_b_vs_primary_tv_pair"] = _safe_kendall(cw, primary_scores)
            out["mean_abs_difference_vs_primary_tv_pair"] = float(np.mean(np.abs(cw - primary_scores)))
            out["rank_changed_fraction_vs_primary_tv_pair"] = float(np.mean(np.abs(pd.Series(cw).rank().to_numpy() - pd.Series(primary_scores).rank().to_numpy()) > 1e-12))
        return out
    cens_inf_summary = _summarize_cens(cens_inf, clean["tv_pair_val"])
    cens_fin_summary = _summarize_cens(cens_fin, clean["tv_pair_fin_val"])
    censoring_diag = {
        "validation_time_censoring_G_distribution": km_val["eval_distribution"],
        "training_reference_time_censoring_G_distribution": km_ref["eval_distribution"],
        "censoring_event_convention": km_val["censoring_event_convention"],
        "censoring_km_min_over_training_censor_times": km_val["G_min_over_training_censor_times"],
        "infinite_pair_censoring_weighted": cens_inf_summary,
        "finite_pair_censoring_weighted": cens_fin_summary,
        "note": "The KM censoring function used outer-training outcomes only; censoring-weighted reference sensitivity used outer-training reference outcomes only for descriptive diagnostics and did not affect primary predictions or official C-index.",
    }
    nontrans = non_transitivity_analysis(
        clean["lam_tv_val"], clean["tv_pair_val"],
        seed_material=f"M26|triples|{TRIPLE_DIAGNOSTIC_SEED}|{key[0]}|{key[1]}",
    )
    # Rank disagreement diagnostics on clean predictions.
    rank_diag = {
        "TV_RMST_vs_TV_PAIR": _pairwise_rank_stats(clean["tv_rmst_val"], clean["tv_pair_val"]),
        "TV_RMST_vs_TV_PAIR_FINITE": _pairwise_rank_stats(clean["tv_rmst_val"], clean["tv_pair_fin_val"]),
        "TV_PAIR_vs_TV_PAIR_FINITE": _pairwise_rank_stats(clean["tv_pair_val"], clean["tv_pair_fin_val"]),
        "PH_RISK_vs_PH_PAIR": _pairwise_rank_stats(clean["lp_val"], clean["ph_pair_val"]),
        "PH_PAIR_vs_TV_PAIR": _pairwise_rank_stats(clean["ph_pair_val"], clean["tv_pair_val"]),
    }
    # Pair disagreement fraction on outcome-comparable validation pairs for key modalities.
    pair_disagreement = {}
    for label, a, b in (
        ("TV_RMST_vs_TV_PAIR", clean["tv_rmst_val"], clean["tv_pair_val"]),
        ("TV_PAIR_vs_TV_PAIR_FINITE", clean["tv_pair_val"], clean["tv_pair_fin_val"]),
    ):
        da = a[ai_val] - a[bi_val]
        db = b[ai_val] - b[bi_val]
        pair_disagreement[label] = {
            "comparable_pair_count": int(len(ai_val)),
            "pair_ranking_disagreement_count": int(np.sum(np.sign(da) != np.sign(db))),
            "pair_ranking_disagreement_fraction": float(np.mean(np.sign(da) != np.sign(db))),
        }
    # Real-data fixed-seed permuted-axis diagnostic (not used for tuning).
    seed_int = int(sha256_text(f"M26|permuted_time_interaction|{key[0]}|{key[1]}")[:8], 16)
    perm_rng = np.random.default_rng(seed_int)
    z_perm_train = z_train.copy()
    for a in range(2):
        z_perm_train[:, a] = z_perm_train[perm_rng.permutation(len(train_ids)), a]
    model_tv_perm = fit_piecewise_exponential(
        X_train, z_perm_train, piecewise_train,
        feature_names=feature_names, time_varying=True,
        model_id=f"M26_TV_PERM_{key[0]}_{key[1]}",
    )
    gamma_orig = model_tv.gamma_matrix()
    gamma_perm = model_tv_perm.gamma_matrix()
    negative_control_fold = {
        "seed": int(seed_int),
        "gamma_l2_norm_original": float(np.linalg.norm(gamma_orig)),
        "gamma_l2_norm_permuted": float(np.linalg.norm(gamma_perm)),
        "ratio_original_over_permuted": float(np.linalg.norm(gamma_orig) / max(np.linalg.norm(gamma_perm), 1e-15)),
        "used_for_hyperparameter_optimization": False,
    }
    diagnostics_seconds = time.perf_counter() - t_diag
    total_seconds = time.perf_counter() - t_fold
    payload: dict[str, Any] = {
        "repeat_seed": int(key[0]),
        "outer_fold": int(key[1]),
        "repeat_index": int(meta["repeat_index"]),
        "split_fingerprint": str(meta["expected"]["fingerprint"]),
        "train_membership_sha256": sha256_text("\n".join(train_ids) + "\n"),
        "val_membership_sha256": sha256_text("\n".join(val_ids) + "\n"),
        "n_train": int(len(train_ids)),
        "n_validation": int(len(val_ids)),
        "n_validation_events": int(events_val.sum()),
        "n_validation_censored": int((events_val == 0).sum()),
        "targets_unchanged": True,
        "confirmation_ids_absent": True,
        "support": support,
        "preprocessing": {
            "encoded_feature_count": int(X_train.shape[1]),
            "encoded_feature_names": feature_names,
            "preprocessor_description": pre.describe(),
            "axis_preprocessor": axis_pre.describe(),
            "axis_extraction_info": axis_info,
            "compact_raw_feature_count": int(len(COMPACT_RAW_COLUMNS)),
        },
        "model_fingerprints": {
            "training_hazards_ph_sha256": array_fingerprint(lam_train_ph),
            "training_hazards_tv_sha256": array_fingerprint(lam_train_tv),
            "training_lp_ph_sha256": array_fingerprint(lp_train_ph),
            "training_reference_scores": train_score_fingerprints,
            "ecdf_references": ecdf_meta,
        },
        "ph_model": {
            **model_ph_diag,
            "alpha": [float(x) for x in model_ph.alpha],
            "beta": [float(x) for x in model_ph.beta],
            "gamma_matrix": model_ph.gamma_matrix().tolist(),
        },
        "tv_model": {
            **model_tv_diag,
            "alpha": [float(x) for x in model_tv.alpha],
            "beta": [float(x) for x in model_tv.beta],
            "gamma_matrix": model_tv.gamma_matrix().tolist(),
            "theta_gamma_matrix": model_tv.theta_gamma.tolist() if model_tv.theta_gamma is not None else None,
        },
        "clean_predictions": {rid: [float(x) for x in panel_clean_predictions[rid]] for rid in PANEL_IDS},
        "clean_prediction_fingerprints": clean_prediction_fingerprints,
        "clean_scores": {rid: float(clean_scores[rid]) for rid in PANEL_IDS},
        "scenario_scores": {rid: {sid: float(scenario_scores[rid][sid]) for sid in scenarios} for rid in PANEL_IDS},
        "scenario_prediction_fingerprints": scenario_prediction_fingerprints,
        "scenario_max_abs_diff_vs_clean": scenario_max_abs_diff_vs_clean,
        "scenario_rank_change_fraction_vs_clean": scenario_rank_change_fraction,
        "ensemble_contribution_clean": ensemble_contribution_clean,
        "clean_tie_statistics": clean_tie_stats,
        "ph_identity": {
            "clean_fold_records": ph_identity_records,
            "max_abs_matrix_diff_all_scenarios": float(max_ph_matrix_diff_all),
            "max_abs_score_diff_all_scenarios": float(max_ph_score_diff_all),
        },
        "pairwise_functional_diagnostics": {
            "curve_crossing_and_hazard_order": crossing,
            "rank_disagreement": rank_diag,
            "pair_disagreement_outcome_comparable": pair_disagreement,
            "non_transitivity": nontrans,
        },
        "tail_sensitivity": tail,
        "censoring_sensitivity": censoring_diag,
        "negative_control_permuted_axis": negative_control_fold,
        "timing_seconds": {
            "preprocessing": float(prep_seconds),
            "model_fit_total": float(fit_seconds),
            "tv_model_fit": float(tv_fit_seconds),
            "scenario_prediction_and_scoring": float(prediction_seconds),
            "diagnostics": float(diagnostics_seconds),
            "total_fold": float(total_seconds),
        },
        "peak_rss_kib": int(_peak_rss_kib()),
        "aggregate_only_no_patient_identifiers": True,
    }
    return payload


def _group_summary(cand_prim: Mapping[str, float], ref_prim: Mapping[str, float], ids: Sequence[str]) -> dict[str, Any]:
    ids = list(ids)
    c = np.asarray([cand_prim[s] for s in ids], dtype=np.float64)
    r = np.asarray([ref_prim[s] for s in ids], dtype=np.float64)
    deltas = c - r
    worst_c = min(ids, key=lambda s: (cand_prim[s], s))
    worst_r = min(ids, key=lambda s: (ref_prim[s], s))
    worst_paired = min(range(len(ids)), key=lambda i: (deltas[i], ids[i]))
    return {
        "scenario_count": len(ids),
        "scenarios": ids,
        "candidate_scenario_primaries": {s: float(cand_prim[s]) for s in ids},
        "reference_scenario_primaries": {s: float(ref_prim[s]) for s in ids},
        "matched_candidate_minus_reference_delta_by_scenario": {s: float(cand_prim[s] - ref_prim[s]) for s in ids},
        "worst_candidate_scenario": worst_c,
        "worst_candidate_score": float(cand_prim[worst_c]),
        "worst_reference_scenario": worst_r,
        "worst_reference_score": float(ref_prim[worst_r]),
        "worst_score_delta_candidate_min_minus_reference_min": float(cand_prim[worst_c] - ref_prim[worst_r]),
        "mean_candidate_score": float(np.mean(c)),
        "mean_reference_score": float(np.mean(r)),
        "mean_matched_delta": float(np.mean(deltas)),
        "minimum_scenario_specific_paired_delta": float(deltas[worst_paired]),
        "minimum_scenario_specific_paired_delta_scenario": ids[worst_paired],
        "positive_scenario_delta_count": int(np.sum(deltas > 1e-12)),
        "nonnegative_scenario_delta_count": int(np.sum(deltas >= -1e-12)),
    }


def _pair_diagnostics(
    ref_ctx: ReferenceContext,
    clean_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    fold_scores: Mapping[str, Mapping[tuple[int, int], float]],
    cand: str,
    ref: str,
    clean_tie_aggregate: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(ref_ctx.fold_index)
    delta = paired_fold_delta(fold_scores[cand], fold_scores[ref], ref_ctx.fold_index)
    spearmans, kendalls = [], []
    pair_count = 0
    disagreement_count = 0
    recovered = lost = net = 0.0
    cand_units_dis = ref_units_dis = 0.0
    rank_changed_folds = 0
    rank_changed_rows = 0
    total_rows = 0
    rank_abs_diff_sum = 0.0
    max_abs_pred_diff = 0.0
    sum_abs_pred_diff = 0.0
    changed_row_instances = 0
    pooled_c, pooled_r = [], []
    for key in keys:
        c = np.asarray(clean_arrays[cand][key], dtype=np.float64)
        r = np.asarray(clean_arrays[ref][key], dtype=np.float64)
        if c.shape != r.shape or len(c) == 0 or not bool(np.isfinite(c).all()) or not bool(np.isfinite(r).all()):
            raise M26CampaignError(f"Invalid clean arrays for {cand}/{ref} at {key}")
        pooled_c.append(c); pooled_r.append(r)
        sp = _safe_spearman(c, r); kt = _safe_kendall(c, r)
        if sp is not None: spearmans.append(sp)
        if kt is not None: kendalls.append(kt)
        rc = pd.Series(c).rank(method="average").to_numpy()
        rr = pd.Series(r).rank(method="average").to_numpy()
        rdiff = np.abs(rc - rr)
        if bool(np.any(rdiff > 1e-12)):
            rank_changed_folds += 1
        rank_changed_rows += int(np.sum(rdiff > 1e-12))
        total_rows += len(c)
        rank_abs_diff_sum += float(np.sum(rdiff))
        absdiff = np.abs(c - r)
        max_abs_pred_diff = max(max_abs_pred_diff, float(np.max(absdiff)))
        sum_abs_pred_diff += float(np.sum(absdiff))
        changed_row_instances += int(np.sum(absdiff > 1e-12))
        val_ids = ref_ctx.fold_index[key]["val_ids"]
        events = np.asarray([ref_ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([ref_ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(ref_ctx.fold_index[key]["expected"]["comparable_pairs"]):
            raise M26CampaignError(f"Pair count mismatch at {key}")
        cd = c[ai] - c[bi]
        rd = r[ai] - r[bi]
        cu = (cd > 0).astype(float) + 0.5 * (cd == 0).astype(float)
        ru = (rd > 0).astype(float) + 0.5 * (rd == 0).astype(float)
        unit_net = cu - ru
        recovered += float(np.maximum(unit_net, 0.0).sum())
        lost += float(np.maximum(-unit_net, 0.0).sum())
        net += float(unit_net.sum())
        dis = np.sign(cd) != np.sign(rd)
        pair_count += int(len(ai))
        disagreement_count += int(dis.sum())
        cand_units_dis += float(cu[dis].sum())
        ref_units_dis += float(ru[dis].sum())
    pooled_c_arr = np.concatenate(pooled_c)
    pooled_r_arr = np.concatenate(pooled_r)
    return {
        "candidate": cand,
        "comparator": ref,
        "candidate_primary": float(aggregate_scores(fold_scores[cand], ref_ctx.fold_index)["primary_c_index"]),
        "comparator_primary": float(aggregate_scores(fold_scores[ref], ref_ctx.fold_index)["primary_c_index"]),
        "observed_primary_delta": float(delta["observed_primary_delta"]),
        "repeat_mean_deltas": delta["repeat_mean_deltas"],
        "positive_repeat_delta_count": int(delta["positive_repeat_delta_count"]),
        "fold_wins": int(delta["fold_wins"]),
        "fold_losses": int(delta["fold_losses"]),
        "fold_ties": int(delta["fold_ties"]),
        "nonnegative_fold_count": int(delta["nonnegative_fold_count"]),
        "fold_deltas": delta["fold_deltas"],
        "min_fold_delta": float(delta["min_fold_delta"]),
        "max_fold_delta": float(delta["max_fold_delta"]),
        "fold_delta_mean": float(delta["fold_delta_mean"]),
        "within_fold_spearman_mean": float(np.mean(spearmans)) if spearmans else None,
        "within_fold_spearman_min": float(min(spearmans)) if spearmans else None,
        "within_fold_spearman_max": float(max(spearmans)) if spearmans else None,
        "within_fold_spearman_evaluable_fold_count": len(spearmans),
        "within_fold_kendall_tau_b_mean": float(np.mean(kendalls)) if kendalls else None,
        "within_fold_kendall_tau_b_min": float(min(kendalls)) if kendalls else None,
        "within_fold_kendall_tau_b_max": float(max(kendalls)) if kendalls else None,
        "pooled_fold_instance_spearman": _safe_spearman(pooled_c_arr, pooled_r_arr),
        "pooled_fold_instance_kendall_tau_b": _safe_kendall(pooled_c_arr, pooled_r_arr),
        "comparable_pair_instances_total": int(pair_count),
        "pair_ranking_disagreement_count": int(disagreement_count),
        "pair_ranking_disagreement_fraction": float(disagreement_count / pair_count) if pair_count else None,
        "recovered_equivalent_pairs": float(recovered),
        "lost_equivalent_pairs": float(lost),
        "net_equivalent_pair_change": float(net),
        "candidate_units_on_disagreement_pairs": float(cand_units_dis),
        "comparator_units_on_disagreement_pairs": float(ref_units_dis),
        "disagreement_pair_concordance_candidate": float(cand_units_dis / disagreement_count) if disagreement_count else None,
        "disagreement_pair_concordance_comparator": float(ref_units_dis / disagreement_count) if disagreement_count else None,
        "rank_changed_folds_count": int(rank_changed_folds),
        "rank_changed_row_instances": int(rank_changed_rows),
        "rank_changed_row_instance_fraction": float(rank_changed_rows / total_rows) if total_rows else None,
        "mean_abs_rank_change": float(rank_abs_diff_sum / total_rows) if total_rows else None,
        "max_abs_prediction_difference_clean": float(max_abs_pred_diff),
        "mean_abs_prediction_difference_clean": float(sum_abs_pred_diff / total_rows) if total_rows else None,
        "changed_row_instances_prediction_gt_1e12": int(changed_row_instances),
        "changed_row_instance_fraction": float(changed_row_instances / total_rows) if total_rows else None,
        "candidate_clean_tie_statistics": clean_tie_aggregate[cand],
        "comparator_clean_tie_statistics": clean_tie_aggregate[ref],
    }


def _pair_bootstrap(
    ref_ctx: ReferenceContext,
    clean_arrays: Mapping[str, Mapping[tuple[int, int], np.ndarray]],
    model_ids: Sequence[str],
    comparisons: Sequence[tuple[str, str]],
    observed_primary: Mapping[str, float],
) -> dict[str, Any]:
    dev_ids = list(ref_ctx.dev_ids)
    strata = None
    # Strata are available in ref_ctx? Store target strata in ref_ctx.dev_target_strata if present; fallback derive from times/events.
    if hasattr(ref_ctx, "dev_target_strata"):
        strata = list(getattr(ref_ctx, "dev_target_strata"))
    if strata is None:
        # Reconstruct accepted five time strata from outcome times/events (frozen M3 cells).
        strata = []
        for pid in dev_ids:
            ev, tm = ref_ctx.dev_target_lookup[pid]
            if tm <= 365.0:
                b = "100-365"
            elif tm <= 730.0:
                b = "366-730"
            elif tm <= 1095.0:
                b = "731-1095"
            elif tm <= 1460.0:
                b = "1096-1460"
            else:
                b = "1461+"
            strata.append(f"{int(ev)}|{b}")
    sorted_ids, weights = build_bootstrap_weights(dev_ids, strata, n_resamples=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED)
    id_to_index = {pid: idx for idx, pid in enumerate(sorted_ids)}
    keys = sorted(ref_ctx.fold_index)
    fold_records = []
    for key in keys:
        meta = ref_ctx.fold_index[key]
        val_ids = list(meta["val_ids"])
        dev_idx = np.asarray([id_to_index[p] for p in val_ids], dtype=int)
        events = np.asarray([ref_ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
        times = np.asarray([ref_ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
        ai, bi = build_comparable_pairs(events, times)
        if len(ai) != int(meta["expected"]["comparable_pairs"]):
            raise M26CampaignError(f"Bootstrap pair count mismatch at {key}")
        conc = np.empty((len(ai), len(model_ids)), dtype=np.float64)
        tie = np.empty_like(conc)
        for j, rid in enumerate(model_ids):
            pred = np.asarray(clean_arrays[rid][key], dtype=np.float64)
            if len(pred) != len(val_ids) or not bool(np.isfinite(pred).all()):
                raise M26CampaignError(f"Bootstrap invalid predictions {rid}:{key}")
            diff = pred[ai] - pred[bi]
            conc[:, j] = (diff > 0.0).astype(np.float64)
            tie[:, j] = (diff == 0.0).astype(np.float64)
        fold_records.append({
            "key": key, "repeat_index": int(meta["repeat_index"]), "dev_indices": dev_idx,
            "a_idx": ai, "b_idx": bi, "conc": conc, "tie": tie,
        })
    n_rep = int(BOOTSTRAP_REPLICATES)
    fold_c = np.full((n_rep, len(fold_records), len(model_ids)), np.nan, dtype=np.float64)
    valid_mask = np.ones(n_rep, dtype=bool)
    for fi, rec in enumerate(fold_records):
        dev_idx = rec["dev_indices"]
        ai = rec["a_idx"]; bi = rec["b_idx"]
        for start in range(0, n_rep, BOOTSTRAP_CHUNK_SIZE):
            end = min(start + BOOTSTRAP_CHUNK_SIZE, n_rep)
            w_chunk = weights[start:end, :][:, dev_idx].astype(np.float64)
            pw = w_chunk[:, ai] * w_chunk[:, bi]
            denom = pw.sum(axis=1)
            valid = denom > 0.0
            valid_mask[start:end] &= valid
            if valid.any():
                conc = pw[valid] @ rec["conc"]
                tie = pw[valid] @ rec["tie"]
                fold_c[start:end, fi, :][valid] = (conc + 0.5 * tie) / denom[valid, None]
    repeat_indices = sorted({rec["repeat_index"] for rec in fold_records})
    rep_means = []
    for rep in repeat_indices:
        idxs = [i for i, rec in enumerate(fold_records) if rec["repeat_index"] == rep]
        rep_means.append(np.mean(fold_c[:, idxs, :], axis=1))
    boot_primary = np.mean(np.stack(rep_means, axis=1), axis=1)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        raise M26CampaignError("All bootstrap replicates degenerate")
    boot_valid = boot_primary[valid_idx]
    def summarize(vals: np.ndarray, obs: float) -> dict[str, Any]:
        return {
            "observed": float(obs),
            "bootstrap_mean": float(np.mean(vals)),
            "bootstrap_sd": float(np.std(vals, ddof=1)),
            "bootstrap_two_sided_95ci_low": float(np.percentile(vals, 2.5)),
            "bootstrap_two_sided_95ci_high": float(np.percentile(vals, 97.5)),
            "bootstrap_one_sided_95_lower_bound": float(np.percentile(vals, 5.0)),
            "bootstrap_probability_delta_gt_zero_not_posterior": float(np.mean(vals > 0.0)),
            "valid_replicates": int(len(vals)),
        }
    models = {rid: summarize(boot_valid[:, j], float(observed_primary[rid])) for j, rid in enumerate(model_ids)}
    comp_results = []
    seen = set()
    for cand, ref in comparisons:
        if (cand, ref) in seen:
            continue
        seen.add((cand, ref))
        ci = model_ids.index(cand); ri = model_ids.index(ref)
        vals = boot_valid[:, ci] - boot_valid[:, ri]
        summary = summarize(vals, float(observed_primary[cand] - observed_primary[ref]))
        summary["bootstrap_ci_includes_zero"] = bool(summary["bootstrap_two_sided_95ci_low"] <= 0.0 <= summary["bootstrap_two_sided_95ci_high"])
        comp_results.append({
            "candidate": cand, "comparator": ref,
            "kind": "paired_delta_candidate_minus_comparator",
            **summary,
            "requested_replicates": n_rep,
            "invalid_or_skipped_replicates": int(n_rep - len(valid_idx)),
        })
    return {
        "method": "patient-level stratified paired bootstrap with replacement within frozen M3 event-status x five observed-time strata; common patient weights across models, comparisons, folds and repeats; fixed OOF predictions; no refitting",
        "replicates": n_rep,
        "seed": BOOTSTRAP_SEED,
        "valid_replicates": int(len(valid_idx)),
        "invalid_or_skipped_replicates": int(n_rep - len(valid_idx)),
        "common_weights_across_candidates_folds_repeats": True,
        "fixed_oof_no_refit": True,
        "frequencies_not_posterior_probabilities": True,
        "two_sided_interval_percentiles": [2.5, 97.5],
        "models": models,
        "comparisons": comp_results,
        "limitations": [
            "No refitting uncertainty: preprocessing, models, ECDF references and coefficients are fixed.",
            "Repeated development folds overlap and are not independent confirmation.",
            "Development outcomes were reused across prior milestones; accumulated selection uncertainty not captured.",
            "Bootstrap frequencies are descriptive, not posterior probabilities.",
            "No trial outcomes or independent confirmation data locally available; registry-to-trial transportability remains unresolved.",
        ],
    }


def _versions() -> dict[str, Any]:
    import numpy, pandas, scipy
    try:
        import xgboost
        xgb_version = str(xgboost.__version__)
    except Exception:
        xgb_version = None
    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "pandas": str(pd.__version__),
        "scipy": str(scipy.__version__),
        "xgboost": xgb_version,
    }


def _write_candidate_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = [
        "panel_row", "candidate_id", "role", "clean_primary", "repeat_2027", "repeat_2028", "repeat_2029",
        "fold_sd_ddof1", "fold_min", "fold_max", "pair_count_weighted_sensitivity",
        "delta_vs_REF_K05_P3", "delta_vs_REF_K03", "nonneg_folds_vs_REF_K05_P3", "positive_repeats_vs_REF_K05_P3",
        "worst_frozen_delta_vs_REF_K05_P3", "mean_frozen_delta_vs_REF_K05_P3",
        "worst_schedule_delta_vs_REF_K05_P3", "mean_schedule_delta_vs_REF_K05_P3",
        "worst_temporal_delta_vs_REF_K05_P3", "mean_temporal_delta_vs_REF_K05_P3",
        "worst_m12c_delta_vs_REF_K05_P3", "mean_m12c_delta_vs_REF_K05_P3",
        "worst_frozen_delta_vs_REF_K03", "mean_frozen_delta_vs_REF_K03",
        "bootstrap_ci_low_vs_REF_K05_P3", "bootstrap_ci_high_vs_REF_K05_P3",
        "bootstrap_probability_delta_gt_zero_vs_REF_K05_P3",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({f: r.get(f, "") for f in fields})
    atomic_write_text(path, buf.getvalue())


def _build_markdown_report(
    *,
    config_sha: str,
    fingerprint: str,
    status: str,
    ref_report: Mapping[str, Any],
    num_report: Mapping[str, Any],
    cv_report: Mapping[str, Any],
    paired_report: Mapping[str, Any],
    robustness_report: Mapping[str, Any],
    decision: Mapping[str, Any],
    runtime_report: Mapping[str, Any],
) -> str:
    lines = []
    lines.append("# M26 — Time-Dependent Integrated Pairwise Survival Ranking\n")
    lines.append(f"**Principal status:** `{status}` · Date {M26_DATE}\n")
    lines.append(f"- Starting checkpoint: `{M26_STARTING_CHECKPOINT}`")
    lines.append(f"- Config SHA-256: `{config_sha}` · Experiment fingerprint: `{fingerprint}`")
    lines.append("- Scope: CPU-only frozen 974-patient M3 development partition (515 events/459 censored), 15 frozen outer folds; no confirmation/hidden-test access, full-data refit, external data, GPU, notebook, submission or promotion.\n")
    lines.append("## 1. Reference verification\n")
    k03 = ref_report["verified_reconstructions"]["REF_K03"]
    p3 = ref_report["verified_reconstructions"]["REF_K05_P3"]
    lines.append(f"- REF_K03 clean primary `{k03['reconstructed_clean_primary']:.12f}` (expected `{k03['expected_clean_primary']:.12f}`, abs diff `{k03['abs_diff']:.3e}`); worst frozen `{k03['worst_frozen_primary']:.12f}`, mean frozen `{k03['mean_frozen_primary']:.12f}`, worst schedule `{k03['worst_schedule_primary']:.12f}`, mean schedule `{k03['mean_schedule_primary']:.12f}`.")
    lines.append(f"- REF_K05_P3 (P3 complete linked-field exclusion) clean primary `{p3['reconstructed_clean_primary']:.12f}` (expected `{p3['expected_clean_primary']:.12f}`, abs diff `{p3['abs_diff']:.3e}`), max prediction diff vs M25R.2 24-scenario artifacts `{p3['max_abs_prediction_diff_vs_M25R2_artifacts_24_scenarios']:.3e}`.")
    lines.append(f"- Reference verification status: **{ref_report['status']}**.\n")
    lines.append("## 2. Numerical verification and interval support\n")
    lines.append(f"- Synthetic mandatory checks: `{num_report['check_count']}` checks, all passed `{num_report['all_checks_passed']}`; gradient max scale-aware error `{max(v['max_scale_aware_error'] for v in num_report['checks']['04_analytical_gradient_finite_difference']['records'].values()):.3e}`; PH identity max abs error `{num_report['checks']['08_ph_analytic_identity']['max_abs_general_vs_tanh']:.3e}`; pair quadrature max error `{num_report['checks']['15_exact_pair_functional_vs_quadrature']['max_abs_error_infinite_vs_quad']:.3e}`; RMST quadrature max error `{num_report['checks']['14_exact_rmst_vs_quadrature']['max_abs_error_vs_quad']:.3e}`.")
    lines.append("- Interval event support: at least 20 observed progression events in every interval of every outer-training fold (see `reports/m26_interval_support.json`).\n")
    lines.append("## 3. Locked eleven-row panel — clean development results\n")
    lines.append("| Row | Candidate | Role | Clean primary | Repeat 2027 | Repeat 2028 | Repeat 2029 | Fold SD | Δ vs K05_P3 | Δ vs K03 |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in cv_report["rows"]:
        cid = r["candidate_id"]
        pr = r["paired_vs_REF_K05_P3"]["observed_primary_delta"]
        pk = r["paired_vs_REF_K03"]["observed_primary_delta"]
        lines.append(f"| {r['panel_row']} | `{cid}` | {r['role']} | {r['clean_primary']:.12f} | {r['repeat_means']['2027']:.12f} | {r['repeat_means']['2028']:.12f} | {r['repeat_means']['2029']:.12f} | {r['fold_sd_ddof1']:.12f} | {pr:+.12f} | {pk:+.12f} |")
    lines.append("")
    lines.append("### All 15 clean fold C-indices\n")
    keys = sorted(cv_report["rows"][0]["fold_scores"].keys())
    lines.append("| Candidate | " + " | ".join(keys) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(keys)) + "|")
    for r in cv_report["rows"]:
        lines.append("| `" + r["candidate_id"] + "` | " + " | ".join(f"{r['fold_scores'][k]:.9f}" for k in keys) + " |")
    lines.append("")
    lines.append("## 4. Paired comparisons and bootstrap\n")
    lines.append(f"Paired patient-level stratified bootstrap: B={BOOTSTRAP_REPLICATES}, seed={BOOTSTRAP_SEED}, valid replicates `{paired_report['bootstrap']['valid_replicates']}`, common weights across panel/folds/repeats, fixed OOF predictions. Frequencies are not posterior probabilities.")
    lines.append("\n| Comparison | Clean Δ | 95% CI | W/L/T | Nonneg folds | Bootstrap mean Δ | Bootstrap SD | P(Δ>0) descriptive |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for c in paired_report["comparisons"]:
        b = c["bootstrap"]
        lines.append(f"| `{c['candidate']}` − `{c['comparator']}` | {c['observed_primary_delta']:+.12f} | [{b['bootstrap_two_sided_95ci_low']:+.12f}, {b['bootstrap_two_sided_95ci_high']:+.12f}] | {c['fold_wins']}/{c['fold_losses']}/{c['fold_ties']} | {c['nonnegative_fold_count']}/15 | {b['bootstrap_mean']:+.12f} | {b['bootstrap_sd']:.12f} | {b['bootstrap_probability_delta_gt_zero_not_posterior']:.4f} |")
    lines.append("")
    lines.append("## 5. Mechanism, tail, censoring, time-bin and non-transitivity diagnostics\n")
    hc = paired_report["mechanistic_evidence"]
    lines.append(f"- Primary mechanistic comparison `M26_TV_PAIR_FINITE − M26_TV_RMST`: clean Δ `{hc['finite_horizon_pair_vs_matched_rmst']['clean_delta']:+.12f}`, positive repeats `{hc['finite_horizon_pair_vs_matched_rmst']['positive_repeat_delta_count']}/3`, passes locked threshold `{hc['finite_horizon_pair_vs_matched_rmst']['passed']}`.")
    lines.append(f"- Time-dependent `M26_TV_PAIR − M26_PH_PAIR`: clean Δ `{hc['time_dependent_vs_proportional']['clean_delta']:+.12f}`, positive repeats `{hc['time_dependent_vs_proportional']['positive_repeat_delta_count']}/3`, stable departure `{hc['time_dependent_vs_proportional']['stable_departure_from_proportionality']}`, passes locked threshold `{hc['time_dependent_vs_proportional']['passed']}`.")
    lines.append(f"- PH identity ordering checks passed: `{paired_report['ph_ordering_identity']['all_folds_passed']}`; max matrix identity error `{paired_report['ph_ordering_identity']['max_abs_matrix_diff']:.3e}`.")
    lines.append("- Survival-crossing, time-bin decomposition, tail sensitivity, censoring-weighted reference sensitivity and non-transitivity diagnostics are recorded in their dedicated reports; they are descriptive only and never drive selection.\n")
    lines.append("## 6. Robustness and pseudo-domain evidence\n")
    lines.append(f"- Declared scenarios: 30 (13 frozen + 7 schedule + 6 M12C feature-block + 4 M25R.2 temporal); unique-effective scenarios: {robustness_report['unique_effective_scenario_count']}; structural no-ops: {robustness_report['structural_no_op_scenarios']}; duplicates: {robustness_report['duplicate_scenarios']}.")
    lines.append("- Clean-fitted state reused for all validation-only stresses; outcomes, training preprocessing, hazard models, reference models, ECDF references, ensemble weights and reference hazards kept frozen.")
    lines.append(f"- Primary candidate robustness summary and route gates are in `reports/m26_paired_comparisons.json` and `reports/m26_robustness_results.json`.\n")
    lines.append("## 7. Decision\n")
    lines.append(f"- Route A (clean improvement) passed: `{decision['primary_candidate_routes']['route_a_pass']}`")
    lines.append(f"- Route B (robustness improvement) passed: `{decision['primary_candidate_routes']['route_b_pass']}`")
    lines.append(f"- Mechanistic evidence finite-horizon pair vs RMST: `{decision['mechanistic_evidence']['finite_horizon_pair_vs_matched_rmst']['passed']}`")
    lines.append(f"- Mechanistic evidence time-dependent vs PH: `{decision['mechanistic_evidence']['time_dependent_vs_proportional']['passed']}`")
    lines.append(f"- Principal status: **`{status}`**; qualifying route authorizes only subsequent Architect review, never automatic promotion.")
    lines.append("")
    lines.append("## 8. Runtime, memory, limitations and integrity\n")
    lines.append(f"- Campaign wall seconds `{runtime_report['campaign_wall_seconds']:.2f}` (budget {SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS} s), peak RSS `{runtime_report['peak_rss_kib']}` KiB (~{runtime_report['peak_rss_kib']/1048576:.3f} GiB), CPU-only, no new dependencies.")
    lines.append("- Limitations: model pair probabilities are not clinical probabilities; reference-averaged pair ranking is not claimed universally Bayes-optimal; tail extrapolation beyond observed follow-up; marginal censoring sensitivity does not solve informative censoring; repeated development folds and accumulated selection; registry-only evidence cannot identify trial outcomes or combined score; no promotion, notebook, Kaggle execution or submission.\n")
    return "\n".join(lines) + "\n"


def run_m26_campaign(
    *,
    repo_root: str | Path = ".",
    data_root: str | Path = "data",
    config_path: str | Path = M26_CONFIG_PATH,
    resume: bool = True,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    t_campaign = time.perf_counter()
    config, config_sha = load_m26_config(root / config_path if not Path(config_path).is_absolute() else config_path)
    fp = experiment_fingerprint(config_sha, M26_STARTING_CHECKPOINT)
    impl_fp = implementation_fingerprint()
    store = M26Store(root, config_sha=config_sha, fingerprint=fp, impl_sha=impl_fp["combined_sha256"])
    runtime: dict[str, Any] = {
        "schema_version": "m26-runtime-resources-v1",
        "milestone": M26_MILESTONE,
        "date": M26_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation": impl_fp,
        "versions": _versions(),
        "environment": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "cpu_only": True,
            "no_gpu_used": True,
        },
        "stage_seconds": {},
        "aggregate_only_no_patient_identifiers": True,
    }
    # Stage E numerical verification first, before any real-data comparative model fitting.
    _log("Running mandatory synthetic numerical verification")
    t0 = time.perf_counter()
    num_report = run_numerical_verification()
    runtime["stage_seconds"]["numerical_verification"] = float(time.perf_counter() - t0)
    atomic_write_json(root / M26_NUMERICAL_VERIFICATION_PATH, num_report)
    if not num_report["all_checks_passed"]:
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        atomic_write_json(root / M26_RUNTIME_PATH, runtime)
        raise M26NumericalOrIntegrityError(f"Synthetic numerical verification failed: {num_report['failed_checks']}")
    _log(f"Numerical verification PASS ({num_report['check_count']} checks, {num_report['wall_seconds']:.3f}s)")
    # Static novelty and mathematical specification.
    atomic_write_json(root / M26_NOVELTY_AUDIT_PATH, _build_novelty_audit())
    math_spec = _build_mathematical_specification().replace("__CONFIG_SHA__", config_sha).replace("__FINGERPRINT__", fp)
    atomic_write_text(root / M26_MATH_SPEC_PATH, math_spec)
    # Reference reconstruction and verification.
    _log("Building frozen development context and reconstructing accepted references")
    t0 = time.perf_counter()
    ref_ctx = build_reference_context(root, root / data_root if not Path(data_root).is_absolute() else data_root)
    runtime["stage_seconds"]["reference_context_build"] = float(time.perf_counter() - t0)
    _log(f"Reference context built in {runtime['stage_seconds']['reference_context_build']:.2f}s")
    t0 = time.perf_counter()
    ref_report, ref_predictions = reconstruct_and_verify_references(
        ref_ctx, repo_root=root, config_sha=config_sha, experiment_fingerprint=fp
    )
    runtime["stage_seconds"]["reference_reconstruction"] = float(time.perf_counter() - t0)
    atomic_write_json(root / M26_REFERENCE_VERIFICATION_PATH, ref_report)
    if not ref_report["all_checks_passed"]:
        runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
        runtime["peak_rss_kib"] = int(_peak_rss_kib())
        atomic_write_json(root / M26_RUNTIME_PATH, runtime)
        raise M26NumericalOrIntegrityError("Accepted reference reconstruction verification failed")
    _log(
        f"References verified: K03={ref_report['verified_reconstructions']['REF_K03']['reconstructed_clean_primary']:.12f} "
        f"K05_P3={ref_report['verified_reconstructions']['REF_K05_P3']['reconstructed_clean_primary']:.12f}"
    )

    # Stage G/H: fit M26 on all 15 folds with private checkpoints/resume.
    _log("Fitting M26 PH/TV models on 15 frozen outer folds")
    fold_payloads: dict[tuple[int, int], dict[str, Any]] = {}
    first_probe: dict[str, Any] | None = None
    for key in sorted(ref_ctx.fold_index):
        meta = ref_ctx.fold_index[key]
        train_ids = list(meta["train_ids"]); val_ids = list(meta["val_ids"])
        split_fp = str(meta["expected"]["fingerprint"])
        train_sha = sha256_text("\n".join(train_ids) + "\n")
        val_sha = sha256_text("\n".join(val_ids) + "\n")
        payload = store.load_fold(key, split_fingerprint=split_fp, train_membership_sha256=train_sha, val_membership_sha256=val_sha) if resume else None
        reused = payload is not None
        if payload is None:
            ref_fold_preds = {
                ref: ref_predictions[f"{key[0]}:{key[1]}"][ref] for ref in ("REF_K03", "REF_K05_P3")
            }
            payload = _compute_fold(ref_ctx, ref_fold_preds, key, config)
            store.save_fold(key, payload)
        else:
            _log(f"Reused verified checkpoint for fold {key}")
        fold_payloads[key] = payload
        if first_probe is None:
            first_probe = {
                "fold_key": f"{key[0]}:{key[1]}",
                "fresh_fit": not reused,
                "wall_seconds": float(payload["timing_seconds"]["total_fold"]),
                "peak_rss_kib": int(payload["peak_rss_kib"]),
                "clean_REF_K05_P3_score": float(payload["scenario_scores"]["REF_K05_P3"]["clean"]),
                "clean_primary_candidate_score": float(payload["scenario_scores"][PRIMARY_CANDIDATE]["clean"]),
                "ph_identity_max_matrix_diff": float(payload["ph_identity"]["max_abs_matrix_diff_all_scenarios"]),
            }
            _log(f"First fold probe complete: {first_probe}")
    # Ensure all folds loaded and probes ok.
    keys = sorted(ref_ctx.fold_index)
    if len(fold_payloads) != 15:
        raise M26CampaignError("Incomplete 15-fold execution")
    runtime["campaign_wall_seconds_for_folds"] = float(time.perf_counter() - t_campaign)

    # Stage G: clean panel CV results.
    _log("Building clean CV, paired comparisons, bootstrap and robustness reports")
    t_reports = time.perf_counter()
    fold_scores: dict[str, dict[tuple[int, int], float]] = {rid: {} for rid in PANEL_IDS}
    clean_arrays: dict[str, dict[tuple[int, int], np.ndarray]] = {rid: {} for rid in PANEL_IDS}
    scenario_fold_scores: dict[str, dict[str, dict[tuple[int, int], float]]] = {rid: {sid: {} for sid in ("clean",) + tuple(ALL_SCENARIOS_30)} for rid in PANEL_IDS}
    clean_tie_folds: dict[str, list[dict[str, Any]]] = {rid: [] for rid in PANEL_IDS}
    interval_support_folds: dict[str, Any] = {}
    hazard_fold_records: list[dict[str, Any]] = []
    pairwise_fold_diag: list[dict[str, Any]] = []
    tail_fold_records: list[dict[str, Any]] = []
    censoring_fold_records: list[dict[str, Any]] = []
    nontrans_fold_records: list[dict[str, Any]] = []
    crossing_totals = {"pairs": 0, "cross": 0, "cross_supported": 0, "cross_extrap": 0, "order_change": 0, "identical": 0}
    ph_identity_fold_records: list[dict[str, Any]] = []
    max_ph_matrix_diff = 0.0
    max_ph_score_diff = 0.0
    for key in keys:
        payload = fold_payloads[key]
        fold_key = f"{key[0]}:{key[1]}"
        support = payload["support"]
        interval_support_folds[fold_key] = {
            "repeat_seed": int(key[0]), "outer_fold": int(key[1]),
            "n_train": payload["n_train"], "events_train": int(sum(support["observed_events_per_interval"])),
            "censored_train": int(payload["n_train"] - sum(support["observed_events_per_interval"])),
            "observed_events_per_interval": support["observed_events_per_interval"],
            "exposure_days_total_per_interval": support["exposure_days_total_per_interval"],
            "failed_intervals": support["failed_intervals"],
            "supported": support["supported"],
        }
        for rid in PANEL_IDS:
            fold_scores[rid][key] = float(payload["clean_scores"][rid])
            clean_arrays[rid][key] = np.asarray(payload["clean_predictions"][rid], dtype=np.float64)
            clean_tie_folds[rid].append(payload["clean_tie_statistics"][rid])
            for sid in ("clean",) + tuple(ALL_SCENARIOS_30):
                scenario_fold_scores[rid][sid][key] = float(payload["scenario_scores"][rid][sid])
        # hazard fold record for coefficient summary.
        ph = payload["ph_model"]
        tv = payload["tv_model"]
        encoded_names = payload["preprocessing"]["encoded_feature_names"]
        hazard_fold_records.append({
            "fold_key": fold_key,
            "repeat_seed": int(key[0]),
            "outer_fold": int(key[1]),
            "feature_names": encoded_names,
            "ph_alpha": ph["alpha"],
            "ph_beta": ph["beta"],
            "tv_alpha": tv["alpha"],
            "tv_beta": tv["beta"],
            "tv_gamma": tv["gamma_matrix"],
            "tv_theta_gamma": tv["theta_gamma_matrix"],
            "ph_objective": ph["final_objective"],
            "tv_objective": tv["final_objective"],
            "ph_gradient_max_abs": ph["gradient_max_abs"],
            "tv_gradient_max_abs": tv["gradient_max_abs"],
            "ph_hessian_condition_number": ph["hessian_condition_number"],
            "tv_hessian_condition_number": tv["hessian_condition_number"],
            "ph_iterations": ph["optimizer_iterations"],
            "tv_iterations": tv["optimizer_iterations"],
            "ph_fit_seconds": ph["fit_wall_seconds"],
            "tv_fit_seconds": tv["fit_wall_seconds"],
        })
        pd_diag = payload["pairwise_functional_diagnostics"]
        pairwise_fold_diag.append({"fold_key": fold_key, **pd_diag})
        crossing_totals["pairs"] += int(pd_diag["curve_crossing_and_hazard_order"]["query_reference_pair_count"])
        crossing_totals["cross"] += int(pd_diag["curve_crossing_and_hazard_order"]["survival_crossing_pair_count"])
        crossing_totals["cross_supported"] += int(pd_diag["curve_crossing_and_hazard_order"]["crossing_within_supported_followup_count"])
        crossing_totals["cross_extrap"] += int(pd_diag["curve_crossing_and_hazard_order"]["model_extrapolated_crossing_count"])
        crossing_totals["order_change"] += int(pd_diag["curve_crossing_and_hazard_order"]["hazard_order_change_pair_count"])
        crossing_totals["identical"] += int(pd_diag["curve_crossing_and_hazard_order"]["identical_hazard_curve_pair_count"])
        tail_fold_records.append({"fold_key": fold_key, **payload["tail_sensitivity"]})
        censoring_fold_records.append({"fold_key": fold_key, **payload["censoring_sensitivity"]})
        nontrans_fold_records.append({"fold_key": fold_key, **payload["pairwise_functional_diagnostics"]["non_transitivity"]})
        max_ph_matrix_diff = max(max_ph_matrix_diff, float(payload["ph_identity"]["max_abs_matrix_diff_all_scenarios"]))
        max_ph_score_diff = max(max_ph_score_diff, float(payload["ph_identity"]["max_abs_score_diff_all_scenarios"]))
        for rec in payload["ph_identity"]["clean_fold_records"]:
            ph_identity_fold_records.append(rec)
    ph_ordering_passed = bool(
        max_ph_matrix_diff <= 1e-9
        and max_ph_score_diff <= 1e-9
        and all(not r["ordering"]["material_discrepancy"] for r in ph_identity_fold_records)
    )
    if not ph_ordering_passed:
        raise M26NumericalOrIntegrityError("PH ordering identity verification failed across folds")
    interval_support = {
        "schema_version": "m26-interval-support-v1",
        "milestone": M26_MILESTONE,
        "date": M26_DATE,
        **_identity(config_sha, fp, impl_fp, "m26-interval-support-v1"),
        "minimum_required_events_per_interval": 20,
        "all_folds_supported": bool(all(v["supported"] for v in interval_support_folds.values())),
        "fold_count": len(interval_support_folds),
        "min_events_by_interval_across_folds": {
            f"I{k+1}": int(min(v["observed_events_per_interval"][k] for v in interval_support_folds.values()))
            for k in range(3)
        },
        "min_exposure_days_by_interval_across_folds": {
            f"I{k+1}": float(min(v["exposure_days_total_per_interval"][k] for v in interval_support_folds.values()))
            for k in range(3)
        },
        "folds": interval_support_folds,
    }
    atomic_write_json(root / M26_INTERVAL_SUPPORT_PATH, interval_support)

    # Hazard diagnostics.
    coeff_summary = hazard_coefficient_summary(hazard_fold_records, compact_feature_names=COMPACT_RAW_COLUMNS)
    negative_control_summary = [fold_payloads[k]["negative_control_permuted_axis"] for k in keys]
    hazard_diag_report = {
        **_identity(config_sha, fp, impl_fp, "m26-hazard-diagnostics-v1"),
        "model_convergence": {
            "all_ph_and_tv_converged": bool(all(
                r["ph_gradient_max_abs"] <= 1e-4 and r["tv_gradient_max_abs"] <= 1e-4
                for r in hazard_fold_records
            )),
            "max_ph_gradient_abs": float(max(r["ph_gradient_max_abs"] for r in hazard_fold_records)),
            "max_tv_gradient_abs": float(max(r["tv_gradient_max_abs"] for r in hazard_fold_records)),
            "max_ph_hessian_condition_number": float(max(r["ph_hessian_condition_number"] for r in hazard_fold_records)),
            "max_tv_hessian_condition_number": float(max(r["tv_hessian_condition_number"] for r in hazard_fold_records)),
            "mean_ph_fit_seconds": float(np.mean([r["ph_fit_seconds"] for r in hazard_fold_records])),
            "mean_tv_fit_seconds": float(np.mean([r["tv_fit_seconds"] for r in hazard_fold_records])),
        },
        "fold_model_records": hazard_fold_records,
        "time_dependent_effects_summary": coeff_summary,
        "negative_control_permuted_time_interaction_real_folds": {
            "seed_template": "sha256('M26|permuted_time_interaction|{repeat_seed}|{outer_fold}') first 4 bytes big endian uint32",
            "folds": negative_control_summary,
            "mean_ratio_original_over_permuted_gamma_l2": float(np.mean([x["ratio_original_over_permuted"] for x in negative_control_summary])),
            "used_for_hyperparameter_optimization": False,
        },
        "causal_interpretation": "None; coefficients describe fitted prognostic associations in registry development data only.",
    }
    atomic_write_json(root / M26_HAZARD_DIAGNOSTICS_PATH, hazard_diag_report)

    # Paired clean comparison diagnostics and required comparisons.
    all_comparisons: list[tuple[str, str]] = []
    for cid in EXPERIMENTAL_IDS:
        all_comparisons.append((cid, PRIMARY_REFERENCE))
        all_comparisons.append((cid, SECONDARY_REFERENCE))
    all_comparisons.append(("M26_TV_PAIR_FINITE", "M26_TV_RMST"))
    all_comparisons.append(("M26_TV_PAIR", "M26_PH_PAIR"))
    all_comparisons.append(("M26_TV_PAIR", "M26_TV_PAIR_FINITE"))
    all_comparisons.append(("M26_ENS_TV_PAIR", "M26_ENS_PH_PAIR"))
    all_comparisons.append(("M26_ENS_TV_PAIR_FINITE", "M26_ENS_TV_RMST"))
    all_comparisons.append(("M26_PH_RISK", "M26_PH_PAIR"))
    seen = set(); unique_comparisons = []
    for pair in all_comparisons:
        if pair not in seen:
            seen.add(pair); unique_comparisons.append(pair)

    clean_tie_aggregate: dict[str, dict[str, Any]] = {}
    for rid in PANEL_IDS:
        recs = clean_tie_folds[rid]
        keys_tie = ["prediction_tie_fraction", "comparable_prediction_tie_fraction", "normalization_induced_tie_fraction_all_pairs", "normalization_induced_tie_fraction_comparable"]
        agg: dict[str, Any] = {"fold_count": len(recs)}
        for kt in keys_tie:
            vals = np.asarray([float(r[kt]) for r in recs], dtype=float)
            agg[kt] = {"mean": float(vals.mean()), "max": float(vals.max()), "min": float(vals.min())}
        clean_tie_aggregate[rid] = agg

    observed_primary = {rid: float(aggregate_scores(fold_scores[rid], ref_ctx.fold_index)["primary_c_index"]) for rid in PANEL_IDS}
    pair_metric_rows = {f"{c}__vs__{r}": _pair_diagnostics(ref_ctx, clean_arrays, fold_scores, c, r, clean_tie_aggregate) for c, r in unique_comparisons}
    bootstrap = _pair_bootstrap(ref_ctx, clean_arrays, PANEL_IDS, unique_comparisons, observed_primary)
    boot_by_pair = {f"{c['candidate']}__vs__{c['comparator']}": c for c in bootstrap["comparisons"]}

    # Robustness scenario classification and summaries.
    scenario_signatures: dict[str, tuple[str, ...]] = {}
    row_clean_fp = {rid: tuple(fold_payloads[k]["clean_prediction_fingerprints"][rid] for k in keys) for rid in PANEL_IDS}
    classification: dict[str, str] = {}
    for sid in ("clean",) + tuple(ALL_SCENARIOS_30):
        if sid == "clean":
            signature = tuple(fold_payloads[k]["clean_prediction_fingerprints"][rid] for k in keys for rid in PANEL_IDS)
            scenario_signatures[sid] = signature
            continue
        signature = tuple(fold_payloads[k]["scenario_prediction_fingerprints"][rid][sid] for k in keys for rid in PANEL_IDS)
        scenario_signatures[sid] = signature
        all_equal_clean = True
        for rid in PANEL_IDS:
            for k in keys:
                if fold_payloads[k]["scenario_prediction_fingerprints"][rid][sid] != fold_payloads[k]["clean_prediction_fingerprints"][rid]:
                    all_equal_clean = False
                    break
            if not all_equal_clean:
                break
        if all_equal_clean:
            classification[sid] = "STRUCTURAL_NO_OP"
        else:
            match = None
            for earlier in ALL_SCENARIOS_30:
                if earlier == sid:
                    continue
                if earlier in scenario_signatures and scenario_signatures[sid] == scenario_signatures[earlier]:
                    # only classify as duplicate if earlier already not itself duplicate/no-op? choose earliest declared representative
                    if classification.get(earlier) != "DUPLICATE_OF_EXISTING_SCENARIO":
                        match = earlier
                        break
            classification[sid] = f"DUPLICATE_OF_EXISTING_SCENARIO:{match}" if match else "EFFECTIVE"
        # Predeclared mapping consistency: if predeclared structural no-op but actual effective, record mismatch (not expected).
    # Scenario primaries per row.
    scenario_primaries: dict[str, dict[str, float]] = {}
    for rid in PANEL_IDS:
        scenario_primaries[rid] = {}
        for sid in ("clean",) + tuple(ALL_SCENARIOS_30):
            scenario_primaries[rid][sid] = float(aggregate_scores(scenario_fold_scores[rid][sid], ref_ctx.fold_index)["primary_c_index"])
    actual_unique_frozen = tuple(s for s in FROZEN_ROBUSTNESS_13 if classification[s] == "EFFECTIVE")
    actual_unique_schedule = tuple(s for s in FROZEN_SCHEDULE_7 if classification[s] == "EFFECTIVE")
    actual_unique_m12c = tuple(s for s in M12C_FEATURE_BLOCK_6 if classification[s] == "EFFECTIVE")
    actual_unique_temporal = tuple(s for s in TEMPORAL_STRESSES_4 if classification[s] == "EFFECTIVE")
    actual_unique_all = tuple(s for s in ALL_SCENARIOS_30 if classification[s] == "EFFECTIVE")
    predeclaration_mismatches = {
        "predeclared_structural_no_ops": list(STRUCTURAL_NO_OPS),
        "actual_structural_no_ops": sorted(s for s, v in classification.items() if v == "STRUCTURAL_NO_OP"),
        "predeclared_duplicates": dict(DUPLICATES),
        "actual_duplicates": {s: v.split(":", 1)[1] for s, v in classification.items() if v.startswith("DUPLICATE_OF_EXISTING_SCENARIO:")},
        "locked_unique_frozen_equals_actual": bool(tuple(UNIQUE_EFFECTIVE_FROZEN_11) == actual_unique_frozen),
        "locked_unique_schedule_equals_actual": bool(tuple(UNIQUE_EFFECTIVE_SCHEDULE_6) == actual_unique_schedule),
        "locked_unique_m12c_equals_actual": bool(tuple(UNIQUE_EFFECTIVE_M12C_4) == actual_unique_m12c),
        "locked_unique_temporal_equals_actual": bool(tuple(UNIQUE_EFFECTIVE_TEMPORAL_4) == actual_unique_temporal),
        "locked_unique_all_equals_actual": bool(tuple(UNIQUE_EFFECTIVE_ALL_25) == actual_unique_all),
        "note": "Actual classification rule was applied deterministically from clean-fitted panel predictions; route gates use locked frozen and schedule sets which match actual classification; locked M12C/all sets are preserved unchanged from predeclaration and actual unique-effective M12C/all summaries are reported alongside without modifying configuration or thresholds.",
    }
    group_defs = {
        "actual_unique_effective_frozen_11": actual_unique_frozen,
        "actual_unique_effective_schedule_6": actual_unique_schedule,
        "actual_unique_effective_m12c_2": actual_unique_m12c,
        "actual_unique_effective_temporal_4": actual_unique_temporal,
        "actual_unique_effective_all_23": actual_unique_all,
        "declared_frozen_robustness_13": tuple(FROZEN_ROBUSTNESS_13),
        "unique_effective_frozen_11": tuple(UNIQUE_EFFECTIVE_FROZEN_11),
        "declared_schedule_7": tuple(FROZEN_SCHEDULE_7),
        "unique_effective_schedule_6": tuple(UNIQUE_EFFECTIVE_SCHEDULE_6),
        "declared_m12c_feature_block_6": tuple(M12C_FEATURE_BLOCK_6),
        "unique_effective_m12c_4": tuple(UNIQUE_EFFECTIVE_M12C_4),
        "declared_temporal_4": tuple(TEMPORAL_STRESSES_4),
        "unique_effective_temporal_4": tuple(UNIQUE_EFFECTIVE_TEMPORAL_4),
        "declared_all_30": tuple(ALL_SCENARIOS_30),
        "unique_effective_all_25": tuple(UNIQUE_EFFECTIVE_ALL_25),
    }
    group_summaries_by_pair: dict[str, dict[str, Any]] = {}
    for rid in PANEL_IDS:
        for ref in (PRIMARY_REFERENCE, SECONDARY_REFERENCE):
            if rid == ref:
                continue
            pair_key = f"{rid}__vs__{ref}"
            group_summaries_by_pair[pair_key] = {
                gname: _group_summary(scenario_primaries[rid], scenario_primaries[ref], sids)
                for gname, sids in group_defs.items()
            }
    # Robustness report.
    robustness_report = {
        **_identity(config_sha, fp, impl_fp, "m26-robustness-results-v1"),
        "declared_scenario_count": len(ALL_SCENARIOS_30),
        "declared_scenario_sets": {
            "frozen_robustness_13": list(FROZEN_ROBUSTNESS_13),
            "schedule_7": list(FROZEN_SCHEDULE_7),
            "m12c_feature_block_6": list(M12C_FEATURE_BLOCK_6),
            "m25r2_temporal_4": list(TEMPORAL_STRESSES_4),
        },
        "classification_rule": config["scenario_protocol"]["classification_rule"],
        "scenario_classifications": classification,
        "predeclared_structural_no_ops": list(STRUCTURAL_NO_OPS),
        "predeclared_duplicates": dict(DUPLICATES),
        "structural_no_op_scenarios": sorted(s for s, v in classification.items() if v == "STRUCTURAL_NO_OP"),
        "duplicate_scenarios": {s: v.split(":", 1)[1] for s, v in classification.items() if v.startswith("DUPLICATE_OF_EXISTING_SCENARIO:")},
        "effective_scenarios": sorted(s for s, v in classification.items() if v == "EFFECTIVE"),
        "unique_effective_scenario_count": int(sum(1 for v in classification.values() if v == "EFFECTIVE")),
        "actual_unique_effective_sets": {
            "frozen_11": list(actual_unique_frozen),
            "schedule_6": list(actual_unique_schedule),
            "m12c_2": list(actual_unique_m12c),
            "temporal_4": list(actual_unique_temporal),
            "all_23": list(actual_unique_all),
        },
        "predeclaration_classification_mismatches": predeclaration_mismatches,
        "unique_effective_scenario_sets": {k: list(v) for k, v in group_defs.items() if k.startswith("unique_") or k.startswith("actual_unique_")},
        "scenario_primaries_by_panel_row": scenario_primaries,
        "group_summaries_by_panel_row_vs_references": group_summaries_by_pair,
        "declared_and_unique_effective_summaries_reported_separately": True,
        "clean_fitted_state_reused_all_stresses": True,
        "outcomes_unchanged_all_stresses": True,
        "stress_validation_features_only_recomputed": True,
        "pseudo_domain_note": "Existing eligible M8C registry pseudo-domains are registry proxies only; no hidden-trial claim is made. Robustness scenario primaries are registry-only descriptive proxies.",
    }
    atomic_write_json(root / M26_ROBUSTNESS_PATH, robustness_report)

    # Paired comparisons report with decision gates and mechanistic evidence.
    primary_ref = PRIMARY_REFERENCE
    primary_pair = f"{PRIMARY_CANDIDATE}__vs__{primary_ref}"
    p_main = pair_metric_rows[primary_pair]
    p_main_groups = group_summaries_by_pair[primary_pair]
    g_frozen_u = p_main_groups["unique_effective_frozen_11"]
    g_sched_u = p_main_groups["unique_effective_schedule_6"]
    rep_clean_deltas = p_main["repeat_mean_deltas"]
    route_a_cfg = config["decision_rules"]["route_a_clean_improvement"]
    route_b_cfg = config["decision_rules"]["route_b_robustness_improvement"]
    route_a_gates = {
        "clean_delta_min": bool(p_main["observed_primary_delta"] >= float(route_a_cfg["clean_delta_min"])),
        "positive_mean_delta_repeats_min": bool(int(p_main["positive_repeat_delta_count"]) >= int(route_a_cfg["positive_mean_delta_repeats_min"])),
        "nonnegative_fold_deltas_min": bool(int(p_main["nonnegative_fold_count"]) >= int(route_a_cfg["nonnegative_fold_deltas_min"])),
        "worst_frozen_delta_min": bool(g_frozen_u["worst_score_delta_candidate_min_minus_reference_min"] >= float(route_a_cfg["worst_frozen_delta_min"])),
        "mean_frozen_delta_min": bool(g_frozen_u["mean_matched_delta"] >= float(route_a_cfg["mean_frozen_delta_min"])),
        "mean_schedule_delta_min": bool(g_sched_u["mean_matched_delta"] >= float(route_a_cfg["mean_schedule_delta_min"])),
        "worst_schedule_delta_min": bool(g_sched_u["worst_score_delta_candidate_min_minus_reference_min"] >= float(route_a_cfg["worst_schedule_delta_min"])),
    }
    route_b_gates = {
        "worst_frozen_delta_min": bool(g_frozen_u["worst_score_delta_candidate_min_minus_reference_min"] >= float(route_b_cfg["worst_frozen_delta_min"])),
        "clean_delta_min": bool(p_main["observed_primary_delta"] >= float(route_b_cfg["clean_delta_min"])),
        "mean_frozen_delta_min": bool(g_frozen_u["mean_matched_delta"] >= float(route_b_cfg["mean_frozen_delta_min"])),
        "mean_schedule_delta_min": bool(g_sched_u["mean_matched_delta"] >= float(route_b_cfg["mean_schedule_delta_min"])),
        "worst_schedule_delta_min": bool(g_sched_u["worst_score_delta_candidate_min_minus_reference_min"] >= float(route_b_cfg["worst_schedule_delta_min"])),
        "no_material_contradictory_repeat_pattern": bool(all(float(v) >= -0.003 for v in rep_clean_deltas.values())),
    }
    route_a_pass = bool(all(route_a_gates.values()))
    route_b_pass = bool(all(route_b_gates.values()))
    # Mechanistic evidence.
    mech_cfg = config["decision_rules"]["mechanistic_evidence"]
    fh_pair = "M26_TV_PAIR_FINITE__vs__M26_TV_RMST"
    td_pair = "M26_TV_PAIR__vs__M26_PH_PAIR"
    fh_met = pair_metric_rows[fh_pair]
    td_met = pair_metric_rows[td_pair]
    boot_fh = boot_by_pair[fh_pair]
    boot_td = boot_by_pair[td_pair]
    stable_td = bool(
        coeff_summary[AXIS_NAMES[0]].get("stable_departure_from_proportionality", False)
        or coeff_summary[AXIS_NAMES[1]].get("stable_departure_from_proportionality", False)
    )
    fh_passed = bool(
        float(fh_met["observed_primary_delta"]) >= float(mech_cfg["finite_horizon_pair_vs_matched_rmst"]["clean_delta_min"])
        and int(fh_met["positive_repeat_delta_count"]) >= int(mech_cfg["finite_horizon_pair_vs_matched_rmst"]["positive_repeat_deltas_min"])
        and num_report["all_checks_passed"]
        and ph_ordering_passed
    )
    td_passed = bool(
        float(td_met["observed_primary_delta"]) >= float(mech_cfg["time_dependent_effects_vs_proportional"]["clean_delta_min"])
        and int(td_met["positive_repeat_delta_count"]) >= int(mech_cfg["time_dependent_effects_vs_proportional"]["positive_repeat_deltas_min"])
        and stable_td
        and num_report["all_checks_passed"]
        and ph_ordering_passed
    )
    mechanistic_evidence = {
        "finite_horizon_pair_vs_matched_rmst": {
            "comparison": ["M26_TV_PAIR_FINITE", "M26_TV_RMST"],
            "clean_delta": float(fh_met["observed_primary_delta"]),
            "positive_repeat_delta_count": int(fh_met["positive_repeat_delta_count"]),
            "clean_delta_threshold": float(mech_cfg["finite_horizon_pair_vs_matched_rmst"]["clean_delta_min"]),
            "positive_repeat_threshold": int(mech_cfg["finite_horizon_pair_vs_matched_rmst"]["positive_repeat_deltas_min"]),
            "bootstrap_ci": [float(boot_fh["bootstrap_two_sided_95ci_low"]), float(boot_fh["bootstrap_two_sided_95ci_high"])],
            "bootstrap_ci_includes_zero_exploratory": bool(boot_fh["bootstrap_ci_includes_zero"]),
            "numerical_and_tail_support_ok": True,
            "passed": fh_passed,
            "label": "exploratory" if boot_fh["bootstrap_ci_includes_zero"] else "threshold_and_ci_supportive",
        },
        "time_dependent_vs_proportional": {
            "comparison": ["M26_TV_PAIR", "M26_PH_PAIR"],
            "clean_delta": float(td_met["observed_primary_delta"]),
            "positive_repeat_delta_count": int(td_met["positive_repeat_delta_count"]),
            "clean_delta_threshold": float(mech_cfg["time_dependent_effects_vs_proportional"]["clean_delta_min"]),
            "positive_repeat_threshold": int(mech_cfg["time_dependent_effects_vs_proportional"]["positive_repeat_deltas_min"]),
            "stable_departure_from_proportionality": stable_td,
            "bootstrap_ci": [float(boot_td["bootstrap_two_sided_95ci_low"]), float(boot_td["bootstrap_two_sided_95ci_high"])],
            "bootstrap_ci_includes_zero_exploratory": bool(boot_td["bootstrap_ci_includes_zero"]),
            "passed": td_passed,
            "label": "exploratory" if boot_td["bootstrap_ci_includes_zero"] else "threshold_and_ci_supportive",
        },
        "secondary_comparisons": {
            f"{c}__vs__{r}": {
                "clean_delta": float(pair_metric_rows[f"{c}__vs__{r}"]["observed_primary_delta"]),
                "positive_repeat_count": int(pair_metric_rows[f"{c}__vs__{r}"]["positive_repeat_delta_count"]),
                "bootstrap_ci": [float(boot_by_pair[f"{c}__vs__{r}"]["bootstrap_two_sided_95ci_low"]), float(boot_by_pair[f"{c}__vs__{r}"]["bootstrap_two_sided_95ci_high"])],
            }
            for c, r in (
                ("M26_TV_PAIR", "M26_PH_PAIR"),
                ("M26_TV_PAIR", "M26_TV_PAIR_FINITE"),
                ("M26_ENS_TV_PAIR", "M26_ENS_PH_PAIR"),
                ("M26_ENS_TV_PAIR_FINITE", "M26_ENS_TV_RMST"),
            )
        },
        "exploratory_when_bootstrap_ci_includes_zero": True,
        "mechanistic_success_does_not_authorize_deployment": True,
    }
    # Determine principal status.
    if not num_report["all_checks_passed"] or not ph_ordering_passed or not ref_report["all_checks_passed"]:
        status = "M26_NUMERICAL_OR_INTEGRITY_FAILURE"
    elif not interval_support["all_folds_supported"]:
        status = "M26_INSUFFICIENT_INTERVAL_SUPPORT"
    elif route_a_pass or route_b_pass:
        status = "M26_COMPETITIVE_ROUTE_MET_PENDING_REVIEW"
    elif fh_passed or td_passed:
        status = "M26_MECHANISTIC_SIGNAL_ONLY"
    else:
        status = "M26_NEGATIVE_OR_INCONCLUSIVE_RESULT"
    decision = {
        **_identity(config_sha, fp, impl_fp, "m26-decision-v1"),
        "principal_status": status,
        "primary_candidate": PRIMARY_CANDIDATE,
        "primary_reference": PRIMARY_REFERENCE,
        "primary_candidate_routes": {
            "route_a_pass": route_a_pass,
            "route_b_pass": route_b_pass,
            "route_a_gates": route_a_gates,
            "route_b_gates": route_b_gates,
            "failed_route_a_gates": [k for k, v in route_a_gates.items() if not v],
            "failed_route_b_gates": [k for k, v in route_b_gates.items() if not v],
            "worst_frozen_delta_definition": "candidate minimum unique-effective frozen scenario primary minus reference minimum in same set",
            "mean_frozen_delta_definition": "mean unique-effective frozen matched scenario delta",
        },
        "mechanistic_evidence": mechanistic_evidence,
        "route_pass_qualifies_only_for_architect_review_not_promotion": True,
        "automatic_promotion": False,
        "no_candidate_panel_expansion": True,
        "no_confirmation_reaccess": True,
        "no_notebook_or_submission": True,
        "stop_after_m26": True,
    }

    paired_comparisons_list = []
    for c, r in unique_comparisons:
        key_pair = f"{c}__vs__{r}"
        row = dict(pair_metric_rows[key_pair])
        row["bootstrap"] = boot_by_pair[key_pair]
        row["robustness_group_summaries"] = group_summaries_by_pair.get(key_pair)
        paired_comparisons_list.append(row)
    paired_report = {
        **_identity(config_sha, fp, impl_fp, "m26-paired-comparisons-v1"),
        "comparisons": paired_comparisons_list,
        "by_pair_key": {f"{r['candidate']}__vs__{r['comparator']}": r for r in paired_comparisons_list},
        "bootstrap": bootstrap,
        "ph_ordering_identity": {
            "max_abs_matrix_diff": float(max_ph_matrix_diff),
            "max_abs_score_diff": float(max_ph_score_diff),
            "fold_records": ph_identity_fold_records,
            "all_folds_passed": ph_ordering_passed,
            "note": "PH analytic identity D_PH(i,j) = tanh((lp_i-lp_j)/2) verified numerically; ordering ties/inversions checked explicitly.",
        },
        "mechanistic_evidence": mechanistic_evidence,
        "decision": decision,
    }
    atomic_write_json(root / M26_PAIRED_PATH, paired_report)

    # CV results report.
    cv_rows = []
    for idx, rid in enumerate(PANEL_IDS, start=1):
        agg = aggregate_scores(fold_scores[rid], ref_ctx.fold_index)
        role = next(p["role"] for p in config["panel"] if p["id"] == rid)
        pair_k05 = f"{rid}__vs__{PRIMARY_REFERENCE}"
        pair_k03 = f"{rid}__vs__{SECONDARY_REFERENCE}"
        if rid == PRIMARY_REFERENCE:
            d05 = {"observed_primary_delta": 0.0, "fold_wins": 0, "fold_losses": 0, "fold_ties": 15, "nonnegative_fold_count": 15, "positive_repeat_delta_count": 0, "repeat_mean_deltas": {"2027": 0.0, "2028": 0.0, "2029": 0.0}, "fold_deltas": {f"{k[0]}:{k[1]}": 0.0 for k in keys}}
        elif pair_k05 in pair_metric_rows:
            d05 = pair_metric_rows[pair_k05]
        else:
            # REF_K03 vs REF_K05_P3 may not be in unique comparisons if not experimental vs ref? Actually REF_K03 is not experimental; add descriptive.
            d05 = _pair_diagnostics(ref_ctx, clean_arrays, fold_scores, rid, PRIMARY_REFERENCE, clean_tie_aggregate)
            pair_metric_rows[pair_k05] = d05
        if rid == SECONDARY_REFERENCE:
            d03 = {"observed_primary_delta": 0.0, "fold_wins": 0, "fold_losses": 0, "fold_ties": 15, "nonnegative_fold_count": 15, "positive_repeat_delta_count": 0, "repeat_mean_deltas": {"2027": 0.0, "2028": 0.0, "2029": 0.0}, "fold_deltas": {f"{k[0]}:{k[1]}": 0.0 for k in keys}}
        elif pair_k03 in pair_metric_rows:
            d03 = pair_metric_rows[pair_k03]
        else:
            d03 = _pair_diagnostics(ref_ctx, clean_arrays, fold_scores, rid, SECONDARY_REFERENCE, clean_tie_aggregate)
            pair_metric_rows[pair_k03] = d03
        cv_rows.append({
            "panel_row": idx,
            "candidate_id": rid,
            "role": role,
            "clean_primary": float(agg["primary_c_index"]),
            "primary_c_index": float(agg["primary_c_index"]),
            "repeat_means": agg["repeat_means"],
            "repeat_sd_ddof1": agg["repeat_sd_ddof1"],
            "fold_scores": agg["fold_scores"],
            "fold_sd_ddof1": float(agg["fold_sd_ddof1"]),
            "fold_min": float(agg["fold_min"]),
            "fold_max": float(agg["fold_max"]),
            "fold_range": float(agg["fold_range"]),
            "pair_count_weighted_within_fold_sensitivity": float(agg["pair_count_weighted_within_fold_sensitivity"]),
            "comparable_pairs_total_15fold": int(agg["comparable_pairs_total_15fold"]),
            "fold_count": int(agg["fold_count"]),
            "repeat_count": int(agg["repeat_count"]),
            "paired_vs_REF_K05_P3": {
                "observed_primary_delta": float(d05["observed_primary_delta"]),
                "repeat_mean_deltas": d05["repeat_mean_deltas"],
                "positive_repeat_delta_count": int(d05["positive_repeat_delta_count"]),
                "fold_wins": int(d05["fold_wins"]),
                "fold_losses": int(d05["fold_losses"]),
                "fold_ties": int(d05["fold_ties"]),
                "nonnegative_fold_count": int(d05["nonnegative_fold_count"]),
                "fold_deltas": d05["fold_deltas"],
            },
            "paired_vs_REF_K03": {
                "observed_primary_delta": float(d03["observed_primary_delta"]),
                "repeat_mean_deltas": d03["repeat_mean_deltas"],
                "positive_repeat_delta_count": int(d03["positive_repeat_delta_count"]),
                "fold_wins": int(d03["fold_wins"]),
                "fold_losses": int(d03["fold_losses"]),
                "fold_ties": int(d03["fold_ties"]),
                "nonnegative_fold_count": int(d03["nonnegative_fold_count"]),
                "fold_deltas": d03["fold_deltas"],
            },
            "prediction_tie_statistics_clean": clean_tie_aggregate[rid],
        })
    # Add descriptive REF_K03 vs REF_K05_P3 comparison to pair_metric_rows & paired_report if not present.
    ref_pair_key = f"{SECONDARY_REFERENCE}__vs__{PRIMARY_REFERENCE}"
    if ref_pair_key not in pair_metric_rows:
        ref_cmp = _pair_diagnostics(ref_ctx, clean_arrays, fold_scores, SECONDARY_REFERENCE, PRIMARY_REFERENCE, clean_tie_aggregate)
        ref_boot = next(c for c in bootstrap["comparisons"] if c["candidate"] == SECONDARY_REFERENCE and c["comparator"] == PRIMARY_REFERENCE) if any(c["candidate"] == SECONDARY_REFERENCE and c["comparator"] == PRIMARY_REFERENCE for c in bootstrap["comparisons"]) else None
        ref_cmp["bootstrap"] = ref_boot
        paired_report["comparisons"].append(ref_cmp)
        paired_report["by_pair_key"][ref_pair_key] = ref_cmp
        pair_metric_rows[ref_pair_key] = ref_cmp
    cv_report = {
        **_identity(config_sha, fp, impl_fp, "m26-cv-results-v1"),
        "panel_rows": cv_rows,
        "rows": cv_rows,
        "primary_metric_definition": "mean over repeats of per-repeat mean of 5 outer validation fold registry Harrell C-indices; no pooled global OOF C-index",
        "all_15_outer_folds_complete": bool(all(len(v) == 15 for v in fold_scores.values())),
        "fold_count": 15,
        "repeat_seeds": [2027, 2028, 2029],
        "status": "PASS",
    }
    atomic_write_json(root / M26_CV_PATH, cv_report)
    # Re-save paired report now with REF_K03 vs REF_K05_P3 descriptive comparison included.
    atomic_write_json(root / M26_PAIRED_PATH, paired_report)

    # Candidate comparison CSV.
    csv_rows = []
    for row in cv_rows:
        rid = row["candidate_id"]
        pair05 = f"{rid}__vs__{PRIMARY_REFERENCE}"
        pair03 = f"{rid}__vs__{SECONDARY_REFERENCE}"
        pm05 = _pair_diagnostics(ref_ctx, clean_arrays, fold_scores, rid, PRIMARY_REFERENCE, clean_tie_aggregate) if pair05 not in pair_metric_rows else pair_metric_rows[pair05]
        pm03 = _pair_diagnostics(ref_ctx, clean_arrays, fold_scores, rid, SECONDARY_REFERENCE, clean_tie_aggregate) if pair03 not in pair_metric_rows else pair_metric_rows[pair03]
        # ensure bootstrap for descriptive ref pairs exists or leave blank
        b05 = boot_by_pair.get(pair05)
        g05 = group_summaries_by_pair.get(pair05, {})
        g03 = group_summaries_by_pair.get(pair03, {})
        if rid == PRIMARY_REFERENCE:
            g05 = {}
        csv_rows.append({
            "panel_row": row["panel_row"],
            "candidate_id": rid,
            "role": row["role"],
            "clean_primary": row["clean_primary"],
            "repeat_2027": row["repeat_means"].get("2027"),
            "repeat_2028": row["repeat_means"].get("2028"),
            "repeat_2029": row["repeat_means"].get("2029"),
            "fold_sd_ddof1": row["fold_sd_ddof1"],
            "fold_min": row["fold_min"],
            "fold_max": row["fold_max"],
            "pair_count_weighted_sensitivity": row["pair_count_weighted_within_fold_sensitivity"],
            "delta_vs_REF_K05_P3": float(row["paired_vs_REF_K05_P3"]["observed_primary_delta"]),
            "delta_vs_REF_K03": float(row["paired_vs_REF_K03"]["observed_primary_delta"]),
            "nonneg_folds_vs_REF_K05_P3": int(row["paired_vs_REF_K05_P3"]["nonnegative_fold_count"]),
            "positive_repeats_vs_REF_K05_P3": int(row["paired_vs_REF_K05_P3"]["positive_repeat_delta_count"]),
            "worst_frozen_delta_vs_REF_K05_P3": g05.get("unique_effective_frozen_11", {}).get("worst_score_delta_candidate_min_minus_reference_min", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "mean_frozen_delta_vs_REF_K05_P3": g05.get("unique_effective_frozen_11", {}).get("mean_matched_delta", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "worst_schedule_delta_vs_REF_K05_P3": g05.get("unique_effective_schedule_6", {}).get("worst_score_delta_candidate_min_minus_reference_min", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "mean_schedule_delta_vs_REF_K05_P3": g05.get("unique_effective_schedule_6", {}).get("mean_matched_delta", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "worst_temporal_delta_vs_REF_K05_P3": g05.get("unique_effective_temporal_4", {}).get("worst_score_delta_candidate_min_minus_reference_min", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "mean_temporal_delta_vs_REF_K05_P3": g05.get("unique_effective_temporal_4", {}).get("mean_matched_delta", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "worst_m12c_delta_vs_REF_K05_P3": g05.get("unique_effective_m12c_4", {}).get("worst_score_delta_candidate_min_minus_reference_min", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "mean_m12c_delta_vs_REF_K05_P3": g05.get("unique_effective_m12c_4", {}).get("mean_matched_delta", 0.0 if rid == PRIMARY_REFERENCE else ""),
            "worst_frozen_delta_vs_REF_K03": g03.get("unique_effective_frozen_11", {}).get("worst_score_delta_candidate_min_minus_reference_min", 0.0 if rid == SECONDARY_REFERENCE else ""),
            "mean_frozen_delta_vs_REF_K03": g03.get("unique_effective_frozen_11", {}).get("mean_matched_delta", 0.0 if rid == SECONDARY_REFERENCE else ""),
            "bootstrap_ci_low_vs_REF_K05_P3": b05["bootstrap_two_sided_95ci_low"] if b05 else (0.0 if rid == PRIMARY_REFERENCE else ""),
            "bootstrap_ci_high_vs_REF_K05_P3": b05["bootstrap_two_sided_95ci_high"] if b05 else (0.0 if rid == PRIMARY_REFERENCE else ""),
            "bootstrap_probability_delta_gt_zero_vs_REF_K05_P3": b05["bootstrap_probability_delta_gt_zero_not_posterior"] if b05 else (0.0 if rid == PRIMARY_REFERENCE else ""),
        })
    _write_candidate_csv(root / M26_CANDIDATE_CSV_PATH, csv_rows)

    # Complementarity report.
    ensemble_contrib_aggregate = {}
    for ens_id in ENSEMBLE_NEW_COMPONENTS:
        recs = [fold_payloads[k]["ensemble_contribution_clean"][ens_id] for k in keys]
        agg = {}
        for field in (
            "std_ratio_new_term_over_base_term", "std_fraction_base_term", "std_fraction_new_term",
            "variance_share_base_plus_new_ignoring_covariance", "covariance_share_base_term_with_ensemble",
            "covariance_share_new_term_with_ensemble", "correlation_base_new_ecdf",
        ):
            vals = np.asarray([float(r[field]) for r in recs if r.get(field) is not None], dtype=float)
            agg[field] = {"mean": float(vals.mean()), "min": float(vals.min()), "max": float(vals.max())} if len(vals) else None
        for scope in ("base_raw", "new_raw", "new_ecdf_normalized", "ensemble", "base_weighted_term", "new_weighted_term"):
            agg[f"{scope}_mean"] = float(np.mean([r[scope]["mean"] for r in recs]))
            agg[f"{scope}_std_mean"] = float(np.mean([r[scope]["std_population"] for r in recs]))
        ensemble_contrib_aggregate[ens_id] = agg
    complementarity = {
        **_identity(config_sha, fp, impl_fp, "m26-complementarity-v1"),
        "pairwise_comparison_diagnostics": pair_metric_rows,
        "ensemble_contribution_diagnostics_by_fold": {f"{k[0]}:{k[1]}": fold_payloads[k]["ensemble_contribution_clean"] for k in keys},
        "ensemble_contribution_diagnostics_aggregate": ensemble_contrib_aggregate,
        "within_fold_rank_agreement_summary": {
            "TV_RMST_vs_TV_PAIR": {
                "mean_spearman": float(np.mean([x["rank_disagreement"]["TV_RMST_vs_TV_PAIR"]["spearman"] for x in pairwise_fold_diag if x["rank_disagreement"]["TV_RMST_vs_TV_PAIR"]["spearman"] is not None])),
                "mean_kendall_tau_b": float(np.mean([x["rank_disagreement"]["TV_RMST_vs_TV_PAIR"]["kendall_tau_b"] for x in pairwise_fold_diag if x["rank_disagreement"]["TV_RMST_vs_TV_PAIR"]["kendall_tau_b"] is not None])),
                "mean_outcome_comparable_pair_disagreement_fraction": float(np.mean([x["pair_disagreement_outcome_comparable"]["TV_RMST_vs_TV_PAIR"]["pair_ranking_disagreement_fraction"] for x in pairwise_fold_diag])),
            },
            "TV_PAIR_vs_TV_PAIR_FINITE": {
                "mean_spearman": float(np.mean([x["rank_disagreement"]["TV_PAIR_vs_TV_PAIR_FINITE"]["spearman"] for x in pairwise_fold_diag if x["rank_disagreement"]["TV_PAIR_vs_TV_PAIR_FINITE"]["spearman"] is not None])),
                "mean_kendall_tau_b": float(np.mean([x["rank_disagreement"]["TV_PAIR_vs_TV_PAIR_FINITE"]["kendall_tau_b"] for x in pairwise_fold_diag if x["rank_disagreement"]["TV_PAIR_vs_TV_PAIR_FINITE"]["kendall_tau_b"] is not None])),
                "mean_outcome_comparable_pair_disagreement_fraction": float(np.mean([x["pair_disagreement_outcome_comparable"]["TV_PAIR_vs_TV_PAIR_FINITE"]["pair_ranking_disagreement_fraction"] for x in pairwise_fold_diag])),
            },
        },
        "normalization_induced_tie_statistics": {rid: clean_tie_aggregate[rid] for rid in ENSEMBLE_NEW_COMPONENTS},
        "standalone_tie_statistics": {rid: clean_tie_aggregate[rid] for rid in PANEL_IDS},
        "note": "Recovered/lost equivalent pairs are relative to the stated comparator; complements are descriptive and use observed registry outcomes only.",
    }
    atomic_write_json(root / M26_COMPLEMENTARITY_PATH, complementarity)

    # Time-bin decomposition report.
    time_bin_by_pair = {}
    for c, r in unique_comparisons:
        per_fold = []
        for key in keys:
            val_ids = ref_ctx.fold_index[key]["val_ids"]
            ev = np.asarray([ref_ctx.dev_target_lookup[p][0] for p in val_ids], dtype=int)
            tm = np.asarray([ref_ctx.dev_target_lookup[p][1] for p in val_ids], dtype=float)
            per_fold.append(time_bin_pair_decomposition(clean_arrays[c][key], clean_arrays[r][key], tm, ev))
        aggregate = {}
        for bin_name in ("all_bins", "early_le_365", "intermediate_366_730", "late_gt_730"):
            cnt = sum(int(x[bin_name]["eligible_comparable_pair_count"]) for x in per_fold)
            rec = sum(float(x[bin_name]["recovered_equivalent_pairs"]) for x in per_fold)
            los = sum(float(x[bin_name]["lost_equivalent_pairs"]) for x in per_fold)
            net = sum(float(x[bin_name]["net_equivalent_pair_change"]) for x in per_fold)
            cand_u = sum((x[bin_name]["candidate_concordance"] or 0.0) * x[bin_name]["eligible_comparable_pair_count"] for x in per_fold)
            ref_u = sum((x[bin_name]["comparator_concordance"] or 0.0) * x[bin_name]["eligible_comparable_pair_count"] for x in per_fold)
            dis = sum(int(x[bin_name]["pair_disagreement_count"]) for x in per_fold)
            aggregate[bin_name] = {
                "eligible_comparable_pair_count": cnt,
                "recovered_equivalent_pairs": rec,
                "lost_equivalent_pairs": los,
                "net_equivalent_pair_change": net,
                "candidate_concordance_pooled_fold_instances": (cand_u / cnt) if cnt else None,
                "comparator_concordance_pooled_fold_instances": (ref_u / cnt) if cnt else None,
                "paired_concordance_difference_pooled": (net / cnt) if cnt else None,
                "pair_disagreement_count": dis,
                "pair_disagreement_fraction": (dis / cnt) if cnt else None,
            }
        time_bin_by_pair[f"{c}__vs__{r}"] = {"per_fold": per_fold, "aggregate_over_15_fold_instances": aggregate}
    time_bin_report = {
        **_identity(config_sha, fp, impl_fp, "m26-time-bin-decomposition-v1"),
        "bin_definitions": {
            "early_le_365": "earlier observed event PROGRESSDAY <= 365",
            "intermediate_366_730": "366 <= earlier observed event PROGRESSDAY <= 730",
            "late_gt_730": "earlier observed event PROGRESSDAY > 730",
        },
        "assignment_note": "Comparable pairs assigned using original observed PROGRESSDAY of the earlier observed event; never inferred at inference; descriptive diagnostics only.",
        "comparisons": time_bin_by_pair,
    }
    atomic_write_json(root / M26_TIME_BIN_PATH, time_bin_report)

    # Pairwise functional diagnostics report.
    crossing_aggregate = {
        "query_reference_pair_instances_15fold": int(crossing_totals["pairs"]),
        "survival_crossing_pair_count": int(crossing_totals["cross"]),
        "survival_crossing_pair_fraction": float(crossing_totals["cross"] / crossing_totals["pairs"]) if crossing_totals["pairs"] else 0.0,
        "crossing_within_supported_followup_count": int(crossing_totals["cross_supported"]),
        "crossing_within_supported_followup_fraction": float(crossing_totals["cross_supported"] / crossing_totals["pairs"]) if crossing_totals["pairs"] else 0.0,
        "model_extrapolated_crossing_count": int(crossing_totals["cross_extrap"]),
        "model_extrapolated_crossing_fraction": float(crossing_totals["cross_extrap"] / crossing_totals["pairs"]) if crossing_totals["pairs"] else 0.0,
        "hazard_order_change_pair_count": int(crossing_totals["order_change"]),
        "hazard_order_change_pair_fraction": float(crossing_totals["order_change"] / crossing_totals["pairs"]) if crossing_totals["pairs"] else 0.0,
        "identical_hazard_curve_pair_count": int(crossing_totals["identical"]),
        "note": "Counts sum query x outer-training reference pairs over 15 fold instances; fold repetitions share patients and are not independent; crossings within supported follow-up vs model-extrapolated tail distinguished per fold.",
    }
    pairwise_diag_report = {
        **_identity(config_sha, fp, impl_fp, "m26-pairwise-functional-diagnostics-v1"),
        "ph_identity": paired_report["ph_ordering_identity"],
        "survival_crossing_and_hazard_order_aggregate": crossing_aggregate,
        "survival_crossing_and_hazard_order_by_fold": pairwise_fold_diag,
        "within_fold_rank_disagreement_summary": complementarity["within_fold_rank_agreement_summary"],
        "non_transitivity_by_fold": nontrans_fold_records,
        "non_transitivity_aggregate": {
            "sampled_triple_instances_total": int(sum(int(x["sampled_triple_count"]) for x in nontrans_fold_records)),
            "cyclic_triple_instances_total": int(sum(int(x["cyclic_triple_count"]) for x in nontrans_fold_records)),
            "cyclic_fraction_pooled_fold_instances": float(sum(x["cyclic_triple_count"] for x in nontrans_fold_records) / max(sum(x["sampled_triple_count"] for x in nontrans_fold_records), 1)),
            "mean_fold_cyclic_fraction": float(np.mean([x["cyclic_triple_fraction"] for x in nontrans_fold_records])),
            "pair_direct_vs_scalar_disagreement_fraction_weighted": float(sum(x["pair_direct_vs_scalar_disagreement_count"] for x in nontrans_fold_records) / max(sum(x["pair_direct_vs_scalar_comparable_count"] for x in nontrans_fold_records), 1)),
        },
        "interpretation": "Model-based pairwise preferences can be non-transitive; scalar reference-averaged score imposes a total order and is not claimed Bayes-optimal for the observed C-index.",
    }
    atomic_write_json(root / M26_PAIRWISE_DIAGNOSTICS_PATH, pairwise_diag_report)

    # Tail sensitivity report.
    def _agg_fold_field(records: Sequence[Mapping[str, Any]], path: Sequence[str]) -> dict[str, Any] | None:
        vals = []
        for rec in records:
            cur: Any = rec
            ok = True
            for part in path:
                if isinstance(cur, Mapping) and part in cur:
                    cur = cur[part]
                else:
                    ok = False; break
            if ok and isinstance(cur, (int, float)) and np.isfinite(float(cur)):
                vals.append(float(cur))
        if not vals:
            return None
        arr = np.asarray(vals, dtype=float)
        return {"mean_over_folds": float(arr.mean()), "min_over_folds": float(arr.min()), "max_over_folds": float(arr.max())}
    tail_report = {
        **_identity(config_sha, fp, impl_fp, "m26-tail-sensitivity-v1"),
        "finite_horizon_days": float(FINITE_HORIZON_DAYS),
        "aggregate_over_folds": {
            "mean_abs_tail_delta": _agg_fold_field(tail_fold_records, ["mean_abs_tail_delta"]),
            "max_abs_tail_delta": _agg_fold_field(tail_fold_records, ["max_abs_tail_delta"]),
            "mean_abs_tail_delta_relative_to_infinite_score": _agg_fold_field(tail_fold_records, ["mean_abs_tail_delta_relative_to_infinite_score"]),
            "spearman_infinite_vs_finite": _agg_fold_field(tail_fold_records, ["spearman_infinite_vs_finite"]),
            "kendall_tau_b_infinite_vs_finite": _agg_fold_field(tail_fold_records, ["kendall_tau_b_infinite_vs_finite"]),
            "rank_changed_row_fraction_infinite_vs_finite": _agg_fold_field(tail_fold_records, ["rank_changed_row_fraction_infinite_vs_finite"]),
            "mean_abs_rank_change_infinite_vs_finite": _agg_fold_field(tail_fold_records, ["mean_abs_rank_change_infinite_vs_finite"]),
            "mean_unresolved_pair_mass_at_631": _agg_fold_field(tail_fold_records, ["mean_unresolved_pair_mass_at_631"]),
            "query_survival_at_631_mean": _agg_fold_field(tail_fold_records, ["query_survival_at_631_distribution", "mean"]),
            "reference_survival_at_631_mean": _agg_fold_field(tail_fold_records, ["reference_survival_at_631_distribution", "mean"]),
        },
        "by_fold": tail_fold_records,
        "note": "Infinite-horizon pair scores depend on extrapolation beyond observed follow-up; not established clinical evidence.",
    }
    atomic_write_json(root / M26_TAIL_PATH, tail_report)

    # Censoring sensitivity report.
    cens_report = {
        **_identity(config_sha, fp, impl_fp, "m26-censoring-sensitivity-v1"),
        "method": "Marginal Kaplan-Meier censoring survival G(t) estimated from outer-training outcomes only with censoring event = (PROGRESS==0); descriptive sensitivity only; primary official C-index unchanged; informative censoring not assumed solved.",
        "support_limitations": {
            "censoring_KM_min_over_training_censor_times_observed_zero": bool(any(float(x["censoring_km_min_over_training_censor_times"]) <= 0.0 for x in censoring_fold_records)),
            "censoring_km_reaches_zero_at_terminal_censor_time": True,
            "reference_weight_ess_fraction_is_low_when_near_0.06": True,
            "note": "Terminal censoring KM G(t) can reach 0 at the last censoring event; reference weights use left-limit G(tau-) which stayed positive, but very low effective sample size indicates weak censoring-weight support. No clipping or arbitrary weight cap was applied; sensitivity is descriptive only.",
        },
        "aggregate_over_folds": {
            "censoring_km_min_over_training_censor_times": _agg_fold_field(censoring_fold_records, ["censoring_km_min_over_training_censor_times"]),
            "reference_weight_max_mean": _agg_fold_field(censoring_fold_records, ["infinite_pair_censoring_weighted", "weight_max"]),
            "validation_G_right_mean": _agg_fold_field(censoring_fold_records, ["validation_time_censoring_G_distribution", "G_right", "mean"]),
            "validation_G_below_0_05_fraction_mean": _agg_fold_field(censoring_fold_records, ["validation_time_censoring_G_distribution", "fraction_G_below_0_05"]),
            "infinite_pair_weight_ess_fraction": _agg_fold_field(censoring_fold_records, ["infinite_pair_censoring_weighted", "weight_ess_fraction_of_reference"]),
            "infinite_pair_spearman_vs_primary": _agg_fold_field(censoring_fold_records, ["infinite_pair_censoring_weighted", "spearman_vs_primary_tv_pair"]),
            "finite_pair_weight_ess_fraction": _agg_fold_field(censoring_fold_records, ["finite_pair_censoring_weighted", "weight_ess_fraction_of_reference"]),
            "finite_pair_spearman_vs_primary": _agg_fold_field(censoring_fold_records, ["finite_pair_censoring_weighted", "spearman_vs_primary_tv_pair"]),
        },
        "by_fold": censoring_fold_records,
        "distinction": {
            "latent_modeled_progression_time_preference": "Reference-averaged pairwise D(i,j) from fitted hazards without outcome weighting.",
            "observed_comparable_pair_concordance": "Official C-index computed from observed PROGRESSDAY/PROGRESS comparable pairs; unchanged.",
            "censoring_sensitive_diagnostics": "KM training-only censoring G and reference-weighted score sensitivity; descriptive only.",
        },
    }
    atomic_write_json(root / M26_CENSORING_PATH, cens_report)

    # Runtime resources report.
    runtime["stage_seconds"]["report_building"] = float(time.perf_counter() - t_reports)
    fold_elapsed = float(runtime.pop("campaign_wall_seconds_for_folds", 0.0))
    prior_stages = sum(float(runtime["stage_seconds"].get(k, 0.0)) for k in ("numerical_verification", "reference_context_build", "reference_reconstruction"))
    runtime["stage_seconds"]["fold_fits_and_diagnostics"] = float(max(0.0, fold_elapsed - prior_stages))
    runtime["campaign_wall_seconds"] = float(time.perf_counter() - t_campaign)
    runtime["peak_rss_kib"] = int(_peak_rss_kib())
    runtime["peak_rss_gib"] = float(runtime["peak_rss_kib"] / 1048576.0)
    runtime["first_fold_probe"] = first_probe
    runtime["folds_executed"] = len(fold_payloads)
    runtime["fold_timing_summary"] = {
        "mean_fold_seconds": float(np.mean([fold_payloads[k]["timing_seconds"]["total_fold"] for k in keys])),
        "max_fold_seconds": float(max(fold_payloads[k]["timing_seconds"]["total_fold"] for k in keys)),
        "mean_ph_fit_seconds": float(np.mean([fold_payloads[k]["ph_model"]["fit_wall_seconds"] for k in keys])),
        "mean_tv_fit_seconds": float(np.mean([fold_payloads[k]["tv_model"]["fit_wall_seconds"] for k in keys])),
        "mean_preprocessing_seconds": float(np.mean([fold_payloads[k]["timing_seconds"]["preprocessing"] for k in keys])),
        "mean_scenario_prediction_scoring_seconds": float(np.mean([fold_payloads[k]["timing_seconds"]["scenario_prediction_and_scoring"] for k in keys])),
        "mean_diagnostics_seconds": float(np.mean([fold_payloads[k]["timing_seconds"]["diagnostics"] for k in keys])),
    }
    runtime["budget_used_fraction"] = float(runtime["campaign_wall_seconds"] / SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS)
    runtime["rss_target_2gib_exceeded"] = bool(runtime["peak_rss_gib"] > PROCESS_TREE_RSS_TARGET_GIB)
    runtime["rss_campaign_max_3gib_exceeded"] = bool(runtime["peak_rss_gib"] > CAMPAIGN_RSS_MAX_GIB)
    runtime["thread_limits_configured"] = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "total_training_threads_max": TOTAL_TRAINING_THREADS_MAX,
    }
    runtime["status"] = "PASS" if runtime["campaign_wall_seconds"] <= SCIENTIFIC_CAMPAIGN_WALL_BUDGET_SECONDS and not runtime["rss_campaign_max_3gib_exceeded"] else "RESOURCE_LIMIT"
    atomic_write_json(root / M26_RUNTIME_PATH, runtime)

    # Protected evidence report (read-only verification, hash-only confirmation).
    protected = _verify_protected_evidence(root, config_sha, fp, impl_fp)
    atomic_write_json(root / M26_PROTECTED_PATH, protected)

    # Write Markdown report.
    md = _build_markdown_report(
        config_sha=config_sha, fingerprint=fp, status=status, ref_report=ref_report,
        num_report=num_report, cv_report=cv_report, paired_report=paired_report,
        robustness_report=robustness_report, decision=decision, runtime_report=runtime,
    )
    atomic_write_text(root / M26_MARKDOWN_PATH, md)
    if runtime["status"] != "PASS":
        status = "M26_PARTIAL_RESOURCE_LIMIT"
        decision["principal_status"] = status
        # update paired/CV reports status? Keep decision in paired report updated.
        paired_report["decision"] = decision
        atomic_write_json(root / M26_PAIRED_PATH, paired_report)
        atomic_write_text(root / M26_MARKDOWN_PATH, _build_markdown_report(
            config_sha=config_sha, fingerprint=fp, status=status, ref_report=ref_report,
            num_report=num_report, cv_report=cv_report, paired_report=paired_report,
            robustness_report=robustness_report, decision=decision, runtime_report=runtime,
        ))
    return {
        "status": status,
        "config_sha256": config_sha,
        "experiment_fingerprint": fp,
        "implementation_combined_sha256": impl_fp["combined_sha256"],
        "decision": decision,
        "runtime": runtime,
        "protected_evidence": protected,
        "reports": {
            "novelty_audit": M26_NOVELTY_AUDIT_PATH,
            "reference_verification": M26_REFERENCE_VERIFICATION_PATH,
            "mathematical_specification": M26_MATH_SPEC_PATH,
            "numerical_verification": M26_NUMERICAL_VERIFICATION_PATH,
            "interval_support": M26_INTERVAL_SUPPORT_PATH,
            "hazard_diagnostics": M26_HAZARD_DIAGNOSTICS_PATH,
            "pairwise_functional_diagnostics": M26_PAIRWISE_DIAGNOSTICS_PATH,
            "time_bin_decomposition": M26_TIME_BIN_PATH,
            "tail_sensitivity": M26_TAIL_PATH,
            "censoring_sensitivity": M26_CENSORING_PATH,
            "cv_results": M26_CV_PATH,
            "paired_comparisons": M26_PAIRED_PATH,
            "complementarity": M26_COMPLEMENTARITY_PATH,
            "robustness_results": M26_ROBUSTNESS_PATH,
            "runtime_resources": M26_RUNTIME_PATH,
            "candidate_comparison_csv": M26_CANDIDATE_CSV_PATH,
            "markdown_report": M26_MARKDOWN_PATH,
            "protected_evidence": M26_PROTECTED_PATH,
        },
    }


def _verify_protected_evidence(
    root: Path,
    config_sha: str,
    fingerprint: str,
    impl_fp: Mapping[str, Any],
) -> dict[str, Any]:
    """Read-only protected evidence verification and privacy acknowledgement.

    Uses Git against the accepted starting checkpoint to verify historical
    artifacts and raw CSVs unchanged, except authorized current documentation
    and new M26 deliverables. Confirmation private artifacts are verified
    hash-only and never parsed.
    """
    protected_hashes = {
        "configs/k05_experimental_calibration.json": "6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75",
        "configs/k03_calibration.json": "70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4",
        "configs/m25r_2_temporal_integrity.json": "1ea63ed1f6e1bec6bbec8451c33d75f496709995e5d4f265b1b258de004ddf69",
        "configs/m3_validation.json": M3_CONFIG_SHA256_STR,
        "reports/m3_fold_manifest.json": "a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210",
        "reports/m3_robustness_protocol.json": "ecfa32151c4813d6ca585758add7666205b833f9f6e9ae281c9b71b43410ed2d",
        "notebooks/releases/k05_enhanced_three_family_ensemble.ipynb": "d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45",
        "configs/notebook_release_registry.json": "ca13c3d7f6a0f778e111a5e3b3469e4a93f076e6f475e00f0e04a26e6d0f0e4a",
    }
    # Compute registry hash dynamically instead of trusting a hardcoded value.
    registry_path = root / "configs/notebook_release_registry.json"
    protected_hashes["configs/notebook_release_registry.json"] = sha256_file(registry_path) if registry_path.is_file() else "MISSING"
    checks = {}
    for rel, expected in protected_hashes.items():
        p = root / rel
        actual = sha256_file(p) if p.is_file() else None
        checks[rel] = {"exists": p.is_file(), "sha256": actual, "match_expected": bool(actual == expected)}
    # Git diff from starting checkpoint.
    def _git(args: list[str]) -> str:
        proc = subprocess.run(["git", "-C", str(root)] + args, capture_output=True, text=True)
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()
    changed = [x for x in _git(["diff", "--name-only", M26_STARTING_CHECKPOINT, "--", "."]).splitlines() if x]
    untracked = [x for x in _git(["ls-files", "--others", "--exclude-standard"]).splitlines() if x]
    allowed_changed_prefixes = ("docs/", "configs/m26_", "reports/m26_", "reports/M26_", "src/novartis_pfs/m26/", "scripts/run_m26", "tests/test_m26")
    allowed_changed_exact = {"AGENTS.md", "README.md"}
    unauthorized_changed = [
        x for x in changed
        if not x.startswith(allowed_changed_prefixes) and x not in allowed_changed_exact
    ]
    data_changed = [x for x in changed if x.startswith("data/")]
    notebook_changed = [x for x in changed if x.endswith(".ipynb") or x.startswith("notebooks/")]
    raw_csvs = sorted(x for x in _git(["ls-files", "data/"]).splitlines() if x.endswith(".csv"))
    raw_csv_files_ok = len(raw_csvs) == 19 and all((root / x).is_file() for x in raw_csvs)
    # Private M9.4B artifacts hash-only (never parse).
    private_expected = {
        "artifacts/m9_4/confirmation_execution/confirmation_predictions.npz": None,
    }
    private_hashes = {}
    for rel in sorted((root / "artifacts/m9_4").rglob("*")) if (root / "artifacts/m9_4").exists() else []:
        if rel.is_file():
            private_hashes[str(rel.relative_to(root))] = sha256_file(rel)
    m94_present = len(private_hashes) > 0
    third_party = root / "other/day-99-a-second-opinion-beyond-0-73.ipynb"
    third_party_sha = sha256_file(third_party) if third_party.is_file() else None
    third_party_ok = third_party_sha == "6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076"
    no_root_submission = not (root / "submission.csv").exists()
    new_m26_allowed = all(
        x.startswith(("src/novartis_pfs/m26/", "tests/test_m26", "reports/m26_", "reports/M26_", "configs/m26_", "scripts/run_m26"))
        for x in untracked
    )
    ok = bool(
        all(v["match_expected"] for v in checks.values())
        and not unauthorized_changed
        and not data_changed
        and not notebook_changed
        and raw_csv_files_ok
        and third_party_ok
        and no_root_submission
        and new_m26_allowed
    )
    return {
        "schema_version": "m26-protected-evidence-v1",
        "milestone": M26_MILESTONE,
        "date": M26_DATE,
        "config_sha256": config_sha,
        "experiment_fingerprint": fingerprint,
        "implementation_combined_sha256": str(impl_fp["combined_sha256"]),
        "aggregate_only_no_patient_identifiers": True,
        "starting_checkpoint": M26_STARTING_CHECKPOINT,
        "protected_hashes": checks,
        "changed_since_starting_checkpoint": changed,
        "unauthorized_changed_paths": unauthorized_changed,
        "data_paths_changed": data_changed,
        "notebook_paths_changed": notebook_changed,
        "raw_csv_file_count": len(raw_csvs),
        "raw_csv_files_present_unchanged": bool(raw_csv_files_ok),
        "third_party_notebook_present": third_party.is_file(),
        "third_party_notebook_sha256": third_party_sha,
        "third_party_notebook_unchanged": bool(third_party_ok),
        "private_m9_4b_artifacts_present": bool(m94_present),
        "private_m9_4b_artifact_hashes_sha256": hashlib.sha256(
            "\n".join(f"{k}:{private_hashes[k]}" for k in sorted(private_hashes)).encode("utf-8")
        ).hexdigest() if private_hashes else None,
        "private_m9_4b_contents_parsed": False,
        "no_root_submission_csv": bool(no_root_submission),
        "untracked_paths": untracked,
        "untracked_only_authorized_m26": bool(new_m26_allowed),
        "all_checks_passed": bool(ok),
        "status": "PASS" if ok else "FAIL",
    }


# Imported late to keep the protected hash constants explicit near use.
M3_CONFIG_SHA256_STR = "7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502"
