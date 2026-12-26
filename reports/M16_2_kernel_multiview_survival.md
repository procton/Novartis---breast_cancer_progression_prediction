# M16.2 — Nonlinear Kernel Survival Learning and Multi-View Inference

## Status

**NEGATIVE_SCREENING_RESULT**

- Stop condition: `M16_2_NEGATIVE_SCREENING_RESULT`
- Starting checkpoint: `a1af8ebd5e17903ec195cf71aa3292eaba823b9d`
- Config: `configs/m16_2_kernel_multiview_survival.json` SHA-256 `7a199bfed0e6256fbe4dc1ed2a59b422567230017b96be79e76263540a8a03df`
- Scope: CPU-only, frozen 974-patient development partition only; no confirmation/hidden-test access, external acquisition, GPU, new dependencies, notebook generation/execution, submission, full-data refit, parameter/weight/kernel/feature search, panel expansion or automatic promotion.
- M16.1 negative survival screening accepted; joint and independent empirical Bayes branches remain closed; M17A external asset qualification deferred; K03/K04.1a remain immutable reference deployment solutions.
- Public notebook methodology was reviewed from the superseded prompt's method specifications; the third-party notebook was unavailable locally and was never executed. Its reported leaderboard score was contextual only and never drove selection or weights.

## Stage A — Novelty, provenance and reference reconstruction

- Public notebook: `day-99-a-second-opinion-beyond-0-73.ipynb` reported SHA-256 `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076`; not executed.
- Five genuinely distinct hypotheses evaluated: nonlinear polynomial kernel Cox/ranking, training-only rank-Gaussian preprocessing, degree-balanced pairwise ranking and opponent-weighted Cox, deterministic five-view K03 inference, and Nelson-Aalen martingale-residual XGBoost.
- Rejected leaderboard-dependent and unsafe mechanisms explicitly recorded: no public leaderboard probing/oracle/weight optimization, no pseudo-labeling, no test fitting, no masked-code identity inference.
- Accepted K03 reference reconstructed exactly from 45 checksum-verified M7 component checkpoints and 15 accepted schedule caches:
  - full 15-fold clean `0.649927529242` (expected 0.649927529242), repeat-2027 `0.656512461210` (expected 0.656512461210), worst frozen `S05d_longitudinal_absent` `0.642222758886`, mean frozen `0.647185483631`, worst schedule `SCHED_EARLY_FOLLOWUP_RETAINED` `0.645894920163`, mean schedule `0.648129485001`.

## Mandatory numerical, gradient, isolation and multi-view verification

- All checks passed: **True** (synthetic only, runtime 0.032 s).
  - `kernel_symmetry_psd_centering_determinism`: **True**
  - `objectives_pair_semantics_and_weight_parity`: **True**
  - `linear_kernel_equivalence_explicit_feature_space`: **True**
  - `nelson_aalen_martingale_targets`: **True**
  - `risk_direction_synthetic_fixtures`: **True**
  - `training_only_preprocessing_and_normalization`: **True**
  - `multiview_identity_fingerprint_no_retraining`: **True**
  - `validation_stress_no_retraining`: **True**

## Stage C1 — Exploratory screening (repeat-2027, five frozen folds)

Locked 16-row panel and exact accepted Stage C1 progression rules were copied/verified before survival evaluation: clean route Δ_K03 ≥ +0.001 with ≥4/5 nonnegative folds and robustness/schedule guardrails; robustness route worst-frozen Δ_K03 ≥ +0.005 with clean/schedule guardrails.

| Candidate | Role | Clean C-index | Δ vs K03 | Nonneg folds | Δ vs matched control | Worst robust Δ | Worst frozen Δ | Worst schedule Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `REF_K03` | reference | 0.656512 | +0.000000 | 5/5 | N/A | +0.000000 (K01_S_ECOG_BASELINE_ONLY) | +0.000000 (K01_S_ECOG_BASELINE_ONLY) | +0.000000 (SCHED_28D_CADENCE) |
| `CTRL_LINEAR_COX_STANDARD` | matched_methodological_control | 0.636238 | -0.020275 | 0/5 | N/A | -0.033996 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.033996 (S05e_prior_history_absent) | -0.020882 (SCHED_56D_CADENCE) |
| `CTRL_LINEAR_COX_GAUSSIAN` | matched_methodological_control | 0.636066 | -0.020447 | 0/5 | N/A | -0.034947 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.034947 (S05e_prior_history_absent) | -0.021552 (SCHED_56D_CADENCE) |
| `CTRL_LINEAR_RANK_STANDARD` | matched_methodological_control | 0.639191 | -0.017321 | 0/5 | N/A | -0.030778 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.030778 (S05e_prior_history_absent) | -0.019959 (SCHED_LATE_FOLLOWUP_RETAINED) |
| `CTRL_LINEAR_RANK_GAUSSIAN` | matched_methodological_control | 0.637831 | -0.018682 | 0/5 | N/A | -0.035723 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.035723 (S05e_prior_history_absent) | -0.021039 (SCHED_LATE_FOLLOWUP_RETAINED) |
| `M16_2_KERNEL_COX` | candidate | 0.634416 | -0.022097 | 0/5 | -0.001650 | -0.039627 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.039627 (S05e_prior_history_absent) | -0.022558 (SCHED_56D_CADENCE) |
| `M16_2_KERNEL_RANK` | candidate | 0.637646 | -0.018866 | 0/5 | -0.000184 | -0.037674 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.037674 (S05e_prior_history_absent) | -0.020148 (SCHED_LATE_FOLLOWUP_RETAINED) |
| `M16_2_BALANCED_RANK` | candidate | 0.638510 | -0.018003 | 0/5 | -0.000681 | -0.029954 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.029954 (S05e_prior_history_absent) | -0.019748 (SCHED_LATE_FOLLOWUP_RETAINED) |
| `M16_2_OPPONENT_COX` | candidate | 0.640169 | -0.016343 | 0/5 | +0.003932 | -0.030510 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.030510 (S05e_prior_history_absent) | -0.018705 (SCHED_56D_CADENCE) |
| `M16_2_MULTIVIEW_K03` | candidate | 0.656022 | -0.000490 | 1/5 | -0.000490 | -0.001153 (M12C_S_PRIOR_SEQUENCE_DEGRADED) | -0.000490 (S01) | -0.000313 (SCHED_COMPLETE_QOL_DROPOUT) |
| `M16_2_MARTINGALE_XGB` | candidate | 0.646226 | -0.010287 | 1/5 | N/A | -0.010615 (S03_input_ablation) | -0.010615 (S03_input_ablation) | -0.010460 (SCHED_MISSING_LATE_FOLLOWUP) |
| `M16_2_ENS_K03_KERNEL_COX` | candidate | 0.655578 | -0.000935 | 2/5 | +0.021162 | -0.006396 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.006396 (S05e_prior_history_absent) | -0.001449 (SCHED_56D_CADENCE) |
| `M16_2_ENS_K03_KERNEL_RANK` | candidate | 0.655291 | -0.001221 | 2/5 | +0.017645 | -0.004416 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.004416 (S05e_prior_history_absent) | -0.001221 (SCHED_56D_CADENCE) |
| `M16_2_ENS_K03_BALANCED_RANK` | candidate | 0.654715 | -0.001798 | 2/5 | +0.016205 | -0.003847 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.003847 (S05e_prior_history_absent) | -0.002270 (SCHED_56D_CADENCE) |
| `M16_2_ENS_K03_OPPONENT_COX` | candidate | 0.655474 | -0.001038 | 2/5 | +0.015305 | -0.003454 (M12C_S_PRIOR_MODALITIES_UNAVAILABLE) | -0.003454 (S05e_prior_history_absent) | -0.001382 (SCHED_56D_CADENCE) |
| `M16_2_ENS_K03_MARTINGALE_XGB` | candidate | 0.655662 | -0.000850 | 2/5 | +0.009436 | -0.001852 (K01_S_ECOG_FOLLOWUP_ONLY) | -0.001852 (K01_S_ECOG_FOLLOWUP_ONLY) | -0.000617 (SCHED_28D_CADENCE) |

- Reference K03 repeat-2027 clean primary: `0.656512461210` (exact accepted reference).
- Qualified promotion candidates passing either Stage C1 route: `[]`; Stage C2 activated: **False**.

## Stage C2 — Conditional repeated validation (15 frozen folds)

- **NOT ACTIVATED**: no promotion candidate passed either Stage C1 route; no 15-fold validation was launched. Matched-control and ensemble rows remain diagnostic/auxiliary only.

## Diagnostics, robustness, complementarity and uncertainty

- Kernel diagnostics report actual training kernel sizes, spectral rank, eigenvalue summaries, basis/optimization/inference timing and convergence for linear/polynomial Cox/ranking models in `reports/m16_2_kernel_diagnostics.json`.
- Pair-weight diagnostics report degree distribution, pair-weight distribution, effective sample size, patient influence concentration, event/event vs event/censor contributions and convergence in `reports/m16_2_pair_weight_diagnostics.json`.
- Multi-view diagnostics report individual view and multi-view clean C-index, prediction shifts, pairwise complementarity, unused-modality invariance and identical model fingerprints before/after inference in `reports/m16_2_multiview_diagnostics.json`.
- All 13 frozen M3 robustness, six M12C feature-block and seven schedule stresses were evaluated validation-only with clean-fitted states; all regenerated stress features use no fabricated/re-timed observations. Stage C2 stress results are either reported when activated or explicitly `NOT_ACTIVATED`.
- Pairwise complementarity vs K03 (recovered/lost equivalent pairs, disagreement-pair concordance, rank correlations) and eligible predeclared M8C clinical pseudo-domain diagnostics are in `reports/m16_2_complementarity.json`; pseudo-domains are descriptive registry proxies only.
- Paired patient-level stratified bootstrap B=2000 seed=3201 fixed-OOF common weights is in `reports/m16_2_paired_comparisons.json`; frequencies are not posterior probabilities.

## Resources and limitations

- CPU-only; peak RSS 443052 KiB (0.423 GiB; target <2 GiB, hard ceiling 10 GiB); campaign wall 217.60 s (budget 3600 s); first complete outer-fold runtime 91.80 s.
- Runtime: Python 3.13.7, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost 3.5.0; no new dependencies; Kaggle Install dependencies empty.
- Results are exploratory registry development evidence only, not independent confirmation, clinical effectiveness, trial performance or official combined-score estimates. Accumulated development-set selection uncertainty is disclosed. Repeated folds overlap; bootstrap does not include refitting/selection uncertainty.
- Martingale residual is an experimental prognostic surrogate, not a calibrated survival probability. Kernel Cox uses Breslow objective distinct from accepted Efron K03 solver. Multi-view fixed weights are predeclared and not tuned.
- Committed reports are aggregate-only without patient identifiers; patient-level predictions/checkpoints remain only in ignored `artifacts/m16_2/`.

## Recommended next action

Stop at `M16_2_NEGATIVE_SCREENING_RESULT` and await Architect review and Owner authorization. Do not automatically promote a candidate, expand the panel, start M17A, generate a notebook, refit on all 1,146 patients or submit to Kaggle.
