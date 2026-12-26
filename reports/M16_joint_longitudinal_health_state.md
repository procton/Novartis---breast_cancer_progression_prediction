# M16 — Joint Longitudinal Health-State and Empirical Bayes Survival Modeling

## Status

**COMPLETE LOCALLY — NEGATIVE MEASUREMENT RECONSTRUCTION GATE**

- Stop condition: `M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION`
- Stage D / Stage E1 / Stage E2: **NOT ACTIVATED** (explicitly recorded; no survival model was fitted or evaluated)
- Starting checkpoint: `52a93d873d431906fd984bf7f8c963898be373c7`
- Config: `configs/m16_joint_longitudinal_modeling.json` SHA-256 `f6ff1fb6e4e6b71fafa0153913d4e31824ad95143947263909c7799010760a50`
- Scope: CPU-only, frozen 974-patient development partition only; confirmation partition not accessed; no hidden-test access, external acquisition, GPU, notebook generation, submission, full-data refit or automatic promotion.
- K03 and K04.1a remain unchanged accepted reference deployment solutions; M15 negative screening accepted and global/conditional stacking research closed.

## Stage A — Longitudinal support audit (outcome-independent)

- Development patients: 974
- Primary channels: `ECOG, SCORE1, SCORE2, SCORE3, SCORE4, SCORE5` from Day -28 through Day 99 inclusive; actual observation days preserved; no moved/fabricated/extrapolated records.
- ECOG: 3671 canonical patient-day observations across 891 patients; 784 patients with >=2 distinct days; baseline (<=Day 0) 855 patients, follow-up (>0) 796 patients.
- QS1: 3421 canonical patient-day observations across 763 patients; 381 patients with >=2 distinct days; baseline (<=Day 0) 457 patients, follow-up (>0) 585 patients.
- QS2: 2282 canonical patient-day observations across 761 patients; 379 patients with >=2 distinct days; baseline (<=Day 0) 460 patients, follow-up (>0) 586 patients.
- Conflict policy: 1 conflicting ECOG patient-day group(s) excluded; QoL same-day median groups applied: 0; records outside -28..99 excluded: {'ECOG': 0, 'SCORE1': 0, 'SCORE2': 0, 'SCORE3': 0, 'SCORE4': 1, 'SCORE5': 1}.
- Orientation is a fixed modeling convention (higher oriented value = poorer functional health / greater symptom burden), not clinical equivalence or causality.
- No survival outcomes were used in the audit.

## Stage B — Locked hierarchical longitudinal models

- B1 independent empirical Bayes: per-channel random intercept/slope using actual times `t = day / 99`, training-only standardization and EM; equal-weight six-channel aggregation; missing channels use population expectation.
- B2 joint empirical Bayes: shared two-dimensional latent random effects `(b_i0,b_i1)` across six standardized channels with fixed unit loadings and channel-specific residual noise; deterministic regularized EM with covariance shrinkage/floor.
- Downstream independent bases avoiding exact linear combinations: independent `['indep_day0_level', 'indep_change_through_day99']`; joint `['joint_day0_level', 'joint_change_through_day99']`.
- Posterior uncertainty is diagnostic only; observation counts, visit frequency, missingness flags and day summaries are never primary predictors; patient identifiers/technical proxies are never predictors.
- Model specification locked before any survival evaluation.

## Mandatory numerical verification

- All synthetic numerical/integrity checks passed: **True**
- Verified training-only population estimation, target independence, actual-day semantics, synthetic random-effect recovery, covariance positive definiteness, bounded EM convergence, row-order invariance, batch-composition invariance, sparse/empty-history determinism, Day-99 window rejection and patient-ID-label invariance.
- Synthetic joint posterior recovery: b0 correlation 0.973, b1 correlation 0.639; both RMSE improved over zero prior.

## Stage C — Outcome-independent measurement reconstruction gate

Gate: **FAILED** (`STAGE_C_GATE_FAILED_STOP_NO_SURVIVAL_EXPERIMENTS`). The joint empirical Bayes representation did not improve held-out measurement reconstruction over the best fixed simple comparator and materially degraded ECOG reconstruction. No survival-model experiments were launched.

- Eligible held-out forecasts across five frozen repeat-2027 outer folds: **2670** across 850 validation patient-fold rows; support by channel: `{'ECOG': 784, 'SCORE1': 369, 'SCORE2': 381, 'SCORE3': 381, 'SCORE4': 379, 'SCORE5': 376}`.
- Held-out rule: for each validation patient-channel with >=2 distinct valid days, withhold latest distinct-day measurement; forecast strictly earlier observations only; all observations at held-out day or later across all channels excluded from posterior inference.

| Model | Patient-balanced standardized RMSE | Patient-balanced standardized MAE | ECOG standardized RMSE | ECOG ordinal RMSE |
|---|---:|---:|---:|---:|
| `population_trend` | 1.032170 | 0.870794 | 1.022749 | 0.811273 |
| `last_available_earlier_measurement` | 0.746138 | 0.375765 | 0.593029 | 0.392857 |
| `independent_eb` | 0.685344 | 0.412000 | 0.577785 | 0.408769 |
| `joint_eb` | 0.774079 | 0.540191 | 0.670179 | 0.480487 |

- Best fixed simple comparator (pooled): `last_available_earlier_measurement`; joint relative improvement: **-3.7447%** (required >= +2.0%).
- Joint relative improvement versus independent empirical Bayes: **-12.9475%**.
- Folds where joint beat best simple comparator: **2/5** (required >= 3).
- ECOG guardrails: standardized RMSE relative degradation **13.0095%** (limit <= 2.0%); ordinal RMSE relative degradation **22.3057%** (limit <= 5.0%).

| Fold | Eligible forecasts | Best simple | Joint rel. improvement vs best simple |
|---:|---:|---|---:|
| 0 | 545 | `last_available_earlier_measurement` | 0.7823% |
| 1 | 546 | `last_available_earlier_measurement` | -3.5498% |
| 2 | 545 | `last_available_earlier_measurement` | -9.4002% |
| 3 | 538 | `last_available_earlier_measurement` | 1.7108% |
| 4 | 496 | `last_available_earlier_measurement` | -7.3450% |

Gate checks:

- `minimum_eligible_forecasts_met`: **True**
- `ecog_forecast_support_met`: **True**
- `qol_forecast_support_met`: **True**
- `joint_improvement_threshold_met`: **False**
- `joint_improves_required_folds_met`: **False**
- `ecog_standardized_rmse_guardrail_met`: **False**
- `ecog_ordinal_rmse_guardrail_met`: **False**
- `isolation_checks_met`: **True**
- `numerical_and_convergence_checks_met`: **True**
- `all_forecast_predictions_finite`: **True**

## Conditional stages D and E — explicitly NOT ACTIVATED

- `reports/m16_stage_e1_screening.json`: NOT_ACTIVATED (no survival screening)
- `reports/m16_cv_results.json`: NOT_ACTIVATED
- `reports/m16_paired_comparisons.json`: NOT_ACTIVATED
- `reports/m16_robustness_results.json`: NOT_ACTIVATED
- `reports/m16_latent_feature_stability.json`: NOT_ACTIVATED
- No candidate survival model was trained; no trial performance or combined-score claim is possible or made.

## Runtime and resources

- CPU-only; peak RSS 163372 KiB (0.156 GiB; target < 2 GiB, hard ceiling 10 GiB).
- Total campaign wall 50.14 s; Stage C fresh folds 39.03 s; first-fold runtime recorded: 7.24 s.
- Runtime: Python 3.13.7, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost 3.5.0; no new dependencies; Kaggle Install dependencies remain empty.

## Evidence and limitations

- Aggregate reports contain no patient identifiers; private per-fold forecast details and fitted diagnostics remain in ignored `artifacts/m16/` under checksum-verified checkpoints.
- This gate tests measurement-model usefulness, not prognostic effectiveness; because the gate failed, survival prognostic benefit is untested under this milestone and no survival experiment is authorized from this result.
- QoL measurements are sparse/irregular and ECOG is ordinal; continuous treatment of ECOG is an explicit modeling approximation, and ECOG ordinal reconstruction error was evaluated with clipping/rounding to valid grades 0-4.
- Orientation is a modeling convention only; no clinical equivalence or causal claim is made.
- Protected historical evidence was verified unchanged before execution; confirmation partition remained untouched.

## Recommended next action

Stop after M16 negative measurement reconstruction gate and await Architect review and Owner authorization. Do not launch Stage D survival experiments, expand the model panel, reopen historical branches or generate/submit a notebook on this result.
