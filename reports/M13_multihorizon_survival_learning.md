# M13 — Nonlinear Multi-Horizon and Censoring-Aware Survival Learning

Date: 2026-12-26 | Milestone: M13 | Status: **COMPLETE locally (exploratory research)**

- Starting checkpoint: `731ba81d1a71477bfbb7bd0f112d467f59b7683f`
- Locked config: `configs/m13_multihorizon_survival.json` SHA-256 `fb65e981828d7e875e9f918e3722961a8a641d357e3cb97570822461194097d8`
- Stop condition: **`M13_NEGATIVE_SCREENING_RESULT`**
- K03 and K04.1a remain immutable reference deployment solutions. CPU-only, no GPU, no new dependencies, no external data, no hidden-test or confirmation access, no full-data refit, no notebook or submission.

## 1. Stage A — Novelty, objective verification and K03 reference

- Reviewed accepted M6 linear piecewise-exponential models, M8A neural discrete-time comparator and TabICL pseudo-RMST adaptation, M9 foundation/CatBoost/RSF/ET ensembles, M12B synthetic augmentation and M12C feature recovery.
- **Family A IPCW multi-horizon XGBoost:** per-horizon binary:logistic cumulative progression probabilities with training-only marginal KM censoring weights, right-censored-at-or-before-H patients excluded (never labeled negative), deterministic monotone projection and trapezoidal negative RMST through Day 1095. Distinct from K03 scalar AFT/Cox/ranking objectives and M8A neural discrete-time hazards.
- **Family B nonlinear piecewise-exponential XGBoost:** person-period count:poisson exposure-weighted hazards with actual exposure weights, label=event/exposure, interval index/midpoint-time covariates, exact piecewise-exponential survival and RMST integration. Distinct from M6 linear piecewise-exponential models and M8A neural discrete-time logistic hazards.
- **Family C pseudo-RMST XGBoost:** native XGBoost squared-error regression on accepted M8A/M9 training-only KM jackknife RMST730 pseudo-observations (no clipping, no censored-to-event conversion); tests the alternative target without foundation-model dependencies.
- Objective/support verification checks passed: `True`; see `reports/m13_objective_verification.json` for event/censoring horizon boundaries, ties, zero-exposure rejection, exposure accounting, IPCW weight correctness, explicit support failures, likelihood equivalence, finite hazards, monotone survival, RMST accuracy, risk direction and prediction invariance.
- K03 reference reproduced exactly: clean `0.649927529242`, repeat-2027 `0.656512461210`, worst frozen `S05d_longitudinal_absent` `0.642222758886`, mean frozen `0.647185483631`, worst/mean schedule `SCHED_EARLY_FOLLOWUP_RETAINED` `0.645894920163`/`0.648129485001` from 45 verified M7 checkpoints + 15 schedule caches.
- Horizon/target support across all 15 training partitions: all supported `True`; fail-closed policy applicable; no grid modification.

## 2. Stage B — Five repeat-2027 folds

Locked panel: `REF_K03_CLEAN`, five standalone candidates (IPCW compact/transfer, PWE compact/transfer, pseudo-RMST730 compact) and five fixed complementary ensembles `(2/3)*R_K03 + (1/3)*R_new` using each new component's real outer-training-only ECDF normalization. No weight, horizon, seed or feature search.

| Panel row | Role | Clean primary | Δ vs K03 | Nonneg folds | Worst robustness Δ | Mean robustness Δ | Worst frozen13 Δ | Worst feature-block Δ | Worst schedule Δ | Mean schedule Δ | Clean route | Robust route | Stage B pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `REF_K03_CLEAN` | reference | 0.656512461210 | +0.000000000000 | 5/5 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 | False | False | False |
| `M13_IPCW_XGB_COMPACT` | standalone_candidate | 0.646222675139 | -0.010289786071 | 1/5 | -0.011683648201 | -0.009255148272 | -0.011683648201 | -0.010289786071 | -0.010414371592 | -0.009539509309 | False | False | False |
| `M13_IPCW_XGB_TRANSFER` | standalone_candidate | 0.640063734031 | -0.016448727179 | 2/5 | -0.037049024800 | -0.018281065111 | -0.037049024800 | -0.037049024800 | -0.018299234719 | -0.015116246043 | False | False | False |
| `M13_PWE_XGB_COMPACT` | standalone_candidate | 0.648894444194 | -0.007618017016 | 2/5 | -0.008797524287 | -0.006259840391 | -0.008797524287 | -0.007618017016 | -0.007604564383 | -0.007040747654 | False | False | False |
| `M13_PWE_XGB_TRANSFER` | standalone_candidate | 0.628078497333 | -0.028433963877 | 0/5 | -0.053315597783 | -0.029303916261 | -0.053315597783 | -0.053315597783 | -0.027504116810 | -0.025606359248 | False | False | False |
| `M13_PSEUDO_RMST730_XGB_COMPACT` | standalone_candidate | 0.647820556999 | -0.008691904211 | 0/5 | -0.009020119866 | -0.006747133968 | -0.009020119866 | -0.008691904211 | -0.008018095771 | -0.007113131277 | False | False | False |
| `M13_ENS_K03_IPCW_XGB_COMPACT` | complementary_ensemble | 0.654716827085 | -0.001795634125 | 2/5 | -0.002354061661 | -0.001299525917 | -0.002354061661 | -0.001795634125 | -0.001620849359 | -0.001130710828 | False | False | False |
| `M13_ENS_K03_IPCW_XGB_TRANSFER` | complementary_ensemble | 0.656994705964 | +0.000482244754 | 2/5 | -0.005045787946 | -0.000349458016 | -0.005045787946 | -0.005045787946 | -0.001379266737 | +0.000796378686 | False | False | False |
| `M13_ENS_K03_PWE_XGB_COMPACT` | complementary_ensemble | 0.656111142717 | -0.000401318493 | 3/5 | -0.001401391727 | +0.000103260735 | -0.001401391727 | -0.000655872448 | -0.000719585181 | -0.000041549795 | False | False | False |
| `M13_ENS_K03_PWE_XGB_TRANSFER` | complementary_ensemble | 0.653803445622 | -0.002709015588 | 2/5 | -0.008581671378 | -0.003364618460 | -0.008581671378 | -0.008581671378 | -0.002439302225 | -0.001750443817 | False | False | False |
| `M13_ENS_K03_PSEUDO_RMST730_XGB_COMPACT` | complementary_ensemble | 0.655824312880 | -0.000688148330 | 2/5 | -0.001106343692 | +0.000566185014 | -0.001106343692 | -0.000688148330 | +0.000204215579 | +0.001030500838 | False | False | False |

- Stage B conclusion: No non-reference panel row passed either predeclared Stage B route; campaign closed after Stage B with negative evidence and Stage C explicitly not activated.
- Stage C activated: **False** (qualified panel rows: none).
- Stress panel: 13 frozen robustness + 7 schedule + 6 feature-block dropout stresses (19 robustness total); outcomes unchanged; clean-fitted states reused for all stressed validation.
- Paired patient-level stratified bootstrap B=2000 seed=3201 fixed-OOF common weights reported in `reports/m13_stage_b_screening.json`; frequencies are not posterior probabilities.

## 3. Stage C — Full repeated validation status

- **Stage C was NOT activated** because no non-reference panel row passed Stage B route with all hard diagnostics; campaign closed after Stage B per locked rule.
- `m13_cv_results.json` and `m13_robustness_results.json` explicitly record `stage_c_activated: false`; no Stage C full-CV results are fabricated.

## 4. Robustness, survival-curve diagnostics and complementarity

- All 13 frozen robustness, 7 schedule and 6 feature-block dropout stresses are reported in `reports/m13_robustness_results.json`; feature-block prior stresses affect TRANSFER prior-history and are no-ops for COMPACT; toxicity/MH/CM stresses are representation no-ops.
- Horizon-specific validation IPCW-weighted discrimination, censoring weight/ESS distributions, survival curve crossing frequency, risk separation between comparable pairs, recovered/lost K03 disagreement pairs and within-fold rank correlation are in `reports/m13_survival_curve_diagnostics.json` and `reports/m13_complementarity.json`.
- Horizon/curve diagnostics are descriptive only and use validation censoring distribution with documented handling; official registry C-index remains sole primary metric and no diagnostic drove selection.

## 5. Domain specialization assessment

- M13 does not implement deployment routing. If a genuinely improved nonlinear/horizon candidate were later validated, it could motivate evaluating a future registry-specific architecture while retaining K03 unchanged for interventional-trial patients; this remains a prospective hypothesis only.
- STUDYTYPE remains routing metadata only and is never a model predictor; no deployment routing, no public leaderboard subscore inference and no trial-performance claim are made. This is not an independent confirmation or deployment authorization.

## 6. Runtime, resources and limitations

- CPU-only fresh campaign GNU wall `0:01:12.15` (program wall `72.15 s`; preparation `41.91 s`; Stage B `28.75 s`; Stage C `0.00 s`); peak RSS `382160 KiB` (`0.364 GiB`); first complete outer-fold probe `4.94 s` / `336516 KiB`; initial wall-time budget 2700 s; target 2 GiB exceeded `False`; hard 10 GiB exceeded `False`.
- Versions: python=3.13.7, numpy=2.5.5, pandas=2.3.3, scipy=1.18.1, xgboost=3.5.0; no new dependencies; Kaggle Install dependencies empty.
- Limitations: exploratory development-partition evidence only; dependent repeated folds and accumulated prior model-selection; marginal IPCW assumes non-informative censoring; PWE piecewise-constant hazard and pseudo-RMST KM assumptions; horizon/curve diagnostics descriptive; no clinical-trial or combined-score validation; no promotion.

## 7. Decision and deliverables

**Stop condition:** `M13_NEGATIVE_SCREENING_RESULT`
- Retain K03/K04.1a immutable; no automatic promotion, notebook generation, full-data refit, confirmation rescoring or further milestone advancement.
- Deliverables: `configs/m13_multihorizon_survival.json`, `reports/m13_novelty_audit.json`, `reports/m13_objective_verification.json`, `reports/m13_horizon_support.json`, `reports/m13_stage_b_screening.json`, `reports/m13_cv_results.json`, `reports/m13_robustness_results.json`, `reports/m13_survival_curve_diagnostics.json`, `reports/m13_complementarity.json`, `reports/m13_candidate_comparison.csv`, `reports/m13_runtime_resources.json`, `reports/M13_multihorizon_survival_learning.md`.
