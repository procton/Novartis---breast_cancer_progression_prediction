# M31A — Architecture A — Faithful Safe Reconstruction of the Public LB 0.74 Architecture

**Design-only specification; not trained, not executed, not promoted. No expected leaderboard score is claimed.**

## Scientific hypothesis
The public LB 0.74 gain is driven substantially by its broad public feature engineering and heterogeneous multi-family survival/ranking ensemble rather than solely by leaderboard weights; preserving those safe structural elements while removing prohibited/unsupported behavior should improve legitimate generalization over K06.

## Exact feature blocks
- F1 compact clinical baseline + ECOG (30 raw; treatment-neutral and treatment-aware views available as separate predeclared inputs if governance permits)
- F2 accepted P3 transfer representation (146 raw; direct/derived therapy kept out of neutral view, treatment-aware view optional)
- F3 public-safe landmark + physiology reconstruction from M30 (48 raw; excludes public linked pd and masked identity composites)
- Documented public trajectory/value features using fixed Day<=99 windows (no visit-frequency/count/missingness proxies in primary; optional stress-guarded diagnostic block)
- Documented toxicity totals/burden only (4 totals + accepted 8 burden features; no sparse masked slot logs or within-batch toxicity percentiles)
- Small fixed set of clinically documented interactions (age/menopause, pulse pressure/age, ECOG/weight/QoL, high grade/prior history) restricted to P3-safe fields

## Exact model families
- XGBoost survival:aft (tree family)
- XGBoost survival:cox (boosting family)
- Ridge Cox (linear family)
- ExtraTrees martingale regression (bagged nonlinear family)
- HistGradientBoostingRegressor on RMST pseudo-observations
- SVR RBF on RMST pseudo-observations
- Projected pairwise Ridge ranker

## Target definitions
- Right-censored AFT time since Day 99 (lower/upper bounds; no event recoding)
- Cox partial likelihood risk
- Pairwise comparable-pairs ranking objective
- Kaplan-Meier jackknife RMST pseudo-observations at 365/730/1095 days (landmark-relative, unclipped)
- Martingale residual regression / horizon classifiers (only as fixed small tree diversity blocks)

## Preprocessing
Fresh fold-local training-only preprocessing: median imputation where appropriate, explicit categorical missing level, constant/duplicate/linear filters, training support floors, standardization; RMST block reproduces public 15% nonmissing/nunique>1/1-99% clip/median/std contract with finite guard; no validation/test fitting.

## Censoring treatment
Preserve right-censoring in every objective: Cox risk sets, pairwise admissible pairs (event/event ties excluded; equal-time event/censor comparable), AFT censored intervals, KM pseudo-observations with marginal non-informative censoring assumption; never treat censored as event; report limitation.

## Normalization
Training-reference midrank/continuous/probit ECDF per component fitted only on outer-training predictions; no within-test-batch pre-ensemble ranks; any final within-study strictly monotone presentation rank is fixed and applied after ensembling.

## Aggregation
Predeclared fixed equal-weight aggregation within each target family and across 7-9 heterogeneous components; no leaderboard-derived, negative or fitted outer-validation weights; fixed weights locked before evaluation.

## Study behavior
Unified inductive inference pipeline for both studies (safe reconstruction deliberately removes public study-specific weights/solver); study membership never a predictor; optional evaluation of stress proxies only.

## Matched controls
- REF_K06 (current primary comparator)
- REF_K05_P3 (secondary comparator)
- Equal-weight ensemble of the same new components without the public-style multi-stage structure
- Ablation removing public-safe physiology/landmark block

- **Expected prediction diversity:** High: four target types and 5-7 model families with continuous reference normalization; expected lower correlation with K06 than M30 RMST-only addition.
- **Historical novelty:** Components individually tested (K02/K03/K05/K06/M13/M16.2/M27B/M29/M30) but complete safe public-like multi-family architecture never tested; M30 only tested RMST12 component.
- **Implementation complexity:** High: 7-9 component models, multiple feature spaces, public-safe feature engineering, stress scenarios, continuous normalization and independent oracle; substantial clean-room implementation.
- **Required dependencies:** Existing CPU-approved stack only (NumPy/SciPy/pandas/XGBoost/scikit-learn in unchanged m8a worker or approved environment; no CatBoost/TabPFN/torch/runtime installs). CatBoost and foundation-model branches cannot be faithfully reproduced.
- **CPU runtime estimate:** ~1200-2400 CPU seconds for 15 folds x clean+45 states x 7-9 components with 4 threads; checkpointing/resume necessary; exact measurement in first fold before rest.
- **Memory estimate:** Peak main process ~0.8-1.6 GiB; pairwise kernel/pair designs may need chunking; target <2 GiB and hard ceiling 10 GiB.
- **Compliance concerns:** No external models/leaderboard/batch ranks; P3 temporal guard; risk if any treatment-aware/acquisition-proxy/text features are included or if mimicking public identity composites; must remove test-row students and masked identity inferences entirely; requires review of any treatment-aware block.

## Validation design
Frozen 974/15 folds/45 states, predeclared component panel, corrected fail-closed dispatch (M29.1/M30.1), independent oracle, paired bootstrap B=2000 seed=3201, transfer proxy, pseudo-domains, complementarity, calibration/reliability checks; strict no-public-feedback tuning.

## Falsification criteria
Reject if clean delta vs REF_K06 < +0.002 or positive repeats <2 or nonnegative folds <9; if transfer-proxy mean delta <0 or worst frozen delta <-0.003 or mean schedule delta <-0.002; if adding components fails matched equal-weight/new-component incremental controls; if public-safe feature reconstruction adds no diversity (pair disagreement <2% / Spearman >0.995) or worsens stress; if implementation cannot maintain batch invariance/determinism.

## Specific reasons it could outperform K06
Broader documented feature engineering (public-safe physiology, landmark/QoL/prior/toxicity totals) and four-model-family target diversity may capture information K06's three families miss; continuous reference normalization could recover ranking resolution lost by step ECDF; equal-weight multi-target aggregation could reduce variance.

## Specific reasons it could fail
Most public components familiar from negative historical tests; public gains may depend on forbidden public-board weights, transductive ranks, CatBoost/TabPFN/SurvivalPFN or study-specific tuning; implementing many weak components may not beat strongly selected K06; runtime/complexity high; feature engineering may still miss public identity-derived features.

## Rubric assessment (predeclared weights and scores)

| Criterion | Weight | Score 1-5 | Rationale |
|---|---:|---:|---|
| `legitimate_predictive_evidence` | 0.25 | 3 | Public LB 0.74 exists but is public-board-fitted/unverified; safe reconstruction strips weights and depends on unavailable external models; most components have weak/negative isolated local evidence. |
| `plausible_domain_portability` | 0.20 | 3 | Public-safe P3 features improve portability but removing study-specific adaptation and using broad public features leaves mixed portability. |
| `complementarity_novelty_vs_k06` | 0.15 | 5 | High architecture-level divergence: 7 families, public-safe physiology/trajectory, multi-target; M30 only tested RMST component. |
| `competition_alignment` | 0.10 | 4 | Public-like ensemble aligns with competition task but not explicitly with separate-study weighting after removing study-specific branches. |
| `reproducibility_implementation_readiness` | 0.10 | 2 | Large multi-component clean-room implementation, CatBoost/TabPFN unavailable, many substitutions break faithful reproduction. |
| `cpu_dependency_feasibility` | 0.10 | 2 | CPU runtime high (~1200-2400 s) and exact public components need blocked dependencies. |
| `compliance_governance_risk` | 0.10 | 2 | Many public elements are prohibited; even safe reconstruction risks accidental inference/treatment/feature-rule conflicts; medium-high risk. |
