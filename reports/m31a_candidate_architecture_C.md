# M31A — Architecture C — Independent Rank-Calibrated Multi-Family Challenger

**Design-only specification; not trained, not executed, not promoted. No expected leaderboard score is claimed.**

## Scientific hypothesis
A genuinely independent multi-target ensemble on expanded safe features, with continuous training-reference component normalization and both treatment-neutral and treatment-aware branches, can outperform K06 without using K05/K06 as ensemble components, public leaderboard weights, study-specific routing, or external pretrained models.

## Exact feature blocks
- F1a compact treatment-neutral clinical+ECOG 26; F1b compact treatment-aware 30 (separate predeclared component view)
- F2 accepted P3 transfer 146 (treatment-neutral view 141 + optional treatment-aware 146 as separate component input)
- F3 public-safe landmark/physiology 48 (from M30)
- B4 documented extended fixed-window trajectory block (vitals/ECG/QoL/ECOG fixed Day<=99 summaries; no visit-count/missingness/schedule proxies; P3-safe prior history; physiology derived measures)
- B5 documented toxicity burden totals/8 accepted burden features; no sparse masked identities/percentiles
- Small predeclared P3-safe clinical interactions (age/menopause, pulse pressure/age, ECOG/QoL/weight, high-grade/prior history)

## Exact model families
- XGBoost survival:aft treatment-neutral (compact)
- XGBoost survival:cox treatment-neutral + burden (compact+toxicity)
- XGBoost survival:aft treatment-aware (compact+therapy)
- Ridge Cox on extended fixed-window clinical/transfer features
- ExtraTrees martingale regression on extended documented features
- HistGradientBoostingRegressor and SVR on RMST365/730/1095 pseudo-observations
- Projected pairwise Ridge ranker on P3 transfer design (no K05/K06 reuse)

## Target definitions
- A0-style right-censored AFT neutral
- Cox partial-likelihood neutral + burden
- Treatment-aware AFT view
- Ridge/ExtraTrees survival/ranking targets
- Multi-horizon KM jackknife RMST pseudo-observations at 365/730/1095
- Pairwise comparable-pair ranking objective
- All targets trained on registry labels only; no trial labels/public pseudo-targets

## Preprocessing
Fresh fold-local training-only preprocessing: clinical_value_focused policy, explicit missing categories, no generic longitudinal missing indicators unless predeclared and stress-tested; RMST contract with finite guard; no query/test fitting; deterministic support filtering; treatment-aware view drops therapy columns in neutral view only.

## Censoring treatment
Right-censored AFT/Cox/pairwise/RMST semantics as above; censored rows never treated as events; non-informative censoring assumption disclosed for RMST.

## Normalization
Training-reference midrank/continuous/probit normalization per component fitted on outer-training clean predictions (no test-batch ranks); compare with step ECDF; final within-study fixed monotone transform optional and metric-invariant.

## Aggregation
Fixed equal weights across 7-8 independent components grouped by target family (e.g., 1/3 survival likelihood/AFT, 1/3 pairwise/ranking, 1/3 RMST/high-horizon regression), with predeclared fixed weights; no fitted weights, no leaderboard/outer-validation optimization.

## Study behavior
Unified non-study-specific pipeline for both studies to remain within current governance; no STUDYTPE routing; architecture must be portable by design.

## Matched controls
- REF_K06 primary comparator
- REF_K05_P3 secondary comparator
- Treatment-neutral-only and treatment-aware-only ablations vs combined
- Step-ECDF vs continuous-normalization matched control
- Same components with one component removed (leave-one-family-out) and equal-random controls

- **Expected prediction diversity:** High: 7-8 components spanning four targets and five families; component normalization continuous; expected modest-to-moderate correlation with K06 and greater diversity than M30 RMST-only ensemble.
- **Historical novelty:** Explicitly independent of K05/K06 components; combines broadened safe feature blocks, continuous reference normalization, multi-target diversity, and treatment-aware/neutral dual view; not previously locked as a panel.
- **Implementation complexity:** Medium-high: 7-8 components, 3-4 feature blocks (F1a/F1b/F2/F3/B4/B5), RMST pseudo-observations, normalization comparisons and stress evaluation; no external assets/study routing.
- **Required dependencies:** Existing approved CPU stack only (NumPy/SciPy/pandas/XGBoost/scikit-learn); no CatBoost/TabPFN/SurvivalPFN/torch/runtime installs.
- **CPU runtime estimate:** ~900-1800 CPU seconds for 15 folds x 45 states including RMST pseudo-observation regressors and pairwise ranker; first-fold feasibility and checkpointing required.
- **Memory estimate:** Peak ~0.7-1.5 GiB; <2 GiB target; RMST ExtraTrees/SVR manageable at 974 rows.
- **Compliance concerns:** Low governance risk within current rules if treatment-aware view is predeclared and disclosed separately and no acquisition-sensitive or masked identity features are included; requires review of treatment-aware block inclusion but no study routing/external models/leaderboard weights; all P3/temporal/privacy checks mandatory.

## Validation design
Frozen 974/15 folds/45 states, locked component panel and fixed weights, existing Route A/B/C unchanged for historical comparability plus predeclared exploratory diversity/normalization contrasts; independent oracle, paired bootstrap B=2000 seed=3201, transfer proxy, M8C pseudo-domains, schedule/ECOQ/QoL/prior stresses, complementarity and component diagnostics; no public feedback tuning.

## Falsification criteria
Reject if clean delta vs REF_K06 <+0.002 or positive repeats <2 or nonnegative folds <9; if transfer mean delta <0, worst frozen delta <-0.003, mean schedule delta <-0.002; if continuous normalization does not improve over step ECDF matched control or harms stress; if treatment-aware ablation does not improve with matched neutral control; if Spearman vs K06 >0.995 / pair disagreement <2% (insufficient diversity); if no net equivalent pair improvement; if runtime/memory/determinism/batch tests fail.

## Specific reasons it could outperform K06
Independent components avoid K05/K06 dominance; continuous reference normalization may preserve within-component resolution; treatment-aware branch may recover documented prognostic therapy signal; broad safe documented features + multi-horizon RMST and nonlinear tree/SVR families may add complementary signal while remaining batch-invariant and compliant.

## Specific reasons it could fail
K06 was selected after substantial search and may be strong; treatment-aware signal may be small/confounded; adding RMST components already showed small negative/no gain in M30; removing public external models/study-specific weights leaves no silver bullet; broad feature engineering may add variance; thresholds strict; may not move public 0.70.

## Rubric assessment (predeclared weights and scores)

| Criterion | Weight | Score 1-5 | Rationale |
|---|---:|---:|---|
| `legitimate_predictive_evidence` | 0.25 | 3 | Individual components historically modest/some negative; public insights support multi-family/rank normalization but no direct trial evidence; plausible not proven. |
| `plausible_domain_portability` | 0.20 | 4 | P3 safe features, neutral+therapy views and stress guardrails support portability; unified model avoids routing assumptions. |
| `complementarity_novelty_vs_k06` | 0.15 | 5 | Independent components no K05/K06 reuse; continuous normalization and multi-target design likely diverse. |
| `competition_alignment` | 0.10 | 3 | Evaluated on registry CV/stresses only, same as K06; study-agnostic may underuse separate-study metric. |
| `reproducibility_implementation_readiness` | 0.10 | 4 | 7-8 components and normalization comparisons substantial but straightforward with existing code patterns and deterministic evaluation. |
| `cpu_dependency_feasibility` | 0.10 | 4 | Existing CPU deps, moderate runtime/memory; feasible. |
| `compliance_governance_risk` | 0.10 | 5 | Low within current governance (no study routing, external models, leaderboard weights); treatment-aware block needs explicit disclosure/approval but likely reviewable. |
