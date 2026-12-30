# M31A — Study-Specific Architecture Mathematics and Synthetic Diagnostics

**Scope:** mathematical analysis and synthetic-data verification only. No real-patient training, hidden-test inference or production routing was performed. The local project has registry outcomes only; trial C-index cannot be computed locally.

## 1. Official metric structure

- Official score is `0.5 * C_trial + 0.5 * C_registry`, where each study is scored separately by Harrell's C-index using `PROGRESSDAY`, `-prediction`, `PROGRESS`. Studies are never pooled. The equal 50/50 weighting makes trial ranking quality as important as registry even though labeled registry data are 1,146 vs zero labeled trial outcomes locally.
- Within a study, Harrell's C-index depends only on pairwise ordering of predictions among comparable pairs (ties contribute 0.5). Therefore any fixed strictly increasing transformation of final predictions within that study preserves C-index exactly. Cross-study score comparability is irrelevant to the metric: no requirement exists for registry and trial predictions to share a calibrated scale or range, as long as each study's final ordering is meaningful.
- Ranking transformations are not harmless when applied to individual component scores *before* a weighted ensemble: rank normalization is nonlinear and depends on the cohort distribution, so changing which patients are in the batch can change component relative scales and thus the ensemble ordering.

## 2. Synthetic diagnostic results

### 2.1 Invariance to fixed monotone within-study transformation

| Transform | Study A C | Study B C | Max |Δ| vs identity |
|---|---:|---:|---:|
| `identity` | 0.775497287523 | 0.744386290731 | 0.000e+00 |
| `positive_affine` | 0.775497287523 | 0.744386290731 | 0.000e+00 |
| `exp` | 0.775497287523 | 0.744386290731 | 0.000e+00 |
| `rank01` | 0.775497287523 | 0.744386290731 | 0.000e+00 |
| `cube` | 0.775497287523 | 0.744386290731 | 0.000e+00 |
| `sigmoid` | 0.775497287523 | 0.744386290731 | 0.000e+00 |
- Negative control (risk sign reversal): Study A `0.224502712477` (Δ `-0.550994575045`), Study B `0.255613709269` (Δ `-0.488772581462`); non-monotone sign reversal destroys ranking as expected.

### 2.2 Separate vs pooled inductive models (synthetic only)

- Synthetic n per study `160`, alternating train/holdout split; pooled holdout mean C `0.668903`; separate inductive models holdout mean C `0.745949`; synthetic true-coefficient oracle mean C `0.746381`.
- Study A pooled/separate `0.696858`/`0.758226`; Study B pooled/separate `0.640948`/`0.733672`.
- **Crucial limitation:** Study B has synthetic labels in this diagnostic; in the real project no trial outcomes exist. A trial-supervised separate branch cannot be fitted or validated locally. A legitimate trial branch must be fitted on registry labels using a predeclared portable feature/model configuration and evaluated only on registry stress proxies; it cannot be claimed empirically validated on trial.

### 2.3 Pre-ensemble batch rank vs post-ensemble fixed transform

- Subset size `15`; full-batch pre-ensemble rank-sum vs subset-recomputed rank-sum produced `1` pair-order flips out of `105` pairs on the same patients.
- Applying a fixed monotone `rank01` after final ensemble preserves subset pairwise ordering exactly: `True`.
- Adding other hypothetical batch rows with synthetic outliers changed original-subset pair order in `0` pairs in this constructed example; the first subset test already demonstrates composition dependence.

### 2.4 Fitting preprocessing on hidden test rows

- Synthetic query-fit scaling: adding other batch rows changed existing query feature values by max abs `1.796326`. Conclusions are batch-dependent even without labels; this is transductive and prohibited for project inference.

## 3. Operations A–E distinguished

| Operation | Leakage/validity risk | Mathematical/scientific implication | Governance position |
|---|---|---|---|
| A_separately_trained_inductive_models_by_documented_study | low_if_membership_is_documented_and_models_trained_without_other_study_test_labels | Technically feasible; official metric separates studies; trial branch requires appropriate labeled data or explicit transportability assumptions. | Currently prohibited by R5/R7; review required; using documented STUDYTYPE only as routing metadata not predictor. |
| B_fixed_monotonic_transform_inside_each_study_after_prediction | none_for_official_within_study_metric | Mathematically invariant: any strictly increasing function preserves all within-study pairwise orderings and C-index. | Allowed if fixed/predeclared and independent of test batch; cosmetic ranking only. |
| C_batch_dependent_ranks_before_ensembling | transductive_test-cohort_dependence_no_label_leakage_but_unstable | Changes component scales/order as cohort composition changes; synthetic flips above. | Prohibited under batch-invariance policy (R4/R8). |
| D_fitting_preprocessing_or_model_parameters_on_hidden_test_observations | unsupervised_transduction_and_potential_test-row_fitting_risk | Query predictions depend on other hidden test rows; can break dynamic cohort and reproducibility; public h081/prior_records students removed. | Prohibited; test rows are not a training dataset. |
| E_optimizing_weights_using_public_leaderboard_feedback | public_board_overfit_and_adaptive_selection | Weights fit 35% public split/rounding noise; public author warns held-out degradation; private ordering may differ. | Prohibited as tuning oracle; if any future submission authorized, public feedback is external supplementary only. |

## 4. Conclusions

- Official metric is unchanged by any fixed strictly increasing within-study transformation of final predictions.
- Separate inductive models by documented study are technically feasible and can help when data-generating directions differ, but trial outcomes are absent locally so an empirically supervised trial branch cannot be validated or fitted under current data; assumptions must be explicit.
- Batch-dependent ranks before ensembling are not equivalent to fixed post-ensemble transforms and can change ordering under cohort composition changes.
- Fitting preprocessing on hidden test rows is transductive, prohibited, and does not become acceptable because labels are absent.
- Public leaderboard weight optimization cannot be imported into project validation; 0.70-0.74 public feedback is context only.

- **Practical design consequences:** (i) per-study post-hoc rank normalization of final predictions is metric-invariant and harmless if fixed and not tuned; (ii) the public notebooks' within-study rank/probit normalization of *components before ensembling* is not equivalent and depends on test cohort; (iii) study-specific branches are mathematically feasible but only legitimate as predeclared inductive models trained on available labels; (iv) no local estimate of trial C-index exists; public board feedback cannot be decomposed into study C-indices.
