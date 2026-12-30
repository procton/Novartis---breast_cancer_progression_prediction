# M31A — Architecture B — Study-Specialized Registry/Trial Inductive Solution

**Design-only specification; not trained, not executed, not promoted. No expected leaderboard score is claimed.**

## Scientific hypothesis
Because the official metric weights separate registry and trial C-indices equally and public solutions branch by documented study, a registry-rich branch plus a portable trial-oriented branch (both trained only on registry labels with fixed predeclared transportability rules) can improve average within-study ranking and portability versus one unified K06 model; trial branch performance is an explicit assumption, not empirically validated locally.

## Exact feature blocks
- Registry branch R: accepted P3 transfer 146 (including treatment-aware option separated as R_T), public-safe landmark/physiology F3 48, documented trajectory fixed windows, documented toxicity totals/burden 8, small P3-safe clinical interactions; no masked identities, no linked response/reason outside P3, no test-batch ranks, no visit-frequency/missingness proxies in primary (optional stress-guarded R_doc diagnostic)
- Trial branch T: compact neutral clinical+ECOG 26 (or 30 with treatment-aware option T_T), compact P3 baseline/prior-history/ECOG/QoL subset (~60-90 features) restricted to portable documentation, public-safe landmark/physiology only if available in trial at Day 99, no treatment-dependent geometry by default, no visit-frequency proxies
- Shared preprocessing logic but separate fitted states for R and T; branch selection uses documented STUDYTYPE only as routing metadata, never as a model feature

## Exact model families
- Registry branch: XGBoost AFT + XGBoost Cox + Ridge Cox + ExtraTrees martingale + HistGBR RMST + SVR RMST + projected pairwise Ridge
- Trial branch: treatment-neutral XGBoost AFT + treatment-neutral XGBoost Cox + Ridge Cox on compact/portable features + HistGBR/SVR RMST + projected pairwise Ridge
- No external pretrained models; all labels from registry training; trial branch configuration selected by predeclared portable-feature hypothesis, not trial outcomes

## Target definitions
- Shared right-censored AFT/Cox/pairwise/RMST pseudo-observation targets trained on registry labels
- Branch-specific feature spaces and fixed component weights/target emphasis selected by predeclared transportability rationale (not fitted to trial)
- No pseudo-labeling or training on test rows

## Preprocessing
Fold-local training-only preprocessing per branch; registry branch can exploit broader documented features; trial branch uses restricted portable features and more regularization/robust losses; missing categorical levels explicit; no test fitting; continuous/reference ECDF normalization per branch.

## Censoring treatment
Identical rigorous right-censoring semantics in both branches; trial branch remains trained on registry censored outcomes (no trial labels); survival calibration not claimed.

## Normalization
Training-reference continuous/midrank/probit normalization per component and branch fitted on registry outer-training predictions; no batch-dependent ranks; optional final monotone per-study presentation rank is fixed and metric-invariant.

## Aggregation
Fixed predeclared equal/fixed weights within each branch (e.g., 1/3 core family groups + small fixed RMST/trajectory contribution); no public leaderboard weights; branch outputs each ranked within study for final submission only after fixed transform.

## Study behavior
Explicit documented STUDYTPE routing: STUDYTYPE=2 (registry) -> registry branch; STUDYTYPE=1 (trial) -> trial branch; branch membership is metadata, never a predictor. Trial branch is a predeclared transportability hypothesis trained on registry labels only and validated only through registry stress proxies; no trial performance claim.

## Matched controls
- REF_K06 unified baseline
- REF_K05_P3 secondary comparator
- Unified control U_R: identical new registry-rich pipeline applied to both studies (isolates routing effect vs model/feature changes)
- Unified control U_T: identical new trial-portable pipeline applied to both studies (isolates branch-only gain vs portable model gain)
- Equal-share branch blending controls and treatment-neutral/treatment-aware ablations

- **Expected prediction diversity:** Moderately high between branches and versus K06; within each study expected rank disagreement with K06 perhaps 4-8%; branch forecasts are not pooled raw scores.
- **Historical novelty:** Study-specific architecture never tested (HC14); treatment-aware branch maybe new if authorized; continuous reference normalization and public-safe feature blocks new combinations; M29 treatment regimes not study routing.
- **Implementation complexity:** Medium-high: two branch pipelines, feature masking/routing, shared 15-fold evaluation, stress-proxy diagnostics, explicit governance gate and submission routing tests; no trial labels or external assets.
- **Required dependencies:** Existing approved CPU stack only (NumPy/SciPy/pandas/XGBoost/scikit-learn); no CatBoost/TabPFN/torch/runtime installs.
- **CPU runtime estimate:** ~900-1800 CPU seconds for 15 folds x 45 states with two branches and checkpointing; branch models smaller than Architecture A; first-fold feasibility mandatory.
- **Memory estimate:** ~0.7-1.4 GiB peak; <2 GiB target.
- **Compliance concerns:** Requires Architect/Owner authorization to reconsider current ban on study-specific routing (R6/R7); documented STUDYTYPE use as routing metadata only must be explicitly authorized; must not tune branch/weights on public LB; no trial claim; privacy/temporal P3 unchanged; optional treatment-aware branch also requires review (R05).

## Validation design
Frozen 974/15 folds/45 states; both branches trained on outer-training registry only; registry outcomes evaluate each branch both in its assigned study and under registry stress/HO proxies; matched unified controls U_R/U_T; independent oracle checks routing/branch identity; paired bootstrap; transfer-proxy and schedule robustness; diversity/component diagnostics; no trial outcome access.

## Falsification criteria
Registry branch must pass existing Route A vs REF_K06 (clean delta >=+0.002, >=2 positive repeats, >=9/15 nonneg, transfer mean >=0, worst frozen >=-0.003, schedule mean >=-0.002) and beat unified U_R control clean matched delta >=+0.001; trial branch must be non-inferior on registry HO05/HO08/schedule transfer proxies (mean delta vs REF_K06 >=0 or paired CI not clearly negative) and show stress-rank stability; reject if unified branch matches/beats separate branches (routing no value), if treatment-aware block shows instability, or if batch/determinism/submission routing tests fail.

## Specific reasons it could outperform K06
Directly mirrors official separate-study metric and public architecture's largest difference; registry branch can use broader documented features/treatment/toxicity/physiology while trial branch uses portable conservative features and stronger regularization; continuous normalization and multi-family diversity may improve both; public evidence suggests study-specific behavior is heavily used by top solutions.

## Specific reasons it could fail
No local trial labels means trial branch is an unvalidated assumption; registry branch may overfit if broadened features risky; separate branches reduce training/regularization strength and can underperform unified K06; governance may reject study routing; public study-specific gains may depend on public-board weights or tabpfn/SurvivalPFN; effect sizes small and thresholds strict.

## Rubric assessment (predeclared weights and scores)

| Criterion | Weight | Score 1-5 | Rationale |
|---|---:|---:|---|
| `legitimate_predictive_evidence` | 0.25 | 4 | Public LB0.74 uses explicit study-specific branches and weights; synthetic math shows separate models can help when study directions differ; registry branch evidence is plausible but trial branch untested locally. |
| `plausible_domain_portability` | 0.20 | 4 | Designed explicitly for transportability with portable trial branch and P3 safe features; risk of unverified trial assumptions acknowledged. |
| `complementarity_novelty_vs_k06` | 0.15 | 5 | Never-tested study-specific architecture; treatment-aware/neutral dual branch and continuous normalization add distinctiveness. |
| `competition_alignment` | 0.10 | 5 | Directly aligns with official 0.5*(C_trial+C_registry) objective and separate within-study ranking; strongest alignment. |
| `reproducibility_implementation_readiness` | 0.10 | 4 | Two simple existing-dependency branches, explicit routing contract, stress proxies and matched unified controls implementable in M31B; clear falsification gates. |
| `cpu_dependency_feasibility` | 0.10 | 4 | Existing CPU stack only; moderate runtime/memory within limits. |
| `compliance_governance_risk` | 0.10 | 2 | Requires explicit governance change for documented study routing and possibly treatment-aware branch; currently prohibited, so high risk until reviewed/approved. |
