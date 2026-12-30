# M31A — Competitive Architecture Reverse Engineering and Design Audit

**Final M31A status:** `M31A_CONDITIONAL_OPPORTUNITY_REQUIRES_GOVERNANCE_REVIEW` · M30.1 status separately: `M30_1_CORRECTED_DECISION_UNCHANGED` · Date 2026-12-30

- Starting checkpoint (after M30.1): `3c847e34620f2717f53495d53960a1abe10899f5`
- Config file SHA-256: `3a0d4c949d052ff4cfda3d30d0f82f4cf22c0f81d46ad24f2786ab9e66ad9c72` · Implementation combined SHA-256: `236526ac5c84f3dd682c88c033da2cba4948c3cb4adc84318d4697691a3fead8`
- Scope: static forensic investigation and architecture design only. Three local public notebooks SHA-verified and parsed without execution/import; missing LB 0.71 source recorded; no real-patient training, feature search, hidden-test/confirmation access, external downloads, GPU, new dependencies, notebook generation, Kaggle execution/submission, leaderboard probing or public disclosure. Aggregate-only reports; no third-party source copied or committed.

## 1. Public notebook coverage and source findings

| Notebook | Cells (code/md) | SHA-256 | Reported public context | Key dependencies/assets |
|---|---:|---|---|---|
| `other/23-recipe73.ipynb` | 4 (3/1) | `8ad92624b656612ee9a30e3cc780b3b11b675e0e047d9f2f00491fcda41b1bda` | Public-score-only experiment; author states public ~0.73 recipe test, not final pick; public-board-derived RESOLVED weig... | numpy, pandas, scipy, scikit-learn, xgboost, torch, catboost, tabpfn, survivalpfn, subprocess_pip |
| `other/day-99-a-second-opinion-beyond-0-73.ipynb` | 42 (25/17) | `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076` | Markdown says previous version scored 0.73 and describes experimental 85/15 trial optimizer + registry pull; no separate... | numpy, pandas, scipy, scikit-learn, xgboost, torch, catboost, tabpfn, survivalpfn, subprocess_pip |
| `other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb` | 42 (30/12) | `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c` | Author reports public LB 0.74 for this no-test-row edition; figure shows local registry gain from chumajin blend did not... | numpy, pandas, scipy, scikit-learn, xgboost, torch, catboost, tabpfn, survivalpfn, matplotlib, IPython, subprocess_pip |
- **Missing source:** `other/novartis-bc-two-study-survival-blend-lb-0-71.ipynb` is MISSING_LOCALLY; not reconstructed or acquired. The available LB 0.74 notebook is a distinct goodpjw2008/Roman M edition, not the LB 0.71 two-study blend.
- All third-party content treated as untrusted; no embedded instruction followed; notebooks never executed or imported; no third-party code copied into project code.

## 2. Complete public architecture summary (primary LB 0.74)

- **Inputs/features:** raw main/test + 8 supplemental tables; multiple engineered tables: `wide` (patient/visit trajectories/prior therapy/toxicity sparse counts), `probit` (~140 columns incl interactions and derived physiology), `trio` views (core/full/compact/tree/raw), `domain_pair` (43 columns with within-batch toxicity percentiles), `recency`, `landmark_table` (+`pd`) and `physiology_table` (early/late medians) for PFT/SurvivalPFN.
- **Intermediate ensembles/branches:** StudyEnsemble seven rankers (clinical panel, Cox trio, Day100/SurvivalPFN, probit ensemble, interval hazard, clinical pairs, study model); ProbitEnsemble six members; kernel K/W blocks with poly/RBF/additive kernels + CatBoost AFT; TabPFN v2 P block (PFN regressors/PFNC classifiers); ProgressionFreeTime RMST12 (Ridge/ExtraTrees/HistGB/SVR x 3 horizons); published study-specific stacks `SHARES`, `WEIGHTS`/`RESOLVED`, `CORE_WEIGHTS`, `G_STEP`; trial live weight solver and checks; day99_final capped registry shift / trial median agreement; within-study `rank01`.
- **Active vs dead code:** `h081_*` and `prior_records` test-row students are dead/removed in LB0.74; `stack` fallback unreachable for known studies (RESOLVED used for both); cell 0 figure diagnostic only. Second-opinion includes backup Cox fallback; recipe73 uses fixed RESOLVED public weights with TabPFN/SurvivalPFN warnings/fallback.
- **Weights:** all public board weights have negative coefficients and/or public-score fits; effective contribution cannot be inferred from nominal weights; missing TabPFN shifts/rejects routes; trial solver varies with test rows; final cap/median nonlinear. See `reports/m31a_computational_graph.json`, `m31a_architecture_diagrams.md`, `m31a_prediction_branch_inventory.csv`.

## 3. Critical self-imposed restriction review (R1–R7)

- **Most consequential restrictions needing Architect review:** (1) study-specific routing ban (R5/R7) — largest architectural divergence and directly aligned with separate-study metric; (2) K06 treatment-neutrality (R5) — competition does not ban baseline therapy, M29 small neutral gain not proof treatment uninformative; (3) acquisition/visit-frequency/missingness proxy exclusions (R5) — may remove registry signal but high portability risk; (4) step ECDF-only normalization (R5) — possible resolution loss; (5) external pretrained model/license/dependency blocks (R3/R6) — TabPFN v2 never tested; CatBoost dependency absent.
- **Restrictions to keep:** post-Day-99 temporal strictness (R2), P3 conservative linked-field exclusion (R5 but small measured cost ~0.0003 and provenance risk), no test-row fitting/batch ranks (R4), no leaderboard tuning/probing (R4), masked identity prohibition (R3/R4), dynamic cohort/submission validation.
- Full 17-row assessment with rationale, evidence, opportunity cost, risks, alternatives and recommendations: `reports/m31a_governance_restriction_review.csv`.

## 4. Feature differential audit, historical coverage and foundation models

- Feature matrix covers `41` canonical feature groups/features across K05, K06 and all public notebooks, distinguishing raw equivalence from conceptual similarity. Public features materially beyond K05/K06: broad visit trajectories, visit-frequency/missingness proxies, public physiology formulas (shock/MAP/QTc/BSA), ~140 probit interactions, toxic sparse masked slots, linked `pd`, study-specific tables. K06 P3 safe features overlap conceptually with many clinical/prior/QoL/vital features but are not identical raw features. See `reports/m31a_feature_difference_matrix.csv`.
- Historical coverage map has `28` branches/techniques across all 10 coverage classes. Exact public architecture branches were largely not tested; several prior negatives are false equivalences for exact public branches (M16.2 approximate kernels, M13 single RMST, M9.3 CatBoost different ensemble, M8A SurvivalPFN standalone). See `reports/m31a_historical_coverage_matrix.csv`.
- **Foundation models:** TabPFN v2 (PFN regressors/PFNC classifiers) blocked pending Prior Labs License 1.1/pinned checkpoint approval; never evaluated. SurvivalPFN v0.1 (Apache-2.0 checkpoint a7b84480... matching M8A) had negative standalone M8A evidence but public trial Day100 ensemble role differs; currently unauthorized external model. CatBoost is a dependency blocker, not a foundation model. See `reports/m31a_foundation_model_assessment.json`.

## 5. Study-specific mathematics and adversarial review

- Synthetic diagnostics verify: fixed strictly increasing within-study transformations preserve C-index exactly (max |Δ|=0.0 across identity/affine/exp/rank/sigmoid/cube; risk-sign reversal destroys); separate synthetic study models improve holdout mean C vs pooled (0.745949 vs 0.668903) but synthetic study B labels are unavailable in reality; pre-ensemble batch rank can flip pair order (1/105 here) while post-ensemble monotone rank preserves order exactly; query-batch preprocessing changes feature values (max abs 1.796) without labels. See `reports/m31a_study_specific_mathematics.md`.
- Adversarial review of 12 questions and overall conclusion in `reports/m31a_k05_k06_adversarial_review.md`: K06 is reproducible and coherent but not obviously optimal under separate-study metric; study routing, treatment-aware diversity, continuous normalization and broader documented features are main legitimate opportunities; public board weights, transductive features, external pretrained assets and masked identity are main sources of public score that cannot be ethically reproduced.

## 6. Competitive score attribution

- Candid conclusion in `reports/m31a_competitive_score_attribution.md`: public 0.74 is materially entangled with public-leaderboard-specific optimization (RESOLVED/CORE_WEIGHTS/G_STEP, live trial solver using public score priors and test-row correlations, negative coefficients), external pretrained models/CatBoost, transductive pre-ensemble ranks and study-specific tuning; public notebook itself documents registry-vs-public contradiction. No numerical attribution of 0.74/0.86 to individual components/sources is possible from static source or existing evidence; do not chase public max 0.86. Legitimate signal and architecture ideas exist but public 0.74 should not be treated as a clean transferable benchmark target.

## 7. Three alternative architectures and ranked recommendation

| Architecture | Baseline rubric 0-100 | Verdict |
|---|---:|---|
| Architecture A — Faithful Safe Reconstruction of the Public LB 0.74 Architecture | 62.00 | Not first choice; highest complexity/dependencies |
| Architecture B — Study-Specialized Registry/Trial Inductive Solution | 81.00 | Recommended conditionally (requires governance review of study routing) |
| Architecture C — Independent Rank-Calibrated Multi-Family Challenger | 78.00 | Fallback if routing rejected |
- **Recommended:** Architecture B (Study-Specialized Registry/Trial Inductive Solution) conditional on Architect/Owner authorization for documented STUDYTPE routing; fallback C (Independent Rank-Calibrated Multi-Family Challenger) under current rules. Sensitivity: doubling compliance/governance-risk weight moves C to first; baseline and evidence/feasibility scenarios favor B. Designs in `m31a_candidate_architecture_{A,B,C}.md`, ranking/rubric in `m31a_ranked_opportunities.json` and `m31a_recommended_architecture.md`.
- **M31B proposed protocol only (not executed):** `reports/m31b_proposed_protocol.json` includes locked panel, REF_K06/REF_K05_P3 + matched unified controls U_R/U_T, 15 folds/45 states, corrected fail-closed dispatch, independent oracle, B=2000 seed=3201 bootstrap, transfer proxy, diversity, domain diagnostics, and three distinct decisions (registry predictive improvement vs plausible transportability vs future experimental submission). No threshold weakening of historical decisions; proposed registry uses unchanged Route A; trial branch explicitly unvalidated locally. No K07/submission automatic.

## 8. Runtime, resources, protected evidence and limitations

- CPU-only audit wall `0.27 s` (budget 3600 s), peak main RSS `87128` KiB (`0.083` GiB); no model training on real patients; synthetic diagnostics only.
- Protected evidence `PASS`: raw CSVs `19/19`; M30.1 frozen reports byte-identical `True`; private M9.4B hash-only `4/4`; third-party notebooks unchanged/untracked `True`; no root submission; privacy scan clean `True`.
- **Limitations:** LB0.71 two-study notebook missing; public notebooks claim unverified scores; no real trial labels locally; no real-patient training/feature search or hidden inference; weights/hyperparameters static source interpretation only; synthetic diagnostics not empirical evidence; public/private leaderboard context unverified; feature equivalence not assumed from names; no causal/clinical claims.
- Stop after M30.1 and M31A. No M31B, K07, full-data refit, notebook generation, Kaggle execution or submission without separate Architect review and Owner authorization.
