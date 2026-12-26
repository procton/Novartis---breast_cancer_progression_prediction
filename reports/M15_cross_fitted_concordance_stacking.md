# M15 — Cross-Fitted Concordance Stacking and Registry Specialization

Date: 2026-12-27 | Milestone: M15 | Starting checkpoint: `6d5304b984184a14af01198cbf8328833782c006`
Locked config SHA-256: `7fc371aca1854967b2d19f9d4d6f4cf38b7995ebb9829e546100dc61950e3b32`
Final stop condition: **`M15_NEGATIVE_SCREENING_RESULT`**

Status: **COMPLETE locally — CPU-only bounded research; no production routing, no separation of hidden/confirmation data, no notebook, no submission, no full-data refit, no automatic promotion.**

## 1. Scope, governance and M14B reporting erratum

M15 starts from accepted M14B checkpoint `6d5304b984184a14af01198cbf8328833782c006`, accepts M14B negative PHILA transfer screening, closes further PHILA transfer optimization, defers E11/E12 and preserves K03/K04.1a as immutable references. Only the three accepted K03 components are reused; no new standalone models, raw features, external acquisitions, confirmation/hidden-test access, GPU execution, deployment or submission are used.
- **M14B.1 erratum (`reports/M14B_1_reporting_erratum.md`):** historical M14B Markdown printed `0 tracked files, 0 raw CSVs, 0 M14A reports and 0 private reference artifacts`, whereas authoritative `reports/m14b_runtime_resources.json` records `protected_files_verified=586`, `raw_csvs_verified=19`, `m14a_reports_verified=9`, `private_reference_artifacts_verified=4`, `status=PASS`. Re-verification against the M14B config confirmed the runtime JSON counts exactly; the historical Markdown/runtime files remain byte-unchanged. The defect was a rendering lookup reading top-level runtime keys instead of nested `protected_evidence_integrity`; M14B report-builder code was corrected with a nested-count accessor without regenerating historical reports.

## 2. Stage A — Ensemble opportunity audit

- **Accepted K03 reconstructed exactly:** full 15-fold clean primary **0.649927529242**; repeat-2027 **0.656512461210**; worst frozen `S05d_longitudinal_absent` **0.642222758886**; mean frozen **0.647185483631**; worst schedule `SCHED_EARLY_FOLLOWUP_RETAINED` **0.645894920163**; mean schedule **0.648129485001**. All 45 M7 component checkpoints and 15 K03 schedule caches verified; accepted component definitions and training-reference ECDF midrank normalization verified.
- **Individual component clean primary C-index (15 folds):** `component_a_aft_ecog` 0.642880; `component_b_xgbcox_ecog` 0.641142; `component_c_rank_transfer` 0.629903.
- **Within-fold pairwise prediction correlations (mean Spearman across 15 folds):** `component_a_aft_ecog__vs__component_b_xgbcox_ecog` 0.9256; `component_a_aft_ecog__vs__component_c_rank_transfer` 0.6801; `component_b_xgbcox_ecog__vs__component_c_rank_transfer` 0.6852.
- **Component vs K03 complementarity (15 folds):** `component_a_aft_ecog` net -1307.0 equivalent pairs, disagreement 0.0975; `component_b_xgbcox_ecog` net -1624.5 equivalent pairs, disagreement 0.0973; `component_c_rank_transfer` net -3665.5 equivalent pairs, disagreement 0.1622.
- **Predeclared M3 S06 subgroups:** 22 defined; 17 met adequacy for quantitative complementarity diagnostics; inadequate subgroups descriptive-only.
- **Descriptive oracle disagreement diagnostic only (never an inference rule):** oracle upper-bound equivalent concordance 0.783135 vs K03 0.650063 (difference +0.133072); 24637 of 183536 pairs oracle-better.
- **Missing-modality / schedule sensitivity:** all 13 frozen robustness scenarios evaluated for each component on 15 folds; schedule component sensitivity reported on repeat-2027 outer-fit folds, with accepted K03 schedule cache full 15-fold reference preserved.
- **Novelty confirmation:** proposed nested cross-fitted censoring-aware stacking is materially different from prior fixed-weight ensembles (K03/M7), bagging/subsampling (M9.2), synthetic augmentation (M12B), complementary-model campaigns (M9.1/M9.3/M13) and PHILA transfer stacking (M14B); no new standalone model, raw feature or previously rejected candidate was reintroduced.

## 3. Stage B — Strict nested cross-fitted stacking and objective verification

- **Cross-fit integrity:** 5 evaluated outer folds; each had 3 accepted inner folds and 3 independently refit base components per inner-training fold; each outer-training patient received exactly one cross-fitted component score vector per scenario; inner preprocessing and ECDF references were fitted on inner-training only; outer models were refit on the complete outer-training partition and matched accepted M7 component clean/training-reference artifacts within tolerance. All integrity checks passed: **True**.
- **No leakage controls:** no in-sample base predictions were used as meta-training inputs; outer-validation outcomes did not influence learned weights; no validation-derived rank normalization; meta-features were exactly the three normalized component scores (no patient IDs, row order or technical metadata).
- **Objective verification (`reports/m15_objective_verification.json`):** synthetic pairwise logistic objective with exact accepted comparable-pair conventions (including censoring and event-time ties), temperature 0.1, L2 shrinkage 0.1 toward equal weights, profile between-shrinkage 0.1, weights in [1/6,1/2] summing to 1, constrained SLSQP solver; finite-difference gradient checks max abs error < 1e-5; all synthetic checks passed: **True**.

## 4. Stage C — Frozen validation campaign

### Stage C1 — Repeat-2027 five folds
K03 same-fold reference exact: **0.656512461210** (expected 0.656512461210).

| Candidate | Clean C-index | Δ vs K03 | Nonneg folds | Worst robust Δ (19) | Mean robust Δ | Worst frozen Δ | Worst/mean schedule Δ | Clean route | Robust route |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `REF_K03` | 0.656512 | +0.000000 | 5 | +0.000000 | +0.000000 | +0.000000 | +0.000000/+0.000000 | N/A | N/A |
| `M15_GLOBAL_STACK` | 0.656483 | -0.000029 | 2 | -0.001586 | -0.000106 | -0.001586 | -0.000683/+0.000266 | False | False |
| `M15_GLOBAL_ROBUST_STACK` | 0.656572 | +0.000060 | 2 | -0.001749 | -0.000099 | -0.001749 | -0.000831/+0.000164 | False | False |
| `M15_CONDITIONAL_STACK` | 0.657086 | +0.000574 | 2 | -0.001561 | +0.000320 | -0.001561 | +0.000073/+0.000840 | False | False |
| `M15_CONDITIONAL_ROBUST_STACK` | 0.656846 | +0.000333 | 2 | -0.001430 | +0.000212 | -0.001430 | +0.000021/+0.000701 | False | False |

Stage C1 qualified learned candidates: **NONE**; Stage C2 activated: **False**.

Stage C2 was explicitly **NOT activated** because no learned candidate met Stage C1 clean or robustness routes.

### Paired bootstrap and selection uncertainty
- B=2000, seed=3201, fixed OOF predictions, common patient weights; Stage C1 valid replicates 2000/2000.
- Bootstrap frequencies are not posterior probabilities and exclude refitting, weight-selection and accumulated development-reuse uncertainty; repeated development CV is exploratory, not independent confirmation.

### Weight stability
- `M15_GLOBAL_STACK` (5 folds, all converged True): profile_0: a=0.2677±0.0461([0.2171,0.3331]), b=0.3174±0.0528([0.2634,0.3866]), c=0.4149±0.0352([0.3766,0.4615]).
- `M15_GLOBAL_ROBUST_STACK` (5 folds, all converged True): profile_0: a=0.2709±0.0452([0.2177,0.3315]), b=0.3051±0.0543([0.2519,0.3746]), c=0.4240±0.0320([0.3901,0.4659]).
- `M15_CONDITIONAL_STACK` (5 folds, all converged True): profile_0: a=0.2900±0.0386([0.2441,0.3298]), b=0.2617±0.0742([0.1702,0.3407]), c=0.4483±0.0390([0.4048,0.5000]); profile_1: a=0.2719±0.0393([0.2388,0.3378]), b=0.3747±0.0176([0.3543,0.4024]), c=0.3534±0.0411([0.2926,0.4069]).
- `M15_CONDITIONAL_ROBUST_STACK` (5 folds, all converged True): profile_0: a=0.2909±0.0362([0.2458,0.3288]), b=0.2577±0.0716([0.1712,0.3334]), c=0.4514±0.0381([0.4065,0.5000]); profile_1: a=0.2736±0.0378([0.2372,0.3347]), b=0.3580±0.0177([0.3455,0.3887]), c=0.3683±0.0361([0.3170,0.4173]).

### Robustness, schedule and missing-modality stresses
- All 5 candidates were evaluated on all 13 accepted frozen robustness scenarios, 7 schedule stresses and 6 applicable M12C feature-block stresses; validation-only stressed features with clean-fitted states and unchanged outcomes. Toxicity/MH/CM M12C feature-block stresses are representation no-ops; prior-history stresses affect K03 component C and propagate through stacks.

## 5. Stage D — Registry specialization feasibility

- **Status:** `NO_QUALIFIED_REGISTRY_SPECIALIST_NOT_TRIGGERED_PROSPECTIVE_ASSESSMENT_ONLY`; qualified candidates meeting final routes: **NONE**.
- **Prospective architecture:** if a qualified candidate existed, registry patients (STUDYTYPE=2) would route to the qualified stacked candidate while trial patients (STUDYTYPE=1) would keep the unchanged accepted K03/K04 prediction path. STUDYTYPE is routing metadata only and never enters model fitting, preprocessing predictors or the stacking objective.
- **Synthetic routing verification:** trial branch exact prediction identity vs accepted reference = **True**; trial branch max abs diff = 0.0; row-order equivariance max abs diff = 0.0; both study types present = True.
- **Official score interpretation:** official score is equal average of registry and trial domain C-indices. A registry improvement of delta contributes delta/2 only if trial performance remains unchanged; no official combined score can be estimated from local registry outcomes, and registry validation performance is not trial performance. No production routing or deployment notebook was implemented.

## 6. Runtime, resources, integrity and limitations

- **Runtime:** total program wall 89.99 s; preparation 58.89 s; first complete outer-fold probe 5.38 s; peak RSS 332352 KiB (~0.32 GiB, below 2 GiB target / 10 GiB ceiling); CPU-only, no GPU, no new dependencies; fixed thread policy (BLAS/OpenMP capped to 1, XGBoost fixed nthread=2).
- **Checkpointing/resumability:** checksum-verified inner cross-fit artifacts, outer component artifacts and candidate-fold checkpoints under ignored `artifacts/m15/`; inner cross-fit artifacts reused across all stacking candidates. Candidate-fold checkpoints: 25; total JSON checkpoints: 36.
- **Protected evidence:** PASS; 609 tracked files, 19 raw CSVs, 14 M14B deliverables, 4 private reference artifacts verified unchanged; historical M14B reports byte-unchanged; no repository-root submission.csv.
- **Limitations:** repeated use of the 974-patient development partition across M4-M15 creates accumulated selection uncertainty; nested cross-fitting removes per-patient meta-training leakage within folds but not dependence across folds or prior campaign selection; stage C2 evidence remains exploratory; bootstrap intervals are fixed-OOF summaries; no trial outcomes/test outcomes/combined score are available locally; no clinical or causal claim is made.

## 7. Deliverables and evidence paths

- `configs/m15_concordance_stacking.json` — SHA-256 `7fc371aca1854967b2d19f9d4d6f4cf38b7995ebb9829e546100dc61950e3b32`
- `reports/M14B_1_reporting_erratum.md` — SHA-256 `a132be6d183ede2467cee588b939dfebc45672a79d2ab791c1252186fd5f71e3`
- `reports/m15_ensemble_opportunity_audit.json` — SHA-256 `5b68fe3995a143c7d5ea744e7cbc82e5f94b31e6ed2a8084c03f5dfb5f8b5765`
- `reports/m15_crossfit_integrity.json` — SHA-256 `d7eabe03caf55afcd440ce3a18b9481eefb762564207bf139f4b3670bbecb84c`
- `reports/m15_objective_verification.json` — SHA-256 `e9b98a48ee2ccb6764eed41977cd96aeb9b6dd1f3068f1fe3d311e7ae5811821`
- `reports/m15_stage_c1_screening.json` — SHA-256 `5adaf655189b073f6b26b1a76720e930c338e3a4b42520693948afd3f1c6abff`
- `reports/m15_cv_results.json` — SHA-256 `74de7a97e0db71522462996ae260ee4f76385e0ec42198a57442be8bb66baaee`
- `reports/m15_paired_comparisons.json` — SHA-256 `45caac14d3d2ed06218378107063bc618f4063e196ba816ea96aa11847263a61`
- `reports/m15_robustness_results.json` — SHA-256 `ae1d461603f900405b30569680278496c79b082dbae46385ba8df90dfb592735`
- `reports/m15_weight_stability.json` — SHA-256 `0802a44d38a7feeb57ed87b64b913e8b520406b94bc0f56f73796912ed1b9dba`
- `reports/m15_registry_specialization_assessment.json` — SHA-256 `28e008827f12bc4afa879da5645eb55119cb9134dbfa9225ec202f4b1c3f18a7`
- `reports/m15_runtime_resources.json` — SHA-256 `0b775bbbe524a605097fe1b1631046239f900de4ae99d98e4e118df3d861ab4e`
- `reports/M15_cross_fitted_concordance_stacking.md`

Stop and await Architect review and Owner authorization. Final stop condition: **`M15_NEGATIVE_SCREENING_RESULT`**.
