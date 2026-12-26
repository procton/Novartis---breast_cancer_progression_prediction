# M14B — External Supervised Survival Transfer Learning (E10 PHILA)

Date: 2026-12-26 | Milestone: M14B | Starting checkpoint: `50fa687934c8d3f3f1b021e69ff56a07c123691b`
Locked config SHA-256: `d495b7557f5c293c5981e3ad6f39b8c672b3ba2ff0efbb650e3563e313d1ec7f`
Final stop condition: **`M14B_NEGATIVE_SCREENING_RESULT`**

Status: **COMPLETE locally — CPU-only bounded research; no Kaggle notebook, no submission, no confirmation access, no full-data refit, no automatic promotion.**

## 1. Objective, scope and compliance

Evaluated whether the independently qualified external E10 (PHILA) cohort provides genuine transferable prognostic information that improves the accepted K03 three-family survival ensemble on the frozen 974-patient M3 development partition. Only E10 was used; E11/E12 were deferred. K03 and K04.1a remain immutable. All external raw records, patient-level predictions, fitted artifacts and checkpoints remain in ignored private directories. Committed reports are aggregate-only without patient identifiers.

- CPU-only, no GPU/CUDA, no new dependencies; Kaggle Install dependencies remain empty; both accepted native CPU runtime profiles preserved.
- Primary metric: official registry Harrell C-index on frozen M3 development folds; no trial outcomes or official combined score exist locally; registry repeated CV is exploratory, not independent confirmation.
- Confirmation partition (172 patients) was consumed previously and was not accessed again (only frozen development membership used).
- No weight, horizon, seed, feature-subset or hyperparameter search beyond the locked 13-row panel was performed.

## 2. Stage A — Mandatory M14A.1 semantic and temporal corrections

- **Treatment-start origin:** `AVAL*30.4375 = ADT - RANDDT + 1` verified to max abs 2.27e-13 days (randomization origin), while treatment-start origin `T0 = ADT - TRTSDT` differs by 1.0 to 7.0 days. T0 range -2.0 to 2185.0, median 380.5; 13 randomized subjects had nonpositive treatment-start times and were excluded before the landmark. Landmark `T0>99` yields **531 patients**; membership is identical to randomization-origin landmark (symmetric difference 0); residual `T0-99` min 1.0, median 344.0, max 2086.0 days. Primary cutoff 20250530 retained; 20240330 is a same-population sensitivity cutoff, not independent validation.
- **Endpoint harmonization:** documented progression only is the positive event. Primary 20250530: 399 documented progression events, 3 deaths without progression censored at death date and never recoded as progression, 129 other censored. Sensitivity 20240330: 375 documented progression events, 2 deaths without progression, 154 other censored. Composite PFS and OS retained separately and never mixed into the primary target.
- **Last documented progression-free assessment sensitivity:** 490 of 531 primary-landmark patients retained (399 events, 91 censored; 41 non-progression patients had no valid assessment after Day 99); ADSLRS provides first-response/limited assessment dates rather than a full longitudinal schedule, so assessment-based censoring is a documented sensitivity only.
- **Shared-feature corrections (full corrected manifest in `reports/m14b_shared_feature_manifest.json`):**
  - THERAPY4 equivalence **rejected** (E10 THERAPY4 is baseline combination chemotherapy, not prior adjuvant/neoadjuvant chemotherapy).
  - TFIM / prior-treatment recency equivalence **rejected** (temporal semantics not identical).
  - Recurrent disease equated to confirmed distant metastasis **rejected**.
  - Baseline stage harmonization **rejected** (no independent staging date to verify baseline timing).
  - Metastatic site count mapping **rejected** (different anatomical taxonomy/range; no masked code identity inference).
- **Strict primary common representation (`M14B_STRICT_COMMON_V1`, 5 numeric features):** `age_group_common`, `ecog_impaired_common`, `grade_ordinal_common`, `grade_unknown_common`, `bmi_common`; fold-local training-only median imputation, fixed predeclared BMI clipping bounds [15.06, 43.26], no missingness-indicator predictors, no acquisition proxies, no treatment-specific variables. No extended stage/burden representation was admitted because semantic/temporal compatibility was not established before model evaluation.
- **Source vs target support:** on the 974 development patients, 175 have at least one unsupported/capped/clipped category and 235 have at least one common-feature missing value; 608 are fully supported and complete. External E10: 531 landmark patients, age 20-75 (groups 1-4), ECOG only 0/1, grade I/II/III plus 230 unknown, BMI 15.06-43.26. Unsupported categories were handled deterministically (age 5→4, ECOG ≥2→impaired binary, grade 4→3, BMI clip; registry counts reported).

## 3. Stage B — External prognostic models and source validation

- **E_COX:** regularized Efron Cox (shared coefficients across two randomized treatment-arm-stratified risk sets; penalizer 0.1; pure NumPy/SciPy). Final frozen raw-scale coefficients on strict common features: `age_group_common`=-0.1117, `ecog_impaired_common`=+0.0393, `grade_ordinal_common`=+0.0245, `grade_unknown_common`=+0.0272, `bmi_common`=-0.0173.
- **E_XGB:** separate fixed accepted XGBoost `survival:cox` model per randomized arm (`max_depth=2`, `eta=0.05`, 100 fixed rounds, `min_child_weight=10`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=10`, seed 0); each arm normalized by its own external training-reference ECDF and combined with equal 0.5/0.5 weights. Prognostic score only, not a causal treatment-effect estimator.
- **Final frozen external models** fitted once on all 531 eligible primary E10 landmark patients and frozen for registry transfer; no registry outcomes influenced external fitting or specification.
- **Source patient-level stratified 5-fold CV (seed 4201, 531 patients / 399 documented progression events):** mean fold overall C-index E_COX 0.502109, E_XGB 0.480451, combined E10 score 0.495489. These near-0.5 external-source results indicate little within-arm prognostic signal from the four strict clinical concepts in PHILA; this is NOT competition trial performance.
- **Site-grouped 20% holdout:** 9 held-out sites, 107 patients, 80 events; overall C-index E_COX 0.501403, E_XGB 0.502705, combined 0.504008. Site identifiers were never used as predictors.
- **Within-arm consistency:** see `reports/m14b_external_model_validation.json` for per-arm CV/holdout C-indices, censoring counts and score diagnostics; treatment arms differ markedly in outcome rates and are never pooled into a causal treatment estimate.
- **Earlier cutoff source CV sensitivity (20240330, same 531 patients / 375 events):** {"E10_PRIMARY_SCORE": 0.5053715199425293, "E_COX": 0.5231782821634084, "E_XGB": 0.4802888952664562}.

## 4. Stage C — Locked 13-row transfer panel

Panel: `REF_K03`, `R_CTRL_COX`, `R_CTRL_XGB`, `E_COX_ONLY`, `E_XGB_ONLY`, `R_PRIOR_COX`, `ENS_R_CTRL_COX20`, `ENS_R_CTRL_XGB20`, `ENS_E_COX20`, `ENS_E_XGB20`, `ENS_R_PRIOR_COX20`, `K03_AUX_REGISTRY`, `K03_AUX_E10`. Transfer candidates: `E_COX_ONLY`, `E_XGB_ONLY`, `ENS_E_COX20`, `ENS_E_XGB20`, `R_PRIOR_COX`, `ENS_R_PRIOR_COX20`, `K03_AUX_E10`; matched controls: `R_CTRL_COX`, `R_CTRL_XGB`, `ENS_R_CTRL_COX20`, `ENS_R_CTRL_XGB20`, `K03_AUX_REGISTRY`.

### Stage C1 — Exploratory screening on five repeat-2027 frozen folds

K03 same-fold reference reconstructed exactly: **0.656512461210** (expected 0.656512461210).

| Candidate | Role | Clean C-index | Δ vs K03 | Δ vs matched control | Nonneg folds vs K03/control | Worst robustness Δ vs K03/control | Worst schedule Δ vs K03 | Stage C1 clean/robust pass |
|---|---|---:|---:|---:|---|---:|---:|---|
| `REF_K03` | reference | 0.656512 | +0.000000 | N/A | 5/N/A | +0.000000/N/A | +0.000000 | N/A (not transfer) |
| `R_CTRL_COX` | registry_only_control | 0.571664 | -0.084848 | N/A | 0/N/A | -0.085309/N/A | -0.083591 | N/A (not transfer) |
| `R_CTRL_XGB` | registry_only_control | 0.557553 | -0.098959 | N/A | 0/N/A | -0.106636/N/A | -0.097702 | N/A (not transfer) |
| `E_COX_ONLY` | transfer_candidate | 0.562282 | -0.094230 | -0.009382 | 0/1 | -0.095852/-0.013124 | -0.092973 | False/False |
| `E_XGB_ONLY` | transfer_candidate | 0.507263 | -0.149249 | -0.050290 | 0/0 | -0.151462/-0.071211 | -0.147992 | False/False |
| `R_PRIOR_COX` | transfer_candidate | 0.571968 | -0.084544 | +0.000304 | 0/2 | -0.084872/+0.000251 | -0.083287 | False/False |
| `ENS_R_CTRL_COX20` | registry_only_control | 0.652335 | -0.004177 | N/A | 2/N/A | -0.004703/N/A | -0.004121 | N/A (not transfer) |
| `ENS_R_CTRL_XGB20` | registry_only_control | 0.652389 | -0.004123 | N/A | 2/N/A | -0.006925/N/A | -0.004779 | N/A (not transfer) |
| `ENS_E_COX20` | transfer_candidate | 0.652949 | -0.003564 | +0.000613 | 0/3 | -0.005015/-0.001545 | -0.004274 | False/False |
| `ENS_E_XGB20` | transfer_candidate | 0.652003 | -0.004510 | -0.000387 | 0/2 | -0.005652/-0.001058 | -0.004912 | False/False |
| `ENS_R_PRIOR_COX20` | transfer_candidate | 0.652076 | -0.004437 | -0.000260 | 2/3 | -0.004636/-0.000488 | -0.004043 | False/False |
| `K03_AUX_REGISTRY` | registry_only_control | 0.650196 | -0.006316 | N/A | 0/N/A | -0.006316/N/A | -0.005785 | N/A (not transfer) |
| `K03_AUX_E10` | transfer_candidate | 0.652803 | -0.003710 | +0.002606 | 1/3 | -0.004315/-0.000221 | -0.003770 | False/False |

Stage C1 passed transfer candidates: **NONE**; Stage C2 activated: **False**.

No locked transfer candidate met either predeclared Stage C1 clean route (clean Δ vs K03 ≥ +0.001, clean Δ vs matched control ≥ +0.001, ≥4/5 nonnegative fold deltas vs each comparator, robustness/schedule guardrails) or robustness route (worst robustness Δ vs K03 ≥ +0.005, positive worst robustness Δ vs matched control, clean deltas vs both ≥ -0.002, schedule guardrails). Stage C2 was therefore explicitly not activated.

### Paired patient-level bootstrap (B=2000, seed=3201, fixed OOF, common patient weights)

Confidence intervals against K03 and each candidate's matched control are reported in `reports/m14b_paired_comparisons.json` (bootstrap frequencies are not posterior probabilities; fixed-OOF resampling excludes refitting/selection uncertainty). Stage C1 coverage: all seven transfer candidates × both comparators; Stage C2 coverage when activated: qualified transfer candidates × both comparators on all 15 folds. Bootstrap replicates valid: 2000/2000 (Stage C1).

### Robustness, schedule and source-transfer diagnostics

- Evaluated all 13 accepted frozen robustness scenarios, 7 accepted schedule stresses, 6 applicable M12C feature-block scenarios (19 robustness guardrail pool) and the validation-only transfer diagnostic scenario, using clean-fitted states and unchanged outcomes on identical folds.
- Source-transfer diagnostics (descriptive only, excluded from routes): common-support counts and unsupported-category handling sensitivity scenario, earlier E10 cutoff sensitivity for Stage C2-evaluated transfer candidates, and treatment-arm prognostic consistency from external source validation. No additional model, weight, horizon, seed or feature search was triggered.
- Earlier-cutoff sensitivity status: `NOT_APPLICABLE_NO_STAGE_C2_SURVIVOR`.

### Complementarity vs K03

Full pair-level complementarity (within-fold Spearman, pair disagreement, recovered/lost/net equivalent pairs, disagreement-pair concordance) is reported in `reports/m14b_complementarity.json` for Stage C1 (all candidates) and Stage C2 when activated.

## 5. Interpretation: genuine external transfer benefit vs alternatives

The locked findings must be read by comparing each transfer candidate against both K03 and its matched registry-only reduced control, while keeping the auxiliary-feature controls (`K03_AUX_REGISTRY`) and ordinary ensemble complementarity separate:
- `E_COX_ONLY`/`E_XGB_ONLY` vs `R_CTRL_COX`/`R_CTRL_XGB` isolate frozen external prognostic information against the same reduced shared representation estimated on registry data.
- `ENS_E_*20` vs `ENS_R_CTRL_*20` isolate adding an external component against adding a registry-only reduced component at the same fixed 20% weight.
- `R_PRIOR_COX` and `ENS_R_PRIOR_COX20` test whether source-estimated coefficients as a weak prior center help beyond the identically regularized zero-centered registry control.
- `K03_AUX_E10` vs `K03_AUX_REGISTRY` isolates appending one frozen external prognostic score to K03 components A/B against appending a registry-derived, strictly inner-fold OOF reduced prognostic score with unchanged component C and equal 1/3 weights.
- Any gain of an ENS_* row over K03 alone cannot be attributed to external data unless it also beats its matched registry-only control; any gain of K03_AUX_E10 over K03 cannot be attributed to external data unless it also beats K03_AUX_REGISTRY.
**Conclusion:** no transfer candidate passed Stage C1 screening against both comparators; therefore no evidence supports external E10 transfer benefit or reduced-feature improvement under the predeclared routes. Negative result recorded; no promotion.

## 6. Runtime, resources, integrity and limitations

- Runtime: total program wall 85.53 s; first complete outer-fold probe 3.84 s; peak process RSS 364188 KiB (~0.35 GiB), below 2 GiB target / 10 GiB hard ceiling; CPU-only, max 4 compute threads policy (XGBoost fixed nthread=2, BLAS/OpenMP capped to 1).
- Resumability: checksum-verified per-fold candidate checkpoints, component-C scenario cache and saved external models under ignored `artifacts/m14b/`; checkpoint files created/loaded recorded in `reports/m14b_runtime_resources.json`.
- Protected evidence integrity PASS: 0 tracked files, 0 raw CSVs, 0 M14A reports and 0 private reference artifacts verified unchanged; no repository-root `submission.csv`.
- Limitations: external E10 cohort is a different population/disease setting (HER2-positive Chinese trial on pyrotinib/placebo plus trastuzumab/docetaxel) with different endpoint censoring rules, sparse longitudinal release and only four defensible common clinical concepts; external source validation shows near-chance discrimination within arms; repeated registry CV is exploratory and dependent; no trial outcomes, test outcomes or combined score are available locally; bootstrap intervals are fixed-OOF summaries, not posterior probabilities; no clinical or causal claim is made.

## 7. Deliverables and evidence paths

- `configs/m14b_external_survival_transfer.json` — SHA-256 `d495b7557f5c293c5981e3ad6f39b8c672b3ba2ff0efbb650e3563e313d1ec7f`
- `reports/M14A_1_semantic_temporal_erratum.md` — SHA-256 `af890ec7f8056aaec91ef45f40ed9da741a41e653d5cfec18c8ab53ad49770f6`
- `reports/m14b_shared_feature_manifest.json` — SHA-256 `9cec905426e286b95da3197f60d460e0525b607d8b8b62f9480fd3ffcf66565a`
- `reports/m14b_external_endpoint_verification.json` — SHA-256 `ebe70203f6215495b68d5fc21ea05b502b7bde9ef3cd8964b5a6617d8f09aa5a`
- `reports/m14b_external_model_validation.json` — SHA-256 `ecc8e9727cede905e38f74ae848ebd3f053e08f48c7cb3968fb56651a05eb0df`
- `reports/m14b_common_support_diagnostics.json` — SHA-256 `67fe3133102ea8a0b15601e0850758ac064671336674828fb41c604b8240488c`
- `reports/m14b_stage_c1_screening.json` — SHA-256 `753a18300c9f6a13ad046d86f6ca09094a4fe0ca441587bd2e5f1871a2b41bf2`
- `reports/m14b_cv_results.json` — SHA-256 `0303ccc3b0152560717e9152a63e99972df6eedadded8bf2130fb5197838bc05`
- `reports/m14b_paired_comparisons.json` — SHA-256 `10e200354863d74205aa7a6ea2221bbcdaad1c2b762cfe3581d71d40042d38cc`
- `reports/m14b_robustness_results.json` — SHA-256 `d2e86d899cf3fb42d6a0d3e4759e7cd0d2004bb395db6bbf11c53801273ea8fb`
- `reports/m14b_complementarity.json` — SHA-256 `0dd8b31d3e2795f9d6d4519c626cd2f96ec2ab5bdd4d0fad212e0af162e585f7`
- `reports/m14b_candidate_comparison.csv` — SHA-256 `537cdbb491e5732032a82647f932e2128522f6898af250be740e885e19cf7209`
- `reports/m14b_runtime_resources.json` — SHA-256 `9b041664ec311c533cea73f06d439601cfeb29ea6337bba8d991020954132745`
- `reports/M14B_external_supervised_survival_transfer.md`

Stop and await Architect review and Owner authorization. Final stop condition: **`M14B_NEGATIVE_SCREENING_RESULT`**.
