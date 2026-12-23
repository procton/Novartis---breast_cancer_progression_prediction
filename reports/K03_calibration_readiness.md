# K03 — Three-Family Survival Ensemble Calibration Readiness Report

**Status: READY_FOR_MANUAL_KAGGLE_EXECUTION** (pending Architect review and Owner manual action; no Kaggle execution or submission was performed by the Executor).

Date: 2026-12-23
Starting accepted M7 checkpoint: `ab03bcc2cb661a1e32278737f254800d61f0da33`
Scope: K03 only. M1–M7 evidence, K01/K02 notebooks/configs, raw 19 CSVs and frozen M3 fingerprints are preserved unchanged; the 172-patient confirmation partition is untouched; no full 1,146-patient refit; no hyperparameter search, augmentation, feature redesign or weight optimization; no Kaggle execution/submission; no M8/M9 work.

## 1. Locked scientific configuration

- **Candidate / ensemble:** `ENS_K02_XGBCOX_RANK` (accepted M7 Stage E ensemble).
- **Components (locked exactly from `configs/m7_domain_generalization.json`, SHA-256 `97c0b02f2e11fced0f992d560adb9c31f9ecaf08ab122ff3ecad512c7d33a697`):**
  - **Component A — `REF_K02_AFT_ECOG_CLEAN`:** `clinical_baseline + ecog` (30 raw features), `clinical_value_focused`, native XGBoost CPU `survival:aft`, `max_depth=2`, `eta=0.05`, `num_boost_round=100`, `min_child_weight=5.0`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `reg_alpha=0.0`, `aft_loss_distribution=normal`, `aft_loss_distribution_scale=1.0`, `tree_method=hist`, `device=cpu`, `seed=0`, `nthread=2`, fixed 100 rounds, no early stopping. Risk = `-predicted_survival_time`; higher = greater progression risk.
  - **Component B — `M7_XGBCOX_ECOG_CLEAN`:** `clinical_baseline + ecog` (30 raw features), `clinical_value_focused`, native XGBoost CPU `survival:cox`, `max_depth=2`, `eta=0.05`, `num_boost_round=100`, `min_child_weight=10.0`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=10.0`, `reg_alpha=0.0`, `tree_method=hist`, `device=cpu`, `seed=0`, `nthread=2`, fixed 100 rounds, no early stopping. Partial-hazard-scale prediction; higher = greater progression risk.
  - **Component C — `M7_RANK_TRANSFER_CLEAN`:** `F_SHARED_TRANSFER_V2` (146 raw features), `clinical_value_focused`, accepted M7 NumPy/SciPy regularized pairwise survival ranking linear model, `l2=1.0`, `max_iter=400`, exact oracle-comparable training pairs with uniform pair weighting; linear risk score, higher = greater progression risk.
- **Ensemble normalization:** each component independently fits its feature/preprocessing/model pipeline on the authorized training partition and emits reference predictions on that same training partition; the accepted M7 `TrainingReferenceECDF` midrank normalizer `F(r) = (number of reference scores below r + 0.5 × number equal to r) / number_reference` is fit only on those reference predictions. Inference component scores are transformed with the frozen reference distributions and averaged with equal weights (1/3 each) using the accepted M7 stacked arithmetic-mean computation. Normalization is never fit on test predictions, outer-validation predictions, validation outcomes or confirmation data. Higher normalized risk means greater progression risk.
- **Production fit:** frozen 974-patient development partition only; 515 events / 459 censored; confirmation 172 untouched; no grid search; fixed component configurations; full 1,146-patient refit not authorized.
- **Configuration file:** `configs/k03_calibration.json` — SHA-256 `70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4`.
- **Frozen development membership fingerprint:** `f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122`.

## 2. Frozen validation verification — exact M7 reproduction

Command: `.venv/bin/python scripts/run_k03_verification.py`
Evidence: `reports/k03_fixed_config_cv.json` and `reports/k03_robustness_results.json` (both `status: PASS`; 15/15 frozen outer folds; 13/13 frozen robustness scenarios).

The verifier checksum-validates every accepted M7 component checkpoint, independently refits all three clean components on all 15 outer-training folds with training-only preprocessing, and recomputes the ensemble from fresh component refits and from accepted M7 checkpoint scenario predictions. Reported numerical tolerances: component prediction/training-reference/fold C-index comparisons `≤1e-12` (observed max abs diff `0.0`), rounded accepted reference values `≤1e-9` (observed exact equality), ensemble fold/scenario C-index comparisons `≤1e-12` (observed max abs diff `0.0`), paired-bootstrap reproduction `≤1e-9` (observed exact equality on all protocol fields).

| Metric | Accepted M7 reference | K03 reproduced | Abs diff |
|---|---:|---:|---:|
| Clean primary mean outer-fold C-index | 0.649927529242 | **0.6499275292421289** | 0.0 |
| Fixed K02 clean primary | 0.642866029254 | 0.642866029254 | 0.0 |
| Delta ensemble − fixed K02 | +0.007061499988 | **+0.007061499987999986** | 0.0 |
| Worst stressed C-index (`S05d_longitudinal_absent`) | 0.642222758886 | **0.6422227588859797** | 0.0 |
| Mean stressed C-index (13 scenarios) | 0.647185483631 | **0.647185483631395** | 0.0 |
| Paired bootstrap vs fixed K02 observed delta | +0.007061499988 | +0.007061499988 | 0.0 |
| Bootstrap 95% CI low | -0.0008208380910566859 | -0.0008208380910566859 | 0.0 |
| Bootstrap 95% CI high | +0.01570538387919652 | +0.01570538387919652 | 0.0 |
| Bootstrap P(Δ>0) | 0.962 | 0.962 | 0.0 |
| Fold count / repeat means (2027/2028/2029) | 15 | 15; 0.656512461210 / 0.650908663028 / 0.642361463488 | 0.0 |
| Fold SD (ddof=1) / range | — | 0.021004403327; 0.623231083845–0.679826954556 | — |
| Pair-count-weighted within-fold sensitivity | — | 0.650063202859 | — |

- **Per-component fresh refit reproduction:** all 3 components × 15 folds complete; prediction max abs diff `0.0`, training-reference max abs diff `0.0`, fold C-index max abs diff `0.0` vs local M7 checkpoints and M7 CV evidence; model-structure fingerprints match checked M7 evidence. Component A/B/C encoded counts across folds vary as recorded in M7; production full-development counts are 39/39/151.
- **Paired bootstrap protocol:** B=2000, valid=2000, skipped degenerate=0, seed=3201, fixed OOF resampling (no refitting/selection), common patient weights across models and repeats; frequencies are not posterior probabilities. Limitations unchanged from M7 (registry development evidence only; repeated folds dependent; not a trial/combined-score estimate).
- **No new model selection** was performed; all component configurations were locked before execution.

## 3. Robustness evaluation (all 13 frozen M7 scenarios)

Both robustness reports are `PASS`: all 15 folds × 13 scenarios evaluated with clean-fitted component pipelines and frozen training-reference normalizers reused unchanged; outcomes unchanged; no stressed preprocessing/normalizer refit; component scenario predictions loaded from checksum-validated accepted M7 local checkpoints and verified against M7 robustness evidence (195 component scenario-folds per component; max abs diff `0.0`).

| Scenario | Ensemble stressed primary | Δ stressed − clean | Predictions identical to clean folds |
|---|---:|---:|---:|
| S01 structural ECG mask | 0.649928 | 0.000000 | 15/15 |
| S02 75% observation retention | 0.643047 | -0.006880 | 0/15 |
| S02 50% observation retention | 0.644059 | -0.005868 | 0/15 |
| S04 unsupported/unseen | 0.649928 | 0.000000 | 15/15 |
| S05a ECG absent | 0.648782 | -0.001146 | 0/15 |
| S05b QoL absent | 0.649363 | -0.000565 | 0/15 |
| S05c ECG+QoL absent | 0.648635 | -0.001292 | 0/15 |
| S05d all longitudinal absent | **0.642223** | **-0.007705** | 0/15 |
| S05e prior history absent | 0.646891 | -0.003037 | 0/15 |
| S03 input ablation | 0.650311 | +0.000384 | 0/15 |
| K01_S_ECOG_DROPOUT | 0.645877 | -0.004050 | 0/15 |
| K01_S_ECOG_BASELINE_ONLY | 0.645710 | -0.004217 | 0/15 |
| K01_S_ECOG_FOLLOWUP_ONLY | 0.648657 | -0.001270 | 0/15 |

- Worst evaluated stress: `S05d_longitudinal_absent` **0.642222758886** (delta `-0.007704770356`), still above fixed K02 aggregate worst-stress reference `0.638227332969` (K02 worst scenario `K01_S_ECOG_BASELINE_ONLY`). Mean stressed primary `0.647185483631`; worst-scenario delta vs fixed K02 remains positive (+0.0040 approximately; compare accepted M7 references directly). All stress results are registry robustness proxies, not measured trial or combined competition performance.
- **Scope/privacy flags:** development patients only; confirmation partition not accessed; outcomes unchanged; stress proxies only; local patient-level predictions/OOF not committed.

## 4. Production fit and local inference

Production fit on the frozen 974-patient development partition completed all three components (total production fit+placeholder inference runtime recorded in fixed CV evidence: ~6.29 s internal; see resources below).

| Component | Raw → encoded (full dev) | Model / convergence | Model fingerprint SHA-256 | Training-reference fingerprint SHA-256 | Reference stats (n; min–max; unique/ties) |
|---|---:|---|---|---|---|
| A `REF_K02_AFT_ECOG_CLEAN` | 30 → 39 | XGBoost `survival:aft`; `completed_fixed_rounds`; 100 rounds; 515 events / 459 censored | `082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6` | `f7e4c4d45ec84c2874047d04c997f035e932a910896fed67e964d114b23fe74a` | 974; -2824.1357 to -54.0282; 918 unique (ties present) |
| B `M7_XGBCOX_ECOG_CLEAN` | 30 → 39 | XGBoost `survival:cox`; `completed_fixed_rounds`; 100 rounds; 515 events / 459 censored | `1728a0f470f50f15451f4e6b72333a9de9c214f6109efa8e4e84b48972b329a7` | `51434583d7f5c18cce428d9be30490d41c10d425203e42c254994946fc67c03e` | 974; 0.3458 to 4.5696; 892 unique (ties present) |
| C `M7_RANK_TRANSFER_CLEAN` | 146 → 151 | Pairwise ranking; `converged` (optimizer_success=true, 14 iterations); `l2=1.0`, `max_iter=400`, 306,938 exact pairs | `da15257c29df2626e76e70b5aca70cd5e0c09beea10745f1f7b051adc1f1a763` | `450c73062846dadab8fe3c3fe4f96d3c9a993faaac20000a377364b90d856a50` | 974; -1.6218 to 1.4294; 974 unique |

- All three component configs were verified against accepted M7 definitions before execution; all training references are finite 974-length vectors; component B reference predictions are strictly positive hazard values; normalizers have reference size 974, `fitted_on_training_only=true`, `monotonic_nondecreasing=true`.
- Encoded training-matrix SHA-256: component A/B `77e81d81699b47b8eade43c64af73ee7efac1028b21c5ac2bdc5e282529531b6`; component C `2aeb3002b78ddbbbceba5a6692fcdba6f4bd97eb6dc09739dfdce19e39003bd3`.
- Development membership fingerprint matches locked M3 value; split fingerprints verified; 172 confirmation patients untouched and never used for fitting, preprocessing, normalization or selection.
- Placeholder 6-row test inference (used only for local contract checks) produced finite normalized ensemble predictions with stats: min `0.2785763175906913`, max `0.9770704996577687`, mean `0.6160164271047227`, unique 6, all in [0,1]. Component normalized ranges (placeholder): A 0.2361–0.9774, B 0.4856–0.9856, C 0.1037–0.9949. These are schema fixtures, never representative of a target population and never used for model selection.
- Submission validation PASS for exact header `USUBJID,prediction`, 16-character lowercase hex IDs preserved as strings, unique/matching dynamic ID set, finite numeric non-Boolean/non-complex predictions, UTF-8, LF line endings, row order matching input, and dynamic `sample_submission.csv` alignment when present.
- Local CLI: `novartis-pfs k03-infer --data-root data --inference-root data --inference-split test --config configs/k03_calibration.json --validation-config configs/m3_validation.json --output artifacts/k03/local_submission.csv` (local output remains ignored/not committed).

## 5. Human-readable K03 notebook and provenance

- Path: **`notebooks/k03_three_family_ensemble.ipynb`** — SHA-256 **`94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421`**, 492,643 bytes, **52 cells (11 Markdown, 41 plain-Python code cells)**, code-only with no stored outputs/execution counts.
- Nine documented sections: Configuration and imports; Data loading and validation; Feature engineering for three component spaces; Frozen development partition reconstruction; Training-only preprocessing; Three-component ensemble model training; Test inference and ECDF normalization; Submission generation and validation; Aggregate execution summary.
- Generated deterministically from authoritative local repository source via `src/novartis_pfs/deployment/k03_source_export.py` + `k03_notebook.py`: **231 emitted authoritative definitions from 12 local source files** (232 original definitions minus one identical `ID_PATTERN` deduplication; alias `m4_feature_manifest = feature_manifest` resolved; 6,991 source definition lines). This includes the complete generic M5 feature-factory closure required for `F_SHARED_TRANSFER_V2`, the accepted M6 AFT/pairwise-ranking implementations, the accepted M6 XGBoost Cox implementation, accepted `TrainingReferenceECDF`, and the K03 production/inference pipeline exported verbatim with `from __future__ import annotations`. Each definition carries readable origin comments (source file/line range, symbol/kind, definition SHA-256).
- Per permanent K01.2 architecture, prohibited mechanisms are absent and regression-tested: no Base64/compressed/encoded source payloads, no embedded ZIP/modules, no runtime module extraction/reconstruction, no dynamic `exec()`/`eval()` of source strings, no obfuscated Python, no runtime imports from the local project repository, and no runtime dependency-install commands or custom dependency bundles.
- **Explicit K03 dependency diagnostics (per K03 prompt):** Section 1 contains a direct-import cell (`numpy`, `pandas`, `scipy`, `xgboost`) followed by an informational diagnostics cell printing four `DEPENDENCY_DIAGNOSTIC` lines covering distribution/module availability (`find_spec`), installed distribution version (`importlib.metadata`), loaded module version, and pinned version for `numpy`/`pandas`/`scipy`/`xgboost-cpu`. It performs no installation, no network access, and no version-mismatch enforcement/warning. This deliberate K03 requirement is documented in the offline dependency report; K01/K02 notebooks remain unchanged.
- Provenance manifest: `reports/k03_notebook_provenance.json` — SHA-256 **`c7ff8a0de8f9f390455f2bafa84048363adcf17e00d49ec55132cf72220631b1`**, schema `k03-notebook-provenance-v1`, recording starting repository commit/checkpoint `ab03bcc2cb661a1e32278737f254800d61f0da33`, locked config path/SHA-256, M3 validation config SHA-256, notebook SHA-256/size/cell counts, section/cell mappings, generated adapter cells, every source definition's file/line/hash/symbols/cell mapping/dependencies, source-payload policy scan, dynamic-inference contract, embedded-data policy and runtime dependency manifest. Every source file/definition hash and verbatim cell inclusion verified against the repository.
- Kaggle environment contract: default data root `/kaggle/input/competitions/novartis-breastcancer` (structure identical to local `data/`), configurable local overrides `K03_DATA_ROOT`/`K03_INFERENCE_ROOT`/`K03_INFERENCE_SPLIT`/`K03_SUBMISSION_PATH`, dynamic test cohort loading (no hardcoded count/IDs), exact ID strings, output `/kaggle/working/submission.csv`; internet prohibited; dependencies configured in Kaggle "Install dependencies": `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `xgboost-cpu==3.5.0`; CPU execution; no additional dependencies. No raw records, patient identifiers, OOF predictions, precomputed test predictions or credentials/tokens are embedded.

## 6. Local-notebook parity, row-order and batch-composition verification

Evidence: `reports/k03_local_notebook_parity.json` — schema `k03-local-notebook-parity-v1`, **status PASS**.
Command: `.venv/bin/python scripts/verify_k03_parity.py`

- **Training membership:** 974 development patients exact fingerprint equal; 172 confirmation untouched; split fingerprints verified; target counts 515 events/459 censored equal.
- **Main 6-row placeholder comparison (local pipeline vs generated notebook):**
  - For every component A/B/C independently: raw feature names/order equal, missingness masks equal, raw values max abs diff **0.0**; encoded feature names/order equal, missingness equal, encoded values max abs diff **0.0**; model params and diagnostics equal; model-structure fingerprint equal; training-reference score fingerprint/stats equal; normalizer reference distribution exact (`0.0`); inference raw/encoded feature values exact (`0.0`); raw component predictions exact (`0.0`) with identical ranks; ECDF-normalized component predictions exact (`0.0`) with identical ranks and finite values in [0,1].
  - Final ensemble predictions max abs diff **0.0**, identical ranks, Spearman 1.0, finite and in [0,1]; submission ID order equal; file predictions diff `0.0`; both submission validations PASS.
- **Synthetic 37-row dynamic cohort** (mixed `STUDYTYPE`, unseen categories, missing ECOG patients, duplicate ECOG keys, missing optional measurements, extra target columns ignored, dynamic sample submission): all component and ensemble parity checks PASS, prediction max abs diff **0.0** (local and file), identical ranks/Spearman approximately 1.0, row order preserved, all 37 submissions valid, notebook training membership/model/ref fingerprints equal.
- **Row-order invariance:** permuted 37-row fixture and separately reversed row order with independently shuffled supplementary tables; every component raw/encoded/raw-pred/ECDF-normalized prediction and final ensemble prediction for the same patient ID max abs diff **0.0** across row orders for both local and notebook; submission order matches each permuted/reversed input; local-vs-notebook exact on both; component alignment by `USUBJID` verified.
- **Batch-size and batch-composition invariance:** deterministic subsets of sizes 1, 5, 11 (and a non-contiguous 8-row subset in tests) produced per-patient component and ensemble predictions max abs diff **0.0** vs the full 37-row cohort; an additional 11-row subset executed through the notebook also matched local exactly (max abs diff `0.0`) with correct submission order.
- **Deterministic regeneration:** regenerated notebook bytes SHA-256 equals committed notebook; provenance source definitions match repository hashes and mapped cells verbatim.
- Notebook stdout is aggregate-only (338 lines; contains locked candidate ID and 4 dependency diagnostic lines; no patient identifiers or prediction rows).

## 7. Tests and measured local resources

- K03-specific tests (`tests/test_k03_support.py`, `tests/test_k03_notebook_evidence.py`): **13 passed, 0 failed, 0 skipped** in 37.97 s pytest time (GNU wall 38.43 s; max RSS 219,996 KiB). Coverage includes config locks vs accepted M7/K02 and mutation rejection; ECDF ties/out-of-range/constant/constant-reference/finite behavior; production fit semantics for all three components; dynamic cohort sizes 1/3/17/37; row-order invariance; non-contiguous and contiguous batch-composition invariance; component alignment by patient ID; empty tables/missing ECOG/unseen categories/duplicate IDs; normalized submission contract and Boolean/complex/non-finite rejection; CLI inference; fixed-CV and all-13-scenario evidence checks; notebook readable-source policy/dependency diagnostics/version diagnostics/provenance/deterministic regeneration; full parity evidence; actual notebook execution on a dynamic fixture; absence of patient IDs; frozen M1–M7/K01/K02/raw/M3 preservation.
- Full regression test command `.venv/bin/python -m pytest -q`: **173 passed, 0 failed, 0 skipped** in 98.68 s pytest time (GNU wall 99.10 s; max RSS 245,336 KiB), including all prior M1–M7/K01/K02 regressions and the 13 new K03 tests (one legacy M7 assertion was updated to allow the separately authorized K03 notebook alongside unchanged K01/K02 notebooks; M7 evidence/configs unchanged).
- Measured local resources (CPU-only; actual Kaggle runtime unmeasured): verification script 36.37 s wall / 254,984 KiB max RSS (internal fixed-verification wall 35.37 s; production fit+placeholder inference 6.29 s); notebook generation 1.29 s / 161,500 KiB; parity script 32.11 s / 229,848 KiB (includes multiple notebook executions for main/synthetic/row-order/batch checks); local `k03-infer` CLI 6.87 s / 188,068 KiB.

## 8. Integrity, preservation and limitations

- Starting accepted checkpoint `ab03bcc2cb661a1e32278737f254800d61f0da33`; accepted M1–M7 evidence, M7 config SHA `97c0b02f...`, K01/K02 notebooks/configs and K02 evidence hashes verified unchanged; 19/19 raw CSV SHA-256 values verified against `reports/m1_raw_data_manifest.json`; M3 manifest SHA `a6828e4b...` and M3 config SHA `7b0e2f79...` unchanged; confirmation 172 untouched and never evaluated.
- No real patient identifiers in committed K03 config, notebook, reports or docs (all 1,152 train/test IDs scanned absent). No patient-level OOF/precomputed predictions committed; no submission file committed.
- **Limitations:** local validation is registry-only; trial outcomes are unavailable, so no trial or combined leaderboard score is estimated and robustness scenarios are predeclared registry proxies only. The synthetic fixtures (6-row placeholders and generated 37-row cohort) are not representative of any target population and are excluded from model selection/distribution claims. The accepted M7 ensemble improvement over fixed K02 has a bootstrap CI crossing zero at development level (`[-0.000821, +0.015705]`), so K03 is an exploratory calibration, not automatic promotion; K01 remains the verified deployment champion. Actual Kaggle environment (dependency availability, runtime, memory) remains unverified until Owner manual execution.
- **No Kaggle execution or submission** was performed by the Executor; no M8/M9 advance.

## 9. Exact Owner instructions for manual Kaggle execution

1. Open Kaggle, create/import the code-only notebook from `notebooks/k03_three_family_ensemble.ipynb` (commit recorded with this milestone). Do **not** run/submit automatically; internet access must be disabled.
2. In **Notebook Settings → Install dependencies**, configure exactly:
   ```text
   numpy==2.5.5
   pandas==2.3.3
   scipy==1.18.1
   xgboost-cpu==3.5.0
   ```
   No custom wheelhouse or offline bundle is needed; the notebook performs no runtime installation.
3. Attach the competition data at `/kaggle/input/competitions/novartis-breastcancer` (same structure as local `data/`: `train.csv`, `test.csv`, `train/` and `test/` each with the eight tables). Select a CPU runtime.
4. Run all cells top to bottom. Confirm:
   - Section 1 imports succeed and four `DEPENDENCY_DIAGNOSTIC` lines report available modules/distributions (`numpy` 2.5.5, `pandas` 2.3.3, `scipy` 1.18.1, `xgboost` 3.5.0 via `xgboost-cpu`).
   - Final aggregate summary reports `candidate_id=ENS_K02_XGBCOX_RANK`, 974 development patients / 172 untouched confirmation (not accessed), 515 events / 459 censored, components A/B 30 raw / 39 encoded and C 146 raw / 151 encoded, equal 1/3 weights, training-reference ECDF midrank normalization, A/B `completed_fixed_rounds` and C `converged`, finite normalized ensemble predictions in [0,1], and dynamic submission validation flags `ids_match_test=true`, `predictions_finite_numeric=true`.
   - `/kaggle/working/submission.csv` exists with header exactly `USUBJID,prediction`, one row per dynamic `test.csv` patient, no missing/duplicate/extra IDs, finite predictions.
5. Stop and report any dependency, validation or execution error; do not install packages at runtime, change the model/components/weights/normalization, or use public leaderboard feedback for tuning. Do not modify the notebook logic. If successful, submit manually within Kaggle limits (≤3/day; ≤2 final submissions). K03 is exploratory; K01 remains verified deployment champion.
6. Record submission date, submission score/leaderboard rank (if any), and environment outcome as supplementary external evidence only; never tune against public score and never decompose the combined leaderboard score into trial/registry claims.

## 10. Evidence paths and hashes

- `configs/k03_calibration.json` — `70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4`
- `notebooks/k03_three_family_ensemble.ipynb` — `94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421`
- `reports/k03_notebook_provenance.json` — `c7ff8a0de8f9f390455f2bafa84048363adcf17e00d49ec55132cf72220631b1`
- `reports/k03_fixed_config_cv.json` — `d76f329531ffbf1bdd511b07e8664490ec2dfde199dbb5c673713d70ed002e5b`
- `reports/k03_robustness_results.json` — `cfea3b8e8bce864725ecf069c33ed35475dc181686ddd91a9ae080fe37c5e63e`
- `reports/k03_local_notebook_parity.json` — `70e280220170a1202ef9b1f518875600c69a6fe236fc2fa2514231d1dfc3b107`
- `reports/K03_offline_dependency_report.md`
- Code: `src/novartis_pfs/deployment/k03_pipeline.py`, `k03_verification.py`, `k03_source_export.py`, `k03_notebook.py`, `k03_parity.py`; scripts `scripts/run_k03_verification.py`, `generate_k03_notebook.py`, `verify_k03_parity.py`; tests `tests/test_k03_support.py`, `tests/test_k03_notebook_evidence.py`; CLI `novartis-pfs k03-infer`.
