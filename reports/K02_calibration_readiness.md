# K02 — XGBoost AFT Calibration Readiness Report

**Status: READY_FOR_MANUAL_KAGGLE_EXECUTION** (pending Architect review and Owner manual action; no Kaggle execution or submission was performed by the Executor).

Date: 2026-12-22 (finalized locally 2026-12-23)
Starting accepted M6 checkpoint: `3a44841ddb71db028fb52d0e19cbd43dce128482`
Scope: K02 only. K01 configuration/notebook/reproducibility artifacts and M6 evidence are preserved unchanged; confirmation partition untouched; no trial-specific supervised model; no Kaggle notebook execution/submission; no M7 advance.

## 1. Locked candidate and configuration

- **Candidate:** `C1_AFT_XGB_ECOG`, frozen M6 inner-CV configuration `aft_d2_eta0.05_n100` (selected by M6 inner CV in **10/15** outer folds; the other 5 selected `aft_d3_eta0.05_n120`).
- **Feature blocks:** `clinical_baseline` + `ecog` (30 raw features; 39 encoded features on the frozen 974-patient development fit).
- **Preprocessing policy:** `clinical_value_focused`; no generic longitudinal missingness indicators; no acquisition-sensitive features.
- **Model family / library:** native XGBoost CPU `survival:aft` (`xgboost-cpu==3.5.0`); only the authoritative M6 `FittedXGBoostAFTModel`/`fit_xgboost_aft_model` wrapper is used.
- **Locked configuration parameters (verified exactly against accepted M6 `configs/m6_advanced_survival_modeling.json`, SHA-256 `69b7df8bd98a82866846ae664f9ea5c03ced05565bfd209f985f1f39529bf3bb`):**
  - `objective=survival:aft`, `aft_loss_distribution=normal`, `aft_loss_distribution_scale=1.0`
  - `max_depth=2`, `eta=0.05`, `num_boost_round=100`, `min_child_weight=5.0`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `reg_alpha=0.0`
  - `tree_method=hist`, `device=cpu`, `seed=0`, `nthread=2`, `verbosity=0`
  - fixed training budget, **no early stopping**.
- **Target semantics:** post-landmark time `tau = PROGRESSDAY - 99`; observed progression uses `label_lower_bound=label_upper_bound=tau`; right-censored uses `label_lower_bound=tau`, `label_upper_bound=+inf`. Verified across all folds: 974 development patients, 515 events, 459 censored; `tau` range 1.0–2416.0; observed lower=upper=tau; censored lower=tau and upper=+inf.
- **Prediction semantics:** `prediction = -predicted_survival_time`; higher prediction means greater progression risk. Predictions are finite numeric values and **may be negative** (all local production and fold predictions are negative); positivity is NOT required and is not enforced. Boolean/complex/non-finite values remain rejected.
- **Configuration file:** `configs/k02_calibration.json` — SHA-256 `abd2974e01620c549d9ef536d6a8b607a7936a4ee72af597749ae7be6ccc650d`.
- **Production fit:** frozen 974-patient development partition only; fresh development-only preprocessing fit and model fit; `grid_search=false`; confirmation partition 172 untouched; full 1,146-patient refit deferred/not authorized.
- **K01 reference:** fixed K01 primary `0.628566167345`; K01 worst evaluated stress reference `0.620932570469` (exact recomputed `0.6209325704686913`, scenario `K01_S_ECOG_BASELINE_ONLY`). K01 notebook/config hashes unchanged (`7c64c497...`, `3c86388f...`).

## 2. Fixed-configuration repeated CV verification

Command: `.venv/bin/python scripts/run_k02_verification.py`  
Evidence: `reports/k02_fixed_config_cv.json` — SHA-256 `f0f1101f76f09c430a4df0a5bf144d938715d5d4c28405e8a75c2e6e6c113698`.

| Metric | Value |
|---|---:|
| Locked candidate/config | `C1_AFT_XGB_ECOG` / `aft_d2_eta0.05_n100` |
| Outer folds | **15/15 complete** (3 repeats × 5 folds) |
| Primary mean outer-fold C-index | **0.642866029254** |
| Pair-count-weighted within-fold sensitivity | 0.642928362828 |
| Fold SD (ddof=1) | 0.023462587688 |
| Fold range | 0.604253578732 – 0.683168731168 |
| Repeat means (2027 / 2028 / 2029) | 0.642550032836 / 0.648851994707 / 0.637196060219 |
| Fixed K01 recomputed primary | 0.628566167345 (locked reference difference ≤ 1e-12; PASS) |
| Fixed K02 − fixed K01 | **+0.014299861909** |
| M6 nested C1 primary reference | 0.639916980237 (difference ≤ 1e-9; PASS) |
| Fixed K02 − M6 nested C1 | **+0.002949049017** |
| M6 nested C1 − fixed K01 | +0.011350812892 |
| Encoded feature counts | 36–39 across folds (39 on full development fit) |
| Runtime/completion | all 15 folds completed; 0 invalid predictions; 0 failed fits; 0 bad-round fits; no warnings; median fold fit/selection 0.149 s, max 0.199 s |

**M6 consistency:** In the 10/15 folds where M6 inner CV selected the same locked configuration `aft_d2_eta0.05_n100`, fixed K02 predictions match the accepted M6 checkpoint predictions **exactly** (max abs diff `0.0`). In the other 5 folds M6 used `aft_d3_eta0.05_n120`, so predictions differ as expected. This verifies exact reuse of the authoritative M6 model implementation, feature construction, preprocessing and target bounds.

**Paired fixed-OOF bootstrap (B=2000, valid=2000, seed=3201, common patient weights; frequencies are not posterior probabilities):**

| Comparison (candidate − champion) | Observed paired delta | 95% bootstrap CI | P(Δ>0) |
|---|---:|---|---:|
| Fixed K02 − fixed K01 | **+0.014299861909** | [-0.000558316350, +0.028735663229] | 0.9705 |
| Fixed K02 − M6 nested C1 | **+0.002949049017** | [+0.000204697030, +0.005761996733] | 0.9805 |
| M6 nested C1 − fixed K01 | +0.011350812892 | [-0.004119493010, +0.026219422526] | 0.9235 |

**Fixed-configuration clean readiness gate:** **PASS** — clean fixed K02 primary `0.642866029254` improves on fixed K01 `0.628566167345` by `+0.014299861909`; all 15 folds complete; no invalid predictions or failed fits; target bounds verified across all folds. This is a deployment heuristic and registry development evidence only, not a statistical guarantee or official combined competition score.

## 3. Fixed-configuration robustness evaluation (all 13 frozen M6 scenarios)

Evidence: `reports/k02_robustness_results.json` — SHA-256 `83e9e29c17ed1ae82aabe759deab95bafb22f7341f5bf8c2649c5e92e5b0a802`.  
Both exact fixed models (K02 `C1_AFT_XGB_ECOG` config `aft_d2_eta0.05_n100`, and K01 fixed Ridge Cox `penalizer=0.1`, `l1_ratio=0.0`) were recomputed on identical frozen folds with clean-fitted outer-training preprocessing/model reused unchanged on held-out validation perturbations; outcomes unchanged; no stressed preprocessing refit. Recomputed fixed K01 robustness matches accepted M6 `m6_robustness_results.json` K01 fixed reference with maximum abs diff `1.11e-16`.

| Scenario | K02 fixed stressed primary | K02 clean delta | K01 fixed stressed primary | K02 − fixed K01 |
|---|---:|---:|---:|---:|
| S01 structural ECG mask | 0.642866 | 0.000000 | 0.628566 | +0.014300 |
| S02 75% observation retention | 0.638938 | -0.003928 | 0.621714 | +0.017224 |
| S02 50% observation retention | 0.640354 | -0.002512 | 0.623982 | +0.016372 |
| S04 unsupported/unseen | 0.642866 | 0.000000 | 0.628566 | +0.014300 |
| S05a ECG absent | 0.642866 | 0.000000 | 0.628566 | +0.014300 |
| S05b QoL absent | 0.642866 | 0.000000 | 0.628566 | +0.014300 |
| S05c ECG+QoL absent | 0.642866 | 0.000000 | 0.628566 | +0.014300 |
| S05d all longitudinal absent | 0.638428 | -0.004438 | 0.621791 | +0.016636 |
| S05e prior history absent | 0.642866 | 0.000000 | 0.628566 | +0.014300 |
| S03 input ablation | 0.642866 | 0.000000 | 0.628566 | +0.014300 |
| K01_S_ECOG_DROPOUT | 0.638428 | -0.004438 | 0.621791 | +0.016636 |
| K01_S_ECOG_BASELINE_ONLY | **0.638227** | -0.004639 | **0.620933** | +0.017295 |
| K01_S_ECOG_FOLLOWUP_ONLY | 0.640768 | -0.002098 | 0.628545 | +0.012222 |

- **Worst evaluated stress:** K02 `K01_S_ECOG_BASELINE_ONLY` **0.638227332969** (worst-stress drop `-0.004638696286`). K01 worst stress: `K01_S_ECOG_BASELINE_ONLY` **0.620932570469** (exact recomputed `0.6209325704686913`).
- **Worst-stress guardrail:** K02 `0.638227332969` ≥ K01 aggregate worst-stress reference `0.620932570469` by `+0.017294762500` → **PASS**.
- **Scenario tradeoffs:** K02 exceeds fixed K01 in **all 13/13** scenarios; no adverse scenario-specific tradeoffs (`negative K02−K01 deltas = []`); worst relative scenario is `K01_S_ECOG_FOLLOWUP_ONLY` with K02 advantage `+0.012222476964`. No material adverse scenario below the predeclared reporting threshold `-0.005`.
- **Completion/integrity:** all 15 folds × 13 scenarios × both models complete; 0 invalid predictions; 0 failed fits; all target bounds valid; outcomes unchanged; no stressed preprocessing refits; S01/S04/S05a-c/S05e/S03 predictions identical on 15/15 folds as required; S03 input ablation delta 0 for both models and both have no acquisition-sensitive raw/encoded features.
- **Overall robustness guardrail status:** **PASS**.

## 4. Provisional readiness guardrail summary

| Guardrail | Criterion | Observed | Status |
|---|---|---|---:|
| Clean fixed-config CV improves on K01 | K02 fixed primary > K01 fixed reference `0.628566167345` | `0.642866029254` (`+0.014299861909`) | **PASS** |
| Worst stress not below K01 worst-stress reference | K02 worst stressed primary ≥ `0.620932570469` | `0.638227332969` (`+0.017294762500`) | **PASS** |
| No invalid predictions / leakage / failed fits | finite predictions, completed fits, all folds complete, confirmation untouched | 0 invalid; 0 failed; 15/15 folds; 172 confirmation untouched | **PASS** |
| Scenario tradeoffs | Investigate/report materially adverse scenario-specific tradeoffs | K02 > K01 in 13/13 scenarios; none adverse | **PASS** |
| Overall scientific/readiness checks | All above | — | **READY_FOR_MANUAL_KAGGLE_EXECUTION** |

These are deployment heuristics only, not statistical guarantees or official competition thresholds. Registry development results are not estimates of combined trial/registry competition score.

## 5. Authoritative local pipeline, production fit and inference

- Implemented `src/novartis_pfs/deployment/k02_pipeline.py` using authoritative shared M5 feature construction (`clinical_baseline + ecog`), `clinical_value_focused` preprocessing and M6 `fit_xgboost_aft_model`; no duplicated model logic in the notebook.
- Production fit on frozen development partition: 974 patients, 30 raw features, 39 encoded features, 515 events/459 censored, objective `survival:aft`, 100 boosted rounds, `completed_fixed_rounds`, fixed parameters verified, deterministic booster structure SHA-256 `082de1fdd83ef7eadcfcea20608b9d9f7a5799e3d0caf024fba0959a762749b6`, encoded training matrix SHA-256 `aef94b18ceaada79aa992168fa8e218204db6e47bde1a6150e3e6f24fe054143`.
- Target bounds helper verifies observed lower=upper=tau and right-censored lower=tau, upper=+inf; all production/fold checks PASS.
- Local inference CLI: `novartis-pfs k02-infer --data-root data --inference-root data --inference-split test --config configs/k02_calibration.json --validation-config configs/m3_validation.json --output artifacts/k02/local_submission.csv`.
- Local dry run on the six provided schema-placeholder rows produced a validated UTF-8 `USUBJID,prediction` file with 6 finite negative predictions and exact ID order; output remains under ignored `artifacts/k02/` and is not committed. Negative values are valid and preserved (no positivity enforcement).
- Submission validation strictly enforces exact header, 16-character lowercase hex ID strings, unique/matching ID set, finite numeric non-Boolean/non-complex predictions (negative/zero/positive allowed), UTF-8 CSV, and dynamic `sample_submission.csv` alignment when present.

## 6. Human-readable K02 notebook and provenance

- Path: **`notebooks/k02_xgb_aft_ecog.ipynb`** — SHA-256 **`589375af9602de014bd8bad66b64fe6989c0cf55200630e818924a38f46184ef`**, 322,644 bytes, **41 cells (11 Markdown, 30 plain-Python code cells)**, code-only with no stored outputs/execution counts.
- Nine documented sections: Configuration and imports; Data loading and validation; Feature engineering; Frozen development partition reconstruction; Fold-verified preprocessing; XGBoost AFT model training; Test inference; Submission generation and validation; Aggregate execution summary.
- Generated deterministically from authoritative local repository source via `src/novartis_pfs/deployment/k02_source_export.py` + `k02_notebook.py`: **186 emitted authoritative definitions from 11 local source files** (187 original minus 1 identical `ID_PATTERN` deduplication; alias `m4_feature_manifest = feature_manifest`; 4,593 source lines). Each cell has readable origin comments (source file/line range, symbol/kind, definition SHA-256); no compressed/encoded payloads, embedded ZIP/modules, runtime module reconstruction, dynamic `exec()`/`eval()` of source, obfuscated Python, runtime local-project imports, or runtime install/wheelhouse logic.
- Provenance manifest: `reports/k02_notebook_provenance.json` — SHA-256 **`be7822ba67a388be73191352e2e5cb255e760b8e6683e79933409d53a9ccc8a0`**, schema `k02-notebook-provenance-v2`, recording starting repository commit `3a44841ddb71db028fb52d0e19cbd43dce128482`, scientific starting checkpoint, locked config path/SHA-256, M3 validation config SHA-256, notebook SHA-256/size/cell counts, section/cell mappings, generated adapter cells, every source definition's source file/line range/hash/symbols/dependencies/cell mapping, and policy scan. Every source file/definition hash and verbatim cell inclusion verified.
- Kaggle environment preserved: default data root `/kaggle/input/competitions/novartis-breastcancer`, configurable local overrides `K02_DATA_ROOT`/`K02_INFERENCE_ROOT`/`K02_INFERENCE_SPLIT`/`K02_SUBMISSION_PATH`, dynamic test cohort loading, exact ID strings, no fixed cohort size assumptions, output `/kaggle/working/submission.csv`; internet prohibited; dependencies installed through Kaggle "Install dependencies" (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `xgboost-cpu==3.5.0`); direct imports in Section 1 without version checks/diagnostics section; no runtime pip/wheelhouse; no lifelines or scikit-survival; CPU execution for initial calibration equivalence.
- No raw records, patient identifiers, OOF predictions, precomputed test predictions, credentials/tokens embedded.

## 7. Local-notebook parity verification

Evidence: `reports/k02_local_notebook_parity.json` — SHA-256 **`d4cefe68785df02fc611f24a06dad2bbf5f946628ee335eb8a1f3368114da52e`**, schema `k02-local-notebook-parity-v1`, **status PASS**.

Command: `.venv/bin/python scripts/verify_k02_parity.py`  
Comparison: authoritative local K02 pipeline vs generated K02 notebook on identical training data and inference inputs, plus 37-row dynamic synthetic cohort.

- **Training membership:** 974 development patients exact membership fingerprint `f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122` equal; confirmation 172 untouched; split fingerprints verified; target counts 515 events/459 censored equal.
- **Raw features:** names/order equal, missingness masks equal, values max abs diff **0.0** (exact), 30 features.
- **Encoded features:** names/order equal, missingness masks equal, values max abs diff **0.0** (tolerance 1e-12), 39 features.
- **AFT target bounds:** exact equality of bound summaries; both observed lower=upper=tau and right-censored lower=tau/upper=+inf; offset 99.0 days; 515 events/459 censored.
- **Model:** objective `survival:aft`, all locked parameters equal, booster rounds 100 equal, model structure SHA-256 equal, convergence `completed_fixed_rounds`, no early stopping.
- **Inference/predictions:** 6-row placeholder fixture; inference raw/encoded features exact (max abs diff 0.0); prediction max abs diff **0.0**, ranks identical, Spearman 1.0, all 6 predictions finite negative values accepted as valid; submission max abs diff 0.0 and ID order equal.
- **Synthetic 37-row fixture** (mixed STUDYTYPE, unseen categories, missing ECOG patients, duplicate ECOG keys, missing optional measurements, extra target columns ignored, dynamic sample submission): local vs notebook outputs identical ID order (37 rows), prediction max abs diff **0.0**, ranks identical, file prediction diff **0.0**, all 37 finite negative predictions accepted, submission validations PASS, dynamic sample submission alignment PASS.
- **Deterministic notebook regeneration:** PASS (regenerated bytes SHA-256 equals committed notebook `589375af...`); provenance source definitions match repository and mapped cells verbatim.
- Notebook stdout is aggregate-only (133 lines; contains locked candidate id; no patient identifiers or prediction rows).

## 8. Tests and measured resources

- Full test command: `.venv/bin/python -m pytest -q` → **148 passed, 0 failed, 0 skipped** in 42.55 s pytest time (GNU time wall 42.89 s; max RSS 233,780 KiB). Includes all prior M1–M6/K01 regressions plus K02 support tests (dynamic cohorts 1/3/17/137, mixed STUDYTYPE, missing/empty tables, unseen categories, duplicate keys, row-order invariance, invalid IDs, submission contract with negative values allowed and Boolean/complex/non-finite rejection, target bound semantics, CLI) and K02 evidence tests (fixed CV, robustness, notebook provenance/policy/deterministic regeneration, parity, actual notebook execution on dynamic fixture, no patient IDs).
- Notebook generation: 1.15 s wall / 160,440 KiB max RSS.
- Verification script (fixed CV + all 13 robustness scenarios for both models): 51.64 s wall / 240,820 KiB max RSS; internal fixed CV wall 7.96 s; K02 15-fold fit/selection total 2.31 s (median 0.149 s, max 0.199 s); K01 recomputation total 2.00 s; robustness internal wall 42.81 s.
- Local-vs-notebook parity (two notebook executions + local pipeline + synthetic): 3.78 s wall / 192,304 KiB max RSS.
- Local `k02-infer` CLI dry run: 1.76 s wall / 171,216 KiB max RSS.
- All execution local CPU-only; actual Kaggle runtime unmeasured.

## 9. Integrity and preservation checks

- Starting accepted checkpoint `3a44841ddb71db028fb52d0e19cbd43dce128482`; M6 config SHA `69b7df8b...` unchanged; M6 evidence/report preserved; M3 manifest `a6828e4b...` and M3 config `7b0e2f79...` unchanged; 19/19 raw CSV SHA-256 fingerprints unchanged; confirmation partition 172 untouched and never used for fitting/preprocessing/selection/evaluation.
- K01 notebook `notebooks/k01_ecog_calibration.ipynb` SHA-256 `7c64c497...` and K01 config `configs/k01_calibration.json` SHA-256 `3c86388f...` unchanged; K01/M6 reproducibility artifacts preserved.
- No patient identifiers in K02 notebook/config/aggregate reports (all 1,152 train/test IDs scanned absent); patient-level K02 OOF predictions only under ignored `artifacts/k02/` and not committed.
- No new Kaggle notebook execution or submission; no M7 work.

## 10. Evidence hashes and paths

- `configs/k02_calibration.json` — `abd2974e01620c549d9ef536d6a8b607a7936a4ee72af597749ae7be6ccc650d`
- `notebooks/k02_xgb_aft_ecog.ipynb` — `589375af9602de014bd8bad66b64fe6989c0cf55200630e818924a38f46184ef`
- `reports/k02_notebook_provenance.json` — `be7822ba67a388be73191352e2e5cb255e760b8e6683e79933409d53a9ccc8a0`
- `reports/k02_fixed_config_cv.json` — `f0f1101f76f09c430a4df0a5bf144d938715d5d4c28405e8a75c2e6e6c113698`
- `reports/k02_robustness_results.json` — `83e9e29c17ed1ae82aabe759deab95bafb22f7341f5bf8c2649c5e92e5b0a802`
- `reports/k02_local_notebook_parity.json` — `d4cefe68785df02fc611f24a06dad2bbf5f946628ee335eb8a1f3368114da52e`
- `reports/K02_offline_dependency_report.md` — runtime requirements and Kaggle compatibility notes
- Code: `src/novartis_pfs/deployment/k02_pipeline.py`, `k02_source_export.py`, `k02_notebook.py`, `k02_verification.py`, `k02_parity.py`; scripts `scripts/run_k02_verification.py`, `scripts/generate_k02_notebook.py`, `scripts/verify_k02_parity.py`; tests `tests/test_k02_support.py`, `tests/test_k02_notebook_evidence.py`; CLI `novartis-pfs k02-infer`.

## 11. Owner execution instructions (manual; do not auto-submit)

### Local pre-flight (already executed by Executor; optional Owner re-check)

```bash
.venv/bin/novartis-pfs k02-infer \
  --data-root data --inference-root data --inference-split test \
  --config configs/k02_calibration.json \
  --validation-config configs/m3_validation.json \
  --output artifacts/k02/local_submission.csv
.venv/bin/python scripts/run_k02_verification.py
.venv/bin/python scripts/generate_k02_notebook.py
.venv/bin/python scripts/verify_k02_parity.py
.venv/bin/python -m pytest -q
```

### Manual Kaggle execution (Owner only; do not auto-submit)

1. Import `notebooks/k02_xgb_aft_ecog.ipynb` as a new Kaggle notebook (code-only; do not upload local artifacts, OOF files, fitted models, checkpoints or local submissions).
2. Attach the competition data at `/kaggle/input/competitions/novartis-breastcancer` (directory structure identical to local `data/`). Select a CPU runtime with internet disabled. The notebook defaults to this path; local overrides are `K02_DATA_ROOT`, optional `K02_INFERENCE_ROOT`, `K02_INFERENCE_SPLIT`, `K02_SUBMISSION_PATH`.
3. In Kaggle Notebook Settings → **Install dependencies**, configure `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `xgboost-cpu==3.5.0`. Select a CPU runtime (x86_64 Linux/Windows); no GPU needed. No custom wheelhouses or offline bundles; the notebook contains no runtime pip/wheelhouse logic and fails actionably on invalid data root/dependencies.
4. Run all cells top-to-bottom. Confirm Section 1 imports `numpy`, `pandas`, `scipy`, `xgboost` directly (no version checks/diagnostics section). Confirm final printed aggregate summary: candidate `C1_AFT_XGB_ECOG`, config `aft_d2_eta0.05_n100`, 974 development patients, 515 events / 459 censored, target `tau = PROGRESSDAY - 99`, objective `survival:aft`, 100 boosting rounds, `completed_fixed_rounds`, 30 raw / 39 encoded features, finite numeric predictions, negative predictions allowed/expected, submission contract checks true, and dynamic sample-submission alignment when present.
5. Verify `/kaggle/working/submission.csv` exists with header exactly `USUBJID,prediction`, one row per dynamic `test.csv` patient, exact ID strings, no duplicates/missing/extra IDs, and finite numeric non-Boolean predictions. **Negative predictions are valid**; do not transform them to positive values. Do not print/share patient-level rows/IDs.
6. Submit manually under competition daily/final submission limits. Treat public leaderboard score as supplementary external evidence only; never tune or switch models based on it. Report aggregate execution status/environment details and public score (if submitted) to the Architect; do not share raw data, IDs, predictions or logs containing patient rows.
7. Stop and escalate on any dependency error (for example if `xgboost-cpu==3.5.0` is unavailable), validation failure, non-finite prediction, unexpected cohort/schema issue, or pretrained/notebook mismatch. Do not autonomously proceed to M7.

## 12. Unresolved risks and limitations

- Actual Kaggle environment remains unverified until Owner execution; dependency availability (`xgboost-cpu==3.5.0`) must be confirmed in Kaggle's Install dependencies UI before run. No runtime pip/network fallback is permitted.
- No labeled trial outcomes exist locally; all fixed CV and robustness evidence is registry development-only and does not establish trial transportability, official combined 50/50 score, clinical utility or causal effects.
- Fixed K02 improves over fixed K01 by +0.014299861909, but the paired bootstrap 95% CI is [-0.000558316350, +0.028735663229] (point estimate positive; interval spans zero). Fixed K02 vs M6 nested C1 CI is [+0.000204697030, +0.005761996733], but M6 nested selection and fixed-config simplification share the same development folds; neither result is an independent confirmation or automatic promotion.
- Repeated folds are dependent; bootstrap resamples fixed OOF predictions only and excludes refit/selection uncertainty; stress/subgroup findings are registry robustness proxies. Guardrails are provisional heuristics, not official competition thresholds.
- The six provided test rows are synthetic schema fixtures and are not representative; they are used only for local execution/schema verification.
- Full 1,146-patient refit remains deferred and unauthorized; confirmation partition stays untouched; K02 is an exploratory calibration candidate and does not replace K01 as verified deployment champion pending Architect review/Owner decision.
