# K01 — First Kaggle Calibration Submission Readiness Report

**Status: READY_FOR_MANUAL_KAGGLE_EXECUTION** (pending Architect review and Owner manual execution; no Kaggle submission has been made by this milestone).

Date: 2026-12-22
Starting accepted M5 checkpoint: `449abfb3bef342ba986bf9b76cce438da8c066f4`
Scope: K01 only. No confirmation-partition fitting/evaluation, no Kaggle notebook execution on Kaggle cloud, no submission, no M6 advance.

## 1. Locked candidate and configuration

- **Candidate:** `B_ECOG`
- **Model family:** regularized Ridge Cox via authoritative pure NumPy/SciPy Efron partial-likelihood solver `cox_numpy.py` (K01 Plan B; no lifelines dependency), CPU-compatible.
- **Feature blocks:** `clinical_baseline` + `ecog` (30 raw features; 39 encoded features on the full 974-patient development fit).
- **Missingness policy:** `clinical_value_focused`; no generic longitudinal missingness indicators; no acquisition-sensitive raw or encoded features.
- **Production refit:** locked `penalizer=0.1`, `l1_ratio=0.0`; fresh development-only preprocessing fit and model refit; frozen 974-patient development partition only; no full-1,146 refit.
- **Prediction semantics:** Cox partial hazard `exp(linear predictor)`; higher risk score = greater progression risk / shorter expected progression-free survival.
- **Most frequent M5 selected configuration:** `ridge_pen_0.1` selected in **10/15** outer folds (`ridge_pen_1.0` in 5/15), verified from M5 checkpoints.
- **Configuration file:** `configs/k01_calibration.json` (`sha256 3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950`).
- **Development membership fingerprint:** `f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122` (974 patients; recomputed and verified deterministically in notebook/CLI before fitting).
- **Confirmation partition:** preserved and untouched; 172 patients, fingerprint `d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e`; not used for fitting, preprocessing, selection or evaluation.
- **M5 nested reference:** 0.626551790741; incumbent B01 0.615586739430; secondary reference C_SHARED_TRANSFER_V2 0.627021732188.

## 2. Fixed-configuration repeated CV verification (separate from M5 nested tuning)

Command: `.venv/bin/python scripts/run_k01_verification.py` (also run directly during evidence generation).
Evidence: `reports/k01_fixed_config_cv.json`.

| Metric | Value |
|---|---:|
| Fixed configuration | Ridge Cox `penalizer=0.1`, `l1_ratio=0.0` |
| Outer folds | 15/15 complete (3 repeats × 5 folds) |
| Primary mean outer-fold C-index | **0.628566167345** |
| Pair-count-weighted within-fold sensitivity | 0.628546988057 |
| Fold SD (ddof=1) | 0.021744728551 |
| Fold range | 0.601845580765 – 0.675761633746 |
| Repeat means (2027 / 2028 / 2029) | 0.631877889991 / 0.628683600300 / 0.625137011743 |
| M5 nested primary reference | 0.626551790741 |
| Fixed minus nested M5 | +0.002014376604 |
| Fixed readiness status | **PASS** (≥0.61558673943 B01 reference; no drop >0.010 below nested) |

Paired fixed-OOF bootstrap (B=2000, seed 3201, common patient weights, fixed OOF only):

| Comparison (fixed − comparator) | Observed paired delta | Bootstrap 95% CI | P(Δ>0) |
|---|---:|---|---:|
| Fixed vs B01 | +0.012979 | [+0.000550, +0.025585] | 0.981 |
| Fixed vs B02 | +0.006394 | [-0.009728, +0.021224] | 0.779 |
| Fixed vs C_SHARED_TRANSFER_V2 | +0.001544 | [-0.018265, +0.019913] | 0.544 |
| Fixed vs nested-tuned B_ECOG | +0.002014 | [-0.001152, +0.005580] | 0.886 |

Interpretation: fixed-configuration repeated CV is reported separately from the original M5 nested-tuning result; the M5 nested score is not claimed as an independently verified score for the fixed refit. Fixed results do not undermine B_ECOG readiness. No further parameter tuning was performed against outer-validation outcomes. This is registry development CV only; no trial performance is claimed.

## 3. Pre-submission robustness evaluation

Evidence: `reports/k01_robustness_results.json`.
Frozen additional scenarios (`additional_robustness_scenarios_sha256 = cd690f8e98da113280832e834517d87b1c8240fb4000d8c376738957b013bf59`, frozen in `configs/k01_calibration.json` before evaluation):

- `K01_S_ECOG_DROPOUT`: remove all held-out validation ECOG rows; preserve columns/other tables/main covariates/outcomes.
- `K01_S_ECOG_BASELINE_ONLY`: retain only ECOG rows with `ECOGDAY <= 0` (Day 0 included; negative prior history).
- `K01_S_ECOG_FOLLOWUP_ONLY`: retain only ECOG rows with `0 < ECOGDAY <= 99`.

All perturbations were applied to held-out validation input records only; clean-fitted outer-training preprocessing and model were reused unchanged; outcomes were unchanged; no preprocessing refit on stressed validation. Reused M5 checkpoints for existing S01/S02/S04/S05/S03 scenarios; deterministic clean outer refits reproduced checkpoint predictions (max abs diff ≤1e-8; observed 0.0) before applying new scenarios.

### B_ECOG stress results (clean primary 0.626551790741)

| Scenario | Stressed primary C-index | Paired delta (stress − clean) | Predictions identical | Invariant required |
|---|---:|---:|---:|---|
| S01 structural ECG mask | 0.626552 | 0.000000 | 15/15 | Yes |
| S02 75% observation retention | 0.620353 | -0.006199 | 0/15 | No |
| S02 50% observation retention | 0.622471 | -0.004081 | 0/15 | No |
| S04 unsupported/unseen | 0.626552 | 0.000000 | 15/15 | Yes |
| S05a ECG absent | 0.626552 | 0.000000 | 15/15 | Yes |
| S05b QoL absent | 0.626552 | 0.000000 | 15/15 | Yes |
| S05c ECG+QoL absent | 0.626552 | 0.000000 | 15/15 | Yes |
| S05d all longitudinal absent | 0.619485 | -0.007066 | 0/15 | No |
| S05e prior history absent | 0.626552 | 0.000000 | 15/15 | Yes |
| S03 input ablation | 0.626552 | 0.000000 | 15/15 | Yes |
| K01_S_ECOG_DROPOUT | 0.619485 | -0.007066 | 0/15 | No |
| K01_S_ECOG_BASELINE_ONLY | 0.619377 | -0.007174 | 0/15 | No |
| K01_S_ECOG_FOLLOWUP_ONLY | 0.626312 | -0.000240 | 0/15 | No |

### Provisional first-submission readiness guardrail

Guardrail: investigate if any applicable stressed mean C-index is more than 0.010 below B01 clean reference 0.61558673943 (threshold 0.60558673943). Applicable scenarios: S02 75%, S02 50%, S05d, ECOG dropout, ECOG baseline-only, ECOG follow-up-only.

- **Status: PASS**, no breached scenarios.
- Lowest stressed mean: ECOG baseline-only **0.619377** (still above B01 clean reference 0.615587; drop below B01 clean = -0.003791, i.e., not below threshold). ECOG dropout 0.619485; S02 75% 0.620353; S02 50% 0.622471; follow-up-only 0.626312.
- This guardrail is a deployment decision heuristic only, not a statistical guarantee or official competition threshold.

### Comparison against B01, B02 and C_SHARED_TRANSFER_V2 (equivalent scenarios)

Selected stressed primary C-indices (clean references: B01 0.615587, B02 0.622172, C_SHARED_TRANSFER_V2 0.627022, B_ECOG 0.626552):

| Scenario | B01 | B02 | C_SHARED_TRANSFER_V2 | B_ECOG |
|---|---:|---:|---:|---:|
| S02 75% | 0.615587 | 0.605724 | 0.619255 | 0.620353 |
| S02 50% | 0.615587 | 0.606178 | 0.621564 | 0.622471 |
| S05d longitudinal absent | 0.615587 | 0.618019 | 0.623574 | 0.619485 |
| ECOG dropout | 0.615587 | 0.620447 | 0.623269 | 0.619485 |
| ECOG baseline-only | 0.615587 | 0.620325 | 0.623186 | 0.619377 |
| ECOG follow-up-only | 0.615587 | 0.621779 | 0.626029 | 0.626312 |
| S05e prior-history absent | 0.615587 | 0.622172 | 0.613919 | 0.626552 |

B_ECOG is more resilient than B02 under 75%/50% observation thinning (B02 stressed 0.6057/0.6062) and maintains higher stressed means than C_SHARED_TRANSFER_V2 in ECOG dropout/baseline-only/follow-up-only; C_SHARED_TRANSFER_V2 still has higher stressed mean under S02 thinning and S05d, but loses more under S05e prior-history dropout.

### S03 acquisition-proxy sensitivity (separate experiments)

- B_ECOG has **no acquisition-sensitive raw features**, no derived acquisition columns, and no acquisition-sensitive encoded columns. S03 input-ablation target column list is empty; input-ablation predictions are identical to clean on **15/15** folds (delta 0.000000). Retraining without acquisition features is therefore identical to clean B_ECOG by construction.
- Comparator reference input-ablation deltas: B01 0.000000; B02 -0.003812; C_SHARED_TRANSFER_V2 +0.000903. Existing M5 retrained-without-acquisition comparisons remain referenced in `reports/m5_robustness_results.json` (B02 clinical-value vs acquisition-aware, C_SHARED_TRANSFER_V2 vs C_ACQUISITION_EXTENDED_V1). All S03 diagnostics are separate from the clean fixed production fit and are registry proxies only.

### S06 subgroup diagnostics (development partition only, n=974)

- 22 definitions; **17 eligible**, **5 descriptive-only** (`age_group_1`, `menopausal_missing`, `initial_stage_missing`, `baseline_stage_below_IV_sparse`, `metastatic_no_sparse`); inadequate subgroups descriptive-only and excluded from quantitative promotion criteria.
- B_ECOG eligible subgroup within-fold repeat-mean C-indices: age_group_2 0.5700, age_group_3 0.6494, age_group_4 0.6164, age_group_5 0.6789; menopausal_pre_peri 0.5609, menopausal_post 0.6340; initial_stage_IV 0.5741, initial_stage_below_IV 0.6483; prior_systemic_therapy_record_present 0.6463/absent 0.5965; prior_radiotherapy_record_present 0.6513/absent 0.5998; prior_surgery_record_present 0.6481/absent 0.5921; baseline_ecog_0 0.6362, baseline_ecog_ge_1 0.6308, baseline_ecog_missing_or_ambiguous 0.5873. Within-fold metrics only, no raw-risk pooling; registry proxies only.

## 4. Shared labeled/unlabeled source architecture and local inference

- Implemented shared `M5SharedFeatureSources` base in `src/novartis_pfs/features/m5_factory.py`:
  - `M5FeatureSources` (labeled training: shared inputs + survival targets),
  - `M5InferenceSources` (unlabeled: shared inputs only; **no targets field, never constructs SurvivalTargets**).
- `load_m5_inference_sources` reads `<data_root>/<split>.csv` and `<data_root>/<split>/<eight tables>.csv` dynamically; requires no target columns; handles empty/sparse tables; preserves exact ID strings; keeps original row order separately from ID-sorted feature construction.
- `build_m5_inference_features` reuses the exact shared deterministic M5 feature construction (`_build_m5_feature_frame`) as training; predictor matrix, patient alignment, study metadata and targets remain physically separate.
- Local inference CLI implemented: `novartis-pfs k01-infer --data-root data --inference-root data --inference-split test --config configs/k01_calibration.json --validation-config configs/m3_validation.json --output artifacts/k01/local_submission.csv`.
- Local dry run on the six local placeholder rows generated a validated UTF-8 `USUBJID,prediction` file (6 rows, finite positive non-boolean values, exact ID order; output path under ignored `artifacts/k01/` is **not committed**).
- Production fit: dev-only labeled source loader restricts rows to the frozen 974 development IDs before target construction; `FoldIsolationGuard` protects confirmation IDs; fresh preprocessing fit and Cox refit converge; encoded training matrix 974×39; model parameters finite; convergence status `converged`.
- Local fit+inference smoke resource: ~2.41 s wall, peak RSS 162,556 KiB.

## 5. Local-notebook parity and synthetic dynamic inference tests

- Notebook (K01.2 human-readable, Plan B pure NumPy/SciPy Cox): **`notebooks/k01_ecog_calibration.ipynb`**
  - sha256 `7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f`, 313,978 bytes, 42 cells (11 Markdown, 31 plain-Python code cells) in 9 documented sections; **no outputs, no execution counts**.
  - Provenance manifest: `reports/k01_notebook_provenance.json` (schema v2; sha256 `96b45e688b59d2b6547a9042377840ea53f543de0bae3bac18b4fd1582c6be5a`). 184 exported definitions from 11 authoritative source files (185 original definitions minus one identical `ID_PATTERN` duplicate; alias binding `m4_feature_manifest = feature_manifest`; 4,540 source definition lines); each definition mapped to its notebook cell with source line range, symbol/kind, source file/definition SHA-256 and dependencies; starting repository commit `d1ccfa8f7909054848943346e1c97e21b9986816`.
  - Architecture: ordinary readable Python cells; no Base64-encoded/compressed source payloads, embedded ZIP/modules, runtime module extraction/reconstruction, dynamic `exec()` source execution, obfuscated Python, runtime local-project imports or runtime install commands.
  - Defaults to definitive Kaggle competition root `/kaggle/input/competitions/novartis-breastcancer` (structure identical to local `data/`); preserves configurable local paths (`K01_DATA_ROOT`; optional `K01_INFERENCE_ROOT`, `K01_INFERENCE_SPLIT`, `K01_SUBMISSION_PATH`).
  - No runtime pip installation commands and no custom wheelhouse/offline-bundle management; no separate runtime dependency diagnostics section; required libraries imported directly in Section 1 without versions/checks/comparisons/warnings; dependencies configured via Kaggle "Install dependencies" section (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`; no lifelines/autograd-gamma).
  - No raw competition records, patient identifiers, OOF predictions, precomputed test predictions, credentials or tokens embedded; dynamic inference contract has no hardcoded test count/IDs/cohort-size assumptions.
- Three-way parity evidence: `reports/k01_local_notebook_parity.json` (`parity_status = PASS`; schema v2; sha256 `1e8cd1ed49d534625a78cc76fed87e50ee72755bb8d7e5085ef04774a659270d`) comparing authoritative local pipeline, archived accepted K01.1 notebook (`d1ccfa8f...`, sha `8711705585671c765b7ff087a9a8211d7144d26460810d7d3a6e7d2c5e7e866b`) and new K01.2 readable notebook:
  - Training patient membership fingerprint equal (974 development; confirmation 172 untouched); split fingerprints verified in all implementations.
  - Raw feature names/order equal; raw feature values max abs diff **0.0**; missingness masks equal; encoded feature names/order equal (39 features); encoded values max abs diff **0.0** (tolerance 1e-12).
  - Model parameter names/order equal; parameter max abs diff **0.0**; all converged.
  - Inference features exact; local vs new pure prediction max abs diff **0.0**, archived K01.1 lifelines vs pure **3.89e-15** (relative **5.38e-15**); prediction ranks identical; Spearman rank correlation 1.0; all predictions finite positive.
  - Submission files: exact ID order equal; prediction max abs diff 0.0; all pass submission validation; sample-submission alignment validated dynamically (6-row local fixture).
  - Deterministic notebook regeneration reproduces committed notebook byte-for-byte; provenance definitions match repository source and appear verbatim in mapped cells.
  - Synthetic 37-row dynamic inference fixture (mixed STUDYTYPE values, unseen categories, missing ECOG records, duplicate ECOG keys, missing optional measurements, extra target columns ignored, dynamic sample submission): all three implementations produce 37 rows, identical ID order, local-vs-new prediction max abs diff **0.0** and archived-lifelines-vs-new **7.33e-15**, submission validation PASS.
- Synthetic regression test suite (`tests/test_k01_support.py`, `tests/test_k01_notebook_evidence.py`) covers:
  - arbitrary inference cohort sizes (1, 3, 17, 137 rows), mixed STUDYTYPE, missing ECOG records, empty supplementary tables, unseen categorical values, duplicate candidate visit keys, different row orders (row-order invariance), invalid IDs, missing optional measurements, target columns absent/ignored;
  - strict submission frame/file validation: exact columns, one row per test ID, no duplicates/missing/extra IDs, finite non-boolean numeric predictions, Boolean/complex/non-finite rejection, exact ID string/leading-zero preservation, UTF-8, dynamic sample-submission alignment, no assumed row count;
  - notebook actual execution on a dynamic 5-row synthetic fixture plus parity evidence validation.

## 6. Definitive Kaggle environment and dependency compatibility (K01.1)

Per Owner/Architect K01.1 authority: **internet access is prohibited**; competition data root is **`/kaggle/input/competitions/novartis-breastcancer`** with directory structure identical to local `data/`; dependencies are configured through **Kaggle's "Install dependencies" section**; custom wheelhouses and offline wheel bundles are unnecessary. The regenerated notebook enforces these requirements (exact default root, configurable local path overrides preserved, no runtime pip/wheelhouse logic, no separate runtime dependency diagnostics section; required third-party libraries imported directly without versions/checks/comparisons/warnings).

**Required packages for Kaggle Notebook Settings → Install dependencies:** `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`. No `lifelines`/`autograd-gamma`, XGBoost/GPU or research-only imports. Verified local parity under Python 3.13.7 / pinned packages; **actual Kaggle environment remains unverified until Owner execution.** See `reports/K01_offline_dependency_report.md`.

## 7. Measured resources and tests

- Fixed-configuration 15-fold CV: ~8.33 s wall, peak RSS 248,580 KiB.
- Robustness/refit verification (includes clean outer refits for new scenarios + 3 new stress scenarios for 3 models and S06): ~78.82 s wall, peak RSS 182,464 KiB.
- K01 verification refresh (pure solver fixed+robustness): 77.38 s wall, peak RSS 246,220 KiB.
- Notebook generation/three-way parity Plan B values recorded in `reports/K01_2_readable_notebook.md` and `docs/STATUS.md`.
- Local production fit+inference smoke: ~2.41 s wall, peak RSS 162,556 KiB.
- Notebook runtime is seconds locally, far below the 9-hour competition limit; actual Kaggle runtime not yet measured. CPU-only.
- Full test suite result: **129 passed, 0 failed, 0 skipped** (`pytest -q`, 38.10 s; process max RSS 225,524 KiB), including all M1–M5 regression/evidence tests plus K01 shared-source, dynamic inference, submission validation, human-readable notebook prohibited-mechanism/deterministic-regeneration/execution, three-way parity/provenance-source verification, K01.1 environment-alignment and evidence integrity tests.

## 8. Evidence hashes and paths

- `configs/k01_calibration.json` — `3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950`
- `notebooks/k01_ecog_calibration.ipynb` — `7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f`
- `reports/k01_notebook_provenance.json` — `96b45e688b59d2b6547a9042377840ea53f543de0bae3bac18b4fd1582c6be5a`
- `reports/K01_2_readable_notebook.md` — architecture and verification report
- `reports/k01_fixed_config_cv.json` — `469cf17bfade99c13865a3fbfe1393bc115d47a3058a49be64e94aab22f7d74e`
- `reports/k01_robustness_results.json` — `93a989546a7a02742f8dea5dcd010088539430da1a4b3c4929c29e38103d279b`
- `reports/k01_local_notebook_parity.json` — `1e8cd1ed49d534625a78cc76fed87e50ee72755bb8d7e5085ef04774a659270d`
- Frozen reference hashes unchanged: M3 manifest `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`; M3 validation config `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502`; 19/19 raw CSVs unchanged; M4/M5 evidence preserved; zero patient IDs in all committed K01 reports/notebook/config.
- Local ignored artifacts only: `artifacts/k01/fixed_config_oof_predictions.csv`, local dry-run submissions, temporary notebook bundles (not committed).

## 9. Owner execution instructions

### Local pre-flight (already performed by Executor; optional Owner re-check)

```bash
.venv/bin/novartis-pfs k01-infer \
  --data-root data --inference-root data --inference-split test \
  --config configs/k01_calibration.json \
  --validation-config configs/m3_validation.json \
  --output artifacts/k01/local_submission.csv
.venv/bin/python scripts/run_k01_verification.py
.venv/bin/python scripts/generate_k01_notebook.py
.venv/bin/python scripts/verify_k01_parity.py
.venv/bin/python -m pytest -q
```

### Manual Kaggle execution (Owner only; do not auto-submit)

1. Import `notebooks/k01_ecog_calibration.ipynb` as a new Kaggle notebook (code-only; do not upload local artifacts, OOF files, fitted models, or local submissions).
2. Attach competition data at the definitive root `/kaggle/input/competitions/novartis-breastcancer` (structure identical to local `data/`). The notebook defaults to this exact path; local runs may set `K01_DATA_ROOT` separately.
3. In Kaggle Notebook Settings → **Install dependencies**, configure `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`. Select a CPU runtime with internet disabled. No custom wheelhouses or offline wheel bundles are needed; the notebook contains no runtime pip/wheelhouse logic and stops with an actionable error if dependencies or data root/structure are invalid.
4. Run all cells. Confirm the Section 1 imports and final aggregate summary (no patient rows printed): candidate `B_ECOG`, 974 development patients, 30 raw / 39 encoded features, `converged`, finite positive predictions for the dynamic inference cohort, submission contract checks true, and dynamic sample-submission alignment when present.
5. Verify `/kaggle/working/submission.csv` exists with header exactly `USUBJID,prediction`, one row per dynamic `test.csv` patient, identical ID strings, no duplicates/missing/extra IDs, and finite numeric non-boolean predictions. Do not print or share patient-level rows/IDs.
6. Submit manually under the competition's daily/final submission limits. Treat public leaderboard score as supplementary evidence only; never tune or switch models based on it. Report aggregate execution status/environment details and public score (if submitted) to the Architect; do not share raw data, IDs, predictions or logs containing patient rows.
7. Stop and escalate on any dependency error, validation failure, non-convergence, unexpected cohort issues or changed data schema. Do not autonomously proceed to M6.

## 10. Unresolved risks and limitations

- Actual Kaggle runtime environment remains unverified until Owner execution; dependencies must be configured via Kaggle "Install dependencies" using the documented pinned packages. Required libraries (`numpy`, `pandas`, `scipy`) are imported directly in Section 1; there is no separate dependency diagnostics section or version checks/comparisons/warnings.
- No trial outcomes exist locally; all validation/robustness/subgroup evidence is registry development-only and cannot establish trial transportability, clinical utility or causal effects.
- The six local test rows are synthetic schema fixtures and are not representative of the hidden target cohort; no inference about hidden population or outcomes is made.
- Fixed-configuration primary improvement vs B01 has bootstrap CI just above zero ([+0.000550, +0.025585]); vs C_SHARED_TRANSFER_V2 the interval crosses zero; B_ECOG selection remains an architectural hypothesis about compact robustness, not proof of superiority.
- Repeated folds are dependent; fixed-OOF bootstrap excludes refit/selection uncertainty; guardrail is a provisional heuristic, not an official threshold.
- Full 1,146-patient refit is deferred pending separate authorization; confirmation partition stays untouched.
