# K06 Treatment-Neutral T02 Full-Data Production Release Readiness

**Final release status:** `K06_READY_FOR_MANUAL_KAGGLE_EXECUTION` · Date 2026-12-29

- **Release identifier:** `K06_TREATMENT_NEUTRAL_THREE_FAMILY_ENSEMBLE`
- **Selected accepted research candidate:** `T02_COMPLETE_BASELINE_THERAPY_ABLATION` (`M29_1_CORRECTED_MULTIPLE_CANDIDATES_IDENTIFIED`)
- **Starting checkpoint:** `1177057df7ed6352ef1f5fabbfc2031da883ca1d`
- **Locked configuration:** `configs/k06_treatment_neutral_ensemble.json` file SHA-256 `056a715a5e0f69d9e9790d55ae3017fd58055dc9df94485912f94b8c05019f9b`, canonical SHA-256 `175fa788fb9f69d425d06ddf70eeeaff48dc4eba8293850dfc790fb0108e0379`, scientific-definition SHA-256 `fc5600f320807128cc8d0a45991a327315d431aee09283ef9165f5ec75a7b318`
- **Notebook:** `notebooks/releases/k06_treatment_neutral_ensemble.ipynb` (688,175 bytes; SHA-256 `058b00100b1bc0c0318813ba0569f7cb60d1ba912ed7647d6d67fc5be1f929e8`; 73 cells: 19 Markdown / 54 plain-Python code; 338 authoritative source definitions from 21 source files)
- **Notebook provenance:** `reports/k06_notebook_provenance.json`

## 1. Accepted research evidence and interpretation (unchanged, exploratory, registry-only)

- REF_K05_P3 clean primary: `0.6521840059161509`; T02 clean primary: `0.6537023243669238`; clean delta: `+0.001518318451`.
- Corrected transfer-proxy mean: `0.649726871383`; delta vs REF: `+0.001303301337`; corrected worst frozen delta: `+0.001795464077`; corrected mean schedule delta: `+0.001333350958`.
- Qualification: Route A **PASS**; Route B **FAIL**; Route C **FAIL / insufficient transfer support**.
- Clean and transfer bootstrap 95% intervals include zero. No statistical superiority, trial performance or clinical claim is made; registry-to-trial transportability remains the principal uncertainty.
- K06 fits the exact accepted T02 architecture on all 1,146 labeled registry patients. Only training membership, learned preprocessing/support/model state, reference distributions and consequent score scale differ from research. No hyperparameter, feature, seed, weight, normalization, architecture, routing or threshold change.

## 2. Stage A research-to-production parity

- All 15 frozen development folds reconstructed exactly: primary `0.6537023243669238` (expected `0.6537023243669238`, abs diff `0.0`; tolerance `1e-10`).
- Maximum clean T02 prediction diff vs independently oracle-verified M29.1 source checkpoints: `0.0`; component max diffs A0_norm/B2_norm/C7_T02_raw: `{'A0_norm': 0.0, 'B2_norm': 0.0, 'C7_T02_raw': 0.0}`.
- Sentinel scenario parity (explicit scenario-specific frames; no clean fallback): `{'HO05_SIMPLIFIED_TRIAL_LIKE_DOCUMENTATION': 0.0, 'HO07_TOXICITY_LONGITUDINAL_REDUCTION': 0.0, 'K01_S_ECOG_DROPOUT': 0.0, 'M12C_S_TOXICITY_ABSENT': 0.0, 'S03_input_ablation': 0.0, 'S05d_longitudinal_absent': 0.0, 'S05e_prior_history_absent': 0.0, 'T05_RARE_DETAIL_PRUNED': 0.0}` across all 15 folds; metadata/preprocessor/model/projection/coefficient/ECDF fingerprints all exact.
- Authoritative checks: all 15 fold metrics, patient alignment/membership, comparable-pair counts, raw/encoded feature schemas, missingness handling, component predictions, ECDF references, projection geometry, final risk predictions, ranking and ties verified.

## 3. Complete full-data production refit

- Training population: **1146** labeled registry patients (`STUDYTYPE=2`, `PROGRESSDAY >99`), **606** observed progression events, **540** right-censored observations; membership SHA-256 `628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`; all 9 training file hashes verified.
- Deterministic independent refits: **PASS**; all training array fingerprints exact equal: `True`; all component fingerprints exact equal: `True`.
- Component raw/encoded counts: A0 `26/35`, B2 `34/43`, C7 `141/142`; C7 categorical fields 15; equal one-third N07 aggregation with raw unnormalized C7 and no clipping.
- Full-data component fingerprints: A0 model `b92b2a0c967336e15ff9704c0563b7a1faef48f3cb161429e77443a16aebc329`, ECDF `270ad800318252b9bf1954e87442004e80c5f98d563cab08ebfdb71b6a4fc0f5`; B2 model `51bfd0d02bef3e1567be7876e2763d90889f7cb3a442a8817648b7629ffe438c`, ECDF `8781513f8942270e27ee7962b49f545c756a24a0bd3daa350a3507d2c018264f`; C7 projection `dcd52e0ab276f6a0d40721bc3020080051a0b6923ca2c1ba48c946be6af319b4`, coefficient `ccfb6837e90247270aab3306a8b4d39cbbe151f5e107729a274c70e267d3960a`.
- The previously consumed 172 confirmation patients are training members; no confirmation rescoring, separate metrics, in-sample concordance generalization claim or hidden-test access is performed.

## 4. Treatment neutrality and P3 temporal/leakage contract

- Treatment invariance status: **PASS**; all training-time controlled full-refit modes exact equal: `True`; all inference-time perturbation modes exact equal: `True`; maximum final prediction perturbation diff `0.0`.
- Excluded baseline treatment lineage: `THERAPY1-5`, `therapy_class_serd/nsai/sai/chemotherapy`, `therapy_class_count`, treatment-specific missingness/interactions, categorical family T and all treatment-dependent encoded/projection geometry. Preserved P3 historical PriorMED/PriorRAD/PriorSUR and legitimate clinical features.
- P3 temporal contract: fail-closed validation before feature construction; explicit future starts rejected; explicit future linked ends rejected; endpoints >99 masked; linked response/reason features (`priormed_response_favorable`, `priormed_response_progression`, `priormed_response_stable`, `priormed_reason_progression_induced`) excluded; Day 99 inclusive; Day 100+/blank required longitudinal timestamps rejected; negative historical days preserved; no fabricated events; no identifier/outcome/STUDYTYPE/row-order predictors; no masked-code identity inference; no hidden-cohort normalization.

## 5. Native runtime, cross-environment and local notebook parity

- Native runtime compatibility: **PASS**; supported profiles: `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1, kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1`; required API checks and CPU `device=cpu`/`tree_method=hist` probes PASS; Kaggle Install dependencies empty; no runtime installation/wheelhouse/package overlay.
- Cross-environment parity: **PASS**; thresholds max final abs diff <= `0.002`, within-cohort Spearman >= `0.999`.
  - `native_profile1_numpy213_scipy1181_xgboost350`: status `PASS`; max final diff `7.772e-16`; min evaluable Spearman `0.9999999999999998`; C7 coefficient diff `1.353e-16`; C7 projection diff `1.477e-14`; rank equality `True`.
  - `native_profile2_numpy213_scipy1163_xgboost341`: status `PASS`; max final diff `7.772e-16`; min evaluable Spearman `0.9999999999999998`; C7 coefficient diff `1.353e-16`; C7 projection diff `1.477e-14`; rank equality `True`.
- Local notebook parity and dynamic cohort validation: **PASS**; fixtures `24` including A–L required cohorts plus rich invariance/batch cohorts; same-runtime local-vs-notebook max diff <= `1e-12` (observed exact); clean-process notebook executions `48` with no local project imports.
- Dynamic checks: 37-patient mixed cohort, 23-patient structural missingness, all-empty supplementary tables, missing optional files, 1-patient, 1,000-patient, THERAPY5 active, complete baseline treatment perturbation, missing/conflicting ECOG, prior timing edge cases, future-information rejection, shuffled supplementary tables, reversed patient order and batch sizes 1/5/11/64; N07 exact arithmetic, no clipping, strict submission contract PASS for all non-reject fixtures.

## 6. Resources and execution markers

- CPU-only complete local campaign wall `578.29 s` (budget 3600 s), peak process RSS `905,472 KiB` (~`0.864` GiB; target <2 GiB, hard ceiling 10 GiB). Local measurements are not Kaggle guarantees.
- Notebook required stdout markers: `K06_RUNTIME_VERIFIED`, `K06_TRAINING_COMPLETE`, `K06_TREATMENT_NEUTRALITY_VERIFIED`, `K06_INFERENCE_COMPLETE`, `K06_SUBMISSION_VALIDATED`, `K06_NOTEBOOK_EXECUTION_COMPLETE`.

## 7. Owner manual Kaggle execution instructions

1. Open `notebooks/releases/k06_treatment_neutral_ensemble.ipynb` in Kaggle; attach the competition dataset at `/kaggle/input/competitions/novartis-breastcancer`; set Accelerator **CPU**, Internet **disabled**, external models/checkpoints **none**.
2. Leave **Kaggle Install dependencies completely empty**. Do not add, replace, upgrade or downgrade NumPy, pandas, SciPy, XGBoost or any Kaggle base library.
3. Run all cells top-to-bottom in a fresh kernel. Confirm `K06_RUNTIME_VERIFIED`, `K06_TRAINING_COMPLETE`, `K06_TREATMENT_NEUTRALITY_VERIFIED`, `K06_INFERENCE_COMPLETE`, `K06_SUBMISSION_VALIDATED` and aggregate summary with 1,146 patients (606 events / 540 censored), distinct finite N07 predictions and validated `/kaggle/working/submission.csv` with exact header `USUBJID,prediction`.
4. If runtime verification fails, stop; do not install or replace packages, alter features/preprocessing/hyperparameters/weights/normalization, edit predictions or add fallback models. Request Architect review with the diagnostic output.
5. Manually submit `/kaggle/working/submission.csv` only after reviewing the notebook output. K06 is an experimental competitive release, not automatic promotion or clinically validated; do not interpret public leaderboard scores as trial performance or use them for tuning.
6. Stop after K06; do not start K07/M30 or implement study-dependent routing without new explicit authorization.
