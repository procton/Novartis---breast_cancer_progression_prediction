# K04.1a — Registry-Based Kaggle Native Runtime Profile Alignment and Permanent Dependency Governance

## Status

**COMPLETE locally; target status `READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME` (local readiness only).** The K04.1a registry compatibility notebook and isolated compatibility environment were verified locally; no actual Kaggle execution or submission was performed. Original K04 and accepted K04.1 configurations, notebooks, provenance and historical reports remain byte-for-byte unchanged.

## Permanent governance — registry-based extension of Kaggle Native Runtime First Policy (ADR-057 / ADR-058)

The permanent mandatory **Kaggle Native Runtime First Policy** is extended to a registry-based compatibility workflow for research, validation, GPU/CPU experiment, production, competition-submission notebooks and future deployment/notebook-generation milestones. It supersedes earlier instructions requiring Kaggle to replicate local package versions exactly or modify Kaggle base libraries.

- Future notebooks must (1) discover the actual native runtime, (2) match it against independently validated registry profiles using installed distribution metadata and imported module versions, (3) validate required imports and native APIs plus CPU backend probes, (4) escalate unsupported profiles to the Architect with actionable diagnostics, and (5) never modify Kaggle base libraries to force compatibility.
- Preserve native preinstalled libraries; keep Kaggle Install dependencies completely empty when native libraries satisfy functionality; never use runtime pip/uv/conda, custom wheelhouses/overlays, unrestricted package version ranges, silent fallbacks or backend substitutions.
- If native compatibility cannot be established, stop and request Architect review. No runtime package installation or replacement is permitted.
- **Required Kaggle Install dependencies: NONE. Leave Kaggle Install dependencies completely empty.** CPU accelerator, internet disabled, external checkpoints none.

## Versioned native runtime profile registry

- Registry: `configs/kaggle_native_runtime_profile_registry.json`; schema `kaggle-native-runtime-profile-registry-v1`; registry version `1`; file SHA-256 `965fd02406cde48d8d0f649c25120c7fdfce83bc36e6099ca1aa2123dde9b049`; canonical SHA-256 `c2286280e5193200c826cc47aa3c516c5e54ce43e4557568ac98861285da49eb`.
- K04.1a configuration: `configs/k04_1a_kaggle_native_runtime.json` SHA-256 `552d618fe21d568776cade2e12de92ff4638ec5fa9be5777a0fe67fc7395b6bb`.

| Registry profile id | Version | Status | Validated | Python | NumPy | pandas | SciPy | XGBoost distribution/module |
|---|---:|---|---|---|---:|---:|---:|---|
| `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` | `1` | `independently_validated` | K04.1 | `>=3.13,<3.14` | 2.1.3 | 2.3.3 | 1.18.1 | one of `xgboost, xgboost-cpu` at `3.5.0`; imported module `3.5.0` |
| `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` | `1` | `independently_validated` | K04.1a | `>=3.13,<3.14` | 2.1.3 | 2.3.3 | 1.16.3 | one of `xgboost, xgboost-cpu` at `3.4.1`; imported module `3.4.1` |

- Active profile identification is automatic and requires exactly one match. Required native import/API checks: `numpy.char`, `scipy.linalg.cholesky`, `scipy.optimize.minimize`, `scipy.special.expit`, `xgboost.DMatrix`, `xgboost.train`, `xgboost survival:cox`, `xgboost survival:aft`. Exact distribution/module version matching rejects unknown, missing, mismatched or ambiguous profiles with actionable diagnostics requesting Architect review; no unrestricted ranges or fallback exist.

## Tested native runtime diagnostics and active profile

- Selected active profile on local isolated compatibility environment: **`kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1`**, version `1`; selection `automatic_from_locked_registry`; matched profiles `1`; Python `3.13.7` (`3.13` satisfies `>=3.13,<3.14`).
- Observed reported reference Python for this newly targeted native runtime: `3.13.x`; local isolated test Python is `3.13.7` (same required 3.13 series; patch-level behavior on Kaggle is verified by the notebook before training).
- Distribution metadata: {'numpy': '2.1.3', 'pandas': '2.3.3', 'scipy': '1.16.3', 'xgboost': '3.4.1'}; imported module versions: {'numpy': '2.1.3', 'pandas': '2.3.3', 'scipy': '1.16.3', 'xgboost': '3.4.1'}; exactly one compatible XGBoost distribution `xgboost==3.4.1` / module `3.4.1`.

| Environment | Python | NumPy | pandas | SciPy | XGBoost module (distribution) |
|---|---:|---:|---:|---:|---|
| Original local K04 reference | `3.13.7` | `2.5.5` | `2.3.3` | `1.18.1` | `3.5.0` (`xgboost-cpu==3.5.0`) |
| K04.1a isolated compatibility environment | `3.13.7` | `2.1.3` | `2.3.3` | `1.16.3` | `3.4.1` (`xgboost==3.4.1`) |

- Recorded imported module paths in the K04.1a isolated compatibility environment (repository-root relative; recorded exactly as path provenance):
  - `numpy`: `./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/numpy/__init__.py`
  - `pandas`: `./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/pandas/__init__.py`
  - `scipy`: `./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/scipy/__init__.py`
  - `xgboost`: `./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/xgboost/__init__.py`
- Actual required native API checks executed:

| Required check | Passed | Evidence |
|---|---|---|
| `numpy.char` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/numpy/char/__init__.py; `str_len(['abc','de'])=[3, 2]` |
| `scipy.linalg.cholesky` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/scipy/linalg/__init__.py; reconstruction max abs diff 0 |
| `scipy.optimize.minimize` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/scipy/optimize/__init__.py; success=True; solution max abs diff 2.79e-08 |
| `scipy.special.expit` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/scipy/special/__init__.py; values=[0.2689414213699951, 0.5, 0.7310585786300049]; max abs diff 0 |
| `xgboost.DMatrix` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/xgboost/__init__.py; available=True |
| `xgboost.train` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/xgboost/__init__.py; available=True |
| `xgboost survival:cox` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/xgboost/__init__.py; finite=True; device=cpu, tree_method=hist |
| `xgboost survival:aft` | True | module path ./experiments/local/k04_1a/venv_kaggle_native_341/lib/python3.13/site-packages/xgboost/__init__.py; finite=True; device=cpu, tree_method=hist |

- XGBoost survival:cox / survival:aft CPU probes finite PASS; booster config device `cpu`, tree method `hist`; `cpu_execution_verified=True`; `xgboost_build_info_use_cuda=True` (explicit CPU execution used; no GPU); all required API checks passed `True`.
- Distribution metadata, imported module versions and required API/backend checks all passed before training; no Kaggle package was installed, replaced, upgraded or downgraded.

## Scientific contract preservation and full-data model verification

- Selected architecture `ENS_K02_XGBCOX_RANK`; complete 1,146-patient training population / 606 events / 540 censored; exact accepted K04 scientific definition hash `8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc`; accepted K03/K04 features, preprocessing, objectives, hyperparameters, seeds, regularization, equal 1/3 weights, training-reference ECDF midrank normalization and risk direction unchanged.
- Reference local K04 full fit: 7.612 s worker wall / 192280 KiB peak RSS; K04.1a isolated native full fit: 7.615 s worker wall / 197828 KiB peak RSS; notebook runs total 31.165 s / 214928 KiB peak RSS.
- Training membership `628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`; training counts `{'censored': 540, 'events': 606, 'n_patients': 1146}`; raw/encoded feature columns, values and missingness masks and preprocessing state matched exactly (max diff 0.0); model parameters identical; valid convergence and finite predictions PASS.
- Documented XGBoost/SciPy/NumPy runtime version differences (no hyperparameter or backend compensation):

| Component | Training-reference max abs diff | Training-ref rank Spearman | Raw prediction max abs diff (all cohorts) | Normalized prediction max abs diff (all cohorts) | Model fingerprint equal | Reference fingerprint equal |
|---|---:|---:|---:|---:|---|---|
| `component_a_aft_ecog` | 0 | 1.000000000000 | 0 | 0 | False | True |
| `component_b_xgbcox_ecog` | 0.00284767150879 | 1.000000000000 | 0.00180125236511 | 0 | False | False |
| `component_c_rank_transfer` | 9.99200722163e-16 | 1.000000000000 | 3.88578058619e-16 | 0 | False | False |

- Reference vs isolated local environment: Python/NumPy/pandas/SciPy/XGBoost = {'python': '3.13.7', 'numpy': '2.5.5', 'pandas': '2.3.3', 'scipy': '1.18.1', 'xgboost_distribution': 'xgboost-cpu==3.5.0', 'xgboost_module': '3.5.0'} versus {'python': '3.13.7', 'numpy': '2.1.3', 'pandas': '2.3.3', 'scipy': '1.16.3', 'xgboost_distribution': 'xgboost==3.4.1', 'xgboost_module': '3.4.1', 'selected_profile': 'kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1'}. Model/reference fingerprints and all component raw/normalized differences are recorded in `reports/k04_1a_cross_environment_parity.json`; no architecture, feature, preprocessing, objective, seed, hyperparameter, weight or normalization was changed.
- Original local K04 and accepted K04.1 artifacts/historical evidence verified unchanged; K04 and K04.1 notebooks/configs/provenance/parity reports preserved byte-for-byte.

## Cross-runtime numerical and ranking compatibility

| Cohort | Rows | Ensemble max abs diff | Ensemble Spearman | Rank identical | Tie structure identical | Passes |
|---|---:|---:|---:|---|---|---|
| `placeholder_six` | 6 | 0 | 1.000000000000 | True | True | True |
| `synthetic_37` | 37 | 0 | 1.000000000000 | True | True | True |
| `structural_missing_23` | 23 | 0 | 1.000000000000 | True | True | True |
| `row_order_permuted` | 37 | 0 | 1.000000000000 | True | True | True |
| `row_order_reversed_shuffled` | 37 | 0 | 1.000000000000 | True | True | True |
| `subset_batch_11` | 11 | 0 | 1.000000000000 | True | True | True |
| `subset_batch_5` | 5 | 0 | 1.000000000000 | True | True | True |
| `subset_batch_1` | 1 | 0 | n/a (1 patient) | True | True | True |

- Required acceptance criteria (unchanged thresholds):
  - `training_membership_and_raw_feature_semantics_identical`: `True`
  - `valid_convergence_and_finite_predictions`: `True`
  - `exact_local_to_notebook_parity_within_same_runtime`: `True`
  - `all_dynamic_inference_regression_tests_pass`: `True`
  - `identical_patient_alignment`: `True`
  - `ensemble_spearman_ge_0.999_each_cohort`: `True`
  - `max_abs_normalized_ensemble_diff_le_0.002_each_cohort`: `True`
  - `reference_vs_native_local_passes`: `True`
  - `reference_vs_native_notebook_passes`: `True`
  - `single_patient_cohort_spearman_not_evaluable`: ['subset_batch_1']
- **Cross-runtime parity status:** `PASS`.
- Cross-runtime thresholds are prospective engineering compatibility thresholds, not statistical guarantees or evidence of improved leaderboard performance.

## Same-runtime local-vs-notebook parity and dynamic regression tests

- K04.1a isolated environment local pipeline vs generated notebook exact parity: **PASS** (`same_runtime_parity_passes=True`), exact model-state/features/references/predictions/ranks/ties/IDs 0.0 differences across all six notebook cohorts.
- Original local K04 reference profile same-runtime parity preserved from accepted M11 evidence: `True`; accepted K04.1 same-runtime parity preserved: `True` (both exact 0.0).
- Dynamic inference regression tests (K04.1a isolated local and notebook paths):
  - Six supplied placeholder patients: PASS (`True`).
  - 37-patient dynamic synthetic cohort: PASS (`True`).
  - 23-patient structural trial-missingness cohort (all supplementary empty; tables ['PriorMED.csv', 'PriorRAD.csv', 'PriorSUR.csv', 'QS2.csv'] absent; patients preserved): PASS (`True`).
  - Row-order permutation/reversal/independently shuffled tables: PASS (`True`).
  - Batch-composition invariance sizes 1/5/11: PASS (`True`).
  - Strict UTF-8 `USUBJID,prediction` submission validation/dynamic sample alignment: PASS (`True`).

## K04.1a notebook and deterministic generation

- Notebook: `notebooks/k04_1a_native_runtime_ensemble.ipynb`; serialized size **536631 bytes** (<900,000); SHA-256 **`322a1e5f46972e6c127c893bc10eaf7025aa7b5a8a1a56d206bab65f80ca55d7`**.
- Provenance: `reports/k04_1a_notebook_provenance.json`; deterministic byte-for-byte regeneration matches: **True**; provenance verification against repository source definitions: **True**.
- Plain-readable source policy: ordinary plain-Python cells, no Base64/compressed source, embedded ZIP/runtime module reconstruction, dynamic source execution, runtime installs/network/external checkpoints or stored outputs/execution counts; privacy scan PASS (no train or placeholder test patient identifiers in committed K04.1a deliverables; aggregate-only reports).
- Notebook Section 1 prints actual native runtime diagnostics, verifies the embedded configuration SHA-256, discovers the actual runtime and matches it against the locked registry of independently validated profiles (including required import/API and CPU backend checks) before any training; unknown profiles fail actionably requesting Architect review. Required Kaggle settings: CPU accelerator, internet disabled, external checkpoints none, **Install dependencies completely empty**.

## Local runtime resources

- Compatibility campaign total session wall: 48.414 s; local-vs-notebook parity campaign: 47.253 s; notebook generation: 0.430 s; deterministic regeneration check: 0.386 s; process peak RSS **184856 KiB**.
- All local verification was CPU-only; no GPU used; no Kaggle execution or submission; original authoritative local environment, accepted K04.1 isolated environment and existing isolated research environments remain unchanged.
- Limitation: the new native runtime was reported as Python 3.13.x (patch not specified); local isolated environment uses Python 3.13.7 (same required 3.13 series). Exact runtime verification and unknown-profile escalation occur inside the notebook before training. Isolated test environments include lifelines only because the local validation import chain requires it; the K04.1a notebook does not import or require lifelines.

## Protected evidence and deliverables

- Protected historical verification: 326 M10-protected tracked files, 19 raw CSVs, 4/4 M9.4B private artifacts (hash-only), original K04 and accepted K04.1 configs/notebooks/provenance/parity/reports and M10/M11 evidence unchanged.
- K04.1a deliverables: `configs/kaggle_native_runtime_profile_registry.json`, `configs/k04_1a_kaggle_native_runtime.json`, `notebooks/k04_1a_native_runtime_ensemble.ipynb`, `reports/K04_1a_kaggle_native_runtime_registry_compatibility.md`, `reports/k04_1a_native_runtime_profile.json`, `reports/k04_1a_cross_environment_parity.json`, `reports/k04_1a_local_notebook_parity.json`, `reports/k04_1a_notebook_provenance.json`, `reports/k04_1a_runtime_resources.json`.
- Authoritative code: `src/novartis_pfs/deployment/k04_1a_{pipeline,source_export,notebook,worker,parity}.py`, `src/novartis_pfs/m11/k04_1a_runner.py`; scripts `scripts/generate_k04_1a_notebook.py`, `scripts/run_k04_1a_compatibility.py`, `scripts/verify_k04_1a_parity.py`; tests `tests/test_k04_1a_runtime_support.py`, `tests/test_k04_1a_evidence.py`. Historical K04/K04.1 modules/artifacts unchanged.

## Owner manual Kaggle execution instructions

1. Import `notebooks/k04_1a_native_runtime_ensemble.ipynb` into a fresh Kaggle notebook and do not edit its source.
2. **Leave Kaggle Install dependencies completely empty.** Do not install, replace, downgrade or upgrade any package. Select **Accelerator: CPU**, **Internet: disabled**, and no external checkpoints.
3. Attach competition data at `/kaggle/input/competitions/novartis-breastcancer` with the standard split/table layout.
4. Run all cells top-to-bottom. Confirm Section 1 prints native runtime diagnostics, discovers the runtime and automatically matches a locked independently validated registry profile before training: accepted profiles are (1) `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` (NumPy 2.1.3, pandas 2.3.3, SciPy 1.18.1, XGBoost 3.5.0) and (2) `kaggle-native-python313-numpy213-pandas233-scipy1163-xgboost341-cpu-v1` (NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, XGBoost 3.4.1), with required import/API/CPU backend checks.
5. If the runtime does not match an independently validated profile or any required API/backend check fails, stop immediately and request Architect review; do not install or modify packages or base libraries.
6. Confirm aggregate summary reports `ENS_K02_XGBCOX_RANK`, 1,146 training patients / 606 events / 540 censored, completed/converged fits, finite normalized ensemble predictions in [0,1], selected native runtime profile PASS, and `/kaggle/working/submission.csv` passes strict validation and dynamic sample-submission alignment when present.
7. Inspect/download `submission.csv` (exactly `USUBJID,prediction`, UTF-8, higher prediction = greater progression risk) and submit manually under Owner authority and competition limits. K04.1a does not submit automatically.

**Final full regression suite:** **378 passed, 0 failed, 0 skipped** in `261.87 s` (GNU wall `4:22.28`; user `343.96 s`, sys `4.67 s`, max RSS `402,860 KiB`; CPU-only). Project documentation (`AGENTS.md`, `README.md`, `docs/{ARCHITECTURE,DECISIONS,VALIDATION,EXPERIMENTS,STATUS,ROADMAP}.md`) records the registry-based Kaggle Native Runtime First Policy extension and K04.1a evidence.

**Stop condition:** stop after K04.1a and await Architect review and Owner manual submission. No Kaggle execution/submission, confirmation re-access, model research, optimization or unauthorized scientific configuration change.