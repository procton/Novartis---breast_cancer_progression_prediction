# K04.1 — Kaggle Native Runtime Compatibility and Permanent Dependency Governance

## Status

**COMPLETE locally; target status `READY_FOR_MANUAL_KAGGLE_EXECUTION_NATIVE_RUNTIME` (local readiness only).** The K04.1 compatibility notebook and isolated compatibility environment were verified locally; no actual Kaggle execution or submission was performed. The original accepted K04 configuration, notebook, provenance and M10/M11 evidence remain byte-for-byte unchanged.

## Permanent governance — Kaggle Native Runtime First Policy

This milestone establishes the permanent mandatory **Kaggle Native Runtime First Policy** (ADR-057). It applies to research, validation, GPU/CPU experiment, production, competition-submission notebooks and all future deployment/notebook-generation milestones. It supersedes earlier instructions requiring Kaggle to replicate local package versions exactly.

- Prefer and preserve Kaggle preinstalled native libraries; treat the observed native runtime as target deployment environment; adapt isolated local compatibility environments to Kaggle rather than modifying Kaggle.
- Keep Kaggle Install dependencies empty whenever native libraries satisfy functionality; add only strictly necessary missing dependencies and verify they never replace/override native base libraries.
- Never replace, reinstall, downgrade or upgrade native NumPy, pandas, SciPy, scikit-learn, PyTorch or other foundational packages without explicit Owner authorization; never use runtime pip/uv/conda installations, custom wheelhouses or package overlays merely for local equivalence; never silently substitute dependencies, model implementations or backends.
- Use Kaggle GPU resources whenever they provide meaningful computational benefit subject to verified native-runtime compatibility.
- Each new Kaggle campaign records actual native Python/version metadata/imported module versions, verifies required APIs/device availability, establishes a versioned target runtime profile, reproduces it in a separate local compatibility environment where feasible, verifies numerical stability/parity, and preserves the authoritative local reference environment. If native compatibility cannot be established, stop and escalate.

## Versioned native runtime profile

- Profile: **`kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1`**, version `1`; policy `kaggle_native_runtime_first`.
- K04.1 configuration: `configs/k04_1_kaggle_native_runtime.json` SHA-256 `7ed0aa148164a4c4aa551fb8b7824bb9f95160191d43dadd41679c56bfc829fb`.
- **Required Kaggle Install dependencies: NONE. Leave Kaggle Install dependencies completely empty.** CPU accelerator, internet disabled, external checkpoints none.

| Component | Owner-observed native Kaggle CPU | Original local K04 reference | Tested isolated compatibility env |
|---|---:|---:|---:|
| Python | 3.13.18 | 3.13.7 | 3.13.7 |
| NumPy | 2.1.3 | 2.5.5 | 2.1.3 |
| pandas | 2.3.3 | 2.3.3 | 2.3.3 |
| SciPy | 1.18.1 | 1.18.1 | 1.18.1 |
| XGBoost module | 3.5.0 | 3.5.0 (`xgboost-cpu==3.5.0`) | 3.5.0 (`xgboost==3.5.0`) |

The native distribution name is verified at runtime rather than assumed: exactly one compatible distribution `xgboost` or `xgboost-cpu` at version 3.5.0 must be present alongside imported module version 3.5.0; missing, mismatched or ambiguous multiple distributions fail before training with actionable diagnostics requesting Architect review. Python requirement is `>=3.13,<3.14`; Owner-observed native patch 3.13.18 is recorded, while the locally tested isolated compatibility environment uses Python 3.13.7 (same 3.13 minor series; patch-level 3.13.18 local reproduction not available).

- Backend verification: XGBoost CPU `device=cpu`, `tree_method=hist`; survival:cox and survival:aft CPU training/prediction probes finite and PASS; `cpu_execution_verified=True`; no GPU used.
- Original K04 notebook/config/provenance/parity/training-manifest hashes verified unchanged; M10/M11 historical evidence and all 19 raw CSVs verified unchanged; confirmation evidence untouched.

## Scientific contract preservation and full-data model verification

- Selected architecture `ENS_K02_XGBCOX_RANK`, complete 1,146-patient training population / 606 events / 540 censored, exact K04 scientific definition hash `8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc`; accepted K03/K04 features, preprocessing, objectives, hyperparameters, seeds, regularization, equal 1/3 weights, ECDF midrank normalization and risk direction unchanged.
- Reference local K04 full fit: 7.333 s worker wall / 193620 KiB peak RSS; native-compatible K04.1 full fit: 7.605 s worker wall / 196356 KiB peak RSS; notebook runs total 30.714 s / 212468 KiB peak RSS.
- Cross-runtime training membership, counts, study types, training-file hashes, raw/encoded feature columns and missingness masks, preprocessing state (medians/means/scales/support), model parameters, convergence and linear coefficients matched: membership `628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`; raw/encoded training value and preprocessing max differences 0.0; linear coefficient max abs diff `2.6020852139652106e-17`; training-reference/normalizer max abs diff `9.992007221626409e-16`.
- Documented model fingerprint differences from native NumPy 2.1.3 vs reference NumPy 2.5.5:
  - `component_a_aft_ecog`: model fingerprint equal `True`, reference fingerprint equal `True`.
  - `component_b_xgbcox_ecog`: model fingerprint equal `True`, reference fingerprint equal `True`.
  - `component_c_rank_transfer`: model fingerprint equal `False` (reference `6db1fe315ab244b6084d15d07dc845214d94b737fba043f628924c1c9effb102` vs native `bc3924789a16c82aad502c66111dfdb72944ea1b2473c929a6dc3b3e02d237f6`), reference fingerprint equal `False`; tiny floating-point difference documented, no hyperparameter or backend adjustment performed.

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

- Acceptance criteria passed for reference local vs native-compatible local and notebook: identical membership/raw semantics, valid convergence/finite predictions, identical patient alignment, ensemble Spearman >=0.999 on every cohort with >=2 patients, and max absolute normalized ensemble difference <=0.002 on every cohort (all observed ensemble differences were 0.0; single-patient batch subset has undefined Spearman and is reported as not evaluable).
- **Cross-runtime parity status:** `PASS`.
- Cross-runtime tolerances are prospective engineering compatibility thresholds, not statistical guarantees or evidence of improved leaderboard performance.

## Same-runtime local-vs-notebook parity and dynamic regression tests

- Native compatibility environment K04.1 local pipeline vs generated notebook parity: **PASS** (`native_same_runtime_parity_passes=True`); all six notebook-cohort training states, raw/encoded feature arrays/missingness, model parameters/fingerprints, training-reference ECDF references, component raw/normalized predictions, ensemble predictions, ranks/ties and submission IDs matched exactly with max abs diff 0.0.
- Reference local K04 profile same-runtime parity preserved from accepted M11 report SHA-256 `87a3fa5098322eb39ce616b593605c4206a3fd3d69ff07b73497033f27c654f1`: status `PASS`, exact diffs 0.0.
- Dynamic regression tests (native runtime local and notebook):
  - Six supplied placeholder patients: PASS (`True`).
  - 37-patient dynamic synthetic cohort (mixed study type, unseen categories, missing/duplicate ECOG, sparse tables, ignored extra target columns): PASS (`True`).
  - 23-patient structural trial-missingness cohort (all supplementary tables empty, tables ['PriorMED.csv', 'PriorRAD.csv', 'PriorSUR.csv', 'QS2.csv'] absent, patients preserved): PASS (`True`).
  - Row-order invariance, reversed order and independently shuffled supplementary tables: PASS (`True`).
  - Batch-composition invariance sizes 1/5/11: PASS (`True`).
  - Strict submission validation (`USUBJID,prediction`, UTF-8, finite numeric, dynamic IDs/sample-submission alignment, no extra columns/index): PASS (`True`).

## K04.1 notebook and deterministic generation

- Notebook: `notebooks/k04_1_native_runtime_ensemble.ipynb`; serialized size **512057 bytes** (<900,000); SHA-256 **`71dbc9a9f01673cda3c93533a38af7e126577d04b61ea4b827b292a365bff81d`**.
- Provenance: `reports/k04_1_notebook_provenance.json`; deterministic byte-for-byte regeneration matches: **True**; provenance verification against repository source definitions: **True**.
- Plain-readable source policy: no Base64/compressed/embedded archive/dynamic source execution/runtime module reconstruction/runtime package installs/network/external checkpoint imports; no stored outputs/execution counts; privacy scan PASS (no train or placeholder test patient identifiers in notebook/provenance/config/reports; aggregate-only committed reports).
- Notebook section 1 prints native runtime diagnostics, verifies the embedded configuration SHA and enforces native runtime verification before any model training. Required Kaggle settings: accelerator CPU, internet disabled, external checkpoints none, **Install dependencies completely empty**.

## Local runtime resources

- Compatibility campaign total session wall: 47.453 s; local-vs-notebook parity process campaign: 46.302 s; notebook generation: 0.427 s; deterministic regeneration check: 0.397 s; process peak RSS **184140 KiB**.
- All local verification was CPU-only; no GPU used; no Kaggle execution/submission; original local reference environment and existing isolated research environments unchanged.
- Limitation: local isolated compatibility environment reproduces numpy/pandas/scipy/xgboost native versions but uses Python 3.13.7 instead of Owner-observed Kaggle 3.13.18 and contains lifelines only because the local repository validation package import chain requires it; the K04.1 notebook itself does not import lifelines. Actual native Kaggle runtime verification happens inside the notebook before training and fails actionably on any mismatch.

## Protected evidence and release artifacts

- Protected historical verification: 326 M10-protected tracked files, 19 raw CSVs, original K04 config/notebook/provenance/parity/training manifest and M10/M11 reports unchanged; 4/4 M9.4B private artifacts verified unchanged (hash-only).
- Required deliverables: `configs/k04_1_kaggle_native_runtime.json`, `notebooks/k04_1_native_runtime_ensemble.ipynb`, `reports/K04_1_kaggle_native_runtime_compatibility.md`, `reports/k04_1_native_runtime_profile.json`, `reports/k04_1_cross_environment_parity.json`, `reports/k04_1_local_notebook_parity.json`, `reports/k04_1_notebook_provenance.json`, `reports/k04_1_runtime_resources.json`.

## Owner manual Kaggle execution instructions

1. Import `notebooks/k04_1_native_runtime_ensemble.ipynb` into a fresh Kaggle notebook and do not edit its source.
2. **Leave Kaggle Install dependencies completely empty.** Do not install, replace, downgrade or upgrade any package. Select **Accelerator: CPU**, **Internet: disabled**, and no external model checkpoints.
3. Attach the competition data at `/kaggle/input/competitions/novartis-breastcancer` with the standard split/table layout.
4. Run all cells top-to-bottom. Confirm Section 1 prints native runtime diagnostics and verifies profile `kaggle-native-python313-numpy213-pandas233-scipy1181-xgboost350-cpu-v1` before training (numpy 2.1.3, pandas 2.3.3, scipy 1.18.1, imported xgboost 3.5.0 from exactly one compatible distribution). If any version/API/backend differs, stop immediately and request Architect review; do not install or modify packages.
5. Confirm aggregate summary reports `ENS_K02_XGBCOX_RANK`, 1,146 training patients / 606 events / 540 censored, completed/converged fits, finite normalized predictions in [0,1], and native runtime verification PASS; verify `/kaggle/working/submission.csv` passes strict validation and dynamic sample-submission alignment when present.
6. Download/inspect `submission.csv` (exactly `USUBJID,prediction`, UTF-8, higher risk = earlier progression) and submit manually under Owner authority and competition limits. K04.1 does not submit automatically.

**Final full regression suite:** **363 passed, 0 failed, 0 skipped** in `261.19 s` (GNU wall `4:21.59`; user `339.26 s`, sys `4.45 s`, max RSS `393,172 KiB`; CPU-only). Project documentation (`AGENTS.md`, `README.md`, `docs/{ARCHITECTURE,DECISIONS,VALIDATION,EXPERIMENTS,STATUS,ROADMAP}.md`) records the permanent Kaggle Native Runtime First Policy and K04.1 evidence.

**Stop condition:** stop after K04.1 and await Architect review and Owner manual submission. No Kaggle execution/submission, confirmation re-access, model research or unauthorized configuration change.