# M34A Manual Kaggle Reproduction Instructions (BLOCKED — DO NOT RUN YET)

**Current principal status:** `M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION`
**K07 generated:** `False`
**K07 ready:** `False`
**Reference:** `other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb` SHA-256 `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c`; goodpjw2008 LB 0.74 edition; Owner-stated Kaggle version 6.

## 1. Stop conditions before any manual execution

Do not generate or execute K07 until all of the following are resolved in writing in a later milestone authorization:

- Architect/Owner compliance ruling on C01 fixed public-board-derived coefficients (`SHARES`, `RESOLVED`, `CORE_WEIGHTS`, `G_STEP`, `WEIGHTS`, `FREE_TIME`) and C02 live trial public-score solver (`L26_*`, `l26_apply`).
- Exact pinned external assets and licenses for TabPFN v2 (package/wheels/classifier/regressor checkpoints, Prior Labs License 1.1) and SurvivalPFN v0.1 (package source/checkpoint, packed dataset license).
- Owner-approved POLICY B/D exception text and explicit authorization for non-native offline assets/packages; base Kaggle libraries preserved unchanged; no runtime pip installer unless a narrowly scoped exception is explicitly approved (proposed `M34A-EX-01` is NOT granted/applied).
- Architect/Owner decisions on masked opaque code use (C06), PriorMED linked fields and P1/P2/P3 temporal validator (C07), transductive cohort dependence (C08), and study-specific reproduction scope (C10).
- Exact checkpoint SHA-256/wheel hashes recorded and verified before load; checkpoint deserialization safety reviewed.
- Explicit separate authorization to generate K07 notebook and update release registry; manual submission remains Owner-only.

## 2. Exact Kaggle runtime settings (when qualified)

- Notebook type: CPU only; accelerator `none`; CUDA unavailable/not used.
- Internet: disabled (`isInternetEnabled=false`).
- Kaggle `Install dependencies`: leave completely empty; never modify/upgrade/reinstall/shadow native packages.
- Preserve native preinstalled libraries: Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, PyTorch 2.11.0+cpu. Confirm actual runtime metadata/API probes before training.
- Do not accept licenses/agreements for Owner; do not download models/assets at runtime; no external patient data; no hidden-label access.
- Reported original runtime: 42m32s (Owner); local snapshot papermill duration 2530.613 s (~42.18 min); allow sufficient Kaggle CPU session time; no guarantee of reproduction parity.

## 3. Required Kaggle inputs / attachments (only after authorization)

| Input | Kaggle reference | Expected mount/access | Exact identity required before use | Current local status |
|---|---|---|---|---|
| Competition data | competition `novartis-breastcancer` | `/kaggle/input/competitions/novartis-breastcancer` with 19 CSVs/train/test/sample_submission | standard competition files; dynamic test loading | present locally unchanged |
| SurvivalPFN offline dataset | `leoprovorov/survivalpfn-v01-offline` | under `/kaggle/input`; source `rglob('survivalpfn_v0.1.pt')` and `survival_estimator.py` code | `survivalpfn_v0.1.pt` 75,435,990 bytes SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb`; exact package code commit `cbf857878f4bed0116d6a724282fdcad52662ffd`; verify packed dataset license | local ignored checkpoint SHA verified; package absent native |
| TabPFN offline wheels | `prvsiyan/tabpfn-offline-wheels` | `/kaggle/input/**/*.whl` matching `tabpfn-offline-wheels` in original; pinned filenames/hashes required | exact wheel names, versions, sizes, SHA-256; dependency closure; approved import path (no runtime pip) | absent locally; runtime pip prohibited |
| TabPFN v2 models | `prior-labsai/tabpfn-v2-models/Other/default/1` | source glob `/kaggle/input/**/tabpfn-v2-{classifier,regressor}.ckpt` | exact filenames/revision/sizes/SHA-256; Prior Labs License 1.1 terms/attribution/naming/competition/redistribution clearance; no files verified yet | absent locally |

## 4. Required notebook/output behavior after qualification

- K07 path if future authorized: `notebooks/releases/k07_competitive_reference_replication.ipynb`; K06 remains preserved/not replaced; do not generate before authorization.
- Human-readable plain Python cells; no Base64/compressed source, no exec, no runtime repo imports, no network/install/checkpoint download; embed required attribution and license notices.
- Preserve original pipeline exactly: seven-ranker blend, probit, interval hazard, Cox trio, Day100/SurvivalPFN, clinical pairs, study model, K/W/P blocks, TabPFN classifier/regressor, RMST12 PFT, fixed shares/weights, study-specific ranking, trial checks/G step and final adjustment. Do not merge K06 or substitute models.
- Load data dynamically from competition root; read `train.csv`, `test.csv`, `sample_submission.csv` and 8 tables; train on all 1,146 training patients only; no test-row student activation (`h081_*`, `prior_records` remain disabled).
- Produce `/kaggle/working/submission.csv` UTF-8 with exact two-column header, one finite numeric non-Boolean/non-complex prediction per test patient, exact ID set/string alignment, no duplicates/extras/missing; values in (0,1] as source rank01.
- Report aggregate diagnostics only; no patient IDs, patient-level predictions, hidden outcomes or raw rows in committed reports; do not auto-submit.

## 5. Proposed narrow exception text (NOT granted, NOT applied)

`M34A-EX-01`: For a future explicitly authorized K07 manual Kaggle CPU reproduction only, preserve all Kaggle native base libraries unchanged and keep Kaggle Install dependencies empty; Owner pre-attaches exact reviewed offline SurvivalPFN and TabPFN wheel/model assets with recorded filenames, versions, sizes and SHA-256 verified before import/deserialization; Architect/Owner first clear Prior Labs License 1.1 attribution/naming/competition/redistribution terms and SurvivalPFN packed dataset license; permit only the minimum scoped non-native package/source loading required for those exact pinned assets (no network, no downloads, no runtime pip installer/overlay unless separately approved, no base-library modification); no checkpoint loading before hash/provenance verification; no public-score-based weight optimization/leaderboard probing/hidden-outcome reconstruction beyond a separately approved exact-reproduction compliance ruling.

## 6. Post-execution return

Owner manually runs K07 only after explicit authorization and returns aggregate execution diagnostics/result for review; only then can reproduction parity/leaderboard behavior be assessed. Public reference 0.74 is not evidence our reproduction achieves 0.74. Stop after M34A.
