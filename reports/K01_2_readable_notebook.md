# K01.2 — Human-Readable Kaggle Notebook

Date: 2026-12-22
Status: **COMPLETE locally / awaiting Architect review and Owner manual action**
Starting accepted repository commit: `d1ccfa8f7909054848943346e1c97e21b9986816`

## 1. Scope and result

Replaced the previously accepted compressed embedded-module Kaggle notebook packaging with ordinary, human-readable plain-Python notebook cells generated deterministically from the authoritative local repository. The locked scientific solution was not changed: candidate `B_ECOG` (`clinical_baseline + ecog`, 30 raw / 39 encoded features, `clinical_value_focused`, Ridge Cox `penalizer=0.1`, `l1_ratio=0.0`, frozen 974-patient development partition, higher prediction = greater progression risk, confirmation partition untouched). No Kaggle execution or submission was performed; no confirmation-partition performance was accessed.

### Notebook deliverable

Owner follow-up adjustments: (1) removed the separate Runtime dependency diagnostics section and all dependency version checks/comparisons/warnings; required libraries are imported directly in Section 1 without versions; (2) Plan B removed the `lifelines`/`autograd-gamma` dependency entirely by implementing the locked Cox model with an authoritative pure NumPy/SciPy Efron Ridge Cox solver (`src/novartis_pfs/modeling/cox_numpy.py`). No `!pip install`/runtime install commands were added.

- Path: `notebooks/k01_ecog_calibration.ipynb`
- SHA-256: `7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f`
- Size: 313,978 bytes
- Cells: 42 total — 11 Markdown, 31 plain-Python code cells
- Code-only: no stored outputs, no execution counts
- Nine documented Markdown sections in order:
  1. Configuration and imports
  2. Data loading and validation
  3. Feature engineering
  4. Frozen development partition reconstruction
  5. Fold-verified preprocessing
  6. Ridge Cox model training
  7. Test inference
  8. Submission generation and validation
  9. Aggregate execution summary

Each code cell begins with `from __future__ import annotations` and compiles independently. No compressed, Base64-encoded or obfuscated source payloads are present.

## 2. Authoritative source export and provenance

New modules:

- `src/novartis_pfs/deployment/k01_source_export.py`: AST-based readable source exporter. It starts from explicit section roots for K01 inference, resolves local imports and alias bindings, computes the transitive definition closure, classifies imports, deduplicates identical definitions, orders definitions by dependency, and rejects unresolved names, unreviewed external imports, naming collisions with differing source, and runtime local-project imports.
- `src/novartis_pfs/deployment/k01_notebook.py`: deterministic generator assembling ordinary notebook cells in the nine sections, embedding readable locked K01/M3 configuration JSON with SHA-256 checks, environment adapters, direct library imports, and provenance v2. Also contains the local notebook-cell executor used by tests/parity.
- `src/novartis_pfs/modeling/cox_numpy.py`: authoritative pure NumPy/SciPy Efron Ridge Cox solver for K01 (`fit_ridge_cox_numpy`), including covariate standardization, Efron tie handling, L2 penalty (`penalizer`, `l1_ratio=0.0`), lifelines-compatible Newton-Raphson/StepSizer convergence and centered partial-hazard prediction. No `lifelines`/`autograd-gamma` runtime dependency.

Source-preserving local refactor (behavior verified identical):

- `features/m5_factory.py` exposes `m5_feature_specs_for_k01_blocks`, `build_k01_ecog_feature_dataset`, and `build_k01_ecog_inference_features` so the notebook exports only the authoritative definitions required by `clinical_baseline + ecog` inference rather than every research block.
- `deployment/k01_pipeline.py` uses those selective builders for K01 production/inference. No prediction logic, feature definitions, preprocessing policy, model hyperparameters, or data partition changed.

Exported closure:

- 184 emitted authoritative source definitions from 11 local source files (185 original definitions minus one identical `ID_PATTERN` source definition shared by `modeling/types.py` and `validation/splits.py`, emitted once and recorded as deduplicated).
- 4,540 source definition lines, exported verbatim (with readable source comments giving origin file/line range, kind, symbol, and definition SHA-256).
- Local import alias resolved: `m4_feature_manifest = feature_manifest`.
- External imports limited to stdlib plus direct imports of `numpy`, `pandas`, and `scipy` (`from scipy.linalg import solve` for the pure Cox Newton step); no `lifelines`/`autograd-gamma`, no separate dependency diagnostics section, no dependency version checks/comparisons/warnings; no XGBoost, GPU, or research-only modules.
- Source definitions grouped into sections: Section 1 (16), Section 2 (38), Section 3 (56), Section 4 (30), Section 5 (18), Section 6 (18), Section 7 (1), Section 8 (5), Section 9 (2). Synthetic environment and execution cells are clearly marked as notebook-generated adapters in provenance.
- No unrelated research definitions (e.g., XGBoost model fit, M5 campaign runner, full M5 dataset wrapper) are exported.

### Provenance manifest

- Path: `reports/k01_notebook_provenance.json` (schema `k01-notebook-provenance-v2`)
- SHA-256: `96b45e688b59d2b6547a9042377840ea53f543de0bae3bac18b4fd1582c6be5a`
- Records: starting repository commit (`d1ccfa8f...`), scientific starting checkpoint (`449abfb3...`), locked config path/SHA-256, M3 validation config SHA-256, notebook SHA-256/size/cell counts, all 9 section Markdown/code cell mappings, generated-adapter cell records, and for every emitted definition: original source file/module, symbols, kind, source line range, source file SHA-256, source definition SHA-256, notebook cell index/id mapping, dependency names, alias bindings, equivalent deduplicated source locations, and source/payload policy scan results.
- `source_provenance.source_file_hashes_sha256` records the canonical hash over all 11 source file hashes; `source_definition_hashes_sha256` records the hash over all definition locations/hashes.
- Provenance verification in parity confirmed every source file hash and definition hash against the repository and confirmed each exact source snippet appears verbatim in its mapped notebook cell.

### Permanent architecture requirements enforced

The generated notebook and automated scans confirm absence of:

- Base64-encoded source code (`base64` string/import absent)
- Compressed source payloads (`zlib`/compressed modules absent)
- Embedded ZIP archives containing Python modules
- Runtime extraction/reconstruction of project modules (`_MODULE_B64`, `_BUNDLE_DIR`, importlib module loading of project code absent)
- Dynamic execution of source strings (`exec()`/`eval()`/`compile()` calls absent; `re.compile` method calls are ordinary regex compilation)
- Obfuscated Python
- Runtime imports from local repository (`novartis_pfs` import nodes absent; script only appears in readable source-location comments/docstrings)
- Runtime pip installation or custom wheelhouse logic
- Base64-like large payload literals (pattern scan absent)

Regression tests plus generator-time validation perform AST compile checks on every cell, inspect import nodes (including nested imports), inspect dynamic call names, scan forbidden text patterns, verify all nine section headings, and verify every code cell has the `__future__` annotation import.

## 3. Kaggle execution environment (K01.1 preserved)

- Internet access remains prohibited; notebook makes no network calls and requires no GitHub/external source artifact.
- Default competition data root remains exactly `/kaggle/input/competitions/novartis-breastcancer`, validated dynamically for `train.csv`, `test.csv`, `train/` and `test/` plus the eight supplementary table pairs; local overrides `K01_DATA_ROOT`, `K01_INFERENCE_ROOT`, `K01_INFERENCE_SPLIT`, `K01_SUBMISSION_PATH` remain configurable.
- Dependencies documented for Kaggle Notebook Settings → **Install dependencies**: `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`. No `lifelines`/`autograd-gamma`; no runtime pip installation or custom wheelhouse/offline bundle logic exists.
- There is no separate Runtime dependency diagnostics section. Section 1 imports required libraries directly (`import numpy as np`, `import pandas as pd`, `import scipy`, `from scipy.linalg import solve`) with no versions, checks, comparisons or warnings. No runtime installation commands were added. The K01 Cox backend is pure NumPy/SciPy (`fit_ridge_cox_numpy`), not lifelines.
- Dynamic test cohort handling, exact USUBJID string/order preservation, strict `USUBJID,prediction` UTF-8 validation, finite non-Boolean/non-complex prediction checks, sample-submission dynamic alignment, and output `/kaggle/working/submission.csv` are preserved.

## 4. Three-way verification

Command: `.venv/bin/python scripts/verify_k01_parity.py`
Evidence: `reports/k01_local_notebook_parity.json` (schema `k01-local-notebook-parity-v2`)
Evidence SHA-256: `1e8cd1ed49d534625a78cc76fed87e50ee72755bb8d7e5085ef04774a659270d`
Result: **PASS**

Compared three implementations on identical inputs:

1. Authoritative local pipeline execution.
2. Archived accepted K01.1 notebook retrieved from commit `d1ccfa8f...` (expected SHA-256 `8711705585671c765b7ff087a9a8211d7144d26460810d7d3a6e7d2c5e7e866b`, matched).
3. New K01.2 human-readable notebook (pure NumPy/SciPy Cox backend).

All three pairwise comparisons passed:

- Training membership fingerprint: 974 development patients, 172 confirmation untouched, split fingerprints verified, target counts equal.
- Raw features: names/order equal, missingness masks equal, values max abs diff `0.0` (exact).
- Encoded features: 39 columns, names/order equal, missingness masks equal, values max abs diff `0.0` (tolerance `1e-12`).
- Fitted model: `ridge_cox`, `penalizer=0.1`, `l1_ratio=0.0`, 39 parameter names/order equal; local vs new pure notebook max abs diff `0.0`; archived K01.1 lifelines vs pure solver max abs diff `4.79e-16`, all `converged`, finite positive predictions.
- Inference predictions: 6 rows, feature names/order/values/missingness exact; local vs new pure notebook max abs diff `0.0`; archived K01.1 lifelines vs pure solver max abs diff `3.89e-15` (max relative `5.38e-15`), identical ranks, Spearman `1.0`.
- Submission files: ID order equal, prediction max abs diff `0.0`, all pass strict validation; dynamic sample-submission alignment validated for all (6 rows).
- Synthetic 37-row dynamic inference fixture (mixed STUDYTYPE, unseen categories, missing ECOG patients, duplicate ECOG keys, missing optional measurements, extra target columns ignored, dynamic sample submission): all three implementations produce 37 rows, identical ID order; local vs new pure max abs diff `0.0`; archived lifelines vs pure max abs diff `7.33e-15`; identical ranks; all submission validations PASS; dynamic sample summary validated (37 rows).
- Determinism: regenerated notebook matches committed notebook byte-for-byte; provenance source definition hashes and cell mappings match repository and notebook.
- The archived K01.1 notebook was executed without modification; new notebook needs no source bundle.

Additional test execution on the new notebook with a separate 5-row dynamic synthetic fixture also passed (row count 5, exact ID order, sample alignment, no patient rows printed, dependency/locked-config messages present).

## 5. Tests and resource measurements

- Full command: `.venv/bin/python -m pytest -q`
- Result: **129 passed, 0 failed, 0 skipped** (38.10 s; `/usr/bin/time` wall 38.44 s, process max RSS 225,524 KiB).
- Focused coverage added/updated in `tests/test_k01_notebook_evidence.py`:
  - readable provenance v2 structure, exact source-slice hashes, cell mapping, alias/dedup records, deterministic regeneration;
  - no encoded/compressed payloads, no embedded modules/runtime reconstruction, no dynamic source execution, no runtime local-project imports, no runtime install/wheelhouse terms, all cell compile checks, nine ordered section headings;
  - three-way parity evidence all pair fields, archived K01.1 SHA-256, provenance-to-repo/cell verification, synthetic 37-row all pairs;
  - actual notebook execution on dynamic synthetic fixture;
  - preserved evidence integrity, frozen raw/M3 hashes, no patient identifiers in committed K01 artifacts, locked config unchanged;
  - permanent human-readable architecture phrases recorded in AGENTS.md/docs;
  - pure NumPy/SciPy Cox solver validation, lifelines differential tests, input/prediction contracts and no-lifelines-import check (`tests/test_cox_numpy.py`).
- Existing `tests/test_k01_support.py` synthetic dynamic-cohort tests remain intact (arbitrary size 1/3/17/137, mixed STUDYTYPE, missing/empty tables, unseen categories, duplicate keys, row order, invalid IDs, extra target columns, strict submission validation).
- Measured resources (local CPU): notebook generation 1.15 s wall / 157,876 KiB peak RSS; three-way parity 6.62 s wall / 177,432 KiB peak RSS (four notebook executions); full test suite 38.10 s / process max RSS 225,524 KiB; K01 verification refresh (pure solver fixed+robustness) 77.38 s / 246,220 KiB; actual Kaggle runtime not measured. Parity report regeneration is deterministic (identical SHA-256 across consecutive runs).

## 6. Evidence hashes and files

- `notebooks/k01_ecog_calibration.ipynb` — `7c64c497271d9f5069148ff85de5375b0e73bd85b48f90a8aabf408d9016f82f` (313,978 bytes; 42 cells)
- `reports/k01_notebook_provenance.json` — `96b45e688b59d2b6547a9042377840ea53f543de0bae3bac18b4fd1582c6be5a`
- `reports/k01_local_notebook_parity.json` — `1e8cd1ed49d534625a78cc76fed87e50ee72755bb8d7e5085ef04774a659270d`
- `reports/k01_fixed_config_cv.json` — `469cf17bfade99c13865a3fbfe1393bc115d47a3058a49be64e94aab22f7d74e`
- `reports/k01_robustness_results.json` — `93a989546a7a02742f8dea5dcd010088539430da1a4b3c4929c29e38103d279b`
- `reports/K01_2_readable_notebook.md` — this report
- Updated source/generator/tests/docs: `src/novartis_pfs/deployment/k01_source_export.py`, `k01_notebook.py`, `k01_parity.py`, `src/novartis_pfs/features/m5_factory.py`, `src/novartis_pfs/modeling/cox_numpy.py`, `src/novartis_pfs/deployment/k01_pipeline.py`, `k01_verification.py`, `configs/k01_calibration.json` (backend metadata), `scripts/generate_k01_notebook.py`, `scripts/verify_k01_parity.py`, `tests/test_k01_notebook_evidence.py`, `tests/test_cox_numpy.py`, `AGENTS.md`, `README.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md` (ADR-030..033), `docs/EXPERIMENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`, `reports/K01_calibration_readiness.md`, `reports/K01_offline_dependency_report.md`.
- Locked scientific objective/features/preprocessing/partition unchanged; `configs/k01_calibration.json` metadata updated for pure NumPy/SciPy backend and hash refreshed to `3c86388f0f9255187c39737cbbe47a77556acb8638ccf935d02916dc6ab5b950`; M3 manifest `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`; M3 config `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502`; 19/19 raw CSVs and M3/M4/M5 evidence preserved; zero patient IDs embedded in notebook/config/reports.

## 7. Unresolved limitations and compatibility notes

- Actual Kaggle execution environment remains unverified until Owner manual execution; K01.1 environment contract is preserved, and local parity uses the pinned local runtime (`python 3.13.7`, `numpy 2.5.5`, `pandas 2.3.3`, `scipy 1.18.1`); `lifelines 0.30.3` remains only in the local validation/parity environment, not in the notebook runtime.
- The three-way parity script retrieves the archived K01.1 notebook from the accepted Git commit `d1ccfa8f...`, so running it requires that commit in repository history; the SHA-256 is verified against the expected archived value before execution. The committed parity JSON captures the verified result.
- The notebook embeds readable locked K01 and M3 configuration JSON and source provenance comments; it contains no patient records/IDs, OOF predictions, precomputed test predictions, credentials or notebook outputs.
- Local source comments/docstrings may mention package module paths; they are not runtime imports. Tests enforce absence of local-project import nodes, including nested imports. The locked M3 validation configuration embedded in the notebook still contains its original metric-reference metadata string naming `lifelines.utils.concordance_index`; this is locked validation metadata only, not an import, dependency or runtime call. The K01 notebook imports and uses no lifelines code.
- No trial outcomes exist locally; no clinical/trial claims or confirmation-partition evaluation are introduced. Full 1,146-patient refit remains deferred and unauthorized.

## 8. Decision / next action

**READY_FOR_ARCHITECT_REVIEW.** No autonomous Kaggle execution or submission; stop for Architect review and Owner manual action.
