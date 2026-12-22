# K01.2 — Human-Readable Kaggle Notebook

Date: 2026-12-22
Status: **COMPLETE locally / awaiting Architect review and Owner manual action**
Starting accepted repository commit: `d1ccfa8f7909054848943346e1c97e21b9986816`

## 1. Scope and result

Replaced the previously accepted compressed embedded-module Kaggle notebook packaging with ordinary, human-readable plain-Python notebook cells generated deterministically from the authoritative local repository. The locked scientific solution was not changed: candidate `B_ECOG` (`clinical_baseline + ecog`, 30 raw / 39 encoded features, `clinical_value_focused`, Ridge Cox `penalizer=0.1`, `l1_ratio=0.0`, frozen 974-patient development partition, higher prediction = greater progression risk, confirmation partition untouched). No Kaggle execution or submission was performed; no confirmation-partition performance was accessed.

### Notebook deliverable

Owner follow-up adjustment: all dependency version checks/comparisons/warnings were removed from Section 2; availability-only diagnostics remain; no `!pip install`/runtime install commands were added.

- Path: `notebooks/k01_ecog_calibration.ipynb`
- SHA-256: `f815b75906bff130976d3dcd61bf76acb437cb8077c15f0ef8fa2050ece383c2`
- Size: 303,277 bytes
- Cells: 43 total — 12 Markdown, 31 plain-Python code cells
- Code-only: no stored outputs, no execution counts
- Ten documented Markdown sections in order:
  1. Configuration and imports
  2. Runtime dependency diagnostics
  3. Data loading and validation
  4. Feature engineering
  5. Frozen development partition reconstruction
  6. Fold-verified preprocessing
  7. Ridge Cox model training
  8. Test inference
  9. Submission generation and validation
  10. Aggregate execution summary

Each code cell begins with `from __future__ import annotations` and compiles independently. No compressed, Base64-encoded or obfuscated source payloads are present.

## 2. Authoritative source export and provenance

New modules:

- `src/novartis_pfs/deployment/k01_source_export.py`: AST-based readable source exporter. It starts from explicit section roots for K01 inference, resolves local imports and alias bindings, computes the transitive definition closure, classifies imports, deduplicates identical definitions, orders definitions by dependency, and rejects unresolved names, unreviewed external imports, naming collisions with differing source, and runtime local-project imports.
- `src/novartis_pfs/deployment/k01_notebook.py`: deterministic generator assembling ordinary notebook cells in the ten sections, embedding readable locked K01/M3 configuration JSON with SHA-256 checks, environment adapters, dependency diagnostics, and provenance v2. Also contains the local notebook-cell executor used by tests/parity.

Source-preserving local refactor (behavior verified identical):

- `features/m5_factory.py` exposes `m5_feature_specs_for_k01_blocks`, `build_k01_ecog_feature_dataset`, and `build_k01_ecog_inference_features` so the notebook exports only the authoritative definitions required by `clinical_baseline + ecog` inference rather than every research block.
- `deployment/k01_pipeline.py` uses those selective builders for K01 production/inference. No prediction logic, feature definitions, preprocessing policy, model hyperparameters, or data partition changed.

Exported closure:

- 175 emitted authoritative source definitions from 10 local source files (176 original definitions minus one identical `ID_PATTERN` source definition shared by `modeling/types.py` and `validation/splits.py`, emitted once and recorded as deduplicated).
- 4,339 source definition lines, exported verbatim (with readable source comments giving origin file/line range, kind, symbol, and definition SHA-256).
- Local import alias resolved: `m4_feature_manifest = feature_manifest`.
- External imports limited to stdlib plus `numpy`/`pandas` (with availability-only diagnostic checking `numpy`, `pandas`, `scipy`, `lifelines`, and `lifelines.CoxPHFitter` imported inside exported `fit_cox_model`); no dependency version checks/comparisons/warnings; no XGBoost, GPU, or research-only modules.
- Source definitions grouped into sections: Section 1 (16), Section 3 (38), Section 4 (56), Section 5 (30), Section 6 (18), Section 7 (9), Section 8 (1), Section 9 (5), Section 10 (2). Section 2 contains runtime diagnostics/third-party imports; synthetic environment and execution cells are clearly marked as notebook-generated adapters in provenance.
- No unrelated research definitions (e.g., XGBoost model fit, M5 campaign runner, full M5 dataset wrapper) are exported.

### Provenance manifest

- Path: `reports/k01_notebook_provenance.json` (schema `k01-notebook-provenance-v2`)
- SHA-256: `a5d5a8b3d6e09102be5696d7a22fe7ab5979c1b313c0ef55bb134b9c78b5180b`
- Records: starting repository commit (`d1ccfa8f...`), scientific starting checkpoint (`449abfb3...`), locked config path/SHA-256, M3 validation config SHA-256, notebook SHA-256/size/cell counts, all 10 section Markdown/code cell mappings, generated-adapter cell records, and for every emitted definition: original source file/module, symbols, kind, source line range, source file SHA-256, source definition SHA-256, notebook cell index/id mapping, dependency names, alias bindings, equivalent deduplicated source locations, and source/payload policy scan results.
- `source_provenance.source_file_hashes_sha256` records the canonical hash over all 10 source file hashes; `source_definition_hashes_sha256` records the hash over all definition locations/hashes.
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

Regression tests plus generator-time validation perform AST compile checks on every cell, inspect import nodes (including nested imports), inspect dynamic call names, scan forbidden text patterns, verify all ten section headings, and verify every code cell has the `__future__` annotation import.

## 3. Kaggle execution environment (K01.1 preserved)

- Internet access remains prohibited; notebook makes no network calls and requires no GitHub/external source artifact.
- Default competition data root remains exactly `/kaggle/input/competitions/novartis-breastcancer`, validated dynamically for `train.csv`, `test.csv`, `train/` and `test/` plus the eight supplementary table pairs; local overrides `K01_DATA_ROOT`, `K01_INFERENCE_ROOT`, `K01_INFERENCE_SPLIT`, `K01_SUBMISSION_PATH` remain configurable.
- Dependencies remain documented for Kaggle Notebook Settings → **Install dependencies**: `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `lifelines==0.30.3`. No runtime pip installation or custom wheelhouse/offline bundle logic exists.
- Section 2 now performs availability-only diagnostics for `numpy`, `pandas`, `scipy` and `lifelines` to confirm importability, prints a simple availability message, and performs **no dependency version checks, comparisons or mismatch warnings** (Owner-directed follow-up to K01.2). No runtime installation commands were added.
- Dynamic test cohort handling, exact USUBJID string/order preservation, strict `USUBJID,prediction` UTF-8 validation, finite non-Boolean/non-complex prediction checks, sample-submission dynamic alignment, and output `/kaggle/working/submission.csv` are preserved.

## 4. Three-way verification

Command: `.venv/bin/python scripts/verify_k01_parity.py`
Evidence: `reports/k01_local_notebook_parity.json` (schema `k01-local-notebook-parity-v2`)
Evidence SHA-256: `16d25223322fcc2f3c5a4875ad0f98c6ab9f779b97c14c30cfe1e03768c00fc9`
Result: **PASS**

Compared three implementations on identical inputs:

1. Authoritative local pipeline execution.
2. Archived accepted K01.1 notebook retrieved from commit `d1ccfa8f...` (expected SHA-256 `8711705585671c765b7ff087a9a8211d7144d26460810d7d3a6e7d2c5e7e866b`, matched).
3. New K01.2 human-readable notebook.

All three pairwise comparisons passed:

- Training membership fingerprint: 974 development patients, 172 confirmation untouched, split fingerprints verified, target counts equal.
- Raw features: names/order equal, missingness masks equal, values max abs diff `0.0` (exact).
- Encoded features: 39 columns, names/order equal, missingness masks equal, values max abs diff `0.0` (tolerance `1e-12`).
- Fitted model: `ridge_cox`, `penalizer=0.1`, `l1_ratio=0.0`, 39 parameter names/order equal, max abs diff `0.0`, all `converged`, finite positive predictions.
- Inference predictions: 6 rows, feature names/order/values/missingness exact, prediction max abs diff `0.0`, max relative diff `0.0`, identical ranks, Spearman `1.0`.
- Submission files: ID order equal, prediction max abs diff `0.0`, all pass strict validation; dynamic sample-submission alignment validated for all (6 rows).
- Synthetic 37-row dynamic inference fixture (mixed STUDYTYPE, unseen categories, missing ECOG patients, duplicate ECOG keys, missing optional measurements, extra target columns ignored, dynamic sample submission): all three implementations produce 37 rows, identical ID order, prediction max abs diff `0.0` across every pair, identical ranks, all submission validations PASS, dynamic sample summary validated (37 rows).
- Determinism: regenerated notebook matches committed notebook byte-for-byte; provenance source definition hashes and cell mappings match repository and notebook.
- The archived K01.1 notebook was executed without modification; new notebook needs no source bundle.

Additional test execution on the new notebook with a separate 5-row dynamic synthetic fixture also passed (row count 5, exact ID order, sample alignment, no patient rows printed, dependency/locked-config messages present).

## 5. Tests and resource measurements

- Full command: `.venv/bin/python -m pytest -q`
- Result: **126 passed, 0 failed, 0 skipped** (52.84 s; `/usr/bin/time` wall 53.34 s, process max RSS 223,704 KiB).
- Focused coverage added/updated in `tests/test_k01_notebook_evidence.py`:
  - readable provenance v2 structure, exact source-slice hashes, cell mapping, alias/dedup records, deterministic regeneration;
  - no encoded/compressed payloads, no embedded modules/runtime reconstruction, no dynamic source execution, no runtime local-project imports, no runtime install/wheelhouse terms, all cell compile checks, ten ordered section headings;
  - three-way parity evidence all pair fields, archived K01.1 SHA-256, provenance-to-repo/cell verification, synthetic 37-row all pairs;
  - actual notebook execution on dynamic synthetic fixture;
  - preserved evidence integrity, frozen raw/M3 hashes, no patient identifiers in committed K01 artifacts, locked config unchanged;
  - permanent human-readable architecture phrases recorded in AGENTS.md/docs.
- Existing `tests/test_k01_support.py` synthetic dynamic-cohort tests remain intact (arbitrary size 1/3/17/137, mixed STUDYTYPE, missing/empty tables, unseen categories, duplicate keys, row order, invalid IDs, extra target columns, strict submission validation).
- Measured resources (local CPU): notebook generation 1.53 s wall / 156,960 KiB peak RSS (`/usr/bin/time`); three-way parity 9.42 s wall / 175,920 KiB peak RSS including four notebook executions; full test suite 52.84 s / process max RSS 223,704 KiB. Parity report regeneration is deterministic (identical SHA-256 across consecutive runs). Actual Kaggle runtime not measured.

## 6. Evidence hashes and files

- `notebooks/k01_ecog_calibration.ipynb` — `f815b75906bff130976d3dcd61bf76acb437cb8077c15f0ef8fa2050ece383c2` (303,277 bytes; 43 cells)
- `reports/k01_notebook_provenance.json` — `a5d5a8b3d6e09102be5696d7a22fe7ab5979c1b313c0ef55bb134b9c78b5180b`
- `reports/k01_local_notebook_parity.json` — `16d25223322fcc2f3c5a4875ad0f98c6ab9f779b97c14c30cfe1e03768c00fc9`
- `reports/K01_2_readable_notebook.md` — this report
- Updated source/generator/tests/docs: `src/novartis_pfs/deployment/k01_source_export.py`, `k01_notebook.py`, `k01_parity.py`, `src/novartis_pfs/features/m5_factory.py`, `src/novartis_pfs/deployment/k01_pipeline.py` (source-preserving selection refactor), `scripts/generate_k01_notebook.py`, `scripts/verify_k01_parity.py`, `tests/test_k01_notebook_evidence.py`, `AGENTS.md`, `README.md`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md` (ADR-030), `docs/EXPERIMENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`, `reports/K01_calibration_readiness.md`, `reports/K01_offline_dependency_report.md`.
- Frozen scientific references unchanged: `configs/k01_calibration.json` SHA-256 `d912524b25318ea14968b98e8be87e0f69242f23a2c8f6d3533b7ddbd719c021`; M3 manifest `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`; M3 config `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502`; 19/19 raw CSVs and M3/M4/M5 evidence preserved; zero patient IDs embedded in notebook/config/reports.

## 7. Unresolved limitations and compatibility notes

- Actual Kaggle execution environment remains unverified until Owner manual execution; K01.1 environment contract is preserved, and local parity uses the pinned local runtime (`python 3.13.7`, `numpy 2.5.5`, `pandas 2.3.3`, `scipy 1.18.1`, `lifelines 0.30.3`).
- The three-way parity script retrieves the archived K01.1 notebook from the accepted Git commit `d1ccfa8f...`, so running it requires that commit in repository history; the SHA-256 is verified against the expected archived value before execution. The committed parity JSON captures the verified result.
- The notebook embeds readable locked K01 and M3 configuration JSON and source provenance comments; it contains no patient records/IDs, OOF predictions, precomputed test predictions, credentials or notebook outputs.
- Local source comments/docstrings may mention package module paths; they are not runtime imports. Tests enforce absence of local-project import nodes, including nested imports.
- No trial outcomes exist locally; no clinical/trial claims or confirmation-partition evaluation are introduced. Full 1,146-patient refit remains deferred and unauthorized.

## 8. Decision / next action

**READY_FOR_ARCHITECT_REVIEW.** No autonomous Kaggle execution or submission; stop for Architect review and Owner manual action.
