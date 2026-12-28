# M22.1 — Documentation Comparator Attribution Erratum

**Date:** 2026-12-27

**Milestone:** M22.1

**Status:** PASS — historical M22 conclusions and decisions unchanged

**M22 config SHA-256:** `79dbd844286daab185febd9c28bd19fb8a173069696a12205c4d0edaecc6d2a4`

**M22 experiment fingerprint:** `8a8d245c069c39cc44e57ffb5903f66d8607155108ab7a9fa3d3e7baa2389fe8`

**Historical M22 documentation report SHA-256:** `4ea1a2154e415842b28764f4b3d0ae1b9315b2a04eb135346ffc70b257d13135`

## 1. Scope and preservation

- Versioned reporting correction only; no survival model fitting, refitting, re-selection, feature change or threshold change was performed.
- Historical M22 report `reports/m22_documentation_sensitivity.json` remains byte-unchanged.
- Historical M22 decision assessment and all other accepted M22 scientific evidence remain unchanged.
- Corrected report: `reports/m22_1_documentation_sensitivity.json`; integrity audit: `reports/m22_1_comparator_integrity.json`; payload comparison: `reports/m22_1_scientific_payload_comparison.json`.

## 2. Root cause and exact comparator semantics

- In `src/novartis_pfs/m22/pair_diagnostics.py`, `diagnostic_minus_ensemble_primary` was always computed as `diagnostic_primary - ensemble_primary`.
- For standalone candidate rows, `diagnostic_primary` was standalone `D01` primary and `ensemble_primary` was the corresponding ensemble `E_k` primary. That field is therefore a heterogeneous cross-panel comparison, not a standalone homogeneous comparison.
- For ensemble rows, `diagnostic_primary` was `ED01` and `ensemble_primary` was the candidate ensemble primary, so the historical field was homogeneous on those rows.
- Warning condition 3 did **not** use this mislabeled field. It separately used `D01` versus the candidate standalone primary for standalone rows and `ED01` versus the candidate ensemble primary for ensemble rows. All warning condition-3 values matched the homogeneous comparators exactly.

## 3. Corrected explicitly named fields

For each candidate the corrected report provides both matched homogeneous fields and explicitly labeled heterogeneous descriptive cross-panel comparisons:

- `standalone_diagnostic_minus_standalone_candidate` = `D01_primary - corresponding standalone candidate primary`.
- `ensemble_diagnostic_minus_ensemble_candidate` = `ED01_primary - corresponding ensemble candidate primary`.
- `homogeneous_diagnostic_minus_candidate` = the candidate-kind-matched homogeneous difference used by warning condition 3.
- `heterogeneous_descriptive_cross_panel_comparisons` retains the cross-panel values with an explicit heterogeneous-descriptive label.
- The historical field is retained under `historical_m22_field_preserved_for_audit` with its original value and exact code semantics; no supplementary comparison was silently deleted.

### Key B02_BURDEN values

- Standalone B02 primary: `0.6445624799384678`; standalone D01 diagnostic: `0.6431564540576015`.
- Correct homogeneous standalone difference `D01 - B02`: `-0.0014060258808664` (expected `-0.0014060258808663`).
- Ensemble E02 primary: `0.6503941641502174`; ensemble ED01 diagnostic: `0.6503419613107820`.
- Correct homogeneous ensemble difference `ED01 - E02`: `-0.0000522028394354` (expected `-0.0000522028394354`).
- Historical heterogeneous field `D01 - E02`: `-0.0072377100926160` (expected `-0.0072377100926160`), now explicitly labeled heterogeneous descriptive.

## 4. Comparator integrity and decisions

- Candidates checked: 18 (9 standalone, 9 ensemble).
- Historical field values reproduced by the audited code path: 18/18.
- Condition-3 comparator matches: 18/18.
- Qualification decisions changed: `False`.
- Principal status unchanged: `M22_TOXICITY_REPRESENTATION_PROMISING`.
- Warning candidates unchanged: B03_BURDEN_BREADTH, B04_PREVALENCE_POOL, B05_COMPOSITION, B09_SET_SVD2, B10_CONDITIONAL_BURDEN, E02, E03, E04, E05, E08, E10.

## 5. Scientific payload comparison

- Status: `PASS`; scientific results and decisions unchanged: `True`.
- Historical non-comparator fields checked unchanged: 190; all unchanged: `True`.
- Historical M22 report modified: `False`; decision file modified: `False`.
- Historical report hash after correction verification: `4ea1a2154e415842b28764f4b3d0ae1b9315b2a04eb135346ffc70b257d13135`.

## 6. Evidence paths

- `reports/M22_1_documentation_comparator_erratum.md`
- `reports/m22_1_documentation_sensitivity.json`
- `reports/m22_1_comparator_integrity.json`
- `reports/m22_1_scientific_payload_comparison.json`

