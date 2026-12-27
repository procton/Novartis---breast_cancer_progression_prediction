# M18.1 — Versioned comparison-matrix erratum

- **Date:** 2026-12-27
- **Status:** Versioned correction and audit only; historical M18 reports/config remain byte-unchanged.
- **Historical M18 matrix SHA-256:** `520fe3d267a8167c813c89190731a8ea40c712bcb512a26e4cb06d1d5d4e7378`
- **Corrected matrix:** `reports/m18_1_corrected_comparison_matrix.csv` (163 rows)

## 1. Verified defect

`src/novartis_pfs/m18/strategic.py` populated `clean_delta_vs_k03` for M7 rows from `delta_vs_REF_K02_AFT_ECOG_CLEAN` (with a K01 fallback) rather than from a K03 comparison. This is a comparator-identity/labeling defect, not a sign error within the original K02 comparison.

Corrected same-scope examples:

- **REF_K02_AFT_ECOG_CLEAN:** candidate primary `0.642866029254`, same-fold K03 `0.649927529242`, corrected K02−K03 delta `-0.007061499988`; historical matrix `clean_delta_vs_k03` value `0.014299861909` was actually K02−K01.
- **M7_AFT_ECOG_MOD:** candidate primary `0.643278084956`, same-fold K03 `0.649927529242`, corrected candidate−K03 delta `-0.006649444286`; historical matrix `clean_delta_vs_k03` value `0.000412055702` was candidate−K02.

The corrected matrix uses `REF_K03_THREE_FAMILY_ENSEMBLE` as the explicit primary comparator on each row's identical evaluation scope, while retaining the original intrinsic comparator identity and source-reported delta as provenance fields.

## 2. Scope and row audit

- Historical rows audited: **163**; corrected rows produced: **163**.
- Scope counts: `{"full_15_frozen_outer_folds_three_repeats": 99, "repeat_2027_five_outer_folds": 64}`.
- Verification status counts: `{"CORRECTED_K02_TO_K03_FROM_SOURCE_PRIMARY": 17, "VERIFIED_SOURCE_PRIMARY_AND_REPORTED_DELTA_AGREE_WITH_K03": 146}`.
- Rows with at least one audit flag: **81**.
- Historical matrix lacked explicit evaluation population, repeat-seed and fold-count columns and mixed repeat-2027 five-fold and full 15-fold rows without scope labeling. Compatible comparisons were recomputed only within identical scopes.
- Missing historical deltas (including six M15/REF rows and selected M7 reference rows) were recomputed from source primary values where available and marked explicitly.
- No additional precision was fabricated: source names, source row indices, source fields and source SHA-256 values are included in every corrected row.

Audit flag counts:

- `HISTORICAL_CLEAN_DELTA_MISSING_CORRECTED`: 6
- `HISTORICAL_M7_REPORTED_K02_DELTA_IN_K03_COLUMN`: 16
- `HISTORICAL_MATRIX_OMITTED_EVALUATION_SCOPE_REPEAT_2027_ONLY`: 64

## 3. Corrected-matrix contract

Every row explicitly includes: candidate identifier, original milestone, evaluation population, repeat seeds, fold count, candidate primary metric, comparator identifier, comparator primary metric on identical folds, candidate-minus-comparator delta, source provenance and verification status. Incompatible scopes are never subtracted.

## 4. Corrected comparator hierarchy examples

| Row | Candidate primary | K03 same-scope primary | Corrected Δ vs K03 | Historical vs K03 | Source intrinsic comparator | Source reported Δ |
|---|---:|---:|---:|---:|---|---:|
| REF_K02_AFT_ECOG_CLEAN | 0.642866029254 | 0.649927529242 | -0.007061499988 | 0.014299861909 | REF_K02_AFT_ECOG_CLEAN | 0.014299861909000011 |
| M7_AFT_ECOG_MOD | 0.643278084956 | 0.649927529242 | -0.006649444286 | 0.000412055702 | REF_K02_AFT_ECOG_CLEAN | 0.000412055702 |

## 5. Preservation and limitations

- `reports/m18_historical_opportunity_matrix.csv` and all M18 reports/configurations remain byte-unchanged.
- Corrected rows use committed aggregate source primaries; no new patient-level analysis, model refit or survival outcome scoring was performed for M18.1.
- The corrected matrix is a versioned reporting artifact; it does not reopen or promote any historical candidate.
