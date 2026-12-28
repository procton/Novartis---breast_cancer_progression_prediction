# M24B.1 — Scenario Duplication Erratum

Status: **PASS** · Date 2026-12-28 · Reporting/descriptive erratum only; historical M24B files unchanged.

## Reproduced finding
- Declared scenarios: **44**.
- Globally invariant labels: **11** (`S01`, `S04`, `M12C_S_TOX_DETAIL_UNAVAILABLE`, `M12C_S_MH_DETAIL_ABSENT`, `M12C_S_CM_DETAIL_ABSENT`, `T01`–`T06`).
- Non-invariant labels: **33**; unique non-invariant metric profiles: **31**; unique profiles overall: **32**.
- Duplicate non-invariant pairs:
  - `M12C_S_PRIOR_MODALITIES_UNAVAILABLE` = `S05e_prior_history_absent`.
  - `S05b_qol_absent` = `SCHED_COMPLETE_QOL_DROPOUT`.
- Both pairs have identical fold scores over all 13 candidates ×15 folds and identical feature-frame transformations on development; M23 persisted component raw prediction arrays for A0/B0/B2/C0/C7/C8 are exact 0.0 difference across all 15 folds. Full per-candidate patient prediction arrays for every historical M24B scenario were not persisted, so equality beyond persisted evidence is inferred from exact feature/component identity, not C-index alone.

## Corrected descriptive means vs K03 (31 unique non-invariant metric profiles)
- V4_N07: `+0.002717582` (prompt approx `+0.002718`).
- V4_N08: `+0.002515299` (prompt approx `+0.002515`).
- V03: `+0.002547229` (prompt approx `+0.002547`).
- V04: `+0.002367111` (prompt approx `+0.002367`).

## Decision preservation
M24B principal status remains **`M24B_DIAGNOSTIC_IMPROVEMENT_ONLY`**. Paired/bootstrap/mechanism/route decisions were computed on fixed 15-fold OOF comparisons and are unchanged; only descriptive scenario counts/means are corrected in this versioned report. No historical M24B artifact was overwritten.
