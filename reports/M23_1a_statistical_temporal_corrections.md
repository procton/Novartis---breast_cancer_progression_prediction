# M23.1a Statistical and Temporal Audit Corrections

Status: **PASS** · Milestone M23.1a · Date 2026-12-28
Config SHA-256 `2858f26acde3e638197c34c10ff3b1af8182fc2034b4d1296316585f7e1da762` · Fingerprint `e44ea24cd041d4f539eabff0b1e20e9b422315124c421c144d59afc9e1ec64ed` · Historical M23.1 files byte-preserved (29 protected hashes verified PASS).

## Summary
- **Correction A (algebra):** corrected registry-uncertainty sensitivity from erroneous ±0.02 to ∓0.01 (slope -1); combined-rounding-only ±0.005 yields ±0.010 (slope +2); simultaneous worst-case half-width 0.02. Full 9×9 matrix recalculated; feasibility counts unchanged (79 feasible, 2 impossible); no substantive interpretation/status change.
- **Correction B (joint two-study simulation):** 24 primary cells ×5,000 valid replicates + reduced sensitivity design (registry/trial sizes, random/admin/informative censoring, 4 predeclared extreme combinations); latent vs observed-under-censoring vs finite-sample discrimination explicitly separated; no cross-study pair pooling; zero-exceedance upper bounds and extreme-quantile resolution limitations reported.
- **Correction C (controlled selection optimism):** fixed calibrated a,b per study/target across requested correlations; realized marginal quality and achieved correlation reported; requested correlation feasibility explicit; actual combined metric used on independent public-like and evaluation cohorts; candidate identity/error mechanism preserved. Primary and secondary controlled scenarios reported in JSON.
- **Correction D (temporal defensive validation):** research-only versioned policy module:
  - DT01 strict future prior start/surgery >99 raises explicit error before aggregation; actual authorized development has **0** such rows; A raw feature change **0**.
  - DT02 classifications: {"PriorMED": {"future_start_rejected": 0, "known_eligible": 931, "known_ongoing": 0, "patients_with_any_row": 519, "temporally_indeterminate": 6, "total_rows": 984, "unknown_end": 29, "unknown_start": 18}, "PriorRAD": {"future_start_rejected": 0, "known_eligible": 575, "known_ongoing": 0, "patients_with_any_row": 498, "temporally_indeterminate": 2, "total_rows": 613, "unknown_end": 16, "unknown_start": 20}, "PriorSUR": {"future_start_rejected": 0, "known_eligible": 750, "known_ongoing": 0, "patients_with_any_row": 607, "temporally_indeterminate": 0, "total_rows": 755, "unknown_end": 0, "unknown_start": 5}}; conservative unknown-start/indeterminate exclusion changes **34** transfer raw features across **34** patients (full unknown-start/unknown-end/indeterminate exclusion changes 35 features).
  - DT03 response/reason conservative exclusion changes **4** transfer raw features.
  - Combined D changes **34** transfer raw features.
  - DT04 STAGEINITDAY strongest justified bound `<=99` (negative allowed; positive 1–99 not rejected absent explicit official prohibition; >99 rejected). Actual dev values all negative.
  - DT05 longitudinal Day99 inclusion / Day100 and blank rejection preserved; DT06 documented observation-window aggregate semantics preserved.
  - Fitted encoder/model states appropriate for modified feature matrices were unavailable and no refit was authorized: encoded/prediction/rank/concordance impact = **NOT_EVALUATED**; raw feature impact exact; policy not chosen by predictive performance; no production change. Actual future-information contamination absent, so M24A may proceed subject to its gates.
- **Adversarial verification:** PASS across DT01–DT06 synthetic fixtures (future-start rejection all three prior tables, timing classes, conservative feature changes, STAGEINITDAY bound cases, longitudinal boundaries, documented-window semantics).

## Artifacts
`reports/m23_1a_corrected_leaderboard_algebra.json`, `m23_1a_correction_integrity.json`, `m23_1a_joint_leaderboard_simulation.json`, `m23_1a_controlled_selection_optimism.json`, `m23_1a_temporal_policy.json`, `m23_1a_temporal_policy_impact.json`, `m23_1a_temporal_adversarial_verification.json`, `M23_1a_statistical_erratum.md`.
