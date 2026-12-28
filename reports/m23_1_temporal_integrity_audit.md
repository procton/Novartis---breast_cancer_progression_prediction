# M23.1 Temporal Integrity Forensic Audit

Status: **PASS_WITH_FINDINGS** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `c1115d3582020f7c74f61cb33ac10569e98217ccadae2ffaaaf927dd492f0e91` · Experiment fingerprint `484bb7b07e39eaea925fd92917dc2e43b8878b82d50cdd758e6d9191d3e364d6`

## Scope and privacy
Source-level audit of accepted feature factories (M4/M5/M22 paths used by K03, K04.1a, M21.1, M22 B02_BURDEN, M23 V4_N07/V4_N08), main table and eight supplementary tables, synthetic adversarial fixtures, and aggregate-only development 974 diagnostics. No confirmation/hidden data, no new model training, no production modification. All committed figures aggregate-only.

## Actual authorized development findings
- Audited tables have **zero rows with day > 99**; longitudinal M4/M5 factories explicitly **reject Day 100+, blank observation days**, and include Day 99.
- Prior date fields silently mask `>99` to NaN in `_parse_day_prior`, but **associated class/setting/response/reason/location/residual fields are still aggregated from those rows**. This is a **synthetic implementation vulnerability** (future-start fixture changes accepted features), with **no actual `>99` row observed in authorized development**.
- **Blank timing dependency is an actual observed documentation ambiguity**: blank-start rows exist in PriorMED (18), PriorRAD (20), PriorSUR (5). Dropping blank-timing rows changes **30 transfer features across 30 patients**, while compact clinical+ECOG features are unchanged (0 changed).
- `STAGEINITDAY` is accepted without an upper/future bound; a synthetic positive future value produces a negative elapsed feature. Actual development values are all negative (min -16574.0, max -0.5).
- `CTCCOUNT`, `SAECOUNT`, CTC/SAE/MH/CM category counts are **documented observation-window aggregates** without row-level onset timestamps: classification `DOCUMENTED_OBSERVATION_WINDOW`, not independently timestamp-verified.
- ECG `QRSINTERV`/`PRINTERV` exist in registry raw ECG (dev supporting records: 1849 / 1704) but are excluded from accepted M5 ECG loading and notebooks; they remain prospective registry-only H5 subject to separate routing/temporal approval.
- ECG has blank-measurement rows with valid days (27); they are ignored for that measurement and do not fabricate values.

## Synthetic adversarial findings
Tests cover Day 99 acceptance; Day 100+ and blank-day rejection for all longitudinal tables; valid early treatment with masked late end (class preserved, duration/recency NaN, no extrapolation); future-start populated fields; future response/reason ambiguity; blank timing row contribution; STAGEINITDAY future value; conflicting duplicates (ambiguous -> NaN); row-order invariance; arbitrary ID relabeling; mixed missing modalities.

Synthetic vulnerabilities: future_start_populated_class, future_start_populated_setting, future_start_populated_response, future_start_populated_reason, future_rad_start_populated_location, future_surgery_day_populated_residual, future_only_prior_row_partial_masking, stageinitday_future_value_not_rejected.
Documentation ambiguities: response_changes_without_valid_end, blank_timing_rows_contribute_features.

## Exposure distinction
| Category | Established? | Meaning |
|---|---|---|
| Actual authorized development future-information violation | **No** | No row >99 observed; no evidence of actual future feature contamination |
| Actual development blank-timing dependence | **Yes, documentation ambiguity** | blank-start prior rows contribute accepted prior features; timing availability by Day 99 cannot be independently proven from row date |
| Synthetic implementation vulnerability | **Yes** | future-start prior rows / STAGEINITDAY future value influence features after date masking or without bound validation |
| Unsupported trial-data hypothesis | Not evaluated | No confirmation/hidden access; no claim about inaccessible trial data construction |

## Defensive correction assessment
A separately versioned defensive validation policy is recommended (not implemented; no production code/notebook changes in M23.1): reject/quarantine prior rows with start/surgery day >99 before all associated aggregation; define explicit policy for blank prior start rows; treat prior response/reason as temporally ambiguous unless timing justified; enforce STAGEINITDAY bound; preserve strict longitudinal rejection; label aggregate counts as documented-window only. Actual development impact of prior blank-timing drop is reported in `m23_1_defensive_correction_assessment.json`. No material temporal-integrity correction is claimed as required in M23.1; no production change is made.

## Prior-treatment semantic categories (A–E)
| Category | Meaning | Current implementation | Classification / recommendation |
|---|---|---|---|
| A | Documented treatment began before landmark; unknown/masked end | class/setting preserved; end>99/blank masked; duration/recency NaN unless valid endpoint pair; no extrapolation | Legitimate historical information for class/setting; duration unavailable is not future contamination; preserve with defensive policy |
| B | Treatment began before landmark and continued beyond it | end>99 masked to NaN; class/setting retained; no fabricated end | Legitimate historical start; continuation beyond landmark not observed by Day 99 end field; do not extrapolate |
| C | Known start after Day 99 | tripwire: `_parse_day_prior` masks start to NaN, but row still contributes class/setting/response/reason/location/residual in downstream aggregation | Synthetic implementation vulnerability (`REQUIRES_DEFENSIVE_VALIDATION`; no actual dev `>99` row observed); defensive policy DT01 rejects/quarantines entire row |
| D | Unknown start / unknown provenance | start blank token `__BLANK__`; row still contributes features | Actual development documentation ambiguity (18 PriorMED/20 PriorRAD/5 PriorSUR blank timing rows; 30 transfer features/30 patients change if dropped); `DOCUMENTATION_PROCESS_DEPENDENT`/`TEMPORALLY_AMBIGUOUS`; policy DT02 explicit timing-unknown treatment needed |
| E | Response or discontinuation reason only available after Day 99 | PTMEDBRESP/PTMEDREAS have no associated date; currently aggregated from row even if start blank/>99 or end blank/>99 | `TEMPORALLY_AMBIGUOUS`; cannot establish Day-99 availability; policy DT03 excludes/labels unless timing justified |

## Files
- `reports/m23_1_temporal_integrity_registry.json`
- `reports/m23_1_adversarial_integrity_tests.json`
- `reports/m23_1_defensive_correction_assessment.json`
- `reports/m23_1_temporal_integrity_audit.md`
