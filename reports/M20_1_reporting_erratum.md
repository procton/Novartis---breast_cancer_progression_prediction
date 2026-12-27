# M20.1 — Reporting erratum for M20 robustness invariance attribution

- **Date:** 2026-12-27
- **Milestone:** M20.1 versioned reporting erratum
- **Historical M20 reports:** preserved byte-for-byte; no M20 survival model rerun

## 1. Original inaccurate statement

The M20 completion summary stated that **all six** M12C feature-block scenarios were representation-invariant.

## 2. Independently verified correct classification

Across all 12 M20 models, exactly these six scenarios had exact prediction equality to clean (max absolute difference <= 1e-12):

- `M12C_S_CM_DETAIL_ABSENT`
- `M12C_S_MH_DETAIL_ABSENT`
- `M12C_S_TOXICITY_ABSENT`
- `M12C_S_TOX_DETAIL_UNAVAILABLE`
- `S01`
- `S04`

The two prior-history feature-block scenarios were **not** invariant:

- `M12C_S_PRIOR_SEQUENCE_DEGRADED`: `0.649407823605` (E0 K03 reference)
- `M12C_S_PRIOR_MODALITIES_UNAVAILABLE`: `0.646890940681` (E0 K03 reference)
- Clean E0 reference: `0.649927529242`

## 3. Scope of inconsistency

- Present in the M20 completion summary: **yes**.
- Present in authoritative committed `m20_robustness_results.json`: **no**; every model records the correct six-scenario set.
- Present in committed M20 main report: **no**; it reports the correct `6/26` count and does not misclassify prior-history scenarios.
- Scientific decisions affected: **no**. The M20 principal status `M20_NEGATIVE_SCREENING_RESULT` and all route decisions were derived from authoritative JSON scores and remain unchanged.

## 4. Preservation and prevention

- All M20 scientific reports remain byte-unchanged; no M20 training was rerun.
- M21 numerical verification and regression tests assert exact invariant scenario attribution per model and test the M20.1 erratum directly.
