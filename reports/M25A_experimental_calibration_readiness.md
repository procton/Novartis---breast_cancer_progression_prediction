# M25A — Experimental Calibration Readiness Report

Status: **PASS** · Candidate `K05_ENHANCED_THREE_FAMILY_V4_N07` · Date 2026-12-28  
Starting checkpoint `a78784740e5b55786fe879f0346c4324b0296b56` · Config SHA-256 `6f1fa38e37175896203fdaad7980d7af8c6eabb3fda83bfd8068131f6ffb6d75` · Scientific definition SHA-256 `81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541`

## 1. M24B.1 erratum
- Reproduced duplicate metric-profile pairs: `M12C_S_PRIOR_MODALITIES_UNAVAILABLE = S05e_prior_history_absent` and `S05b_qol_absent = SCHED_COMPLETE_QOL_DROPOUT`.
- Counts: 44 declared scenarios, 11 globally invariant, 33 non-invariant labels, 31 unique non-invariant metric profiles, 32 unique profiles overall.
- Corrected descriptive mean deltas vs K03 over 31 unique profiles: V4_N07 `+0.002717582`, V4_N08 `+0.002515299`, V03 `+0.002547229`, V04 `+0.002367111`.
- Historical M24B evidence unchanged; M24B principal status remains `M24B_DIAGNOSTIC_IMPROVEMENT_ONLY`; correction changes no scientific decision.

## 2. Accepted V4_N07 development reconstruction
- 15/15 frozen M3 folds reconstructed using production K05 pipeline; 974-patient development membership exact (`f99c6515f5000e2e1153e25591063e1bb707816d609e7ea617552d9610cfa122`).
- Clean primary `0.652473955657` vs accepted `0.652473955657` (abs diff `0.000e+00`); repeat means exact within `1e-12`.
- Components A0/B2: training/validation raw prediction max abs diff `0.00e+00` / `0.00e+00` and `0.00e+00` / `0.00e+00`; serialized model fingerprints match accepted M23 on 14/15 (A0; one fold prediction-identical) and 15/15 (B2); training-reference fingerprints match 15/15.
- C7: validation training raw max abs diff `1.53e-11`; coefficient max abs diff vs M21.1 `4.38e-13`; projection B max-entry diff `1.09e-13`; functional parity within `1e-12`.
- Final N07 ensemble max abs diff vs M23 `5.10e-12`; all ranks identical; fold C-index max abs diff `0.00e+00`.
- Inherited accepted M24B stress deltas verified unchanged: worst frozen `+0.003577447`, mean frozen `+0.002795429`, mean held-out `+0.002599501`, worst held-out `+0.002531798`.

## 3. Temporal integrity and feature contract
- Production defensive validation passed all adversarial tests: Day-99 accepted; Day-100/blank longitudinal rejected; explicit future PriorMED/PriorRAD/PriorSUR starts rejected before aggregation even with populated categories; STAGEINITDAY >99 rejected; historical negative days and unknown prior timing/masked ends preserved; toxicity missing/zero/positive and duplicate ECG/ECOG and reordered rows pass.
- Development actual counts: 1,146 patients, `stageinitday_gt99_count=0`, prior rows `{'PriorMED': 1180, 'PriorRAD': 738, 'PriorSUR': 909}`; no accepted feature change.
- Feature contract recorded for A0 (30 raw compact), B2 (38 raw = 30 compact + 8 documented toxicity burden), C7 (146 raw transfer; 150 encoded X; 59 encoded Z; 209 projected design in fold); no QRS/PR, STUDYTYPE, identifiers, row order, or masked identity mapping.

## 4. N07 score geometry and numerical readiness
- Pooled validation N07 final: min `-0.663599`, max `1.206952`, mean `0.334625`, SD `0.316818`, negative fraction `0.1530`, >1 fraction `0.0113`, unique `2922`.
- Raw C7 scale across folds: training means mean `0.000000`, SD mean `0.463314`; validation range `[-1.996567, 1.816508]`; no collapse.
- Effective covariance shares N07 mean A/B/C `0.2799/0.2783/0.4418`; N08 descriptive `0.3430/0.3410/0.3160`. Descriptive only, no candidate reselection.
- N07 arithmetic exact; no clipping; no Component-C normalization; submission contract permits finite negative and >1 risk values (doc `docs/COMPETITION.md`, accepted validator).
- Empty/absent supplementary fixture sensitivity: predictions finite, max abs diff empty-vs-absent `0.00e+00`.
- Numerical readiness gates: **PASS**; all M25A gates passed.

## 5. Scientific contract and gate
Scientific definition hash `81d670299a717daa9fa0ee981b3d018d46d9b77eccef60d5576f7fb31c936541` frozen before full-data fit; only training-dependent membership, preprocessing/support, learned models/projection/reference arrays and score distributions may change. M25A progression gate PASS; M25B conditional authorization proceeds in the separate M25B release execution.
