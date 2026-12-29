# 10 — M26 implementation and test review

Scope actually reviewed (line counts): `hazards.py` (471), `exposure.py` (166), `pairwise.py` (252),
`normalization.py` (201) read in full; `diagnostics.py` lines 199–307; `verification.py` (1,194)
check bodies for checks 1, 14, 15 and the harness; `tests/test_m26_mathematical.py` (selected
tests); `reports/m26_*.json` outputs. **Not read line by line:** `runner.py` (2,350),
`reference.py` (647, structure only), `config.py`, `store.py`, `test_m26_evidence.py`,
`test_m26_isolation.py` — conclusions about them rest on their machine-readable outputs and on
the independent reproduction in §1. This limitation is carried into `18_audit_coverage.json`.

## 1. Independent re-implementation vs project code

A loop-based oracle (no M26 imports) was compared with the project on the same synthetic inputs:
exposure/event accounting (4,009 cases, error 0), likelihood form (1.7e-13), analytic gradient
(1.7e-9), Hessian (8.6e-8), pair integral (1.1e-16), PH tanh identity (2.2e-16), extreme hazards
(1.4e-17), censoring-weighted identity (2.2e-16). **No discrepancy found; no implementation
defect in the mathematical core** (VERIFIED_BY_DIAGNOSTIC).

## 2. Test-suite adequacy

* The 28-check suite (`reports/m26_numerical_verification.json`) is substantive for
  correctness: boundaries 266/631, gradient FD, convexity, zero-sum parameterisation, PH
  identity, antisymmetry, finite-horizon mass conservation, row-order/ID relabel/batch
  invariance, held-out outcome mutation (fold C 0.667 → 0.438 when outcomes are mutated, as
  expected), training-reference isolation, deterministic rerun. Recorded errors are exact 0 or
  ≤ 7e-10 against tolerances 1e-10…1e-6.
* **What it does not test** (finding F-06, VERIFIED_BY_SOURCE_REVIEW): statistical capacity
  (can the penalised fit recover a known time-varying effect?), scalarisation optimality
  (does the pair-score average maximise expected observed C?), the censoring-weighted
  functional G_iG_j, representation equivalence of the count axis, and sensitivity to the
  interaction penalty. All four are hypotheses on which the negative conclusion rests; none has
  a test. The suite proves the implementation computes the *specified* quantity, not that the
  specified quantity is the *right* one.
* The "independent" oracle inside `verification.py` is written by the same author in the same
  style. Two leftover no-op constructs in the oracle path (a `for _ in [0]: pass` loop in the
  time-varying log-likelihood and a dead conditional expression `… if False else 0.0` for
  `rmst_oracle_err`) are harmless but show the oracle was edited post hoc (LOW).
* Check 07 (constant-hazard recovery) records `event_support.supported = False`
  (10 events per interval < the project's own 20-event minimum) — it is a deliberate synthetic
  fixture, but the support rule is not applied to the real fit in that check (LOW).

## 3. Specification points that look like defects but are not

* `PH_PAIR` and `PH_RISK` have bit-identical C (0.6281689…): expected (monotone transform);
  the candidate table presents them as two candidates.
* ENS variants all within 5e-5 of REF_K03 (0.64993): arithmetic consequence of mixing a 0.628
  component at weight 0.20 into a 0.652 base; it is **not** evidence that the new component adds
  K03-equivalent information (K03 ≠ the ensemble's base, which is REF_K05_P3 at 0.65218).
* Stress-panel counts "declared 30 / unique-effective 23" (7 structural no-ops or duplicates)
  are *reported* by M26 itself and the locked unique sets match; no discrepancy.

## 4. Real issues found (ordered)

| id | severity | claim | evidence | consequence |
|---|---|---|---|---|
| I-1 | MEDIUM | The censoring diagnostic does not test the hypothesis it is labelled with | `07`, `08` §3; derivation | Censoring-robustness of the scalarisation was never examined; "Route/mechanism failed" statements about censoring are unsupported |
| I-2 | MEDIUM | No capacity/power test accompanied a nominal 4-df interaction with λ_γ = 0.5 | `06` | Negative result cannot discriminate between "no effect" and "effect erased by penalty" |
| I-3 | LOW | `metastatic_site_count` = sum of six slot columns, NaN if any slot NaN | `06` §3 | Inactive in dev (0 blanks); silently changes the time axis under partial slot missingness |
| I-4 | LOW | Two dead-code constructs in `verification.py` oracle path | source | Hygiene only |
| I-5 | OBSERVATION | `M26_PH_PAIR`/`PH_RISK` double-counted as separate candidates | candidate table | Panel-size/multiplicity accounting overstates independent candidates by 1 |

K05-adjacent items that surfaced in the history review but are outside M26: `tests/test_k05_pipeline.py:94`
contains an `or True` tautology (M25R-13 open); the K05 temporal guard passes
`reject_gt=None` for PriorMED end columns (`k05_pipeline.py:333`, M25R-01). Both are already in the
project's own findings list; reconfirmed by Ledger E, not re-verified in this audit.
