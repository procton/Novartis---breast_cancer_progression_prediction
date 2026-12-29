# 02 — Reconstruction of the research program M1–M26 (and K01–K05)

Method: five independent read-only ledger passes over the project's own reports, ADRs and source
(milestones A: M1–M7/K01–K03; B: M8–M11/K04; C: M12A–M18; D: M19–M21.2; E: M22–M25R.3), followed by
spot verification of the numbers I rely on against machine-readable reports (`reports/m23_*.json`,
`reports/m26_*.json`) and by independent diagnostics (`05`–`14`). Compact per-entry reassessment:
`03_historical_experiment_reassessment.csv` (87 rows). The ledgers are private working notes
(`artifacts/m26x/`, not committed). Registry CV only; no trial score exists locally.

## 1. Arc of the registry score (15-fold mean; development 974 patients)

| stage | representative model | registry C | step |
|---|---|---|---|
| linear/ridge | B01 clinical ridge 0.6156 → K01 ECOG ridge Cox 0.6286 | 0.616–0.631 | baseline |
| depth-2 trees on the same 39 columns | K02 XGB-AFT 0.6429 / XGB-Cox 0.6411 | 0.640–0.643 | **+0.011 to +0.014** (reproduced by three tree objectives; not by linear AFT, splines, small MLPs, ridge) |
| equal-weight ECDF ensemble with a linear rank member (146 raw features) | K03 0.6499 | 0.650 | +0.007 over K02 (CI [−0.0009, +0.0154]) |
| K05: A + burden-Cox (B2) + C7 (P3 policy) | REF_K05_P3 0.6522 | 0.652 | +0.0023–0.0025 over K03 (inside the project's own null-selection band) |
| M26 candidates | 0.628 standalone; ensembles 0.64993 | — | negative/inconclusive |

Public (Owner-reported, supplementary): K01 0.66, K02 0.66, K03/K05 0.70 (rank ≈ 2068), best 0.82.
Confirmation (consumed once, M9.4B): K03 0.6057 vs development 0.6499.

## 2. What the program actually established (verified in this audit)

1. **One large, robust discovery**: depth-2 trees on a compact clinical + ECOG space beat linear
   models by 0.011–0.014; this is the only effect clearly larger than the validation resolution
   (`11` §1).
2. **Ensembling a fundamentally different member (linear rank, 146 raw features) helps by ≈ 0.007** and
   is the only route by which prior history, vitals, ECG and QoL entered a final model.
3. **Everything else lies at or below the resolution**: 24 of 87 reassessed entries have
   resolution BELOW_RESOLUTION and 17 WEAK; only 22 are ADEQUATE. Verdicts in `03`:
   INCONCLUSIVE 34 (now 35 with M26), GENUINELY_REJECTED 21, ACCEPTED_AS_SUPPORTED 9, CONFOUNDED 1,
   engineering/governance 21. Reopen: YES 8, CONDITIONAL 30 (31), NO 48.
4. **Gates (+0.001, 4-of-5 folds, +0.005 worst stress) cannot resolve the effects they police**
   (power 11% at ΔC = +0.0026; `11` §2).

## 3. Recurring structural patterns (each supported by ≥ 2 ledgers; my status in brackets)

* Gates/thresholds at or below design resolution [VERIFIED_BY_DIAGNOSTIC].
* Reuse of the same 974 patients and folds for every selection; the reference is a selected
  maximum [VERIFIED_BY_SOURCE_REVIEW; magnitude unquantified].
* Single-repeat screening (R27) shrinking on 15 folds (M12C T_CODED 0.0020 → 0.0005; M8C.4 +0.0046 → +0.0025) [SUPPORTED].
* Information tested through configurations not re-tuned for the new input (locked 30-feature
  hyperparameters), confounding width/penalty with information [PLAUSIBLE_NOT_VERIFIED; one control in `11` §4].
* Missing or non-matched controls (no width-matched control; controls that themselves hurt K03) [VERIFIED_BY_SOURCE_REVIEW].
* Ensemble deltas ≈ 0 whatever the component change; component complementarity never separated from
  generic ensembling; K03's member C never ablated [consistent with M26: ensemble landed within
  5e-5 of K03 despite a 0.628 component; arithmetic, not information].
* Longitudinal and prior-history information entered only as median-imputed point summaries [VERIFIED; C7 feature list].
* "Negative"/"closed" wording exceeded the evidence for weak or surrogate tests (M5 Stage D, M8C.3, M16/M16.1, M13, M24A tree arm, M24B) [SUPPORTED].
* Stress panels thinner than counts suggest (duplicates, exact no-ops) [VERIFIED for M26: 30 declared/23 effective].
* Registry-only proxies cannot test registry-to-trial transport [VERIFIED_BY_DERIVATION].
* Local registry deltas did not track public moves (K01→K02 +0.0143 vs +0.00; K02→K03 +0.007 vs ≈ +0.04) [`12` §3].
* In-sample training-reference ECDF normalisation of K03 components left effective member weights unexamined [SUPPORTED].

## 4. Process observations

~12 milestones were executed on 2026-12-26; AGENTS.md grew to 295 kB and was compacted to 17.8 kB
(M25R.3) because of truncation; 926 tests. AGENTS.md §3 still says "no M26 work is authorized" although M26
is committed (stale text; documentation conflict recorded in `17`). `tests/test_k05_pipeline.py:94`
contains an `or True` tautology and the K05 temporal guard passes `reject_gt=None` for PriorMED end
columns (M25R-01/-13, project-recorded, reconfirmed by ledger E).

## 5. Ledger inconsistency noticed during consolidation

Ledger B states 7 of 8 matched M8C.4 pairs are negative whereas the deltas it lists show two positives
(+0.0025, +0.0062); recorded in the M8C.4 row of `03`. It does not change any conclusion here.
