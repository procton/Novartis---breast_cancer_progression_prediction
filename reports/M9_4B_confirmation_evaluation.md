# M9.4B — Independent Confirmation Evaluation

**Status:** COMPLETED under separate explicit Owner authorization.  
**Protocol config SHA-256:** `3c1b48e11840bae595b830cf37a49119e38ff6341ad3147e97125d304da4ebd6`  
**Deployment effect:** recommendation only; no automatic promotion.

## 1. Primary endpoint (complete 172-patient confirmation partition)

- `CTRL_K03`: C-index `0.605684` (91 events / 81 censored / 9500 comparable pairs).
- `CHALLENGER_M9_1_W10`: C-index `0.604105` (91 events / 81 censored / 9500 comparable pairs).
- Paired delta (challenger minus K03): `-0.001579`.
- Paired patient-level bootstrap 95% CI (B=2000, seed=3201, valid=2000): `[-0.006701, +0.003263]`, bootstrap mean `-0.001646`.
- Bootstrap interval is conditional on frozen predictions and does not include refitting/selection uncertainty; probabilities are not posterior probabilities; no significance claim if CI includes zero.

## 2. Rank agreement and comparable pairs

- Spearman `0.9983715486803043`; Kendall tau-b `0.9693301620509489`.
- Pair ranking disagreement: `157` pairs (`0.016526`).
- Recovered equivalent pairs: `70.50`; lost: `85.50`; net: `-15.00`.

## 3. Frozen robustness and schedule stress

- Frozen scenarios: K03 worst `0.590000` (`S05d_longitudinal_absent`), challenger worst `0.590421` (`S05d_longitudinal_absent`); worst delta `+0.000421`; mean delta `-0.000486`.
- Schedule stresses: K03 worst `0.603474` (`SCHED_EARLY_FOLLOWUP_RETAINED`), challenger worst `0.602947` (`SCHED_EARLY_FOLLOWUP_RETAINED`); worst delta `-0.000526`; mean delta `-0.001045`.
- All stresses were applied to confirmation features only using the development-fitted state; no model/preprocessing/reference/weight refit occurred. Confirmation registry concordance and stresses are not clinical-trial performance.

## 4. Recommendation

- **Recommendation:** `RECOMMEND_RETAIN_K03`
- Criteria met: `False`; inconclusive: `True`; retain K03: `True`; automatic promotion authorized: `False`.
- One or more prospective confirmation criteria not met; recommend retaining K03 as deployment champion. Result explicitly marked inconclusive under predeclared CI uncertainty rule.
- paired bootstrap 95% CI includes zero; no statistical significance claim is permitted
- criteria not met, but paired CI does not exclude the +0.003 clean-delta threshold; result is inconclusive

## 5. Access receipt and limitations

- Prediction artifact frozen/checksummed and access-intent marker persisted before targets opened: `True`; access marker SHA-256: `89cbd5c9c775b882e68958441092c29a70a78a0111a58555095f69796232cd51`; immutable receipt path: `artifacts/m9_4/confirmation_execution/evaluation_receipt.json`.
- Aggregated registry confirmation evaluation only; no clinical-trial outcomes available locally; no deployment promotion or full-data refit occurred.
- Single independent holdout; repeated CV aggregation does not apply.
- Paired bootstrap intervals are conditional on frozen fitted predictions and do not include refitting, model-selection or selection uncertainty.
- Confirmation registry concordance is not clinical-trial performance or the official combined trial/registry score; trial outcomes are unavailable locally.
- Bootstrap probabilities are not posterior probabilities; no statistical significance claim is made if the 95% CI includes zero.
- Pseudo-domain / subgroup diagnostics use accepted adequacy criteria; sparse subgroups are descriptive only and never promotion criteria.
- The challenger was selected for development consistency and simplicity, not because it passed previous screening thresholds; no automatic deployment promotion is authorized.
