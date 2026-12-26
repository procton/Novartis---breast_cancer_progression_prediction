# M18 — Strategic Reset and Domain-Shift-Aware Survival Learning

- **Date:** 2026-12-26
- **Status:** `M18_NO_QUALIFIED_RESEARCH_DIRECTION`
- **Starting checkpoint:** `761da55e521b89e37c743328aa2056afaa84116e` (local M18D update checkpoint `0b5fd92113255e328b49c4ea6b76d3b60f928a5f`)
- **Config SHA-256:** `ef381cc871fcbd74058f8b2c8f359ea4b322a5bcebff60d2991089dd8906a09c`
- **M18D source availability:** `AVAILABLE_LOCAL_VERIFIED` (`M18D_SOURCE_NOT_AVAILABLE_OWNER_ACTION_REQUIRED` not triggered)
- **Scope:** CPU-only, frozen 974-patient development partition only, no confirmation/hidden-test/external patient data, no notebook execution, no Kaggle submission, no full-data refit, no automatic promotion.

## 1. Strategic audit findings

- K03 reference reconstruction: **PASS** (clean `0.649927529242`, repeat-2027 `0.656512461210`, worst frozen `S05d_longitudinal_absent` `0.642222758886`, mean frozen `0.647185483631`, worst schedule `SCHED_EARLY_FOLLOWUP_RETAINED` `0.645894920163`, mean schedule `0.648129485001`).
- Validation objective reconsidered across five distinct levels: in-distribution registry discrimination, observable population shift, acquisition/documentation robustness, conditional subgroup discrimination, and unobservable clinical-trial discrimination. Previous clean-primary and single-average gates can reject transfer-useful candidates; historical decisions are preserved unchanged.
- Historical opportunity matrix extracted from existing aggregate reports only: 163 candidate rows; 68 with small clean losses (within 0.01); practical effect sizes recorded in `reports/m18_historical_opportunity_matrix.csv`.
- M17A reconciliation recorded in `reports/M17A_1_protocol_reconciliation.md`: E13 remains blocked; corrected minimum is five informative compatible concepts, not ten (E13 had two); partial public cohort availability is not automatically disqualifying; E14 (`10055012`) and E15 (`10.17632/6xhbthd425.1`) are `NOT_EVALUATED` under existing metadata evidence and remain outside authorized patient-level scope; historical M17A files preserved unchanged.

## 2. M18B — Unsupervised covariate-shift adaptation under controlled registry shifts

- Ordered domains evaluated: 10 (five predeclared axes × two directions), all 15 frozen folds; no actual Kaggle target data used.
- **B_ADAPT1_WEIGHTED_AFT** vs `B_CTRL1_SOURCE_AFT`: equal-domain macro improvement `-0.001687`; positive domains `0.375`; worst-domain improvement `-0.042620`; leave-one-domain-out macro min `-0.004431`; safeguards `True`; qualified **False**.
- **B_ADAPT2_WEIGHTED_RANK** vs `B_CTRL2_SOURCE_RANK`: equal-domain macro improvement `-0.005716`; positive domains `0.375`; worst-domain improvement `-0.042969`; leave-one-domain-out macro min `-0.007279`; safeguards `True`; qualified **False**.
- Full-supervised B-CTRL-3 contextual decisions and REF_K03 are reported transparently in the domain transfer report and are not unsupervised adaptation candidates.
- Overlap/effective-sample-size safeguard result: 8/10 ordered domains had all 15 folds adaptation-eligible; `initial_stage_below_IV__to__initial_stage_IV` (3 folds below ESS 50%) and `nsai_class_yes__to__nsai_class_no` (all 15 folds below ESS 50%) were explicitly excluded from adaptation qualification and macro/bootstrap comparisons; no silent fallback was used. Details are in `reports/m18_overlap_diagnostics.json`.
- Overlap and affinity safeguards (ESS ≥ 50% of unweighted source, weight clipping [0.25, 4.0] before mean normalization, discriminator regularization and domain-variable exclusions) are recorded per ordered domain/fold; inadequate overlap leads to explicit ineligibility, never silent fallback.

## 3. M18C — Distributionally robust survival ranking

| Candidate | Clean primary | Clean Δ vs K03 | Macro-domain Δ vs K03 | Worst-domain Δ vs K03 | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Route A | Route B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| REF_K03 | 0.649928 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | False | False |
| CTRL_UNIFORM_RANK_TRANSFER | 0.629903 | -0.020025 | -0.024114 | -0.051527 | -0.029773 | -0.020623 | -0.021341 | -0.019258 | False | False |
| M18_BALANCED_RANK_TRANSFER | 0.630279 | -0.019648 | -0.025016 | -0.064581 | -0.028454 | -0.020064 | -0.021069 | -0.018892 | False | False |
| M18_WORST_ENV_RANK_TRANSFER | 0.630214 | -0.019714 | -0.024874 | -0.064400 | -0.028544 | -0.019931 | -0.020870 | -0.018660 | False | False |
| M18_K03_BALANCED_COMPONENT_C | 0.650088 | +0.000161 | +0.000029 | -0.000928 | -0.000217 | +0.000238 | +0.000191 | +0.000403 | False | False |
| M18_K03_WORST_ENV_COMPONENT_C | 0.650006 | +0.000078 | -0.000362 | -0.002862 | -0.000150 | +0.000216 | +0.000080 | +0.000346 | False | False |

- Objective verification (gradients, accepted uniform equivalence, comparable-pair censoring semantics, row-order determinism, validation isolation, identifier invariance, convergence) passed: `reports/m18_robust_objective_verification.json`.
- All 13 frozen robustness, 7 schedule and 6 M12C feature-block stresses evaluated from clean-fitted states; environment loss and comparable-pair counts are reported in `reports/m18_environment_learning_results.json` and `reports/m18_robustness_results.json`.

## 4. M18D — Public notebook integrated architecture assessment

- Source availability: **AVAILABLE_LOCAL_VERIFIED**; local path `other/day-99-a-second-opinion-beyond-0-73.ipynb`; SHA-256 `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076` matches previously recorded hash; notebook unmodified/unexecuted/uncommitted.
- Full static methodology audit preserved in `reports/m18d_static_methodology_audit.json` and integrated audit in `reports/m18_public_notebook_integrated_audit.json`.
- Prohibited/dependent procedures separated from legitimate hypotheses: leaderboard-derived weights and live trial-cohort solver, masked identifier inference, test-cohort percentile/rank adaptation, runtime package installation, blocked TabPFN v2, and fail-open fallbacks are excluded.
- Clean integrated benchmark protocol (`reports/m18_public_notebook_benchmark_proposal.json`) with explicit matched controls and CPU/empty-install dependency contract is **proposed, not authorized and not launched**; awaits Architect review and separate Owner authorization.
- Interactions never evaluated in the project are catalogued (e.g., multi-family multi-view rank stacking, interval-hazard + tree survival, broader multi-view omission averaging, conditional KM log-time target); no benchmark was executed.

## 5. M18E — Strategic decision and future roadmap

- **Principal final status:** `M18_NO_QUALIFIED_RESEARCH_DIRECTION`
- Qualified M18B adaptation candidates: none
- Qualified M18C robust models: none
- Confirmed negative results, inadequate statistical support, insufficient overlap, positive matched-control/registry/proxy evidence and untested hypotheses are separated in `reports/m18_strategic_audit.json` and completion response.
- No proxy-domain result is interpreted as clinical-trial performance; no candidate is promoted on novelty or complementarity alone.
- Recommended next milestone: Architect review of M18 evidence before any execution. No M18 adaptation or robust-ranking candidate met the predeclared qualification rules; do not launch M18D benchmark or another broad search automatically. If the program continues, prioritize a focused Architect-reviewed evaluation of one clean M18D integrated benchmark interaction or a hypothesis not already rejected, with explicit stopping rules.

## 6. Runtime, verification and evidence

- Fresh fit/resume run recorded in runtime resources: CPU-only wall `256.53 s` (4:16.5), user `1042.72 s`, sys `2.65 s`, peak RSS `390,456 KiB` (~0.372 GiB); cached report-regeneration run: wall `71.27 s`, user `198.91 s`, sys `0.80 s`, peak RSS `377,888 KiB` (~0.360 GiB).
- Checkpoints under ignored `artifacts/m18/`: 195 persisted; first-fold B adaptation seconds `0.7426766669959761`, first-fold C fold seconds `3.327809869981138`; 36 hits / 219 misses on fresh run and 225 hits / 0 misses on cached regeneration.
- Protected evidence verification: `PASS` (326 tracked files, 19 raw CSVs, 4 private M9.4B artifacts hash-verified without content parsing).
- All committed reports are aggregate-only with no patient identifiers or patient-level predictions.
- Report/configuration SHA-256 values:
  - `reports/M17A_1_protocol_reconciliation.md`: `0317cf69fa42c69ccc30c2a870e768414adb3af47f72c9dd63cdf06d07dfb79d`
  - `reports/m18_adaptation_paired_comparisons.json`: `0c7c678b8b707478bf1a274917b5c4a80984321e6f2d91ac4b25710a8be0d39d`
  - `reports/m18_adaptation_protocol.json`: `fa00796c049b78a5f532a016617214b42ca2d48634ff68d73efa59fe5a17e998`
  - `reports/m18_candidate_comparison.csv`: `b871694f16f6165ec30efda55c589037947717c7c13e1281c678c7f1b6008bd3`
  - `reports/m18_complementarity.json`: `f50d1b2ff9dbb85da2dec4fd1d1fb326da4ef4072446012660577859edf24623`
  - `reports/m18_domain_transfer_results.json`: `1e7f03eee711611096801886a0690fa47c5a0d1827e810bc43db29ec0ea861ce`
  - `reports/m18_environment_learning_results.json`: `509c786fd77d6683ca69215b42e55721b3d84eff485c54fbe5a4aa89e6ae2344`
  - `reports/m18_historical_opportunity_matrix.csv`: `520fe3d267a8167c813c89190731a8ea40c712bcb512a26e4cb06d1d5d4e7378`
  - `reports/m18_overlap_diagnostics.json`: `4fefcd5f44ab5e7957ef19731630f4d11162a61eb5b161db9453b9a481a1f3d4`
  - `reports/m18_paired_comparisons.json`: `6ed6ce364eb3e88ab6b9837fb646d7a3f416e2ec0f5a5f68f54596e964273d22`
  - `reports/m18_public_notebook_benchmark_proposal.json`: `f109abad0022cb29b62490776afa188ae95b89e4d4e199be1a605ce56aec780a`
  - `reports/m18_public_notebook_integrated_audit.json`: `9d8d6231e837aa7adb9688a75a25c0d1ef381da296506b4a3edd604145ca12c8`
  - `reports/m18_robust_objective_verification.json`: `6a0329a70f5d4a3f277b328650d6eac57d5d27739b078768dc2292f8831f9a8c`
  - `reports/m18_robustness_results.json`: `0476322162f6743c2c83cc47ba58c3eecce193f1c38fcbca95acbd99fd4af5c5`
  - `reports/m18_strategic_audit.json`: `13d30bf2630944be13f8848364b7820d0aac3a646a5fc578247394e7ba3d7828`
  - `reports/m18_validation_gap_analysis.json`: `9560c8edda5a62eba3cdb2f4b80adb3085cdef9452c0d4314bf3108724920c17`
- Focused M18 tests: **18 passed**; complete local regression suite: **672 passed, 0 failed, 0 skipped** in 292.74 s (GNU wall 4:53.19; max RSS 414,876 KiB; CPU-only). Detailed results also recorded in `docs/STATUS.md` and the final completion report.
