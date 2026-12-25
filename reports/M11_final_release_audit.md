# M11 Final Release Audit and K04 Full-Data Production Refit

## Status

**COMPLETE locally; target status `READY_FOR_MANUAL_KAGGLE_EXECUTION` (local readiness only).** No automatic Kaggle submission, hidden-test probing, model search, additional tuning, K03 modification or unauthorized configuration change was performed. This does not claim successful Kaggle cloud execution.

- Starting checkpoint: `502b77b063b6dd33adde8c99763b0eff059ae291`
- K04 configuration: `configs/k04_full_data_refit.json` SHA-256 `02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448`
- K04 notebook: `notebooks/k04_full_data_three_family_ensemble.ipynb`; size **453990 bytes**; SHA-256 `b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3`

## Stage A — M11 final release audit

- **Audit status:** `PASS`. Verified all 326 M10-protected tracked files, M10 report/config hashes, all 19 raw CSV hashes, 4/4 private M9.4B artifacts (hash-only), frozen M3 contract `7b0e2f79eb3ceeebfeaad227ed06817479c293e5b1e790fb7838584951f40502` / manifest `a6828e4b6e7dd459703a67a914c08bbad2db87dccfc9e49697cecbaac672b210`, K03 notebook unchanged (`94485d85f8f1d8a527d6a439856451dab33ea370acd5f5c4f0b6566e69b61421`).
- **Model selection and confirmation closure:** M9.4B completed with accepted recommendation `RECOMMEND_RETAIN_K03`; historical confirmation C-index `0.6056842105263158` (91 events/81 censored/172 patients) remains historical aggregate only and is not independent for K04. Development model search formally closed.
- **Accepted 974-patient K03 reproduction:** model and training-reference fingerprints reproduced exactly for all three components in 4.037 s; 30/39, 30/39 and 146/151 raw/encoded counts; target counts 515 events/459 censored.
- **K04 scientific equivalence:** all 14 checks passed; components, preprocessing, component order, ensemble weights/method, component prediction semantics, ECDF method/formula/flags and risk direction are identical to K03; the sole authorized scientific change is training population membership (974 development → all 1,146 labeled registry patients) plus resulting learned parameters/support/reference distributions.

## Stage B — Locked K04 configuration

- Config locked at `02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448` (canonical `02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448`); scientific definition hash `8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc` equals accepted K03 functional definition.
- Explicitly authorizes full-data training on 1,146 labeled registry patients (606 events, 540 right-censored, STUDYTYPE=2, PROGRESSDAY>99); prohibits model/feature/hyperparameter/weight search, outer-fold averaging, automatic submission and K03 modification.

## Stage C — Full-data local production refit

- Fit on all 1,146 labeled registry patients completed in **4.356 s**; deterministic refit in 4.388 s; training membership hash `628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`; event/censor counts `606/540`; study type `2` for all patients; 9 training-file integrity hashes verified.
- Preprocessing, encoded-column support, model parameters and per-component training-reference ECDF references were recomputed exclusively from the complete 1,146-patient training population. No test data were used for fitting or normalization.
- Exact accepted equal-weight (1/3 each) aggregation of independently ECDF-normalized component risks; no second normalization of combined ensemble score.

| Component | Raw | Encoded K03 974 → K04 1146 | Model fingerprint | Reference fingerprint |
|---|---:|---:|---|---|
| `component_a_aft_ecog` | 30 | 39 → 39 | `7e75a2fe2a70cbdde216875f436da655c2a909d57eaa7b413728f96a69dd39d1` | `1bbe0f821b6123312dce5091d0be1f90feb4b4f0aa6348f140d82fc991c6f1fa` |
| `component_b_xgbcox_ecog` | 30 | 39 → 39 | `d789adc7d0d3be365b744971c0964834e0330e0cf3267bc0283484bd45bdf26f` | `a1fe1bb8a2f8b84acb22ec20e46d3e7e82de9e8b3394c8193c5b8ca592eb5066` |
| `component_c_rank_transfer` | 146 | 151 → 150 | `6db1fe315ab244b6084d15d07dc845214d94b737fba043f628924c1c9effb102` | `7435d785fb509ff1a0df90084488329c3c56a65df3f41ee5eb658f7cbcc7322e` |

Deterministic encoded-support changes vs accepted K03 974 fit (consequence of accepted preprocessing on 1,146 patients):
- `component_a_aft_ecog`: encoded support unchanged (39 features).
- `component_b_xgbcox_ecog`: encoded support unchanged (39 features).
- `component_c_rank_transfer`: added `['stage_initial_baseline_gap__missing']`, removed `['priormed_recorded_class_count', 'vs_pulse_pressure_latest']`; raw dropped features unchanged `{'priormed_class_6': 'constant_or_single_value_in_training', 'priorrad_location_5': 'constant_or_single_value_in_training'}`.

- **Deterministic reproduction:** PASS (`training_pair_passes=True`); raw/encoded feature max abs diffs {'component_a_aft_ecog': 0.0, 'component_b_xgbcox_ecog': 0.0, 'component_c_rank_transfer': 0.0} / {'component_a_aft_ecog': 0.0, 'component_b_xgbcox_ecog': 0.0, 'component_c_rank_transfer': 0.0}; sorted ECDF reference max diffs {'component_a_aft_ecog': 0.0, 'component_b_xgbcox_ecog': 0.0, 'component_c_rank_transfer': 0.0}; model/reference fingerprints identical across two full fits.
- The 172 previously held-out confirmation patients are now training members. No in-sample concordance was computed or presented as generalization evidence, and confirmation was not rescored.

## Stage D — Human-readable Kaggle notebook

- Notebook deterministically generated from accepted local source definitions; 48 cells (11 Markdown, 37 plain-Python code), 228 exported definitions from 11 authoritative source files; serialized UTF-8 size **453990 bytes** < 900,000-byte limit; no outputs or execution counts.
- Provenance records source-file/definition SHA-256 hashes, cell mappings, locked configuration, dynamic input/output contract and readable-source scan; verification against repository source definitions PASS.
- Default input root `/kaggle/input/competitions/novartis-breastcancer`; output `/kaggle/working/submission.csv`; pinned Kaggle Install dependencies `('numpy==2.5.5', 'pandas==2.3.3', 'scipy==1.18.1', 'xgboost-cpu==3.5.0')`; CPU backend; internet disabled; no runtime package-installation commands, model downloads, external checkpoints or encoded/compressed/dynamic source mechanisms.
- Dependency diagnostics are printed for all four pinned packages and fail with actionable instructions on mismatch; timed placeholder notebook execution succeeded in 4.823 s.

## Stage E — Local versus notebook parity

- **Parity status: `PASS`** (campaign 36.503 s). Placeholder six supplied synthetic test patients: raw/encoded feature values max diff 0.0, missingness masks equal, exact model/reference fingerprints, training-reference ECDF exact, component raw/normalized predictions and ensemble max diff 0.0, identical ranks and submission IDs, strict validation PASS.
- Additional dynamic cohorts: 37-row synthetic cohort (mixed study type, unseen categories, missing/duplicate ECOG, sparse tables, extra ignored target columns), 23-row structural trial-missingness cohort (all supplementary tables empty, four table files absent, patients preserved), row-order/reversed-order + shuffled-table invariance, and subset batch-composition invariance sizes 1/5/11. All checks PASS with exact 0.0 differences.
- Notebook source privacy: raw competition records not embedded; no train or placeholder test patient identifiers in notebook/provenance; stdout aggregate-only without patient identifiers.
- Deterministic regeneration byte-for-byte matches committed notebook; provenance validation PASS.

## Stage F — Release gate and resources

- Local CPU runtime/memory: K04 full fit 4.356 s, whole release audit session 55.334 s, process peak RSS **253504 KiB** (~247.6 MiB), CPU-only, far below local 7-hour/10 GiB targets.
- Local placeholder submissions remain under ignored `artifacts/k04/`; committed reports contain no patient identifiers or predictions.
- Protected historical configs/notebooks/evidence/raw CSV hashes unchanged; K03 untouched; no repository-root submission.csv; no automatic Kaggle execution/submission.

## Required deliverables

- `configs/k04_full_data_refit.json`
- `notebooks/k04_full_data_three_family_ensemble.ipynb`
- `reports/M11_final_release_audit.md`
- `reports/K04_full_data_refit_readiness.md`
- `reports/k04_training_manifest.json`
- `reports/k04_local_notebook_parity.json`
- `reports/k04_notebook_provenance.json`
- `reports/k04_runtime_resources.json`
- `reports/K04_offline_dependency_report.md`

**Final regression suite (executed after release audit):** **350 passed, 0 failed, 0 skipped** in **249.96 s** (GNU wall `4:10.36`; max RSS `397,104 KiB`; CPU-only); focused K04/M11 tests 13 passed; M10 focused evidence tests included in full suite.

**Stop condition:** stop after preparing K04 for Owner manual Kaggle execution. No automatic submission, hidden-test probing, additional model search or unauthorized configuration change is authorized.