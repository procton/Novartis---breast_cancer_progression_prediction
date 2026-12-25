# K04 Full-Data Refit Readiness

**Status:** `READY_FOR_MANUAL_KAGGLE_EXECUTION` (local readiness only; no Kaggle execution or automatic submission has occurred).

## Locked K04 release contract

- Starting checkpoint: `502b77b063b6dd33adde8c99763b0eff059ae291`; K03 reference config SHA-256 `70aac62b4a7507f532947a57d4e9ef21f437fa6961eee663ba447368ba091ff4`.
- K04 config: `configs/k04_full_data_refit.json` SHA-256 `02a8397ab1949ee669cd47afba597e72e06ba17e9246514a9f251dcb9a683448`.
- Selected architecture: `ENS_K02_XGBCOX_RANK` with exact accepted K03 three components, feature spaces, preprocessing rules, objectives, hyperparameters, seeds, regularization, risk direction, ECDF midrank normalization and equal 1/3 weights.
- Scientific equivalence hash: `8376a1f6d2b0b671f31031253f97295dc5e161754e806075a312cd68fc13c7dc`; Stage A audit status `PASS`.

## Full-data training population and refit

- Training population verified: **1146 labeled registry patients**, **606 observed progression events**, **540 right-censored observations**; all `STUDYTYPE=2`, `PROGRESSDAY > 99`.
- Membership fingerprint: `628c7186afa80412528c37b7df4a93dc798d3eb03702c76aaa044646fa1f750f`; 9 training-file integrity hashes verified before fitting.
- Previously held-out confirmation patients `172` are now training members; historical confirmation C-index is not independent evidence for K04 and was not rescored. No in-sample concordance was computed or presented as generalization evidence.
- Component fits converged/completed with finite predictions and exact deterministic refit verification (`True`).

| Component | Raw | Encoded (K03 974 → K04 1146) | Model fingerprint | Training-reference fingerprint |
|---|---:|---:|---|---|
| `component_a_aft_ecog` | 30 | 39 → 39 | `7e75a2fe2a70cbdde216875f436da655c2a909d57eaa7b413728f96a69dd39d1` | `1bbe0f821b6123312dce5091d0be1f90feb4b4f0aa6348f140d82fc991c6f1fa` |
| `component_b_xgbcox_ecog` | 30 | 39 → 39 | `d789adc7d0d3be365b744971c0964834e0330e0cf3267bc0283484bd45bdf26f` | `a1fe1bb8a2f8b84acb22ec20e46d3e7e82de9e8b3394c8193c5b8ca592eb5066` |
| `component_c_rank_transfer` | 146 | 151 → 150 | `6db1fe315ab244b6084d15d07dc845214d94b737fba043f628924c1c9effb102` | `7435d785fb509ff1a0df90084488329c3c56a65df3f41ee5eb658f7cbcc7322e` |

Deterministic learned-support changes vs accepted K03 974 fit:

- `component_a_aft_ecog`: added `[]`, removed `[]`; raw dropped features K03 `{}` / K04 `{}`.
- `component_b_xgbcox_ecog`: added `[]`, removed `[]`; raw dropped features K03 `{}` / K04 `{}`.
- `component_c_rank_transfer`: added `['stage_initial_baseline_gap__missing']`, removed `['priormed_recorded_class_count', 'vs_pulse_pressure_latest']`; raw dropped features K03 `{'priormed_class_6': 'constant_or_single_value_in_training', 'priorrad_location_5': 'constant_or_single_value_in_training'}` / K04 `{'priormed_class_6': 'constant_or_single_value_in_training', 'priorrad_location_5': 'constant_or_single_value_in_training'}`.

## Kaggle notebook and parity

- Notebook: `notebooks/k04_full_data_three_family_ensemble.ipynb`; size **453990 bytes** (limit 900,000); SHA-256 **`b70dbc9a81567f8ecbcf624d2912df6b3e1d9da6ab09d460758d5aa06a5c54f3`**.
- Provenance: `reports/k04_notebook_provenance.json` SHA-256 `20e8b6bec1f75984fb2e11118db6dca0f68d1668ac6bd2bbb3745af350ed3f01`; source definitions `228` from `11` files; deterministic read-only plain Python cells; no stored outputs/execution counts.
- Parity status: **PASS** across six supplied placeholder patients, 37-row synthetic dynamic cohort, 23-row structural trial-missingness cohort (all supplementary empty and four table files absent), row-order invariance, batch-composition invariance and strict submission validation.
- Local vs notebook exact differences: raw/encoded features 0.0, model fingerprints/reference fingerprints equal, training-reference ECDF exact, component raw/normalized and ensemble predictions max abs diff 0.0 with identical ranks and submission ID order.

## Local CPU runtime/memory evidence

- K03 974-patient reproduction fit wall: 4.037 s.
- K04 full 1,146-patient fit wall: 4.356 s; deterministic refit 4.388 s.
- Notebook generation: 0.339 s; placeholder notebook execution: 4.823 s; full local-vs-notebook parity campaign: 36.503 s; release audit session wall: 55.334 s.
- Process peak RSS: **253504 KiB** (~247.6 MiB); CPU-only; no GPU used. Local runtime is far below the 7-hour local target and 10 GiB memory target.
- Exact resource measurements are recorded in `reports/k04_runtime_resources.json`; local placeholder submissions remain under ignored `artifacts/k04/`.

## Owner manual Kaggle execution instructions

1. Create/import a Kaggle notebook from `notebooks/k04_full_data_three_family_ensemble.ipynb`; do not modify its source or attach external checkpoints.
2. In Kaggle Notebook Settings -> **Install dependencies**, configure exactly: `numpy==2.5.5, pandas==2.3.3, scipy==1.18.1, xgboost-cpu==3.5.0`. Use a CPU runtime with internet disabled; competition data is mounted at `/kaggle/input/competitions/novartis-breastcancer`.
3. Run all notebook cells top-to-bottom. Confirm all four `DEPENDENCY_DIAGNOSTIC` lines report pinned versions, the aggregate summary reports 1,146 training patients / 606 events / 540 censored and component fits completed/converged, all predictions are finite in [0,1], and `/kaggle/working/submission.csv` passes validation.
4. If dependency, training-integrity, model or submission validation fails, stop and report the error; do not install packages at runtime, alter the backend or hand-edit predictions.
5. Download/inspect `/kaggle/working/submission.csv` (exactly `USUBJID,prediction`) and submit manually under Owner authority and competition submission limits. This milestone does not submit automatically.

## Release gate

- Required deliverable paths present: `True`.
- Protected historical evidence and 19 raw CSVs unchanged; K03 config/notebook unchanged; K04 config/model/notebook evidence canonical/aggregate-only, with no patient identifiers or predictions in committed reports.
