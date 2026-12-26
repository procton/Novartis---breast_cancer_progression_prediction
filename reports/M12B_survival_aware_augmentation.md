# M12B — CPU-Only Survival-Aware Data Augmentation and Self-Supervised Representation

Date: 2026-12-26 | Milestone: M12B | Status: **COMPLETE locally (exploratory research)**

- Starting checkpoint: `628b2a71de049933de02d2c501e95117aa9e2c42`
- Config: `configs/m12b_survival_augmentation.json` SHA-256 `363a3fbdd5679a6b7f6b17a6c193b53714d2acb0da8d7e1b7a7cb42a42f39432`
- Stop condition: **`M12B_NEGATIVE_SCREENING_RESULT`**
- K03/K04.1a remain immutable reference deployment solutions. No Kaggle notebook, execution, submission, external data acquisition, GPU execution or confirmation access occurred.

## 1. Semantic corrections and governance

- M12A.1 erratum `reports/M12A_1_semantic_corrections.md` corrects CTCAE Grade >=3 adverse-event semantics (`CTCCOUNT` total and `CTCSOC`/`CTCHLG` masked category counts; 371/1,146 patients with `CTCCOUNT > 0`) and documents `RADIOLOC` category labels 1=Lymph nodes, 2=Breast, 3=Brain, 4=Thorax, 5=Abdomen(unobserved in training), 6=Other without generalizing identity inference to other masked fields.
- Historical M5/M12A source, reports, configs and artifact hashes preserved unchanged; corrections are recorded through versioned erratum + current docs.
- Competitive confidentiality and external-data eligibility policy recorded permanently in AGENTS/docs/ADR-060; no public forum disclosure, no organizer/provider contact or acquisition in M12B; clearly eligible sources do not require individualized public organizer authorization when published rules and source license clearly permit, while ambiguous/controlled sources remain blocked.

## 2. Locked candidates and Stage A verification

| Candidate | Method | Ratio | Matched control | Role |
|---|---|---:|---|---|
| `REF_K03_CLEAN` | none | 0 |  | reference |
| `M12B_CONSTRAINED_1X` | A | 1 | M12B_DUPLICATION_CONTROL_1X | candidate |
| `M12B_CONSTRAINED_3X` | A | 3 | M12B_DUPLICATION_CONTROL_3X | candidate |
| `M12B_COPULA_1X` | C | 1 | M12B_DUPLICATION_CONTROL_1X | candidate |
| `M12B_COPULA_3X` | C | 3 | M12B_DUPLICATION_CONTROL_3X | candidate |
| `M12B_LOCAL_INTERP_1X` | B | 1 | M12B_DUPLICATION_CONTROL_1X | candidate |
| `M12B_MASKED_REPRESENTATION` | D | 0 | REF_K03_CLEAN | candidate |
| `M12B_DUPLICATION_CONTROL_1X` | DUP | 1 |  | diagnostic_control |
| `M12B_DUPLICATION_CONTROL_3X` | DUP | 3 |  | diagnostic_control |

- K03 reference reconstruction PASS: clean `0.649927529242`, repeat-2027 `0.656512461210`, worst frozen `S05d_longitudinal_absent` `0.642222758886`, mean frozen `0.647185483631`; schedule worst `SCHED_EARLY_FOLLOWUP_RETAINED` `0.645894920163`, mean schedule `0.648129485001`.
- First outer-fold feasibility (fold `2027:0`, all nine candidates): wall `48.73 s`, peak RSS `691288 KiB` (target 2 GiB exceeded: `False`; hard 10 GiB exceeded: `False`).
- Generator determinism, representation determinism, fold isolation, row-order invariance (method A raw-table shuffle), matched duplication controls, sample-weight totals, real-only ECDF references and checkpoint checksum verification PASS. Full details in `reports/m12b_generator_registry.json` and `reports/m12b_runtime_resources.json`.

## 3. Synthetic-data quality (before predictive evaluation)

- All hard quality gates passed: `True` across 5 Stage B folds and both compact/transfer feature spaces.
- Hard gates: zero clinical/temporal/categorical/binary/ordinal/derived-coherence/non-finite violations; zero exact duplicates for synthetic methods A/C/B; duplication controls allowed to duplicate by design; all synthetic times > Day 99; event indicators binary.

| Candidate | Space | Max constraint violations | Exact dup rate max | Near dup mean | NN median distance mean | Discriminator AUC mean/max | Event fraction diff | KM abs diff mean | Missingness pattern match |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `M12B_CONSTRAINED_1X` | compact | 0 | 0.0000 | 0.0744 | 0.7400 | 0.749/0.757 | 0.0000 | 0.0000 | 1.000 |
| `M12B_CONSTRAINED_1X` | transfer | 0 | 0.0000 | 0.0000 | 3.9341 | 0.878/0.883 | 0.0000 | 0.0000 | 1.000 |
| `M12B_CONSTRAINED_3X` | compact | 0 | 0.0000 | 0.0831 | 0.6380 | 0.738/0.750 | 0.0000 | 0.0000 | 1.000 |
| `M12B_CONSTRAINED_3X` | transfer | 0 | 0.0000 | 0.0003 | 3.9155 | 0.891/0.897 | 0.0000 | 0.0000 | 1.000 |
| `M12B_COPULA_1X` | compact | 0 | 0.0000 | 0.0008 | 2.7220 | 0.761/0.780 | 0.0203 | 0.0585 | 1.000 |
| `M12B_COPULA_1X` | transfer | 0 | 0.0000 | 0.0000 | 11.5806 | 0.979/0.984 | 0.0072 | 0.0475 | 1.000 |
| `M12B_COPULA_3X` | compact | 0 | 0.0000 | 0.0019 | 2.6888 | 0.766/0.772 | 0.0068 | 0.0465 | 1.000 |
| `M12B_COPULA_3X` | transfer | 0 | 0.0000 | 0.0000 | 11.6841 | 0.981/0.984 | 0.0060 | 0.0442 | 1.000 |
| `M12B_DUPLICATION_CONTROL_1X` | compact | 0 | 1.0000 | 1.0000 | 0.0000 | 0.500/0.500 | 0.0000 | 0.0000 | 1.000 |
| `M12B_DUPLICATION_CONTROL_1X` | transfer | 0 | 1.0000 | 1.0000 | 0.0000 | 0.500/0.500 | 0.0000 | 0.0000 | 1.000 |
| `M12B_DUPLICATION_CONTROL_3X` | compact | 0 | 1.0000 | 1.0000 | 0.0000 | 0.500/0.500 | 0.0000 | 0.0000 | 1.000 |
| `M12B_DUPLICATION_CONTROL_3X` | transfer | 0 | 1.0000 | 1.0000 | 0.0000 | 0.500/0.500 | 0.0000 | 0.0000 | 1.000 |
| `M12B_LOCAL_INTERP_1X` | compact | 0 | 0.0000 | 0.5709 | 0.0006 | 0.559/0.569 | 0.0000 | 0.1556 | 1.000 |
| `M12B_LOCAL_INTERP_1X` | transfer | 0 | 0.0000 | 0.0000 | 2.1759 | 0.741/0.753 | 0.0000 | 0.1484 | 1.000 |

Near-duplicate and discriminator diagnostics are heuristic sanity checks, not formal privacy guarantees. Full per-space statistics are in `reports/m12b_synthetic_quality.json`.

## 4. Stage B exploratory screening (five repeat-2027 folds)

K03 same-fold reference primary: `0.656512461210`. Matched duplication controls are diagnostic references only.

| Candidate | Clean primary | Clean Δ vs K03 | Fold Δ nonneg | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Δ vs matched control | Clean route | Robustness route | Stage B pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `REF_K03_CLEAN` | 0.656512461210 | +0.000000000000 | 5/5 | +0.000000000000 | +0.000000000000 | +0.000000000000 | +0.000000000000 |  | False | False | False |
| `M12B_CONSTRAINED_1X` | 0.654619792196 | -0.001892669014 | 1/5 | -0.002100302006 | -0.000674945098 | -0.002037199978 | -0.000771119769 | -0.001490971207 | False | False | False |
| `M12B_CONSTRAINED_3X` | 0.654365663395 | -0.002146797815 | 2/5 | -0.002280208590 | -0.000895713444 | -0.002218665880 | -0.001314070132 | -0.002899089541 | False | False | False |
| `M12B_COPULA_1X` | 0.643738689935 | -0.012773771275 | 0/5 | -0.013804901910 | -0.011594895444 | -0.013730781933 | -0.011997526810 | -0.012372073468 | False | False | False |
| `M12B_COPULA_3X` | 0.641450406899 | -0.015062054311 | 1/5 | -0.017262179349 | -0.013903306286 | -0.015430995838 | -0.014070180317 | -0.015814346038 | False | False | False |
| `M12B_LOCAL_INTERP_1X` | 0.654072467604 | -0.002439993606 | 1/5 | -0.002853500048 | -0.001161417322 | -0.001994744499 | -0.001511392588 | -0.002038295800 | False | False | False |
| `M12B_MASKED_REPRESENTATION` | 0.658169001065 | +0.001656539855 | 2/5 | -0.000115310044 | +0.001889886391 | +0.000244908593 | +0.001939759967 | +0.001656539855 | False | False | False |
| `M12B_DUPLICATION_CONTROL_1X` | 0.656110763404 | -0.000401697806 | 2/5 | -0.000401697806 | +0.000717807567 | -0.000492408952 | +0.000422194275 |  | False | False | False |
| `M12B_DUPLICATION_CONTROL_3X` | 0.657264752937 | +0.000752291727 | 3/5 | +0.000261989587 | +0.001464887158 | +0.001111933686 | +0.001684931703 |  | False | False | False |

Stage B conclusion: No non-control eligible candidate passed either predeclared Stage B route; campaign closed after Stage B with negative evidence and Stage C explicitly not activated.

Paired patient-level bootstrap (B=2000 seed=3201 fixed OOF, common weights; frequencies not posterior probabilities) is in `reports/m12b_stage_b_screening.json` (`paired_bootstrap`) and matched comparison details in `reports/m12b_weighting_and_duplication_controls.json`.

## 5. Matched duplication controls, weighting and objective consumption

Row weights are uniform `1/(1+ratio)` for all augmented/control rows, so total training weight equals real outer-training count; preprocessing is fit on real outer-training rows only; synthetic/duplicate rows are transformed only; ECDF references are fit only on predictions for real outer-training patients. Duplication controls matched 1x/3x total record counts. Pairwise ranking uses pair weight product normalized by total eligible pair weight and excludes shared-provenance pairs; no pair×feature materialization.

| Control | Clean primary | Δ vs K03 | Worst frozen Δ | Mean frozen Δ |
|---|---:|---:|---:|---:|
| `M12B_DUPLICATION_CONTROL_1X` | 0.656110763404 | -0.000401697806 | -0.000401697806 | +0.000717807567 |
| `M12B_DUPLICATION_CONTROL_3X` | 0.657264752937 | +0.000752291727 | +0.000261989587 | +0.001464887158 |

Details of weights, total row counts, pair diagnostics and exclusions are in `reports/m12b_weighting_and_duplication_controls.json`.

## 6. Stage C full validation status

- **Stage C was NOT activated** because no eligible non-control candidate passed Stage B clean or robustness route with all hard diagnostics; campaign closed after Stage B per locked rule.
- Stage C reports (`m12b_cv_results.json`, `m12b_robustness_results.json`, `m12b_schedule_results.json`) explicitly record `stage_c_activated: false` and include Stage B screening evidence/summary, not fabricated full-CV results.

## 7. Runtime and resources

- CPU-only total campaign wall: `486.54 s`; Stage B wall: `192.93 s`; Stage A first-fold probe wall: `48.73 s`; Stage C wall: `0.00 s`.
- Peak process RSS: `729876 KiB` (`0.696 GiB`); target 2 GiB exceeded: `False`; hard 10 GiB exceeded: `False`.
- Versions: python=3.13.7, numpy=2.5.5, pandas=2.3.3, scipy=1.18.1, xgboost=3.5.0; no new dependencies installed; Kaggle Install dependencies remains empty.

## 8. Decision, limitations and next action

**Stop condition:** `M12B_NEGATIVE_SCREENING_RESULT`

- All results are exploratory local registry development evidence only; they do not estimate clinical-trial performance or the official combined competition score.
- No automatic promotion, M12C initiation, external data acquisition, GPU research, confirmation scoring, full-data refit or deployment notebook generation occurred or is authorized.
- M12C remains a separate future milestone preserving external registry/licensing governance; no contact or acquisition in M12B.
- Synthetic quality diagnostics are heuristic sanity checks, not formal privacy guarantees; synthetic records/labels are assumptions, not clinical evidence.
- Recommendation: retain K03/K04.1a immutable; await Architect review and separate Owner authorization before any next step.

Deliverables: `configs/m12b_survival_augmentation.json`, `reports/M12A_1_semantic_corrections.md`, `m12b_generator_registry.json`, `m12b_synthetic_quality.json`, `m12b_weighting_and_duplication_controls.json`, `m12b_stage_b_screening.json`, `m12b_cv_results.json`, `m12b_robustness_results.json`, `m12b_schedule_results.json`, `m12b_candidate_comparison.csv`, `m12b_runtime_resources.json`, `M12B_survival_aware_augmentation.md`.
