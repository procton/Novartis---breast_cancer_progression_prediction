# M32A CatBoost assessment

**Model-specific status:** `M32A_MODEL_CONDITIONAL_DEPENDENCY_OWNER_RUNTIME_DIAGNOSTIC`.
**Rubric snapshot:** conditional candidate **CATBOOST_EXACT_PUBLIC_VARIANTS_SAFE** baseline score **71/100** (above 60 conditional threshold, below 70 immediate threshold; hard-blocker-free).

## License, package and exact metadata
- License: **Apache-2.0**; no external pretrained checkpoint; models fitted locally on training folds only.
- PyPI latest **catboost 1.2.10** uploaded 2026-02-18; metadata inspected only. Candidate wheel `catboost-1.2.10-cp313-cp313-manylinux2014_x86_64.whl` size 97,111,368 bytes; no download/install in M32A.
- Existing local isolated CPU environment `experiments/local/m8b/venv_cpu` (Python 3.12.12) already contains catboost 1.2.10 (plus scikit-survival 0.28.0, xgboost-cpu 3.5.0, sklearn 1.9.1); no environment change made.
- Absent from main `.venv` and from both registered native Kaggle profiles (`numpy 2.1.3`, `pandas 2.3.3`, `scipy 1.18.1/1.16.3`, `xgboost-cpu 3.5.0/3.4.1`).

## Technical accessibility without changing Kaggle base libraries
- **Not yet established for Kaggle.** Local isolated CPU feasibility is verified, but Kaggle native availability and "Install dependencies" behavior are unknown. POLICY A permanently forbids replacing, upgrading or shadowing preinstalled NumPy/SciPy/pandas/XGBoost or other base libraries, and no runtime pip/overlay is allowed.
- CatBoost is conditionally accessible only if the Owner read-only diagnostic (`reports/m32a_kaggle_native_runtime_diagnostic.py`) confirms either (a) a compatible catboost distribution is already present, or (b) Kaggle's dependency mechanism can provide a pinned compatible wheel without modifying base libraries; either path requires Architect review, POLICY B approval and explicit Owner authorization.
- No GPU is needed for CatBoost on these small tables.

## Synthetic-only API/label/risk-direction probe (existing isolated CPU env)
- status: `PASS_SYNTHETIC_ONLY`
- synthetic_only: `True`
- real_patient_data_used: `False`
- network_used: `False`
- package_installation: `False`
- cox_fit_ok: `True`
- cox_risk_corr_true_risk: `0.9208139167`
- aft_fit_ok: `True`
- aft_negative_time_corr_true_risk: `0.9022808505`
- classifier_fit_ok: `True`
- classifier_proba_corr_true_risk: `0.7024205292`
- existing_isolated_env: `experiments/local/m8b/venv_cpu/bin/python`
- The probe confirms CatBoost Cox, SurvivalAft and binary classifier APIs accept the planned label conventions and yield finite predictions with correct risk direction (higher Cox margin / higher classifier probability / lower predicted survival time = higher risk) on synthetic data only. It does not train on real patient data and does not establish competitive performance.

## Public CatBoost variants and historical project evidence
- Public notebooks use CatBoost AFT (SurvivalAft Normal scales about 0.6–0.85, 600 iterations, depth 2, lr 0.02, l2 30, rsm 0.35, subsample 0.75, seeds 100+k), CatBoost Cox (loss Cox, 420 iterations, depth 4, lr 0.035, l2 12, seeds 512/539/584/617/701, signed time label event +T / censor -T), horizon classifiers (ByDay horizons 249/399/639, 250 iters depth 4 lr 0.035 l2 12 with sample weights derived from still-watched inverse probability), and IntervalHazard (edges [0,90,180,365,540,730,1095,1825,inf], 320 trees depth 3/4, appends interval index as feature, share weights). Public outer weights are public-board-derived and not usable.
- Historical M9.3 CPU results on frozen folds: standalone `CPU_CATBOOST_AFT_COMPACT` **0.643688** (delta vs K03 **-0.006240**, CI [-0.016411,+0.004016]); standalone `CPU_CATBOOST_COX_COMPACT` **0.636307** (delta **-0.013620**, CI [-0.025174,-0.002345]); transfer variants worse. Fixed complementary ensemble `M9_3_B15_CPU_CATBOOST_COX_COMPACT` **0.651883** (delta vs K03 **+0.001956**, CI [-0.001016,+0.004770]); `M9_3_B15_CPU_CATBOOST_AFT_COMPACT` **0.651566** (delta +0.001639, CI crosses zero). No route qualification; weak positive ensemble signal only.
- M9.3 did **not** test the exact public multi-seed Cox/AFT parameterization, categorical handling, horizon classifiers or interval-hazard formulation, nor the public feature tables. Safe re-specification must use P3-safe, training-only features with no acquisition/visit-frequency/missingness proxies or masked-code identity mappings.

## Why conditional opportunity, not immediate
- Positives: Apache-2.0, no pretrained weights, native survival objectives, existing isolated CPU package, synthetic API/risk-direction probe PASS, weak positive historical ensemble complementarity.
- Limitations: runtime unverified on Kaggle; no current authorization for optional dependency; standalone historical performance clearly negative; public features/weights/horizon/interval codings are governance-sensitive and partially novel, requiring careful predeclaration; hypothesis risk moderate.

## Approval and next step
1. Owner runs `reports/m32a_kaggle_native_runtime_diagnostic.py` in the target Kaggle environment (read-only, no installs) and records output plus installed package metadata; owner also catalogues attached datasets/models.
2. Architect reviews runtime evidence under POLICY A/B and approves predeclared M32B H1 (if runtime compatible) with fixed hypotheses, matched controls, temporal safeguards and falsification.
3. Owner explicitly authorizes M32B and any dependency path; no automatic execution, no base-library modification, no M32B started in M32A.
