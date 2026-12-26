# M18D — Local Public Notebook Static Methodology Audit

- **Date:** 2026-12-26
- **Status:** `STATIC_AUDIT_COMPLETE_REFERENCE_ONLY_NOT_ADOPTED`
- **Starting checkpoint:** `761da55e521b89e37c743328aa2056afaa84116e`
- **Audit config SHA-256:** `20ce56efe64963d6f7375def39c8a80629794833f4e48fc1845263b44da78fc0`
- **Aggregate-only:** no patient identifiers in this report; third-party notebook was not executed or modified.

## 1. Source integrity and hash verification

- Local path: `other/day-99-a-second-opinion-beyond-0-73.ipynb`
- File size: **171,873 bytes**
- Observed SHA-256: `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076`
- Previously recorded SHA-256: `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076`
- Previous sources: `reports/m16_2_public_notebook_methodology_audit.json`, `AGENTS.md`
- Hash match: **True**; discrepancy reported: **False**
- Notebook unmodified and excluded from commit: **True** (untracked; local `.git/info/exclude`; repository `.gitignore` unchanged to preserve protected evidence hashes)
- Executed/imported/copied by Executor: **False / False**

## 2. Structure and saved execution metadata

- nbformat 4.5; **42 cells** (17 Markdown / 25 code); 25 executed code cells; 3035 code lines; 6 cells with saved outputs.
- Recorded third-party papermill run: duration **2605.482491 s**, start `2026-12-26T06:25:13.385442+00:00`, end `2026-12-26T07:08:38.867933+00:00`, exception `None`.
- Kaggle metadata: accelerator `none (CPU)`, internet enabled `False`, GPU enabled `False`, attached data sources `4`, language version `3.13.18`.
- Saved outputs are aggregate logs from a **6-row placeholder test run (3 trial / 3 registry)** plus 1,146 training rows; not hidden-test outcomes and not population evidence.

## 3. Dependencies, runtime, and licensing

- Imported modules (24): `catboost`, `concurrent`, `gc`, `glob`, `hashlib`, `json`, `math`, `numpy`, `os`, `pandas`, `pathlib`, `re`, `scipy`, `sklearn`, `subprocess`, `survivalpfn`, `sys`, `tabpfn`, `time`, `torch`, `traceback`, `types`, `warnings`, `xgboost`
- Third-party imports: `catboost`, `numpy`, `pandas`, `scipy`, `sklearn`, `survivalpfn`, `tabpfn`, `torch`, `xgboost`
- Runtime package installation present: **True** — subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-index', '--no-deps', *wheels]) for TabPFN offline wheel files discovered recursively under /kaggle/input
- Network calls detected in code: **False**; notebook metadata declares internet disabled.
- Native Kaggle Runtime First policy compatible: **False**.
  - Runs pip install at notebook runtime for offline TabPFN wheels (policy requires Kaggle Install dependencies empty and no runtime package installation).
  - Depends on third-party model checkpoints (TabPFN v2 classifier/regressor, SurvivalPFN) attached as Kaggle datasets/models, not native libraries.
  - Uses non-native packages relative to the observed K04.1a native CPU runtime profile (e.g., tabpfn, survivalpfn, catboost; local environment not reproduced in this audit).
- TabPFN v2 usage present: **True**; license status in project: `BLOCKED_PENDING_APPROVAL` (Prior Labs License; no approved checkpoint/license).
- SurvivalPFN usage present: **True**; checkpoint SHA-256 matches M8A verified Apache-2.0 asset `a7b84480...` (already evaluated negatively in M8A; not adopted/executed).
- Embedded Apache 2.0 license text and multi-notebook attribution are present; audit is reference-only and copied nothing.

## 4. Data access and temporal boundary check

- Reads competition `train.csv`/`test.csv` plus eight supplementary tables; saved run uses **1146** training patients, therefore **does not respect the frozen 974-patient development partition**.
- Hidden-test outcomes read: **False**; test outcomes required: **False**; confirmation accessed by Executor: **False**.
- Aggregate day-boundary check: all tested feature day columns ≤99: **True** across 10 table/day columns; train rows 1146, test placeholder rows 6.
- Data-contract reliance note: The supplied competition data contract states all feature day values are <=99 inclusive; the aggregate raw-schema check confirms no >99 day values in the provided train split or six-row test placeholder. The Python code does not enforce <=99 inside every public blend feature builder (e.g., trajectory uses abs day without upper clipping), relying on that data contract; the secondary _inputs path explicitly filters visit days <=99.
- No external patient-level data detected; external attachments are model weights/wheels only.

## 5. Feature engineering and masked variable audit

- Saved-run feature table: 506 columns, 363 usable; menus {'CORE': 225, 'NOSCHED': 352, 'PP': 75, 'PPR': 79, 'PPRS': 99, 'TRIAL': 93}.
- Feature families: raw patient/staging/treatment, longitudinal visit trajectories (VS/ECOG/ECG/QS1/QS2), prior-history summaries/recency, fixed physiological ratios/composites, and public-recipe feature tables (probit/clinical trio/domain-pair/recency/landmark).
- Missingness/scaling is heterogeneous: median fill, optional missingness indicators, rank-Gaussian transforms for >10-level columns, quantile clipping; no single unified policy.
- Training-only preprocessing violations:
  - domain_pair_table computes within-current-cohort percentile ranks for CTCCOUNT/SAECOUNT/MHCOUNT (b[['CTCCOUNT','SAECOUNT','MHCOUNT']].rank(pct=True)). When called on test rows, these feature values depend on the test cohort distribution rather than a fixed training reference, violating strict train-only feature transformation.
  - Inference-time rank normalization inside each study group and the live l26 solver recompute correlations/weights on the hidden test cohort rows; ranks are monotone within study for the final prediction but the correlation/weight step is transductive inference-time adaptation.
  - No outer fold/holdout preprocessing or feature selection; all medians, quantile bounds, rank-Gaussian reference arrays, usable-column selection, and model fits use the full 1,146 training rows.
- **Inferred masked clinical identifier mappings detected — REJECTED:**
  - METALOC4 treated as liver metastasis — REJECTED — masked site identity must not be inferred (domain_features defines liver=flag(g('p_metaloc4')==1) and product engineering; probit_table sets liver=b.METALOC4)
  - METALOC2 treated as bone-only and METALOC1/3/4/5 as visceral count — REJECTED — masked site identity must not be inferred (p_bone_only uses p_metaloc2==1; p_visceral_n sums p_metaloc1/3/4/5)
  - RECSTATUS2 / RECSTATUS3 treated as PR/ER receptor negatives — REJECTED — masked receptor identity must not be inferred (domain_features prneg uses p_rec2==0; probit_table sets pr=b.RECSTATUS2 and p_er_or_pr_neg uses RECSTATUS3==0)
  - PriorMED PTMEDNAM classes 1-4 treated as endocrine and 5-6 as chemotherapy — REJECTED — masked treatment class identity must not be inferred (composites docstring states classes 1-4 long regimens (endocrine-like), 5-6 short (chemo-like); creates m_et_* and m_ch_* features)

## 6. Models, serialization, and validation audit

- Model families include ridge Cox, XGBoost Cox/AFT, ExtraTrees martingale regression, CatBoost Cox/AFT/classifiers, landmark-horizon classifiers, interval/bagged hazards, polynomial/RBF/additive kernel rankers, pairwise/spline/sparse rankers, TabPFN v2 users, SurvivalPFN, and multiple hand/public-recipe blends.
- Internal cross-validation present: **True** (used only for bagging; OOF C-index stored but not used for selection).
- Local validation used to select weights/models: **False**.
- Frozen 974 development partition used: **False**; confirmation separated: **False**; nested model selection: **False**.
- Test labels used: **False**; test-cohort transductive operations: domain_pair_table percentile ranks of three count features within the current prediction group; rank01 rank normalization applied within each study group (monotone, metric-invariant for final score but batch-size dependent for blending); l26_apply computes rank correlation matrix of candidate rankings on hidden trial rows, shrinks toward stored reference matrix, solves weights via Gaussian-process posterior conditioned on public scores and order constraints; SequentialPFN predicts all test rows in one batch then subsets ranks by study rows
- Validation verdict: **FAIL for project adoption**.

## 7. Leaderboard dependency and live adaptation

- Offline weights solved from public scores: **True**; embedded historical public scores: **15** + **7** at 0.72; board-order constraints: **5**; sent weight vectors: **2**.
- Public leaderboard usage chain:
  - WEIGHTS dictionary comments: solved offline from own public scores, negative ones capped.
  - L26_SCORES contains tuples mapping old ranking names to observed public leaderboard scores (0.55 to 0.72).
  - L26_ORDER encodes pairwise ordering read from the public board; L26_SENT stores two previously submitted mix weight vectors at 0.72; L26_PRIOR stores fixed latent-score prior/hyperparameters.
  - l26_levels runs 4,000 Gibbs draws (800 burn-in, seed 0) to infer latent ranking levels using public score intervals, order constraints and reference correlation matrices R/T.
  - l26_apply uses live hidden-trial rank correlations, shrink .85/.15 to stored L26_T, minimizes a negative expected-score ratio with SLSQP (cap=2.0, neg=4.0), minimum trial rows 100, minimum correlation with 0.72 blend .90, and fallback to L26_SENT[0] if refused/too few rows/error.
  - REGISTRY_PULL=0.08 adds M rank pull with clip ±0.25 and max shift guard; V1LP probe adds +0.14 line2 +0.04 failed step tuned via board feedback per comment.
  - Notebook Limits explicitly states solving after every score is a way to overfit faster and keep one submission that never saw the board.
- Does not call leaderboard API or read hidden labels (static): **True**; score-driven weight optimization: **True**.
- Saved placeholder observation: Recorded run output shows step_H L 3 0 0.000 0.000 0.000 0.0000 too few patients because the 6-row placeholder had 3 trial rows (<100). On real hidden test trial rows >=100, the live solver would activate; its behaviour is unverified locally and must not be executed or reproduced.

## 8. Submission contract and failure fallback

- Static output contract verdict: **PASS_STATIC — exact header/ID/finiteness contract validation appears implemented; not executed by executor.** — Requires finite numeric shape (n,), rejects constant predictions when n>1; final scores are rank01 or rank-based blends in (0,1].
- ID alignment: Reads sample_submission.csv and competition tables with dtype USUBJID=str; aligns predictions by exact sample ID mapping; checks uniqueness and set equality between sample and test IDs; writes UTF-8 CSV atomically via temp file + replace.
- Fail-closed behavior: **False** — A run can produce a valid submission.csv from a reduced/unreviewed model route despite advanced-model failure; markdown asks human to inspect warnings and Final routes.

## 9. Competition integrity findings

| ID | Topic | Verdict | Summary |
|---|---|---|---|
| F01 | File identity and recorded hash | PASS | Local notebook size 171,873 bytes and SHA-256 6c4853ff... matches previously recorded M16.2 audit/AGENTS hash exactly; no discrepancy. |
| F02 | Third-party notebook immutability and commit exclusion | PASS_POLICY | Notebook remains in other/, untracked and excluded from commit via local .git/info/exclude; repository .gitignore left byte-unchanged to preserve protected hashes; never modified or executed by executor. |
| F03 | Hidden-test labels and confirmation partition access | PASS_STATIC | No code reads hidden outcomes/labels or PROGRESS fields from test; code uses train PROGRESSDAY/PROGRESS only. Executor did not access confirmation partition or hidden test data. Saved outputs are only 6-row placeholder aggregate logs. |
| F04 | External patient-level data | PASS_STATIC | No external patient cohort or labels referenced; only competition data and model/wheel attachments. |
| F05 | Temporal boundary Day-99 | PASS_WITH_RELIANCE_NOTE | Raw schema check confirms all supplied feature day columns <=99 in train and test placeholder; code relies on data contract in several builders (trajectory/by_day/domain/recency) without explicit upper filter; _inputs path filters visits <=99; no post-Day99 features exist in supplied data. PriorMED masking rules remain respected by values; no fabricated times observed. |
| F06 | Masked clinical identifier inference | FAIL_PROJECT_INTEGRITY | Notebook explicitly maps masked METALOC4/METALOC2/METALOC1,3,5 to liver/bone/visceral, RECSTATUS2/RECSTATUS3 to PR/ER negatives, and PriorMED PTMEDNAM classes 1-4 vs 5-6 to endocrine-like vs chemo-like. Project policy forbids inferred mappings of masked identifiers; cannot be copied or used. |
| F07 | Training-only preprocessing and test-cohort transductive features | FAIL_PROJECT_GOVERNANCE | domain_pair_table within-group rank(pct=True) feature computation on prediction cohorts and inference-time correlation/weight adaptation violate strict train-only preprocessing; fitted preprocessing all uses full 1,146 training rows instead of frozen development folds. |
| F08 | Leaderboard-score-driven ensemble optimization | FAIL_PROJECT_GOVERNANCE | Embedded public scores, board order constraints, two sent weight vectors, offline solved WEIGHTS, registry pull/step probes and live GP/SLSQP trial weight solver explicitly optimize predictions using public leaderboard feedback. Prohibited for project selection/tuning and cannot be used as oracle. |
| F09 | Pre-trained model licensing and blocked assets | BLOCKED_PENDING_APPROVAL | TabPFN v2 wheels/checkpoints under Prior Labs License are used with runtime pip install; project status is BLOCKED_PENDING_APPROVAL (no approved checkpoint/license clearance). SurvivalPFN Apache-2.0 checkpoint hash matches M8A verified asset but was already evaluated with negative standalone evidence in M8A/M8B; no model asset adopted or executed here. |
| F10 | Kaggle Native Runtime First Policy and dependencies | FAIL_POLICY | Notebook performs runtime pip install of offline wheels and requires non-native model/package attachments; incompatible with policy requiring Kaggle Install dependencies empty and no runtime package replacement/install. |
| F11 | Fail-closed behavior | FAIL_ENGINEERING_PRINCIPLE | Broad try/except fallback and backup-Cox export can produce valid submission from reduced/unreviewed route despite advanced fit failure; status/warnings require manual inspection. |
| F12 | Submission contract static validation | PASS_STATIC | valid/export check shape/finiteness/nonconstant predictions, exact ID/header alignment and unique IDs, UTF-8 atomic file replacement; no patient IDs in saved outputs; not executed in this audit. |
| F13 | Attribution and license provenance | REFERENCE_ONLY_REVIEWED | Notebook embeds Apache 2.0 text and credits multiple public Apache-2.0 notebooks plus SurvivalPFN; TabPFN v2 Prior Labs License noted. No third-party code copied; adoption not authorized. |

## 10. Method hypothesis register (no hypothesis executed or adopted)

- **Polynomial/RBF/additive kernel survival rankers with rank-Gaussian features and pairwise loss** — M16.2 tested polynomial-kernel Cox/ranking and matched linear controls with rank-Gaussian preprocessing: negative screening, no promotion. Other kernel families and pairwise/gap/spline/sparse rankers were not systematically implemented in M16.2. Status: `NOT_AUTHORIZED_NOT_EVALUATED; may only be independently reimplemented under a future milestone with frozen development protocol, no reuse of notebook code/weights/leaderboard data.`
- **Ensemble of heterogeneous rankers via normal-score/rank averaging with internal bagging** — M15 nested concordance stacking negative; M16.2 matched controls negative; generic bagging/rank blending tested in M9.1/M9.2/M9.3/M15 without passing routes. Status: `NOT_AUTHORIZED_NOT_EVALUATED; any new ensemble must avoid leaderboard-derived weights and tune only within training folds under locked routes.`
- **Interval-horizon discrete hazard classification with weighted known-status training and bagging** — M13 IPCW multi-horizon XGBoost and PWE XGBoost were negative screens; tree/catboost horizon membership not separately promoted. M16.2 martingale XGBoost negative. Status: `NOT_AUTHORIZED_NOT_EVALUATED; overlaps prior negative branches and requires clean independent specification and no masked-code semantic maps.`
- **Conditional KM log-time imputation target and martingale-residual tree regression** — Accepted M8A/M8B pseudo-RMST framework uses KM jackknife RMST; M16.2 tested martingale-residual XGBoost (negative). Conditional KM log-time target not systematically tested. Status: `NOT_AUTHORIZED_NOT_EVALUATED.`
- **Multi-view visit-table omission rank averaging (clean plus omitted VS/ECG/QS1/QS2)** — M16.2 evaluated fixed five-view K03 inference exactly; negative screening with 60/60 unused-modality invariance checks. Status: `ALREADY_EVALUATED_NEGATIVE_M16_2; no adoption.`
- **Foundation-model tabular survival/prediction recipes (SurvivalPFN/TabPFN v2)** — SurvivalPFN Apache-2.0 evaluated M8A negative standalone; TabPFN v2 is BLOCKED_PENDING_APPROVAL with no approved checkpoint/license; TabICLv2 BSD-3-Clause evaluated M8A/M8B-negative; TabPFN v2 not acquired/executed. Status: `BLOCKED_OR_ALREADY_EVALUATED; no execution/download authorized.`
- **Study-specific routing/blending per STUDYTYPE** — STUDYTYPE is accepted routing-only metadata; official score averages per-study C-indices. M15/M15 prospective registry specialization was not triggered/prospective only; no production routing authorized. Public-leaderboard-derived weight tuning rejected. Status: `NOT_AUTHORIZED_NOT_EVALUATED; routing concept allowed only with predeclared validation; leaderboard-driven weights rejected.`

## 11. Key evidence citations (cell index / line)

- `notebook_description_and_reported_public_score`: cell 0 (e7735e3d) line 3: `The trial optimizer combines 85% of the observed correlation matrix with 15% of the reference matrix. This limits the ef`; cell 0 (e7735e3d) line 5: `Use CPU with Internet off. Attach the [competition data](https://www.kaggle.com/competitions/novartis-breastcancer/data)`
- `runtime_offline_wheel_installation`: cell 1 (e43ce2a6) line 22: `[sys.executable, "-m", "pip", "install", "--quiet", "--no-index", "--no-deps", *wheels],`; cell 1 (e43ce2a6) line 17: `str(p) for p in Path("/kaggle/input").rglob("*.whl") if "tabpfn-offline-wheels" in str(p).lower()`
- `registry_pull_constant`: cell 1 (e43ce2a6) line 28: `REGISTRY_PULL = 0.08`
- `competition_data_root_and_full_training_read`: cell 3 (be801e14) line 21: `os.environ.get("NBC_DATA", ""),`; cell 3 (be801e14) line 46: `(train, tabs), (test, test_tabs) = load_split(ROOT, "train"), load_split(ROOT, "test")`; cell 3 (be801e14) line 47: `T, E = train.PROGRESSDAY.values.astype(float), train.PROGRESS.values.astype(int)`
- `trajectory_without_upper_day_filter`: cell 7 (0362c271) line 54: `distance = d[day].abs() + 1000 * (d[day] > 0)  # a reading before day 0 always beats one after it`
- `prior_medication_class_clinical_inference`: cell 7 (0362c271) line 145: `"""Second-generation features: what oncologists derive from the same tables. Classes 1 to 4 are long regimens (median th`
- `masked_metalloc_inference`: cell 14 (6c93659e) line 46: `liver, prneg, recurrent = (`; cell 14 (6c93659e) line 47: `flag(g("p_metaloc4") == 1),`; cell 14 (6c93659e) line 70: `# liver products`; cell 14 (6c93659e) line 85: `Z["p_bone_only"] = flag((g("p_metaloc2") == 1) & (g("p_nmeta") == 1))`; cell 20 (9237c1c2) line 46: `b.METALOC4,`; cell 20 (9237c1c2) line 69: `yes((liver == 1) | (b.METALOC3 == 1)),`
- `masked_receptor_inference`: cell 14 (6c93659e) line 48: `flag(g("p_rec2") == 0, g("p_rec2")),`; cell 20 (9237c1c2) line 48: `b.RECSTATUS2,`; cell 20 (9237c1c2) line 51: `back, young, prneg, high = stage < 8, age <= 2, pr == 0, grade >= 3`
- `day99_elapsed_time_and_martingale_target`: cell 10 (83f9573d) line 134: `t = T - 99.0`; cell 10 (83f9573d) line 74: `def martingale_target(T, E):`
- `kernel_models`: cell 15 (72bb49c0) line 40: `def kern(A, B, kind, g):`; cell 15 (72bb49c0) line 42: `if kind == "poly2":`; cell 15 (72bb49c0) line 45: `if kind == "poly3":`; cell 15 (72bb49c0) line 52: `if kind == "add":  # one smooth curve per column, plus the linear part`
- `catboost_survival_aft`: cell 15 (72bb49c0) line 125: `class CatAFT:`; cell 15 (72bb49c0) line 139: `loss_function=f"SurvivalAft:dist=Normal;scale={(.6, .75, .55, .85)[k % 4]}",`
- `tabpfn_v2_weights_and_models`: cell 16 (beb1ef0a) line 1: `def find_tabpfn_ckpt(kind="regressor"):`; cell 16 (beb1ef0a) line 4: `f"/kaggle/input/**/tabpfn-v2-{kind}.ckpt",`; cell 16 (beb1ef0a) line 77: `s.m = TabPFNRegressor.create_default_for_version(`; cell 16 (beb1ef0a) line 109: `from tabpfn import TabPFNClassifier`
- `probit_ensemble_and_internal_bagging`: cell 21 (1bcb3ab6) line 256: `class ProbitEnsemble:`; cell 21 (1bcb3ab6) line 264: `"kernel": (0.26, lambda s: PolyPairs()),`; cell 21 (1bcb3ab6) line 287: `folds = make_folds(T, E, 5, self.repeats, 2026)`; cell 21 (1bcb3ab6) line 299: `self.oof[name] = [cindex(T, E, s) for s in seen]`
- `test_cohort_percentile_feature_normalization`: cell 25 (e2bc1db7) line 212: `b[["CTCCOUNT", "SAECOUNT", "MHCOUNT"]].rank(pct=True),`
- `prior_and_landmark_windows`: cell 25 (e2bc1db7) line 311: `med = med[med.PTMEDSTARTDAY <= 0]`; cell 25 (e2bc1db7) line 354: `d[d[day].between(*w)].groupby(ID).value.median() for w in ((-45, 14), (56, 99))`
- `survivalpfn_asset_and_checkpoint_hash`: cell 26 (b0522401) line 189: `SHA = "a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb"`; cell 26 (b0522401) line 195: `weights = next(folder.rglob("survivalpfn_v0.1.pt"))`; cell 26 (b0522401) line 203: `self.m = SurvivalEstimator(device="cpu", model_path=str(weights)).fit(`
- `interval_hazard_and_bagged_hazard`: cell 26 (b0522401) line 216: `class IntervalHazard(Ranker):`; cell 26 (b0522401) line 246: `class BaggedHazard(Ranker):`
- `seven_model_public_blend`: cell 28 (04822762) line 2: `SHARES = pd.DataFrame(`; cell 28 (04822762) line 79: `class PublicBlend:`
- `secondary_random_probes_and_old_rankings`: cell 30 (2dc57856) line 12: `class SequentialPFN:`; cell 30 (2dc57856) line 51: `class OldRankings:`; cell 30 (2dc57856) line 95: `)  # a probe of 12-18: V1 with a step up after a failed or a second line`
- `weights_solved_from_public_scores`: cell 32 (189da519) line 1: `# Weights solved offline from our own public scores, negative ones capped (sections 3 and 5). The rankings themselves ar`; cell 32 (189da519) line 2: `WEIGHTS = {`
- `public_leaderboard_score_and_order_constraints`: cell 33 (b02c993c) line 42: `L26_SCORES = [`; cell 33 (b02c993c) line 59: `L26_ORDER = [`; cell 33 (b02c993c) line 66: `L26_SENT = [`; cell 33 (b02c993c) line 15: `L26_HR = ["BR", "F", "V1", "M", "Y", "K", "P", "S", "M75F", "M75Y"]`; cell 33 (b02c993c) line 16: `L26_HT = ["BT", "C", "F", "V1", "Y", "M", "K", "W", "P", "V1LP", "A"]`; cell 33 (b02c993c) line 88: `L26_PRIOR = dict(`
- `live_trial_weight_solver`: cell 33 (b02c993c) line 97: `def l26_levels(RT, n=4000, burn=800, seed=0):`; cell 33 (b02c993c) line 164: `def l26_weights(RT, starts, cap=2.0, neg=4.0):`; cell 33 (b02c993c) line 191: `def l26_apply(pred, rows, votes, offline, min_rows=100, min_corr=0.90):`; cell 33 (b02c993c) line 204: `RT = np.corrcoef(X.T)`; cell 33 (b02c993c) line 207: `RT = .85 * RT + .15 * np.asarray(L26_T, dtype=float)`; cell 33 (b02c993c) line 197: `if n >= min_rows:`; cell 33 (b02c993c) line 217: `out[np.asarray(rows)] = l26_rank(s) / n`
- `registry_adjustment_and_study_type_routing`: cell 35 (36d9228c) line 25: `def registry_adjust(score, m):`; cell 35 (36d9228c) line 36: `groups = test.groupby("STUDYTYPE").indices`
- `submission_validation_and_export`: cell 35 (36d9228c) line 1: `def valid(p, n):`; cell 35 (36d9228c) line 10: `def export(values):`; cell 35 (36d9228c) line 11: `sample = pd.read_csv(Path(ROOT) / "sample_submission.csv", dtype={ID: str})`; cell 35 (36d9228c) line 21: `tmp.replace("submission.csv")`
- `fallback_try_except_and_model_status`: cell 37 (baee6b79) line 4: `except Exception as exc:`; cell 37 (baee6b79) line 5: `issue("seven-model fit", exc)`; cell 39 (5f048622) line 6: `issue("secondary models", exc)`; cell 39 (5f048622) line 21: `status[key] = "trial mix (see step_H)"`; cell 39 (5f048622) line 30: `export(pred)`
- `notebook_attribution_and_limits`: cell 40 (a6f9b0fe) line 3: `Adapted from the supplied prvsiyan notebook. This edition removes the exploratory plots, reuses visit predictions, chang`; cell 40 (a6f9b0fe) line 16: `* Built with PriorLabs-TabPFN: TabPFN v2 (Hollmann et al., Nature 2025), Prior Labs License, weights from `prior-labsai/`; cell 40 (a6f9b0fe) line 26: `* Solving again after every score is a way to overfit faster. Keep one submission that never saw the board.`
- `embedded_apache_license`: cell 41 (1904edd9) line 1: `<details><summary>Apache License 2.0</summary>`

## 12. Limitations

- Static inspection only; the third-party notebook was not executed, imported, or tested at runtime by the Executor.
- No model checkpoints, wheels or attachments were downloaded, inspected, unpickled or executed; license analysis is based on notebook text and prior project records, not legal advice.
- Saved outputs in the notebook JSON are prior third-party execution artifacts (including a 6-row placeholder test run) and are not validation evidence or target population estimates.
- No hidden test or confirmation partition data was accessed; no model performance was recomputed or verified; the notebook's public leaderboard claims (e.g., 0.72/0.73 references and embedded historical scores) are contextual only and never used as an oracle.
- Static code inspection cannot prove absence of all runtime behaviors, library version differences, or untracked files; findings cover the pinned 171,873-byte notebook hash only.
- Raw schema day check is aggregate-only over supplied tracked competition CSVs; test placeholder rows are synthetic fixtures and not representative.
- This audit does not constitute M18 model research, model selection, candidate execution, or authorization for any future milestone.

## 13. Decision

- Local source availability update: **True**; hash verified before audit: **True**; discrepancy: **False**.
- Audit status: **COMPLETE_LOCAL_STATIC_AUDIT_ONLY**; stop condition **`M18D_STATIC_AUDIT_COMPLETE_REFERENCE_ONLY`**.
- Notebook executed/modified/committed: **False / False / False**.
- Adoption verdict: **REFERENCE_ONLY_REJECTED_FOR_DIRECT_ADOPTION**
- Decision: NOT_ADOPTED — static audit documents prohibited leaderboard-dependent weight optimization/live transductive solver, inferred masked clinical identifier mappings, test-cohort feature normalization, blocked Third-party model assets/licensing, runtime pip installation conflicting with native runtime policy, fail-open fallbacks, and absence of frozen development validation.
- Reference deployment solutions unchanged: **K03, K04.1a**.
- Permitted follow-up: Architect review of the hypothesis register only; any selected hypothesis must be independently specified and reimplemented from scratch under a separately authorized milestone with CPU-only frozen 974-patient development evaluation, train-only preprocessing, no leaderboard-derived parameters, no masked code mapping, approved licenses/empty Kaggle install dependencies and fail-closed validation. No notebook code, weights, leaderboard data or outputs are imported into project source.
