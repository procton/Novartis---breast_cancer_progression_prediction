# M8A — Foundation-Model Survival Research and Feasibility Report

**Status: COMPLETE locally (research/feasibility; awaiting Architect review and Owner authorization before any M8B/M9 work). No Kaggle notebook was generated, executed or submitted; no candidate was promoted; K03 remains reference deployment champion.**

Date: 2026-12-23  
Starting accepted checkpoint: `a6969d8cb51f98f4151f03c0d5074cf3d2a70598`  
Config: `configs/m8a_foundation_models.json` (SHA-256 `e50a33654eaffb5632b1069a7d0ba1372e781f38f0ed5f46fb850b21e3d5b57b`)  
Scope: M8A only. M1–M7 evidence, K01/K02 artifacts, K03 artifacts, raw 19 CSVs and frozen M3 fingerprints were preserved. Confirmation partition (172 patients) was never accessed. No patient-level predictions, checkpoints or identifiers are committed.

## 1. Owner-reported competitive context (supplementary external evidence only)

- K01 public score `0.66`; K02 public score `0.66`; **K03 public score `0.70`, leaderboard position `2068`**; previously reported best public score `0.72`.
- These scores were recorded exactly as Owner-reported external evidence, were **not** used for hyperparameter optimization, candidate selection, feature choice or normalization fitting, and are not decomposed into trial/registry claims. K03 becomes the reference deployment champion for subsequent comparisons subject to final confirmation and private-leaderboard uncertainty; K03 artifacts were preserved unchanged.

## 2. Compliance and provenance gate

Detailed machine-readable evidence: `reports/m8a_model_provenance_registry.json`, `reports/m8a_dependency_compatibility.json`.

| Candidate | Official source revision | Checkpoint (verified SHA-256) | Source / weight license | Eligibility outcome | Local decision |
|---|---|---|---|---|---|
| **SurvivalPFN** | GitHub `cbf857878f4bed0116d6a724282fdcad52662ffd` (`rgklab/SurvivalPFN`), paper arXiv:2605.15488 | `survivalpfn_v0.1.pt`, 75,435,990 bytes, SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb` (matches prompt-reported hash; HF repo revision `a4ccf9950c73723ca20296f624e649f344e2165a`) | Apache-2.0 code; Apache-2.0 checkpoint | `ELIGIBLE_PERMISSIVE_OPEN_SOURCE` | Executed CPU locally |
| **SurvPFN** | GitHub `4f26fe31efd811f546a6a3a12acd28293828ca7e` (`genepi-freiburg/SurvPFN`), paper arXiv:2606.04564 | `survpfn_nr.pt`, 17,964,427 bytes, SHA-256 `103e6d59a845b056d9cb6620388e8fcd0e11216c6bae322d09e38c7d2ee4de2d` (HF repo `samuelboehm/SurvPFN`, revision `6225cc4c8ccbc3c4c0114d29beb45e7ff88230f9`) | MIT code; MIT checkpoint | `ELIGIBLE_PERMISSIVE_OPEN_SOURCE` | Executed CPU locally (official model/artifact/forward code) |
| **TabICLv2** | GitHub `cc0f8e375deb7f0de8452857fb9f7edfd15ab6c0` (`soda-inria/tabicl`), paper arXiv:2602.11139 | `tabicl-regressor-v2-20260212.ckpt`, 114,324,594 bytes, SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` (HF repo `jingang/TabICL`, revision `4dcd344ece2c00be9e831fdd35bed57b5ad83e19`) | BSD-3-Clause code; BSD-3-Clause checkpoint | `ELIGIBLE_PERMISSIVE_OPEN_SOURCE` | Executed CPU locally on compact representation; transfer variant Stage B only due CPU cost |
| **TabPFN v2** | Checked `PriorLabs/TabPFN` commit `9f2298842e30637dd90d0eb4b4c3c18e6bc73c6d`; HF `Prior-Labs/TabPFN-v2-reg` / `-clf` revisions `02a44705...` / `275f19d2...` | Not downloaded/loaded; LFS metadata recorded in registry (e.g., v2-default regressor `2ab5a07d...`, classifier `de01a095...`) | Source Apache-2.0; **weights Prior Labs License 1.1** (Apache-2.0 derivative with additional attribution/naming obligations; HF tag `license: other`). Current package default v3.5 weights are non-commercial. | **`BLOCKED_PENDING_APPROVAL`** | Did not download or execute |
| **Local neural comparators** | Original local code (`COMP_NEURAL_COX_COMPACT`, `COMP_DISCRETE_TIME_NN_COMPACT`) | No external pretrained weights | Project research code + PyTorch runtime | `ELIGIBLE_LOCAL_ORIGINAL_CODE` | Executed CPU locally |
| **Survival trees / RSF** | scikit-survival dependency | — | — | `BLOCKED_LOCAL_TOOLCHAIN` | Could not install `scikit-survival==0.27.0` (`ecos` source build requires Python C headers unavailable in isolated env) |

Compliance notes:
- Public availability and licenses were checked separately for source code and model weights. Permissive licenses (Apache-2.0, MIT, BSD-3-Clause) were judged compatible with sponsor internal business use and competition reproducibility/licensing requirements; attribution/license notices are documented in the registry.
- SurvivalPFN and SurvPFN documents report synthetic survival-prior training; TabICL documents synthetic tabular-prior open-source pretraining. No external patient-level datasets, competition data or hidden-test records were used for pretraining per official documentation. No patient data were transmitted to any external service; inference used only local verified checkpoints with `HF_HUB_OFFLINE=1` and no network.
- **TabPFN v2 escalation:** because the v2 weight license is the custom Prior Labs License 1.1 (additional naming/attribution paragraph) and no specific pinned v2 checkpoint hash/revision was explicitly approved, while the current default is non-commercial TabPFN-3.5 (prohibited), TabPFN v2 is marked `BLOCKED_PENDING_APPROVAL`. Architect/Owner must explicitly approve a pinned filename/revision/SHA-256 and confirm license compatibility before any download/execution.
- No model weights, upstream source caches, downloaded files or credentials are committed.

## 3. Isolated research environment and feasibility

- Accepted main `.venv` was **not modified** and remains Python 3.13.7 with `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `xgboost-cpu==3.5.0`, `lifelines==0.30.3`, `pytest==9.2.0`.
- Separate isolated venv: `experiments/local/m8a/venv` (ignored), Python 3.13.7, `torch==2.16.0+cpu`, `numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.8.0`, `huggingface-hub==2.8.0`, `h5py==3.16.0`, `requests==2.34.2`, `tabicl==2.2.1` (local clone), `survivalpfn==0.1.0` (local clone), `tfmplayground==0.0.1` (pinned git `4afd33e1c60928c8425ac979b9e1fd092ad0f216`), `pfns==0.3.0`, `lifelines==0.30.3`, plus pure-Python deps. Checkpoint source revisions: SurvivalPFN `cbf8578...`, SurvPFN `4f26fe31...`, TabICL `cc0f8e3...`.
- `scikit-survival==0.27.0` failed installation (`ecos==2.0.14` source build missing `Python.h`); no system package changes were made. SurvivalPFN checkpoint load uses `weights_only=True` with sanitized config; SurvPFN uses official `weights_only=True` artifact loader and model class via direct module load (avoiding sksurv); TabICL uses `model_path=<verified local file>`, `allow_auto_download=False`, pinned checkpoint filename and default `kv_cache=False`. No runtime downloads at inference; worker environment sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=""`, threads=4.
- Measured import/load timings on local CPU (isolated venv, feasibility report): `torch` import 0.98 s; `survivalpfn` import 0.95 s; `tabicl` import 0.01 s; SurvivalPFN checkpoint load 0.15 s; SurvPFN artifact load 0.009 s; TabICL checkpoint load + tiny fit 0.41 s.
- GPU unavailable locally (`nvidia-smi` absent; torch CUDA false); CPU-only execution. M8B GPU plan is in `reports/m8a_gpu_execution_plan.md`.

### Stage A synthetic feasibility smoke (actual execution)

Evidence: `reports/m8a_feasibility_results.json`, `artifacts/m8a/<fingerprint>/stage_a_smoke.json` (ignored). Seven synthetic jobs across SurvivalPFN compact 39 / transfer 150 with upstream SVD, SurvPFN clin8/PCA8, TabICL compact regression, neural Cox and discrete-time NN: **all PASS**; finite predictions; batch-subset, row-order reversal and repeated inference checks passed. Predeclared continuous-risk tolerance `1e-3` native risk units (row-order and repeated-call diffs were `0.0`; CPU batch-length drift was ≤8.5e-4 absolute / ≤1.2e-6 relative for SurvivalPFN, ≤4.8e-7 for SurvPFN, `0.0` for TabICL and neural comparators). This drift reflects batched transformer kernel reduction order; source inspection confirms context-only attention (inductive; query rows do not attend to each other).

Candidate-specific findings:
- **SurvivalPFN:** native event-time histogram distribution API (`predict_event_distribution`, median, RMST via survival function integration, survival at horizons); time transform lognormal; model config `max_num_features=100`, effective max feature size 99 before upstream training-context SVD; native NaN masked normalization/nan_to_num; no categorical branch (M5 fold-local numeric encoding used); 20 layers, ~72 MiB weights; fold context 774–782 rows + 200 query rows; CPU inference ~0.37 s/fold, peak RSS ~542 MiB.
- **SurvPFN:** documented feature range 2–10 strictly enforced; 8-column subspaces only; `survpfn_nr.pt` official censoring-aware model; 1000 buckets in normalized log1p target space [-1.9623, 3.3752]; missing values not natively masked in FeatureEncoder (fold-local preprocessing required); categorical branch available via `cat_mask` but M8A numeric representations; 6 layers/192 embedding; ~0.05 s fit/load + ~1.4 s inference/fold, peak RSS ~803 MiB; official risk = negative predicted mean log1p event time.
- **TabICLv2:** official regression API, native NaN/categorical preprocessing documented; pretrained 2–100 feature columns / 300–48K context rows; local compact 39-feature fold uses 8 estimators (`kv_cache=false`) with ~0.7 s fit + ~12.6 s inference per fold (convincing 200 query rows; CPU context encoding dominates), peak RSS ~1.6 GiB; transfer 150-feature fold measured ~38 s inference (peak ~1.8 GiB), hence predeclared transfer variant Stage B only pending M8B GPU. Query rows are conditionally independent of other query rows; Stage A invariance exact `0.0`; for CPU Stage D, stress queries across scenarios are concatenated in one predict call (clean prediction remains separate single-case exact; no context/target/weight change).
- **TabPFN v2:** not executed; blocked pending approval.

## 4. Adaptation and feature methodology

- **Frozen validation:** exact M3 protocol: 974 development patients, 3 repeat seeds × 5 outer folds = 15 folds, frozen inner partitions; confirmation 172 never used. Stage B uses the five outer folds of repeat 2027 and compares **only against K03 recomputed on the same five folds**. Stage C uses all 15 folds; fixed predeclared configs; no outcome-dependent tuning, early stopping on validation, transductive normalization or hidden-test adaptation.
- **Feature representations:** (1) accepted K02/K03 `compact_encoded` (`clinical_baseline + ecog`, 30 raw → ~39 encoded); (2) accepted `F_SHARED_TRANSFER_V2` (`transfer_encoded`, 146 raw → ~150–151 encoded); all imputation, encoding, scaling and filtering fit fresh on each outer-training partition only. (3) `clin8_raw`: 8 clinically motivated numeric columns (`age_group`, `stage_baseline`, `time_since_initial_diagnosis_days`, `metastatic_indicator`, `histologic_grade_ordinal`, `ecog_baseline`, `ecog_latest`, `ecog_change`) with training-only median imputation/standardization. (4) `pca8_compact` and `pca8_transfer`: training-only centered SVD/PCA 8 components with canonical sign convention; never fit on validation/test. No USUBJID, STUDYTYPE, PROGRESS/PROGRESSDAY used as features; masked clinical codes never mapped; no synthetic placeholder data used for fitting/distribution.
- **Survival time:** tau = `PROGRESSDAY - 99` (landmark-relative event/follow-up days); event indicator used directly. Observed tau range for all evaluated folds 1–2416 days.
- **SurvivalPFN risk conversions (predeclared):** `neg_median` (primary), `neg_rmst_365/730/1095` (negative trapezoidal integration of predicted survival over unit-day grid 0..H), `progression_prob_365/730/1095` (1 − S(H)); higher risk = worse outcome. Secondary conversions were not selected on validation.
- **SurvPFN risk:** official `predict` risk = negative predicted mean log1p event time from the official censoring-aware bucket distribution; primary and only conversion.
- **TabICL censoring-aware adaptation layer:** reusable training-only Kaplan-Meier jackknife pseudo-observations for RMST at horizons 365, 730, 1095 days:
  `pseudo_i = n * RMST_full(H) - (n-1) * RMST_without_i(H)`, where RMST uses marginal Kaplan-Meier survival integrated to H and leave-one-out within the training partition only. Predeclared support policy: at least 50 patients at risk at H and at least 20 observed events at or before H; all predeclared horizons were supported on all training folds (recorded per fold). Pseudo-observations were never clipped to [0,H]; censored patients before H contribute at-risk survival to censoring and are never labeled confirmed non-progressors. Risk = negative predicted pseudo-RMST. Primary predeclared horizon 730 days; 365/1095 and transfer representation explored in Stage B only.
  **Limitations:** Kaplan-Meier pseudo-observations assume non-informative censoring and estimate marginal RMST; they are not causal patient-level effects, can fall outside [0,H], and may mix covariate and censoring-distribution effects. No uncorrected complete-case classification or censoring-blind time regression was used as a candidate.
- **Comparators:** original local PyTorch `COMP_NEURAL_COX_COMPACT` (16-unit ReLU MLP, Breslow partial likelihood with tied-event handling, 200 Adam epochs, weight decay 0.01) and `COMP_DISCRETE_TIME_NN_COMPACT` (interval hazards over predeclared bins with explicit censoring-aware likelihood: event log h_k + Σ_{j<k} log(1−h_j), right-censored Σ_{j≤k} log(1−h_j); risk = negative predicted RMST to 1095 days). Extra Survival Trees/Random Survival Forest blocked by scikit-survival toolchain as above.

## 5. Actual development-validation results

Evidence: `reports/m8a_cv_results.json`, `reports/m8a_complementarity.json`, `reports/m8a_robustness_results.json`.

### Stage B — exploratory five-fold screening (repeat 2027, folds 0–4)

K03 reference on the same 5 folds: **0.656512461210** (not the 15-fold aggregate). Candidate primary results:

| Candidate | Primary risk conversion | 5-fold primary | Paired delta vs K03 same folds |
|---|---|---:|---:|
| TABICL_V2_PSEUDO_RMST1095_COMPACT | neg pseudo-RMST (H=1095) | 0.644358 | -0.012154 |
| TABICL_V2_PSEUDO_RMST730_COMPACT | neg pseudo-RMST (H=730) | 0.643512 | -0.013000 |
| TABICL_V2_PSEUDO_RMST730_TRANSFER | neg pseudo-RMST (H=730) | 0.643295 | -0.013218 |
| TABICL_V2_PSEUDO_RMST365_COMPACT | neg pseudo-RMST (H=365) | 0.637522 | -0.018990 |
| COMP_DISCRETE_TIME_NN_COMPACT | neg RMST 1095 | 0.620186 | -0.036327 |
| SURVIVALPFN_V01_COMPACT | neg median | 0.610808 | -0.045704 |
| SURVPFN_NR_PCA8_COMPACT | official SurvPFN risk | 0.601435 | -0.055077 |
| SURVIVALPFN_V01_TRANSFER_SVD99 | neg median | 0.595942 | -0.060570 |
| SURVPFN_NR_CLIN8 | official SurvPFN risk | 0.589390 | -0.067122 |
| SURVPFN_NR_PCA8_TRANSFER | official SurvPFN risk | 0.585703 | -0.070810 |
| COMP_NEURAL_COX_COMPACT | neural Cox log-risk | 0.570677 | -0.085835 |

SurvivalPFN conversion variants at Stage B were tightly consistent (compact `0.6104–0.6115`; transfer `0.5929–0.5961`); none outperformed K03 on these five folds. Stage B was exploratory screening only; no candidate selected on Stage B outcomes for Stage C (Stage C list was predeclared in config).

### Stage C — complete frozen 15-fold development validation

K03 15-fold primary = **0.6499275292421289**. All 8 predeclared Stage C candidates completed 15/15 folds; no failures; confirmation untouched. Paired bootstrap vs K03: B=2000, valid=2000, seed=3201, fixed OOF resampling, common patient weights; frequencies are not posterior probabilities.

| Candidate | Clean primary | Delta vs K03 | Paired bootstrap 95% CI | P(Δ>0) | Fold wins | Fold SD | Mean within-fold Spearman vs K03 |
|---|---:|---:|---|---:|---:|---:|---:|
| **TABICL_V2_PSEUDO_RMST730_COMPACT** | **0.642491** | **-0.007437** | **[-0.018892, +0.003909]** | 0.106 | 4/15 | 0.0189 | **0.868** |
| COMP_DISCRETE_TIME_NN_COMPACT | 0.618738 | -0.031189 | [-0.048567, -0.013286] | 0.0005 | 1/15 | 0.0208 | 0.723 |
| SURVIVALPFN_V01_COMPACT | 0.607937 | -0.041991 | [-0.058509, -0.025541] | 0.0 | 0/15 | 0.0275 | 0.772 |
| SURVPFN_NR_PCA8_COMPACT | 0.600203 | -0.049724 | [-0.070109, -0.028410] | 0.0 | 0/15 | 0.0146 | 0.664 |
| SURVPFN_NR_CLIN8 | 0.591015 | -0.058913 | [-0.081409, -0.036396] | 0.0 | 0/15 | 0.0208 | 0.662 |
| SURVIVALPFN_V01_TRANSFER_SVD99 | 0.590102 | -0.059826 | [-0.078551, -0.041670] | 0.0 | 0/15 | 0.0230 | 0.634 |
| SURVPFN_NR_PCA8_TRANSFER | 0.582855 | -0.067073 | [-0.092427, -0.041958] | 0.0 | 0/15 | 0.0151 | **0.534** |
| COMP_NEURAL_COX_COMPACT | 0.557469 | -0.092458 | [-0.117305, -0.068547] | 0.0 | 0/15 | 0.0322 | 0.399 |

- **No candidate improved local registry CV over K03.** TabICLv2 pseudo-RMST730 compact is the only candidate whose paired bootstrap CI crosses zero (`-0.007437`, CI `[-0.018892,+0.003909]`, P=0.106, 4/15 fold wins) and has the highest C-index; it is a promising exploratory/M8B research candidate, not a demonstrated improvement.
- SurvivalPFN conversions: compact primary `neg_median` 0.607937; exploratory variants range `0.607568–0.609117`. Transfer SVD99 primary 0.590102; variants `0.584946–0.590102`. All most below K03; conversion variation is small.
- Complementarity (within-fold Spearman only, no pooled OOF C-index): TabICL 0.868 with K03 (component A 0.870, B 0.875, C 0.650); SurvivalPFN compact 0.772; COMP_DISCRETE_TIME_NN 0.723; SurvPFN PCA8 compact 0.664; SurvPFN PCA8 transfer lowest 0.534 (rank disagreement 0.466) but significantly lower standalone performance; neural Cox 0.399. A lower-correlation but substantially weaker candidate is retained only as an exploratory diversity probe, not a promoted/champion candidate.

### Stage D — all 13 frozen M7/K03 robustness scenarios (5 shortlisted candidates)

All 15 folds × 13 scenarios completed with clean-fitted feature/preprocessing/context/model pipelines reused unchanged, outcomes unchanged, no stressed preprocessing refit; all PASS (`reports/m8a_robustness_results.json`). Registry proxies only; not trial performance.

| Candidate | Clean primary | Mean stressed | Worst stressed scenario | Worst stressed primary | Worst Δ stress−clean |
|---|---:|---:|---|---:|---:|
| **TABICL_V2_PSEUDO_RMST730_COMPACT** | 0.642491 | 0.640991 | K01_S_ECOG_DROPOUT | **0.638155** | **-0.004335** |
| SURVIVALPFN_V01_COMPACT | 0.607937 | 0.607533 | K01_S_ECOG_BASELINE_ONLY | 0.601072 | -0.006865 |
| SURVPFN_NR_PCA8_COMPACT | 0.600203 | 0.597081 | S02_75pct | 0.591185 | -0.009018 |
| SURVPFN_NR_PCA8_TRANSFER | 0.582855 | 0.581494 | S05e_prior_history_absent | 0.560068 | -0.022787 |
| COMP_DISCRETE_TIME_NN_COMPACT | 0.618738 | 0.620464 | S02_75pct | 0.618330 | -0.000408 |

- S01/S04 (and S03/S05a-c/S05e for compact representations) are exact clean invariants as expected from feature provenance; TabICL compact worst stress `K01_S_ECOG_DROPOUT` and `S05d_longitudinal_absent` coincide at -0.004335; mean stressed 0.640991. All five remain below K03 clean primary 0.649927529242; no candidate robustness promotion.
- TabICL stress-query batching in Stage D (concatenating nonclean stress cases into one predict call; clean separately single-case exact) was used only to amortize CPU context encoding; query rows are conditionally independent, clean predictions reproduce Stage C exactly within tolerance, and no context/target/weight changed.

## 6. Recommended research shortlist (no promotion)

Evidence: `reports/m8a_recommended_shortlist.json`.

1. **Tier 1 primary exploratory foundation candidate:** `TABICL_V2_PSEUDO_RMST730_COMPACT` — closest to K03 (0.642491, Δ -0.007437, CI crossing zero), best robustness mean stressed 0.640991, moderate correlation 0.868; recommended for M8B GPU research and possible M9 ensemble exploration, not deployment replacement.
2. **Tier 2 native survival foundation models:** `SURVIVALPFN_V01_COMPACT` (native event-time distribution; 0.607937; best SurvivalPFN; robust worst Δ -0.006865) and `SURVPFN_NR_PCA8_COMPACT` (censoring-aware native checkpoint; 0.600203; lowest fold SD 0.014594; robust worst Δ -0.009018). `SURVPFN_NR_PCA8_TRANSFER` retained as a low-correlation (0.534) diversity probe only, with negative standalone and prior-history stress behavior.
3. **Local comparator:** `COMP_DISCRETE_TIME_NN_COMPACT` (0.618738; best local neural comparator; stability under stress) — reference baseline, not replacement.
4. **Blocked:** TabPFN v2 pending explicit Owner/Architect license/checkpoint approval; Survival Trees/RSF blocked by missing Python C headers/ecos build; both documented with no unstable workaround attempted.

## 7. Limitations and safety

- Local evidence is **registry development data only**; trial outcomes are unavailable, so no trial-domain or official combined C-index is estimated. Stress scenarios are registry proxies.
- All foundation models were evaluated in their official zero-shot in-context mode with no fine-tuning/tuning of checkpoint parameters; synthetic Stage A smoke was feasibility-only and excluded from selection/distribution claims.
- K03 remains reference deployment champion; M8A did not demonstrate statistically secure improvement (best CI crosses zero) and no automatic promotion occurred. No M8B/M9 work was started. No Kaggle notebook was generated/executed and no submission was made.
- No patient identifiers in committed M8A reports; patient-level artifacts/OOF/checkpoints/upstream weights/caches remain ignored under `experiments/local/m8a` and `artifacts/m8a/`; raw 19 CSVs, M1–M7/K01/K02/K03 evidence and M3 fingerprints preserved.

## 8. Reproduction commands and report paths

```bash
.venv/bin/python scripts/run_m8a_campaign.py --stage a --refresh
.venv/bin/python scripts/run_m8a_campaign.py --stage b
.venv/bin/python scripts/run_m8a_campaign.py --stage c
.venv/bin/python scripts/run_m8a_campaign.py --stage d \
  --candidate-ids TABICL_V2_PSEUDO_RMST730_COMPACT,SURVIVALPFN_V01_COMPACT,SURVPFN_NR_PCA8_COMPACT,SURVPFN_NR_PCA8_TRANSFER,COMP_DISCRETE_TIME_NN_COMPACT
.venv/bin/python -m pytest -q
```

**Final regression suite:** `185 passed, 0 failed, 0 skipped` (`pytest -q`, 88.32 s; GNU wall 88.77 s; max RSS 245,552 KiB), including 12 new M8A support/evidence tests (pseudo-observation oracle/no-clipping/support policy, training-only preprocessing/PCA, isolated-env Stage A smoke cache, config/provenance/dependency/CV/robustness/complementarity/shortlist integrity and no-patient-ID preservation).

Deliverables: `configs/m8a_foundation_models.json`; `reports/m8a_model_provenance_registry.json`; `reports/m8a_dependency_compatibility.json`; `reports/m8a_feasibility_results.json`; `reports/m8a_cv_results.json`; `reports/m8a_robustness_results.json`; `reports/m8a_complementarity.json`; `reports/m8a_recommended_shortlist.json`; `reports/M8A_foundation_model_research.md`; `reports/m8a_gpu_execution_plan.md`; implementation `src/novartis_pfs/m8a/{config,pseudo,featurization,foundation_worker,runner,provenance}.py`; script `scripts/run_m8a_campaign.py`; tests `tests/test_m8a_support.py`, `tests/test_m8a_evidence.py`.

**Stop: await Architect review and Owner authorization before any M8B/M9 work.**
