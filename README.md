# Novartis — Breast Cancer Progression Prediction

Local-first, **GPU-enabled for authorized Kaggle execution** research repository for the Kaggle Day-99 landmark survival ranking task. Local CPU/memory limits apply to local execution only; configurable CPU/GPU backends are maintained for future advanced architectures, while the local repository remains the single source of truth. Competition notebooks are generated only for owner-approved leaderboard campaigns.

Read AGENTS.md first. See docs/COMPETITION.md, ARCHITECTURE.md, DATA_SCHEMA.md, VALIDATION.md, ROADMAP.md, SECURITY.md, DECISIONS.md, EXPERIMENTS.md and STATUS.md.

Existing dataset root: `data/`. The 19 CSV paths are tracked in the private repository and remain unchanged. Do not redistribute competition data.

## Verified local environment (M1–M3, 2026-12-22)

- Host: Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic x86_64; Intel Core i7-1165G7 (4 physical / 8 logical CPUs); 14 GiB visible RAM; 11 GiB swap; no NVIDIA GPU detected. CPU-first locally; GPU-enabled backend configurable for future authorized Kaggle execution.
- System Python: `/usr/bin/python3` 3.14.4 (no global pip/pandas); `/usr/bin/python3.13` 3.13.7 selected for the isolated project environment.
- Project environment: `.venv/` (Python 3.13.7) created with `uv 0.12.5`. No global Python configuration was changed.
- Direct pinned dependencies (`pyproject.toml`): `lifelines==0.30.3`, `numpy==2.5.5`, `pandas==2.3.3`, `xgboost-cpu==3.5.0`; test extra: `pytest==9.2.0`. Lifelines 0.30.3 required compatible pandas 2.3.3 (resolved with `scipy==1.18.1`); XGBoost uses the lightweight CPU-only build (no GPU/NCCL dependency); documented in ADR-013/ADR-016.
- Runtime limits (`src/novartis_pfs/config.py`): default 4 workers, 6 computation threads, 10 GiB process-tree target; overridable with `NOVARTIS_PFS_MAX_WORKERS`, `NOVARTIS_PFS_MAX_THREADS`, `NOVARTIS_PFS_MEMORY_LIMIT_GIB`.

## Setup (tested commands)

```bash
uv venv --python /usr/bin/python3.13 .venv
uv pip install --python .venv/bin/python -e ".[test]"
```

## Usage (tested commands)

```bash
.venv/bin/novartis-pfs --version
.venv/bin/python -m pytest -q
.venv/bin/novartis-pfs inventory \
  --data-root data \
  --output reports/m1_inventory.json \
  --manifest-output reports/m1_raw_data_manifest.json
.venv/bin/novartis-pfs audit-m2 --data-root data --reports-dir reports
.venv/bin/python scripts/run_m2_audit.py
.venv/bin/novartis-pfs m3-freeze \
  --data-root data \
  --reports-dir reports \
  --config configs/m3_validation.json \
  --m2-manifest reports/m2_feature_space_manifest.json
.venv/bin/python scripts/run_m3_freeze.py
.venv/bin/novartis-pfs m4-campaign \
  --data-root data \
  --reports-dir reports \
  --config configs/m4_baselines.json
.venv/bin/python scripts/run_m4_campaign.py
.venv/bin/novartis-pfs m5-campaign \
  --data-root data \
  --reports-dir reports \
  --config configs/m5_feature_engineering.json
.venv/bin/python scripts/run_m5_campaign.py
.venv/bin/novartis-pfs k01-infer \
  --data-root data --inference-root data --inference-split test \
  --config configs/k01_calibration.json \
  --validation-config configs/m3_validation.json \
  --output artifacts/k01/local_submission.csv
.venv/bin/python scripts/run_k01_verification.py
.venv/bin/python scripts/generate_k01_notebook.py
.venv/bin/python scripts/verify_k01_parity.py
.venv/bin/python scripts/run_k03_verification.py
.venv/bin/python scripts/generate_k03_notebook.py
.venv/bin/python scripts/verify_k03_parity.py
.venv/bin/novartis-pfs k03-infer \
  --data-root data --inference-root data --inference-split test \
  --config configs/k03_calibration.json \
  --validation-config configs/m3_validation.json \
  --output artifacts/k03/local_submission.csv
.venv/bin/python scripts/run_m8a_campaign.py --stage a --refresh
.venv/bin/python scripts/run_m8a_campaign.py --stage b
.venv/bin/python scripts/run_m8a_campaign.py --stage c
.venv/bin/python scripts/run_m8a_campaign.py --stage d \
  --candidate-ids TABICL_V2_PSEUDO_RMST730_COMPACT,SURVIVALPFN_V01_COMPACT,SURVPFN_NR_PCA8_COMPACT,SURVPFN_NR_PCA8_TRANSFER,COMP_DISCRETE_TIME_NN_COMPACT
```

`inventory` validates all 19 expected CSV files, exact string IDs (16-character lowercase hex format), schema/header presence, Day-99 feature-day bounds, train target validity/finiteness (`PROGRESS` valid 0/1; `PROGRESSDAY` finite >99), cross-split ID overlap, supplemental ID membership and the numeric submission schema fixture. It reports aggregate counts only, never patient IDs, and exits non-zero on errors. Duplicate candidate visit keys are reported as warnings and preserved (not deduplicated).

`audit-m2` reproduces the M2 data-intelligence evidence (all 293 non-target column audit, missingness semantics, longitudinal availability, duplicate-key investigation, prior-treatment history, survival audit and preliminary feature-space manifest), writing only aggregate/metadata reports and never patient IDs. The six local test rows are synthetic schema fixtures excluded from distribution estimates.

`m3-freeze` reproduces the M3 validation framework evidence: official lifelines metric verification and independent oracle checks, frozen 172/974 confirmation partition and repeated nested CV splits on development (seeds/fingerprints/balance only; patient-level membership kept local), refined feature spaces, and predeclared robustness scenarios S01–S06. It trains no model and evaluates no confirmation performance.

`m4-campaign` runs the checkpointed M4 nested survival baseline campaign on the frozen M3 development partition only: deterministic `F_CLINICAL_BASELINE` / `F_SHARED_CORE_V1` feature factory, fold-local preprocessing, B00 constant risk, B01/B02 Ridge Cox, B03 Elastic Net Cox and B04 XGBoost native Cox. Patient-level OOF predictions/checkpoints stay in ignored `artifacts/m4/`; committed evidence is aggregate only (`reports/M4_baseline_campaign.md`, comparison/CV/paired/robustness/feature/champion JSON/CSV). The reserved confirmation partition is not accessed.

`m5-campaign` runs the checkpointed M5 staged feature-engineering campaign on the same frozen development partition: modular M5 feature blocks/versioned spaces, `m4_compatible` / `clinical_value_focused` / `acquisition_aware` missingness policies, Stage A policy comparisons, Stage B block ablations, Stage C bounded combinations, Stage D limited XGBoost cross-check, paired patient-level bootstrap vs B01/B02, robustness and separate S03 input-ablation vs retrained-without-acquisition diagnostics, and S06 subgroup diagnostics. It reuses verified M4 B01/B02 checkpoints after checksum/fingerprint verification. Patient-level OOF/checkpoints stay in ignored `artifacts/m5/`; committed evidence is aggregate only (`reports/M5_feature_engineering.md`, manifests/comparisons/paired/robustness/recommendations JSON/CSV). The confirmation partition is not accessed and B01 remains incumbent pending Architect review.

`k01-infer` fits the locked B_ECOG production model on the frozen 974-patient development partition and generates a validated local inference submission (ignored output path). The generated Kaggle notebook `notebooks/k01_ecog_calibration.ipynb` follows the permanent K01.2 human-readable architecture: ordinary plain-Python cells in nine documented sections, with authoritative local source definitions exported verbatim in dependency order and inspectable provenance (no Base64/compressed payloads, embedded modules, runtime reconstruction, dynamic source execution, obfuscated code or runtime local-project imports). It preserves the K01.1 environment contract: internet prohibited, competition data root `/kaggle/input/competitions/novartis-breastcancer` (structure identical to local `data/`) as default with local path overrides preserved, the K01 Cox backend is the authoritative pure NumPy/SciPy Efron Ridge Cox solver (`src/novartis_pfs/modeling/cox_numpy.py`, no lifelines/autograd-gamma dependency); dependencies configured in Kaggle's "Install dependencies" section (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`), no runtime pip/wheelhouse logic, and required third-party libraries imported directly without a separate dependency diagnostics section or version checks/warnings. Three-way parity (local authoritative pipeline, archived K01.1 lifelines notebook, K01.2 readable notebook): local vs new exact 0.0; archived lifelines vs pure solver parameter max diff 4.8e-16, prediction max diff 3.9e-15, identical ranks. See `reports/K01_2_readable_notebook.md`, `reports/K01_calibration_readiness.md` and `reports/K01_offline_dependency_report.md`.

## Status and next step

M1 initialization, M2 data intelligence, M3 validation framework, M4 baseline campaign, M5 advanced feature engineering and K01 calibration readiness are complete and awaiting Architect review / Owner action.

**M7 domain generalization and robust survival learning** is complete locally and awaiting Architect review. It adds deterministic training-partition observation augmentation, editable robust Cox/AFT/XGBoost-Cox/pairwise-ranking comparisons, 13-scenario robustness evidence for all 17 complete candidates, outcome-independent pseudo-domain and transfer diagnostics, a limited equal-weight ensemble pilot, and `reports/M7_domain_generalization.md`. K01 remains the verified deployment champion; K02 public 0.66 and K01 public 0.66 are recorded as supplementary external evidence only. No Kaggle notebook/execution/submission was generated.

**K02 XGBoost AFT calibration** is prepared locally and READY_FOR_MANUAL_KAGGLE_EXECUTION pending Architect review and Owner manual action. Locked M6 `C1_AFT_XGB_ECOG` fixed configuration `aft_d2_eta0.05_n100` (frozen 974-patient development fit; negative risk scores valid) is documented in `reports/K02_calibration_readiness.md` and `reports/K02_offline_dependency_report.md`, with deterministic human-readable notebook `notebooks/k02_xgb_aft_ecog.ipynb`, local CLI `novartis-pfs k02-infer`, fixed CV/robustness/parity evidence, and exact local-notebook parity. No Kaggle execution or submission was performed by the Executor; K01 remains the verified deployment champion.

**K03 three-family survival ensemble calibration** is complete locally and READY_FOR_MANUAL_KAGGLE_EXECUTION pending Architect review and Owner manual action. Locked accepted M7 ensemble `ENS_K02_XGBCOX_RANK` (equal-weight average of training-reference-ECDF-normalized `REF_K02_AFT_ECOG_CLEAN`, `M7_XGBCOX_ECOG_CLEAN`, `M7_RANK_TRANSFER_CLEAN`) reproduced accepted M7 clean primary `0.649927529242`, worst stressed `0.642222758886` (`S05d_longitudinal_absent`), mean stressed `0.647185483631` and delta vs fixed K02 `+0.007061499988` on all 15 frozen folds and 13 robustness scenarios exactly; production fit uses only the frozen 974-patient development partition; deterministic plain-Python notebook `notebooks/k03_three_family_ensemble.ipynb` (9 sections, 41 code cells, explicit dependency availability/version diagnostics, no runtime install/internet), local CLI `novartis-pfs k03-infer`, provenance/parity PASS exact including synthetic 37-row, row-order and batch-composition checks. See `reports/K03_calibration_readiness.md`, `reports/K03_offline_dependency_report.md`, `reports/k03_fixed_config_cv.json`, `reports/k03_robustness_results.json`, `reports/k03_notebook_provenance.json` and `reports/k03_local_notebook_parity.json`. No Kaggle execution/submission was performed by the Executor; K01 remains the verified deployment champion.

**M8A foundation-model survival research and feasibility** is complete locally and awaiting Architect review. K03 remains the reference deployment champion (Owner-reported K03 public 0.70, rank 2068; K01/K02 0.66 each; supplementary external evidence only, never used for tuning). Permissive official SurvivalPFN (Apache-2.0), SurvPFN (MIT) and TabICLv2 (BSD-3-Clause) checkpoints were hash-verified and executed in a separate isolated CPU environment; TabPFN v2 is BLOCKED_PENDING_APPROVAL due to custom Prior Labs License 1.1 and non-commercial default weights; survival-tree comparators blocked by local scikit-survival toolchain. Actual 15-fold development results: no candidate beat K03 (0.649927529242); best TABICL_V2_PSEUDO_RMST730_COMPACT 0.642490582653 (delta -0.007436946589, bootstrap 95% CI [-0.018892,+0.003909]); survivalpfn compact 0.607937; survpfn PCA8 compact 0.600203; discrete-time NN 0.618738. All 13 robustness scenarios PASS for five shortlisted candidates. See `reports/M8A_foundation_model_research.md`, `reports/m8a_gpu_execution_plan.md`, and `reports/m8a_*.json`. No candidate promoted; no Kaggle notebook/execution/submission; M8B/M9 await Architect review and Owner authorization.

**M6 advanced survival modeling** added modular pairwise ranking, AFT, piecewise-exponential, spline and compact nonlinear survival candidates on the frozen 974-patient development partition. See `reports/M6_advanced_survival_modeling.md` for aggregate evidence, paired/bootstrap comparisons, robustness, S06 diagnostics, complementarity and recommendations; patient-level OOF remain under ignored `artifacts/m6/`. K01 provides the human-readable plain-Python notebook `notebooks/k01_ecog_calibration.ipynb`, local inference CLI `novartis-pfs k01-infer`, fixed-config/robustness/provenance/three-way-parity evidence, `reports/K01_2_readable_notebook.md` and `reports/K01_calibration_readiness.md`. No confirmation performance was accessed and no Kaggle notebook has been executed on Kaggle or submitted by the Executor. See `reports/M1_initialization.md`, `reports/M2_data_intelligence.md`, `reports/M3_validation_framework.md`, `reports/M4_baseline_campaign.md`, `reports/M5_feature_engineering.md`, `reports/K01_calibration_readiness.md` and `docs/STATUS.md`.

## Roles

Owner authorizes milestones and submits manually. Architect designs/reviews read-only; local OpenCode + DeepSeek developer implements and synchronizes evidence. All technical project documents are in English.

## M8B.1 — Advanced GPU foundation models and Kaggle research infrastructure

M8B.1 (starting accepted checkpoint `d4d9b300bf73448ab7defeb9762c6d48b1520081`) establishes the permanent distinction between **research notebooks** (`notebooks/research/`, GPU feasibility/training/fine-tuning/frozen CV/robustness/research export; never leaderboard output, never submitted) and **submission notebooks** (K01/K02/K03 deployment candidates only after Architect review and Owner approval). K03 remains the unchanged reference deployment champion (local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public 0.70, rank 2068, supplementary external evidence only).

- Locked config `configs/m8b_gpu_research.json`; initially 25 active predeclared configurations; M8B.1d excludes 3 Mitra zero-shot/ensemble configs leaving 22 active (14 GPU research: eligible Mitra fine-tuning, TabICLv2 exact M8A reference plus E16/E32/transfer/fine-tune/bagged/horizons, and native block-attention discrete-time survival network with optional pairwise ranking; 8 isolated local CPU CatBoost/RSF/ExtraTrees complements) plus 3 explicitly excluded configs and 5 disabled blocked configurations.
- Compliance/provenance: Mitra-v2 (Apache-2.0) and TabICLv2 (BSD-3-Clause) eligible with pinned checkpoint/config SHA-256; TabPFN 3.5/3.5-Fast (`TABPFN-3.5 Non-Commercial License v1.0`), TabPFN v2 fallback (Prior Labs License 1.1), TabFM (non-commercial weight license) and TabDPT (real-world pretraining provenance pending) remain blocked with explicit Owner approval requests and are never downloaded/imported/executed by default.
- Research notebooks: `notebooks/research/m8b_gpu_preflight.ipynb` (Stage A), dedicated `m8b_gpu_foundation_screening.ipynb` (Stage B only), dedicated `m8b_gpu_stage_c_validation.ipynb` (Stage C, explicit authorization), and dedicated `m8b_gpu_stage_d_robustness.ipynb` (Stage D, explicit authorization) are deterministic plain-Python source exports from authoritative local modules, all <=900,000 serialized UTF-8 bytes. Static config/validation/manifest metadata loads from the attached private dataset `/kaggle/input/datasets/procton/m8b-research-inputs` (`M8B_RESEARCH_INPUT_ROOT` override) with exact sizes and pinned SHA-256 verification before use. They contain no encoded/compressed payloads, runtime reconstruction, runtime package installation, hosted inference, automatic model download, internet access, hidden test access or leaderboard output file. They read training inputs only, reconstruct frozen M3 splits dynamically, require CUDA GPU by default and verify pinned dependencies and checkpoint SHA-256 at runtime.
- Candidate protocol: accepted training-only Kaplan-Meier jackknife RMST pseudo-observations (horizons 365/730/1095, primary 730, no clipping, support floors 50/20); IPCW RMST investigated/documented but not adopted; native/CPU models use observed event indicators and landmark-relative times. Stage B is five-fold repeat-2027 exploratory screening; Stage C is 15-fold validation reusing valid checkpoints; Stage D evaluates all 13 frozen scenarios for complete shortlisted candidates, S06 subgroups, complementarity and cross-fitted training-reference tooling; checkpoints are resumable and tamper-validated; conservative wall budget stays below the 9-hour limit.
- Result import/export: public bundle schema `m8b-research-result-bundle-v1` contains config/code/checkpoint/split fingerprints, per-fold/aggregate metrics, runtime/GPU memory and failure/resume status only (no patient-level OOF/raw data/credentials). Checksum-verified local import command:
  `novartis-pfs m8b-import-results --bundle /path/to/m8b_research_results_stage_b_screen.json --checksum /path/to/m8b_research_results_stage_b_screen.json.sha256 --destination artifacts/m8b/imported --config configs/m8b_gpu_research.json`
  Private OOF/checkpoints remain private/ignored and never committed.
- Deliverables: `configs/m8b_gpu_research.json`; `reports/M8B_1_gpu_research_readiness.md`; `reports/m8b_model_provenance_registry.json`; `reports/m8b_gpu_dependency_manifest.json`; `reports/m8b_kaggle_input_manifest.json`; `reports/m8b_gpu_campaign_plan.md`; `reports/m8b_locked_m3_validation_reference.json`; notebook provenance reports; `reports/m8b_cpu_adapter_smoke.json`; code `src/novartis_pfs/m8b/`; scripts `scripts/build_m8b_reports.py`, `scripts/run_m8b_cpu_smoke.py`; tests `tests/test_m8b_*.py`; CLI `novartis-pfs m8b-import-results`. Local verification is CPU-only with synthetic fake-backend adapter contracts, native math, result bundle tamper/import, frozen split reconstruction, resume/budget/tamper, stress/S06 tests and isolated CPU smoke. **No Kaggle GPU execution, no notebook submission and no claim of GPU validation were made by the Executor; K03 remains reference champion; Owner manual execution instructions are in the readiness report.**

## M8B.1a — GPU research scientific integrity and execution efficiency

Corrections after Architect review of `c17f86d` (preserving the M8B.1 research architecture, K03 immutable reference champion, frozen M3 validation, K01–K03/M1–M8A evidence and all model-license/blocked-model rules):

- **Strict partition-local pseudo targets:** outer-training KM jackknife RMST targets use complete outer-training outcomes only; inner-training targets use inner-training outcomes only; inner-validation targets use the independent add-one estimator `pseudo_i=(n_train+1)*RMST(training+patient_i;H)-n_train*RMST(training;H)` from the frozen inner-training reference; same isolation in cross-fitted references and bagged fine-tuning; adversarial tests prove validation outcomes cannot alter inner-training or other-validation targets; no clipping; existing support policy preserved.
- **Fit-once/predict-many adapters:** TabICLv2 explicit initialize → fit once → predict all query cases → release; Mitra-v2 upstream public API lacks persistent fitted state, so one official upstream call per component concatenates all query cases (same fitted state for clean/stress/order/subset cases), splits predictions by case, then releases. No simulated reuse; mock fit-count tests verify fit counts independent of query-case counts.
- **Stage D integrity:** deterministic clean-pipeline refit once per component per fold verified against Stage C clean checkpoints (max abs ≤ `1e-3`, rank Spearman ≥ `0.999`); clean and all 13 stress queries use that same fitted state; failure marks candidate failed/incomplete; checkpoint reuse vs deterministic refitting explicitly reported.
- **GPU telemetry:** Mitra upstream subprocess device-global polling via `torch.cuda.mem_get_info` with limitations; parent torch peak stats never presented as worker memory; in-process TabICL/native report CUDA peak allocated/reserved and measured loading/fit/inference/release timing; Stage A preflight derives measured-anchored campaign resource estimates.
- **Environment/gates:** exact default data root `/kaggle/input/competitions/novartis-breastcancer` (`M8B_DATA_ROOT` override; no legacy alias); Stage B requires a successful applicable Stage A preflight bundle; Stage C/D require explicit Architect/Owner authorization (`M8B_STAGE_C_AUTHORIZED=1` / `M8B_STAGE_D_AUTHORIZED=1` + non-empty `M8B_AUTHORIZATION_REFERENCE`) after Stage B review; resumable private checkpoints/bundles and blocked-model restrictions preserved.
- **Deliverables/evidence:** `reports/M8B_1a_scientific_integrity.md`, updated `reports/M8B_1_gpu_research_readiness.md`, `reports/m8b_gpu_campaign_plan.md`, provenance/dependency/input manifests and notebook provenance, regenerated deterministic `notebooks/research/m8b_gpu_preflight.ipynb` and `m8b_gpu_foundation_screening.ipynb`, added/updated tests. No Kaggle execution/submission; no M9 advance.

## M8B.1b — Kaggle Native Runtime Alignment

Aligns the M8B research notebooks with the Kaggle native Python 3.13 GPU environment (NVIDIA Tesla T4 compatible; BF16/FlashAttention not required) after the first Kaggle execution showed that replacing preinstalled scientific packages caused post-kernel-restart NumPy mismatch (fresh subprocess worked, kernel restart expected 2.5.5 / found 2.1.3).

- **Separate versioned native profile:** `m8b-kaggle-native-python313-torch211-cu130-v1`. Native packages are verified in place and must not be replaced: `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`. Existing local `.venv` (Python 3.13.7; numpy 2.5.5; pandas 2.3.3; scipy 1.18.1; lifelines 0.30.3) and isolated CPU env are preserved unchanged.
- **Exact additional Kaggle Install dependencies:** `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`. Do not add native package pins.
- **Strict verification:** distribution metadata and imported module `__version__` checked separately; explicit torch base `2.11.0` + local CUDA suffix `+cu130` and `torch.version.cuda==13.0`; actual CUDA tensor operation; fresh-process import diagnostics in Stage A preflight and required by Stage B gate; no runtime install/download/internet/test/submission.
- **Compatibility evidence:** PyPI metadata constraints and Python 3.13 x86_64 wheel availability verified; `uv pip compile` resolved 151 packages with zero conflicts; key transitives recorded in dependency manifest/report.
- **Invalidation and deliverables:** config SHA-256 plus checkpoint runtime profile fields invalidate incompatible M8B.1/M8B.1a checkpoints and preflight bundles; regenerated notebooks/provenance/manifests/readiness/plan and new `reports/M8B_1b_kaggle_native_runtime_alignment.md`; preserved M8B.1a integrity report unchanged. Local verification: full regression suite 205 passed, 0 failed, 0 skipped in 125.24 s (GNU wall 125.64 s; max RSS 265,664 KiB). No Kaggle execution or submission; K03 remains immutable reference champion.

## M8B.1c — Automatic Approved-Model Asset Resolution

Integrates automatic approved-model discovery into both research notebooks while preserving M8B.1a scientific integrity corrections, M8B.1b native runtime alignment and all accepted scientific configuration/gates.

- **Default source mount:** `/kaggle/input/datasets/procton/m8b-approved-models` (private Owner dataset), with explicit source override `M8B_MODEL_SOURCE_ROOT`.
- **Canonical workspace:** `/kaggle/working/m8b-approved-models` (local override `M8B_MODEL_WORKSPACE_ROOT`), automatically populated with verified symbolic links `mitra-v2/model.safetensors`, `mitra-v2/config.json`, `tabicl-v2/tabicl-regressor-v2-20260212.ckpt`; notebooks set `os.environ["M8B_MODEL_ROOT"]` and `MODEL_ROOT = Path(os.environ["M8B_MODEL_ROOT"])` before model initialization.
- **Manifest-driven verification:** recursively finds files from locked `asset_pins` names/sizes/SHA-256 (flattened or nested layouts); rejects missing, wrong-size, wrong-hash, ambiguous and conflicting files/symlinks; reuses verified symlinks idempotently; never writes source directory, never downloads models, never discovers/loads blocked families, and never disables checkpoint verification.
- **Evidence/deliverables:** `reports/M8B_1c_model_asset_resolution.md`; updated asset input/provenance/dependency manifests, notebook provenance, readiness/campaign plan, docs, and deterministic regenerated notebooks. Local regression: 212 passed, 0 failed, 0 skipped in 125.87 s (GNU wall 126.26 s; max RSS 263,540 KiB). No Kaggle execution/submission; K03 remains immutable reference champion.

## M8B.1d — Accelerated GPU Research

Accelerates real-development-data GPU screening while preserving M8B.1a scientific integrity, M8B.1b native runtime alignment, M8B.1c automatic asset resolution, K03 reference champion and blocked/authorization gates.

- **GPU-only preflight:** independent CPU foundation-model training removed; `cpu_gpu_training_parity.status = NOT_EVALUATED_GPU_ONLY` is recorded in every candidate/suite result; CUDA/runtime verification, finite predictions, risk direction, same-device reproducibility and query invariance remain mandatory.
- **Native survival:** standardized `fit_predict_lifecycle` metadata; same-fitted-state CPU/GPU inference parity via exact trained-state clone with identical learned parameters; independent cross-device training sensitivity reported separately as `NOT_EVALUATED_GPU_ONLY`; historical failure evidence preserved without fabricated metrics.
- **Mitra zero-shot investigation:** upstream mitra-finetune 0.3.0 non-stock ViewSpec hooks overwrite `max_epochs` with 50 and default bagging produces eight child fits, overriding `fine_tune=False`; true zero-shot inference is not established. Two zero-shot configs and the zero-shot-containing ensemble are excluded into `excluded_candidate_configurations` (execution disabled, never block unrelated candidates); active configs are 22 (14 GPU, 8 local CPU), Stage B 14, Stage C 8, Stage D 7.
- **Resumable candidate-level eligibility and reuse:** immediate per-candidate JSON evidence persistence, resume of valid PASS evidence, exact execution-signature reuse, compatible ensemble component evidence reuse without retraining components solely for aggregation, and partial candidate-level PASS. Stage B admits only candidate-level PASS eligibility with explicit `NOT_EVALUATED_GPU_ONLY` parity; unverified/failed/blocked candidates are skipped and never executed; explicitly requested ineligible IDs fail loudly.
- **Accelerated screening:** candidate priority is TabICLv2, eligible Mitra fine-tuning and native survival; each eligible candidate executes frozen fold `(2027,0)` first, persists result/resources and incremental progress, records `first_fold_runtime_feasibility`, then continues folds `(2027,1-4)` with resumable budget stop. Frozen splits/outcome isolation and Stage C/D authorization gates unchanged.
- **Deliverables:** regenerated `notebooks/research/m8b_gpu_preflight.ipynb` and `m8b_gpu_foundation_screening.ipynb`, updated manifests/readiness/campaign plan/docs/tests, and `reports/M8B_1d_accelerated_gpu_research.md` with exact Owner execution instructions, eligibility rules, regression results and limitations. M8B.1a/1b/1c reports preserved unchanged; no Kaggle execution/submission or M9 advance.

## M8B.1d.1 — Final GPU Runtime Hotfix

Corrects the two remaining pre-execution runtime issues from M8B.1d (`b33f795`) without changing active configurations/exclusions or research scope.

- **GPU memory telemetry:** fixed `torch.cuda.mem_get_info()` unpack order to `(free, total)` in `_SubprocessDeviceMemoryMonitor` initialization/polling and `collect_gpu_environment`; added physical consistency validation (positive total, `0 <= free <= total`, used in `[0,total]`, stable total, peak/baseline/delta relation). Invalid samples raise/are discarded and produce `NOT_MEASURED_INVALID_DEVICE_MEMORY_SAMPLES`, rejected by preflight, result validation and Stage B gate. Zero device-global delta is explicitly not proof of actual model CUDA execution.
- **TabICLv2 2.2.1 API compatibility:** actual pinned PyPI `tabicl==2.2.1` signatures inspected and bound at runtime. `memory_budget_mb` (unsupported direct ctor arg in PyPI 2.2.1) is explicitly translated to supported `inference_config` `safety_factor` fields for `COL_CONFIG`/`ROW_CONFIG`/`ICL_CONFIG` with transparent metadata; fine-tune inner controls (`batch_size`, `kv_cache`, `use_amp`, translated `inference_config`) route via `extra_regressor_kwargs`; required unsupported controls raise actionable errors. NumPy inputs and `output_type="mean"` match actual fit/predict signatures. Actual extracted PyPI wheel validated locally for zero-shot/fine-tune constructor+fit+predict.
- **Verification:** full regression suite **219 passed, 0 failed, 0 skipped** in 129.62 s (GNU wall 130.03 s; max RSS 266,624 KiB; CPU-only); regenerated notebooks/provenance deterministic; preserved M8B.1a/1b/1c reports unchanged. No Kaggle execution/submission or M9 advance.

## M8B.1d.2 — Kaggle Kernel Source Size Hotfix

Resolves Kaggle's <1 MB kernel-source rejection (`m8b_gpu_foundation_screening.ipynb` was 1,501,552 bytes) without changing scientific configurations, frozen validation, runtime profile, approved checkpoint fingerprints, automatic asset resolution or stage gates.

- **Externalized metadata dataset:** six static config/validation/manifest resources are prepared byte-identically under `kaggle_datasets/m8b-research-inputs` (`configs/m8b_gpu_research.json`, `configs/m3_validation.json`, `reports/m8b_kaggle_input_manifest.json`, `reports/m8b_locked_m3_validation_reference.json`, `reports/m3_robustness_protocol.json`, `reports/m2_feature_audit.csv`), with exact manifest `reports/m8b_research_input_dataset_manifest.json`. Notebooks load them from default `/kaggle/input/datasets/procton/m8b-research-inputs` (`M8B_RESEARCH_INPUT_ROOT` override), verify exact sizes and independently pinned SHA-256 values before use, and fail loudly on missing/wrong-size/corrupted files. No raw patient data, patient identifiers, model weights or Python source are included.
- **Dedicated stage notebooks:** `m8b_gpu_preflight.ipynb` (Stage A); `m8b_gpu_foundation_screening.ipynb` (Stage B only, `run_stage_b_screening_phase`); `m8b_gpu_stage_c_validation.ipynb` (Stage C only, `run_stage_c_validation_phase`, explicit authorization gate); `m8b_gpu_stage_d_robustness.ipynb` (Stage D only, `run_stage_d_robustness_phase`, explicit authorization gate). Existing combined `run_research_phase` retained for compatibility; all authorization/preflight gates preserved.
- **Size enforcement and export fix:** generator measures actual serialized UTF-8 bytes and rejects >900,000-byte research notebooks loudly; serialized and code-source sizes reported separately; deterministic, no stored outputs or execution counts. `CONFIG_FILE_SHA256` is defined from verified configuration contents in the loader cell before any export references. Final sizes: preflight 453,994 B (from 589,758 B); screening 847,579 B (from 1,501,552 B); Stage C 823,403 B; Stage D 887,169 B.
- **Preflight evidence preserved:** config SHA-256 remains `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8`; existing Stage A preflight bundle file SHA-256 `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains accepted by the unchanged checksum/config/split/runtime-profile/CUDA/asset-resolution/candidate-level gate without Stage A rerun solely for packaging.
- **Deliverables/evidence:** updated generator/protocol/runtime/report tooling, four regenerated plain-Python notebooks and provenance files, dataset preparation directory and manifest, regression tests and `reports/M8B_1d_2_kaggle_kernel_size_hotfix.md` with exact Owner upload/execution instructions. M8B.1a/1b/1c reports preserved unchanged; K03 remains immutable deployment champion; no Kaggle execution/submission, no confirmation/test access, no M9 advancement.

## M8C.1-M8C.2 — Clinically Informed Domain Generalization and Prior-Regularized Survival Modeling

Completed locally on the frozen 974-patient development partition; K03 (`ENS_K02_XGBCOX_RANK`) remains immutable deployment champion; no Kaggle notebook/GPU campaign/submission/confirmation access/M9 advancement.

- **Clinical evidence/feature audit:** `reports/m8c_clinical_evidence_registry.json` records 12 clinically structured factors from RIBANNA, Pfisterer et al., MONALEESA multimodal preprint, imaging-surveillance-bias study, Howard/NATALEE, RIBECCA/RIBANNA ML and NCT02278120; `reports/m8c_clinical_feature_audit.json` reviews existing M5/M6/M7 features (30 compact raw; 59 extended raw; no redundant new features), explicitly separates supported associations/hypotheses/uncertain directions, never maps masked METALOC/RECSTATUS/PriorMED codes, and never treats elapsed time since diagnosis as confirmed time to relapse. `reports/m8c_pseudo_domain_protocol.json` predeclares 16 outcome-independent clinical pseudo-domains (age <70/≥70, baseline ECOG 0-1/2-4, stage IV/earlier, grade high/low, NSAI yes/no, SERD yes/no, chemotherapy yes/no, prior-history present/absent) with bidirectional ordered pairs, adequacy rules, and deterministic size-matched training controls.
- **Prior-centered solver (`src/novartis_pfs/modeling/cox_prior_numpy.py`):** extends pure NumPy/SciPy Efron Cox without modifying accepted `cox_numpy.py`; objective includes prior-centered weighted ridge and soft directional violation penalties in fold-local standardized space. Weak priors only (`mu_abs=0.05` moderate / `0.025` low; zero-centered unsupported/uncertain); hard monotonicity constraints optional but disabled in active panel; zero-prior special case matches `fit_ridge_cox_numpy` exactly (parameter/log-likelihood/prediction max diff 0.0).
- **Results (15 frozen folds):** K01 0.628566167345, K02 0.642866029254, K03 0.649927529242. Best new M8C candidate `M8C_XGBCOX_EXTENDED_STRONG` 0.630767821179 (Δ vs K03 -0.019160, 95% CI [-0.029825,-0.007768]); compact Ridge no-prior 0.626312, compact literature-prior 0.626636 (Δ vs no-prior +0.000323, CI [-0.004180,+0.004833], neutral), extended no-prior 0.621137, extended literature-prior 0.616041 (Δ vs no-prior -0.005095, CI [-0.009427,-0.000528], worse), soft-direction 0.622252 (Δ vs extended no-prior +0.001116, CI [-0.001606,+0.003675], neutral). All new candidates below K03; extended representation hypothesis not supported.
- **Transfer/robustness/complementarity:** all 13 frozen robustness scenarios evaluated; transfer experiments show source-restricted refits below size-matched controls on average across compact/extended clinical families (e.g. compact prior -0.013582, extended prior -0.012752, soft-direction -0.011817), with inadequate chemotherapy stratum explicitly skipped; all new candidates lower standalone and lower concordance than K03 on K03-disagreement pairs, so no clear M9 complementary component was established.
- **Evidence/verification:** full local regression **231 passed, 0 failed, 0 skipped** in 150.72 s (GNU wall 151.12 s; max RSS 270,008 KiB; CPU-only); fresh full campaign initial wall 646.33 s/max RSS 412,332 KiB (cached report regeneration ~18 s); config SHA-256 `20886b311dfe62b133ba1c9b075977c17364bfdab70ea7235d7e62010ff0c17a`; reports `reports/m8c_{clinical_evidence_registry,clinical_feature_audit,pseudo_domain_protocol,cv_results,transfer_results,robustness_results,complementarity}.json`, `reports/m8c_candidate_comparison.csv`, `reports/M8C_1_2_clinical_domain_generalization.md`. M8B/K01–K03/raw/M3 artifacts preserved; stop for Architect review.
