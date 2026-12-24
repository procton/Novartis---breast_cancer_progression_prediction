# M8B.1d — Accelerated GPU Research Campaign Plan

Date: 2026-12-24
Milestone: **M8B.1 / M8B.1b runtime alignment / M8B.1c automatic model-asset resolution / M8B.1d accelerated GPU research**
Starting accepted checkpoint: `d4d9b300bf73448ab7defeb9762c6d48b1520081`
Config SHA-256: `b9972df0c5302fef407f78f2e5040f9affde0117eb64fb385ff1fba4d9d1eeb8`
Status: **PREPARED LOCALLY — no Kaggle GPU execution or submission performed by Executor.** K03 remains the unchanged reference deployment champion.

## 1. Scope and guardrails

- Kaggle-native runtime profile: `m8b-kaggle-native-python313-torch211-cu130-v1` v1.0 (Python 3.13; native packages verified in place, **not** reinstalled via Kaggle Install dependencies).
- Exact additional Kaggle Install dependencies (only these): `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`.
- Native runtime packages expected preexisting: `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`; strict verification checks distribution metadata separately from imported module __version__, including explicit torch `+cu130` CUDA suffix.
- Stage A preflight runs fresh-process import diagnostics and a real CUDA tensor operation; incompatible checkpoints from previous profiles are rejected by explicit runtime profile identity and config SHA-256.
- Automatic approved-model asset resolution: default read-only source `/kaggle/input/datasets/procton/m8b-approved-models` (override `M8B_MODEL_SOURCE_ROOT`), recursive lookup of the 3 locked files (flattened/nested), locked size/SHA-256 verification against `asset_pins`, canonical symlink-only workspace `/kaggle/working/m8b-approved-models` (local override `M8B_MODEL_WORKSPACE_ROOT`) created/reused before model initialization, then `M8B_MODEL_ROOT` set to the canonical root. No manual symlinks or path edits; missing/invalid/ambiguous/conflicting assets fail loudly; source directory is never modified; blocked families are never discovered/loaded.
- **M8B.1d GPU-only candidate-level preflight:** independent CPU foundation-model training was removed; CPU/GPU training parity is explicitly `NOT_EVALUATED_GPU_ONLY`; CUDA verification, finite predictions, risk direction, same-device reproducibility and query invariance remain mandatory. Candidate results and evidence are persisted immediately and resumed incrementally; compatible candidate/component evidence is reused; ensemble components are not retrained solely to verify deterministic aggregation; individually verified candidates can proceed without waiting for unrelated model families.
- **M8B.1d Mitra zero-shot exclusion:** upstream mitra-finetune==0.3.0 non-stock ViewSpec hooks patch AutoGluon `max_epochs=view.steps` (50) and default bagging creates eight child fits, overriding `fine_tune=False`. The two Mitra zero-shot configs and zero-shot-containing ensemble are explicitly excluded (3 configs) and never executed; eligible Mitra fine-tuning, TabICLv2 and native survival candidates remain active.
- **M8B.1d native survival corrections:** standardized `fit_predict_lifecycle` metadata; same-fitted-state CPU/GPU inference parity uses identical learned parameters; independent cross-device training sensitivity is reported separately as `NOT_EVALUATED_GPU_ONLY` with historical failure evidence preserved.
- **M8B.1d.1 runtime hotfix:** `torch.cuda.mem_get_info()` correctly unpacked as `(free, total)` with physical consistency validation and invalid-sample rejection (zero memory delta is not execution proof); TabICLv2 adapters aligned to actual pinned PyPI 2.2.1 signatures, explicitly translating `memory_budget_mb` to supported inference-config safety factors and routing fine-tune inner controls via `extra_regressor_kwargs` without silent drops.
- **M8B.1d.2 kernel-source size hotfix:** static config/validation/manifest metadata is loaded from the private research-input dataset (`/kaggle/input/datasets/procton/m8b-research-inputs`; override `M8B_RESEARCH_INPUT_ROOT`) with exact size/SHA-256 verification. `notebooks/research/m8b_gpu_foundation_screening.ipynb` is dedicated to Stage B only; Stage C/D use separate dedicated notebooks (`m8b_gpu_stage_c_validation.ipynb`, `m8b_gpu_stage_d_robustness.ipynb`). Every generated research notebook is <=900,000 serialized UTF-8 bytes; `CONFIG_FILE_SHA256` is defined from verified config contents before export use; existing Stage A preflight bundle `34e4b3c0...` remains acceptable without Stage A rerun.

- **M8B.1d.2 kernel-source size hotfix:** attach the private research metadata dataset at `/kaggle/input/datasets/procton/m8b-research-inputs` (override `M8B_RESEARCH_INPUT_ROOT`); its exact six files are in `kaggle_datasets/m8b-research-inputs` and `reports/m8b_research_input_dataset_manifest.json`. Each notebook verifies exact sizes/pinned SHA-256 before use and fails loudly on missing/modified files. Stage B notebook is Stage B-only; Stage C/D each have their own dedicated notebooks. All research notebooks are <=900,000 bytes. Existing Stage A preflight bundle `34e4b3c0469c274f700e6339ea12b21abf967a5171da83b6384b94e32da5261a` remains valid without Stage A rerun.
- Research notebooks only: never write `submission.csv`, never call Kaggle submission APIs, never generate leaderboard output.
- Competition data root default: `/kaggle/input/competitions/novartis-breastcancer`; exact default enforced with local override `M8B_DATA_ROOT`.
- Internet disabled; no hosted inference; no runtime `pip install`; no automatic model downloads; no blocked checkpoint use.
- Read only `train.csv` and `train/` tables; `test.csv` and `test/` are prohibited and never accessed.
- Frozen M3 validation reconstructed dynamically from `train.csv` and embedded locked M3 config/manifest: 974 development patients, 5 outer folds, repeat seeds 2027/2028/2029 (15 folds), frozen inner folds, 172 confirmation patients untouched.
- Only training-partition data construct features, preprocessing, pseudo-targets, fine-tuning, early stopping, context selection and calibration references. Outer-validation outcomes score locked predictions only.
- All GPU runtime, memory and wall-clock figures are **unverified engineering estimates** until the Owner executes and measures on Kaggle.

## 2. Stage A — GPU preflight and profiling (`notebooks/research/m8b_gpu_preflight.ipynb`)

For every active eligible GPU candidate in priority order (candidate-level results; excluded Mitra zero-shot/ensemble configs are absent):

1. Verify Python 3.13 native profile packages without replacing them, distinguish distribution metadata from imported module versions, verify torch 2.11.0+cu130 suffix and CUDA runtime 13.0, run fresh-process import diagnostics, execute a real GPU tensor operation, verify Tesla T4-or-newer compute capability (BF16/FlashAttention not required), and fail loudly on any mismatch.
2. Before model initialization automatically resolve approved model files recursively from the read-only source dataset, verify locked size/SHA-256, and create/reuse canonical symlinks in `/kaggle/working/m8b-approved-models`; reject missing/invalid/ambiguous/conflicting assets; never modify source directory; blocked models remain disabled and are never discovered/downloaded.
3. Run deterministic synthetic examples (no real patient data) through fit-once/predict-many adapter lifecycles; check finite predictions and positive risk-direction Spearman.
4. Measure GPU memory/wall with explicit backend telemetry limitations: Mitra upstream subprocess uses device-global free-memory polling (never parent-process torch peak stats); TabICL/native in-process uses torch CUDA peak allocated/reserved; loading/fit/inference/release timings are recorded where upstream APIs expose them (Mitra combined API reports null split times with limitations).
5. Test query order/permutation/batch-composition invariance on the same fitted state, separately from a same-device complete model-refit reproducibility experiment; both use tolerance `1e-3`.
6. Record CPU/GPU training parity explicitly as `NOT_EVALUATED_GPU_ONLY`; perform no independent CPU foundation-model training. Native survival additionally reports same-fitted-state CPU/GPU inference parity using identical learned parameters, separate from independent cross-device training sensitivity (`NOT_EVALUATED_GPU_ONLY`).
7. Persist each completed candidate record immediately under `/kaggle/working/m8b_results/m8b_preflight_candidates`; resume valid candidate evidence on rerun; reuse valid component evidence for deterministic ensemble aggregation without retraining components solely for verification.
8. Derive transparent campaign resource estimates from the actual measured preflight wall/memory values (`estimate_campaign_resources_from_preflight`), clearly labelled estimates with scaling assumptions and limitations.
9. Export checksum-verifiable Stage A bundle to `/kaggle/working/m8b_results/m8b_preflight_results.json` with sidecar `.sha256`; partial candidate-level eligibility is allowed so verified candidates proceed while failed/unverified candidates are never admitted.

Active GPU candidates: 14 eligible configs (Mitra-v2 fine-tuning, TabICLv2 zero-shot/fine-tuning, native block-attention network); 8 local CPU complementary configurations run only in the isolated local CPU environment. Excluded Mitra zero-shot/ensemble configs: 3, preserved verbatim in `excluded_candidate_configurations` with investigation evidence and never executed.

## 3. Stage B — Initial five-fold screening (dedicated `notebooks/research/m8b_gpu_foundation_screening.ipynb`)

- Requires a successful applicable Stage A GPU preflight bundle: the screening notebook verifies checksum, config/split fingerprints, and **candidate-level PASS** records for every requested candidate, verified checkpoint fingerprints, successful automatic model-asset symlink resolution and CUDA evidence before any fitting. Unverified/failed/blocked candidates are skipped and never executed; individually verified candidates proceed in priority order without waiting for unrelated model families. Provide `M8B_PREFLIGHT_BUNDLE_PATH` and `M8B_PREFLIGHT_CHECKSUM_PATH` (or retain the default bundle path in same working directory).
- Evaluate all 14 active eligible GPU Stage-B candidates on frozen repeat 2027 outer folds 0–4 only; exploratory registry development screening. For each eligible candidate: execute the first frozen fold, persist its result and resource measurements immediately, assess runtime feasibility, then continue remaining folds; per-candidate progress is persisted after every fold so budget stop is resumable.
- Candidate priority is TabICLv2, eligible Mitra fine-tuning and native survival; excluded Mitra zero-shot/ensemble candidates are not evaluated.
- Predeclared priority order (bounded budget; independently resumable per candidate/fold):

  1. `TABICL_V2_PSEUDO_RMST730_COMPACT`
  2. `TABICL_V2_PSEUDO_RMST730_COMPACT_E32`
  3. `TABICL_V2_FINETUNE_RMST730_COMPACT`
  4. `TABICL_V2_PSEUDO_RMST730_COMPACT_E16`
  5. `TABICL_V2_FINETUNE_BAGGED_RMST730_COMPACT`
  6. `TABICL_V2_PSEUDO_RMST730_TRANSFER_E8`
  7. `TABICL_V2_FINETUNE_RMST730_TRANSFER`
  8. `TABICL_V2_PSEUDO_RMST365_COMPACT_E8`
  9. `TABICL_V2_PSEUDO_RMST1095_COMPACT_E8`
  10. `TABICL_V2_FINETUNE_RMST1095_COMPACT`
  11. `MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT`
  12. `MITRA_V2_FINETUNE_SHORT_RMST730_COMPACT`
  13. `NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER`
  14. `NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER_RANK`

- Fixed predeclared configurations and risk conversions; no outcome-based hyperparameter tuning.
- Fine-tune configs fit only on frozen inner-training partitions and use inner validation for early stopping; strict partition-local pseudo targets: inner-training KM jackknife RMST uses inner-training outcomes only; inner-validation targets use the independent add-one estimator `(n_train+1)*RMST(training+patient_i)-n_train*RMST(training)` from the frozen inner-training reference; outer-validation outcomes never enter targets/preprocessing/fitting/calibration.
- Fit-once/predict-many adapters: TabICLv2 initializes/fits once per seed/bag component then predicts all required query cases before release; Mitra-v2 upstream public API does not expose persistent fitted state, so each component concatenates all query cases into one official upstream fit/predict call (same fitted state for clean/stress/invariance cases) and releases resources. No fitted-state reuse is simulated.
- Checkpoints stored under `/kaggle/working/m8b_results/checkpoints/` keyed by config SHA-256 and explicit runtime profile identity plus candidate, repeat seed, outer fold and split fingerprint; checkpoints from incompatible runtime profiles fail loudly and must be recomputed; tampered checkpoints fail loudly.
- Conservative stage wall budget default target is below the 9-hour Kaggle limit; if budget is reached, phase stops gracefully with `RESUMABLE_BUDGET_STOP` and pending fold counts.
- K03 comparison on exact same five folds is intentionally prepared for local private import using accepted local K03 OOF references (no patient-level reference committed/uploaded).

## 4. Stage C — Extended 15-fold validation (dedicated `notebooks/research/m8b_gpu_stage_c_validation.ipynb`)

- Requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_C_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE` only after approval.
- Evaluate 8 active eligible GPU candidates on all 15 frozen folds; reuses valid 2027 fold checkpoints from Stage B and computes remaining 2028/2029 folds.
- Candidates: Mitra bagged fine-tune compact, TabICL exact M8A reference E8/E16/E32, TabICL fine-tune, TabICL bagged fine-tune, native discrete-time network, native network with pairwise ranking auxiliary. Excluded Mitra zero-shot/ensemble configs are not included.
- Primary summary is the frozen M3 mean over repeat seeds of per-repeat mean outer-fold registry C-index; paired bootstrap comparisons and K03 complementarity are prepared for local private tooling after download.

## 5. Stage D — Robustness and ensemble readiness (dedicated `notebooks/research/m8b_gpu_stage_d_robustness.ipynb`)

- Requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_D_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE`; also runs only for predeclared shortlisted candidates whose 15 clean fold checkpoints are complete; incomplete candidates are marked `NOT_READY_FOR_ROBUSTNESS` without fitting on stress data.
- Stage D performs one deterministic clean-pipeline refit per component per fold, verifies its clean predictions reproduce accepted Stage C clean checkpoints within predeclared tolerance (`clean_refit_prediction_max_abs_tolerance`, `clean_refit_ranking_spearman_min`) and evaluates clean + all 13 stress queries from that same fitted state; mismatch marks the candidate failed/incomplete. Reports explicitly distinguish reused clean/robustness checkpoints from deterministic Stage D refits.
- Evaluates all 13 frozen scenarios: S01, S02_75pct, S02_50pct, S04, S05a_ecog_absent, S05b_qol_absent, S05c_ecg_and_qol_absent, S05d_longitudinal_absent, S05e_prior_history_absent, S03_input_ablation, K01_S_ECOG_DROPOUT, K01_S_ECOG_BASELINE_ONLY, K01_S_ECOG_FOLLOWUP_ONLY.
- Clean-fitted preprocessing pipelines are reused unchanged (no stress refit); outcomes unchanged; stress perturbations affect validation inputs only and are recorded as registry robustness proxies only.
- S06 subgroup diagnostics run on the 974-patient development partition; inadequate subgroups are descriptive-only and excluded from quantitative promotion criteria.
- Paired bootstrap and Spearman complementarity vs K03 and its three components are prepared as local private-import tooling using accepted local K03 OOF references; private OOF never enters public bundles or Git.
- Leakage-safe cross-fitted training reference predictions are implemented as opt-in tooling; a query patient's own outcome never enters model context or calibration; M9 ensemble-weight optimization is out of scope.

## 6. Runtime and memory estimates (must be derived from actual Stage A preflight measurements)

Static preflight planning reference only (replace with measured Stage A outputs): Mitra-v2 checkpoint ~0.306 GB; TabICLv2 ~0.114 GB; native block-attention <200k parameters; CPU complements are local CPU only. Recommended GPU memory ≥16 GiB for Mitra-v2; do not assume BF16/FlashAttention.

**Measured-anchored campaign estimate:** Stage A preflight computes `estimate_campaign_resources_from_preflight` from actual measured wall/memory per candidate-level PASS record (representative-kind fallback only for legacy bundles) and emits it in the bundle `preflight_metrics.campaign_resource_estimate`. It reports a measured-anchor lower wall estimate and a crude conservative linear context/query-row extrapolation, plus measured peak memory lower/upper estimates, per-stage component-fit counts and explicit limitations (Mitra split loading/fit/inference timings unavailable; subprocess device polling limitations). Owner must inspect Stage A measurements/estimates and measure Stage B first-fold timing/memory before scaling to Stage C/D.

## 7. Result export/import and stopping rules

- Public bundle `/kaggle/working/m8b_results/<bundle>.json` plus `.sha256` sidecar records config SHA-256, code provenance, checkpoint fingerprints, frozen split fingerprints, per-fold C-index, aggregate metrics, runtime/GPU memory, failure and resume status. It contains no patient-level OOF, no raw data and no credentials.
- Local import command verifies checksum, payload hash, config/split fingerprints and schema before writing to ignored `artifacts/m8b/imported/`.
- Private patient-level checkpoints/optional OOF are kept only under explicit private/ignored paths with checksums and must never be published or committed.
- Stop/escalate on: CUDA/dependency/version failure, checkpoint SHA-256 mismatch, blocked model requested, hidden test access attempt, fold/split mismatch, non-finite predictions, invalid submission-like output, or leakage-guard violation.
- No automatic promotion: return bundles to Architect review. K03 remains reference deployment champion; M9 weight optimization is not performed.

