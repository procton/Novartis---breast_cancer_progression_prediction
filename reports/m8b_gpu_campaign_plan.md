# M8B.1c — GPU Research Campaign Plan

Date: 2026-12-24
Milestone: **M8B.1 / M8B.1b runtime alignment / M8B.1c automatic model-asset resolution**
Starting accepted checkpoint: `d4d9b300bf73448ab7defeb9762c6d48b1520081`
Config SHA-256: `6a08c1f305230bd0a9a51f12980697bf3938048bd5244f148f1751de80b66f16`
Status: **PREPARED LOCALLY — no Kaggle GPU execution or submission performed by Executor.** K03 remains the unchanged reference deployment champion.

## 1. Scope and guardrails

- Kaggle-native runtime profile: `m8b-kaggle-native-python313-torch211-cu130-v1` v1.0 (Python 3.13; native packages verified in place, **not** reinstalled via Kaggle Install dependencies).
- Exact additional Kaggle Install dependencies (only these): `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`.
- Native runtime packages expected preexisting: `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`; strict verification checks distribution metadata separately from imported module __version__, including explicit torch `+cu130` CUDA suffix.
- Stage A preflight runs fresh-process import diagnostics and a real CUDA tensor operation; incompatible checkpoints from previous profiles are rejected by explicit runtime profile identity and config SHA-256.
- Automatic approved-model asset resolution: default read-only source `/kaggle/input/datasets/procton/m8b-approved-models` (override `M8B_MODEL_SOURCE_ROOT`), recursive lookup of the 3 locked files (flattened/nested), locked size/SHA-256 verification against `asset_pins`, canonical symlink-only workspace `/kaggle/working/m8b-approved-models` (local override `M8B_MODEL_WORKSPACE_ROOT`) created/reused before model initialization, then `M8B_MODEL_ROOT` set to the canonical root. No manual symlinks or path edits; missing/invalid/ambiguous/conflicting assets fail loudly; source directory is never modified; blocked families are never discovered/loaded.

- Research notebooks only: never write `submission.csv`, never call Kaggle submission APIs, never generate leaderboard output.
- Competition data root default: `/kaggle/input/competitions/novartis-breastcancer`; exact default enforced with local override `M8B_DATA_ROOT`.
- Internet disabled; no hosted inference; no runtime `pip install`; no automatic model downloads; no blocked checkpoint use.
- Read only `train.csv` and `train/` tables; `test.csv` and `test/` are prohibited and never accessed.
- Frozen M3 validation reconstructed dynamically from `train.csv` and embedded locked M3 config/manifest: 974 development patients, 5 outer folds, repeat seeds 2027/2028/2029 (15 folds), frozen inner folds, 172 confirmation patients untouched.
- Only training-partition data construct features, preprocessing, pseudo-targets, fine-tuning, early stopping, context selection and calibration references. Outer-validation outcomes score locked predictions only.
- All GPU runtime, memory and wall-clock figures are **unverified engineering estimates** until the Owner executes and measures on Kaggle.

## 2. Stage A — GPU preflight and profiling (`notebooks/research/m8b_gpu_preflight.ipynb`)

For representative predeclared configurations of every executable GPU model kind:

1. Verify Python 3.13 native profile packages without replacing them, distinguish distribution metadata from imported module versions, verify torch 2.11.0+cu130 suffix and CUDA runtime 13.0, run fresh-process import diagnostics, execute a real GPU tensor operation, verify Tesla T4-or-newer compute capability (BF16/FlashAttention not required), and fail loudly on any mismatch.
2. Before model initialization automatically resolve approved model files recursively from the read-only source dataset, verify locked size/SHA-256, and create/reuse canonical symlinks in `/kaggle/working/m8b-approved-models`; reject missing/invalid/ambiguous/conflicting assets; never modify source directory; blocked models remain disabled and are never discovered/downloaded.
3. Run deterministic synthetic examples (no real patient data) through fit-once/predict-many adapter lifecycles; check finite predictions and positive risk-direction Spearman.
4. Measure GPU memory/wall with explicit backend telemetry limitations: Mitra upstream subprocess uses device-global free-memory polling (never parent-process torch peak stats); TabICL/native in-process uses torch CUDA peak allocated/reserved; loading/fit/inference/release timings are recorded where upstream APIs expose them (Mitra combined API reports null split times with limitations).
5. Test query order/permutation/batch-composition invariance on the same fitted state, separately from an independent complete model-refit reproducibility experiment; both use tolerance `1e-3`.
6. Attempt bounded CPU/GPU parity on synthetic fixtures where feasible; record PASS/NOT_FEASIBLE explicitly rather than silently skipping.
7. Derive transparent campaign resource estimates from the actual measured preflight wall/memory values (`estimate_campaign_resources_from_preflight`), clearly labelled estimates with scaling assumptions and limitations.
8. Export checksum-verifiable Stage A bundle to `/kaggle/working/m8b_results/m8b_preflight_results.json` with sidecar `.sha256`.

Representative configs predeclared per executable model kind: Mitra-v2 zero-shot/fine-tune/ensemble, TabICLv2 zero-shot/fine-tune, native block-attention network. CPU CatBoost/RSF comparators run only in the isolated local CPU environment and do not delay GPU research.

## 3. Stage B — Initial five-fold screening (`M8B_PHASE=stage_b_screen`, default screening notebook phase)

- Requires a successful applicable Stage A GPU preflight bundle: the screening notebook verifies checksum, config/split fingerprints, synthetic-only PASS records covering every executable model kind selected for Stage B, verified checkpoint fingerprints, successful automatic model-asset symlink resolution and CUDA evidence before any fitting. Provide `M8B_PREFLIGHT_BUNDLE_PATH` and `M8B_PREFLIGHT_CHECKSUM_PATH` (or retain the default bundle path in same working directory).
- Evaluate all 17 predeclared GPU Stage-B candidates on frozen repeat 2027 outer folds 0–4 only; exploratory registry development screening.
- Predeclared priority order (bounded budget; independently resumable per candidate/fold):

  1. `MITRA_V2_ZEROSHOT_RMST730_COMPACT`
  2. `MITRA_V2_FINETUNE_BAGGED_RMST730_COMPACT`
  3. `TABICL_V2_PSEUDO_RMST730_COMPACT`
  4. `TABICL_V2_PSEUDO_RMST730_COMPACT_E32`
  5. `TABICL_V2_FINETUNE_RMST730_COMPACT`
  6. `MITRA_V2_ENSEMBLE_ZS_BAGGED_RMST730_COMPACT`
  7. `NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER`
  8. `MITRA_V2_FINETUNE_SHORT_RMST730_COMPACT`
  9. `TABICL_V2_PSEUDO_RMST730_COMPACT_E16`
  10. `TABICL_V2_FINETUNE_BAGGED_RMST730_COMPACT`
  11. `NATIVE_SURVIVAL_BLOCK_RMST1095_TRANSFER_RANK`

- Fixed predeclared configurations and risk conversions; no outcome-based hyperparameter tuning.
- Fine-tune configs fit only on frozen inner-training partitions and use inner validation for early stopping; strict partition-local pseudo targets: inner-training KM jackknife RMST uses inner-training outcomes only; inner-validation targets use the independent add-one estimator `(n_train+1)*RMST(training+patient_i)-n_train*RMST(training)` from the frozen inner-training reference; outer-validation outcomes never enter targets/preprocessing/fitting/calibration.
- Fit-once/predict-many adapters: TabICLv2 initializes/fits once per seed/bag component then predicts all required query cases before release; Mitra-v2 upstream public API does not expose persistent fitted state, so each component concatenates all query cases into one official upstream fit/predict call (same fitted state for clean/stress/invariance cases) and releases resources. No fitted-state reuse is simulated.
- Checkpoints stored under `/kaggle/working/m8b_results/checkpoints/` keyed by config SHA-256 and explicit runtime profile identity plus candidate, repeat seed, outer fold and split fingerprint; checkpoints from incompatible runtime profiles fail loudly and must be recomputed; tampered checkpoints fail loudly.
- Conservative stage wall budget default target is below the 9-hour Kaggle limit; if budget is reached, phase stops gracefully with `RESUMABLE_BUDGET_STOP` and pending fold counts.
- K03 comparison on exact same five folds is intentionally prepared for local private import using accepted local K03 OOF references (no patient-level reference committed/uploaded).

## 4. Stage C — Extended 15-fold validation (`M8B_PHASE=stage_c_validation`)

- Requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_C_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE` only after approval.
- Evaluate 10 predeclared GPU candidates on all 15 frozen folds; reuses valid 2027 fold checkpoints from Stage B and computes remaining 2028/2029 folds.
- Candidates: Mitra zero-shot compact, Mitra bagged fine-tune compact, Mitra equal-weight ensemble, TabICL exact M8A reference E8, E16, E32, TabICL fine-tune, TabICL bagged fine-tune, native discrete-time network, native network with pairwise ranking auxiliary.
- Primary summary is the frozen M3 mean over repeat seeds of per-repeat mean outer-fold registry C-index; paired bootstrap comparisons and K03 complementarity are prepared for local private tooling after download.

## 5. Stage D — Robustness and ensemble readiness (`M8B_PHASE=stage_d_robustness`)

- Requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_D_AUTHORIZED=1` and a non-empty `M8B_AUTHORIZATION_REFERENCE`; also runs only for predeclared shortlisted candidates whose 15 clean fold checkpoints are complete; incomplete candidates are marked `NOT_READY_FOR_ROBUSTNESS` without fitting on stress data.
- Stage D performs one deterministic clean-pipeline refit per component per fold, verifies its clean predictions reproduce accepted Stage C clean checkpoints within predeclared tolerance (`clean_refit_prediction_max_abs_tolerance`, `clean_refit_ranking_spearman_min`) and evaluates clean + all 13 stress queries from that same fitted state; mismatch marks the candidate failed/incomplete. Reports explicitly distinguish reused clean/robustness checkpoints from deterministic Stage D refits.
- Evaluates all 13 frozen scenarios: S01, S02_75pct, S02_50pct, S04, S05a_ecog_absent, S05b_qol_absent, S05c_ecg_and_qol_absent, S05d_longitudinal_absent, S05e_prior_history_absent, S03_input_ablation, K01_S_ECOG_DROPOUT, K01_S_ECOG_BASELINE_ONLY, K01_S_ECOG_FOLLOWUP_ONLY.
- Clean-fitted preprocessing pipelines are reused unchanged (no stress refit); outcomes unchanged; stress perturbations affect validation inputs only and are recorded as registry robustness proxies only.
- S06 subgroup diagnostics run on the 974-patient development partition; inadequate subgroups are descriptive-only and excluded from quantitative promotion criteria.
- Paired bootstrap and Spearman complementarity vs K03 and its three components are prepared as local private-import tooling using accepted local K03 OOF references; private OOF never enters public bundles or Git.
- Leakage-safe cross-fitted training reference predictions are implemented as opt-in tooling; a query patient's own outcome never enters model context or calibration; M9 ensemble-weight optimization is out of scope.

## 6. Runtime and memory estimates (must be derived from actual Stage A preflight measurements)

Static preflight planning reference only (replace with measured Stage A outputs): Mitra-v2 checkpoint ~0.306 GB; TabICLv2 ~0.114 GB; native block-attention <200k parameters; CPU complements are local CPU only. Recommended GPU memory ≥16 GiB for Mitra-v2; do not assume BF16/FlashAttention.

**Measured-anchored campaign estimate:** Stage A preflight computes `estimate_campaign_resources_from_preflight` from actual measured wall/memory per representative model kind and emits it in the bundle `preflight_metrics.campaign_resource_estimate`. It reports a measured-anchor lower wall estimate and a crude conservative linear context/query-row extrapolation, plus measured peak memory lower/upper estimates, per-stage component-fit counts and explicit limitations (Mitra split loading/fit/inference timings unavailable; subprocess device polling limitations). Owner must inspect Stage A measurements/estimates and measure Stage B first-fold timing/memory before scaling to Stage C/D.

## 7. Result export/import and stopping rules

- Public bundle `/kaggle/working/m8b_results/<bundle>.json` plus `.sha256` sidecar records config SHA-256, code provenance, checkpoint fingerprints, frozen split fingerprints, per-fold C-index, aggregate metrics, runtime/GPU memory, failure and resume status. It contains no patient-level OOF, no raw data and no credentials.
- Local import command verifies checksum, payload hash, config/split fingerprints and schema before writing to ignored `artifacts/m8b/imported/`.
- Private patient-level checkpoints/optional OOF are kept only under explicit private/ignored paths with checksums and must never be published or committed.
- Stop/escalate on: CUDA/dependency/version failure, checkpoint SHA-256 mismatch, blocked model requested, hidden test access attempt, fold/split mismatch, non-finite predictions, invalid submission-like output, or leakage-guard violation.
- No automatic promotion: return bundles to Architect review. K03 remains reference deployment champion; M9 weight optimization is not performed.

