# M8B.1 — GPU Research Campaign Plan

Date: 2026-12-23  
Milestone: **M8B.1**  
Starting accepted checkpoint: `d4d9b300bf73448ab7defeb9762c6d48b1520081`  
Config SHA-256: `c35c425ba8fc22a5b33413b071d41c4c152c2ebe5d0a3611e34dfcfc3193a9ef`  
Status: **PREPARED LOCALLY — no Kaggle GPU execution or submission performed by Executor.** K03 remains the unchanged reference deployment champion.

## 1. Scope and guardrails

- Research notebooks only: never write `submission.csv`, never call Kaggle submission APIs, never generate leaderboard output.
- Competition data root default: `/kaggle/input/competitions/novartisbreastcancer`; documented alternate spelling `/kaggle/input/competitions/novartis-breastcancer`; local override `M8B_DATA_ROOT`.
- Internet disabled; no hosted inference; no runtime `pip install`; no automatic model downloads; no blocked checkpoint use.
- Read only `train.csv` and `train/` tables; `test.csv` and `test/` are prohibited and never accessed.
- Frozen M3 validation reconstructed dynamically from `train.csv` and embedded locked M3 config/manifest: 974 development patients, 5 outer folds, repeat seeds 2027/2028/2029 (15 folds), frozen inner folds, 172 confirmation patients untouched.
- Only training-partition data construct features, preprocessing, pseudo-targets, fine-tuning, early stopping, context selection and calibration references. Outer-validation outcomes score locked predictions only.
- All GPU runtime, memory and wall-clock figures are **unverified engineering estimates** until the Owner executes and measures on Kaggle.

## 2. Phase 1 — GPU preflight and profiling (`notebooks/research/m8b_gpu_preflight.ipynb`)

For representative predeclared configurations of every executable GPU model kind:

1. Verify runtime Python/dependency pins and detect actual GPU name, compute capability, total memory and CUDA availability (fail loudly if CUDA absent).
2. Verify attached checkpoint SHA-256 and size before loading; blocked models remain disabled and are never imported/downloaded.
3. Run deterministic synthetic examples (no real patient data) through adapters; check finite predictions and positive risk-direction Spearman.
4. Measure peak allocated/reserved GPU memory and wall time; measure repeat, query-order/permutation and batch-composition stability within tolerance `1e-3`.
5. Attempt bounded CPU/GPU parity on synthetic fixtures where feasible; record PASS/NOT_FEASIBLE explicitly rather than silently skipping.
6. Export checksum-verifiable preflight bundle to `/kaggle/working/m8b_results/m8b_preflight_results.json` with sidecar `.sha256`.

Representative configs predeclared per executable model kind: Mitra-v2 zero-shot/fine-tune/ensemble, TabICLv2 zero-shot/fine-tune, native block-attention network. CPU CatBoost/RSF comparators run only in the isolated local CPU environment and do not delay GPU research.

## 3. Phase 2 — Initial five-fold screening (`M8B_PHASE=stage_b_screen`, default screening notebook phase)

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
- Fine-tune configs fit only on frozen inner-training partitions and use inner validation for early stopping; outer validation never enters support or calibration.
- Checkpoints stored under `/kaggle/working/m8b_results/checkpoints/` keyed by config SHA-256, candidate, repeat seed, outer fold and split fingerprint; invalid/tampered checkpoints fail loudly.
- Conservative stage wall budget default target is below the 9-hour Kaggle limit; if budget is reached, phase stops gracefully with `RESUMABLE_BUDGET_STOP` and pending fold counts.
- K03 comparison on exact same five folds is intentionally prepared for local private import using accepted local K03 OOF references (no patient-level reference committed/uploaded).

## 4. Phase 3 — Extended 15-fold validation (`M8B_PHASE=stage_c_validation`)

- Evaluate 10 predeclared GPU candidates on all 15 frozen folds; reuses valid 2027 fold checkpoints from Phase 2 and computes remaining 2028/2029 folds.
- Candidates: Mitra zero-shot compact, Mitra bagged fine-tune compact, Mitra equal-weight ensemble, TabICL exact M8A reference E8, E16, E32, TabICL fine-tune, TabICL bagged fine-tune, native discrete-time network, native network with pairwise ranking auxiliary.
- Primary summary is the frozen M3 mean over repeat seeds of per-repeat mean outer-fold registry C-index; paired bootstrap comparisons and K03 complementarity are prepared for local private tooling after download.

## 5. Phase 4 — Robustness and ensemble readiness (`M8B_PHASE=stage_d_robustness`)

- Runs only for predeclared shortlisted candidates whose 15 clean fold checkpoints are complete; incomplete candidates are marked `NOT_READY_FOR_ROBUSTNESS` without fitting on stress data.
- Evaluates all 13 frozen scenarios: S01, S02_75pct, S02_50pct, S04, S05a_ecog_absent, S05b_qol_absent, S05c_ecg_and_qol_absent, S05d_longitudinal_absent, S05e_prior_history_absent, S03_input_ablation, K01_S_ECOG_DROPOUT, K01_S_ECOG_BASELINE_ONLY, K01_S_ECOG_FOLLOWUP_ONLY.
- Clean-fitted preprocessing pipelines are reused unchanged (no stress refit); outcomes unchanged; stress perturbations affect validation inputs only and are recorded as registry robustness proxies only.
- S06 subgroup diagnostics run on the 974-patient development partition; inadequate subgroups are descriptive-only and excluded from quantitative promotion criteria.
- Paired bootstrap and Spearman complementarity vs K03 and its three components are prepared as local private-import tooling using accepted local K03 OOF references; private OOF never enters public bundles or Git.
- Leakage-safe cross-fitted training reference predictions are implemented as opt-in tooling; a query patient's own outcome never enters model context or calibration; M9 ensemble-weight optimization is out of scope.

## 6. Runtime and memory estimates (unverified until Kaggle execution)

| Model family | Weights | GPU peak memory estimate (GiB) | Estimate basis |
|---|---:|---:|---|
| Mitra-v2 | ~0.306 GB | 10–20 (recommend ≥16) | 76.7M params + full fine-tuning bag states; not measured |
| TabICLv2 | ~0.114 GB | 2–8 (recommend ≥16) | 8–32 ensemble members/context activations; not measured |
| Native block-attention survival | none | 0.5–2 | <200k params, small batches, 3 sequential seeds; not measured |
| CatBoost / scikit-survival CPU | none | CPU only | local isolated CPU environment; not GPU notebook |

Actual memory/latency must be measured in Phase 1 before scaling. Do not assume BF16/FlashAttention.

## 7. Result export/import and stopping rules

- Public bundle `/kaggle/working/m8b_results/<bundle>.json` plus `.sha256` sidecar records config SHA-256, code provenance, checkpoint fingerprints, frozen split fingerprints, per-fold C-index, aggregate metrics, runtime/GPU memory, failure and resume status. It contains no patient-level OOF, no raw data and no credentials.
- Local import command verifies checksum, payload hash, config/split fingerprints and schema before writing to ignored `artifacts/m8b/imported/`.
- Private patient-level checkpoints/optional OOF are kept only under explicit private/ignored paths with checksums and must never be published or committed.
- Stop/escalate on: CUDA/dependency/version failure, checkpoint SHA-256 mismatch, blocked model requested, hidden test access attempt, fold/split mismatch, non-finite predictions, invalid submission-like output, or leakage-guard violation.
- No automatic promotion: return bundles to Architect review. K03 remains reference deployment champion; M9 weight optimization is not performed.

