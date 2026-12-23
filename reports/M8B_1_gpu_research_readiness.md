# M8B.1 — GPU Research Readiness Report

Date: 2026-12-23  
Status: **COMPLETE LOCALLY — READY_FOR_ARCHITECT_REVIEW_AND_OWNER_MANUAL_KAGGLE_EXECUTION**  
Starting accepted checkpoint: `d4d9b300bf73448ab7defeb9762c6d48b1520081`  
Locked M8B.1 config: `configs/m8b_gpu_research.json` (SHA-256 `c35c425ba8fc22a5b33413b071d41c4c152c2ebe5d0a3611e34dfcfc3193a9ef`)  
K03 reference deployment champion: **unchanged** (`ENS_K02_XGBCOX_RANK`; local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public `0.70`, rank `2068`; supplementary external evidence only).

No Kaggle notebook was executed and no submission was made by the Executor. All GPU runtime/memory figures are explicit unverified estimates.

## 1. Revised notebook architecture (implemented and regression-tested)

| Notebook category | Purpose | Submission file / leaderboard authority |
|---|---|---|
| Research notebooks (`notebooks/research/`) | GPU feasibility/preflight, training, fine-tuning, frozen CV, robustness, research result export | Never generate a submission file; never submitted to leaderboard |
| Submission notebooks (`notebooks/k01/k02/k03*.ipynb`) | Locked deployment candidate inference after Architect review and Owner approval | Only category allowed to generate submission output; Owner manually submits |

Generated research notebooks contain ordinary, inspectable plain-Python source cells exported verbatim from authoritative local modules. No Base64/compressed payloads, embedded ZIP modules, runtime module reconstruction, dynamic `exec`/`eval`, runtime package installs, hosted inference, internet access or automatic model downloads are present. They default to the Kaggle competition root `/kaggle/input/competitions/novartisbreastcancer` (documented alternate spelling accepted) with `M8B_DATA_ROOT` override, and only read training data.

## 2. Research notebooks and provenance

- `notebooks/research/m8b_gpu_preflight.ipynb` — SHA-256 `2d04ab445c13d931f7b34a967f3b83946f3d0ec65fbe54e042076def392c7d45`; provenance `reports/m8b_gpu_preflight_notebook_provenance.json`.
- `notebooks/research/m8b_gpu_foundation_screening.ipynb` — SHA-256 `114789d185da902eeb1b27170972478c8506fd1b4cc738cdfae892fb7ef0af5a`; provenance `reports/m8b_gpu_foundation_screening_notebook_provenance.json`.
- Local verification: deterministic regeneration byte-exact; compile/policy scans PASS; prohibited mechanism scans PASS; provenance source-file/symbol/cell mapping verified against repository; no literal submission-output token present.
- Runtime dependency verification is explicit and informational/actionable at notebook start; dependencies are configured only via Kaggle's Install dependencies section.

## 3. Model compliance and provenance summary

| Model family | Status | License | Execution enabled | Pinned checkpoint |
|---|---|---|---|---|
| Mitra-v2 (A, mandatory) | ELIGIBLE / awaiting Owner attachment | Apache-2.0 | Yes (GPU) | `model.safetensors` SHA-256 `8c90b8f2…` (306,776,952 B), `config.json` SHA-256 `f760c38c…` |
| TabICLv2 (B, mandatory) | ELIGIBLE / M8A checkpoint verified | BSD-3-Clause | Yes (GPU) | `tabicl-regressor-v2-20260212.ckpt` SHA-256 `0db9cb53…` (114,324,594 B) |
| TabPFN 3.5 / 3.5-Fast (C, conditional) | **BLOCKED_PENDING_OWNER_APPROVAL** | TABPFN-3.5 Non-Commercial License v1.0 | No | Files pinned, attachment disabled |
| TabPFN v2 fallback | **BLOCKED_PENDING_APPROVAL** | Prior Labs License 1.1 | No | Pinned v2 regressor file, attachment disabled |
| Google TabFM 1.1.0 (D, conditional) | **BLOCKED_PENDING_APPROVAL** | TabFM Non-Commercial License v1.0 (weights) | No | Regression file pinned, attachment disabled |
| TabDPT v1.3 (E) | **BLOCKED_PENDING_APPROVAL** | Apache-2.0 model card/code; real-data provenance pending | No | v1.3 file pinned, attachment disabled |
| Native censoring-aware neural survival (F) | ELIGIBLE original code | Project research code | Yes (GPU) | No external weights |
| CatBoost Cox / SurvivalAft (G) | ELIGIBLE local CPU | Apache-2.0 package | Yes (isolated CPU only) | No pretrained weights |
| Randomized/Extra Survival Trees (G) | ELIGIBLE local CPU, toolchain recovered | GPL-3.0 package | Yes (isolated CPU only) | No pretrained weights |

Explicit Owner approval requests for blocked models are recorded in `reports/m8b_model_provenance_registry.json` (`owner_approval_requests`). Blocked weights were not downloaded, license-accepted or executed; blocked candidate configs remain `execution_enabled=false` and absent from generated notebooks.

## 4. Implemented candidate configurations

- Total active predeclared candidate configs: **25** (17 GPU research, 8 local CPU complementary).
- Stage B screening candidates: **17**; Stage C validation: **10**; Stage D shortlist: **9**.
- Mitra-v2: zero-shot compact/transfer, short regularized fine-tuning, 8-fold bagged fine-tuning, supported inference-time equal-weight ensemble; upstream recipe documented and adapted strictly to frozen training-only validation.
- TabICLv2: exact M8A reference compact E8 on GPU, extended E16/E32, transfer variant, strongly regularized multi-seed fine-tuning, training-only bagged fine-tuning, horizons 365/730/1095 with 730 primary.
- Native survival: small original block-attention network on acquisition-restricted transfer modality tokens, explicit raw block-present masks and learned missing-modality token, discrete-time censoring-aware likelihood, optional pairwise ranking variant, 3-seed hazard averaging before RMST conversion, sub-200k parameter budget.
- CPU complementary: CatBoost native Cox, CatBoost native SurvivalAft, RandomSurvivalForest, ExtraSurvivalTrees on compact/transfer spaces (isolated Python 3.12 environment; local synthetic adapter smoke documented separately; full local CPU CV is optional future work and does not block GPU research).

## 5. Censoring-aware targets

- Adopted for foundation candidates: accepted training-only Kaplan-Meier jackknife RMST pseudo-observations (horizons 365/730/1095; prioritized 730/1095/365; support min at-risk 50/min events 20; never clipped; risk = negative predicted pseudo-RMST).
- Integrated IPCW RMST alternative was investigated and implemented as a training-only cross-fitted aggregate diagnostic (`cross_fitted_ipcw_rmst_estimator`) but is **not adopted** as a candidate target. Documented assumptions: independent censoring working model, positivity `G_hat(T_i-)>0` failing loudly, unstabilized weights by default, discrete product-limit integration, extreme high-variance values near horizon; influence targets assign horizon value to censored observations and are not validated individual survival times. Early-censored patients are never treated as confirmed non-progressors.
- Native/CPU survival candidates use observed event indicators and landmark-relative times directly.

## 6. Frozen validation and integrity

- Frozen M3 config SHA-256 `7b0e2f79…`, manifest SHA-256 `a6828e4b…`; 974 development patients, 5 outer folds × 3 repeat seeds (15 folds), frozen inner folds, confirmation 172 untouched.
- Research protocol reconstructs splits from `train.csv` only and compares all frozen fingerprints dynamically; hidden `test.csv`/`test/` paths are prohibited and never referenced in executable research pipeline source.
- All accepted M1–M7, K01–K03, M8A configs/notebooks/reports and 19 raw CSVs remain unchanged; K03 remains reference deployment champion.

## 7. Result export/import tooling

- Public bundle schema `m8b-research-result-bundle-v1` includes config/code provenance, checkpoint fingerprints, frozen split fingerprints, per-fold and aggregate metrics, runtime/GPU memory, failure/resume status; no patient-level OOF, raw data or credentials.
- Local checksum-verified import command:

```bash
novartis-pfs m8b-import-results \
  --bundle /path/to/m8b_research_results_stage_b_screen.json \
  --checksum /path/to/m8b_research_results_stage_b_screen.json.sha256 \
  --destination artifacts/m8b/imported \
  --config configs/m8b_gpu_research.json
```

- Optional private OOF import is refused without explicit `--allow-private-oof`; destination must be under ignored artifact/experiment roots; private OOF is never copied into public bundle JSON or committed. For preflight bundle use the same command with its bundle/checksum pair.
- K03 same-fold paired bootstrap and component complementarity are prepared as local private analysis after private checkpoints are downloaded: `python scripts/analyze_m8b_private_results.py --checkpoint-root /path/to/private/m8b_results --candidate-id <CANDIDATE_ID>` writes aggregate-only JSON under ignored `artifacts/m8b/private_analysis/`; no patient-level reference is committed or uploaded.

## 8. Exact Owner manual instructions (first GPU research execution)

### 8.1 Attach approved checkpoints (private input only)

Create/use a private Owner-controlled Kaggle dataset/input (never public) mounted at `/kaggle/input/m8b-approved-models` with:

- `mitra-v2/model.safetensors` — 306,776,952 bytes, SHA-256 `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c`
- `mitra-v2/config.json` — 84 bytes, SHA-256 `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6`
- `tabicl-v2/tabicl-regressor-v2-20260212.ckpt` — 114,324,594 bytes, SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a`

If attached elsewhere, set `M8B_MODEL_ROOT` in the notebook environment cell. Do **not** attach blocked TabPFN/TabFM/TabDPT checkpoints. The notebooks verify sizes and SHA-256 before loading and raise an actionable error on mismatch/missing file; they never auto-download.

### 8.2 Configure dependencies and GPU runtime

In Kaggle Notebook Settings -> **Install dependencies**, configure exactly:

```text
numpy==2.5.5
pandas==2.3.3
scipy==1.18.1
scikit-learn==1.9.1
torch==2.13.0
mitra-finetune==0.3.0
autogluon.tabular[mitra]==1.6.4
tabarena==0.1.0
tabicl==2.2.1
```

- Select a **GPU runtime** (≥16 GiB recommended for Mitra-v2; estimate unverified), **internet disabled**, private notebook execution. Python runtime must be 3.11–3.13 (verified at startup); if the Kaggle image Python is incompatible, stop and report instead of installing at runtime.
- FlashAttention and BF16 are not assumed or required. Do not run `pip install` or add wheel bundles inside the notebook; if an upstream dependency cannot be installed through Kaggle's dependency mechanism, report it for a compliant solution.
- Attach the competition data so it mounts at `/kaggle/input/competitions/novartisbreastcancer` (alternate hyphenated spelling is accepted); local path override `M8B_DATA_ROOT` is supported.

### 8.3 Execute preflight first

1. Open `notebooks/research/m8b_gpu_preflight.ipynb` privately on the GPU runtime and run all cells top-to-bottom.
2. Confirm runtime dependency/GPU detection prints, checkpoint verification PASS, every synthetic risk-direction/order/batch/repeat check PASS, and measured peak allocated/reserved GPU memory recorded for each model kind.
3. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and its `.sha256` sidecar; keep them private.
4. Run the local import command above for the preflight bundle and inspect the imported summary.

### 8.4 Execute screening phases in order

1. Open `notebooks/research/m8b_gpu_foundation_screening.ipynb` privately and run all cells top-to-bottom. Default phase is `stage_b_screen` (five frozen 2027 folds, exploratory). Inspect the printed aggregate summary and phase status.
2. Download `/kaggle/working/m8b_results/m8b_research_results_<selected_phase>.json` (for example `m8b_research_results_stage_b_screen.json`) and `.sha256`; run the local checksum-verified import command. Retain `/kaggle/working/m8b_results/checkpoints` privately in the same Kaggle session if continuing.
3. For extended validation, set the documented phase selector in the notebook to `stage_c_validation` (or set `M8B_PHASE=stage_c_validation`) in the same session so valid 2027 fold checkpoints are reused, and run all cells. If starting a new session, attach the previously saved private checkpoints back to the same results root or expect all 15 folds to recompute; never mix different config hashes.
4. Download/import the Stage C bundle. For robustness, set the phase selector to `stage_d_robustness` only after Stage C checkpoints are complete, run all cells, download/import the bundle. Incomplete shortlisted candidates are explicitly marked `NOT_READY_FOR_ROBUSTNESS`.
5. Do not edit locked configurations, feature spaces, seeds, threshold rules or candidates based on outcomes or leaderboard feedback. Do not submit either research notebook to the leaderboard; no submission file is produced.
6. Keep any downloaded private OOF/checkpoint artifacts out of Git; never publish them. Return aggregate bundles and evidence paths for Architect review before any M9 or deployment decision.

## 9. Local verification and limitations

- Local CPU verification covers config lock/mutation guards, source/provenance determinism, notebook policy scans, adapter contracts with synthetic fake backends, native math, result bundle tamper/import tests, frozen M3 split reconstruction, resumable checkpoint behavior, stress scenario construction and S06/complementarity helpers, plus isolated CPU smoke of CatBoost/RSF/ExtraTrees where available (`reports/m8b_cpu_adapter_smoke.json`, synthetic-only aggregate PASS).
- Local verification command at M8B.1 completion: `.venv/bin/python -m pytest -q` -> **203 passed, 0 failed, 0 skipped** (pytest 119.02 s; GNU wall 119.42 s; max RSS 260,512 KiB; CPU-only). `scripts/build_m8b_reports.py` and `scripts/run_m8b_cpu_smoke.py` (8/8 synthetic adapter smoke PASS) completed locally.
- GPU execution, checkpoint loading on CUDA, real runtime/memory, CPU/GPU parity and any candidate performance on Kaggle GPU remain **unverified** until Owner executes. No performance claim is made for any M8B.1 candidate.
- Local validation remains registry development evidence only; hidden trial outcomes are unavailable and never inferred.

