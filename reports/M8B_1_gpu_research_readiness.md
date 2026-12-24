# M8B.1c — GPU Research Readiness Report

Date: 2026-12-24
Status: **COMPLETE LOCALLY — READY_FOR_ARCHITECT_REVIEW_AND_OWNER_MANUAL_KAGGLE_EXECUTION**
Starting accepted checkpoint: `d4d9b300bf73448ab7defeb9762c6d48b1520081`
Locked M8B.1 config: `configs/m8b_gpu_research.json` (SHA-256 `6a08c1f305230bd0a9a51f12980697bf3938048bd5244f148f1751de80b66f16`)
Kaggle-native runtime profile: `m8b-kaggle-native-python313-torch211-cu130-v1` v1.0 (Python 3.13; NVIDIA Tesla T4 compatible; BF16/FlashAttention not required).
K03 reference deployment champion: **unchanged** (`ENS_K02_XGBCOX_RANK`; local clean `0.649927529242`, worst stressed `0.642222758886`, mean stressed `0.647185483631`; Owner-reported public `0.70`, rank `2068`; supplementary external evidence only).

No Kaggle notebook was executed and no submission was made by the Executor. All GPU runtime/memory figures are explicit unverified estimates.

## 1. Revised notebook architecture (implemented and regression-tested)

| Notebook category | Purpose | Submission file / leaderboard authority |
|---|---|---|
| Research notebooks (`notebooks/research/`) | GPU feasibility/preflight, training, fine-tuning, frozen CV, robustness, research result export | Never generate a submission file; never submitted to leaderboard |
| Submission notebooks (`notebooks/k01/k02/k03*.ipynb`) | Locked deployment candidate inference after Architect review and Owner approval | Only category allowed to generate submission output; Owner manually submits |

Generated research notebooks contain ordinary, inspectable plain-Python source cells exported verbatim from authoritative local modules. No Base64/compressed payloads, embedded ZIP modules, runtime module reconstruction, dynamic `exec`/`eval`, runtime package installs, hosted inference, internet access or automatic model downloads are present. They enforce the exact Kaggle competition data root `/kaggle/input/competitions/novartis-breastcancer` with `M8B_DATA_ROOT` override, and only read training data.

## 1a. M8B.1a scientific integrity and execution-efficiency corrections

- Pseudo-target isolation: outer-training KM jackknife RMST pseudo targets use complete outer-training outcomes only; inner-training pseudo targets use inner-training outcomes only; inner-validation targets use the independent add-on estimator `pseudo_i = (n_train+1)*RMST(training+patient_i;H) - n_train*RMST(training;H)` from the frozen inner-training reference; cross-fitted and bagged paths follow the same isolation. Adversarial tests prove inner-validation outcome changes cannot alter inner-training or other validation pseudo-targets.
- Fit-once/predict-many: TabICLv2 initializes/fits once per seed/bag component, predicts every required query case from retained fitted state, and releases CUDA resources; Mitra-v2 public upstream API cannot persist fitted state across predict calls, so each component performs one official upstream call on concatenated queries (same fitted state for all cases) and releases resources. No fitted-state reuse is simulated; mock tests verify fit counts independent of query-case count.
- Stage D: one deterministic clean-pipeline refit per component per fold, verified against accepted Stage C clean predictions within predeclared tolerance (max abs `1e-3`, rank Spearman min `0.999`), then clean + all 13 stress queries are predicted from that same fitted state; mismatch marks candidate failed/incomplete. Checkpoint reuse vs deterministic refitting is explicitly recorded.
- GPU telemetry: Mitra subprocess execution reports device-global free-memory polling with limitations and never parent-process torch peak stats; TabICL/native in-process execution reports torch peak allocated/reserved plus loading/fit/inference/release timing where upstream supports it. Stage A preflight computes campaign resource estimates from measured preflight results.
- Execution gates: Stage B requires a checksum-valid, config-matched PASS Stage A preflight bundle covering applicable model kinds and CUDA evidence; Stages C and D require explicit `M8B_STAGE_C_AUTHORIZED=1`/`M8B_STAGE_D_AUTHORIZED=1` plus non-empty `M8B_AUTHORIZATION_REFERENCE` only after Architect/Owner Stage B review.
- See `reports/M8B_1a_scientific_integrity.md` for root causes, mathematical construction, adversarial test evidence, fit-count verification, telemetry limitations and unresolved upstream API limitations.

## 1b. M8B.1b Kaggle-native runtime alignment

- **Observed issue and correction:** after replacing preinstalled scientific packages on first Kaggle GPU execution, a fresh Python subprocess imported all packages and executed a CUDA tensor operation on an NVIDIA Tesla T4, but after kernel restart runtime verification failed with `numpy expected 2.5.5, installed 2.1.3`. M8B.1b introduces the separate versioned native runtime profile `m8b-kaggle-native-python313-torch211-cu130-v1` and avoids reinstalling native Kaggle foundational/CUDA libraries.
- **Native preinstalled profile (verify in place, do not replace):** `numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130`.
- **Exact additional dependencies for Kaggle Install dependencies:** `mitra-finetune==0.3.0`, `autogluon.tabular[mitra]==1.6.4`, `tabarena==0.1.0`, `tabicl==2.2.1`, `lifelines==0.30.3`.
- **Strict verification:** distribution metadata and imported module `__version__` are verified separately for all 10 pinned packages; torch base version and explicit `+cu130` local CUDA build suffix are enforced; CUDA runtime 13.0, CUDA availability and a real GPU tensor operation are verified; fresh-process import diagnostics run in Stage A preflight and are required for the Stage B gate.
- **Compatibility evidence:** PyPI metadata constraints and Python 3.13 Linux x86_64 wheel availability verified for every pinned package; `uv pip compile` resolved 151 packages with zero conflicts; no BF16 or FlashAttention requirement. See `reports/M8B_1b_kaggle_native_runtime_alignment.md` and `reports/m8b_gpu_dependency_manifest.json`.
- **Local environment preservation and invalidation:** existing accepted local `.venv` (Python 3.13.7; numpy 2.5.5; pandas 2.3.3; scipy 1.18.1; lifelines 0.30.3) and local CPU isolated environment remain unchanged; config SHA-256 and explicit runtime profile identity invalidate incompatible checkpoints and preflight bundles.

## 1c. M8B.1c automatic approved-model asset resolution

- **Observed Kaggle layout mismatch:** Owner attached the approved private dataset at actual mount `/kaggle/input/datasets/procton/m8b-approved-models`; Kaggle file layout did not match fixed subdirectories expected previously, and a manual symbolic-link workaround was needed. M8B.1c makes this automatic and idempotent in both research notebooks.
- **Default source directory:** `/kaggle/input/datasets/procton/m8b-approved-models`; explicit source override env `M8B_MODEL_SOURCE_ROOT` for alternatives/local development. Files are discovered recursively (flattened, nested or already-canonical source layouts supported) using only the locked `asset_pins` filenames/sizes/SHA-256; blocked model families are never discovered for execution or loaded.
- **Canonical workspace:** `/kaggle/working/m8b-approved-models` (local override `M8B_MODEL_WORKSPACE_ROOT`), containing `mitra-v2/model.safetensors`, `mitra-v2/config.json`, `tabicl-v2/tabicl-regressor-v2-20260212.ckpt` as symbolic links to the verified read-only source files; `M8B_MODEL_ROOT` is set to this canonical root and `MODEL_ROOT = Path(os.environ['M8B_MODEL_ROOT'])`. No manual symlinks or path edits are required.
- **Safety/idempotence:** existing symlinks are reused only after link-target and content verification; existing conflicting files/links, missing files, size/SHA-256 mismatches and ambiguous duplicate matches fail loudly; source directory is never modified; model files are never downloaded; checkpoint verification is not disabled; Stage B gate requires successful asset resolution metadata in the Stage A preflight bundle.
- **Evidence:** see `reports/M8B_1c_model_asset_resolution.md` and `reports/m8b_kaggle_input_manifest.json` for the locked asset manifest, resolution algorithm, verification matrix and Owner execution instructions.

## 2. Research notebooks and provenance

- `notebooks/research/m8b_gpu_preflight.ipynb` — SHA-256 `20f6553e8a021f0f7cd2ecdbd0e4689b38c52217c4fe5b9ceedbe3b2b9277ae4`; provenance `reports/m8b_gpu_preflight_notebook_provenance.json`.
- `notebooks/research/m8b_gpu_foundation_screening.ipynb` — SHA-256 `bc8a10144b1822a8ded724d6eefca873286e7528c7f38a7d7cce9672a0e8fbb9`; provenance `reports/m8b_gpu_foundation_screening_notebook_provenance.json`.
- Local verification: deterministic regeneration byte-exact; compile/policy scans PASS; prohibited mechanism scans PASS; provenance source-file/symbol/cell mapping verified against repository; no literal submission-output token present.
- Runtime verification is strict and actionable at notebook start: native profile packages are verified in place (distribution metadata vs imported module versions separately), additional packages are configured only via Kaggle Install dependencies, and fresh-process import diagnostics/CUDA tensor verification run before synthetic staging.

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

### 8.1 Attach approved checkpoints (private input only; automatic resolution)

Create/use a private Owner-controlled Kaggle dataset/input (never public) containing the three approved files with exact locked sizes/SHA-256 (flattened or nested layout both supported):

- `model.safetensors` — 306,776,952 bytes, SHA-256 `8c90b8f281a793f9feb19f8fc3c5529c58ac844dd7ffc690a0fdbb96fae0967c` (Mitra-v2)
- `config.json` — 84 bytes, SHA-256 `f760c38c8884757f6141c1fd2e841e93a470be052dc5a4b489790097a002f0e6` (Mitra-v2)
- `tabicl-regressor-v2-20260212.ckpt` — 114,324,594 bytes, SHA-256 `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` (TabICLv2)

Attach the dataset so it mounts at the default `/kaggle/input/datasets/procton/m8b-approved-models` (or set `M8B_MODEL_SOURCE_ROOT` to an alternative/local source). Before model initialization both notebooks automatically locate these files recursively, verify locked size/SHA-256, and create/reuse symbolic links under `/kaggle/working/m8b-approved-models` (`mitra-v2/model.safetensors`, `mitra-v2/config.json`, `tabicl-v2/tabicl-regressor-v2-20260212.ckpt`), then set `M8B_MODEL_ROOT` and `MODEL_ROOT` automatically. No manual symbolic links or path edits are required; local workspace override is `M8B_MODEL_WORKSPACE_ROOT`. Source directory is never modified; missing/invalid/ambiguous/conflicting files fail loudly and are never auto-downloaded. Do **not** attach blocked TabPFN/TabFM/TabDPT checkpoints.

### 8.2 Configure dependencies and GPU runtime

**Do not replace or upgrade Kaggle-native packages** (``numpy==2.1.3`, `pandas==2.3.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu130``). They must be verified in place. The native profile is Python 3.13 with `torch==2.11.0+cu130` (explicit CUDA 13.0 suffix verified).

In Kaggle Notebook Settings -> **Install dependencies**, configure **only** the additional dependencies exactly as:

```text
mitra-finetune==0.3.0
autogluon.tabular[mitra]==1.6.4
tabarena==0.1.0
tabicl==2.2.1
lifelines==0.30.3
```

- Do **not** add `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`, or any other native package replacement to the additional dependency list.
- Select a **GPU runtime** (NVIDIA Tesla T4 compatible; ≥16 GiB recommended for Mitra-v2; estimate unverified), **internet disabled**, private notebook execution. Python runtime must satisfy `>=3.13,<3.14` (verified at startup); if the Kaggle image Python or native packages differ, stop and report instead of modifying packages at runtime.
- FlashAttention and BF16 are not assumed or required (compatible with Tesla T4). Do not run `pip install` or add wheel bundles inside the notebook; if an upstream dependency cannot be installed through Kaggle's dependency mechanism, report it for a compliant solution.
- Attach the competition data at the exact default root `/kaggle/input/competitions/novartis-breastcancer`; local path override `M8B_DATA_ROOT` is supported.

### 8.3 Execute Stage A preflight first

1. Open `notebooks/research/m8b_gpu_preflight.ipynb` privately on the GPU runtime and run all cells top-to-bottom.
2. Confirm automatic model-asset resolution prints PASS with three verified symlinks in `/kaggle/working/m8b-approved-models` (source unmodified, blocked assets ignored), runtime profile verification prints (distribution metadata vs imported module versions separately, torch +cu130, CUDA tensor execution, fresh-process import diagnostics, GPU model/compute capability/memory), checkpoint verification PASS, every synthetic risk-direction/query-invariance/independent-refit/lifecycle check PASS, measured GPU memory/timing (with explicit backend limitations) and measured-anchored campaign resource estimate.
3. Download `/kaggle/working/m8b_results/m8b_preflight_results.json` and its `.sha256` sidecar; keep them private and attach them to Stage B as a private Kaggle input (e.g. `/kaggle/input/<private-m8b-preflight>/m8b_preflight_results.json`) or keep the same working directory.
4. Run the local import command above for the preflight bundle and inspect the imported summary.

### 8.4 Execute Stage B screening (requires verified Stage A preflight bundle)

1. Open `notebooks/research/m8b_gpu_foundation_screening.ipynb` privately. Attach the Stage A preflight bundle/sidecar or retain the default bundle path; set environment `M8B_PREFLIGHT_BUNDLE_PATH` and `M8B_PREFLIGHT_CHECKSUM_PATH` if they are not at `/kaggle/working/m8b_results/m8b_preflight_results.json(.sha256)`.
2. Run all cells top-to-bottom. Default phase is `stage_b_screen` (five frozen 2027 folds, exploratory). The notebook first automatically resolves verified approved-model symlinks into `/kaggle/working/m8b-approved-models`; Stage B fails before fitting unless the preflight bundle checksum/config/split/runtime-profile/fresh-diagnostics/CUDA-tensor/model-asset-resolution/checkpoint/applicable-model-kind gate passes. Incompatible checkpoints from prior runtime profiles or configs are rejected loudly and must be recomputed in a clean results directory. Inspect the printed aggregate summary, phase status and first-fold measured timing/memory before scaling.
3. Download `/kaggle/working/m8b_results/m8b_research_results_stage_b_screen.json` and `.sha256`; run the local checksum-verified import command. Retain `/kaggle/working/m8b_results/checkpoints` privately in the same Kaggle session if continuing.
4. Return the Stage B bundle for Architect review before authorizing Stage C or D.

### 8.5 Execute Stage C / Stage D only after explicit authorization

1. **Stage C** requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_C_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE=<approval reference>` only after approval, set the phase selector to `stage_c_validation` (or `M8B_PHASE=stage_c_validation`) in the same session so valid 2027 checkpoints are reused, and run all cells. Without both environment values the protocol refuses to execute. If starting a new session, attach previously saved private checkpoints back to the same results root or expect all 15 folds to recompute; never mix different config hashes.
2. Download/import the Stage C bundle; return for Architect review before Stage D.
3. **Stage D** requires explicit Architect/Owner authorization following Stage B review: set `M8B_STAGE_D_AUTHORIZED=1` and non-empty `M8B_AUTHORIZATION_REFERENCE=<approval reference>`, ensure Stage C checkpoints are complete, set phase selector to `stage_d_robustness`, run all cells and download/import the bundle. Incomplete shortlisted candidates are explicitly marked `NOT_READY_FOR_ROBUSTNESS`. Stage D performs one deterministic clean-pipeline refit per component, verifies clean reproduction against Stage C checkpoints within predeclared tolerance, and evaluates clean + all 13 stress queries from that same fitted state; mismatch marks candidate failed/incomplete.
4. Do not edit locked configurations, feature spaces, seeds, threshold rules or candidates based on outcomes or leaderboard feedback. Do not submit either research notebook to the leaderboard; no submission file is produced.
5. Keep any downloaded private OOF/checkpoint artifacts out of Git; never publish them. Return aggregate bundles and evidence paths for Architect review before any M9 or deployment decision.

## 9. Local verification and limitations

- Local CPU verification covers config lock/mutation guards, source/provenance determinism, notebook policy scans, adapter contracts with synthetic fake backends, native math, result bundle tamper/import tests, frozen M3 split reconstruction, resumable checkpoint behavior, stress scenario construction and S06/complementarity helpers, plus isolated CPU smoke of CatBoost/RSF/ExtraTrees where available (`reports/m8b_cpu_adapter_smoke.json`, synthetic-only aggregate PASS).
- Local verification at M8B.1a completion (preserved evidence): 205 passed, 0 failed, 0 skipped; M8B.1a integrity report remains unchanged.
- Local verification at M8B.1b completion (preserved evidence): M8B.1b Kaggle-native runtime alignment report remains unchanged.
- Local verification at M8B.1c completion: full regression suite: 212 passed, 0 failed, 0 skipped (pytest 125.87 s; GNU wall 126.26 s; max RSS 263,540 KiB; CPU-only; 8/8 isolated CPU synthetic adapter smoke PASS). `scripts/build_m8b_reports.py` completed locally; isolated CPU synthetic adapter smoke preserved at 8/8 PASS.
- GPU execution, checkpoint loading on CUDA, real runtime/memory, CPU/GPU parity and any candidate performance on Kaggle GPU remain **unverified** until Owner executes. No performance claim is made for any M8B.1 candidate.
- Local validation remains registry development evidence only; hidden trial outcomes are unavailable and never inferred.

